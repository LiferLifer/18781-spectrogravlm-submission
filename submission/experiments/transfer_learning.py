import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, TrainerCallback, set_seed
from transformers.modeling_outputs import CausalLMOutputWithPast

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json
from spectrogram_asr.qwen import configure_generation, configure_training, load_processor, sample_images, set_cache
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training_common import run_training

from audio_frontend import AudioPrefixQwen, WIDTH, audio_batch, frame_windows, generate_batch
from feature_ctc import FeatureCache, PANELS
from visual_pretraining import adapted_key, aligned_targets, frequency_columns, read_teacher, target_layout


GROUPS = ("audio-reader", "image-reader", "visual-distillation", "joint-transfer")
UPDATES = 800
SETTINGS = {"audio-reader": {"adaptation": "llm+merger", "asr_weight": 1.0, "teacher_weight": 0.0}, "image-reader": {"adaptation": "llm+merger", "asr_weight": 1.0, "teacher_weight": 0.0}, "visual-distillation": {"adaptation": "vision", "asr_weight": 0.0, "teacher_weight": 1.0}, "joint-transfer": {"adaptation": "llm+vision", "asr_weight": 1.0, "teacher_weight": 1.0}}


class TransferQwen(AudioPrefixQwen):
    def __init__(self, config):
        super().__init__(config)
        self.model.visual.acoustic_norm = nn.LayerNorm(WIDTH)
        self.set_acoustic_head(getattr(config, "acoustic_head", None) or {"rows": 16, "frames": 8, "hidden": 1024})
        self.loss_totals = None

    def set_acoustic_head(self, geometry):
        self.config.acoustic_head = geometry
        self.model.visual.acoustic_head = nn.Sequential(nn.Linear(geometry["rows"] * WIDTH, geometry["hidden"]), nn.GELU(), nn.Linear(geometry["hidden"], geometry["frames"] * WIDTH))

    def train(self, mode=True):
        super().train(mode)
        if self.config.transfer_learning["group"] in ("audio-reader", "image-reader"):
            self.model.visual.eval()
        return self

    def acoustic_states(self, pixel_values, image_grid_thw, target_mask, feature_lengths):
        visual = self.model.visual
        outputs = visual(pixel_values, grid_thw=image_grid_thw, output_hidden_states=True)
        hidden = visual.acoustic_norm(outputs.hidden_states[12])
        prediction = visual.acoustic_head(frequency_columns(hidden, image_grid_thw))
        prediction = prediction.reshape(-1, self.config.acoustic_head["frames"], WIDTH)[target_mask]
        prediction = prediction.to(torch.float16).float()
        return prediction, torch.cat([frame_windows(states) for states in prediction.split(feature_lengths.tolist())])

    def forward(self, input_ids=None, attention_mask=None, audio_windows=None, pixel_values=None, image_grid_thw=None, target_mask=None, feature_lengths=None, teacher_states=None, labels=None, inputs_embeds=None, position_ids=None, past_key_values=None, logits_to_keep=0, **kwargs):
        settings = self.config.transfer_learning
        mse = None
        if pixel_values is not None:
            prediction, audio_windows = self.acoustic_states(pixel_values, image_grid_thw, target_mask, feature_lengths)
            if teacher_states is not None:
                mse = F.mse_loss(prediction.float(), teacher_states.float())
        if labels is not None and settings["asr_weight"] == 0:
            output = CausalLMOutputWithPast(loss=mse)
            nll = mse.new_zeros(())
        else:
            output = super().forward(input_ids=input_ids, attention_mask=attention_mask, audio_windows=audio_windows, labels=labels, inputs_embeds=inputs_embeds, position_ids=position_ids, past_key_values=past_key_values, logits_to_keep=logits_to_keep, **kwargs)
            nll = output.loss
            if labels is not None and mse is not None:
                output.loss = nll + settings["teacher_weight"] * mse
        if labels is not None and self.training:
            if self.loss_totals is None:
                self.loss_totals = nll.detach().new_zeros(3)
            self.loss_totals += torch.stack((nll.detach(), mse.detach() if mse is not None else nll.detach().new_zeros(()), nll.detach().new_ones(())))
        return output


def load_model(checkpoint, config=None, model_class=TransferQwen):
    model = model_class.from_pretrained(checkpoint, config=config, dtype=torch.float32, attn_implementation="sdpa")
    model.model.language_model.bfloat16()
    model.lm_head.bfloat16()
    model.model.visual.merger.bfloat16()
    return model.cuda()


def initialize(args, group):
    reader = args.audio_reader if group == "audio-reader" else args.image_reader
    config = AutoConfig.from_pretrained(reader)
    config.transfer_learning = {"group": group, **SETTINGS[group]}
    model = load_model(reader, config)
    state = load_file(str(args.visual_checkpoint / "model.safetensors"))
    visual_weights = {key.removeprefix("visual."): value for key, value in state.items() if key.startswith("visual.") and adapted_key(key.removeprefix("visual."), 12)}
    model.model.visual.load_state_dict(visual_weights, strict=False)
    model.model.visual.acoustic_norm.load_state_dict({key.removeprefix("patch_norm."): value for key, value in state.items() if key.startswith("patch_norm.")})
    model.model.visual.acoustic_head.load_state_dict({key.removeprefix("prediction_head."): value for key, value in state.items() if key.startswith("prediction_head.")})
    return model.cuda()


class TransferCollator:
    def __init__(self, processor, source, features, group, prompt, *, training, manifest=None):
        self.processor, self.source, self.features = processor, source, features
        self.group, self.prompt, self.training = group, prompt, training
        self.manifest = manifest or source.train_manifest

    def __call__(self, rows, manifest=None):
        if self.group == "audio-reader":
            return audio_batch(self.processor, rows, [self.features[row["id"]] for row in rows], self.prompt, training=self.training)
        images, masks, lengths, targets = [], [], [], []
        for row in rows:
            pictures, _ = sample_images(row, manifest or self.manifest, self.source.config)
            images.extend(pictures)
            _, mask = target_layout(row)
            masks.append(mask)
            lengths.append(int(mask.sum()))
            if self.training:
                cache = Path(self.features.index[row["id"]]["teacher_cache"])
                target, _ = aligned_targets(row, *read_teacher(cache, row))
                targets.append(target[mask])
        batch = audio_batch(self.processor, rows, [torch.zeros(length, WIDTH) for length in lengths], self.prompt, training=self.training)
        batch.pop("audio_windows")
        batch.update(self.processor.image_processor(images=images, do_resize=False, return_tensors="pt"))
        batch["target_mask"] = torch.cat(masks)
        batch["feature_lengths"] = torch.tensor(lengths)
        if self.training:
            batch["teacher_states"] = torch.cat(targets)
        return batch


def train(args, source, group):
    output = args.output / group
    status_path = output / "status.json"
    if status_path.is_file() and read_config(status_path).get("status") == "completed" and (output / "model/config.json").is_file():
        return
    set_seed(source.protocol["seed"])
    model = initialize(args, group)
    model, parameters = configure_training(model, SETTINGS[group]["adaptation"])
    configure_generation(model, args.processor)
    set_cache(model, False)
    features = FeatureCache(args.feature_root, "teacher-targets")
    rows = read_jsonl(source.train_manifest)
    options = {"device": "cuda", "dtype": "bfloat16", "epochs": 1, "max_steps": UPDATES, "batch_size": 1, "gradient_accumulation": 8, "learning_rate": 5e-6, "component_learning_rates": {"merger": 5e-5, "vision": 1e-5}, "warmup_ratio": 0.03, "weight_decay": 0.01, "save_steps": args.save_steps, "save_total_limit": 1, "logging_steps": 25, "workers": 2, "seed": source.protocol["seed"]}
    metadata = {"group": group, "settings": SETTINGS[group], "training": options, "reader_initialization": str(args.audio_reader if group == "audio-reader" else args.image_reader), "visual_initialization": str(args.visual_checkpoint), "manifest": str(source.train_manifest), "feature_root": str(args.feature_root), "prompt": args.prompt, "parameters": parameters}

    class ComponentLoss(TrainerCallback):
        def on_log(self, training_args, state, control, **kwargs):
            if model.loss_totals is not None and model.loss_totals[2] > 0:
                nll, mse, count = model.loss_totals.tolist()
                with (output / "loss-components.jsonl").open("a") as stream:
                    stream.write(json.dumps({"step": state.global_step, "asr_nll": nll / count, "teacher_mse": mse / count}) + "\n")
                model.loss_totals.zero_()

    def save_assets(directory):
        args.processor.save_pretrained(directory)
        write_json(directory / "transfer.json", metadata)

    result = run_training(model, rows, TransferCollator(args.processor, source, features, group, args.prompt, training=True), save_assets, output, options, metadata, callbacks=[ComponentLoss()])
    print(json.dumps(result, indent=2), flush=True)


class TransferSession:
    def __init__(self, model, collator, checkpoint, *, score_features=True, decoding=None):
        self.model, self.collator = model, collator
        self.score_features, self.decoding = score_features, decoding or {}
        self.config = {"prompt": collator.prompt}
        self.metadata = {"model": str(checkpoint), "group": collator.group, "dtype": "bfloat16", "batch_size": 8, "max_new_tokens": 192}
        if self.decoding:
            self.metadata["decoding"] = self.decoding

    @torch.inference_mode()
    def predict_batch(self, rows, manifest, control, donor_pool=None):
        batch = self.collator(rows, manifest)
        batch = {key: value.cuda() for key, value in batch.items()}
        started = time.perf_counter()
        feature_metrics = [{} for _ in rows]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if "pixel_values" in batch:
                lengths = batch["feature_lengths"].tolist()
                states, windows = self.model.acoustic_states(batch.pop("pixel_values"), batch.pop("image_grid_thw"), batch.pop("target_mask"), batch.pop("feature_lengths"))
                batch["audio_windows"] = windows
                for index, (row, prediction) in enumerate(zip(rows, states.split(lengths))):
                    if self.score_features:
                        reference = self.collator.features[row["id"]].to(prediction.device)
                        feature_metrics[index] = {"teacher_feature_mse": float(F.mse_loss(prediction.float(), reference.float())), "teacher_feature_cosine": float(F.cosine_similarity(prediction.float(), reference.float(), dim=-1).mean())}
            predictions = generate_batch(self.model, self.collator.processor, batch, max_new_tokens=192, **self.decoding)
        elapsed = time.perf_counter() - started
        return [{"id": row["id"], **prediction, **feature_metric, "elapsed_seconds": elapsed / len(rows)} for row, prediction, feature_metric in zip(rows, predictions, feature_metrics)]


def evaluate(args, source, group, *, initial=False):
    output = args.output / ("initial-image" if initial else group)
    directory = output / "evaluation"
    if (directory / "summary.json").exists():
        return
    checkpoint = args.image_reader if initial else output / "model"
    model = initialize(args, "image-reader") if initial else load_model(checkpoint)
    model.eval()
    configure_generation(model, args.processor)
    set_cache(model, True)
    collator = TransferCollator(args.processor, source, FeatureCache(args.feature_root, "teacher-targets"), "image-reader" if initial else group, args.prompt, training=False)
    session = TransferSession(model, collator, checkpoint)
    summary = {}
    for panel in PANELS:
        manifest = source.manifests[panel]
        metrics = evaluate_rows(session, read_jsonl(manifest), manifest, directory / panel, "correct", 8)
        predictions = read_jsonl(directory / panel / "predictions.jsonl")
        if "teacher_feature_mse" in predictions[0]:
            for key in ("teacher_feature_mse", "teacher_feature_cosine"):
                metrics[key] = sum(row[key] for row in predictions) / len(predictions)
        summary[panel] = metrics
        print(f"{group} | {panel}: WER {metrics['wer']:.2%}", flush=True)
    write_json(directory / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "evaluate", "run", "initial"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-steps", type=int, default=200)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    args.output = args.output or workspace.runs / "qwen35-transfer-learning-6400-bf16"
    prior = workspace.runs / "qwen35-feature-fusion-6400-bf16"
    args.audio_reader = prior / "teacher-targets/model"
    args.image_reader = prior / "visual-predictions/model"
    args.visual_checkpoint = workspace.runs / "qwen35-visual-pretraining-6400-bf16/native/checkpoints/checkpoint-3200"
    args.feature_root = workspace.runs / "qwen35-feature-ctc-6400-bf16"
    args.processor = load_processor(args.image_reader)
    args.prompt = read_config(prior / "visual-predictions/training_config.json")["prompt"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    write_json(args.output / "protocol.json", {"source_study": source.run_name, "groups": SETTINGS, "initial_readers": {"audio": str(args.audio_reader), "image": str(args.image_reader)}, "initial_vision": str(args.visual_checkpoint), "training": {"recordings": 6400, "additional_epochs": 1, "updates": UPDATES}, "evaluation": source.protocol["evaluation"]})
    if args.command == "initial":
        evaluate(args, source, "image-reader", initial=True)
        return
    for group in args.groups:
        if args.command == "run":
            for command in ("train", "evaluate"):
                subprocess.run([sys.executable, __file__, command, "--workspace", str(args.workspace), "--source-run", args.source_run, "--output", str(args.output), "--groups", group, "--save-steps", str(args.save_steps)], check=True)
        elif args.command == "train":
            train(args, source, group)
        else:
            evaluate(args, source, group)


if __name__ == "__main__":
    main()
