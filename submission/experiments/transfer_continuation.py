import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, TrainerCallback, set_seed

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json
from spectrogram_asr.qwen import configure_generation, configure_training, load_processor, set_cache
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training_common import latest_checkpoint, run_training

from audio_frontend import AudioPrefixQwen
from feature_ctc import PANELS, FeatureCache, FeatureCTC, character_ids
from transfer_learning import TransferCollator, TransferQwen, TransferSession, load_model


RUN_NAME = "qwen35-transfer-continuation-6400-bf16"
EPOCH_UPDATES = 800
STEPS = (800, 1600, 2400)
GROUPS = {"continue": {"vision_learning_rate": 1e-5, "teacher_weight": 1.0, "ctc_weight": 0.0}, "vision-lr-5e-5": {"vision_learning_rate": 5e-5, "teacher_weight": 1.0, "ctc_weight": 0.0}, "ctc-auxiliary": {"vision_learning_rate": 1e-5, "teacher_weight": 1.0, "ctc_weight": 0.3}, "no-teacher": {"vision_learning_rate": 1e-5, "teacher_weight": 0.0, "ctc_weight": 0.0}}


class ContinuationQwen(TransferQwen):
    def __init__(self, config):
        super().__init__(config)
        if config.transfer_learning["ctc_weight"] > 0:
            self.model.visual.ctc_head = FeatureCTC()

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw, target_mask, feature_lengths, teacher_states, ctc_labels, ctc_lengths, labels, **kwargs):
        settings = self.config.transfer_learning
        prediction, audio_windows = self.acoustic_states(pixel_values, image_grid_thw, target_mask, feature_lengths)
        output = AudioPrefixQwen.forward(self, input_ids=input_ids, attention_mask=attention_mask, audio_windows=audio_windows, labels=labels, **kwargs)
        nll = output.loss
        mse = F.mse_loss(prediction.float(), teacher_states.float())
        ctc = nll.new_zeros(())
        if settings["ctc_weight"] > 0:
            ctc = self.model.visual.ctc_head(prediction[None], feature_lengths, ctc_labels, ctc_lengths)["loss"]
        output.loss = nll + settings["teacher_weight"] * mse + settings["ctc_weight"] * ctc
        totals = torch.stack((nll.detach(), mse.detach(), ctc.detach(), nll.new_ones(())))
        self.loss_totals = totals if self.loss_totals is None else self.loss_totals + totals
        return output


class ContinuationCollator(TransferCollator):
    def __call__(self, rows, manifest=None):
        batch = super().__call__(rows, manifest)
        if self.training:
            targets = [character_ids(row["text"]) for row in rows]
            batch["ctc_labels"] = torch.tensor([index for target in targets for index in target])
            batch["ctc_lengths"] = torch.tensor([len(target) for target in targets])
        return batch


def train(args, source, group, stop_after):
    output = args.output / group
    latest = latest_checkpoint(output / "checkpoints")
    if latest and read_config(Path(latest) / "trainer_state.json")["global_step"] >= stop_after:
        return
    settings = GROUPS[group]
    set_seed(source.protocol["seed"])
    config = AutoConfig.from_pretrained(args.start)
    config.transfer_learning = {"group": group, "adaptation": "llm+vision", "asr_weight": 1.0, **settings}
    model = load_model(args.start, config, ContinuationQwen)
    if settings["ctc_weight"] > 0:
        model.model.visual.ctc_head.load_state_dict(load_file(str(args.ctc_start / "model.safetensors")))
    model, parameters = configure_training(model, "llm+vision")
    configure_generation(model, args.processor)
    set_cache(model, False)
    rows = read_jsonl(source.train_manifest)
    options = {"device": "cuda", "dtype": "bfloat16", "epochs": len(STEPS), "max_steps": STEPS[-1], "batch_size": 1, "gradient_accumulation": 8, "learning_rate": 5e-6, "component_learning_rates": {"merger": 5e-5, "vision": settings["vision_learning_rate"]}, "warmup_ratio": 0.03, "weight_decay": 0.01, "save_steps": EPOCH_UPDATES, "save_total_limit": 1, "logging_steps": 25, "workers": 2, "seed": source.protocol["seed"]}
    metadata = {"group": group, "settings": config.transfer_learning, "training": options, "initialization": str(args.start), "ctc_initialization": str(args.ctc_start) if settings["ctc_weight"] > 0 else None, "manifest": str(source.train_manifest), "feature_root": str(args.feature_root), "prompt": args.prompt, "parameters": parameters}

    class ComponentLoss(TrainerCallback):
        def on_log(self, training_args, state, control, **kwargs):
            if model.loss_totals is not None and model.loss_totals[3] > 0:
                nll, mse, ctc, count = model.loss_totals.tolist()
                record = {"step": state.global_step, "asr_nll": nll / count, "teacher_mse": mse / count, "ctc": ctc / count}
                with (output / "loss-components.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                model.loss_totals.zero_()

    class StopAfterUpdates(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if state.global_step >= stop_after:
                control.should_save = True
                control.should_training_stop = True

    def save_assets(directory):
        args.processor.save_pretrained(directory)
        write_json(directory / "transfer.json", metadata)

    collator = ContinuationCollator(args.processor, source, FeatureCache(args.feature_root, "teacher-targets"), group, args.prompt, training=True)
    result = run_training(model, rows, collator, save_assets, output, options, metadata, callbacks=[ComponentLoss(), StopAfterUpdates()])
    print(json.dumps(result, indent=2), flush=True)


def evaluate(args, source, group, step):
    directory = args.output / group / "evaluation" / f"step-{step}"
    if (directory / "summary.json").exists():
        return
    checkpoint = args.output / group / "checkpoints" / f"checkpoint-{step}"
    model = load_model(checkpoint)
    model.eval()
    configure_generation(model, args.processor)
    set_cache(model, True)
    collator = TransferCollator(args.processor, source, FeatureCache(args.feature_root, "teacher-targets"), group, args.prompt, training=False)
    session = TransferSession(model, collator, checkpoint)
    summary = {}
    for panel in PANELS:
        manifest = source.manifests[panel]
        metrics = evaluate_rows(session, read_jsonl(manifest), manifest, directory / panel, "correct", 8)
        predictions = read_jsonl(directory / panel / "predictions.jsonl")
        for key in ("teacher_feature_mse", "teacher_feature_cosine"):
            metrics[key] = sum(row[key] for row in predictions) / len(predictions)
        summary[panel] = metrics
        print(f"{group} | step {step} | {panel}: WER {metrics['wer']:.2%}", flush=True)
    write_json(directory / "summary.json", summary)
    del model, session
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--group", choices=GROUPS, required=True)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    args.output = workspace.runs / RUN_NAME
    transfer = workspace.runs / "qwen35-transfer-learning-6400-bf16"
    args.start = transfer / "joint-transfer/model"
    args.ctc_start = workspace.runs / "qwen35-feature-ctc-6400-bf16/visual-predictions/model"
    args.feature_root = workspace.runs / "qwen35-feature-ctc-6400-bf16"
    args.processor = load_processor(args.start)
    args.prompt = read_config(transfer / "joint-transfer/training_config.json")["prompt"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    write_json(args.output / "protocol.json", {"source_study": source.run_name, "initialization": str(args.start), "groups": GROUPS, "training": {"recordings": 6400, "epochs": len(STEPS), "updates": STEPS[-1], "evaluated_steps": STEPS}, "evaluation": source.protocol["evaluation"]})
    for step in STEPS:
        train(args, source, args.group, step)
        evaluate(args, source, args.group, step)


if __name__ == "__main__":
    main()
