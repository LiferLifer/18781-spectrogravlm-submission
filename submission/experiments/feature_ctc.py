import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import TrainerCallback, set_seed

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json
from spectrogram_asr.metrics import basic_normalize, edit_counts
from spectrogram_asr.qwen import load_processor, sample_images
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training_common import latest_checkpoint, run_training

from audio_frontend import WIDTH, feature_file
from visual_pretraining import aligned_targets, cache_path, read_teacher, restore_pretraining, target_layout


CONDITIONS = ("visual-predictions", "teacher-targets")
PANELS = ("train-clean-100", "dev-clean", "dev-other")
VOCABULARY = ["<blank>", " ", "'", *"abcdefghijklmnopqrstuvwxyz", *"0123456789"]
CHARACTERS = {character: index for index, character in enumerate(VOCABULARY)}


def character_ids(text):
    return [CHARACTERS[character] for character in basic_normalize(text)]


class FeatureCache:
    def __init__(self, root, condition):
        self.root = Path(root)
        self.condition = condition
        self.index = read_config(self.root / "feature-index.json")

    def __getitem__(self, uid):
        record = self.index[uid]
        if self.condition == "visual-predictions":
            with np.load(record["visual_features"]) as saved:
                states = torch.from_numpy(saved["features"].astype(np.float32))
        else:
            row = record["row"]
            targets, mask = aligned_targets(row, *read_teacher(Path(record["teacher_cache"]), row))
            states = targets[mask]
        # both conditions are rounded to fp16, the precision of the stored image predictions
        return states.to(torch.float16).float()


@torch.inference_mode()
def prepare(args, source):
    metadata = read_config(args.pretraining_run / "training_config.json")
    train_teacher = Path(metadata["teacher_cache"])
    eval_teacher = args.readout_run / "cache" / "teacher-10s"
    prior_visual = args.readout_run / "cache" / "visual-predictions"
    training_rows = read_jsonl(source.train_manifest)
    recordings = {row["id"]: (row, source.train_manifest) for row in training_rows}
    for panel in PANELS:
        manifest = source.manifests[panel]
        for row in read_jsonl(manifest):
            recordings.setdefault(row["id"], (row, manifest))

    model = processor = None
    index = {}
    started = time.perf_counter()
    for number, (uid, (row, manifest)) in enumerate(recordings.items(), 1):
        teacher = train_teacher if cache_path(train_teacher, row).exists() else eval_teacher
        _, mask = target_layout(row)
        frames = int(mask.sum())
        target = character_ids(row["text"])
        destination = feature_file(prior_visual, uid)
        if not destination.exists():
            destination = feature_file(args.output / "cache" / "visual-predictions", uid)
            if not destination.exists():
                if model is None:
                    model = restore_pretraining(args.pretraining_run)
                    processor = load_processor(metadata["model"])
                images, _ = sample_images(row, manifest, source.config)
                batch = processor.image_processor(images=images, do_resize=False, return_tensors="pt")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model.predict_states(batch["pixel_values"].cuda(), batch["image_grid_thw"].cuda())
                states = prediction.float().cpu()[mask].to(torch.float16).numpy()
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(destination, features=states)
        index[uid] = {"row": row, "frames": frames, "teacher_cache": str(teacher), "visual_features": str(destination), "target_characters": len(target)}
        if number % 100 == 0 or number == len(recordings):
            print(f"Prepared {number}/{len(recordings)} recordings", flush=True)
    write_json(args.output / "feature-index.json", index)
    write_json(args.output / "preparation.json", {"recordings": len(index), "seconds": time.perf_counter() - started})


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, groups=8)
        self.gate = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(0.08)

    def forward(self, states, valid):
        hidden = self.norm(states).masked_fill(~valid, 0)
        hidden = self.conv(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = F.glu(self.gate(F.gelu(hidden)), dim=-1)
        return (states + self.dropout(self.output(hidden))).masked_fill(~valid, 0)


class FeatureCTC(nn.Module):
    accepts_loss_kwargs = False

    def __init__(self, width=256):
        super().__init__()
        self.input_norm = nn.LayerNorm(WIDTH)
        self.input_projection = nn.Linear(WIDTH, width)
        self.blocks = nn.ModuleList(TemporalBlock(width, dilation) for dilation in (1, 2, 4, 8, 1, 2))
        self.output_norm = nn.LayerNorm(width)
        self.characters = nn.Linear(width, len(VOCABULARY))

    def forward(self, features, input_lengths, labels=None, target_lengths=None):
        valid = (torch.arange(features.shape[1], device=features.device)[None, :] < input_lengths[:, None]).unsqueeze(-1)
        states = self.input_projection(self.input_norm(features)).masked_fill(~valid, 0)
        for block in self.blocks:
            states = block(states, valid)
        logits = self.characters(self.output_norm(states))
        result = {"logits": logits}
        if labels is not None:
            with torch.autocast(device_type=logits.device.type, enabled=False):
                log_probabilities = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
                result["loss"] = F.ctc_loss(log_probabilities, labels, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=False)
        return result


class CTCCollator:
    def __init__(self, cache, training=True):
        self.cache, self.training = cache, training

    def __call__(self, rows):
        states = [self.cache[row["id"]] for row in rows]
        batch = {"features": nn.utils.rnn.pad_sequence(states, batch_first=True), "input_lengths": torch.tensor([len(value) for value in states])}
        if self.training:
            targets = [character_ids(row["text"]) for row in rows]
            batch["labels"] = torch.tensor([token for target in targets for token in target])
            batch["target_lengths"] = torch.tensor([len(target) for target in targets])
        return batch


def train(args, source, condition, stop_after):
    cache = FeatureCache(args.output, condition)
    rows = read_jsonl(source.train_manifest)
    output = args.output / condition
    checkpoint = latest_checkpoint(output / "checkpoints")
    if checkpoint and read_config(Path(checkpoint) / "trainer_state.json")["global_step"] >= stop_after:
        return
    set_seed(source.protocol["seed"])
    model = FeatureCTC().cuda()
    updates = args.epochs * len(rows) // args.batch_size
    options = {"device": "cuda", "dtype": "bfloat16", "epochs": args.epochs, "batch_size": args.batch_size, "gradient_accumulation": 1, "max_steps": updates, "learning_rate": 1e-3, "warmup_ratio": 0.05, "weight_decay": 0.01, "gradient_checkpointing": False, "save_steps": 400, "save_total_limit": 1, "logging_steps": 25, "workers": args.workers, "seed": source.protocol["seed"]}
    architecture = {"input_dimensions": WIDTH, "hidden_dimensions": 256, "dilations": [1, 2, 4, 8, 1, 2], "kernel_size": 5, "vocabulary": VOCABULARY, "blank_id": 0}

    class StopAfterUpdates(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if state.global_step >= stop_after:
                control.should_save = True
                control.should_training_stop = True

    metadata = {"condition": condition, "source_study": source.run_name, "architecture": architecture, "training": options}
    result = run_training(model, rows, CTCCollator(cache), lambda directory: write_json(directory / "feature_ctc.json", architecture), output, options, metadata, callbacks=[StopAfterUpdates()])
    print(json.dumps(result, indent=2), flush=True)


class CTCSession:
    def __init__(self, model, cache, checkpoint):
        self.model, self.cache = model, cache
        self.collator = CTCCollator(cache, training=False)
        self.config = {"prompt": None}
        self.metadata = {"checkpoint": str(checkpoint), "condition": cache.condition, "dtype": "bfloat16", "vocabulary": VOCABULARY}

    @torch.inference_mode()
    def predict_batch(self, rows, manifest, control, donor_pool=None):
        batch = {name: tensor.cuda() for name, tensor in self.collator(rows).items()}
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(**batch)["logits"]
        paths = logits.argmax(dim=-1).cpu()
        lengths = batch["input_lengths"].tolist()
        elapsed = time.perf_counter() - started
        results = []
        for row, path, length in zip(rows, paths, lengths):
            collapsed = torch.unique_consecutive(path[:length]).tolist()
            prediction = "".join(VOCABULARY[token] for token in collapsed if token != 0)
            results.append({"id": row["id"], "prediction": " ".join(prediction.split()), "elapsed_seconds": elapsed / len(rows)})
        return results


def evaluate(args, source, condition, step):
    output = args.output / condition
    summary_path = output / "evaluation" / f"step-{step}" / "summary.json"
    if summary_path.exists():
        return
    checkpoint = output / "checkpoints" / f"checkpoint-{step}"
    model = FeatureCTC().cuda()
    model.load_state_dict(load_file(str(checkpoint / "model.safetensors")))
    model.eval()
    session = CTCSession(model, FeatureCache(args.output, condition), checkpoint)
    summary = {}
    for panel in PANELS:
        manifest = source.manifests[panel]
        rows = read_jsonl(manifest)
        directory = output / "evaluation" / f"step-{step}" / panel
        metrics = evaluate_rows(session, rows, manifest, directory, "correct", args.batch_size)
        predictions = {row["id"]: row["prediction"] for row in read_jsonl(directory / "predictions.jsonl")}
        character_errors = character_count = 0
        for row in rows:
            reference = basic_normalize(row["text"]).replace(" ", "")
            hypothesis = basic_normalize(predictions[row["id"]]).replace(" ", "")
            counts = edit_counts(" ".join(reference), " ".join(hypothesis))
            character_count += counts["reference_words"]
            character_errors += sum(counts[key] for key in ("substitutions", "deletions", "insertions"))
        details = read_config(directory / "metrics.json")["per_utterance"]
        metrics.update({"cer": character_errors / character_count, "reference_characters": character_count, "character_errors": character_errors, "correct_words": metrics["reference_words"] - metrics["substitutions"] - metrics["deletions"], "exact_transcripts": sum(row["reference"] == row["prediction"] for row in details)})
        summary[panel] = metrics
        print(f"{condition} | {panel}: WER {metrics['wer']:.2%}, CER {metrics['cer']:.2%}", flush=True)
    write_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "train", "evaluate", "run"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--pretraining-run", type=Path)
    parser.add_argument("--readout-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    args.output = (args.output or workspace.runs / "qwen35-feature-ctc-6400-bf16").resolve()
    args.pretraining_run = (args.pretraining_run or workspace.runs / "qwen35-visual-pretraining-6400-bf16" / "native").resolve()
    args.readout_run = (args.readout_run or workspace.runs / "qwen35-acoustic-readout-bf16").resolve()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    training_rows = read_jsonl(source.train_manifest)
    updates = args.epochs * len(training_rows) // args.batch_size
    protocol = {"source_study": source.run_name, "training_ids": [row["id"] for row in training_rows], "panels": source.protocol["evaluation"]["panels"], "visual_pretraining": str(args.pretraining_run), "readout_run": str(args.readout_run), "training": {"epochs": args.epochs, "batch_size": args.batch_size, "updates": updates}}
    write_json(args.output / "protocol.json", protocol)
    if args.command in ("prepare", "run"):
        prepare(args, source)
    if args.command == "prepare":
        return
    steps = [args.stop_after] if args.stop_after is not None else [updates // 2, updates]
    if args.command == "evaluate" and args.stop_after is None:
        steps = [updates]
    for condition in args.conditions:
        for step in steps:
            if args.command in ("train", "run"):
                train(args, source, condition, step)
            if args.command in ("evaluate", "run"):
                evaluate(args, source, condition, step)


if __name__ == "__main__":
    main()
