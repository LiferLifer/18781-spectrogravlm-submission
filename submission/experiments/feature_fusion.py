import argparse
import json
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import TrainerCallback, set_seed

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json
from spectrogram_asr.qwen import configure_generation, configure_training, load_processor, set_cache
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training import export_completed_checkpoint
from spectrogram_asr.training_common import latest_checkpoint, run_training

from audio_frontend import AudioPrefixQwen, PROMPT, WIDTH, audio_batch, frame_windows, generate_batch
from feature_ctc import FeatureCache, PANELS


CONDITIONS = ("visual-predictions", "teacher-targets", "audio+visual")
IMAGE_CONTROLS = ("correct", "mismatched")


def image_residual(width):
    layer = torch.nn.Linear(width, width, bias=False)
    torch.nn.init.zeros_(layer.weight)
    return layer


class FusionPrefixQwen(AudioPrefixQwen):
    # with audio+visual inputs, the image-predicted states enter through a zero-initialized residual projection
    def __init__(self, config):
        super().__init__(config)
        if config.feature_fusion["condition"] == "audio+visual":
            self.model.visual.merger.image_residual = image_residual(config.vision_config.hidden_size)

    def audio_inputs(self, input_ids, attention_mask, audio_windows):
        if self.config.feature_fusion["condition"] == "audio+visual":
            residual = self.model.visual.merger.image_residual
            paired = audio_windows.to(next(residual.parameters()))
            teacher, visual = paired.chunk(2, dim=-1)
            audio_windows = teacher + residual(visual)
        return super().audio_inputs(input_ids, attention_mask, audio_windows)


def load_model(checkpoint, condition=None, *, initialize=False, device="cuda", dtype=torch.bfloat16):
    model = FusionPrefixQwen.from_pretrained(checkpoint, dtype=dtype, attn_implementation="sdpa")
    if initialize:
        model.config.feature_fusion = {"condition": condition}
        if condition == "audio+visual":
            model.model.visual.merger.image_residual = image_residual(WIDTH)
    return model.to(device)


class ImageFeatureDonors:
    def __init__(self, cache):
        self.cache = cache
        self.by_frames = defaultdict(list)
        for uid, record in sorted(cache.index.items()):
            self.by_frames[record["frames"]].append(uid)

    def replace(self, uid):
        target_frames = self.cache.index[uid]["frames"]
        source_frames = target_frames
        candidates = [donor for donor in self.by_frames[target_frames] if donor != uid]
        if not candidates:
            source_frames = min((frames for frames in self.by_frames if frames != target_frames), key=lambda frames: (abs(frames - target_frames), frames))
            candidates = self.by_frames[source_frames]
        donor = candidates[bisect_right(candidates, uid) % len(candidates)]
        states = self.cache[donor]
        if source_frames != target_frames:
            states = F.interpolate(states.T.unsqueeze(0), size=target_frames, mode="linear", align_corners=False).squeeze(0).T
        return states, {"source_id": donor, "source_frames": source_frames, "target_frames": target_frames, "interpolation": "linear" if source_frames != target_frames else "none"}


class FeatureCollator:
    def __init__(self, processor, feature_root, condition, prompt=PROMPT):
        self.processor, self.condition, self.prompt = processor, condition, prompt
        self.primary = FeatureCache(feature_root, "teacher-targets" if condition == "audio+visual" else condition)
        self.visual = FeatureCache(feature_root, "visual-predictions") if condition == "audio+visual" else None

    def batch(self, rows, *, training, image_features=None):
        primary = [self.primary[row["id"]] for row in rows]
        if image_features is not None and self.condition == "visual-predictions":
            primary = image_features
        batch = audio_batch(self.processor, rows, primary, self.prompt, training=training)
        if self.visual is not None:
            visual = image_features if image_features is not None else [self.visual[row["id"]] for row in rows]
            visual_windows = torch.cat([frame_windows(states) for states in visual])
            batch["audio_windows"] = torch.cat((batch["audio_windows"], visual_windows), dim=-1)
        return batch

    def __call__(self, rows):
        return self.batch(rows, training=True)


def train(args, source, condition):
    output = args.output / condition
    processor = load_processor(args.reader_checkpoint)
    checkpoint = latest_checkpoint(output / "checkpoints")
    if checkpoint and read_config(Path(checkpoint) / "trainer_state.json")["global_step"] >= args.stop_after:
        export_completed_checkpoint(output, checkpoint, processor.save_pretrained)
        return

    set_seed(source.protocol["seed"])
    model = load_model(args.reader_checkpoint, condition, initialize=True)
    model, parameters = configure_training(model, "llm+merger")
    configure_generation(model, processor)
    set_cache(model, False)
    rows = read_jsonl(source.train_manifest)
    collator = FeatureCollator(processor, args.feature_root, condition, args.prompt)
    options = {"device": "cuda", "dtype": "bfloat16", "epochs": 1, "max_steps": 800, "batch_size": 1, "gradient_accumulation": 8, "learning_rate": 1e-5, "component_learning_rates": {"merger": 1e-4}, "warmup_ratio": 0.03, "weight_decay": 0.01, "save_steps": 200, "save_total_limit": 1, "logging_steps": 25, "workers": args.workers, "seed": source.protocol["seed"]}
    metadata = {"condition": condition, "model": str(args.reader_checkpoint), "manifest": str(source.train_manifest), "source_study": source.run_name, "feature_root": str(args.feature_root), "prompt": args.prompt, "training": options, "parameters": parameters}

    class StopAfterUpdates(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if state.global_step >= args.stop_after:
                control.should_save = True
                control.should_training_stop = True

    def save_assets(directory):
        processor.save_pretrained(directory)
        write_json(Path(directory) / "feature_fusion.json", {"condition": condition, "feature_root": str(args.feature_root), "prompt": args.prompt})

    result = run_training(model, rows, collator, save_assets, output, options, metadata, callbacks=[StopAfterUpdates()])
    print(json.dumps(result, indent=2), flush=True)


class FeatureSession:
    def __init__(self, model, processor, collator, checkpoint, feature_root, image_control="correct"):
        self.model, self.processor, self.collator = model, processor, collator
        self.image_control = image_control
        self.donors = None
        self.config = {"prompt": collator.prompt}
        self.metadata = {"model": str(checkpoint), "condition": collator.condition, "features": str(feature_root), "dtype": "bfloat16", "max_new_tokens": 192, "image_control": image_control}
        if image_control == "mismatched":
            visual_cache = collator.visual if collator.condition == "audio+visual" else collator.primary
            self.donors = ImageFeatureDonors(visual_cache)

    @torch.inference_mode()
    def predict_batch(self, rows, manifest, control, donor_pool=None):
        replacements = [self.donors.replace(row["id"]) for row in rows] if self.donors else None
        batch = self.collator.batch(rows, training=False, image_features=[states for states, _ in replacements] if replacements else None)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = generate_batch(self.model, self.processor, batch, max_new_tokens=192)
        elapsed = time.perf_counter() - started
        results = [{"id": row["id"], **prediction, "elapsed_seconds": elapsed / len(rows)} for row, prediction in zip(rows, predictions)]
        if replacements is not None:
            for result, (_, donor) in zip(results, replacements):
                result["image_donor"] = donor
        return results


def evaluate(args, source, condition, image_control="correct"):
    output = args.output / condition
    directory = output / "evaluation" / f"step-{args.stop_after}"
    if image_control != "correct":
        directory = directory / "image-controls" / image_control
    summary_path = directory / "summary.json"
    if summary_path.exists():
        return
    checkpoint = output / "checkpoints" / f"checkpoint-{args.stop_after}"
    model = load_model(checkpoint, condition).eval()
    processor = load_processor(checkpoint)
    configure_generation(model, processor)
    set_cache(model, True)
    collator = FeatureCollator(processor, args.feature_root, condition, args.prompt)
    session = FeatureSession(model, processor, collator, checkpoint, args.feature_root, image_control)
    summary = {}
    for panel in PANELS:
        manifest = source.manifests[panel]
        rows = read_jsonl(manifest)
        metrics = evaluate_rows(session, rows, manifest, directory / panel, image_control, 8)
        summary[panel] = metrics
        print(f"{condition} | {panel} | {image_control}: WER {metrics['wer']:.2%}", flush=True)
    write_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "evaluate", "run"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--reader-checkpoint", type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--image-controls", nargs="+", choices=IMAGE_CONTROLS, default=("correct",))
    parser.add_argument("--stop-after", type=int, default=800)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    args.reader_checkpoint = (args.reader_checkpoint or workspace.runs / "qwen35-audio-staged-6400-bf16/audio-staged/checkpoints/checkpoint-1600").resolve()
    args.feature_root = (args.feature_root or workspace.runs / "qwen35-feature-ctc-6400-bf16").resolve()
    args.output = (args.output or workspace.runs / "qwen35-feature-fusion-6400-bf16").resolve()
    args.prompt = read_config(args.reader_checkpoint / "audio_frontend.json")["prompt"]
    protocol = {"source_study": source.run_name, "reader_checkpoint": str(args.reader_checkpoint), "feature_root": str(args.feature_root), "conditions": list(CONDITIONS), "training": {"recordings": 6400, "epochs": 1, "updates": 800, "batch_size": 1, "gradient_accumulation": 8}, "evaluation": {"panels": source.protocol["evaluation"]["panels"], "batch_size": 8, "max_new_tokens": 192}}
    write_json(args.output / "protocol.json", protocol)
    for condition in args.conditions:
        if args.command in ("train", "run"):
            train(args, source, condition)
        if args.command in ("evaluate", "run"):
            for image_control in args.image_controls:
                evaluate(args, source, condition, image_control)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
