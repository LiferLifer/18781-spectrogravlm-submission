import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.datasets import rebase_rows
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json, write_jsonl
from spectrogram_asr.qwen import configure_generation, load_processor, sample_images, set_cache
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training_common import latest_checkpoint

from audio_frontend import AudioSession, feature_file, load_audio_model, token_count
from visual_pretraining import aligned_targets, prepare_cache, read_teacher, restore_pretraining, target_layout, tile_geometry


PANELS = {"train-clean-100": 128, "dev-clean": 500, "dev-other": 500}
CONDITIONS = ("teacher-targets", "visual-predictions")


class ReadoutCache:
    def __init__(self, root):
        self.root = Path(root)
        self.index = read_config(self.root / "index.json")

    def __getitem__(self, uid):
        with np.load(feature_file(self.root, uid)) as saved:
            return torch.from_numpy(saved["features"])


class RawTeacherCache:
    def __init__(self, root, rows):
        self.root = Path(root)
        self.rows = {row["id"]: row for row in rows}

    def __getitem__(self, uid):
        return read_teacher(self.root, self.rows[uid])[0]


@torch.inference_mode()
def prepare(args, source, panels, metadata):
    # whisper target states and image-predicted states of the evaluation recordings, at the target times of each tile
    manifest = args.output / "manifests" / "evaluation.jsonl"
    rows = [row for panel, panel_rows in panels.items() for row in rebase_rows(panel_rows, source.manifests[panel], manifest)]
    write_jsonl(manifest, rows)
    teacher_cache = args.output / "cache" / "teacher-10s"
    teacher_checkpoint = Path(read_config(Path(metadata["teacher_cache"]) / "protocol.json")["teacher_checkpoint"])
    prepare_cache(SimpleNamespace(teacher_checkpoint=teacher_checkpoint, teacher_cache=teacher_cache, audio_root=args.audio_root, cache_batch_size=8), source, rows, purpose="evaluation", manifest=manifest)
    index = {}
    for row in rows:
        _, mask = target_layout(row)
        offset, counts = 0, []
        for tile in row["tiles"]:
            columns = tile["width"] // 16
            counts.append(int(mask[offset : offset + columns].sum()))
            offset += columns
        frames = int(mask.sum())
        index[row["id"]] = {"frames": frames, "audio_tokens": token_count(frames), "valid_positions_per_tile": counts, "geometry": tile_geometry(row).tolist()}
    for condition in CONDITIONS:
        directory = args.output / "cache" / condition
        write_json(directory / "index.json", index)
        model = processor = None
        for number, row in enumerate(rows, 1):
            destination = feature_file(directory, row["id"])
            if destination.exists():
                continue
            _, mask = target_layout(row)
            if condition == "teacher-targets":
                targets, _ = aligned_targets(row, *read_teacher(teacher_cache, row))
                states = targets[mask]
            else:
                if model is None:
                    model = restore_pretraining(args.pretraining_run)
                    processor = load_processor(metadata["model"])
                images, _ = sample_images(row, manifest, source.config)
                inputs = processor.image_processor(images=images, do_resize=False, return_tensors="pt")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model.predict_states(inputs["pixel_values"].cuda(), inputs["image_grid_thw"].cuda())
                states = prediction.float().cpu()[mask]
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, features=states.float().numpy())
            if number % 100 == 0:
                print(f"{condition}: cached {number}/{len(rows)} recordings", flush=True)
        del model, processor
        torch.cuda.empty_cache()


def evaluate(args, source, panels, prompt):
    summary_path = args.output / "summary.json"
    results = read_config(summary_path) if summary_path.exists() else {}
    model = load_audio_model(args.reader_checkpoint).requires_grad_(False).eval()
    processor = load_processor(args.reader_checkpoint)
    configure_generation(model, processor)
    set_cache(model, True)
    for condition in args.conditions:
        if condition == "teacher-raw-10s":
            cache = RawTeacherCache(args.output / "cache" / "teacher-10s", [row for rows in panels.values() for row in rows])
        else:
            cache = ReadoutCache(args.output / "cache" / condition)
        session = AudioSession(model, processor, cache, args.reader_checkpoint, prompt, 192)
        results.setdefault(condition, {})
        for panel, rows in panels.items():
            result = evaluate_rows(session, rows, source.manifests[panel], args.output / condition / panel, "correct", 8)
            results[condition][panel] = result
            write_json(summary_path, results)
            print(f"{condition} | {panel}: WER {result['wer']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--pretraining-run", type=Path)
    parser.add_argument("--reader-checkpoint", type=Path)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conditions", nargs="+", choices=(*CONDITIONS, "teacher-raw-10s"), default=CONDITIONS)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    args.pretraining_run = (args.pretraining_run or workspace.runs / "qwen35-visual-pretraining-6400-bf16" / "native").resolve()
    args.reader_checkpoint = (args.reader_checkpoint or workspace.runs / "qwen35-audio-staged-6400-bf16" / "audio-staged" / "checkpoints" / "checkpoint-1600").resolve()
    args.output = (args.output or workspace.runs / "qwen35-acoustic-readout-bf16").resolve()
    metadata = read_config(args.pretraining_run / "training_config.json")
    prompt = read_config(args.reader_checkpoint / "audio_frontend.json")["prompt"]
    panels = {panel: read_jsonl(source.manifests[panel]) for panel in PANELS}
    write_json(args.output / "protocol.json", {"source_study": source.run_name, "panels": {panel: [row["id"] for row in rows] for panel, rows in panels.items()}, "reader_checkpoint": str(args.reader_checkpoint), "pretraining_checkpoint": latest_checkpoint(args.pretraining_run / "checkpoints"), "visual_read_layer": metadata["read_layer"], "prompt": prompt, "decode": {"dtype": "bfloat16", "batch_size": 8, "max_new_tokens": 192}})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "prepare":
        prepare(args, source, panels, metadata)
    else:
        evaluate(args, source, panels, prompt)


if __name__ == "__main__":
    main()
