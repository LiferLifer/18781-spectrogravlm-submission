import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import Qwen3_5ForConditionalGeneration, TrainerCallback, set_seed

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.audio import load_audio
from spectrogram_asr.io import read_config, read_jsonl, write_json, write_jsonl
from spectrogram_asr.preparation import prepare_variants
from spectrogram_asr.qwen import configure_training, load_processor, sample_images
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training_common import latest_checkpoint, run_training

from audio_frontend import HOP, RATE, WIDTH, WINDOW, recording_path, frame_count


# patch features are read after this vision block
READ_LAYER = 12
# whisper targets at 51.2 per second
TARGET_RATE = 51.2
REPRESENTATIONS = {"E1": {"width": 1024, "height": 256}, "H128": {"width": 1024, "height": 128}, "T2H128": {"width": 2048, "height": 128}, "T4H64": {"width": 4096, "height": 64}}


def pixels_per_second(row):
    return REPRESENTATIONS[row["representation"]]["width"] / 10


def head_geometry(representation, hidden=1024):
    size = REPRESENTATIONS[representation]
    return {"rows": size["height"] // 16, "frames": round(16 * TARGET_RATE / (size["width"] / 10)), "hidden": hidden}


def render_manifests(workspace, source, representation, manifests, workers=32):
    if representation == "E1":
        return dict(manifests)
    config = copy.deepcopy(source.config)
    config["render"]["height"] = REPRESENTATIONS[representation]["height"]
    config["experiments"] = {representation: {"tile_seconds": 10, "width": REPRESENTATIONS[representation]["width"]}}
    return {split: Path(prepare_variants(workspace, manifest, config, (representation,), workers)[representation]) for split, manifest in manifests.items()}


def representation_manifests(workspace, source, representation):
    return render_manifests(workspace, source, representation, {"train": source.train_manifest, **source.manifests})


def tile_geometry(row):
    return np.asarray([[tile[key] for key in ("start", "end", "width", "height", "content_width")] for tile in row["tiles"]], dtype=np.float64)


def cache_path(directory, row):
    return directory / "features" / f"{row['id']}.npz"


def read_teacher(directory, row):
    with np.load(cache_path(directory, row), allow_pickle=False) as saved:
        states, offsets, bounds = saved["states"], saved["offsets"], saved["bounds"]
    return torch.from_numpy(states).float(), offsets, bounds


@torch.inference_mode()
def prepare_cache(args, source, rows, *, purpose="training", manifest=None):
    import whisper
    from whisper.model import AudioEncoder

    manifest = source.train_manifest if manifest is None else manifest
    protocol = {"source_study": source.run_name, f"{purpose}_ids": [row["id"] for row in rows], "teacher_checkpoint": str(args.teacher_checkpoint.resolve())}
    write_json(args.teacher_cache / "protocol.json", protocol)
    encoder, pending, parts = None, [], {}

    def flush():
        nonlocal encoder
        if encoder is None:
            state = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)
            dimensions = tuple(state["dims"][key] for key in ("n_mels", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer"))
            encoder = AudioEncoder(*dimensions)
            encoder.load_state_dict({key.removeprefix("encoder."): value for key, value in state["model_state_dict"].items() if key.startswith("encoder.")})
            encoder.requires_grad_(False).eval().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = encoder(torch.stack([item[3] for item in pending]).cuda())
        for (row, bounds, last, _), states in zip(pending, features):
            record = parts.setdefault(row["id"], {"states": [], "bounds": []})
            valid = frame_count(bounds[1] - bounds[0])
            record["states"].append(states[:valid].to(torch.float16).cpu().numpy())
            record["bounds"].append(bounds)
            if last:
                chunks = record["states"]
                destination = cache_path(args.teacher_cache, row)
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(destination, states=np.concatenate(chunks), offsets=np.cumsum([0, *map(len, chunks)], dtype=np.int64), bounds=np.asarray(record["bounds"], dtype=np.int64), geometry=tile_geometry(row))
                parts.pop(row["id"])
        pending.clear()

    for number, row in enumerate(rows, 1):
        if cache_path(args.teacher_cache, row).exists():
            continue
        waveform = load_audio(recording_path(row, manifest, args.audio_root), RATE)
        for index, tile in enumerate(row["tiles"]):
            begin, end = round(tile["start"] * RATE), round(tile["end"] * RATE)
            audio = waveform[begin:end]
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio, WINDOW), n_mels=80)
            pending.append((row, (begin, end), index == len(row["tiles"]) - 1, mel))
            if len(pending) == args.cache_batch_size:
                flush()
        if number % 100 == 0:
            print(f"Prepared teacher inputs for {number}/{len(rows)} recordings", flush=True)
    if pending:
        flush()
    print(f"Teacher cache ready for {len(rows)} {purpose} recordings: {args.teacher_cache}", flush=True)


def target_layout(row, bounds=None):
    if bounds is None:
        bounds = np.rint(tile_geometry(row)[:, :2] * RATE).astype(np.int64)
    rate = pixels_per_second(row)
    spacing = rate / TARGET_RATE
    frames = round(16 / spacing)
    coordinates, masks = [], []
    for index, tile in enumerate(row["tiles"]):
        columns = tile["width"] // 16
        pixels = torch.arange(columns, dtype=torch.float64)[:, None] * 16
        pixels = pixels + torch.arange(frames, dtype=torch.float64)[None, :] * spacing + spacing / 2
        times = tile["start"] + pixels / rate
        start, end = bounds[index] / RATE
        positions = (times - start) * RATE / HOP
        lower, upper = positions.floor().long(), positions.ceil().long()
        valid_frames = frame_count(int(bounds[index, 1] - bounds[index, 0]))
        mask = (pixels < tile["content_width"]) & (times >= start) & (times < min(tile["end"], end)) & (lower >= 0) & (upper < valid_frames)
        coordinates.append(positions)
        masks.append(mask)
    mask = torch.cat(masks)
    return coordinates, mask


def aligned_targets(row, states, offsets, bounds):
    coordinates, mask = target_layout(row, bounds)
    targets = []
    for index, positions in enumerate(coordinates):
        teacher = states[int(offsets[index]) : int(offsets[index + 1])]
        lower, upper = positions.floor().long(), positions.ceil().long()
        weight = (positions - lower).float().unsqueeze(-1)
        lower = lower.clamp(0, len(teacher) - 1)
        upper = upper.clamp(0, len(teacher) - 1)
        values = teacher[lower] * (1 - weight) + teacher[upper] * weight
        targets.append(F.layer_norm(values, (WIDTH,)))
    return torch.cat(targets), mask


class PretrainingCollator:
    def __init__(self, processor, source, teacher_cache, manifest=None):
        self.processor, self.source, self.teacher_cache = processor, source, teacher_cache
        self.manifest = manifest or source.train_manifest

    def __call__(self, rows):
        row = rows[0]
        images, _ = sample_images(row, self.manifest, self.source.config)
        inputs = self.processor.image_processor(images=images, do_resize=False, return_tensors="pt")
        targets, mask = aligned_targets(row, *read_teacher(self.teacher_cache, row))
        return {"pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"], "targets": targets, "target_mask": mask}


def frequency_columns(hidden, grid_thw):
    columns, offset = [], 0
    for frames, height, width in grid_thw.tolist():
        count = height * width
        grid = hidden[offset : offset + count].reshape(height // 2, width // 2, 2, 2, WIDTH)
        grid = grid.permute(0, 2, 1, 3, 4).reshape(height, width, WIDTH)
        columns.append(grid.permute(1, 0, 2).reshape(width, height * WIDTH))
        offset += count
    return torch.cat(columns)


class VisualPretraining(nn.Module):
    accepts_loss_kwargs = False

    def __init__(self, visual, read_layer, geometry=None):
        super().__init__()
        self.visual, self.read_layer = visual, read_layer
        self.geometry = geometry or head_geometry("E1")
        rows, frames, hidden = (self.geometry[key] for key in ("rows", "frames", "hidden"))
        self.patch_norm = nn.LayerNorm(WIDTH)
        self.prediction_head = nn.Sequential(nn.Linear(rows * WIDTH, hidden), nn.GELU(), nn.Linear(hidden, frames * WIDTH))

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.visual.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def predict_states(self, pixel_values, image_grid_thw):
        outputs = self.visual(pixel_values, grid_thw=image_grid_thw, output_hidden_states=True)
        hidden = self.patch_norm(outputs.hidden_states[self.read_layer])
        return self.prediction_head(frequency_columns(hidden, image_grid_thw)).reshape(-1, self.geometry["frames"], WIDTH)

    def forward(self, pixel_values, image_grid_thw, targets, target_mask):
        prediction = self.predict_states(pixel_values, image_grid_thw)
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            loss = F.mse_loss(prediction.float()[target_mask], targets.float()[target_mask])
        return {"loss": loss}


def restore_pretraining(output, device="cuda"):
    output = Path(output)
    metadata = read_config(output / "training_config.json")
    checkpoint = latest_checkpoint(output / "checkpoints")
    base = Qwen3_5ForConditionalGeneration.from_pretrained(metadata["model"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = VisualPretraining(base.model.visual, metadata["read_layer"])
    del base
    model, _ = configure_training(model, "vision")
    model.load_state_dict(load_file(str(Path(checkpoint) / "model.safetensors")))
    return model.requires_grad_(False).eval().to(device)


def adapted_key(name, read_layer):
    return name.startswith(("patch_embed.", "pos_embed.")) or (name.startswith("blocks.") and int(name.split(".")[1]) < read_layer)


def export_vision(output):
    metadata = read_config(output / "training_config.json")
    checkpoint = latest_checkpoint(output / "checkpoints")
    updates = metadata["training"]["max_steps"]
    weights = {}
    with safe_open(str(Path(checkpoint) / "model.safetensors"), framework="pt", device="cpu") as saved:
        for key in saved.keys():
            if key.startswith("visual.") and adapted_key(key.removeprefix("visual."), metadata["read_layer"]):
                weights[key.removeprefix("visual.")] = saved.get_tensor(key)
    directory = output / "export"
    directory.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(directory / "vision.safetensors"))
    write_json(directory / "pretraining.json", {"model": metadata["model"], "read_layer": metadata["read_layer"], "updates": updates, "training": metadata["training"]})
    print(f"Exported visual weights: {directory}", flush=True)


@torch.inference_mode()
def evaluate(args, source, training_rows):
    metadata = read_config(args.output / "training_config.json")
    checkpoint = latest_checkpoint(args.output / "checkpoints")
    step = read_config(Path(checkpoint) / "trainer_state.json")["global_step"]
    teacher_cache = Path(metadata["teacher_cache"])
    panel_manifest = source.manifests["train-clean-100"]
    panel_ids = [row["id"] for row in read_jsonl(panel_manifest)]
    by_id = {row["id"]: row for row in training_rows}
    rows = [by_id[uid] for uid in panel_ids]
    buckets = {}
    for row in rows:
        shape = tuple((tile["width"], tile["height"]) for tile in row["tiles"])
        buckets.setdefault(shape, []).append(row["id"])
    donors = {}
    for ids in buckets.values():
        if len(ids) > 1:
            ids.sort()
            donors.update({uid: ids[(index + 1) % len(ids)] for index, uid in enumerate(ids)})

    directory = args.output / "evaluation" / f"step-{step}"
    summary = {"checkpoint": checkpoint, "step": step, "panel_manifest": str(panel_manifest), "teacher_cache": str(teacher_cache), "panel_recordings": len(rows), "shape_matched_recordings": len(donors)}
    records = []
    if donors:
        set_seed(source.protocol["seed"])
        model = restore_pretraining(args.output)
        processor = load_processor(metadata["model"])
        collator = PretrainingCollator(processor, source, teacher_cache)
    for row in rows:
        record = {"id": row["id"], "duration": row["duration"], "image_shapes": [[tile["width"], tile["height"]] for tile in row["tiles"]], "content_widths": [tile["content_width"] for tile in row["tiles"]]}
        if row["id"] not in donors:
            records.append({**record, "status": "excluded_no_same_shape_recording"})
            continue
        donor = by_id[donors[row["id"]]]
        batch = collator([row])
        _, donor_mask = aligned_targets(donor, *read_teacher(teacher_cache, donor))
        common_mask = batch["target_mask"] & donor_mask
        record.update({"donor_id": donor["id"], "donor_duration": donor["duration"], "donor_content_widths": [tile["content_width"] for tile in donor["tiles"]], "original_valid_target_positions": int(batch["target_mask"].sum()), "donor_valid_target_positions": int(donor_mask.sum()), "common_valid_target_positions": int(common_mask.sum())})
        if not common_mask.any():
            records.append({**record, "status": "excluded_no_common_valid_positions"})
            continue
        batch["target_mask"] = common_mask
        batch = {key: value.cuda() for key, value in batch.items()}
        donor_images, _ = sample_images(donor, source.train_manifest, source.config)
        replacement = processor.image_processor(images=donor_images, do_resize=False, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            correct = float(model(**batch)["loss"])
            batch["pixel_values"] = replacement["pixel_values"].cuda()
            mismatched = float(model(**batch)["loss"])
        records.append({**record, "status": "paired", "correct_mse": correct, "mismatched_mse": mismatched, "mismatched_minus_correct_mse": mismatched - correct})
    paired = [record for record in records if record["status"] == "paired"]
    summary["paired_recordings"] = len(paired)
    summary["excluded_recordings"] = len(rows) - len(paired)
    for key in ("correct_mse", "mismatched_mse", "mismatched_minus_correct_mse"):
        summary[f"mean_{key}"] = float(np.mean([record[key] for record in paired])) if paired else None
    summary["correct_lower_mse_recordings"] = sum(record["correct_mse"] < record["mismatched_mse"] for record in paired)
    summary["equal_mse_recordings"] = sum(record["correct_mse"] == record["mismatched_mse"] for record in paired)
    write_jsonl(directory / "per-recording.jsonl", records)
    write_json(directory / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def train(args, source, rows, manifest):
    checkpoint = latest_checkpoint(args.output / "checkpoints")
    if checkpoint and read_config(Path(checkpoint) / "trainer_state.json")["global_step"] >= args.stop_after:
        if read_config(Path(checkpoint) / "trainer_state.json")["global_step"] >= args.updates:
            export_vision(args.output)
        print(f"Requested progress already saved: {checkpoint}", flush=True)
        return
    set_seed(source.protocol["seed"])
    base = Qwen3_5ForConditionalGeneration.from_pretrained(source.protocol["model"], dtype=torch.bfloat16, attn_implementation="sdpa")
    geometry = head_geometry(args.representation, args.head_width)
    model = VisualPretraining(base.model.visual, READ_LAYER, geometry)
    del base
    model, _ = configure_training(model, "vision")
    for block in model.visual.blocks[READ_LAYER:]:
        block.requires_grad_(False)
    model.patch_norm.requires_grad_(True)
    model.prediction_head.requires_grad_(True)
    model.cuda()
    processor = load_processor(source.protocol["model"])
    options = {"device": "cuda", "dtype": "bfloat16", "epochs": args.epochs, "max_steps": args.updates, "batch_size": 1, "gradient_accumulation": 8, "learning_rate": 1e-4, "component_learning_rates": {"vision": args.vision_learning_rate}, "warmup_ratio": 0.03, "weight_decay": 0.01, "gradient_checkpointing": True, "save_steps": 200, "save_total_limit": 1, "logging_steps": 25, "workers": args.workers, "seed": source.protocol["seed"]}
    metadata = {"model": source.protocol["model"], "source_study": source.run_name, "manifest": str(manifest), "read_layer": READ_LAYER, "representation": {"name": args.representation, **REPRESENTATIONS[args.representation], "tile_seconds": 10}, "teacher_cache": str(args.teacher_cache), "target": f"{geometry['frames']} ordered times per patch column at {TARGET_RATE} per second; interpolate valid teacher states then LayerNorm", "head_geometry": geometry, "training": options, "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)}

    class StopAfterUpdates(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if state.global_step >= args.stop_after:
                control.should_save = True
                control.should_training_stop = True

    result = run_training(model, rows, PretrainingCollator(processor, source, args.teacher_cache, manifest), lambda directory: write_json(directory / "pretraining.json", metadata), args.output, options, metadata, callbacks=[StopAfterUpdates()])
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] == "completed":
        export_vision(args.output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["cache", "render", "train", "evaluate", "export"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-batch-size", type=int, default=8)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="E1")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--vision-learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-width", type=int, default=1024)
    args = parser.parse_args()
    args.updates = args.epochs * 800
    args.stop_after = args.stop_after or args.updates
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    rows = read_jsonl(source.train_manifest)
    args.teacher_cache = (args.teacher_cache or workspace.feature_cache / "whisper-small-10s-6400").resolve()
    args.output = (args.output or workspace.runs / "qwen35-visual-pretraining-6400-bf16" / "native").resolve()
    if args.command == "export":
        export_vision(args.output)
        return
    if args.command == "render":
        for split, manifest in representation_manifests(workspace, source, args.representation).items():
            print(f"{args.representation} {split}: {manifest}", flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "cache":
        prepare_cache(args, source, rows)
    elif args.command == "evaluate":
        evaluate(args, source, rows)
    else:
        manifest = representation_manifests(workspace, source, args.representation)["train"]
        train(args, source, read_jsonl(manifest), manifest)


if __name__ == "__main__":
    main()
