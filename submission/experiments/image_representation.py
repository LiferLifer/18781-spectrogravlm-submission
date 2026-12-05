import argparse
import copy
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.audio import load_audio
from spectrogram_asr.datasets import rebase_rows
from spectrogram_asr.features import log_mel
from spectrogram_asr.io import read_config, read_jsonl, resolve_path, write_json, write_jsonl
from spectrogram_asr.storage import Workspace


PIXELS_PER_SECOND = 102.4
# same trainable parts and learning rates as this group of the tiled-image study
REFERENCE_GROUP = "vision-last4-language-1e-5"
REPRESENTATIONS = {"whole-h256-mel128": {"height": 256, "n_mels": 128}, "whole-h128-mel80": {"height": 128, "n_mels": 80}}


def whole_image(db, duration, config):
    # one image per recording at the time scale of the tiles; the alignment padding repeats the last column
    width = math.ceil(duration * PIXELS_PER_SECOND - 1e-9)
    height = config["render"]["height"]
    alignment = config["render"]["alignment"]
    padded_width = math.ceil(width / alignment) * alignment
    lower, upper = config["audio"]["db_min"], config["audio"]["db_max"]
    gray = np.rint(np.clip((db - lower) / (upper - lower), 0, 1) * 255).astype(np.uint8)
    resized = Image.fromarray(np.flipud(gray)).resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.pad(np.asarray(resized), ((0, 0), (0, padded_width - width)), mode="edge")
    tile = {"start": 0.0, "end": duration, "width": padded_width, "height": height, "content_width": width, "padding_right": padded_width - width, "expected_visual_tokens": padded_width * height // (32 * 32)}
    return Image.fromarray(pixels).convert("RGB"), tile


def render_recording(row, config, directory):
    audio = load_audio(row["audio"], config["audio"]["sample_rate"])
    db, duration = log_mel(audio, config["audio"]["sample_rate"], config["audio"])
    image, tile = whole_image(db, duration, config)
    destination = directory / f"{row['id']}.png"
    image.save(destination)
    return {**row, "duration": duration, "representation": "E1", "tiles": [{**tile, "image": str(destination)}], "expected_visual_tokens": tile["expected_visual_tokens"]}


class ImageRepresentationStudy(AdaptationStudy):
    def __init__(self, workspace, group, source_run, device="cuda"):
        self.group = group
        self.source = AdaptationStudy(workspace, source_run, device).load()
        super().__init__(workspace, f"qwen35-{group}-6400-bf16", device)

    def prepare(self, workers=4):
        if (self.root / "protocol.json").is_file():
            return self.load()
        specification = REPRESENTATIONS[self.group]
        config = copy.deepcopy(self.source.config)
        config["audio"]["n_mels"] = specification["n_mels"]
        config["render"]["height"] = specification["height"]
        source_manifests = {"train": self.source.train_manifest, **self.source.manifests}
        source_rows = {panel: read_jsonl(path) for panel, path in source_manifests.items()}
        recordings = {}
        for panel, rows in source_rows.items():
            for row in rows:
                recordings[row["id"]] = {**row, "audio": str(resolve_path(row["audio"], source_manifests[panel]))}
        longest = max(row["duration"] for row in recordings.values())
        width = math.ceil(longest * PIXELS_PER_SECOND / 32) * 32
        config["experiments"]["E1"].update(width=width, tile_seconds=width / PIXELS_PER_SECOND)
        images = self.root / "images"
        images.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            rendered = {row["id"]: row for row in pool.map(lambda row: render_recording(row, config, images), recordings.values())}
        for panel, rows in source_rows.items():
            name = "train.jsonl" if panel == "train" else f"eval-{panel}.jsonl"
            destination = self.root / "manifests" / name
            write_jsonl(destination, rebase_rows([rendered[row["id"]] for row in rows], destination, destination))
        # the updates group the same recordings as the tiled-image run
        sampler = self.root / "manifests/sampler-reference.jsonl"
        write_jsonl(sampler, rebase_rows(source_rows["train"], self.source.train_manifest, sampler))
        protocol = copy.deepcopy(self.source.protocol)
        protocol["groups"] = {self.group: self.source.protocol["groups"][REFERENCE_GROUP]}
        protocol["source_study"] = {"run_name": self.source.run_name, "group": REFERENCE_GROUP}
        protocol["representation"] = {**specification, "pixels_per_second": PIXELS_PER_SECOND}
        write_json(self.root / "representation.json", config)
        write_json(self.root / "protocol.json", protocol)
        return self.load()

    def training_command(self, name, step):
        return super().training_command(name, step) + ["--sampler-manifest", str(self.root / "manifests/sampler-reference.jsonl")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list(REPRESENTATIONS), default=list(REPRESENTATIONS))
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, nargs="+", default=[800, 1600])
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    for group in args.groups:
        study = ImageRepresentationStudy(workspace, group, args.source_run, args.device)
        study.prepare(args.workers)
        study.run([group], args.steps, evaluate_only=args.evaluate_only)


if __name__ == "__main__":
    main()
