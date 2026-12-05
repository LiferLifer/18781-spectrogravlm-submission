import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import TrainerCallback, set_seed

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.audio import load_audio
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.features import log_mel
from spectrogram_asr.io import read_config, read_jsonl, write_json
from spectrogram_asr.qwen import configure_generation, configure_training, load_processor, set_cache
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training import export_completed_checkpoint
from spectrogram_asr.training_common import latest_checkpoint, run_training

from audio_frontend import PROMPT, AudioCollator, AudioPrefixQwen, AudioSession, feature_file, recording_path


MEL_BANDS = 128
# four consecutive 10 ms frames form one input token
FRAME_GROUP = 4


def mel_windows(features):
    padding = (-len(features)) % FRAME_GROUP
    return F.pad(features, (0, 0, 0, padding)).reshape(-1, FRAME_GROUP * MEL_BANDS)


def mel_projector(hidden_size):
    return torch.nn.Sequential(torch.nn.Linear(MEL_BANDS * FRAME_GROUP, hidden_size), torch.nn.GELU(), torch.nn.Linear(hidden_size, hidden_size))


def prepare(source, cache_root, audio_root):
    # log-Mel frames of the complete recordings, normalized per frequency band with training statistics
    audio_config = source.config["audio"]
    index = {}
    for manifest in [source.train_manifest, *source.manifests.values()]:
        for row in read_jsonl(manifest):
            path = recording_path(row, manifest, audio_root)
            target = feature_file(cache_root, row["id"])
            if not target.exists():
                spectrum, _ = log_mel(load_audio(path, audio_config["sample_rate"]), audio_config["sample_rate"], audio_config)
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, features=np.ascontiguousarray(spectrum.T, dtype=np.float32))
            index[row["id"]] = str(path)
    write_json(cache_root / "index.json", index)
    total = np.zeros(MEL_BANDS)
    squared = np.zeros(MEL_BANDS)
    frames = 0
    for row in read_jsonl(source.train_manifest):
        with np.load(feature_file(cache_root, row["id"])) as saved:
            features = saved["features"].astype(np.float64)
        total += features.sum(axis=0)
        squared += np.square(features).sum(axis=0)
        frames += len(features)
    mean = total / frames
    std = np.sqrt(np.maximum(squared / frames - np.square(mean), 1e-8))
    write_json(cache_root / "normalization.json", {"mean": mean.tolist(), "std": std.tolist(), "frames": frames})


class MelCache:
    def __init__(self, root):
        self.root = Path(root)
        statistics = read_config(self.root / "normalization.json")
        self.mean = np.asarray(statistics["mean"], dtype=np.float32)
        self.std = np.asarray(statistics["std"], dtype=np.float32)

    def __getitem__(self, uid):
        with np.load(feature_file(self.root, uid)) as saved:
            return torch.from_numpy((saved["features"] - self.mean) / self.std)


class MelPrefixQwen(AudioPrefixQwen):
    def __init__(self, config):
        super().__init__(config)
        if hasattr(config, "mel_frontend"):
            self.model.visual.merger = mel_projector(config.text_config.hidden_size)


def load_model(checkpoint, fresh=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MelPrefixQwen.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
    if fresh:
        model.model.visual.merger = mel_projector(model.config.text_config.hidden_size)
        for layer in model.model.visual.merger.modules():
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.normal_(layer.weight, std=model.config.vision_config.initializer_range)
                torch.nn.init.zeros_(layer.bias)
        model.config.mel_frontend = {"mel_bands": MEL_BANDS, "frame_group": FRAME_GROUP}
    return model.to("cuda")


def train(source, output, cache_root, step):
    processor = load_processor(source.protocol["model"])
    checkpoint = latest_checkpoint(output / "checkpoints")
    if checkpoint and read_config(Path(checkpoint) / "trainer_state.json")["global_step"] >= step:
        export_completed_checkpoint(output, checkpoint, processor.save_pretrained)
        return
    set_seed(source.protocol["seed"])
    model = load_model(source.protocol["model"], fresh=True)
    model, parameters = configure_training(model, "llm+merger")
    configure_generation(model, processor)
    set_cache(model, False)
    rows = read_jsonl(source.train_manifest)
    # the projector trains alone for the first epoch, then together with the language model
    options = {"device": "cuda", "dtype": "bfloat16", "batch_size": 1, "gradient_accumulation": 8, "epochs": 2, "max_steps": 1600, "learning_rate": 1e-5, "component_learning_rates": {"merger": 1e-4}, "language_unfreeze_step": 800, "seed": source.protocol["seed"], "workers": 2, "save_steps": 200, "save_total_limit": 1, "warmup_ratio": 0.03, "weight_decay": 0.01, "logging_steps": 25}
    metadata = {"model": source.protocol["model"], "manifest": str(source.train_manifest), "source_study": source.run_name, "training": options, "parameters": parameters, "mel_frontend": model.config.mel_frontend, "prompt": PROMPT, "cache": str(cache_root)}

    class StopAfter(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= step:
                control.should_save = True
                control.should_training_stop = True

    result = run_training(model, rows, AudioCollator(processor, MelCache(cache_root), windows=mel_windows), processor.save_pretrained, output, options, metadata, callbacks=[StopAfter()])
    print(json.dumps(result, indent=2), flush=True)


def evaluate(source, output, cache_root, step):
    directory = output / "evaluation" / f"step-{step}"
    checkpoint = output / "checkpoints" / f"checkpoint-{step}"
    if not checkpoint.is_dir():
        checkpoint = output / "model"
    model = load_model(checkpoint).eval()
    processor = load_processor(checkpoint)
    configure_generation(model, processor)
    set_cache(model, True)
    evaluation = source.protocol["evaluation"]
    session = AudioSession(model, processor, MelCache(cache_root), checkpoint, PROMPT, evaluation["max_new_tokens"], windows=mel_windows)
    summaries = {}
    for panel, manifest in source.manifests.items():
        metrics = evaluate_rows(session, read_jsonl(manifest), manifest, directory / panel / "correct", "correct", evaluation["batch_size"])
        summaries[f"{panel}/correct"] = {key: value for key, value in metrics.items() if key != "per_utterance"}
        print(f"numeric Mel | step {step} | {panel}: WER {metrics['wer']:.2%}", flush=True)
    write_json(directory / "summary.json", summaries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    parser.add_argument("--run-name", default="qwen35-numeric-mel-6400-bf16")
    parser.add_argument("--phase", choices=("prepare", "train", "evaluate", "run"), default="run")
    parser.add_argument("--step", type=int, choices=(800, 1600), default=1600)
    parser.add_argument("--audio-root", type=Path)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, args.source_run).load()
    output = workspace.runs / args.run_name
    cache = output / "mel-cache"
    if args.phase == "prepare":
        prepare(source, cache, args.audio_root)
    elif args.phase == "train":
        train(source, output, cache, args.step)
    elif args.phase == "evaluate":
        evaluate(source, output, cache, args.step)
    else:
        prepare(source, cache, args.audio_root)
        # each phase runs in its own process so that the gpu memory is released in between
        for step in (800, 1600):
            for phase in ("train", "evaluate"):
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--workspace", str(args.workspace.resolve()), "--source-run", args.source_run, "--run-name", args.run_name, "--phase", phase, "--step", str(step)], check=True)


if __name__ == "__main__":
    main()
