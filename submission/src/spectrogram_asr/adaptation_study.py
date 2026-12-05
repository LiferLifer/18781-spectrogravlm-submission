import argparse
import csv
import subprocess
import sys
from pathlib import Path

from .assets import ensure_model, registry
from .datasets import balanced_order, rebase_rows
from .evaluation import evaluate_rows
from .io import read_config, read_jsonl, write_json, write_jsonl
from .storage import Workspace
from .inference import InferenceSession

GROUPS = {"language-only": {"adaptation": "llm", "language_lr": 1e-5}, "merger": {"adaptation": "merger", "language_lr": 1e-5}, "vision-last4": {"adaptation": "vision", "language_lr": 1e-5, "vision_last_blocks": 4}, "vision-last4-merger": {"adaptation": "vision+merger", "language_lr": 1e-5, "vision_last_blocks": 4}, "vision-frozen-language-1e-5": {"adaptation": "llm+merger", "language_lr": 1e-5}, "vision-frozen-language-1e-6": {"adaptation": "llm+merger", "language_lr": 1e-6}, "vision-last4-language-1e-5": {"adaptation": "llm+vision", "language_lr": 1e-5, "vision_last_blocks": 4}, "vision-last4-language-1e-6": {"adaptation": "llm+vision", "language_lr": 1e-6, "vision_last_blocks": 4}}
# new connector on frozen vision, with the original weights or those adapted by visual-acoustic alignment
ABLATIONS = {"fresh-merger": {"adaptation": "llm+merger", "language_lr": 1e-5, "language_unfreeze_step": 800, "fresh_merger": True}, "aligned-vision": {"adaptation": "llm+merger", "language_lr": 1e-5, "language_unfreeze_step": 800, "fresh_merger": True, "vision_weights": "qwen35-visual-pretraining-6400-bf16/native/export"}}
DEFAULT_RUN_NAME = "qwen35-adaptation-6400-bf16"
SEED = 2026
TRAINING = {"utterances": 6400, "epochs": 2, "updates": 1600, "batch_size": 1, "gradient_accumulation": 8, "dtype": "bfloat16", "merger_learning_rate": 1e-4, "vision_learning_rate": 1e-5, "warmup_ratio": 0.03, "weight_decay": 0.01}
EVALUATION = {"train_utterances": 128, "dev_utterances": 500, "batch_size": 8, "max_new_tokens": 192, "dtype": "bfloat16"}


class AdaptationStudy:
    def __init__(self, workspace, run_name=DEFAULT_RUN_NAME, device="cuda", conditions=("correct",)):
        self.workspace = workspace
        self.run_name = run_name
        self.root = workspace.runs / run_name
        self.device = device
        self.conditions = conditions
        self.protocol = None

    def load(self):
        self.protocol = read_config(self.root / "protocol.json")
        self.config = read_config(self.root / "representation.json")
        self.train_manifest = self.root / "manifests/train.jsonl"
        self.manifests = {panel: self.root / "manifests" / f"eval-{panel}.jsonl" for panel in self.protocol["evaluation"]["panels"]}
        return self

    def prepare(self):
        # fixed 6,400 training recordings and 500 + 500 development recordings, plus 128 training recordings for evaluation
        if (self.root / "protocol.json").is_file():
            return self.load()
        from .runner import ExperimentRunner

        runner = ExperimentRunner(self.workspace, run_name=self.run_name, device=self.device, seed=SEED, train_utterances=TRAINING["utterances"], eval_utterances=EVALUATION["dev_utterances"])
        runner.prepare_audio(include_training=True)
        runner.prepare_images(("E1",))
        base_model = ensure_model(self.workspace, "qwen0.8b")
        source = Path(runner.images["E1"]["train-clean-100"])
        training_rows = read_jsonl(source)
        write_jsonl(self.root / "manifests/train.jsonl", rebase_rows(training_rows, source, self.root / "manifests/train.jsonl"))
        panels = {}

        for panel in ("train-clean-100", "dev-clean", "dev-other"):
            source = Path(runner.images["E1"][panel])
            rows = read_jsonl(source)
            if panel == "train-clean-100":
                rows = sorted(balanced_order(rows, SEED)[: EVALUATION["train_utterances"]], key=lambda row: row["id"])
            destination = self.root / "manifests" / f"eval-{panel}.jsonl"
            write_jsonl(destination, rebase_rows(rows, source, destination))
            panels[panel] = {"ids": [row["id"] for row in rows]}

        write_json(self.root / "representation.json", runner.config)
        write_json(self.root / "protocol.json", {"model": str(base_model), "model_revision": registry()["models"]["qwen0.8b"]["revision"], "seed": SEED, "training": {**TRAINING, "ids_in_manifest_order": [row["id"] for row in training_rows]}, "evaluation": {**EVALUATION, "panels": panels}, "groups": {**GROUPS, **ABLATIONS}})
        return self.load()

    def training_command(self, name, step):
        group = self.protocol["groups"][name]
        training = self.protocol["training"]
        command = [sys.executable, "-u", "-m", "spectrogram_asr.training", "--model", self.protocol["model"], "--manifest", self.train_manifest, "--config", self.root / "representation.json", "--output", self.root / name, "--adaptation", group["adaptation"], "--device", self.device, "--epochs", training["epochs"], "--batch-size", training["batch_size"], "--gradient-accumulation", training["gradient_accumulation"], "--learning-rate", group["language_lr"], "--dtype", training["dtype"], "--merger-learning-rate", training["merger_learning_rate"], "--vision-learning-rate", training["vision_learning_rate"], "--warmup-ratio", training["warmup_ratio"], "--weight-decay", training["weight_decay"], "--save-steps", 200, "--save-total-limit", 1, "--logging-steps", 25, "--seed", self.protocol["seed"], "--stop-after", step]
        if "vision_last_blocks" in group:
            command += ["--vision-last-blocks", group["vision_last_blocks"]]
        if "language_unfreeze_step" in group:
            command += ["--language-unfreeze-step", group["language_unfreeze_step"]]
        if "fresh_merger" in group:
            command += ["--fresh-merger"]
        if "vision_weights" in group:
            command += ["--vision-weights", self.workspace.runs / group["vision_weights"]]
        return [str(part) for part in command]

    def evaluate(self, model_path, output, label):
        if (output / "summary.json").is_file():
            return

        evaluation = self.protocol["evaluation"]
        recipe = {"id": label, "engine": "qwen", "device": self.device, "dtype": evaluation["dtype"], "evaluation": {"max_new_tokens": evaluation["max_new_tokens"]}}
        session = InferenceSession(self.workspace, recipe, self.config, checkpoint=model_path)
        results = {}

        for panel, manifest in self.manifests.items():
            rows = read_jsonl(manifest)
            for condition in self.conditions:
                metric = evaluate_rows(session, rows, manifest, output / panel / condition, condition, evaluation["batch_size"], rows)
                results[f"{panel}/{condition}"] = metric
                print(f"{label} {panel}/{condition}: WER {metric['wer']:.2%}, S/D/I {metric['substitutions']}/{metric['deletions']}/{metric['insertions']}", flush=True)
        session.close()
        write_json(output / "summary.json", results)

    def baseline(self):
        self.evaluate(self.protocol["model"], self.root / "original-model/evaluation", "original-model")

    def run(self, groups, steps, evaluate_only=False):
        for step in steps:
            for name in groups:
                output = self.root / name
                if not evaluate_only:
                    subprocess.run(self.training_command(name, step), cwd=self.workspace.project, check=True)
                model = output / "checkpoints" / f"checkpoint-{step}"
                status = read_config(output / "status.json")
                if status["global_step"] == step and status["status"] == "completed":
                    model = output / "model"
                self.evaluate(model, output / "evaluation" / f"step-{step}", f"{name}-step-{step}")

    def summarize(self):
        rows = []
        fields = ["utterances", "reference_words", "wer", "substitutions", "deletions", "insertions", "generation_limit_hits", "inference_seconds"]

        for path in sorted(self.root.glob("*/evaluation/**/summary.json")):
            relative = path.relative_to(self.root)
            group = relative.parts[0]
            step = 0 if group == "original-model" else int(relative.parts[2].removeprefix("step-"))
            for key, metric in read_config(path).items():
                panel, condition = key.split("/")
                row = {"group": group, "step": step, "panel": panel, "condition": condition}
                for field in fields:
                    row[field] = metric[field]
                row["correct_reference_words"] = metric["reference_words"] - metric["substitutions"] - metric["deletions"]
                rows.append(row)

        with (self.root / "results.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--groups", nargs="+", choices=[*GROUPS, *ABLATIONS], default=list(GROUPS))
    parser.add_argument("--steps", type=int, nargs="+", default=[800, 1600])
    parser.add_argument("--conditions", nargs="+", choices=["correct", "blank"], default=["correct"])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare-only", action="store_true")
    action.add_argument("--baseline", action="store_true")
    action.add_argument("--evaluate-only", action="store_true")
    action.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    study = AdaptationStudy(workspace, args.run_name, args.device, args.conditions).prepare()
    if args.baseline:
        study.baseline()
    elif args.summary:
        study.summarize()
    elif not args.prepare_only:
        study.run(args.groups, args.steps, evaluate_only=args.evaluate_only)


if __name__ == "__main__":
    main()
