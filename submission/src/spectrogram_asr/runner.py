import argparse
import subprocess
import sys

from .assets import download_corpus, ensure_model, registry
from .datasets import balanced_order, prepare_dataset
from .evaluation import evaluate, evaluate_rows
from .inference import InferenceSession
from .io import read_config, read_jsonl, write_json
from .preparation import prepare_variants
from .storage import Workspace

ENGINES = {"B1": "moss", "B2": "whisper", "E0": "qwen"}
# fine-tuning through the native image interface: E1 trains the language model, E4 also the vision encoder and connector
ADAPTATIONS = {"E1": "llm", "E4": "llm+vision"}
MAX_NEW_TOKENS = 512


class ExperimentRunner:
    def __init__(self, workspace, run_name="baselines", model_size="0.8b", device="cuda", dtype="bfloat16", eval_batch_size=8, seed=2026, train_utterances=None, eval_utterances=None, workers=8):
        self.workspace = workspace
        self.model_size = model_size
        self.device = device
        self.dtype = dtype
        self.eval_batch_size = eval_batch_size
        self.seed = seed
        self.train_utterances = train_utterances
        self.eval_utterances = eval_utterances
        self.workers = workers
        self.config = read_config(workspace.project / "configs/representation.json")
        self.config["model"] = registry()["models"]["qwen" + model_size]["repo"]
        self.root = workspace.runs / run_name
        self.audio = {}
        self.images = {}

    def prepare_audio(self, include_tests=False, download=True, include_training=True):
        splits = ["dev-clean", "dev-other"]
        if include_training:
            splits.insert(0, "train-clean-100")
        if include_tests:
            splits += ["test-clean", "test-other"]
        if download:
            download_corpus(self.workspace, splits)
        data = prepare_dataset(self.workspace, self.seed, include_tests, include_training, self.train_utterances, self.eval_utterances)
        self.audio = {split: row["manifest"] for split, row in data.items()}
        write_json(self.root / "dataset.json", data)
        return data

    def prepare_images(self, representations=("E1",), splits=None):
        for split in splits or self.audio:
            for representation, manifest in prepare_variants(self.workspace, self.audio[split], self.config, representations, self.workers).items():
                self.images.setdefault(representation, {})[split] = manifest
        return self.images

    def recipe(self, experiment):
        return {"id": experiment, "engine": ENGINES.get(experiment, "qwen"), "device": self.device, "dtype": self.dtype, "evaluation": {"max_new_tokens": MAX_NEW_TOKENS}}

    def baselines(self, experiments, splits):
        # systems evaluated without training: MOSS-Audio and Whisper on audio, Qwen zero-shot on spectrogram images
        for experiment in experiments:
            recipe = self.recipe(experiment)
            if recipe["engine"] == "qwen":
                self.prepare_images(("E1",), splits)
                manifests = {split: self.images["E1"][split] for split in splits}
                session = InferenceSession(self.workspace, recipe, self.config, checkpoint=ensure_model(self.workspace, "qwen" + self.model_size))
                output = self.root / f"{experiment}-qwen{self.model_size}"
                batch_size = self.eval_batch_size
            else:
                manifests = {split: self.audio[split] for split in splits}
                checkpoint = ensure_model(self.workspace, "moss4b") if recipe["engine"] == "moss" else None
                session = InferenceSession(self.workspace, recipe, {"prompt": None}, checkpoint=checkpoint)
                output = self.root / f"{experiment}-{recipe['engine']}"
                batch_size = 1
            write_json(output / "results.json", evaluate(session, manifests, output / "evaluation", batch_size))
            session.close()

    def finetune(self, experiment, splits, epochs, batch_size, gradient_accumulation, blank_images=False, control_utterances=0):
        self.prepare_images(("E1",))
        manifests = self.images["E1"]
        output = self.root / experiment
        write_json(self.root / "representation.json", self.config)
        if not (output / "model").is_dir():
            command = [sys.executable, "-u", "-m", "spectrogram_asr.training", "--model", ensure_model(self.workspace, "qwen" + self.model_size), "--manifest", manifests["train-clean-100"], "--config", self.root / "representation.json", "--output", output, "--adaptation", ADAPTATIONS[experiment], "--epochs", epochs, "--batch-size", batch_size, "--gradient-accumulation", gradient_accumulation, "--device", self.device, "--dtype", self.dtype, "--seed", self.seed]
            if blank_images:
                command.append("--blank-images")
            subprocess.run([str(part) for part in command], cwd=self.workspace.project, check=True)
        session = InferenceSession(self.workspace, self.recipe(experiment), self.config, checkpoint=output / "model")
        results = evaluate(session, {split: manifests[split] for split in splits}, output / "evaluation", self.eval_batch_size)
        if control_utterances:
            # image controls on dev-clean: the spectrogram of another recording, or blank images of the same size
            rows = read_jsonl(manifests["dev-clean"])
            selected = sorted(balanced_order(rows, self.seed)[:control_utterances], key=lambda row: row["id"])
            for control in ("mismatched", "blank"):
                results[f"dev-clean/{control}"] = evaluate_rows(session, selected, manifests["dev-clean"], output / "controls" / control, control, self.eval_batch_size, rows)
        session.close()
        write_json(output / "results.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--run-name", default="baselines")
    parser.add_argument("--experiments", nargs="+", choices=[*ENGINES, *ADAPTATIONS], default=["B1", "B2"])
    parser.add_argument("--model-size", choices=["0.8b", "4b"], default="0.8b")
    parser.add_argument("--splits", nargs="+", default=["dev-clean", "dev-other", "test-clean", "test-other"])
    parser.add_argument("--train-utterances", type=int)
    parser.add_argument("--eval-utterances", type=int)
    parser.add_argument("--control-utterances", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--blank-images", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    runner = ExperimentRunner(workspace, args.run_name, args.model_size, args.device, args.dtype, args.eval_batch_size, train_utterances=args.train_utterances, eval_utterances=args.eval_utterances)
    finetuned = [experiment for experiment in args.experiments if experiment in ADAPTATIONS]
    runner.prepare_audio(include_tests=any(split.startswith("test-") for split in args.splits), include_training=bool(finetuned))
    runner.baselines([experiment for experiment in args.experiments if experiment in ENGINES], args.splits)
    for experiment in finetuned:
        runner.finetune(experiment, args.splits, args.epochs, args.batch_size, args.gradient_accumulation, args.blank_images, args.control_utterances)
