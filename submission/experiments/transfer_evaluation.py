import argparse
from pathlib import Path

import torch

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl
from spectrogram_asr.qwen import configure_generation, load_processor, set_cache
from spectrogram_asr.runner import ExperimentRunner
from spectrogram_asr.storage import Workspace

from transfer_learning import TransferCollator, TransferSession, load_model
from visual_pretraining import render_manifests, representation_manifests
from zero_shot_full import SPLITS


RUN_NAME = "qwen35-transfer-evaluation-bf16"
# no_repeat_ngram_size blocks repeated 4-grams of word pieces to stop generation loops
DECODING = {"greedy": {}, "no-repeat-4gram": {"no_repeat_ngram_size": 4}, "beam-4": {"num_beams": 4}, "beam-4-no-repeat-4gram": {"num_beams": 4, "no_repeat_ngram_size": 4}, "beam-8": {"num_beams": 8}, "beam-8-no-repeat-4gram": {"num_beams": 8, "no_repeat_ngram_size": 4}}


def model_representation(model_directory):
    return read_config(Path(model_directory) / "transfer.json").get("representation", {"name": "E1"})["name"]


def evaluation_manifests(workspace, source, representation, scope, splits):
    if scope == "subsets":
        manifests = representation_manifests(workspace, source, representation)
        return {split: manifests[split] for split in splits}
    runner = ExperimentRunner(workspace, run_name=RUN_NAME, model_size="0.8b", device="cuda", dtype="bfloat16", seed=source.protocol["seed"], eval_batch_size=8)
    runner.prepare_audio(include_tests=True, download=False, include_training=False)
    complete = runner.prepare_images(("E1",), splits)["E1"]
    return render_manifests(workspace, source, representation, {split: Path(complete[split]) for split in splits})


class MismatchedSession(TransferSession):
    def predict_batch(self, rows, manifest, control, donor_pool=None):
        donors = [min((other for other in donor_pool if other["id"] != row["id"]), key=lambda other: (abs(other["duration"] - row["duration"]), other["id"])) for row in rows]
        results = super().predict_batch(donors, manifest, "correct")
        return [{**result, "id": row["id"], "donor_id": donor["id"]} for row, donor, result in zip(rows, donors, results)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", choices=("full", "subsets"), required=True)
    parser.add_argument("--decoding", choices=DECODING, default="greedy")
    parser.add_argument("--mismatched", action="store_true")
    parser.add_argument("--splits", nargs="+")
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, DEFAULT_RUN_NAME).load()
    splits = args.splits or (SPLITS if args.scope == "full" else ("dev-clean", "dev-other"))
    manifests = evaluation_manifests(workspace, source, model_representation(args.model), args.scope, splits)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = load_processor(args.model)
    model = load_model(args.model)
    model.eval()
    configure_generation(model, processor)
    set_cache(model, True)
    prompt = read_config(args.model / "transfer.json")["prompt"]
    collator = TransferCollator(processor, source, None, args.name, prompt, training=False)
    session_class = MismatchedSession if args.mismatched else TransferSession
    session = session_class(model, collator, args.model, score_features=False, decoding=DECODING[args.decoding])
    control = "mismatched" if args.mismatched else "correct"
    output = workspace.runs / RUN_NAME / args.name / (f"{args.scope}-{args.decoding}" + ("-mismatched" if args.mismatched else ""))
    for split, manifest in manifests.items():
        rows = read_jsonl(manifest)
        metrics = evaluate_rows(session, rows, manifest, output / split, control, 8, rows)
        print(f"{args.name} | {args.scope} | {args.decoding} | {split}: WER {metrics['wer']:.2%}", flush=True)


if __name__ == "__main__":
    main()
