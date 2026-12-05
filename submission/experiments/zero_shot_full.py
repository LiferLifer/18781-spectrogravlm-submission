import argparse
from pathlib import Path

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.assets import download_corpus
from spectrogram_asr.io import read_config
from spectrogram_asr.runner import ExperimentRunner
from spectrogram_asr.storage import Workspace


RUN_NAME = "qwen35-zero-shot-full-bf16"
SPLITS = ("dev-clean", "dev-other", "test-clean", "test-other")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-run", default=DEFAULT_RUN_NAME)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    study = AdaptationStudy(workspace, args.source_run).load()
    runner = ExperimentRunner(workspace, run_name=RUN_NAME, model_size="0.8b", device="cuda", dtype="bfloat16", seed=study.protocol["seed"], eval_batch_size=study.protocol["evaluation"]["batch_size"])
    download_corpus(workspace, ["test-clean", "test-other"])
    runner.prepare_audio(include_tests=True, download=False, include_training=False)
    runner.prepare_images(("E1",), SPLITS)
    study.manifests = {split: Path(runner.images["E1"][split]) for split in SPLITS}
    study.evaluate(study.protocol["model"], runner.root / "evaluation", "original-model")


if __name__ == "__main__":
    main()
