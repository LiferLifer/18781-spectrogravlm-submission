import argparse
import subprocess
from pathlib import Path

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.io import read_config
from spectrogram_asr.runner import ExperimentRunner
from spectrogram_asr.storage import Workspace

from zero_shot_full import SPLITS


RUN_NAME = "qwen35-native-full-bf16"
GROUP, STEP = "language-only", 800


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    study = AdaptationStudy(workspace, DEFAULT_RUN_NAME).load()
    output = workspace.runs / RUN_NAME
    checkpoint = output / GROUP / "checkpoints" / f"checkpoint-{STEP}"
    if not checkpoint.is_dir():
        command = study.training_command(GROUP, STEP)
        command[command.index("--output") + 1] = str(output / GROUP)
        subprocess.run(command, cwd=workspace.project, check=True)
    runner = ExperimentRunner(workspace, run_name=RUN_NAME, model_size="0.8b", device="cuda", dtype="bfloat16", seed=study.protocol["seed"], eval_batch_size=8)
    runner.prepare_audio(include_tests=True, download=False, include_training=False)
    complete = runner.prepare_images(("E1",), SPLITS)["E1"]
    study.manifests = {split: Path(complete[split]) for split in SPLITS}
    study.evaluate(checkpoint, output / "evaluation", f"{GROUP}-step-{STEP}")


if __name__ == "__main__":
    main()
