import json
import statistics
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results"
E1 = RESULTS / "qwen35-0.8b-6400utt-20261126"
E1_BLANK = RESULTS / "qwen35-0.8b-e1-blank-6400utt-20261126"
# E4 trained once on spectrograms (original) and once on blank images (blank)
E4 = RESULTS / "qwen35-0.8b-e4-original-blank-6400utt-20261203"
FULL = {"E1": RESULTS / "qwen35-0.8b-e1-full100h-20261127", "E4": RESULTS / "qwen35-0.8b-e4-full100h-20261127"}
OUTPUT = RESULTS / "native-interface-analysis.json"
# the two sentence openings shared by almost all outputs after five epochs
OPENINGS = ("and the two and twentieth day of the first month", "and the second to benjamin tipton")
EPOCH = 400


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def logged_losses(rows):
    return {row["step"]: row["loss"] for row in rows if "loss" in row}


def loss_comparison(real_log, blank_log):
    real_rows, blank_rows = read_jsonl(real_log), read_jsonl(blank_log)
    real, blank = logged_losses(real_rows), logged_losses(blank_rows)
    steps = sorted(set(real) & set(blank))
    difference = {step: abs(real[step] - blank[step]) for step in steps}
    largest = max(steps, key=lambda step: difference[step])
    first = statistics.mean(difference[step] for step in steps if step <= EPOCH)
    later = statistics.mean(difference[step] for step in steps if step > EPOCH)
    trainer = {"real": real_rows[-1]["train_loss"], "blank": blank_rows[-1]["train_loss"]}
    final = {"real": real[max(real)], "blank": blank[max(blank)]}
    return {"logged_steps": len(steps), "first_epoch_mean_absolute_difference": first, "later_mean_absolute_difference": later, "maximum_absolute_difference": difference[largest], "step_of_maximum": largest, "steps_with_difference_above_0.05": [step for step in steps if difference[step] > 0.05], "trainer_mean_loss": trainer, "final_logged_loss": final}


def sentence_openings(paths):
    rows = [row for path in paths for row in read_jsonl(path)]
    matched = sum(row["prediction"].lower().replace(",", "").startswith(OPENINGS) for row in rows)
    return {"outputs": len(rows), "distinct_outputs": len({row["prediction"] for row in rows}), "starting_with_the_two_openings": matched}


def scores(path):
    metrics = json.loads(path.read_text())
    return {"wer": metrics["wer"], "correct_words": metrics["reference_words"] - metrics["substitutions"] - metrics["deletions"]}


def image_controls(own_predictions, own_metrics, controls):
    # dev-clean recordings decoded with their own spectrograms, another recording's spectrograms and blank images
    own = {row["id"]: row["prediction"] for row in read_jsonl(own_predictions)}
    result = {"correct": scores(own_metrics)}
    for control in ("mismatched", "blank"):
        rows = read_jsonl(controls / control / "predictions.jsonl")
        changed = sum(row["prediction"] != own[row["id"]] for row in rows)
        result[control] = {**scores(controls / control / "metrics.json"), "recordings": len(rows), "changed_outputs": changed}
    return result


def main():
    full = {}
    for name, path in FULL.items():
        base = path / "evaluation/controls/dev-clean"
        full[name] = image_controls(base / "correct.predictions.jsonl", base / "correct.metrics.json", base)
    paired = {}
    for name in ("original", "blank"):
        run = E4 / name / "E4"
        paired[name] = image_controls(run / "evaluation/dev-clean/correct/predictions.jsonl", run / "evaluation/dev-clean/correct/metrics.json", run / "controls")
    training = {"E1": loss_comparison(E1 / "training.jsonl", E1_BLANK / "training.jsonl"), "E4": loss_comparison(E4 / "original/E4/training.jsonl", E4 / "blank/E4/training.jsonl")}
    evaluation = E4 / "original/E4/evaluation"
    openings = {"E1": sentence_openings([E1 / "E1.predictions.jsonl"]), "E4": sentence_openings([evaluation / "dev-clean/correct/predictions.jsonl", evaluation / "dev-other/correct/predictions.jsonl"])}
    output = {"blank_image_training": training, "sentence_openings": openings, "image_controls": {"full-100h": full, "e4-6400-training-images": paired}}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
