import argparse
import json
from pathlib import Path

import numpy as np

from analyze_results import aligned_matches, training_top20


PANELS = ("train-clean-100", "dev-clean", "dev-other")
GROUPS = ("audio-reader", "image-reader", "visual-distillation", "joint-transfer")
COUNTS = ("reference_words", "correct_reference_words", "substitutions", "deletions", "insertions", "output_words", "outside_top20_reference_words", "outside_top20_correct_reference_words", "hit_generation_limit")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def aggregate(rows):
    totals = {key: sum(row[key] for row in rows) for key in COUNTS}
    words = totals["reference_words"]
    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    return {"utterances": len(rows), **totals, "wer": errors / words, "correct_reference_word_fraction": totals["correct_reference_words"] / words, "outside_top20_match_fraction": totals["outside_top20_correct_reference_words"] / totals["outside_top20_reference_words"], "mean_reference_words": words / len(rows), "mean_output_words": totals["output_words"] / len(rows), "exact_transcripts": sum(row["substitutions"] + row["deletions"] + row["insertions"] == 0 for row in rows), "unique_normalized_outputs": len({row["prediction"] for row in rows}), "utterances_with_outside_top20_match": sum(row["outside_top20_correct_reference_words"] > 0 for row in rows), "utterances_with_at_least_5_outside_top20_matches": sum(row["outside_top20_correct_reference_words"] >= 5 for row in rows)}


def load_panel(directory, top20):
    metrics = json.loads((directory / "metrics.json").read_text())
    references = {row["id"]: row for row in read_jsonl(directory / "reference.jsonl")}
    predictions = {row["id"]: row for row in read_jsonl(directory / "predictions.jsonl")}
    rows = []
    for saved in metrics["per_utterance"]:
        uid = saved["id"]
        matched = aligned_matches(saved["reference"], saved["prediction"])
        # ctc decoding has no generation limit
        limit = predictions[uid].get("hit_generation_limit", False)
        rows.append({**saved, "duration": references[uid]["duration"], "tiles": len(references[uid]["tiles"]), "correct_reference_words": len(matched), "output_words": len(saved["prediction"].split()), "outside_top20_reference_words": sum(word not in top20 for word in saved["reference"].split()), "outside_top20_correct_reference_words": sum(word not in top20 for word in matched), "hit_generation_limit": limit})
    result = {"total": aggregate(rows)}
    result["image_intervals"] = {"single": aggregate([row for row in rows if row["tiles"] == 1]), "multiple": aggregate([row for row in rows if row["tiles"] > 1])}
    if "teacher_feature_mse" in next(iter(predictions.values())):
        result["features"] = {key: float(np.mean([row[key] for row in predictions.values()])) for key in ("teacher_feature_mse", "teacher_feature_cosine")}
    return rows, result


def paired_difference(new_rows, reference_rows):
    reference = {row["id"]: row for row in reference_rows}
    new_errors, old_errors, words = [], [], []
    insertion_changes, capped_pairs = [], []
    for row in sorted(new_rows, key=lambda item: item["id"]):
        before = reference[row["id"]]
        new_errors.append(row["substitutions"] + row["deletions"] + row["insertions"])
        old_errors.append(before["substitutions"] + before["deletions"] + before["insertions"])
        words.append(row["reference_words"])
        insertion_changes.append(row["insertions"] - before["insertions"])
        capped_pairs.append(row["hit_generation_limit"] or before["hit_generation_limit"])
    errors = np.asarray(new_errors) - np.asarray(old_errors)
    words = np.asarray(words)
    indices = np.random.default_rng(2026).integers(0, len(words), size=(2000, len(words)))
    differences = 100 * errors[indices].sum(axis=1) / words[indices].sum(axis=1)
    capped_insertions = sum(change for change, capped in zip(insertion_changes, capped_pairs) if capped)
    return {"wer_difference_percentage_points": float(100 * errors.sum() / words.sum()), "paired_bootstrap_95_percent_interval": np.quantile(differences, [0.025, 0.975]).tolist(), "recordings_with_fewer_errors": int((errors < 0).sum()), "recordings_with_equal_errors": int((errors == 0).sum()), "recordings_with_more_errors": int((errors > 0).sum()), "insertion_difference": sum(insertion_changes), "generation_limit_union": {"recordings": sum(capped_pairs), "insertion_difference": capped_insertions}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    top20 = training_top20()
    conditions = {"initial-audio": args.previous / "teacher-targets/evaluation/step-800", "previous-cached-image": args.previous / "visual-predictions/evaluation/step-800", "initial-image": args.results / "initial-image/evaluation"}
    for group in GROUPS:
        conditions[group] = args.results / group / "evaluation"
    records = {}
    output = {"normalizer": "whisper-en", "top20": sorted(top20), "conditions": {}, "comparisons": {}}
    for condition, directory in conditions.items():
        records[condition], output["conditions"][condition] = {}, {}
        for panel in PANELS:
            rows, summary = load_panel(directory / panel, top20)
            records[condition][panel] = rows
            output["conditions"][condition][panel] = summary
    pairs = (("initial-image", "previous-cached-image"), ("audio-reader", "initial-audio"), ("image-reader", "initial-image"), ("visual-distillation", "initial-image"), ("image-reader", "visual-distillation"), ("joint-transfer", "initial-image"), ("joint-transfer", "image-reader"), ("joint-transfer", "visual-distillation"))
    for condition, reference in pairs:
        output["comparisons"][f"{condition} versus {reference}"] = {panel: paired_difference(records[condition][panel], records[reference][panel]) for panel in ("dev-clean", "dev-other")}
    destination = args.results / "analysis.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for condition, panels in output["conditions"].items():
        scores = ", ".join(f"{panel}: {panels[panel]['total']['wer']:.2%}" for panel in PANELS)
        print(f"{condition}: {scores}")
    print(destination)


if __name__ == "__main__":
    main()
