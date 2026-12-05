import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from whisper.normalizers import EnglishTextNormalizer


PROJECT = Path(__file__).resolve().parents[1]
FIELDS = ["group", "step", "panel", "condition", "utterances", "exact_transcripts", "unique_normalized_texts", "most_common_normalized_text", "most_common_text_count", "mean_output_words", "top20_reference_words", "top20_correct_reference_words", "outside_top20_reference_words", "outside_top20_correct_reference_words"]


def training_top20():
    frequencies = json.loads((PROJECT / "results/qwen35-adaptation-6400-bf16/word-frequency-groups.json").read_text())
    return {entry["word"] for entry in frequencies["top20"]}


def aligned_matches(reference, hypothesis):
    ref, hyp = reference.split(), hypothesis.split()
    costs = [list(range(len(hyp) + 1))]
    for i, word in enumerate(ref, 1):
        row = [i]
        for j, other in enumerate(hyp, 1):
            row.append(min(costs[-1][j - 1] + (word != other), costs[-1][j] + 1, row[-1] + 1))
        costs.append(row)
    i, j = len(ref), len(hyp)
    matched = []
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                matched.append(ref[i - 1])
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return matched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=PROJECT / "results/qwen35-adaptation-6400-bf16")
    args = parser.parse_args()
    root = args.results.resolve()
    normalize = EnglishTextNormalizer()
    top20 = training_top20()
    records = []
    for predictions in sorted(root.rglob("predictions.jsonl.gz")):
        parts = predictions.relative_to(root).parts
        group = parts[0]
        step = 0 if group == "original-model" else int(parts[1].removeprefix("step-"))
        panels = defaultdict(list)
        with gzip.open(predictions, "rt") as source:
            for line in source:
                row = json.loads(line)
                panels[(row["panel"], row["condition"])].append(row)
        for (panel, condition), rows in sorted(panels.items()):
            texts = Counter()
            reference_words = correct = outside_reference = outside_correct = exact = output_words = 0
            for row in rows:
                ref, hyp = normalize(row["reference"]), normalize(row["prediction"])
                matched = aligned_matches(ref, hyp)
                reference_words += len(ref.split())
                correct += len(matched)
                outside_reference += sum(word not in top20 for word in ref.split())
                outside_correct += sum(word not in top20 for word in matched)
                texts[hyp] += 1
                if ref == hyp:
                    exact += 1
                output_words += len(hyp.split())
            most_common, frequency = texts.most_common(1)[0]
            records.append({"group": group, "step": step, "panel": panel, "condition": condition, "utterances": len(rows), "exact_transcripts": exact, "unique_normalized_texts": len(texts), "most_common_normalized_text": most_common, "most_common_text_count": frequency, "mean_output_words": output_words / len(rows), "top20_reference_words": reference_words - outside_reference, "top20_correct_reference_words": correct - outside_correct, "outside_top20_reference_words": outside_reference, "outside_top20_correct_reference_words": outside_correct})
    records.sort(key=lambda row: (row["group"], row["step"], row["panel"], row["condition"]))
    output_path = root / "output-analysis.csv"
    with output_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(output_path)


if __name__ == "__main__":
    main()
