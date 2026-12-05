import argparse
import json
from pathlib import Path

from analyze_results import training_top20
from analyze_transfer import load_panel, paired_difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", required=True)
    parser.add_argument("--condition", action="append", required=True, help="name=directory")
    parser.add_argument("--compare", action="append", default=[], help="new:reference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    top20 = training_top20()
    conditions = dict(item.split("=", 1) for item in args.condition)
    output = {"normalizer": "whisper-en", "conditions": {}, "comparisons": {}}
    records = {}
    for name, directory in conditions.items():
        records[name] = {}
        output["conditions"][name] = {"directory": directory}
        for split in args.sets:
            rows, summary = load_panel(Path(directory) / split, top20)
            records[name][split] = rows
            output["conditions"][name][split] = summary
    for pair in args.compare:
        new, reference = pair.split(":")
        output["comparisons"][f"{new} versus {reference}"] = {split: paired_difference(records[new][split], records[reference][split]) for split in args.sets}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for name in conditions:
        totals = [output["conditions"][name][split]["total"] for split in args.sets]
        scores = ", ".join(f"{split} {total['wer']:.2%} (correct {total['correct_reference_words']:,}, insertions {total['insertions']:,})" for split, total in zip(args.sets, totals))
        print(f"{name}: {scores}")
    for name, sets in output["comparisons"].items():
        scores = ", ".join(f"{split} {result['wer_difference_percentage_points']:+.2f} [{result['paired_bootstrap_95_percent_interval'][0]:+.2f}, {result['paired_bootstrap_95_percent_interval'][1]:+.2f}]" for split, result in sets.items())
        print(f"{name}: {scores}")
    print(args.output)


if __name__ == "__main__":
    main()
