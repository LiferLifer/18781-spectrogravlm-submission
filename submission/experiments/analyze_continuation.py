import argparse
import json
from pathlib import Path

from analyze_results import training_top20
from analyze_transfer import PANELS, load_panel, paired_difference


CONTROL = "continue"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    args = parser.parse_args()
    top20 = training_top20()
    protocol = json.loads((args.results / "protocol.json").read_text())
    conditions = {"start": args.start}
    for group in protocol["groups"]:
        for step in protocol["training"]["evaluated_steps"]:
            conditions[f"{group}/step-{step}"] = args.results / group / "evaluation" / f"step-{step}"
    records = {}
    output = {"normalizer": "whisper-en", "conditions": {}, "comparisons": {}}
    for condition, directory in conditions.items():
        records[condition], output["conditions"][condition] = {}, {}
        for panel in PANELS:
            rows, summary = load_panel(directory / panel, top20)
            records[condition][panel] = rows
            output["conditions"][condition][panel] = summary
    pairs = [(condition, "start") for condition in conditions if condition != "start"]
    for condition in conditions:
        group, _, step = condition.partition("/step-")
        if condition != "start" and group != CONTROL:
            pairs.append((condition, f"{CONTROL}/step-{step}"))
    for condition, reference in pairs:
        output["comparisons"][f"{condition} versus {reference}"] = {panel: paired_difference(records[condition][panel], records[reference][panel]) for panel in ("dev-clean", "dev-other")}
    destination = args.results / "analysis.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for condition, panels in output["conditions"].items():
        scores = ", ".join(f"{panel}: {panels[panel]['total']['wer']:.2%}" for panel in PANELS)
        print(f"{condition}: {scores}")
    for name, panels in output["comparisons"].items():
        scores = ", ".join(f"{panel}: {result['wer_difference_percentage_points']:+.2f} [{result['paired_bootstrap_95_percent_interval'][0]:+.2f}, {result['paired_bootstrap_95_percent_interval'][1]:+.2f}]" for panel, result in panels.items())
        print(f"{name}: {scores}")
    print(destination)


if __name__ == "__main__":
    main()
