import argparse
import json
from pathlib import Path

from analyze_results import training_top20
from analyze_transfer import load_panel


SPLITS = ("dev-clean", "dev-other", "test-clean", "test-other")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    top20 = training_top20()
    output = {"normalizer": "whisper-en", "splits": {}}
    for split in SPLITS:
        _, summary = load_panel(args.results / "evaluation" / split / "correct", top20)
        output["splits"][split] = summary["total"]
    destination = args.results / "analysis.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for split, total in output["splits"].items():
        print(f"{split}: WER {total['wer']:.2%}, correct words {total['correct_reference_words']:,}/{total['reference_words']:,}, outside top 20 {total['outside_top20_match_fraction']:.2%}, exact {total['exact_transcripts']}, unique outputs {total['unique_normalized_outputs']}, limit hits {total['hit_generation_limit']}/{total['utterances']}")
    print(destination)


if __name__ == "__main__":
    main()
