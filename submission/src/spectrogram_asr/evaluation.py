import json
from pathlib import Path

from tqdm.auto import tqdm

from .datasets import rebase_rows
from .io import read_jsonl, write_json, write_jsonl
from .metrics import score


def evaluate_rows(session, rows, manifest, directory, control, batch_size, donor_pool=None):
    directory = Path(directory)
    write_json(directory / "settings.json", {"ids": [r["id"] for r in rows], "control": control, "prompt": session.config.get("prompt"), "decode": session.metadata})
    predictions = directory / "predictions.jsonl"
    finished = set()
    if predictions.exists():
        finished = {row["id"] for row in read_jsonl(predictions)}
    # shortest recordings first, so that each batch has similar lengths
    pending = sorted([r for r in rows if r["id"] not in finished], key=lambda r: (r["duration"], r["id"]))

    with predictions.open("a") as file, tqdm(total=len(rows), initial=len(finished), desc=f"{Path(manifest).stem} | {control}", unit="utt") as progress:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            for result in session.predict_batch(batch, manifest, control, donor_pool):
                file.write(json.dumps(result) + "\n")
                file.flush()
            progress.update(len(batch))
    reference = directory / "reference.jsonl"
    write_jsonl(reference, rebase_rows(rows, manifest, reference))
    return score(reference, predictions, directory / "metrics.json")


def evaluate(session, manifests, output, batch_size):
    results = {}
    for split, manifest in manifests.items():
        rows = read_jsonl(manifest)
        metric = evaluate_rows(session, rows, manifest, Path(output) / split / "correct", "correct", batch_size, rows)
        results[split] = metric
        print(f"{split}: WER {metric['wer']:.2%}, S/D/I {metric['substitutions']}/{metric['deletions']}/{metric['insertions']}", flush=True)
    return results
