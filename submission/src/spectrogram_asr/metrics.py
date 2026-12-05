import re
from pathlib import Path

from .io import read_jsonl, write_json


def basic_normalize(text):
    text = text.lower().replace("’", "'")
    return " ".join(re.sub(r"[^a-z0-9'\s]", " ", text).split())


def edit_counts(reference, hypothesis):
    # each cell holds (cost, substitutions, deletions, insertions)
    ref, hyp = reference.split(), hypothesis.split()
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]

    for i, word in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, candidate in enumerate(hyp, 1):
            cost, sub, delete, insert = previous[j - 1]
            changed = int(word != candidate)
            diagonal = (cost + changed, sub + changed, delete, insert)
            c, s, d, k = previous[j]
            deletion = (c + 1, s, d + 1, k)
            c, s, d, k = current[j - 1]
            insertion = (c + 1, s, d, k + 1)
            current.append(min([diagonal, deletion, insertion], key=lambda value: value[0]))
        previous = current
    _, s, d, i = previous[-1]
    return {"substitutions": s, "deletions": d, "insertions": i, "reference_words": len(ref)}


def score(reference_file, prediction_file, output, normalizer="whisper-en"):
    references = {row["id"]: row for row in read_jsonl(reference_file)}
    predictions = {row["id"]: row for row in read_jsonl(prediction_file)}
    if normalizer == "whisper-en":
        from whisper.normalizers import EnglishTextNormalizer

        normalize = EnglishTextNormalizer()
    else:
        normalize = basic_normalize
    totals = {"substitutions": 0, "deletions": 0, "insertions": 0, "reference_words": 0}
    details = []

    for key, row in references.items():
        ref, hyp = normalize(row["text"]), normalize(predictions[key]["prediction"])
        counts = edit_counts(ref, hyp)
        details.append({"id": key, "reference": ref, "prediction": hyp, **counts})
        for name in totals:
            totals[name] += counts[name]

    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    result = {"reference_manifest": str(Path(reference_file).resolve()), "predictions": str(Path(prediction_file).resolve()), "normalizer": normalizer, "utterances": len(details), **totals, "wer": errors / totals["reference_words"], "per_utterance": details}
    values = list(predictions.values())

    if all("elapsed_seconds" in row for row in values):
        result["inference_seconds"] = sum(row["elapsed_seconds"] for row in values)
    if all("hit_generation_limit" in row for row in values):
        result["generation_limit_hits"] = sum(bool(row["hit_generation_limit"]) for row in values)
    if all("generated_tokens" in row for row in values):
        result["generated_tokens"] = sum(row["generated_tokens"] for row in values)

    write_json(output, result)
    summary = dict(result)
    del summary["per_utterance"]
    return summary
