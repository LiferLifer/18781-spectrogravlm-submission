import collections
import difflib
import gzip
import json
import math
import re
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
ALIGNMENTS = RESULTS / "qwen35-error-analysis-T2H128" / "word-alignments"
OUTPUT = RESULTS / "qwen35-error-analysis-T2H128" / "analysis.json"
SPLITS = ("dev-clean", "dev-other", "test-clean", "test-other")

FULL = {"greedy": RESULTS / "qwen35-transfer-evaluation-bf16/T2H128/full-greedy", "rescored": RESULTS / "qwen35-ctc-rescoring-6400-bf16/T2H128/full-rescored/ctc-0.1-length-0.0"}
SUBSETS = {"reader on Whisper states, 30 s windows": RESULTS / "qwen35-frontend-comparison-6400-bf16/audio-staged/step-1600/predictions.jsonl.gz", "reader on Whisper states, per tile": RESULTS / "qwen35-transfer-learning-6400-bf16/audio-reader/evaluation", "images, 78 ms per column": RESULTS / "qwen35-representation-transfer-6400-bf16/T2H128/evaluation/step-2400", "images, 39 ms per column": RESULTS / "qwen35-representation-transfer-6400-bf16/T4H64/evaluation/step-2400"}
WHISPER = RESULTS / "B2-small-20261111"

FUNCTION_WORDS = set("a an the and or but nor if so than then that this these those there here of to in on at by for with from as into onto upon over under about after before up down out off through between against among without within i me my mine we us our ours you your yours he him his she her hers it its they them their theirs one ones is am are was were be been being have has had do does did done will would shall should can could may might must not no yes all any some each every both either neither such what which who whom whose when where why how".split())
SUFFIXES = sorted(["ing", "ed", "es", "s", "d", "er", "est", "ly", "'s"], key=len, reverse=True)
DURATION_BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40)]
FREQUENCY_BINS = [("0", 0, 0), ("1-9", 1, 9), ("10-99", 10, 99), ("100-999", 100, 999), (">=1000", 1000, math.inf)]


def basic_normalize(text):
    text = text.lower().replace("’", "'")
    return " ".join(re.sub(r"[^a-z0-9'\s]", " ", text).split())


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        cost[0][j], back[0][j] = j, "I"
    for i in range(1, n + 1):
        cost[i][0], back[i][0] = i, "D"
        for j in range(1, m + 1):
            diagonal = cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1])
            deletion = cost[i - 1][j] + 1
            insertion = cost[i][j - 1] + 1
            best = min(diagonal, deletion, insertion)
            cost[i][j] = best
            if diagonal == best:
                back[i][j] = "C" if ref[i - 1] == hyp[j - 1] else "S"
            elif deletion == best:
                back[i][j] = "D"
            else:
                back[i][j] = "I"
    ops, i, j = [], n, m
    while i or j:
        op = back[i][j]
        if op in ("C", "S"):
            ops.append((op, i - 1, j - 1))
            i, j = i - 1, j - 1
        elif op == "D":
            ops.append((op, i - 1, None))
            i -= 1
        else:
            ops.append((op, None, j - 1))
            j -= 1
    return ops[::-1]


def counts(ops):
    c = collections.Counter(op for op, _, _ in ops)
    return {"N": c["C"] + c["S"] + c["D"], "C": c["C"], "S": c["S"], "D": c["D"], "I": c["I"]}


def add(total, part):
    for key, value in part.items():
        total[key] = total.get(key, 0) + value


def rates(total):
    total = {"C": 0, "S": 0, "D": 0, "I": 0, **total}
    n = total.get("N", 0)
    if not n:
        return total
    out = {**total, "wer": 100 * (total["S"] + total["D"] + total["I"]) / n}
    for key in ("C", "S", "D", "I"):
        out[key + "_rate"] = 100 * total[key] / n
    return out


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_evaluation(directory, split):
    metrics = json.loads((directory / split / "metrics.json").read_text())
    references = {row["id"]: row for row in read_jsonl(directory / split / "reference.jsonl")}
    rows = []
    for item in metrics["per_utterance"]:
        reference = references[item["id"]]
        ref, hyp = item["reference"].split(), item["prediction"].split()
        ops = align(ref, hyp)
        rows.append({"id": item["id"], "split": split, "ref": ref, "hyp": hyp, "ops": ops, "duration": reference["duration"], "boundaries": [tile["start"] for tile in reference["tiles"][1:]], "tiles": len(reference["tiles"])})
    return rows


def load_reader_30s(path):
    rows = []
    for item in read_jsonl(path):
        if item["panel"] not in ("dev-clean", "dev-other") or item["condition"] != "correct":
            continue
        ref, hyp = basic_normalize(item["reference"]).split(), basic_normalize(item["prediction"]).split()
        tiles = max(1, math.ceil(item["duration"] / 10 - 1e-9))
        rows.append({"id": item["id"], "split": item["panel"], "ref": ref, "hyp": hyp, "ops": align(ref, hyp), "duration": item["duration"], "boundaries": [10.0 * k for k in range(1, tiles)], "tiles": tiles})
    return rows


def load_alignments(split):
    out = {}
    for row in read_jsonl(ALIGNMENTS / f"{split}.jsonl.gz"):
        out[row["id"]] = [(word, start, end) for word, start, end in row["words"] if word]
    return out


def token_times(tokens, words):
    times = [None] * len(tokens)
    for op, i, j in align(tokens, [word for word, _, _ in words]):
        if op in ("C", "S"):
            times[i] = (words[j][1], words[j][2])
    for i, value in enumerate(times):
        if value is None:
            # an inserted or unmatched word sits between its aligned neighbours
            before = next((times[k] for k in range(i - 1, -1, -1) if times[k] is not None), None)
            after = next((times[k] for k in range(i + 1, len(times)) if times[k] is not None), None)
            if before:
                start = before[1]
            elif after:
                start = after[0]
            else:
                start = 0.0
            end = after[0] if after else start
            times[i] = (start, max(start, end))
    return times


def reference_ops(row):
    per_word = [None] * len(row["ref"])
    for op, i, _ in row["ops"]:
        if op != "I":
            per_word[i] = op
    return per_word


def tile_group(tiles):
    if tiles >= 3:
        return "3+"
    return str(tiles)


def time_window(centre):
    if centre < 10:
        return "0-10 s"
    if centre < 20:
        return "10-20 s"
    return "after 20 s"


def boundary_place(start, end, centre, boundary):
    if start < boundary < end:
        return "word cut by the boundary"
    if abs(centre - boundary) < 0.5:
        return "within 0.5 s"
    if abs(centre - boundary) < 1.5:
        return "0.5-1.5 s"
    return "farther"


def positional(rows, alignments):
    windows = collections.defaultdict(dict)
    boundary = collections.defaultdict(dict)
    long_runs, long_words, long_output, long_deleted, deleted_in_runs, terminal = [], 0, 0, 0, 0, 0
    for row in rows:
        times = token_times(row["ref"], alignments[row["id"]])
        per_word = reference_ops(row)
        group = tile_group(row["tiles"])
        for op, (start, end) in zip(per_word, times):
            centre = (start + end) / 2
            add(windows[f"{group} tiles, {time_window(centre)}"], {"N": 1, op: 1})
            if row["tiles"] == 2:
                add(boundary[boundary_place(start, end, centre, row["boundaries"][0])], {"N": 1, op: 1})
        if row["tiles"] < 3:
            continue
        long_words += len(per_word)
        long_output += len(row["hyp"])
        long_deleted += per_word.count("D")
        k = len(per_word) - 1
        while k >= 0 and per_word[k] == "D":
            k -= 1
        terminal += len(per_word) - 1 - k
        best, k = None, 0
        while k < len(per_word):
            if per_word[k] != "D":
                k += 1
                continue
            j = k
            while j + 1 < len(per_word) and per_word[j + 1] == "D":
                j += 1
            if j - k + 1 >= 10:
                deleted_in_runs += j - k + 1
                if best is None or j - k > best[0]:
                    best = (j - k, times[k][0], times[j][1])
            k = j + 1
        if best:
            long_runs.append(best)
    return {"by_time_window": {key: rates(value) for key, value in sorted(windows.items())}, "two_tile_boundary": {key: rates(value) for key, value in boundary.items()}, "recordings_over_20s": {"recordings": sum(row["tiles"] >= 3 for row in rows), "reference_words": long_words, "output_words": long_output, "deleted_words": long_deleted, "deleted_words_in_runs_of_10_or_more": deleted_in_runs, "deleted_words_at_the_end": terminal, "recordings_with_a_run_of_10_or_more": len(long_runs), "longest_run_start_s": statistics.median([run[1] for run in long_runs]) if long_runs else None, "longest_run_end_s": statistics.median([run[2] for run in long_runs]) if long_runs else None}}


def grouped(rows):
    by_count, by_duration, by_length = (collections.defaultdict(dict) for _ in range(3))
    for row in rows:
        part = {**counts(row["ops"]), "utterances": 1}
        add(by_count[str(row["tiles"])], part)
        add(by_length["up to 20 s" if row["tiles"] <= 2 else "over 20 s"], part)
        for low, high in DURATION_BINS:
            if low < row["duration"] <= high:
                add(by_duration[f"{low}-{high} s"], part)
    total_deleted = sum(value["D"] for value in by_count.values())
    return {"by_tile_count": {key: rates(value) for key, value in sorted(by_count.items())}, "by_duration": {key: rates(by_duration[key]) for key in (f"{low}-{high} s" for low, high in DURATION_BINS)}, "by_length": {key: rates(value) for key, value in by_length.items()}, "share_of_deletions_from_recordings_over_20s": 100 * by_length["over 20 s"].get("D", 0) / total_deleted}


def stem(word):
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def substitution_kind(ref, hyp, lexicon):
    if ref in FUNCTION_WORDS and hyp in FUNCTION_WORDS:
        return "function word for function word"
    if stem(ref) == stem(hyp) or (min(len(ref), len(hyp)) >= 4 and (ref.startswith(hyp) or hyp.startswith(ref)) and abs(len(ref) - len(hyp)) <= 3):
        return "inflection or same stem"
    if hyp not in lexicon and not hyp.isdigit():
        return "non-word spelling"
    if difflib.SequenceMatcher(None, ref, hyp).ratio() >= 0.5:
        return "similar spelling"
    return "other"


def word_analysis(rows, train_counts, lexicon):
    kinds = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    pairs, deleted, inserted, unseen_correct = (collections.defaultdict(collections.Counter) for _ in range(4))
    frequency = collections.defaultdict(lambda: collections.defaultdict(dict))
    function_share = collections.defaultdict(collections.Counter)
    for row in rows:
        group = "clean" if row["split"].endswith("clean") else "other"
        for op, i, j in row["ops"]:
            if op == "I":
                inserted[group][row["hyp"][j]] += 1
                function_share[group]["I function"] += row["hyp"][j] in FUNCTION_WORDS
                function_share[group]["I"] += 1
                continue
            word = row["ref"][i]
            # the normalizer writes numbers as digits, unlike the training transcripts
            if any(ch.isdigit() for ch in word):
                function_share[group]["numbers"] += 1
            else:
                count = train_counts.get(word, 0)
                name = next(name for name, low, high in FREQUENCY_BINS if low <= count <= high)
                add(frequency[group][name], {"N": 1, op: 1})
                if op == "C" and count == 0:
                    unseen_correct[group][word] += 1
            if op == "D":
                deleted[group][word] += 1
                function_share[group]["D function"] += word in FUNCTION_WORDS
                function_share[group]["D"] += 1
            if op == "S":
                hyp = row["hyp"][j]
                kind = substitution_kind(word, hyp, lexicon)
                kinds[group][kind] += 1
                pairs[group][f"{word} -> {hyp}"] += 1
                if len(examples[kind]) < 80 and row["split"] in ("dev-clean", "test-clean"):
                    context = " ".join(row["ref"][max(0, i - 3) : i + 4])
                    examples[kind].append({"id": row["id"], "ref": word, "hyp": hyp, "context": context})
    out = {}
    for group in ("clean", "other"):
        total = sum(kinds[group].values())
        n = sum(value["N"] for value in frequency[group].values())
        out[group] = {"substitution_kinds": {k: {"count": v, "share": 100 * v / total} for k, v in kinds[group].most_common()}, "top_substitutions": pairs[group].most_common(40), "top_deleted": deleted[group].most_common(20), "top_inserted": inserted[group].most_common(20), "function_word_share": {"deletions": 100 * function_share[group]["D function"] / function_share[group]["D"], "insertions": 100 * function_share[group]["I function"] / function_share[group]["I"]}, "by_training_frequency": {name: {**rates(frequency[group][name]), "share_of_reference_words": 100 * frequency[group][name]["N"] / n} for name, _, _ in FREQUENCY_BINS}, "correct_words_unseen_in_training": unseen_correct[group].most_common(60), "reference_numbers_excluded_from_frequency": function_share[group]["numbers"]}
    out["examples"] = examples
    return out


def whisper_subsets(panels):
    result = {}
    for split in ("dev-clean", "dev-other"):
        ids = set(panels[split]["ids"])
        total = {}
        for item in read_jsonl(WHISPER / f"{split}.jsonl"):
            if item["id"] in ids:
                add(total, {"N": item["reference_words"], "S": item["substitutions"], "D": item["deletions"], "I": item["insertions"], "utterances": 1})
        result[split] = rates(total)
    return result


def length_statistics(durations, lengths):
    return {"recordings": len(durations), "hours": sum(durations) / 3600, "mean_duration_s": statistics.mean(durations), "max_duration_s": max(durations), "over_10s": sum(d > 10 for d in durations), "over_20s": sum(d > 20 for d in durations), "mean_words": statistics.mean(lengths), "max_words": max(lengths), "over_60_words": sum(n > 60 for n in lengths)}


def whisper_control():
    rows = collections.defaultdict(dict)
    for split in SPLITS:
        for item in read_jsonl(WHISPER / f"{split}.jsonl"):
            tiles = max(1, math.ceil(item["duration"] / 10 - 1e-9))
            part = {"N": item["reference_words"], "S": item["substitutions"], "D": item["deletions"], "I": item["insertions"], "utterances": 1}
            add(rows[f"{split}, {tile_group(tiles)} tiles"], part)
    return {key: rates(value) for key, value in sorted(rows.items())}


def main():
    protocol = json.loads((RESULTS / "qwen35-adaptation-6400-bf16/protocol.json").read_text())
    train_ids = set(protocol["training"]["ids_in_manifest_order"])
    train_counts, train_vocabulary, durations, lengths = collections.Counter(), set(), [], []
    for row in read_jsonl(ALIGNMENTS / "train-clean-100.jsonl.gz"):
        words = [basic_normalize(word) for word, _, _ in row["words"] if word]
        train_vocabulary.update(words)
        if row["id"] in train_ids:
            train_counts.update(words)
            durations.append(row["duration"])
            lengths.append(len(words))
    dictionary = {line.strip().lower() for line in open("/usr/share/dict/words") if line.strip()}
    alignments = {split: load_alignments(split) for split in ("dev-clean", "dev-other")}

    result = {"training_recordings": {**length_statistics(durations, lengths), "word_types": len(train_counts)}, "evaluation_recordings": {}}
    for split in SPLITS:
        references = read_jsonl(FULL["rescored"] / split / "reference.jsonl")
        result["evaluation_recordings"][split] = length_statistics([row["duration"] for row in references], [len(row["text"].split()) for row in references])
    full = {name: {split: load_evaluation(path, split) for split in SPLITS} for name, path in FULL.items()}
    reference_vocabulary = {word for rows in full["rescored"].values() for row in rows for word in row["ref"]}
    lexicon = dictionary | train_vocabulary | reference_vocabulary

    result["complete_splits"] = {}
    for name, splits in full.items():
        entry = {}
        for split, rows in splits.items():
            total = {}
            for row in rows:
                add(total, counts(row["ops"]))
            entry[split] = {"total": rates(total), **grouped(rows)}
            if split in alignments:
                entry[split]["positions"] = positional(rows, alignments[split])
        entry["words"] = word_analysis([row for rows in splits.values() for row in rows], train_counts, lexicon)
        result["complete_splits"][name] = entry

    result["development_subsets"] = {}
    for name, path in SUBSETS.items():
        rows = load_reader_30s(path) if path.name.endswith(".gz") else [row for split in ("dev-clean", "dev-other") for row in load_evaluation(path, split)]
        entry = {}
        for split in ("dev-clean", "dev-other"):
            part = [row for row in rows if row["split"] == split]
            total = {}
            for row in part:
                add(total, counts(row["ops"]))
            entry[split] = {"total": rates(total), **grouped(part), "positions": positional(part, alignments[split])}
        result["development_subsets"][name] = entry
    result["whisper_small_by_tiles"] = whisper_control()
    result["whisper_small_development_subsets"] = whisper_subsets(protocol["evaluation"]["panels"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=1, default=list))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
