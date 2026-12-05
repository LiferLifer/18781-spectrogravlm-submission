import random
from collections import defaultdict, deque
from pathlib import Path

import soundfile as sf

from .io import read_jsonl, relative_path, resolve_path, write_json, write_jsonl


def index_librispeech(root, split, output):
    directory = Path(root).resolve() / split
    references = {}

    for file in directory.glob("*/*/*.trans.txt"):
        for line in file.read_text().splitlines():
            key, text = line.split(" ", 1)
            references[key] = text.strip()

    rows = []
    for path in sorted(directory.glob("*/*/*.flac")):
        info = sf.info(str(path))
        speaker, chapter, utterance = path.stem.split("-")
        rows.append({"id": path.stem, "split": split, "speaker_id": speaker, "chapter_id": chapter, "utterance_id": utterance, "audio": relative_path(path, output), "text": references[path.stem], "sample_rate": info.samplerate, "duration": info.frames / info.samplerate})

    write_jsonl(output, rows)


def balanced_order(rows, seed):
    # interleave speakers, and the chapters within each speaker, in a seeded random order
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))

    for row in sorted(rows, key=lambda r: r["id"]):
        groups[row["speaker_id"]][row["chapter_id"]].append(row)
    speakers = sorted(groups)
    rng.shuffle(speakers)
    queues = {}

    for speaker in speakers:
        chapters = sorted(groups[speaker])
        rng.shuffle(chapters)
        chapter_queues = []
        for chapter in chapters:
            utterances = groups[speaker][chapter]
            rng.shuffle(utterances)
            chapter_queues.append(deque(utterances))
        queue = []

        while any(chapter_queues):
            for chapter in chapter_queues:
                if chapter:
                    queue.append(chapter.popleft())
        queues[speaker] = deque(queue)

    ordered = []
    while any(queues.values()):
        for speaker in speakers:
            if queues[speaker]:
                ordered.append(queues[speaker].popleft())
    return ordered


def rebase_rows(rows, source, destination):
    result = []
    for row in rows:
        item = {**row, "audio": relative_path(resolve_path(row["audio"], source), destination)}
        if "tiles" in row:
            item["tiles"] = [{**tile, "image": relative_path(resolve_path(tile["image"], source), destination)} for tile in row["tiles"]]
        result.append(item)
    return result


def prepare_dataset(workspace, seed=2026, include_tests=False, include_training=True, train_utterances=None, eval_utterances=None):
    directory = workspace.data / "manifests" / f"train-{train_utterances or 'all'}-eval-{eval_utterances or 'all'}-seed-{seed}"
    splits = ["dev-clean", "dev-other"]

    if include_training:
        splits.insert(0, "train-clean-100")
    if include_tests:
        splits += ["test-clean", "test-other"]
    registry = {}

    for split in splits:
        index = workspace.data / "indexes" / f"{split}.jsonl"
        if not index.exists():
            index_librispeech(workspace.data / "raw/LibriSpeech", split, index)
        rows = read_jsonl(index)
        limit = train_utterances if split == "train-clean-100" else eval_utterances
        if limit:
            rows = balanced_order(rows, seed)[:limit]
        rows.sort(key=lambda r: r["id"])
        destination = directory / f"{split}.jsonl"
        write_jsonl(destination, rebase_rows(rows, index, destination))
        registry[split] = {"manifest": str(destination), "utterances": len(rows), "seconds": sum(r["duration"] for r in rows), "speakers": len({r["speaker_id"] for r in rows})}

    write_json(directory / "dataset.json", {"seed": seed, "train_utterances": train_utterances, "eval_utterances": eval_utterances, "splits": registry})
    return registry
