import json
import os
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/representation.json"


def read_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_jsonl(path, rows):
    write_text(path, "".join(json.dumps(row) + "\n" for row in rows))


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2) + "\n")


def resolve_path(value, manifest):
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(manifest).resolve().parent / path).resolve()


def relative_path(path, manifest):
    return os.path.relpath(Path(path).resolve(), Path(manifest).resolve().parent)
