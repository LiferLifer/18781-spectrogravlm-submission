import json
import subprocess
import tarfile
from pathlib import Path

import requests
from tqdm.auto import tqdm
from huggingface_hub import snapshot_download
ROOT = Path(__file__).resolve().parents[2]


def registry():
    return json.loads((ROOT / "configs/assets.json").read_text())


def download_corpus(workspace, splits):
    for split in splits:
        if (workspace.data / "raw/LibriSpeech" / split).is_dir():
            continue

        archive = workspace.cache / "archives" / f"{split}.tar.gz"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            partial = archive.with_name(archive.name + ".partial")
            with requests.get(f"https://www.openslr.org/resources/12/{split}.tar.gz", stream=True, timeout=60) as response:
                response.raise_for_status()
                with partial.open("wb") as file:
                    for block in tqdm(response.iter_content(2**20), desc=archive.name, unit="MB"):
                        file.write(block)
            partial.replace(archive)
        with tarfile.open(archive) as tar:
            tar.extractall(workspace.data / "raw", filter="data")


def ensure_repository(workspace, key):
    spec = registry()["repositories"][key]
    path = workspace.cache / "repositories" / key

    if not path.exists():
        subprocess.run(["git", "clone", spec["url"], str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", spec["revision"]], check=True)
    return path


def ensure_model(workspace, key):
    spec = registry()["models"][key]
    path = workspace.weights / key / spec["revision"]
    snapshot_download(spec["repo"], revision=spec["revision"], local_dir=str(path), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "LICENSE*"], max_workers=2)
    return path
