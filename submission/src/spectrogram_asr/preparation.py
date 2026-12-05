from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from .audio import load_audio
from .datasets import rebase_rows
from .features import log_mel, render_tiles
from .io import read_jsonl, resolve_path, write_jsonl


def render_row(row, config, directories):
    audio = load_audio(row["audio"], config["audio"]["sample_rate"])
    db, duration = log_mel(audio, config["audio"]["sample_rate"], config["audio"])
    render = {**config["render"], "db_min": config["audio"]["db_min"], "db_max": config["audio"]["db_max"]}
    result = {}

    for representation, directory in directories.items():
        tiles = []
        for number, (image, metadata) in enumerate(render_tiles(db, duration, config["experiments"][representation], render)):
            path = directory / f"{row['id']}.{number:03d}.png"
            image.save(path)
            tiles.append({**metadata, "image": str(path)})
        result[representation] = {**row, "representation": representation, "tiles": tiles, "expected_visual_tokens": sum(tile["expected_visual_tokens"] for tile in tiles)}
    return result


def prepare_variants(workspace, manifest, config, representations=("E1",), workers=8):
    manifest = Path(manifest)
    outputs = {representation: manifest.parent / f"{manifest.stem}.{representation}.jsonl" for representation in representations}
    directories = {representation: workspace.data / "images" / representation for representation in representations if not outputs[representation].exists()}

    if directories:
        for directory in directories.values():
            directory.mkdir(parents=True, exist_ok=True)
        rows = [{**row, "audio": str(resolve_path(row["audio"], manifest))} for row in read_jsonl(manifest)]

        def render(row):
            return render_row(row, config, directories)

        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            rendered = list(tqdm(pool.map(render, rows), total=len(rows), desc=f"Spectrograms: {manifest.stem}"))
        for representation in directories:
            output = outputs[representation]
            write_jsonl(output, rebase_rows([item[representation] for item in rendered], output, output))
    return {representation: str(output) for representation, output in outputs.items()}
