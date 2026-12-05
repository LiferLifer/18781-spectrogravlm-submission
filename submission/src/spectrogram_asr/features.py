import math

import librosa
import numpy as np
from PIL import Image


def log_mel(audio, sample_rate, config):
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    target = config["sample_rate"]

    if sample_rate != target:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target)

    power = librosa.feature.melspectrogram(y=audio, sr=target, n_fft=config["n_fft"], win_length=config["win_length"], hop_length=config["hop_length"], n_mels=config["n_mels"], fmin=config["fmin"], fmax=config["fmax"], power=2.0, center=True, pad_mode="constant", window="hann", norm="slaney", htk=False)
    # fixed dB reference over the corpus, no per-image normalization
    db = librosa.power_to_db(power, ref=1.0, top_db=None)
    return db, len(audio) / target


def render_tiles(db, duration, experiment, render):
    rate = experiment["width"] / experiment["tile_seconds"]
    width = max(1, math.ceil(duration * rate - 1e-9))
    lo, hi = render["db_min"], render["db_max"]
    gray = np.rint(np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    # low frequencies at the bottom; resize the whole utterance once before cropping tiles
    full = Image.fromarray(np.flipud(gray)).resize((width, render["height"]), Image.Resampling.BILINEAR)
    tiles = []

    for offset in range(0, width, experiment["width"]):
        effective_width = min(experiment["width"], width - offset)
        padded_width = math.ceil(effective_width / render["alignment"]) * render["alignment"]
        image = Image.new("RGB", (padded_width, render["height"]), (render["padding_value"],) * 3)
        image.paste(full.crop((offset, 0, offset + effective_width, render["height"])).convert("RGB"), (0, 0))
        tiles.append((image, {"start": offset / rate, "end": min(duration, (offset + effective_width) / rate), "width": padded_width, "height": render["height"], "content_width": effective_width, "padding_right": padded_width - effective_width, "expected_visual_tokens": padded_width * render["height"] // (32 * 32)}))
    return tiles
