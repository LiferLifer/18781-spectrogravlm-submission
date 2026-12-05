import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration, set_seed

from spectrogram_asr.audio import load_audio
from spectrogram_asr.io import read_config, read_jsonl, resolve_path, write_json
from spectrogram_asr.qwen import chat_text, configure_generation, configure_training, eos_ids, load_processor, reset_merger, set_cache


# whisper-small encoder: 16 kHz audio, one state per 320 samples, 30 s windows, 768 channels
RATE, HOP, WINDOW, WIDTH = 16000, 320, 480000, 768
FRAME_GROUP, FRAME_STRIDE = 4, 2
PROMPT = "Transcribe the English speech represented by these audio features. The features follow one recording in chronological order. Return only the transcript, without explanations or timestamps."


def frame_count(samples):
    return (samples + HOP - 1) // HOP


def token_count(frames):
    return (frames + FRAME_STRIDE - 1) // FRAME_STRIDE


def feature_file(root, uid):
    return Path(root) / "features" / (uid + ".npz")


def frame_windows(states):
    # windows of four states with stride two, zero-padded at the end
    count = token_count(len(states))
    padding = (count - 1) * FRAME_STRIDE + FRAME_GROUP - len(states)
    return F.pad(states, (0, 0, 0, padding)).unfold(0, FRAME_GROUP, FRAME_STRIDE).transpose(1, 2).contiguous()


class AudioCache:
    def __init__(self, root):
        self.root = Path(root)
        self.index = read_config(self.root / "index.json")

    def __getitem__(self, uid):
        with np.load(feature_file(self.root, uid)) as saved:
            return torch.from_numpy(saved["features"])


def recording_path(row, manifest, root):
    if root is None:
        return resolve_path(row["audio"], manifest)
    speaker, chapter, _ = row["id"].split("-")
    return root / row["split"] / speaker / chapter / (row["id"] + ".flac")


@torch.inference_mode()
def prepare_cache(args):
    import whisper
    from whisper.model import AudioEncoder

    device = torch.device(args.device)
    output = args.audio_cache
    index = read_config(output / "index.json") if (output / "index.json").exists() else {}
    recordings = {}
    for manifest in args.manifest:
        for row in read_jsonl(manifest):
            recordings[row["id"]] = recording_path(row, manifest, args.audio_root)
    state = torch.load(args.whisper_checkpoint, map_location="cpu", weights_only=True)
    encoder = AudioEncoder(*(state["dims"][key] for key in ("n_mels", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer")))
    encoder.load_state_dict({key.removeprefix("encoder."): value for key, value in state["model_state_dict"].items() if key.startswith("encoder.")})
    encoder.requires_grad_(False).eval().to(device)
    pending, parts, metadata = [], {}, {}

    def flush():
        mel = torch.stack([chunk[3] for chunk in pending]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            encoded = encoder(mel)
        for (uid, valid, last, _), states in zip(pending, encoded):
            parts[uid].append(states[:valid].float().cpu().numpy())
            if last:
                features = np.concatenate(parts.pop(uid), axis=0)
                target = feature_file(output, uid)
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, features=features)
                index[uid] = metadata.pop(uid)
        pending.clear()
        write_json(output / "index.json", index)

    for uid, path in recordings.items():
        if uid in index:
            continue
        waveform = load_audio(path, RATE)
        parts[uid] = []
        metadata[uid] = {"samples": len(waveform), "frames": frame_count(len(waveform)), "source_path": str(path.resolve())}
        # each 30 s window is encoded separately and only the states inside the recording are kept
        for begin in range(0, len(waveform), WINDOW):
            chunk = waveform[begin : begin + WINDOW]
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk, WINDOW), n_mels=80)
            pending.append((uid, frame_count(len(chunk)), begin + WINDOW >= len(waveform), mel))
            if len(pending) == args.batch_size:
                flush()
    if pending:
        flush()


def audio_batch(processor, rows, states, prompt=PROMPT, training=True, windows=frame_windows):
    # the single image placeholder of the chat template is expanded to one token per state window
    tokenizer = processor.tokenizer
    marker = tokenizer.convert_tokens_to_ids(processor.image_token)
    prefix = tokenizer.encode(chat_text(processor, [None], prompt), add_special_tokens=False)
    slot = prefix.index(marker)
    ids, labels, windows, masks = [], [], [], []
    for row, features in zip(rows, states):
        window = windows(features)
        windows.append(window)
        expanded = prefix[:slot] + [marker] * len(window) + prefix[slot + 1 :]
        suffix = []
        if training:
            full = tokenizer.encode(chat_text(processor, [None], prompt, row["text"].strip()), add_special_tokens=False)
            suffix = full[len(prefix) :]
            labels.append(torch.tensor([-100] * len(expanded) + suffix))
        tokens = torch.tensor(expanded + suffix)
        ids.append(tokens)
        masks.append(torch.ones_like(tokens))
    pad = torch.nn.utils.rnn.pad_sequence
    side = "right" if training else "left"
    batch = {"input_ids": pad(ids, batch_first=True, padding_value=tokenizer.pad_token_id, padding_side=side), "attention_mask": pad(masks, batch_first=True, padding_side=side), "audio_windows": torch.cat(windows)}
    if training:
        batch["labels"] = pad(labels, batch_first=True, padding_value=-100, padding_side=side)
    return batch


class AudioCollator:
    def __init__(self, processor, cache, prompt=PROMPT, windows=frame_windows):
        self.processor = processor
        self.cache = cache
        self.prompt = prompt
        self.windows = windows

    def __call__(self, rows):
        return audio_batch(self.processor, rows, [self.cache[row["id"]] for row in rows], self.prompt, windows=self.windows)


class AudioPrefixQwen(Qwen3_5ForConditionalGeneration):
    # the qwen merger serves as the connector from state windows to language-model inputs
    def audio_inputs(self, input_ids, attention_mask, audio_windows):
        embedding = self.get_input_embeddings()
        ids = input_ids.to(embedding.weight.device)
        mask = attention_mask.to(ids.device)
        projector = self.model.visual.merger
        features = audio_windows.to(next(projector.parameters()))
        projected = projector(features.reshape(-1, features.shape[-1]))
        slots = ids == self.config.image_token_id
        embeds = embedding(ids)
        # one chronological position per token, identical on all rotary axes
        return {"inputs_embeds": embeds.masked_scatter(slots.unsqueeze(-1), projected.to(embeds)), "attention_mask": mask, "position_ids": (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)}

    def forward(self, input_ids=None, attention_mask=None, audio_windows=None, inputs_embeds=None, position_ids=None, labels=None, past_key_values=None, logits_to_keep=0, **kwargs):
        if audio_windows is not None:
            prepared = self.audio_inputs(input_ids, attention_mask, audio_windows)
            input_ids = None
            inputs_embeds = prepared["inputs_embeds"]
            position_ids = prepared["position_ids"]
            attention_mask = prepared["attention_mask"]
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, position_ids=position_ids, labels=labels, past_key_values=past_key_values, logits_to_keep=logits_to_keep, **kwargs)


def load_audio_model(checkpoint, fresh=False, dtype=torch.bfloat16, device="cuda"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AudioPrefixQwen.from_pretrained(checkpoint, dtype=dtype, attn_implementation="sdpa")
    if fresh:
        reset_merger(model)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.use_cache = True
    return model.to(device)


def train(args):
    from transformers import TrainerCallback

    from spectrogram_asr.training import export_completed_checkpoint
    from spectrogram_asr.training_common import latest_checkpoint, run_training

    rows = read_jsonl(args.manifest)
    cache = AudioCache(args.audio_cache)
    processor = load_processor(args.model)
    checkpoint = latest_checkpoint(args.output / "checkpoints")
    if checkpoint is not None:
        progress = read_config(Path(checkpoint) / "trainer_state.json")
        if progress["global_step"] >= (args.stop_after or progress["max_steps"]):
            print(json.dumps(export_completed_checkpoint(args.output, checkpoint, processor.save_pretrained), indent=2), flush=True)
            return
    set_seed(args.seed)
    model = load_audio_model(args.model, fresh=True)
    model, parameters = configure_training(model, "llm+merger")
    configure_generation(model, processor)
    set_cache(model, False)
    # the connector trains alone for the first 800 updates, then together with the language model
    options = {"device": "cuda", "dtype": "bfloat16", "batch_size": 1, "gradient_accumulation": 8, "epochs": 2, "learning_rate": args.learning_rate, "component_learning_rates": {"merger": args.projector_learning_rate}, "language_unfreeze_step": 800, "seed": args.seed, "workers": args.workers, "save_steps": 200, "save_total_limit": 1, "warmup_ratio": 0.03, "weight_decay": 0.01, "logging_steps": 25}
    metadata = {"model": str(args.model), "manifest": str(args.manifest.resolve()), "training": options, "audio_cache": str(args.audio_cache.resolve()), "prompt": args.prompt, "parameters": parameters}
    callbacks = []
    if args.stop_after:

        class StopAfter(TrainerCallback):
            def on_step_end(self, training_args, state, control, **kwargs):
                if state.global_step >= args.stop_after:
                    control.should_save = True
                    control.should_training_stop = True

        callbacks.append(StopAfter())

    def save_assets(directory):
        processor.save_pretrained(directory)
        write_json(Path(directory) / "audio_frontend.json", {"prompt": args.prompt})

    result = run_training(model, rows, AudioCollator(processor, cache, args.prompt), save_assets, args.output, options, metadata, callbacks=callbacks)
    print(json.dumps(result, indent=2), flush=True)


@torch.inference_mode()
def generate_batch(model, processor, batch, max_new_tokens=192, **decoding):
    prepared = model.audio_inputs(batch["input_ids"], batch["attention_mask"], batch["audio_windows"])
    ids = batch["input_ids"].to(prepared["inputs_embeds"].device)
    stops = eos_ids(model, processor.tokenizer)
    options = {"do_sample": False, "num_beams": 1}
    options.update(decoding)
    sequences = model.generate(input_ids=ids, **prepared, max_new_tokens=max_new_tokens, use_cache=True, logits_to_keep=1, eos_token_id=stops, pad_token_id=processor.tokenizer.pad_token_id, **options)
    results = []
    for sequence in sequences[:, ids.shape[1] :].tolist():
        stop = None
        for index, token in enumerate(sequence):
            if token in stops:
                stop = index
                break
        tokens = sequence if stop is None else sequence[:stop]
        results.append({"prediction": processor.tokenizer.decode(tokens, skip_special_tokens=True).strip(), "generated_tokens": len(tokens) + int(stop is not None), "hit_generation_limit": stop is None and len(tokens) == max_new_tokens})
    return results


class AudioSession:
    def __init__(self, model, processor, cache, checkpoint, prompt, max_new_tokens, windows=frame_windows):
        self.model = model
        self.processor = processor
        self.cache = cache
        self.max_new_tokens = max_new_tokens
        self.windows = windows
        self.config = {"prompt": prompt}
        self.metadata = {"model": str(checkpoint.resolve()), "dtype": "bfloat16", "max_new_tokens": max_new_tokens, "audio_cache": str(cache.root.resolve())}

    def predict_batch(self, rows, manifest, control, donor_pool=None):
        states, donors = [], []
        for row in rows:
            features = self.cache[row["id"]]
            donor_id = None
            if control == "blank":
                features = torch.zeros_like(features)
            elif control == "mismatched":
                # the states of the closest-duration other recording, cropped or padded to this length
                candidates = [other for other in donor_pool if other["id"] != row["id"]]
                donor = min(candidates, key=lambda other: (abs(other["duration"] - row["duration"]), other["id"]))
                donor_id = donor["id"]
                borrowed = self.cache[donor_id][: len(features)]
                features = F.pad(borrowed, (0, 0, 0, len(features) - len(borrowed)))
            states.append(features)
            donors.append(donor_id)
        batch = audio_batch(self.processor, rows, states, self.config["prompt"], training=False, windows=self.windows)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            generated = generate_batch(self.model, self.processor, batch, self.max_new_tokens)
        elapsed = time.perf_counter() - started
        return [{"id": row["id"], **result, "elapsed_seconds": elapsed / len(rows), "donor_id": donor_id} for row, result, donor_id in zip(rows, generated, donors)]


def evaluate(args):
    from spectrogram_asr.evaluation import evaluate_rows

    rows = read_jsonl(args.manifest)
    cache = AudioCache(args.audio_cache)
    prompt = read_config(args.model / "audio_frontend.json")["prompt"]
    model = load_audio_model(args.model).eval()
    processor = load_processor(args.model)
    configure_generation(model, processor)
    set_cache(model, True)
    session = AudioSession(model, processor, cache, args.model, prompt, args.max_new_tokens)
    print(json.dumps(evaluate_rows(session, rows, args.manifest, args.output, args.control, args.batch_size, rows), indent=2))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    cache = subparsers.add_parser("cache")
    cache.add_argument("--manifest", nargs="+", type=Path, required=True)
    cache.add_argument("--audio-root", type=Path)
    cache.add_argument("--whisper-checkpoint", type=Path, required=True)
    cache.add_argument("--audio-cache", type=Path, required=True)
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--batch-size", type=int, default=8)
    training = subparsers.add_parser("train")
    training.add_argument("--model", type=Path, required=True)
    training.add_argument("--manifest", type=Path, required=True)
    training.add_argument("--audio-cache", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--learning-rate", type=float, default=1e-5)
    training.add_argument("--projector-learning-rate", type=float, default=1e-4)
    training.add_argument("--prompt", default=PROMPT)
    training.add_argument("--stop-after", type=int)
    training.add_argument("--seed", type=int, default=2026)
    training.add_argument("--workers", type=int, default=2)
    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--model", type=Path, required=True)
    evaluation.add_argument("--manifest", type=Path, required=True)
    evaluation.add_argument("--audio-cache", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--batch-size", type=int, default=8)
    evaluation.add_argument("--control", choices=("correct", "blank", "mismatched"), default="correct")
    evaluation.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    if args.command == "cache":
        prepare_cache(args)
    elif args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
