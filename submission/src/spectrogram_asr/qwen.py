import numpy as np
from PIL import Image
from .features import log_mel, render_tiles
from .io import resolve_path
import torch
from transformers import AutoModelForImageTextToText,AutoProcessor
import librosa
import soundfile as sf
from torch.nn.utils.rnn import pad_sequence
def load_qwen(checkpoint, device, dtype):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=dtype, attn_implementation="sdpa")

    if dtype == torch.float32:
        model.float()

    model.to(device)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.use_cache = True
    return model


def reset_merger(model):
    # a new connector: normal linear weights with the vision initializer range, zero biases
    for layer in model.model.visual.merger.float().modules():
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.normal_(layer.weight, std=model.config.vision_config.initializer_range)
            torch.nn.init.zeros_(layer.bias)
        elif isinstance(layer, torch.nn.LayerNorm):
            torch.nn.init.ones_(layer.weight)
            torch.nn.init.zeros_(layer.bias)


def load_processor(model):
    processor = AutoProcessor.from_pretrained(model)
    processor.tokenizer.padding_side = "right"
    processor.image_processor.do_resize = False
    return processor


def sample_images(row, manifest, config, control="correct", all_rows=None):
    if control == "correct":
        images = []
        for tile in row["tiles"]:
            with Image.open(resolve_path(tile["image"], manifest)) as image:
                images.append(image.convert("RGB"))
        return images, None

    if control == "blank":
        color = config["render"]["padding_value"]
        return [Image.new("RGB", (tile["width"], tile["height"]), (color,) * 3) for tile in row["tiles"]], None
    # mismatched: the spectrogram of the closest-duration other recording, cropped or padded to this duration
    donors = [r for r in all_rows if r["id"] != row["id"]]
    donor = min(donors, key=lambda r: (abs(r["duration"] - row["duration"]), r["id"]))
    audio, sr = sf.read(str(resolve_path(donor["audio"], manifest)), dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    target_sr = config["audio"]["sample_rate"]

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    samples = round(row["duration"] * target_sr)
    audio = np.pad(audio[:samples], (0, max(0, samples - len(audio))))
    db, duration = log_mel(audio, target_sr, config["audio"])
    render = {**config["render"], "db_min": config["audio"]["db_min"], "db_max": config["audio"]["db_max"]}
    images = [image for image, _ in render_tiles(db, duration, config["experiments"][row["representation"]], render)]
    return images, {"id": donor["id"], "original_duration": donor["duration"]}


def messages_for_images(images, prompt, reference=None):
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    if reference is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": reference}]})
    return messages


def chat_text(processor, images, prompt, reference=None):
    return processor.apply_chat_template(messages_for_images(images, prompt, reference), tokenize=False, add_generation_prompt=reference is None, enable_thinking=False)


def eos_ids(model_or_config, tokenizer=None):
    config = getattr(model_or_config, "generation_config", model_or_config)
    ids = config.eos_token_id
    if ids is None:
        result = []
    elif isinstance(ids, int):
        result = [ids]
    else:
        result = list(ids)
    if tokenizer is not None and tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in result:
        result.append(tokenizer.eos_token_id)
    return result


def configure_generation(model, processor):
    model.generation_config.eos_token_id = eos_ids(model, processor.tokenizer)
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id


def completion_tokens(tokens, stop_ids):
    stop = set(stop_ids)
    for index, token in enumerate(tokens):
        if token in stop:
            return list(tokens[:index])
    return list(tokens)


def set_cache(model, enabled):
    model.config.use_cache = enabled
    for name in ("text_config", "language_config"):
        config = getattr(model.config, name, None)
        if config is not None:
            config.use_cache = enabled
    model.generation_config.use_cache = enabled


def encode_sample(processor, images, prompt, reference=None):
    text = chat_text(processor, images, prompt, reference)
    encoded = processor(text=[text], images=images, do_resize=False, return_tensors="pt")
    if reference is not None:
        # train only on the transcript after the generation prefix
        prefix = processor(text=[chat_text(processor, images, prompt)], images=images, do_resize=False, return_tensors="pt")["input_ids"]
        labels = encoded["input_ids"].clone()
        labels[:, : prefix.shape[1]] = -100
        encoded["labels"] = labels
    return encoded


class TranscriptCollator:
    def __init__(self, processor, manifest, config, control="correct"):
        self.processor = processor
        self.manifest = manifest
        self.config = config
        self.control = control

    def __call__(self, rows):

        items = []
        for row in rows:
            images, _ = sample_images(row, self.manifest, self.config, self.control)
            items.append(encode_sample(self.processor, images, self.config["prompt"], row["text"]))
        batch = {"input_ids": pad_sequence([x["input_ids"][0] for x in items], batch_first=True, padding_value=self.processor.tokenizer.pad_token_id), "attention_mask": pad_sequence([x["attention_mask"][0] for x in items], batch_first=True, padding_value=0), "labels": pad_sequence([x["labels"][0] for x in items], batch_first=True, padding_value=-100), "pixel_values": torch.cat([x["pixel_values"] for x in items]), "image_grid_thw": torch.cat([x["image_grid_thw"] for x in items])}
        if "mm_token_type_ids" in items[0]:
            batch["mm_token_type_ids"] = pad_sequence([x["mm_token_type_ids"][0] for x in items], batch_first=True, padding_value=0)
        return batch


def training_component(parameter_name):
    name = "." + parameter_name
    if ".visual.merger." in name:
        return "merger"
    if ".visual." in name:
        return "vision"
    return "language"


def vision_block(parameter_name):
    name = "." + parameter_name
    if ".visual.blocks." not in name:
        return None
    return int(name.split(".visual.blocks.", 1)[1].split(".", 1)[0])


COMPONENTS = {"llm": {"language"}, "merger": {"merger"}, "vision": {"vision"}, "vision+merger": {"vision", "merger"}, "llm+merger": {"language", "merger"}, "llm+vision": {"language", "vision", "merger"}}


def configure_training(model, adaptation, vision_last_blocks=None):
    selected = COMPONENTS[adaptation]
    blocks = sorted({vision_block(name) for name, _ in model.named_parameters() if vision_block(name) is not None})
    trained_blocks = blocks[-vision_last_blocks:] if vision_last_blocks else blocks
    counts = {"language": 0, "vision": 0, "merger": 0}

    for name, parameter in model.named_parameters():
        component = training_component(name)
        enabled = component in selected

        if enabled and component == "vision" and vision_last_blocks:
            enabled = vision_block(name) in trained_blocks
        parameter.requires_grad_(enabled)
        if enabled:
            # trainable parameters and their optimizer states stay in fp32
            parameter.data = parameter.data.float()
            counts[component] += parameter.numel()
    if "vision" not in selected:
        trained_blocks = []
    return model, {"adaptation": adaptation, "trainable_parameters": sum(counts.values()), "vision_trainable_parameters": counts["vision"] + counts["merger"], "trainable_components": counts, "vision_block_indices": trained_blocks}
