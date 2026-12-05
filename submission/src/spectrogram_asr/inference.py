import gc
import sys
import time

import torch

from .audio import load_audio
from .io import resolve_path
from .qwen import chat_text, completion_tokens, eos_ids, sample_images
MOSS_PROMPT = "Transcribe the English speech. Return only the transcript without timestamps."


def release_memory():
    gc.collect()
    torch.cuda.empty_cache()


def load_moss(checkpoint, repository, device, dtype):
    sys.path.insert(0, str(repository))
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor

    model = MossAudioModel.from_pretrained(checkpoint, dtype=dtype, attn_implementation="sdpa").to(device)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, MossAudioProcessor.from_pretrained(checkpoint, enable_time_marker=True)


class InferenceSession:
    def __init__(self, workspace, recipe, config, checkpoint=None):
        self.config = config
        self.engine = recipe["engine"]
        self.device = recipe["device"]
        self.max_new_tokens = recipe["evaluation"]["max_new_tokens"]
        dtype = getattr(torch, recipe["dtype"])

        if self.engine == "qwen":
            from .qwen import configure_generation, load_processor, load_qwen, set_cache

            self.model = load_qwen(checkpoint, self.device, dtype)
            self.processor = load_processor(checkpoint)
            self.processor.tokenizer.padding_side = "left"
            configure_generation(self.model, self.processor)
            set_cache(self.model, True)
        elif self.engine == "moss":
            from .assets import ensure_repository

            self.model, self.processor = load_moss(checkpoint, ensure_repository(workspace, "moss"), self.device, dtype)
        else:
            import whisper

            # fp32 layer norms with fp16 decoding, as in whisper
            self.model = whisper.load_model("small", device=self.device, download_root=str(workspace.weights / "whisper"))
        self.model.eval()
        self.metadata = {"engine": self.engine, "device": self.device, "dtype": str(next(self.model.parameters()).dtype), "do_sample": False, "max_new_tokens": self.max_new_tokens}

    def predict_batch(self, rows, manifest, control="correct", donor_pool=None):
        torch.cuda.synchronize()
        started = time.perf_counter()

        if self.engine == "qwen":
            result = self.qwen_batch(rows, manifest, control, donor_pool)
        else:
            result = [self.audio_prediction(row, manifest) for row in rows]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        for row in result:
            row["elapsed_seconds"] = elapsed / len(rows)
        return result

    def qwen_batch(self, rows, manifest, control, donor_pool):
        texts, images, donors = [], [], []
        for row in rows:
            parts, donor = sample_images(row, manifest, self.config, control, donor_pool)
            texts.append(chat_text(self.processor, parts, self.config["prompt"]))
            images.extend(parts)
            donors.append(donor)
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens, repetition_penalty=1.0, use_cache=True)
        output = output[:, inputs["input_ids"].shape[1] :]
        eos = eos_ids(self.model)
        content = [completion_tokens(tokens.tolist(), eos) for tokens in output]
        predictions = self.processor.batch_decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        result = []
        for row, prediction, tokens, donor in zip(rows, predictions, content, donors):
            result.append({"id": row["id"], "prediction": prediction.strip(), "donor": donor, "generated_tokens": len(tokens), "hit_generation_limit": len(tokens) >= self.max_new_tokens})
        return result

    def audio_prediction(self, row, manifest):
        path = resolve_path(row["audio"], manifest)

        if self.engine == "whisper":
            prediction = self.model.transcribe(str(path), language="en", task="transcribe", temperature=0, beam_size=1, condition_on_previous_text=False, fp16=True, verbose=None)["text"]
            return {"id": row["id"], "prediction": prediction.strip()}

        audio = load_audio(path, self.processor.config.mel_sr)
        inputs = self.processor(text=MOSS_PROMPT, audios=[audio], return_tensors="pt").to(self.device)
        inputs["audio_data"] = inputs["audio_data"].to(next(self.model.audio_encoder.parameters()).dtype)
        inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id

        with torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens)
        tokens = generated[0, inputs["input_ids"].shape[1] :]
        return {"id": row["id"], "prediction": self.processor.decode(tokens, skip_special_tokens=True).strip(), "generated_tokens": len(tokens), "hit_generation_limit": len(tokens) >= self.max_new_tokens}

    def close(self):
        self.model = None
        self.processor = None
        release_memory()
