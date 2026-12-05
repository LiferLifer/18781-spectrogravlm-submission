import argparse
import itertools
import shutil
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json, write_jsonl
from spectrogram_asr.metrics import basic_normalize, score
from spectrogram_asr.qwen import configure_generation, eos_ids, load_processor, sample_images, set_cache
from spectrogram_asr.storage import Workspace

from audio_frontend import feature_file
from feature_ctc import CHARACTERS, FeatureCache, FeatureCTC
from feature_ctc import evaluate as evaluate_ctc
from feature_ctc import train as train_ctc
from transfer_evaluation import evaluation_manifests, model_representation
from transfer_learning import TransferCollator, TransferSession, load_model
from visual_pretraining import representation_manifests, target_layout
from zero_shot_full import SPLITS


RUN_NAME = "qwen35-ctc-rescoring-6400-bf16"
BEAMS = 8
DECODING = {"num_beams": BEAMS, "no_repeat_ngram_size": 4}
EPOCHS, BATCH_SIZE = 10, 16
CTC_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7)
LENGTH_BONUSES = (0.0, 0.5, 1.0, 2.0)


def characters(text):
    return [CHARACTERS[character] for character in basic_normalize(text) if character in CHARACTERS]


@torch.inference_mode()
def prepare(args, source):
    model = load_model(args.model)
    model.eval()
    processor = load_processor(args.model)
    teacher = FeatureCache(args.workspace_object.runs / "qwen35-feature-ctc-6400-bf16", "teacher-targets")
    manifests = representation_manifests(args.workspace_object, source, model_representation(args.model))
    index = {}
    for split, manifest in manifests.items():
        for row in read_jsonl(manifest):
            destination = feature_file(args.output / "cache", row["id"])
            _, mask = target_layout(row)
            if not destination.exists():
                images, _ = sample_images(row, manifest, source.config)
                batch = processor.image_processor(images=images, do_resize=False, return_tensors="pt")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    states, _ = model.acoustic_states(batch["pixel_values"].cuda(), batch["image_grid_thw"].cuda(), mask.cuda(), torch.tensor([int(mask.sum())]))
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(destination, features=states.float().cpu().to(torch.float16).numpy())
            index[row["id"]] = {"row": row, "frames": int(mask.sum()), "teacher_cache": teacher.index[row["id"]]["teacher_cache"], "visual_features": str(destination), "target_characters": len(characters(row["text"]))}
        print(f"Prepared {split}: {len(index)} recordings", flush=True)
    write_json(args.output / "feature-index.json", index)
    write_json(args.output / "protocol.json", {"transfer_model": str(args.model), "training": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "updates": EPOCHS * 6400 // BATCH_SIZE}})


class RescoringSession(TransferSession):
    def __init__(self, model, collator, checkpoint, recognizer):
        super().__init__(model, collator, checkpoint, score_features=False, decoding=DECODING)
        self.recognizer = recognizer
        self.metadata["rescoring"] = {"beams": BEAMS, "returned_hypotheses": BEAMS, "no_repeat_ngram_size": 4}

    @torch.inference_mode()
    def predict_batch(self, rows, manifest, control, donor_pool=None):
        batch = {key: value.cuda() for key, value in self.collator(rows, manifest).items()}
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lengths = batch["feature_lengths"]
            states, windows = self.model.acoustic_states(batch.pop("pixel_values"), batch.pop("image_grid_thw"), batch.pop("target_mask"), batch.pop("feature_lengths"))
            padded = nn.utils.rnn.pad_sequence(list(states.split(lengths.tolist())), batch_first=True)
            logits = self.recognizer(padded, lengths)["logits"]
            prepared = self.model.audio_inputs(batch["input_ids"], batch["attention_mask"], windows)
            ids = batch["input_ids"]
            stops = eos_ids(self.model, self.collator.processor.tokenizer)
            output = self.model.generate(input_ids=ids, **prepared, max_new_tokens=192, do_sample=False, **DECODING, num_return_sequences=BEAMS, use_cache=True, logits_to_keep=1, eos_token_id=stops, pad_token_id=self.collator.processor.tokenizer.pad_token_id, output_scores=True, return_dict_in_generate=True)
        decoder = self.model.compute_transition_scores(output.sequences, output.scores, output.beam_indices, normalize_logits=False).float().sum(-1).tolist()
        log_probabilities = F.log_softmax(logits.float(), dim=-1).cpu()
        lengths = lengths.cpu()
        elapsed = time.perf_counter() - started
        results = []
        for index, row in enumerate(rows):
            hypotheses = []
            for beam in range(BEAMS):
                number = index * BEAMS + beam
                sequence = output.sequences[number, ids.shape[1] :].tolist()
                stop = next((position for position, token in enumerate(sequence) if token in stops), None)
                text = self.collator.processor.tokenizer.decode(sequence if stop is None else sequence[:stop], skip_special_tokens=True).strip()
                target = characters(text)
                ctc = -float(F.ctc_loss(log_probabilities[index, : lengths[index]].unsqueeze(1), torch.tensor(target, dtype=torch.long), lengths[index : index + 1], torch.tensor([len(target)]), blank=0, reduction="sum"))
                # a transcript longer than the ctc path allows has zero likelihood
                hypotheses.append({"text": text, "decoder": decoder[number], "ctc": ctc if np.isfinite(ctc) else -1e9, "characters": len(target), "hit_generation_limit": stop is None})
            best = hypotheses[0]
            results.append({"id": row["id"], "prediction": best["text"], "hit_generation_limit": best["hit_generation_limit"], "hypotheses": hypotheses, "elapsed_seconds": elapsed / len(rows)})
        return results


def decode(args, source):
    model = load_model(args.model)
    model.eval()
    processor = load_processor(args.model)
    configure_generation(model, processor)
    set_cache(model, True)
    recognizer = FeatureCTC().cuda()
    recognizer.load_state_dict(load_file(str(ctc_checkpoint(args) / "model.safetensors")))
    recognizer.eval()
    prompt = read_config(args.model / "transfer.json")["prompt"]
    collator = TransferCollator(processor, source, None, args.name, prompt, training=False)
    session = RescoringSession(model, collator, args.model, recognizer)
    splits = args.splits or (SPLITS if args.scope == "full" else ("dev-clean", "dev-other"))
    manifests = evaluation_manifests(args.workspace_object, source, model_representation(args.model), args.scope, splits)
    for split, manifest in manifests.items():
        metrics = evaluate_rows(session, read_jsonl(manifest), manifest, args.output / f"{args.scope}-nbest" / split, "correct", 8)
        print(f"{args.name} | {split}: top beam WER {metrics['wer']:.2%}", flush=True)


def ctc_checkpoint(args):
    return args.output / "visual-predictions" / "checkpoints" / f"checkpoint-{EPOCHS * 6400 // BATCH_SIZE}"


def select(args):
    directory = args.output / f"{args.scope}-nbest"
    summary = {}
    for ctc_weight, bonus in itertools.product(CTC_WEIGHTS, LENGTH_BONUSES):
        name = f"ctc-{ctc_weight}-length-{bonus}"
        summary[name] = {}
        for split_directory in sorted(path for path in directory.iterdir() if path.is_dir()):
            chosen = []
            for row in read_jsonl(split_directory / "predictions.jsonl"):
                best = max(row["hypotheses"], key=lambda item: ((1 - ctc_weight) * item["decoder"] + ctc_weight * item["ctc"] + bonus * item["characters"]))
                chosen.append({"id": row["id"], "prediction": best["text"], "hit_generation_limit": best["hit_generation_limit"]})
            target = args.output / f"{args.scope}-rescored" / name / split_directory.name
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(split_directory / "reference.jsonl", target / "reference.jsonl")
            write_jsonl(target / "predictions.jsonl", chosen)
            metrics = score(target / "reference.jsonl", target / "predictions.jsonl", target / "metrics.json")
            summary[name][split_directory.name] = metrics["wer"]
    write_json(args.output / f"{args.scope}-rescored" / "summary.json", summary)
    for name, rates in sorted(summary.items(), key=lambda item: sum(item[1].values())):
        print(name, {split: f"{rate:.2%}" for split, rate in rates.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "train", "decode", "select"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--scope", choices=("subsets", "full"), default="subsets")
    parser.add_argument("--splits", nargs="+")
    args = parser.parse_args()
    args.workspace_object = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(args.workspace_object, DEFAULT_RUN_NAME).load()
    args.output = args.workspace_object.runs / RUN_NAME / args.name
    if args.command == "select":
        select(args)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "prepare":
        prepare(args, source)
    elif args.command == "train":
        options = Namespace(output=args.output, epochs=EPOCHS, batch_size=BATCH_SIZE, workers=4)
        updates = EPOCHS * 6400 // BATCH_SIZE
        train_ctc(options, source, "visual-predictions", updates)
        evaluate_ctc(options, source, "visual-predictions", updates)
    else:
        decode(args, source)


if __name__ == "__main__":
    main()
