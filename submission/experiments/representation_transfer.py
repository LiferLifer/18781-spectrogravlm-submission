import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, TrainerCallback, set_seed

from spectrogram_asr.adaptation_study import AdaptationStudy, DEFAULT_RUN_NAME
from spectrogram_asr.evaluation import evaluate_rows
from spectrogram_asr.io import read_config, read_jsonl, write_json
from spectrogram_asr.qwen import configure_generation, configure_training, load_processor, set_cache
from spectrogram_asr.storage import Workspace
from spectrogram_asr.training_common import latest_checkpoint, run_training

from feature_ctc import PANELS, FeatureCache
from transfer_continuation import ContinuationCollator, ContinuationQwen
from transfer_learning import TransferQwen, TransferCollator, TransferSession, load_model
from visual_pretraining import adapted_key, representation_manifests


RUN_NAME = "qwen35-representation-transfer-6400-bf16"
EPOCH_UPDATES = 800
STEPS = (800, 1600, 2400)
SETTINGS = {"vision_learning_rate": 5e-5, "teacher_weight": 1.0, "ctc_weight": 0.0}


def initialize(args, model_class):
    config = AutoConfig.from_pretrained(args.reader)
    config.transfer_learning = {"group": args.name, "adaptation": "llm+vision", "asr_weight": 1.0, **SETTINGS}
    model = load_model(args.reader, config, model_class)
    model.set_acoustic_head(args.pretraining["head_geometry"])
    checkpoint = latest_checkpoint(args.vision / "checkpoints")
    state = load_file(str(Path(checkpoint) / "model.safetensors"))
    visual = model.model.visual
    visual.load_state_dict({key.removeprefix("visual."): value for key, value in state.items() if key.startswith("visual.") and adapted_key(key.removeprefix("visual."), args.pretraining["read_layer"])}, strict=False)
    visual.acoustic_norm.load_state_dict({key.removeprefix("patch_norm."): value for key, value in state.items() if key.startswith("patch_norm.")})
    visual.acoustic_head.load_state_dict({key.removeprefix("prediction_head."): value for key, value in state.items() if key.startswith("prediction_head.")})
    return model.cuda()


@torch.inference_mode()
def feature_errors(args, source):
    destination = args.output / "evaluation" / "step-0" / "features.json"
    if destination.exists():
        return
    model = initialize(args, TransferQwen)
    model.eval()
    collator = TransferCollator(args.processor, source, args.features, args.name, args.prompt, training=False)
    summary = {}
    for panel in PANELS:
        manifest, values = args.manifests[panel], []
        for row in read_jsonl(manifest):
            batch = {key: value.cuda() for key, value in collator([row], manifest).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                states, _ = model.acoustic_states(batch["pixel_values"], batch["image_grid_thw"], batch["target_mask"], batch["feature_lengths"])
            reference = args.features[row["id"]].cuda()
            values.append((float(F.mse_loss(states.float(), reference)), float(F.cosine_similarity(states.float(), reference, dim=-1).mean())))
        summary[panel] = {"recordings": len(values), "teacher_feature_mse": sum(value[0] for value in values) / len(values), "teacher_feature_cosine": sum(value[1] for value in values) / len(values)}
        print(f"{args.name} | step 0 | {panel}: teacher MSE {summary[panel]['teacher_feature_mse']:.4f}", flush=True)
    write_json(destination, summary)
    del model
    torch.cuda.empty_cache()


def evaluate(args, source, step):
    directory = args.output / "evaluation" / f"step-{step}"
    if (directory / "summary.json").exists():
        return
    if step == 0:
        checkpoint = args.vision
        model = initialize(args, TransferQwen)
    else:
        checkpoint = args.output / "checkpoints" / f"checkpoint-{step}"
        model = load_model(checkpoint)
    model.eval()
    configure_generation(model, args.processor)
    set_cache(model, True)
    collator = TransferCollator(args.processor, source, args.features, args.name, args.prompt, training=False)
    session = TransferSession(model, collator, checkpoint)
    summary = {}
    for panel in PANELS:
        manifest = args.manifests[panel]
        metrics = evaluate_rows(session, read_jsonl(manifest), manifest, directory / panel, "correct", 8)
        predictions = read_jsonl(directory / panel / "predictions.jsonl")
        for key in ("teacher_feature_mse", "teacher_feature_cosine"):
            metrics[key] = sum(row[key] for row in predictions) / len(predictions)
        summary[panel] = metrics
        print(f"{args.name} | step {step} | {panel}: WER {metrics['wer']:.2%}, teacher MSE {metrics['teacher_feature_mse']:.3f}", flush=True)
    write_json(directory / "summary.json", summary)
    del model, session
    torch.cuda.empty_cache()


def train(args, source, stop_after):
    latest = latest_checkpoint(args.output / "checkpoints")
    if latest and read_config(Path(latest) / "trainer_state.json")["global_step"] >= stop_after:
        return
    set_seed(source.protocol["seed"])
    model = initialize(args, ContinuationQwen)
    model, parameters = configure_training(model, "llm+vision")
    configure_generation(model, args.processor)
    set_cache(model, False)
    rows = read_jsonl(args.manifests["train"])
    options = {"device": "cuda", "dtype": "bfloat16", "epochs": len(STEPS), "max_steps": STEPS[-1], "batch_size": 1, "gradient_accumulation": 8, "learning_rate": 5e-6, "component_learning_rates": {"merger": 5e-5, "vision": SETTINGS["vision_learning_rate"]}, "warmup_ratio": 0.03, "weight_decay": 0.01, "save_steps": EPOCH_UPDATES, "save_total_limit": 1, "logging_steps": 25, "workers": 2, "seed": source.protocol["seed"]}
    metadata = {"group": args.name, "settings": SETTINGS, "training": options, "reader_initialization": str(args.reader), "vision_initialization": str(args.vision), "representation": args.pretraining["representation"], "head_geometry": model.config.acoustic_head, "manifest": str(args.manifests["train"]), "prompt": args.prompt, "parameters": parameters}

    class ComponentLoss(TrainerCallback):
        def on_log(self, training_args, state, control, **kwargs):
            if model.loss_totals is not None and model.loss_totals[3] > 0:
                nll, mse, _, count = model.loss_totals.tolist()
                with (args.output / "loss-components.jsonl").open("a") as stream:
                    stream.write(json.dumps({"step": state.global_step, "asr_nll": nll / count, "teacher_mse": mse / count}) + "\n")
                model.loss_totals.zero_()

    class StopAfterUpdates(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if state.global_step >= stop_after:
                control.should_save = True
                control.should_training_stop = True

    def save_assets(directory):
        args.processor.save_pretrained(directory)
        write_json(directory / "transfer.json", metadata)

    collator = ContinuationCollator(args.processor, source, args.features, args.name, args.prompt, training=True, manifest=args.manifests["train"])
    result = run_training(model, rows, collator, save_assets, args.output, options, metadata, callbacks=[ComponentLoss(), StopAfterUpdates()])
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args()
    workspace = Workspace.from_dict(read_config(args.workspace))
    source = AdaptationStudy(workspace, DEFAULT_RUN_NAME).load()
    args.output = workspace.runs / RUN_NAME / args.name
    args.reader = workspace.runs / "qwen35-transfer-learning-6400-bf16/audio-reader/model"
    args.pretraining = read_config(args.vision / "training_config.json")
    representation = args.pretraining["representation"]["name"]
    args.manifests = representation_manifests(workspace, source, representation)
    args.features = FeatureCache(workspace.runs / "qwen35-feature-ctc-6400-bf16", "teacher-targets")
    args.processor = load_processor(args.reader)
    args.prompt = read_config(args.reader / "transfer.json")["prompt"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    write_json(args.output / "protocol.json", {"vision": str(args.vision), "vision_training": args.pretraining["training"], "representation": representation, "reader": str(args.reader), "settings": SETTINGS, "training": {"recordings": 6400, "epochs": len(STEPS), "updates": STEPS[-1], "evaluated_steps": STEPS}, "evaluation": source.protocol["evaluation"]})
    feature_errors(args, source)
    if args.initial_only:
        evaluate(args, source, 0)
        return
    for step in STEPS:
        train(args, source, step)
        evaluate(args, source, step)


if __name__ == "__main__":
    main()
