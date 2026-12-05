import argparse
import json
import shutil
from pathlib import Path

from .io import read_config, read_jsonl, write_json
from .qwen import TranscriptCollator, configure_training, load_processor, load_qwen, reset_merger, set_cache
from .storage import utc_now
from .training_common import latest_checkpoint, run_training, training_sampler_lengths
from transformers import AutoConfig, GenerationConfig,TrainerCallback, set_seed
import torch
from safetensors.torch import load_file

def export_completed_checkpoint(output, checkpoint, save_assets):
    output, checkpoint = Path(output), Path(checkpoint)
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    summary = {"status": "completed" if state["global_step"] >= state["max_steps"] else "paused", "global_step": state["global_step"], "planned_steps": state["max_steps"], "restored_from_checkpoint": str(checkpoint)}

    if summary["status"] == "paused":
        save_assets(checkpoint)
        write_json(output / "status.json", summary)
        return summary
    model_directory = output / "model"
    model_directory.mkdir(parents=True, exist_ok=True)

    for source in [*checkpoint.glob("*.safetensors"), *checkpoint.glob("*.safetensors.index.json")]:
        shutil.copy2(source, model_directory / source.name)
    config = AutoConfig.from_pretrained(checkpoint)
    config.use_cache = True

    for name in ("text_config", "language_config"):
        language_config = getattr(config, name, None)
        if language_config is not None:
            language_config.use_cache = True

    config.save_pretrained(model_directory)
    generation = GenerationConfig.from_pretrained(checkpoint)
    generation.use_cache = True
    generation.save_pretrained(model_directory)
    save_assets(model_directory)
    summary["exported_at"] = utc_now()
    write_json(output / "status.json", summary)
    return summary


def fit_qwen(model, processor, rows, config, output, options, metadata, callbacks=None, lengths=None, control="correct"):
    processor.tokenizer.padding_side = "right"
    set_cache(model, False)
    summary = run_training(model, rows, TranscriptCollator(processor, metadata["manifest"], config, control), processor.save_pretrained, output, options, metadata, callbacks=callbacks, lengths=lengths)
    set_cache(model, True)
    if summary["status"] == "completed":
        model.config.save_pretrained(Path(output) / "model")
        model.generation_config.save_pretrained(Path(output) / "model")
    return summary


def main():


    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adaptation", choices=["llm", "merger", "vision", "vision+merger", "llm+merger", "llm+vision"], required=True)
    parser.add_argument("--vision-last-blocks", type=int)
    parser.add_argument("--fresh-merger", action="store_true")
    parser.add_argument("--vision-weights", type=Path)
    parser.add_argument("--blank-images", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--merger-learning-rate", type=float)
    parser.add_argument("--vision-learning-rate", type=float)
    parser.add_argument("--language-unfreeze-step", type=int)
    parser.add_argument("--sampler-manifest", type=Path)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    rows = read_jsonl(manifest)
    config = read_config(args.config)
    options = {"device": args.device, "dtype": args.dtype, "learning_rate": args.learning_rate, "epochs": args.epochs, "max_steps": args.max_steps, "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation, "warmup_ratio": args.warmup_ratio, "weight_decay": args.weight_decay, "save_steps": args.save_steps, "save_total_limit": args.save_total_limit, "logging_steps": args.logging_steps, "workers": args.workers, "seed": args.seed, "language_unfreeze_step": args.language_unfreeze_step}
    rates = {}
    if args.merger_learning_rate:
        rates["merger"] = args.merger_learning_rate
    if args.vision_learning_rate:
        rates["vision"] = args.vision_learning_rate
    options["component_learning_rates"] = rates
    # with --sampler-manifest, the updates group the same recordings as a run on another input
    lengths = None

    if args.sampler_manifest:
        lengths = training_sampler_lengths(read_jsonl(args.sampler_manifest.resolve()))
    metadata = {"model": args.model, "manifest": str(manifest), "config": config, "adaptation": args.adaptation, "vision_last_blocks": args.vision_last_blocks, "fresh_merger": args.fresh_merger, "vision_weights": str(args.vision_weights), "blank_images": args.blank_images, "training": options, "sampler_manifest": str(args.sampler_manifest), "training_data": {"utterances": len(rows), "seconds": sum(row["duration"] for row in rows), "speakers": len({row["speaker_id"] for row in rows})}}
    write_json(args.output / "experiment.json", metadata)

    if args.stop_after:
        status_path = args.output / "status.json"
        if status_path.is_file() and json.loads(status_path.read_text()).get("global_step", 0) >= args.stop_after:
            return
        checkpoint = latest_checkpoint(args.output / "checkpoints")
        if checkpoint and read_config(Path(checkpoint) / "trainer_state.json")["global_step"] >= args.stop_after:
            export_completed_checkpoint(args.output, checkpoint, load_processor(args.model).save_pretrained)
            return

    set_seed(args.seed)
    model = load_qwen(args.model, args.device, getattr(torch, args.dtype))
    if args.fresh_merger:
        reset_merger(model)
    if args.vision_weights:
        # vision blocks adapted by visual-acoustic alignment, exported by visual_pretraining.py
        model.model.visual.load_state_dict(load_file(str(args.vision_weights / "vision.safetensors")), strict=False)
    processor = load_processor(args.model)
    model, parameters = configure_training(model, args.adaptation, args.vision_last_blocks)
    write_json(args.output / "parameters.json", parameters)
    callbacks = []
    if args.stop_after:
        # save and stop at this update while keeping the learning-rate schedule of the full run
        class StopAfterUpdates(TrainerCallback):
            def on_step_end(self, training_args, state, control, **kwargs):
                if state.global_step >= args.stop_after:
                    control.should_save = True
                    control.should_training_stop = True

        callbacks.append(StopAfterUpdates())
    # with --blank-images, every training tile is replaced by a black image of the same size
    images = "blank" if args.blank_images else "correct"
    summary = fit_qwen(model, processor, rows, config, args.output, options, metadata, callbacks=callbacks, lengths=lengths, control=images)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
