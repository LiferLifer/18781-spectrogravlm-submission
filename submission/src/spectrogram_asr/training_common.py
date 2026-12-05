import json
import time
from pathlib import Path

from .io import write_json
from .qwen import training_component
from .storage import utc_now
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import DistributedLengthGroupedSampler
def training_sampler_lengths(rows):
    # approximate sequence length: image tokens plus about one token per three characters of text
    return [max(1, int(row.get("expected_visual_tokens", row["duration"] * 25))) + len(row["text"]) // 3 for row in rows]


def language_training_schedule(model, unfreeze_step):
    parameters = [parameter for name, parameter in model.named_parameters() if parameter.requires_grad and training_component(name) == "language"]
    class LanguageTrainingSchedule(TrainerCallback):
        # the optimizer is built with the language parameters; they only start updating at unfreeze_step
        def set_phase(self, global_step):
            enabled = global_step >= unfreeze_step
            for parameter in parameters:
                parameter.requires_grad_(enabled)
                if not enabled:
                    parameter.grad = None

        def on_train_begin(self, args, state, control, **kwargs):
            self.set_phase(state.global_step)

        def on_step_begin(self, args, state, control, **kwargs):
            self.set_phase(state.global_step)

    return LanguageTrainingSchedule()


def component_parameter_groups(model, decay_names, learning_rate, weight_decay, rates):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        component = training_component(name)
        decay = weight_decay if name in decay_names else 0.0
        key = (component, decay)

        if key not in groups:
            groups[key] = {"params": [], "lr": rates.get(component, learning_rate), "weight_decay": decay}
        groups[key]["params"].append(parameter)
    return list(groups.values())


def latest_checkpoint(directory):
    steps = []
    for candidate in Path(directory).glob("checkpoint-*"):
        if (candidate / "trainer_state.json").exists():
            steps.append((int(candidate.name.removeprefix("checkpoint-")), candidate))
    if not steps:
        return None
    return str(max(steps)[1])


def run_training(model, rows, collator, save_assets, output, options, metadata, callbacks=None, lengths=None):

    output = Path(output)
    lengths = lengths or training_sampler_lengths(rows)
    schedule = []
    if options.get("language_unfreeze_step"):
        schedule.append(language_training_schedule(model, options["language_unfreeze_step"]))
    write_json(output / "training_config.json", metadata)
    cuda = options["device"].startswith("cuda")
    arguments = TrainingArguments(output_dir=str(output / "checkpoints"), per_device_train_batch_size=options["batch_size"], gradient_accumulation_steps=options["gradient_accumulation"], num_train_epochs=options["epochs"], max_steps=options.get("max_steps", -1), learning_rate=options["learning_rate"], warmup_ratio=options.get("warmup_ratio", 0.03), weight_decay=options.get("weight_decay", 0.01), lr_scheduler_type="linear", optim="adamw_torch", max_grad_norm=1.0, bf16=cuda and options["dtype"] == "bfloat16", gradient_checkpointing=options.get("gradient_checkpointing", True), gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=options.get("logging_steps", 25), logging_first_step=True, save_strategy=options.get("save_strategy", "steps"), save_steps=options.get("save_steps", 1000), save_total_limit=options.get("save_total_limit", 1), remove_unused_columns=False, report_to="none", dataloader_num_workers=options.get("workers", 2), dataloader_pin_memory=cuda, seed=options.get("seed", 2026), data_seed=options.get("seed", 2026))

    class SpeechTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            # group recordings of similar length into each update
            return DistributedLengthGroupedSampler(arguments.train_batch_size * arguments.gradient_accumulation_steps, lengths=lengths, num_replicas=1, rank=0, seed=arguments.data_seed)

        def create_optimizer(self):
            rates = options.get("component_learning_rates")
            if not rates:
                return super().create_optimizer()
            if self.optimizer is None:
                groups = component_parameter_groups(self.model, set(self.get_decay_parameter_names(self.model)), self.args.learning_rate, self.args.weight_decay, rates)
                optimizer_class, optimizer_options = self.get_optimizer_cls_and_kwargs(self.args, self.model)
                self.optimizer = optimizer_class(groups, **optimizer_options)
            return self.optimizer

    class Records(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            with (output / "training.jsonl").open("a") as file:
                file.write(json.dumps({"time": utc_now(), "step": state.global_step, **(logs or {})}) + "\n")

        def on_save(self, args, state, control, **kwargs):
            save_assets(Path(args.output_dir) / f"checkpoint-{state.global_step}")

    trainer = SpeechTrainer(model=model, args=arguments, train_dataset=rows, data_collator=collator, callbacks=[Records(), *schedule, *(callbacks or [])])
    checkpoint = latest_checkpoint(output / "checkpoints")
    started = time.perf_counter()
    write_json(output / "status.json", {"status": "training", "started_at": utc_now(), "resume": checkpoint})
    result = trainer.train(resume_from_checkpoint=checkpoint)
    completed = trainer.state.global_step >= trainer.state.max_steps
    if completed:
        trainer.save_model(str(output / "model"))
        save_assets(output / "model")
    trainer.save_state()
    summary = {"status": "completed" if completed else "paused", "finished_at": utc_now(), "global_step": trainer.state.global_step, "planned_steps": trainer.state.max_steps, "seconds": time.perf_counter() - started, "metrics": result.metrics}
    write_json(output / "status.json", summary)
    return summary
