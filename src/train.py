"""Reasoning SFT warm start and curriculum GRPO for a rank-14 Q/V LoRA on Qwen2.5-0.5B-Instruct.

Usage (one GPU; the course CSVs in data/):
    python -m src.train sft  --config configs/sft_v9.json   --output runs/sft
    python -m src.train grpo --config configs/grpo_v11.json --output runs/grpo_seed123 \
        --init-adapter runs/sft/adapter

A config file supplies the defaults; any flag given on the command line overrides it. Each run writes
run_config.json, curriculum_plan.csv, history.json, stats.json and adapter/ into --output.
Based on the course starter code; implementation assisted by ChatGPT.
"""

import argparse
import json
import os
import time
from pathlib import Path

from .baseline import CAP, load_base
from .curriculum import (
    LR_FLOOR,
    LR_PHASES,
    lr_multiplier,
    plan_hash,
    plan_summary,
    planned_rows,
    write_plan,
)
from .data import training_rows
from .prompt import messages
from .reward import arithmetic_reward
from .traces import reasoning_target, trace_hash


SFT_BATCH = 32

GRPO_PROMPTS = 2  # group*2 completions per optimizer step on one GPU


def sft_dataset(rows, tok):
    from datasets import Dataset

    cache = {}
    samples = []
    for r in rows:
        k = r["id"]
        if k not in cache:
            p = messages(r["expression"])
            prefix = tok.apply_chat_template(p, tokenize=True, add_generation_prompt=True)
            ids = tok.apply_chat_template(
                p + [{"role": "assistant", "content": reasoning_target(r)}],
                tokenize=True,
                add_generation_prompt=False,
            )
            assert ids[: len(prefix)] == prefix and len(ids) > len(prefix)
            assert len(ids) - len(prefix) <= 128, (r["id"], len(ids) - len(prefix))
            cache[k] = {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": [-100] * len(prefix) + ids[len(prefix) :],
            }
        samples.append(cache[k])
    print(
        "Max supervised completion tokens:",
        max(sum(t != -100 for t in x["labels"]) for x in cache.values()),
        flush=True,
    )
    return Dataset.from_list(samples)


def collator(tok):
    import torch

    def fn(features):
        width = max(len(f["input_ids"]) for f in features)
        out = {k: [] for k in ("input_ids", "attention_mask", "labels")}
        for f in features:
            n = width - len(f["input_ids"])
            for k, pad in [
                ("input_ids", tok.pad_token_id),
                ("attention_mask", 0),
                ("labels", -100),
            ]:
                out[k].append(f[k] + [pad] * n)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}

    return fn


def attach(model, init_adapter=None):
    from peft import LoraConfig, get_peft_model, PeftModel

    if init_adapter:
        p = Path(init_adapter).resolve()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (p / name).is_file():
                raise FileNotFoundError(p / name)
        model = PeftModel.from_pretrained(model, str(p), is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=14,
                lora_alpha=28,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
                bias="none",
            ),
        )
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < n <= CAP, n
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    print(f"Trainable parameters: {n:,}", flush=True)
    return model, n


def prepare_run(a, rows, per_step):
    out = a.output
    cfg = {
        "stage": a.mode,
        "steps": a.steps,
        "seed": a.seed,
        "schedule": a.schedule,
        "start_progress": a.start_progress,
        "learning_rate": a.lr,
        "group": a.group,
        "temperature": a.temperature,
        "beta": a.beta,
        "save_every": a.save_every,
        "init_adapter": str(a.init_adapter.resolve()) if a.init_adapter else None,
        "rows_per_optimizer_step": per_step,
        "plan_sha256": plan_hash(rows),
        "lr_scheduler_type": a.lr_policy,
        "warmup_ratio": 0.05,
        "lr_phases": [list(x) for x in LR_PHASES] if a.lr_policy == "restart" else None,
        "lr_floor": LR_FLOOR if a.lr_policy == "restart" else None,
        "prompt": messages("EXPRESSION")[0]["content"],
        "max_new_tokens": 128,
        "trace_version": "partial-products-v1",
        "training_trace_sha256": trace_hash(training_rows()) if a.mode == "sft" else None,
    }
    if (out / "adapter" / "adapter_config.json").exists():
        raise RuntimeError("Final adapter already exists; use a new directory or evaluate it.")
    if a.resume:
        if a.resume.resolve().parent != out.resolve():
            raise ValueError("Resume must be a checkpoint within --output.")
        for name in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
        ):
            if not (a.resume / name).is_file():
                raise FileNotFoundError(a.resume / name)
        state = json.loads((a.resume / "trainer_state.json").read_text())
        if state["max_steps"] != a.steps:
            raise ValueError("Resume must use the original total --steps.")
        if json.loads((out / "run_config.json").read_text()) != cfg:
            raise ValueError("Resume arguments or curriculum changed; use the original command.")
    else:
        if out.exists() and any(out.glob("checkpoint-*")):
            raise RuntimeError("Existing checkpoints: use --resume.")
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
        write_plan(out / "curriculum_plan.csv", rows, per_step)
    return cfg


def train(a):
    per_step = SFT_BATCH if a.mode == "sft" else GRPO_PROMPTS
    rows = planned_rows(training_rows(), a.steps, per_step, a.seed, a.schedule, a.start_progress)
    plan_summary(rows, a.steps, per_step)
    print("Learning-rate policy:", a.lr_policy, flush=True)
    if a.lr_policy == "restart":
        for lo, hi, peak in LR_PHASES:
            print(
                f"LR phase {int(lo*a.steps)+1}-{int(hi*a.steps)}: peak={a.lr*peak:.3g}, floor={a.lr*peak*LR_FLOOR:.3g}"
            )
    if a.dry_run:
        return
    import torch
    import transformers
    from transformers import Trainer, TrainingArguments, set_seed
    from torch.utils.data import SequentialSampler
    from datasets import Dataset

    if transformers.__version__ != "4.52.4":
        raise RuntimeError("This script targets your installed transformers 4.52.4.")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Request exactly one visible GPU for the ordered curriculum.")
    set_seed(a.seed)
    prepare_run(a, rows, per_step)
    model, tok, bf16 = load_base()
    model, n = attach(model, a.init_adapter)
    common = dict(
        output_dir=str(a.output),
        max_steps=a.steps,
        learning_rate=a.lr,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="steps",
        save_steps=a.save_every,
        report_to="none",
        remove_unused_columns=False,
        seed=a.seed,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        ignore_data_skip=False,
    )

    class PhaseSchedulerMixin:
        def create_scheduler(self, num_training_steps, optimizer=None):
            if a.lr_policy == "global":
                return super().create_scheduler(num_training_steps, optimizer)
            if self.lr_scheduler is None:
                assert num_training_steps == a.steps
                self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer if optimizer is None else optimizer,
                    lambda step: lr_multiplier(step, num_training_steps),
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

    if a.mode == "sft":

        class OrderedTrainer(PhaseSchedulerMixin, Trainer):
            def _get_train_sampler(self, train_dataset=None):
                return SequentialSampler(
                    self.train_dataset if train_dataset is None else train_dataset
                )

        model.config.use_cache = False
        ds = sft_dataset(rows, tok)
        cfg = TrainingArguments(
            **common,
            per_device_train_batch_size=16,
            gradient_accumulation_steps=2,
            label_names=["labels"],
        )
        trainer = OrderedTrainer(
            model=model,
            args=cfg,
            train_dataset=ds,
            data_collator=collator(tok),
            processing_class=tok,
        )
        # Prevent a future library or sampler change from silently destroying the curriculum.
        from itertools import islice

        assert list(islice(iter(trainer._get_train_sampler()), 32)) == list(range(32))
    else:
        import trl
        from trl import GRPOConfig, GRPOTrainer

        if trl.__version__ != "0.18.1":
            raise RuntimeError("This script targets your installed TRL 0.18.1.")
        max_prompt = max(
            len(
                tok.apply_chat_template(
                    messages(r["expression"]), tokenize=True, add_generation_prompt=True
                )
            )
            for r in training_rows()
        )
        assert max_prompt <= 256, max_prompt
        print("Max training prompt tokens:", max_prompt, flush=True)
        ds = Dataset.from_list(
            [{"prompt": messages(r["expression"]), "answer": int(r["answer"])} for r in rows]
        )
        cfg = GRPOConfig(
            **common,
            per_device_train_batch_size=a.group // 2,
            gradient_accumulation_steps=4,
            num_generations=a.group,
            max_prompt_length=256,
            max_completion_length=128,
            temperature=a.temperature,
            top_p=1.0,
            top_k=None,
            beta=a.beta,
            loss_type="grpo",
            num_iterations=1,
            use_vllm=False,
            shuffle_dataset=False,
        )

        class PhaseGRPOTrainer(PhaseSchedulerMixin, GRPOTrainer):
            pass

        trainer = PhaseGRPOTrainer(
            model=model,
            args=cfg,
            processing_class=tok,
            reward_funcs=arithmetic_reward,
            train_dataset=ds,
        )
        from itertools import islice

        assert cfg.generation_batch_size == 2 * a.group and cfg.steps_per_generation == 4
        assert (
            list(islice(iter(trainer._get_train_sampler()), 2 * a.group))
            == [0] * a.group + [1] * a.group
        )
    print("Verified ordered sampler; curriculum will not be globally shuffled.", flush=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(a.resume.resolve()) if a.resume else None)
    if trainer.state.global_step != a.steps:
        raise RuntimeError("Training did not reach the requested step count.")
    trainer.save_model(str(a.output / "adapter"))
    tok.save_pretrained(str(a.output / "adapter"))
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = dict(
        trainable_parameters=n,
        seconds=time.monotonic() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        gpu=torch.cuda.get_device_name(),
        steps=trainer.state.global_step,
        seed=a.seed,
        stage=a.mode,
        resumed=bool(a.resume),
        timing_scope="last process segment if resumed; otherwise entire training",
    )
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


RECIPE_KEYS = {
    "steps",
    "lr",
    "schedule",
    "start_progress",
    "lr_policy",
    "seed",
    "init_adapter",
    "group",
    "temperature",
    "beta",
    "save_every",
}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="mode", required=True)
    parsers = {}
    for mode in ("sft", "grpo"):
        t = sub.add_parser(mode)
        t.add_argument(
            "--config", type=Path, help="JSON recipe from configs/; flags given here override it"
        )
        t.add_argument("--output", type=Path, required=True)
        t.add_argument("--steps", type=int, default=1200 if mode == "sft" else 600)
        t.add_argument("--lr", type=float, default=1e-4 if mode == "sft" else 2e-5)
        t.add_argument(
            "--schedule", choices=["curriculum", "matched_shuffle", "uniform"], default="curriculum"
        )
        t.add_argument("--start-progress", type=float, default=0.0 if mode == "sft" else 0.35)
        t.add_argument("--lr-policy", choices=["restart", "global"], default="restart")
        t.add_argument("--seed", type=int, default=42)
        t.add_argument("--init-adapter", type=Path)
        t.add_argument("--group", type=int, choices=[4, 8, 16], default=8)
        t.add_argument("--temperature", type=float, default=1.0)
        t.add_argument("--beta", type=float, default=0.02)
        t.add_argument("--save-every", type=int, default=50)
        t.add_argument("--resume", type=Path)
        t.add_argument("--dry-run", action="store_true")
        parsers[mode] = t
    # A recipe file only changes the defaults, so explicit command-line flags still take precedence.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    config = pre.parse_known_args()[0].config
    if config:
        recipe = json.loads(config.read_text())
        unknown = set(recipe["args"]) - RECIPE_KEYS
        if unknown:
            p.error(f"Unknown keys in {config}: {sorted(unknown)}")
        parsers[recipe["stage"]].set_defaults(**recipe["args"])
    a = p.parse_args()
    if a.config and json.loads(a.config.read_text())["stage"] != a.mode:
        p.error(f"{a.config} is not a {a.mode} recipe")
    if not (
        a.steps >= 20
        and a.save_every > 0
        and 0 <= a.start_progress <= 1
        and a.lr > 0
        and a.temperature > 0
        and a.beta >= 0
    ):
        p.error("Invalid training settings")
    train(a)


if __name__ == "__main__":
    main()
