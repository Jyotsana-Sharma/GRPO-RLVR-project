"""CPU self-test (no GPU, no model download). Needs data/train.csv.

Checks:
  1. All 1,800 worked-solution targets match their labels; every intermediate equation is correct;
     non-training IDs are refused.
  2. The curriculum: same multiset as the matched control, ordered stages, reproducible hashes.
  3. The restart learning-rate schedule and scheduler state restoration.
  4. The course parser and reward.
  5. The shipped runs: adapter size (<= 1,000,000), configs/ match run_config.json, stored
     curriculum and target hashes reproduce, and the submission matches the model completions.

Usage: python -m src.verify
"""

import json
import re
from collections import Counter
from pathlib import Path

from .curriculum import LR_PHASES, lr_multiplier, plan_hash, plan_summary, planned_rows, weights
from .data import DATA_DIR, PATTERNS, ROOT, pattern, read_rows, training_rows
from .prompt import messages
from .reward import INVALID, arithmetic_reward, parse_answer
from .traces import reasoning_target, trace_hash


def selftest():
    rows = training_rows()
    lookup = {r["id"]: r for r in rows}
    from operator import add, sub, mul

    for r in rows:
        text = reasoning_target(r)
        assert parse_answer(text) == int(r["answer"])
        for line in text.splitlines()[:-1]:
            m = re.fullmatch(r"(-?\d+) ([+*\-]) (-?\d+) = (-?\d+)", line)
            assert m, line
            x, sign, y, z = m.groups()
            assert {"+": add, "-": sub, "*": mul}[sign](int(x), int(y)) == int(z)
    try:
        reasoning_target(dict(rows[0], id="test_0000"))
    except ValueError:
        pass
    else:
        raise AssertionError("Nontraining ID accepted")
    print("All 1800 derived traces and every intermediate equation verified.")
    print("Example trace:", reasoning_target(rows[0]), sep="\n")
    for i in range(101):
        w = weights(i / 100)
        assert abs(sum(w) - 1) < 1e-8 and min(w) >= 0
    for stage, steps, per_step, start in [("sft", 1200, 32, 0.0), ("grpo", 600, 2, 0.35)]:
        a = planned_rows(rows, steps, per_step, 42, "curriculum", start)
        b = planned_rows(rows, steps, per_step, 42, "matched_shuffle", start)
        assert len(a) == steps * per_step and all(r == lookup[r["id"]] for r in a)
        assert Counter(r["id"] for r in a) == Counter(r["id"] for r in b)
        assert plan_hash(a) == plan_hash(
            planned_rows(rows, steps, per_step, 42, "curriculum", start)
        )
        assert plan_hash(a) != plan_hash(b)
        if start == 0:
            assert all(
                pattern(r["expression"]) in PATTERNS[:3] for r in a[: int(0.10 * steps) * per_step]
            )
        assert set(pattern(r["expression"]) for r in a) == set(PATTERNS)
        print("\n" + stage.upper())
        plan_summary(a, steps, per_step)
    for steps in (1200, 600):
        vals = [lr_multiplier(i, steps) for i in range(steps + 1)]
        assert min(vals) >= 0 and max(vals) <= 1
        assert vals[0] == 0 and vals[int(0.05 * steps)] == 1
        for lo, hi, peak in LR_PHASES[1:]:
            start = int(lo * steps)
            assert abs(vals[start] - peak) < 1e-10 and vals[start] > vals[start - 1]
        assert abs(vals[-1] - 0.05) < 1e-10
    # Verify scheduler resume semantics with a real CPU optimizer.
    import torch

    def make_sched():
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_multiplier(step, 1200))
        return opt, sched

    opt, sched = make_sched()
    for _ in range(420):
        opt.step()
        sched.step()
    opt2, sched2 = make_sched()
    opt2.load_state_dict(opt.state_dict())
    sched2.load_state_dict(sched.state_dict())
    for _ in range(100):
        opt.step()
        sched.step()
        opt2.step()
        sched2.step()
        assert sched.get_last_lr() == sched2.get_last_lr()
    assert parse_answer("FINAL: -12") == -12 and parse_answer("12") == INVALID
    assert arithmetic_reward(["FINAL: 3", "FINAL: 2", "oops"], [3, 3, 3]) == [1.0, 0.1, 0.0]
    print(
        "\nV9 CPU self-test passed: verified training traces, original rows, matched control, restart boundaries, scheduler state restoration, parser/reward."
    )


CHECKPOINTS = ROOT / "checkpoints"
RUNS = {  # shipped run -> its recipe in configs/
    "r14_sft_v9_reasoning": "sft_v9.json",
    "r14_v11_seed123_grpo": "grpo_v11.json",
}
# recipe argument -> key in run_config.json
RUN_CONFIG_KEYS = {
    "steps": "steps",
    "lr": "learning_rate",
    "schedule": "schedule",
    "start_progress": "start_progress",
    "lr_policy": "lr_scheduler_type",
    "seed": "seed",
    "group": "group",
    "temperature": "temperature",
    "beta": "beta",
    "save_every": "save_every",
}


def count_adapter_parameters(adapter_dir):
    """Trainable LoRA parameters, counted from the saved tensors."""
    from safetensors import safe_open

    total = 0
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="numpy") as f:
        for key in f.keys():
            n = 1
            for d in f.get_slice(key).get_shape():
                n *= d
            total += n
    return total


def check_shipped_runs():
    from .baseline import CAP

    rows = training_rows()
    for run, recipe_name in RUNS.items():
        d = CHECKPOINTS / run
        cfg = json.loads((d / "run_config.json").read_text())
        stats = json.loads((d / "stats.json").read_text())
        n = count_adapter_parameters(d / "adapter")
        assert n == stats["trainable_parameters"] and 0 < n <= CAP, (run, n)
        plan = planned_rows(
            rows,
            cfg["steps"],
            cfg["rows_per_optimizer_step"],
            cfg["seed"],
            cfg["schedule"],
            cfg["start_progress"],
        )
        assert plan_hash(plan) == cfg["plan_sha256"], f"{run}: curriculum plan does not reproduce"
        assert cfg["prompt"] == messages("EXPRESSION")[0]["content"], f"{run}: prompt differs"
        recipe = json.loads((ROOT / "configs" / recipe_name).read_text())
        assert recipe["stage"] == cfg["stage"]
        for key, value in recipe["args"].items():
            if key == "init_adapter":
                assert Path(cfg["init_adapter"]).parts[-2:] == Path(value).parts[-2:], run
            else:
                assert cfg[RUN_CONFIG_KEYS[key]] == value, (
                    run,
                    key,
                    cfg[RUN_CONFIG_KEYS[key]],
                    value,
                )
        print(
            f"{run}: {n:,} trainable parameters (cap {CAP:,}); curriculum hash reproduced; "
            f"configs/{recipe_name} matches run_config.json"
        )
    sft_cfg = json.loads((CHECKPOINTS / "r14_sft_v9_reasoning" / "run_config.json").read_text())
    assert trace_hash(rows) == sft_cfg["training_trace_sha256"], "worked-solution targets changed"
    print("Worked-solution targets reproduce the hash stored with the SFT run.")

    sub = read_rows(ROOT / "submissions" / "submission_v11_seed123.csv")
    with open(ROOT / "submissions" / "submission_v11_seed123.jsonl") as f:
        traces = [json.loads(line) for line in f]
    assert list(sub[0]) == ["id", "answer"] and len(sub) == len(traces) == 600
    assert all(
        s["id"] == t["id"] and int(s["answer"]) == parse_answer(t["completion"])
        for s, t in zip(sub, traces)
    ), "submission answers differ from the parsed completions"
    test_csv = DATA_DIR / "test.csv"
    if test_csv.exists():
        assert [s["id"] for s in sub] == [
            r["id"] for r in read_rows(test_csv)
        ], "ids differ from test.csv"
    print(
        f"Submission: 600 rows; every answer is the course parser applied to the saved completion"
        f"{'; ids in test.csv order' if test_csv.exists() else ''}."
    )


def main():
    selftest()
    print()
    check_shipped_runs()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
