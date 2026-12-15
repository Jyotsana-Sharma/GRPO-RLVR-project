"""CPU-only analysis of the saved runs: accuracy tables, GRPO contribution, error list, figures.

Reads only files already in this repository (validation labels, saved predictions, training
histories, adapter weights). It never reads test labels (there are none) and runs no model.

Usage (from the repository root, with data/validation.csv in place):
    python -m src.analyze

Outputs (docs/reports/):
    validation_summary.csv           accuracy overall / by difficulty / by pattern
    validation_errors.md             every wrong validation answer with the model's completion
    figures/training_reward.png      GRPO reward, reward std and zero-std fraction per logging step
    figures/sft_loss.png             SFT loss per logging step
    figures/validation_accuracy.png  frozen base vs supplied GRPO baseline vs SFT vs final
"""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
DATA_DIR = ROOT / "data"
REPORTS = ROOT / "docs" / "reports"
FIGURES = REPORTS / "figures"
SFT = "r14_sft_v9_reasoning"  # reasoning SFT warm start (seed 42)
FINAL = "r14_v11_seed123_grpo"  # final submission: SFT + GRPO (seed 123)
LEVELS = ("easy", "medium", "hard")
PATTERNS = ("N + N", "N - N", "N * N", "N + N * N", "(N - N) * N", "N * N - N")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pattern(expression):
    return re.sub(r"\d+", "N", expression)


def count_lora_parameters(adapter_dir):
    """Number of trainable LoRA parameters, counted from the saved adapter tensors."""
    from safetensors import safe_open

    total = 0
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="numpy") as f:
        for key in f.keys():
            shape = f.get_slice(key).get_shape()
            n = 1
            for d in shape:
                n *= d
            total += n
    return total


def score(run):
    """Per-question correctness of a run's saved validation predictions."""
    gold = {r["id"]: r for r in read_csv(DATA_DIR / "validation.csv")}
    preds = {r["id"]: int(r["answer"]) for r in read_csv(CHECKPOINTS / run / "validation.csv")}
    traces = {}
    with open(CHECKPOINTS / run / "validation.jsonl") as f:
        for line in f:
            x = json.loads(line)
            traces[x["id"]] = x["completion"]
    assert set(preds) == set(gold), f"{run}: prediction ids differ from validation.csv"
    rows = []
    for i, g in gold.items():
        rows.append(
            dict(
                id=i,
                expression=g["expression"],
                difficulty=g["difficulty"],
                pattern=pattern(g["expression"]),
                answer=int(g["answer"]),
                prediction=preds[i],
                correct=preds[i] == int(g["answer"]),
                completion=traces[i],
            )
        )
    return rows


def accuracy(rows, key=None, value=None):
    sub = [r for r in rows if key is None or r[key] == value]
    return sum(r["correct"] for r in sub), len(sub)


def summarize(name, rows):
    out = {"model": name}
    c, n = accuracy(rows)
    out["overall"] = f"{c}/{n} ({100 * c / n:.2f}%)"
    for level in LEVELS:
        c, n = accuracy(rows, "difficulty", level)
        out[level] = f"{c}/{n} ({100 * c / n:.0f}%)"
    for p in PATTERNS:
        c, n = accuracy(rows, "pattern", p)
        out[p] = f"{c}/{n}"
    out["invalid"] = sum(r["prediction"] == -999999 for r in rows)
    return out


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    # Parameter counts, read from the adapter files themselves.
    for run in (SFT, FINAL):
        n = count_lora_parameters(CHECKPOINTS / run / "adapter")
        cfg = json.loads((CHECKPOINTS / run / "adapter" / "adapter_config.json").read_text())
        print(
            f"{run}: {n:,} trainable LoRA parameters (r={cfg['r']}, alpha={cfg['lora_alpha']}, "
            f"targets={cfg['target_modules']}, cap 1,000,000)"
        )

    # Accuracy of the saved validation predictions.
    runs = {"SFT only (reasoning warm start)": score(SFT), "Final: SFT + GRPO (V11)": score(FINAL)}
    summaries = [summarize(name, rows) for name, rows in runs.items()]
    for s in summaries:
        print(f"\n{s['model']}\n  overall {s['overall']}")
        print("  " + "  ".join(f"{lv} {s[lv]}" for lv in LEVELS))
        print("  " + "  ".join(f"[{p}] {s[p]}" for p in PATTERNS) + f"  invalid {s['invalid']}")
    with open(REPORTS / "validation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)

    sft, final = runs.values()
    c_sft, n = accuracy(sft)
    c_fin, _ = accuracy(final)
    print(
        f"\nGRPO contribution on validation: {c_sft}/{n} -> {c_fin}/{n} ({(c_fin - c_sft) / n * 100:+.2f} points)"
    )
    fixed = [a["id"] for a, b in zip(sft, final) if not a["correct"] and b["correct"]]
    broken = [a["id"] for a, b in zip(sft, final) if a["correct"] and not b["correct"]]
    print(f"  fixed by GRPO: {fixed}\n  broken by GRPO: {broken}")

    # Every wrong answer, with the model's own working.
    with open(REPORTS / "validation_errors.md", "w") as f:
        for name, rows in runs.items():
            wrong = [r for r in rows if not r["correct"]]
            f.write(f"## {name}: {len(wrong)} wrong of {len(rows)}\n\n")
            for r in wrong:
                f.write(
                    f"**{r['id']}** `{r['expression']}` = {r['answer']} ({r['difficulty']}), model said {r['prediction']}\n\n"
                )
                f.write("```\n" + r["completion"].strip() + "\n```\n\n")
    print("\nWrong answers of the final model:")
    for r in final:
        if not r["correct"]:
            print(f"  {r['id']}  {r['expression']} = {r['answer']}  predicted {r['prediction']}")
            print("    " + r["completion"].strip().replace("\n", " | "))

    # GRPO training reward.
    hist = [
        h for h in json.loads((CHECKPOINTS / FINAL / "history.json").read_text()) if "reward" in h
    ]
    steps = [h["step"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(steps, [h["reward"] for h in hist], color="#1f5fa8", lw=1.5, label="mean reward")
    ax[0].fill_between(
        steps,
        [h["reward"] - h["reward_std"] for h in hist],
        [min(1.0, h["reward"] + h["reward_std"]) for h in hist],
        color="#1f5fa8",
        alpha=0.2,
        label="± mean within-group std",
    )
    ax[0].set(
        xlabel="GRPO optimizer step",
        ylabel="reward",
        title="GRPO training reward (V11)",
        ylim=(0.6, 1.02),
    )
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].plot(
        steps,
        [h["frac_reward_zero_std"] for h in hist],
        color="#b8521c",
        lw=1.5,
        label="groups with zero reward std",
    )
    ax[1].plot(steps, [h["kl"] for h in hist], color="#4a7a3a", lw=1.5, label="KL to frozen base")
    ax[1].set(xlabel="GRPO optimizer step", title="Reward saturation and KL", ylim=(0, 1.05))
    ax[1].legend(loc="center right", fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "training_reward.png", dpi=200)
    plt.close(fig)
    rewards = [h["reward"] for h in hist]
    zero = [h["frac_reward_zero_std"] for h in hist]
    print(
        f"\nGRPO log: {len(hist)} logging points; mean reward {sum(rewards) / len(rewards):.4f} "
        f"(min {min(rewards):.3f}); mean fraction of zero-std groups {sum(zero) / len(zero):.3f}; "
        f"logging points with any reward variance: {sum(z < 1 for z in zero)}"
    )

    # SFT loss.
    sh = [h for h in json.loads((CHECKPOINTS / SFT / "history.json").read_text()) if "loss" in h]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.semilogy([h["step"] for h in sh], [h["loss"] for h in sh], color="#1f5fa8", lw=1.3)
    for b in (120, 420, 840):
        ax.axvline(b, color="grey", ls="--", lw=0.8)
    ax.set(
        xlabel="SFT optimizer step (32 rows each)",
        ylabel="loss (log scale)",
        title="Reasoning SFT loss",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "sft_loss.png", dpi=200)
    plt.close(fig)

    # Accuracy comparison. Base and supplied-baseline numbers are from the experiment ledger.
    ledger = {r["model"]: r for r in read_csv(REPORTS / "experiment_results.csv")}
    bars = [
        ("Frozen base", ledger["Frozen base"]),
        ("Supplied GRPO\nbaseline (r8)", ledger["r8_s150"]),
        ("Reasoning SFT\n(warm start)", ledger[SFT]),
        ("Final: SFT+GRPO\n(V11)", ledger[FINAL]),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    width = 0.2
    colors = {"overall": "#222222", "easy": "#7fb3d5", "medium": "#2e86c1", "hard": "#1b4f72"}
    for j, key in enumerate(["validation_pct", "easy_pct", "medium_pct", "hard_pct"]):
        label = key.replace("validation_pct", "overall").replace("_pct", "")
        xs = [i + (j - 1.5) * width for i in range(len(bars))]
        ax.bar(xs, [float(b[1][key]) for b in bars], width, label=label, color=colors[label])
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    for i, b in enumerate(bars):
        v = float(b[1]["validation_pct"])
        ax.text(i - 1.5 * width, v + 1.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.set(ylabel="validation accuracy (%)", ylim=(0, 118))
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "validation_accuracy.png", dpi=200)
    plt.close(fig)
    print("\nFigures and tables written to docs/reports/.")


if __name__ == "__main__":
    main()
