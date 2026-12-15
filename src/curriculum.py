"""Ordered easy-to-hard curriculum sampler and the restart learning-rate schedule.

Stages (fraction of training): 0-10% single operations; 10-35% compositions are introduced;
35-70% a*b-c is introduced; 70-100% mixed review. The learning rate warms up over the first 5% of
steps, then follows a cosine that restarts at 10/35/70% with a floor of 10% of each stage peak.
"""

import csv
import hashlib
import math
import random
from collections import Counter

from .data import PATTERNS, pattern


ANCHORS = (
    (0.00, (1 / 3, 1 / 3, 1 / 3, 0, 0, 0)),
    (0.10, (1 / 3, 1 / 3, 1 / 3, 0, 0, 0)),
    (0.35, (0.10, 0.10, 0.20, 0.35, 0.25, 0)),
    (0.70, (0.05, 0.05, 0.10, 0.25, 0.25, 0.30)),
    (1.00, (0.10, 0.10, 0.10, 0.20, 0.25, 0.25)),
)

# Same data plan as V7; change only the LR schedule in the first experiment.
LR_PHASES = ((0.0, 0.10, 1.0), (0.10, 0.35, 1.0), (0.35, 0.70, 1.0), (0.70, 1.0, 0.5))

LR_FLOOR = 0.10  # fraction of each stage's peak


def lr_multiplier(step, total_steps):
    """Warm up only at the start; restart at each curriculum boundary.
    Step is the number of completed optimizer updates, as used by LambdaLR.
    """
    if step >= total_steps:
        return LR_PHASES[-1][2] * LR_FLOOR
    for i, (lo, hi, peak) in enumerate(LR_PHASES):
        start, end = int(lo * total_steps), int(hi * total_steps)
        if start <= step < end:
            span = end - start
            warmup = min(max(1, round(0.05 * total_steps)), max(1, span - 1)) if i == 0 else 0
            local = step - start
            if local < warmup:
                return peak * local / warmup
            progress = (local - warmup) / max(1, span - warmup - 1)
            return peak * (LR_FLOOR + (1 - LR_FLOOR) * (1 + math.cos(math.pi * progress)) / 2)
    raise ValueError("No LR phase for step")


def weights(progress):
    progress = max(0.0, min(1.0, float(progress)))
    for (lo, a), (hi, b) in zip(ANCHORS, ANCHORS[1:]):
        if progress <= hi:
            t = (progress - lo) / (hi - lo)
            w = (1 - math.cos(math.pi * t)) / 2
            return tuple((1 - w) * x + w * y for x, y in zip(a, b))
    return ANCHORS[-1][1]


def planned_rows(rows, steps, per_step, seed, schedule, start_progress=0.0):
    """Seeded sampling of original rows; cycle each category without replacement
    until its 300 examples are exhausted. Repeats use the same supplied labels.
    matched_shuffle uses exactly the same multiset but destroys the ordering.
    """
    rng = random.Random(seed)
    pools = {p: [r for r in rows if pattern(r["expression"]) == p] for p in PATTERNS}
    for p in PATTERNS:
        rng.shuffle(pools[p])
    pos = {p: 0 for p in PATTERNS}
    result = []
    for s in range(steps):
        t = start_progress + (1 - start_progress) * s / max(1, steps - 1)
        probs = (1 / 6,) * 6 if schedule == "uniform" else weights(t)
        for p in rng.choices(PATTERNS, weights=probs, k=per_step):
            if pos[p] == len(pools[p]):
                rng.shuffle(pools[p])
                pos[p] = 0
            result.append(pools[p][pos[p]])
            pos[p] += 1
    if schedule == "matched_shuffle":
        random.Random(seed + 777).shuffle(result)
    return result


def plan_summary(rows, steps, per_step):
    print("Actual sampled counts by training phase (not probabilities):", flush=True)
    print("step range | single-op | intermediate | hardest | total")
    cuts = sorted(set([0, int(0.10 * steps), int(0.35 * steps), int(0.70 * steps), steps]))
    for lo, hi in zip(cuts, cuts[1:]):
        c = Counter(pattern(r["expression"]) for r in rows[lo * per_step : hi * per_step])
        print(
            f"{lo+1:5}-{hi:<5} | {sum(c[p] for p in PATTERNS[:3]):9} | "
            f"{sum(c[p] for p in PATTERNS[3:5]):12} | {c[PATTERNS[5]]:7} | {sum(c.values()):5}"
        )
    print("Total per expression:", dict(Counter(pattern(r["expression"]) for r in rows)))
    print("Unique original training questions:", len({r["id"] for r in rows}), flush=True)


def plan_hash(rows):
    return hashlib.sha256(
        "\n".join(r["id"] + "\t" + r["expression"] + "\t" + r["answer"] for r in rows).encode()
    ).hexdigest()


def write_plan(path, rows, per_step):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer_step", "train_id", "pattern"])
        for i, r in enumerate(rows):
            w.writerow([i // per_step + 1, r["id"], pattern(r["expression"])])
