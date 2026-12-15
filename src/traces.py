"""Worked-solution SFT targets, derived only for the provided TRAINING questions.

Each target writes the equations of the question's own expression (two-digit multipliers are split
into partial products). The final value must equal the supplied label and must be read back by the
course parser. Course staff approved this for the provided training questions. Nothing here is
used at prediction time, and reasoning_target() refuses any non-training ID.

Usage: python -m src.traces --output runs/traces.jsonl   (writes the 1,800 verified targets)
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .data import PATTERNS, pattern, training_rows
from .reward import parse_answer


def reasoning_target(row):
    """Only called by training/selftest. No eval(), external labels, or new questions."""
    if not row["id"].startswith("train_"):
        raise ValueError("Reasoning labels can only be derived for training rows.")
    expr = row["expression"]
    k = pattern(expr)
    if k not in PATTERNS or not re.fullmatch(r"[0-9+*() \-]+", expr):
        raise ValueError(f"Unexpected training expression: {expr!r}")
    nums = [int(v) for v in re.findall(r"\d+", expr)]
    lines = []

    def op(a, sign, b):
        if sign == "+":
            c = a + b
        elif sign == "-":
            c = a - b
        elif sign == "*":
            c = a * b
        else:
            raise ValueError(sign)
        lines.append(f"{a} {sign} {b} = {c}")
        return c

    if k == PATTERNS[0]:
        result = op(nums[0], "+", nums[1])
    elif k == PATTERNS[1]:
        result = op(nums[0], "-", nums[1])
    elif k == PATTERNS[2]:
        result = op(nums[0], "*", nums[1])
    elif k == PATTERNS[3]:
        a, b, c = nums
        result = op(a, "+", op(b, "*", c))
    elif k == PATTERNS[4]:
        a, b, c = nums
        result = op(op(a, "-", b), "*", c)
    else:
        a, b, c = nums
        assert 10 <= b <= 99
        tens, ones = divmod(b, 10)
        high = op(op(a, "*", tens), "*", 10)
        low = op(a, "*", ones)
        result = op(op(high, "+", low), "-", c)
    if result != int(row["answer"]):
        raise ValueError(f'Derived answer differs from original label for {row["id"]}')
    text = "\n".join(lines + [f'FINAL: {row["answer"]}'])
    assert parse_answer(text) == int(row["answer"])
    return text


def trace_hash(rows):
    return hashlib.sha256(
        "\n".join(r["id"] + "\t" + reasoning_target(r) for r in rows).encode()
    ).hexdigest()


def export_traces(path):
    rows = training_rows()
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "expression": r["expression"],
                        "difficulty": r["difficulty"],
                        "answer": int(r["answer"]),
                        "completion": reasoning_target(r),
                    }
                )
                + "\n"
            )
    print(f"Saved {len(rows)} verified original training traces to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    export_traces(p.parse_args().output)


if __name__ == "__main__":
    main()
