"""Exact inference script used for the Kaggle submission, and per-template validation diagnosis.

One greedy completion per question (do_sample=False, num_beams=1, num_return_sequences=1,
max_new_tokens=128), the fixed prompt in src/prompt.py and the course parser reward.parse_answer.
No arithmetic is executed: the answer is whatever the model writes on its FINAL: line.

Usage:
    python -m src.predict predict --adapter checkpoints/r14_v11_seed123_grpo/adapter \
        --data data/test.csv --output submissions/submission.csv --batch 16
    python -m src.predict diagnose --data <validation predictions .csv>
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .baseline import load_base
from .data import DATA_DIR, PATTERNS, pattern, read_rows
from .prompt import messages
from .reward import parse_answer


def predict(a):
    import torch
    from peft import PeftModel
    from copy import deepcopy

    model, tok, _ = load_base()
    if a.adapter:
        p = a.adapter.resolve()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (p / name).is_file():
                raise FileNotFoundError(p / name)
        model = PeftModel.from_pretrained(model, str(p))
    model.eval()
    model.config.use_cache = True
    g = deepcopy(model.generation_config)
    g.do_sample = False
    g.num_beams = 1
    g.num_return_sequences = 1
    g.max_new_tokens = 128
    g.temperature = None
    g.top_p = None
    g.top_k = None
    g.pad_token_id = tok.pad_token_id
    rows = read_rows(a.data)
    assert rows and len({r["id"] for r in rows}) == len(rows)
    preds = []
    traces = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i : i + a.batch]
        prompts = [
            tok.apply_chat_template(
                messages(r["expression"]), tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
            "cuda"
        )
        with torch.inference_mode():
            ids = model.generate(**inputs, generation_config=g, use_cache=True)
        assert ids.shape[0] == len(batch)
        texts = tok.batch_decode(ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for r, text in zip(batch, texts):
            pred = parse_answer(text)
            preds.append({"id": r["id"], "answer": pred})
            traces.append({"id": r["id"], "completion": text, "prediction": pred})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    a.output.with_suffix(".jsonl").write_text("".join(json.dumps(x) + "\n" for x in traces))
    if "answer" in rows[0]:
        for level in ("all", "easy", "medium", "hard"):
            pairs = [
                (r, p) for r, p in zip(rows, preds) if level == "all" or r["difficulty"] == level
            ]
            if pairs:
                print(
                    f'{level}: {sum(int(r["answer"])==p["answer"] for r,p in pairs)/len(pairs):.2%} (n={len(pairs)})'
                )
    print(f"Saved {len(preds)} predictions to {a.output}", flush=True)


def diagnose(a):
    val = {r["id"]: r for r in read_rows(DATA_DIR / "validation.csv")}
    preds = read_rows(a.data)
    assert len(preds) == len(val) and {p["id"] for p in preds} == set(val)
    c = Counter()
    n = Counter()
    for p in preds:
        r = val[p["id"]]
        k = pattern(r["expression"])
        n[k] += 1
        c[k] += int(int(p["answer"]) == int(r["answer"]))
    for k in PATTERNS:
        print(f"{k:15} {c[k]:3}/{n[k]:3} ({c[k]/n[k]:.2%})")
    print(f"Overall: {sum(c.values())}/{sum(n.values())} ({sum(c.values())/sum(n.values()):.2%})")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--adapter", type=Path, help="LoRA adapter folder; omit to evaluate the frozen base model"
    )
    p.add_argument("--data", type=Path, default=DATA_DIR / "validation.csv")
    p.add_argument(
        "--output", type=Path, required=True, help="CSV of id,answer (+ .jsonl with completions)"
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="also print accuracy per template (validation data only)",
    )
    a = p.parse_args()
    predict(a)
    if a.diagnose:
        diagnose(argparse.Namespace(data=a.output))


if __name__ == "__main__":
    main()
