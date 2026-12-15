#!/usr/bin/env bash
# Entry point for verification, training, inference and analysis.
# Run from anywhere; course CSVs must be in data/. Training and inference need one CUDA GPU
# (all reported runs: NVIDIA A100-SXM4-40GB on NYU HPC). New outputs go to runs/ (git-ignored),
# so the shipped checkpoints/ and submissions/ are never overwritten.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEED="${SEED:-123}"                                          # GRPO seed: 123 = final model (V11), 42 = V9
INIT="${INIT:-checkpoints/r14_sft_v9_reasoning/adapter}"     # GRPO starts from this SFT adapter
ACTION="${1:-help}"
if (( $# > 1 )); then echo 'Usage: bash run.sh ACTION' >&2; exit 2; fi

case "$ACTION" in
  help)
    cat <<'USAGE'
Actions:
  verify     CPU self-test: worked solutions, curriculum, LR schedule, parser, shipped runs (no GPU)
  test       CPU unit tests
  predict    Exact inference with the shipped final adapter -> runs/predict/ (submission + validation)
  baseline   Frozen base model and supplied GRPO baseline (rank 8, 150 steps) on validation
  sft        Worked-solution SFT warm start (configs/sft_v9.json) -> runs/sft
  grpo       GRPO (configs/grpo_v11.json) from $INIT with seed $SEED -> runs/grpo_seed$SEED
  analyze    Tables and figures from the shipped runs -> docs/reports/
  reproduce  baseline, sft, grpo for seeds 123 and 42 from runs/sft, then predict and analyze
Environment: PYTHON_BIN (default python), SEED (default 123), INIT (default shipped SFT adapter)
USAGE
    ;;
  verify)
    "$PYTHON_BIN" -m src.verify ;;
  test)
    "$PYTHON_BIN" -m unittest discover -s tests -v ;;
  predict)
    "$PYTHON_BIN" -m src.predict --adapter checkpoints/r14_v11_seed123_grpo/adapter \
      --data data/test.csv --output runs/predict/submission.csv --batch 16
    "$PYTHON_BIN" -m src.predict --adapter checkpoints/r14_v11_seed123_grpo/adapter \
      --data data/validation.csv --output runs/predict/validation.csv --batch 16 --diagnose ;;
  baseline)
    "$PYTHON_BIN" -m src.baseline predict --data data/validation.csv --output runs/base/validation.csv
    "$PYTHON_BIN" -m src.baseline train --steps 150 --rank 8 --seed 42 --output runs/baseline_r8
    "$PYTHON_BIN" -m src.baseline predict --adapter runs/baseline_r8/adapter \
      --data data/validation.csv --output runs/baseline_r8/validation.csv ;;
  sft)
    "$PYTHON_BIN" -u -m src.train sft --config configs/sft_v9.json --output runs/sft
    "$PYTHON_BIN" -m src.predict --adapter runs/sft/adapter --data data/validation.csv \
      --output runs/sft/validation.csv --diagnose ;;
  grpo)
    OUT="runs/grpo_seed$SEED"
    "$PYTHON_BIN" -u -m src.train grpo --config configs/grpo_v11.json --init-adapter "$INIT" \
      --seed "$SEED" --output "$OUT"
    "$PYTHON_BIN" -m src.predict --adapter "$OUT/adapter" --data data/validation.csv \
      --output "$OUT/validation.csv" --diagnose
    "$PYTHON_BIN" -m src.predict --adapter "$OUT/adapter" --data data/test.csv \
      --output "$OUT/submission.csv" ;;
  analyze)
    "$PYTHON_BIN" -m src.analyze ;;
  reproduce)
    bash run.sh verify
    bash run.sh baseline
    bash run.sh sft
    SEED=123 INIT=runs/sft/adapter bash run.sh grpo
    SEED=42 INIT=runs/sft/adapter bash run.sh grpo
    bash run.sh predict
    bash run.sh analyze ;;
  *)
    echo "Unknown action: $ACTION (try: bash run.sh help)" >&2; exit 2 ;;
esac
