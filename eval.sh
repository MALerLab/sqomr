#!/bin/bash
REPO="$(cd "$(dirname "$0")" && pwd)"
export CUDA_VISIBLE_DEVICES=1
export EXP_DIR="$REPO/wandb/run-20260418_032052-xd05orfn"
export MAX_WORKER=12
python3 eval.py \
  -w $EXP_DIR \
  --checkpoint best \
  --data_split test_synth \
  --max_length 540 \
  --batch-size 64 \
  --max-eval-worker=$MAX_WORKER \
  --force-new 1 \

python3 eval.py \
  -w $EXP_DIR \
  --checkpoint best \
  --data_split test_scanned \
  --max_length 540 \
  --batch-size 64 \
  --max-eval-worker=$MAX_WORKER \
  --force-new 1 \
