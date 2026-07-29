#!/bin/bash
# Usage: run_test_evals.sh <GPU_ID> <short_run_name>:<best_iter> [ <short>:<iter> ... ]
set -u

GPU=$1
shift

REPO=/home/dongmin/userdata/dongmin/sqomr
cd $REPO
export CUDA_VISIBLE_DEVICES=$GPU
export MAX_WORKER=12
export UV_LINK_MODE=copy

LOG_DIR=$REPO/.eval_logs
mkdir -p $LOG_DIR

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

for PAIR in "$@"; do
  SHORT=${PAIR%:*}
  ITER=${PAIR#*:}
  WANDB_DIR=$(ls -d $REPO/wandb/run-*-$SHORT 2>/dev/null | head -1)
  if [ -z "$WANDB_DIR" ]; then
    echo "[$(stamp)] Run $SHORT not found, skipping"
    continue
  fi
  EXP_DIR=$WANDB_DIR
  echo "[$(stamp)] ===== $SHORT iter$ITER test evals ====="

  for SPLIT in test_scanned test_synth; do
    echo "[$(stamp)] --- $SHORT iter$ITER $SPLIT ---"
    uv run python3 eval.py \
      -w $EXP_DIR \
      --checkpoint $ITER \
      --data_split $SPLIT \
      --max_length 790 \
      --batch-size 64 \
      --max-eval-worker=$MAX_WORKER \
      --force-new 1 \
      > $LOG_DIR/${SHORT}_iter${ITER}_${SPLIT}.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "[$(stamp)] OK: $SHORT iter$ITER $SPLIT"
    else
      echo "[$(stamp)] FAIL(rc=$rc): $SHORT iter$ITER $SPLIT"
    fi
  done
done

echo "[$(stamp)] ===== GPU $GPU test evals done ====="
