#!/bin/bash
# Usage: run_valid_all.sh <GPU_ID> <short_run_name> [<short_run_name> ...]
# For each run: delete old valid_out/ and eval_results/, run validation on every
# iter*.pt checkpoint, pick the lowest macro OMR-NED, then run test_scanned and
# test_synth evals on that checkpoint.
set -u

GPU=$1
shift
RUNS="$@"

REPO=/home/dongmin/userdata/dongmin/sqomr
cd $REPO
export CUDA_VISIBLE_DEVICES=$GPU
export MAX_WORKER=12
export UV_LINK_MODE=copy

LOG_DIR=$REPO/.eval_logs
mkdir -p $LOG_DIR

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

for SHORT in $RUNS; do
  WANDB_DIR=$(ls -d $REPO/wandb/run-*-$SHORT 2>/dev/null | head -1)
  if [ -z "$WANDB_DIR" ]; then
    echo "[$(stamp)] Run $SHORT not found, skipping"
    continue
  fi
  EXP_DIR=$WANDB_DIR
  echo "[$(stamp)] ===== Processing $SHORT at $EXP_DIR ====="

  rm -rf $EXP_DIR/files/valid_out
  rm -rf $EXP_DIR/files/eval_results

  ITERS=$(ls $EXP_DIR/files/checkpoints/ | grep -oE '^iter[0-9]+' | sort -u | sed 's/iter//' | sort -n)

  for ITER in $ITERS; do
    echo "[$(stamp)] --- $SHORT iter$ITER valid ---"
    uv run python3 eval.py \
      -w $EXP_DIR \
      --checkpoint $ITER \
      --data_split valid \
      --max_length 790 \
      --batch-size 64 \
      --max-eval-worker=$MAX_WORKER \
      --force-new 1 \
      > $LOG_DIR/${SHORT}_iter${ITER}_valid.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "[$(stamp)] OK: $SHORT iter$ITER"
    else
      echo "[$(stamp)] FAIL(rc=$rc): $SHORT iter$ITER (see $LOG_DIR/${SHORT}_iter${ITER}_valid.log)"
    fi
  done

  BEST_FILE=$LOG_DIR/${SHORT}_best.txt
  uv run python3 - <<PY > $BEST_FILE
from pathlib import Path
import re
exp = Path("$EXP_DIR")
best = None
for d in sorted((exp / 'files' / 'eval_results').glob('iter*_valid')):
    summary = d / 'omr_ned_summary.txt'
    if not summary.exists():
        continue
    m = re.search(r'OMR-NED Macro Avg:\s*([\d.]+)', summary.read_text())
    if not m:
        continue
    ned = float(m.group(1))
    mi = re.match(r'iter(\d+)_valid', d.name)
    if not mi:
        continue
    it = int(mi.group(1))
    print(f"ITER\t{it}\t{ned:.6f}")
    if best is None or ned < best[1]:
        best = (it, ned)
if best:
    print(f"BEST:{best[0]}:{best[1]:.6f}")
else:
    print("BEST:NONE")
PY
  cat $BEST_FILE
  BEST_LINE=$(grep '^BEST:' $BEST_FILE || true)
  if [ -z "$BEST_LINE" ] || [ "$BEST_LINE" = "BEST:NONE" ]; then
    echo "[$(stamp)] No best ckpt for $SHORT, skipping test evals"
    continue
  fi
  BEST_ITER=$(echo "$BEST_LINE" | cut -d: -f2)
  BEST_NED=$(echo "$BEST_LINE" | cut -d: -f3)
  echo "[$(stamp)] $SHORT best iter: $BEST_ITER (macro OMR-NED $BEST_NED)"

  for SPLIT in test_scanned test_synth; do
    echo "[$(stamp)] --- $SHORT iter$BEST_ITER $SPLIT ---"
    uv run python3 eval.py \
      -w $EXP_DIR \
      --checkpoint $BEST_ITER \
      --data_split $SPLIT \
      --max_length 790 \
      --batch-size 64 \
      --max-eval-worker=$MAX_WORKER \
      --force-new 1 \
      > $LOG_DIR/${SHORT}_iter${BEST_ITER}_${SPLIT}.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "[$(stamp)] OK: $SHORT iter$BEST_ITER $SPLIT"
    else
      echo "[$(stamp)] FAIL(rc=$rc): $SHORT iter$BEST_ITER $SPLIT"
    fi
  done
done

echo "[$(stamp)] ===== GPU $GPU done ====="
