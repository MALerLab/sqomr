#!/bin/bash
export PYTHONPATH="/home/dongmin/userdata/sqomr:$PYTHONPATH"
export HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN in your environment}"
#
export CUDA_VISIBLE_DEVICES=0
export BATCH_SIZE=64
export MAX_WORKERS=20
export DEVICE='cuda'
#
export EVAL_ONLY=1
export WITH_TIME=1
#
export MAX_LENGTH=2048
export FOLD=0
echo $FOLD
export SPLIT='test_synth'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
#
export SPLIT='test_scanned'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
echo ""
#
#
export FOLD=1
echo $FOLD
export SPLIT='test_synth'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
#
export SPLIT='test_scanned'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
echo ""
#
#
export FOLD=2
echo $FOLD
export SPLIT='test_synth'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
#
export SPLIT='test_scanned'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
echo ""
#
#
export FOLD=3
echo $FOLD
export SPLIT='test_synth'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
#
export SPLIT='test_scanned'
echo $SPLIT
python3 eval_legato.py \
  --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
  --data-split $SPLIT \
  --max-length $MAX_LENGTH \
  --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
  --batch-size $BATCH_SIZE \
  --max-eval-worker $MAX_WORKERS \
  --device $DEVICE \
  --eval-only $EVAL_ONLY \
  --inject-time-signatures $WITH_TIME \

echo ""
echo ""
#
#
# export FOLD=4
# echo $FOLD
# export SPLIT='test_synth'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# #
# export SPLIT='test_scanned'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# echo ""
#
#
#
# export MAX_LENGTH=1024
# #
# export FOLD=0
# echo $FOLD
# export SPLIT='test_synth'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# #
# export SPLIT='test_scanned'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# echo ""
# #
# #
# export FOLD=1
# echo $FOLD
# export SPLIT='test_synth'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# #
# export SPLIT='test_scanned'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# echo ""
# #
# #
# export FOLD=2
# echo $FOLD
# export SPLIT='test_synth'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# #
# export SPLIT='test_scanned'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# echo ""
# #
# #
# export FOLD=3
# echo $FOLD
# export SPLIT='test_synth'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# #
# export SPLIT='test_scanned'
# echo $SPLIT
# python3 eval_legato.py \
#   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
#   --data-split $SPLIT \
#   --max-length $MAX_LENGTH \
#   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
#   --batch-size $BATCH_SIZE \
#   --max-eval-worker $MAX_WORKERS \
#   --device $DEVICE \
#   --eval-only $EVAL_ONLY \
#   --inject-time-signatures $WITH_TIME \

# echo ""
# echo ""
# #
# #
# # export FOLD=4
# # echo $FOLD
# # export SPLIT='test_synth'
# # echo $SPLIT
# # python3 eval_legato.py \
# #   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
# #   --data-split $SPLIT \
# #   --max-length $MAX_LENGTH \
# #   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
# #   --batch-size $BATCH_SIZE \
# #   --max-eval-worker $MAX_WORKERS \
# #   --device $DEVICE \
# #   --eval-only $EVAL_ONLY \
# #   --inject-time-signatures $WITH_TIME \

# # echo ""
# # #
# # export SPLIT='test_scanned'
# # echo $SPLIT
# # python3 eval_legato.py \
# #   --data-path "/home/dongmin/userdata/sqomr/config/data/ossq_v2.4.1_256_fold${FOLD}_partwise.yaml" \
# #   --data-split $SPLIT \
# #   --max-length $MAX_LENGTH \
# #   --output-dir "/home/dongmin/userdata/sqomr/wandb/eval_legato/ossq_v2.4.1_256_fold${FOLD}_partwise/${SPLIT}" \
# #   --batch-size $BATCH_SIZE \
# #   --max-eval-worker $MAX_WORKERS \
# #   --device $DEVICE \
# #   --eval-only 0 \
# #   --inject-time-signatures $WITH_TIME \

# # echo ""
# # echo ""
# #
# #