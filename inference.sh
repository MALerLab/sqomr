export CUDA_VISIBLE_DEVICES=1
: "${WANDB_DIR:?Set WANDB_DIR to a wandb run dir, e.g. /home/dongmin/userdata/dongmin/zeus-omr-pytorch/wandb/run-20250907_183836-95c8fvz6}"
: "${DATA_TSV:?Set DATA_TSV to a segments tsv, e.g. /home/dongmin/userdata/dongmin/zeus-omr-pytorch/metadata/ytamt_ossq_v2.0.0_unique_vocab_256/valid_inf/valid-segments.tsv}"
python3 inference.py \
  -w "$WANDB_DIR" \
  -d "$DATA_TSV" \
  --checkpoint best \
  --max-length 1400 \
