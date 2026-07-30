export CUDA_VISIBLE_DEVICES=1
python3 inference.py \
  -w /home/dongmin/userdata/dongmin/zeus-omr-pytorch/wandb/run-20250907_183836-95c8fvz6 \
  -d /home/dongmin/userdata/dongmin/zeus-omr-pytorch/metadata/ytamt_ossq_v2.0.0_unique_vocab_256/valid_inf/valid-segments.tsv \
  --checkpoint best \
  --max-length 1400 \
