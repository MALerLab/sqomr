export PYTHONPATH=./modules:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0
export MAX_WORKERS=16
#
export DATA=ossq_v2.3.2_256
export SEG_LEVEL='systemwise'
export DATA_ALIAS="ossq v2.3.2_${SEG_LEVEL}"
#
export IMG_HEIGHT=256
export BATCH_SIZE=64
#
export SEQ_TYPE=abc
export SEQ_VARIANT=abcbpe
export MAX_SEQ_LEN=160
#
export MODEL_TYPE=zeus
export LR=0.001
export SCHEDULER='cosinelr'
#
export DATA_DEBUG=true
export DATA_DEBUG_LEN=100
export PRETRAINED_WEIGHTS=''
export LOG=false
export EVAL_LAST=false
#
python3 train.py \
  train_params.pretrained_weights=$PRETRAINED_WEIGHTS \
  data.debug=$DATA_DEBUG \
  data.debug_len=$DATA_DEBUG_LEN \
  data=$DATA \
  data.sequence.type=$SEQ_TYPE \
  data.sequence.variant=$SEQ_VARIANT \
  nn_params=$MODEL_TYPE \
  train_params.initial_lr=$LR \
  train_params.max_lr="${LR}5" \
  train_params.batch_size=$BATCH_SIZE \
  train_params.num_iter=2 \
  train_params.num_iter_per_validation=2 \
  train_params.num_cycle_per_validation_infer=1 \
  train_params.num_cycle_per_checkpoint=5 \
  train_params.best_model_metric=omr_ned \
  train_params.max_sequence_length=$MAX_SEQ_LEN \
  inference_params.n_inference_log=4 \
  eval_params.max_workers=$MAX_WORKERS \
  nn_params.encoder_params.cnn_stack.input_height=${IMG_HEIGHT} \
  nn_params.encoder_params.pos_enc_length=500 \
  nn_params.encoder_params.model_dim=256 \
  nn_params.decoder_params.model_dim=256 \
  nn_params.decoder_params.num_layer=8 \
  general.seed=0 \
  general.num_workers=8 \
  general.prefetch_factor=1 \
  general.eval_last=$EVAL_LAST \
  general.log=$LOG \
  general.debug=true \
  wandb_config=sqomr \
  "wandb_config.notes='[DEBUG] ${MODEL_TYPE}:256, ${DATA_ALIAS}, ${SEQ_VARIANT}, ${SEG_LEVEL}, max:${MAX_SEQ_LEN}, imgh:${IMG_HEIGHT}'" \
