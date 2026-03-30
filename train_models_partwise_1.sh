export DATA='ossq_v2.3.2_256_partwise'
export DATA_ALIAS='ossq v2.3.2'
#
echo "DATA: ${DATA} (${DATA_ALIAS})"
echo "DATA_ALIAS: ${DATA_ALIAS}"
#
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
#
# ABC
export SEQ_TYPE='abc'
# ABC-BPE
export SEQ_VARIANT='abcbpe'
export MAX_SEQ_LEN=160
export MODEL_TYPE='zeus'
export LR=0.001
export SCHEDULER='cosinelr'
./train_model.sh
export MODEL_TYPE='smt'
export LR=0.0001
export SCHEDULER='not-using'
./train_model.sh
# ABC-Char
export SEQ_TYPE='abc'
export SEQ_VARIANT='cabc'
export MAX_SEQ_LEN=500
export MODEL_TYPE='zeus'
export LR=0.001
export SCHEDULER='cosinelr'
./train_model.sh
export MODEL_TYPE='smt'
export LR=0.0001
export SCHEDULER='not-using'
./train_model.sh
# # 
# # LMXE
# export SEQ_TYPE='lmxe'
# #
# export SEQ_VARIANT='lmxe'
# export MAX_SEQ_LEN=430
# export MODEL_TYPE='zeus'
# export LR=0.001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# #
# # KERN
# export SEQ_TYPE='krn'
# # BEKRN
# export SEQ_VARIANT='bekrn'
# export MAX_SEQ_LEN=520
# export MODEL_TYPE='zeus'
# export LR=0.001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# # EKRN
# export SEQ_VARIANT='ekrn'
# export MAX_SEQ_LEN=390
# export MODEL_TYPE='zeus'
# export LR=0.0001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# # KRN
# export SEQ_VARIANT='krn'
# export MAX_SEQ_LEN=280
# export MODEL_TYPE='zeus'
# export LR=0.0001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# # 