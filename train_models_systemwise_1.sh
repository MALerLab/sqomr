export DATA=ossq_v2.3.2_256
export DATA_ALIAS='ossq v2.3.2'
#
echo "DATA: ${DATA} (${DATA_ALIAS})"
echo "DATA_ALIAS: ${DATA_ALIAS}"
#
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
#
# ABC
export SEQ_TYPE='abc'
# ABC-BPE
export SEQ_VARIANT='abcbpe'
export MAX_SEQ_LEN=330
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
export MAX_SEQ_LEN=1170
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
# export MAX_SEQ_LEN=800
# export MODEL_TYPE='zeus'
# export LR=0.001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# # KERN
# export SEQ_TYPE='krn'
# # BEKRN
# export SEQ_VARIANT='bekrn'
# export MAX_SEQ_LEN=1400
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
# export MAX_SEQ_LEN=1100
# export MODEL_TYPE='zeus'
# export LR=0.001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# # KRN
# export SEQ_VARIANT='krn'
# export MAX_SEQ_LEN=800
# export MODEL_TYPE='zeus'
# export LR=0.001
# export SCHEDULER='cosinelr'
# ./train_model.sh
# export MODEL_TYPE='smt'
# export LR=0.0001
# export SCHEDULER='not-using'
# ./train_model.sh
# #