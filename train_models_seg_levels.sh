#
export DATA_ALIAS='ossq v2.4.0'
#
#
# ABC
export SEQ_TYPE='abc'
#
# ABC-BPE
export SEQ_VARIANT='abcbpe'
# systemwise
export DATA='ossq_v2.4.0_256'
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
export MAX_SEQ_LEN=330
./train_model.sh
# partwise
export DATA='ossq_v2.4.0_256_partwise'
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
export MAX_SEQ_LEN=160
./train_model.sh
#
# ABC-Char
export SEQ_VARIANT='cabc'
# systemwise 
export DATA='ossq_v2.4.0_256'
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
export MAX_SEQ_LEN=1170
./train_model.sh
# partwise
export DATA='ossq_v2.4.0_256_partwise'
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
export MAX_SEQ_LEN=500
./train_model.sh
#
# 
# LMXE
export SEQ_TYPE='lmxe'
export SEQ_VARIANT='lmxe'
# systemwise 
export DATA='ossq_v2.4.0_256'
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
export MAX_SEQ_LEN=800
./train_model.sh
# partwise
export DATA='ossq_v2.4.0_256_partwise'
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
export MAX_SEQ_LEN=430
./train_model.sh
#
#
# KERN
export SEQ_TYPE='krn'
#
# BEKRN
export SEQ_VARIANT='bekrn'
# systemwise
export DATA='ossq_v2.4.0_256'
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
export MAX_SEQ_LEN=1400
./train_model.sh
# partwise
export DATA='ossq_v2.4.0_256_partwise'
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
export MAX_SEQ_LEN=520
./train_model.sh
#
# EKRN
export SEQ_VARIANT='ekrn'
# systemwise
export DATA='ossq_v2.4.0_256'
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
export MAX_SEQ_LEN=1100
./train_model.sh
# partwise
export DATA='ossq_v2.4.0_256_partwise'
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
export MAX_SEQ_LEN=390
./train_model.sh
#
# KRN
export SEQ_VARIANT='krn'
# systemwise
export DATA='ossq_v2.4.0_256'
export SEG_LEVEL='systemwise'
export IMG_HEIGHT=256
export BATCH_SIZE=64
export MAX_SEQ_LEN=800
./train_model.sh
# partwise
export DATA='ossq_v2.4.0_256_partwise'
export SEG_LEVEL='partwise'
export IMG_HEIGHT=112
export BATCH_SIZE=256
export MAX_SEQ_LEN=280
./train_model.sh