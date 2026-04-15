export PYTHONPATH=./modules:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=1
export MAX_WORKERS=20
export N_INFERENCE_LOG=0
export SEED=0
export DATA_DIR='/NHNHOME/WORKSPACE/0426030064_A/Dataset'
export DATA_CONF_BASE='ossq_v2.4.1_256'
#
export MODEL_TYPE='smt'
export LR=0.0001
export SCHEDULER='not-using'
# fold 0
# export DATA_CONF_PREFIX='fold0'
# ./train_models_seg_levels.sh
# fold 1
export DATA_CONF_PREFIX='fold1'
./train_models_seg_levels.sh
# fold 2
export DATA_CONF_PREFIX='fold2'
./train_models_seg_levels.sh
# fold 3
export DATA_CONF_PREFIX='fold3'
./train_models_seg_levels.sh