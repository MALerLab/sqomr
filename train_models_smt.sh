export PYTHONPATH=./modules:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=1
export MAX_WORKERS=20
export DATA_DIR='/NHNHOME/WORKSPACE/0426030064_A/Dataset'
#
export MODEL_TYPE='smt'
export LR=0.0001
export SCHEDULER='not-using'
# seed 0
export SEED=0
./train_models_seg_levels.sh
# seed 1
export SEED=1
./train_models_seg_levels.sh
# seed 2
export SEED=2
./train_models_seg_levels.sh
# seed 3
export SEED=3
./train_models_seg_levels.sh