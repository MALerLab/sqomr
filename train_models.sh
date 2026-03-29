export PYTHONPATH=./modules:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0
export MAX_WORKERS=8
./train_models_systemwise_1.sh
./train_models_partwise_1.sh
./train_models_systemwise_2.sh
./train_models_partwise_2.sh