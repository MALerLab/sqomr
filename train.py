import os
import argparse
from pathlib import Path
import random
from datetime import datetime
import copy

import torch

import csv
import numpy as np
import pandas as pd

import wandb
import hydra
from omegaconf import DictConfig, OmegaConf

from modules.lmxe.lmxe.evaluation import calc_ser_metric

from sqomr.trainer import Trainer
from sqomr import datasets
from sqomr.model_zoo import OMRModel
from sqomr.utils.loss import CrossEntropyLoss
from sqomr.utils.train import (
  setup_log,
  resume_log,
  get_scheduler,
  prepare_model
)
from sqomr.utils.eval import aggregate_omr_ned
from sqomr.utils import data as data_utils

from eval import eval_omr_ned


def prepare_trainer(config, wandb_run, save_dir, current_iter):
  nn_params = config.nn_params
  data_config = config.data

  # Absolute length of token sequence
  max_sequence_length = config.train_params.max_sequence_length 

  # get dataset maker class by name
  # { OMRDatasetMaker, }
  omr_dataset = getattr(datasets, data_config.dataset)( 
    data_dir=data_config.data_dir,
    metadata_dirname=Path.cwd() / 'metadata' / data_config.metadata_dirname,
    image_height=data_config.image.height,
    max_sequence_length=max_sequence_length,
    num_special_tokens=data_config.sequence.num_special_tokens,
    data_config=data_config,
  )
  
  trainset, validset, _ = omr_dataset.get_datasets()
  
  omr_model = prepare_model(
    config=config,
    vocab=omr_dataset.vocab,
  )
  
  model_weight = None
  optimizer_state = None
  # if there are pretrained weights, load them
  if (
    config.train_params.pretrained_weights and 
    Path(config.train_params.pretrained_weights).exists()
  ):
    print(f"Loading pretrained weights from {config.train_params.pretrained_weights}")
    checkpoint = torch.load(config.train_params.pretrained_weights, map_location='cpu', weights_only=False)
    model_weight = checkpoint['model']
  
  if model_weight is not None:
    omr_model.load_state_dict(model_weight, strict=False)
  
  omr_model.to(config.train_params.device)
  
  total_params = sum(p.numel() for p in omr_model.parameters())
  print(f"Total Num Params: {total_params}")
  
  if config.general.log:
    wandb_run.log({'nn_total_params': total_params})
  
  # get loss function
  loss_fn = CrossEntropyLoss(ignore_index=trainset.vocab.pad_idx)
  
  # get optimizer and scheduler
  optimizer = torch.optim.AdamW(
    omr_model.parameters(), 
    lr=config.train_params.initial_lr, 
    betas=(0.9, 0.95), 
    eps=1e-08, 
    weight_decay=0.01
  )

  # Restore optimizer state when resuming from checkpoint
  if config.general.get('wandb_dir', ''):
    print(f"Restoring Optimizer state from {config.train_params.pretrained_weights}")
    optimizer.load_state_dict(optimizer_state)

  scheduler = get_scheduler(config, optimizer)

  # Restore scheduler state when resuming from checkpoint
  if config.general.get('wandb_dir', ''):
    scheduler.last_epoch = current_iter - 1

  # get bucket config
  bucket_config = data_config.bucket
  
  collate_fn = getattr(
    data_utils, 
    data_config.collator, 
    data_utils.ImageSequenceCollator
  )(
    sequence_pad_value=omr_dataset.vocab.pad_idx, 
    img_pad_value=config.data.image.get('pad_value', 1),
    max_image_height=nn_params.encoder_params.cnn_stack.input_height,
  )
  
  trainer = Trainer(
    model=omr_model,
    optimizer=optimizer,
    scheduler=scheduler,
    loss_fn=loss_fn,
    train_set=trainset,
    valid_set=validset,
    collate_fn=collate_fn,
    save_dir=save_dir,
    vocab=omr_dataset.vocab,
    bucket_config=bucket_config,
    use_fp16=config.use_fp16,
    batch_size=config.train_params.batch_size,
    max_length=max_sequence_length,
    config=config,
    wandb_run=wandb_run,
  )
  
  return trainer


@hydra.main(version_base=None, config_path="./config/", config_name="config")
def main(config: DictConfig):
  config = copy.deepcopy(config)

  # resume training
  if config.general.get('wandb_dir', ''):
    config, wandb_run, save_dir, cur_iter = resume_log(config)
    print(f'TRAIN RESUMING on iter #: {cur_iter}')

  # new training
  else: 
    wandb_run, save_dir = setup_log(config)
    cur_iter = 0
  
  
  if config.general.seed:
    torch.manual_seed(config.general.seed)
    np.random.seed(config.general.seed)
    random.seed(config.general.seed)
  

  trainer = prepare_trainer(config, wandb_run, save_dir, current_iter=cur_iter)
  trainer.train_by_num_iter(config.train_params.num_iter, current_iter=cur_iter)
  
  if not config.general.eval_last:
    return
  
  trainer.model.to('cpu')
  
  wandb_dir = (
    Path(wandb_run.dir).parent 
    if wandb_run 
    else Path(save_dir).parent.parent
  )
  
  table_columns = [
    'type', 
    'success_rate',
    'omr_ned',
    'gt_numsyms',
    'pred_numsyms',
    'omr_edit_distance',
    'clef',
    'keysig',
    'timesig',
    'note',
    'graceness',
    'accidental',
    'tuplet',
    'dot',
    'flag/beam',
    'fingered tremolo',
    'ornament',
    'articulation',
    'note stem',
    'note head',
    'tie',
    'slur',
    'entire measure',
    'entire staff',
    'bad kern syntax',
  ]
  
  test_table = wandb.Table(columns=table_columns)

  test_splits = [ 
    p.stem.split('-')[0].replace('test_', '')
    for p in (Path.cwd() / 'metadata' / config.data.metadata_dirname).glob('test*-segments.*')
  ]

  arg_set = [
    argparse.Namespace(
      experiment=wandb_dir,
      checkpoint='best',
      data_split=f'test_{t}',
      max_length=config.train_params.max_sequence_length,
      batch_size=config.train_params.batch_size,
      max_eval_worker=0,
      force_new=True,
    )
    for t in test_splits
    if t
  ]
  
  for args in arg_set:
    split_metadata_path = Path.cwd() / 'metadata' / config.data.metadata_dirname / f'{args.data_split}-segments.tsv'
    
    if not split_metadata_path.exists():
      continue
    
    metrics, inference_output_dir = eval_omr_ned(args, device=trainer.device)
    
    print(f"Evaluating {args.data_split} dataset with BEST model")
    print(f"Evaluation results: {args.data_split}")
    print(f"OMR-NED: {metrics.micro_average_omr_ned:.4f}")
    print(f"Total Successful Samples: {metrics.total_num_success}")
    print(f"Detailed results saved to: {metrics.output_file_path}")
    
    log_path = inference_output_dir / f'omr_ned_summary.txt'
    with open(log_path, 'w') as log_file:
      print(f"Evaluating {args.data_split} dataset with BEST model", file=log_file)
      print(f"Evaluation results: {args.data_split}", file=log_file)
      print(f"OMR-NED: {metrics.micro_average_omr_ned:.4f}", file=log_file)
      print(f"Total Successful Samples: {metrics.total_num_success}", file=log_file)
      print(f"Detailed results saved to: {metrics.output_file_path}", file=log_file)
    
    omr_ned_summary_csv_path = inference_output_dir / 'omr_ned_summary.tsv'
    omr_ned_summary_csv_path = aggregate_omr_ned(
      metrics.output_file_path,
      omr_ned_summary_csv_path,
      columns=table_columns[3:]
    )
    
    with open(omr_ned_summary_csv_path, 'r') as f:
      reader = csv.reader(f, delimiter='\t')
      header = next(reader) 
      omr_ned_summary = list(reader)
    
    try:
      omr_ned_summary = omr_ned_summary[0]
    except:
      print(f"No data in OMR-NED summary for {args.data_split}, skipping logging to WandB table.")
      continue
    
    col_name_to_idx = {
      col_name: idx
      for idx, col_name in enumerate(header)
    }
    
    test_table.add_data(
      args.data_split, 
      *[
        omr_ned_summary[col_name_to_idx[col_name]]
        for col_name in table_columns[1:]
      ]
    )

  if config.general.log:
    wandb_run.log({'last_test': test_table})


if __name__ == "__main__":
  main()