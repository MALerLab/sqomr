import os
import argparse
from pathlib import Path
import random
from datetime import datetime
import copy

import torch

import numpy as np

import wandb
import hydra
from omegaconf import DictConfig, OmegaConf

from modules.lmxe.lmxe.evaluation import calc_ser_metric

from sqomr.trainer import Trainer
from sqomr import data_utils
from sqomr.model_zoo import OMRModel
from sqomr.loss_utils import CrossEntropyLoss
from sqomr.loss_utils import CosineAnnealingWarmUpRestarts, CosineLRScheduler
from sqomr.train_utils import load_config
from eval import eval_omr_ned


get_ts = lambda: datetime.now().strftime('%Y-%m-%d-%H-%M-%S')


def generate_experiment_name(config):
  # add base hyperparameters to the experiment name
  model_name = config.nn_params.model_type
  dataset_name = config.data.alias
  batch_size = config.train_params.batch_size
  seq_variant = config.data.sequence.variant
  seq_level = config.data.sequence.level
  max_sequence_length = config.train_params.max_sequence_length 
  

  # Combine the information into a single string for the experiment name
  experiment_name = f"{get_ts()}:{dataset_name}:{model_name}:{seq_variant}:{seq_level}:{max_sequence_length}"
  
  return experiment_name


def setup_log(config):
  experiment_name = generate_experiment_name(config)
  
  if config.general.log:
    wandb_config = config.wandb_config
    
    wandb_run = wandb.init(
      project=wandb_config.project,
      entity=wandb_config.entity,
      name=experiment_name,
      config =OmegaConf.to_container(config),
      notes=wandb_config.notes,
    )
    
    save_dir = wandb_run.dir + '/checkpoints/'
    Path(save_dir).mkdir(exist_ok=True, parents=True)

    OmegaConf.save(config=dict(wandb_run.config), f=(wandb_run.dir + '/config.yaml'))
  
  else:
    wandb_run = None
    save_dir = f'wandb/debug/{experiment_name}/files/checkpoints/'
    Path(save_dir).mkdir(exist_ok=True, parents=True)
    OmegaConf.save(config=config, f=str(Path(save_dir).parent / 'config.yaml'))
  
  return wandb_run, save_dir


def resume_log(config):
  wandb_dir = Path(config.general.wandb_dir)
  run_id = wandb_dir.name.split('-')[-1]

  wandb_dir =  wandb_dir / 'files'
  save_dir = wandb_dir / 'checkpoints'

  latest_checkpoint = sorted( save_dir.glob('iter*.pt'), key=lambda p: int(p.stem.split('_')[0].replace('iter', '')), reverse=True )[0]
  cur_iter = int(latest_checkpoint.stem.split('_')[0].replace('iter', ''))

  config = torch.load(latest_checkpoint, map_location='cpu', weights_only=False)['config']
  OmegaConf.update(config, 'general.wandb_dir', wandb_dir, force_add=True)
  OmegaConf.update(config, 'train_params.pretrained_weights', str(latest_checkpoint), force_add=True)

  wandb_config = config.wandb_config

  experiment_name = generate_experiment_name(config)
  
  wandb_run = wandb.init(
    project=wandb_config.project,
    entity=wandb_config.entity,
    name=experiment_name,
    config = OmegaConf.to_container(config),
    notes=f'[RESUMED {run_id}] ' + wandb_config.notes,
  )

  save_dir = wandb_run.dir + '/checkpoints/'
  OmegaConf.save(config=dict(wandb_run.config), f=(wandb_run.dir + '/config.yaml'))
  
  return config, wandb_run, save_dir, cur_iter


schedulers = {
  'not-using': None,
  'cosineannealing': CosineAnnealingWarmUpRestarts, 
  'cosinelr': CosineLRScheduler,
}

def get_scheduler(config, optimizer):
  if config.train_params.scheduler == 'cosineannealing':
    scheduler = schedulers[config.train_params.scheduler](
      optimizer, 
      T_0=config.train_params.num_steps_per_cycle, 
      T_mult=2, 
      eta_min=0, 
      eta_max=config.train_params.max_lr, 
      T_up=config.train_params.warmup_steps, 
      gamma=config.train_params.gamma,
    )
  
  elif config.train_params.scheduler == 'cosinelr':
    scheduler = schedulers[config.train_params.scheduler](
      optimizer, 
      total_steps=config.train_params.num_iter * config.train_params.decay_step_rate, 
      warmup_steps=config.train_params.warmup_steps, 
      lr_min_ratio=0.1, 
      cycle_length=1.0,
    )
  
  else:
    scheduler = None
  
  return scheduler


def prepare_trainer(config, wandb_run, save_dir, current_iter):
  nn_params = config.nn_params
  encoder_params = config.nn_params.encoder_params
  decoder_params = config.nn_params.decoder_params
  data_config = config.data

  # Absolute length of token sequence
  max_sequence_length = config.train_params.max_sequence_length 

  # get dataset maker class by name
  # { OMRDatasetMaker, }
  omr_dataset = getattr(data_utils, data_config.dataset)( 
    data_dir=data_config.data_dir,
    metadata_dirname=Path.cwd() / 'metadata' / data_config.metadata_dirname,
    image_height=data_config.image.height,
    max_sequence_length=max_sequence_length,
    num_special_tokens=data_config.sequence.num_special_tokens,
    data_config=data_config,
  )
  
  trainset, validset, _ = omr_dataset.get_datasets()
  
  omr_model = OMRModel(
    model_type=nn_params.model_type,
    model_params=nn_params,
    max_length=max_sequence_length,
    vocab=omr_dataset.vocab,
  )

  if config.train_params.pretrained_weights and Path(config.train_params.pretrained_weights).exists():
    print(f"Loading pretrained weights from {config.train_params.pretrained_weights}")
    checkpoint = torch.load(config.train_params.pretrained_weights, map_location='cpu', weights_only=False)
    model_weight = checkpoint['model']
    optimizer_state = checkpoint['optim']

    omr_model.load_state_dict(model_weight, strict=False)
  
  omr_model.to(config.train_params.device)
  
  total_params = sum(p.numel() for p in omr_model.parameters())
  print(f"Total Num Params: {total_params}")
  
  # log in wandb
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
  
  wandb_dir = Path(wandb_run.dir).parent if wandb_run else Path(save_dir).parent.parent
  
  test_table = wandb.Table(columns=['type', 'success rate', 'OMR NED', 'GT_num_syms', 'pred_num_syms', 'clef', 'key', 'time', 'note', 'accidental', 'grace', 'tuplet', 'dot', 'flag/beam', 'trem', 'orn', 'artic', 'tie', 'slur', 'measure', 'staff', 'kern'])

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
      tedn=False,
      beam_size=config.inference_params.get('beam_size', 1), # no beam search for the last eval
    )
    for t in test_splits
    if t
  ]
  
  for args in arg_set:
    split_metadata_path = Path.cwd() / 'metadata' / config.data.metadata_dirname / f'{args.data_split}-segments.tsv'
    
    if not split_metadata_path.exists():
      continue
    
    metrics, details_df, inference_output_dir = eval_omr_ned(args, device=trainer.device)
    
    print(f"Evaluating {args.data_split} dataset with BEST model")
    print(f"Evaluation results: {args.data_split}")
    print(f"OMR-NED Macro Avg: {metrics.macro_average_omr_ned:.4f}")
    print(f"OMR-NED Micro Avg: {metrics.micro_average_omr_ned:.4f}")
    print(f"Total Successful Samples: {metrics.total_num_success}")
    print(f"Detailed results saved to: {inference_output_dir / 'metrics.tsv'}")
    
    test_table.add_data(
      args.data_split, 
      metrics.total_num_success / len(details_df) if len(details_df) > 0 else 0, 
      metrics.micro_average_omr_ned, details_df['gt_numsyms'].sum(), details_df['pred_numsyms'].sum(),
      *[ 
        (details_df[k].sum() / metrics.total_numsyms) if metrics.total_numsyms > 0 else 'NaN'
        for k in [
          'clef', 'keysig', 'timesig', 'note', 'accidental', 
          'graceness', 'tuplet', 'dot', 'flag/beam', 'fingered tremolo', 
          'ornament', 'articulation', 'tie', 'slur', 'entire measure', 
          'entire staff', 'bad kern syntax'
        ] 
      ]
    )

  if config.general.log:
    wandb_run.log({'last_test': test_table})


if __name__ == "__main__":
  main()