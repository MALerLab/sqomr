import math
import operator
from pathlib import Path
import shutil
from collections import defaultdict, Counter
from types import SimpleNamespace

import csv
import pandas as pd

import numpy as np

import torch
import torch.nn as nn

import wandb

from omegaconf import OmegaConf, DictConfig

from sqomr.model_zoo import OMRModel
from sqomr.utils import get_ts
from sqomr.utils.loss import CosineAnnealingWarmUpRestarts, CosineLRScheduler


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


def wandb_style_config_to_omega_config(wandb_conf):
  # remove wandb related config
  for wandb_key in ["wandb_version", "_wandb"]:
    if wandb_key in wandb_conf:
      del wandb_conf[wandb_key] # wandb-related config should not be overrided! 

  # remove nonnecessary fields such as desc and value
  for key in wandb_conf:
    if isinstance(wandb_conf[key], DictConfig):
      if 'desc' in wandb_conf[key]:
        del wandb_conf[key]['desc']
      if 'value' in wandb_conf[key]:
        wandb_conf[key] = wandb_conf[key]['value']

  return wandb_conf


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
    config=OmegaConf.to_container(config),
    notes=wandb_config.notes,
    id=run_id,
    resume='allow',
  )

  save_dir = wandb_run.dir + '/checkpoints/'
  
  return config, wandb_run, save_dir, cur_iter


def load_config(wandb_dir):
  config = OmegaConf.load(wandb_dir / 'files'/ "config.yaml")
  config = wandb_style_config_to_omega_config(config)

  return config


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


def prepare_model(config, vocab):
  nn_params = config.nn_params
  max_sequence_length = config.train_params.max_sequence_length
  
  # init model from config
  model = OMRModel(
    model_type=nn_params.model_type,
    model_params=nn_params,
    max_length=max_sequence_length,
    vocab=vocab,
  )
  
  return model
