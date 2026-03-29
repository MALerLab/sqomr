import sys
from pathlib import Path
import argparse
from typing import List, Union
from time import time
from datetime import datetime

import csv
import json
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from sqomr import datasets
from sqomr.datasets import OMRInferenceDataset, VOCAB_DICT
from sqomr.model_zoo import OMRModel
from sqomr.utils.vocab import LMXVocab

from sqomr.utils import get_ts
from sqomr.utils.train import load_config
from sqomr.utils.inference import (
  set_device,
  get_dataset,
  generate_data_loader,
  get_vocab,
  load_model,
  parse_checkpoint_arg,
  inference,
)


def get_argument_parser():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "-w",
    "--experiment",
    required=True,
    type=str,
    help="wandb experiment path",
  )
  parser.add_argument(
    "-d",
    "--data-path",
    required=True,
    type=str,
    help="abolute path to the .csv file with image paths or directory containing images",
  )
  parser.add_argument(
    "--checkpoint",
    required=False,
    type=str,
    default='latest',
    help="select checkpoint, 'latest', 'best', or iteration number",
  )
  parser.add_argument(
    "--max-length",
    required=False,
    type=int,
    default=700,
    help="max length of the inference sequence",
  )
  parser.add_argument(
    "--batch-size",
    required=False,
    type=int,
    default=0,
    help="batch size for inference (default: 0). if 0, use the batch size from the training config",
  )
  parser.add_argument(
    "--beam-size",
    required=False,
    type=int,
    default=1,
    help="beam size for beam search decoding (default: 1, greedy decoding)",
  )
  
  return parser


def main():
  device = set_device()
  
  parser = get_argument_parser()
  args = parser.parse_args()

  wandb_dir = Path(args.experiment)
  config = load_config(wandb_dir)
  
  if config.nn_params.decoder_params.name == "ZeusDecoder":
    config.train_params.max_length = args.max_length
  
  if args.batch_size > 0:
    config.train_params.batch_size = args.batch_size
  
  if args.beam_size > 1:
    config.train_params.batch_size = 1  # beam search only supports batch size 1 for now
  
  # load data
  print(f"Loading images from {args.data_path} dataset")
  dataset = get_dataset(args.data_path)
  vocab = get_vocab(config)
  data_loader = generate_data_loader(config, dataset, vocab)
  
  # load model from checkpoint
  pt_path, iter_cnt = parse_checkpoint_arg(wandb_dir, args.checkpoint)
  model = load_model(config, vocab, pt_path)
  if isinstance(iter_cnt, str):
    print(f"Loaded {iter_cnt} model checkpoint")
  else:
    print(f"Loaded model checkpoint from iteration {iter_cnt}")
  
  model.eval()
  model.to(device)
  
  # create output directory if not exists
  data_path = Path(args.data_path)
  
  if data_path.is_file():
    inference_results_dir = data_path.parent / 'inference_results'
  else:
    inference_results_dir = data_path / 'inference_results'
  inference_results_dir.mkdir(parents=False, exist_ok=True)
  
  output_dir = inference_results_dir / f'{wandb_dir.stem}_{get_ts()}'
  
  _, outputs = inference(
    model, 
    data_loader,
    vocab,
    device,
    beam_size=args.beam_size
  )
  
  checkpoint_tag = iter_cnt if isinstance(iter_cnt, str) else f'iter{iter_cnt}'
  inference_output_path = output_dir / f'inference_{wandb_dir.stem}_{checkpoint_tag}.csv'
  
  print('saving results...')
  with open(inference_output_path, 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['Image Path', 'Sequence'])
    for img_path, seq in zip(dataset.data_path_list, outputs):
      writer.writerow([img_path, seq])


if __name__ == "__main__":
  main()