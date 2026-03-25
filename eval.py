import sys
from pathlib import Path
import shutil
import argparse
import multiprocessing

from collections import Counter, defaultdict
from types import SimpleNamespace

import csv
import pandas as pd

from modules.lmxe.lmxe.LMXEFile import LMXEFile, LMXEMetadata, merge_partwise_lmxes
from modules.lmxe.lmxe import delinearize_lmxe
from modules.lmxe.lmxe.evaluation import calc_ser_metric, TEDn_lmx_xml, calc_omr_ned
from modules.lmxe.lmxe.utils import split_tokens_by_key_token, single_line_to_multi_line_lmxe

from sqomr import datasets
from sqomr.utils.train import load_config
from sqomr.utils.eval import inference_and_calc_omr_ned
from sqomr.utils.inference import (
  set_device, 
  generate_data_loader, 
  get_vocab, 
  load_model,
  parse_checkpoint_arg, 
)


partition = lambda lst, n: [ lst[i:i + n] for i in range(0, len(lst), n) ]


def get_dataset(config, split='test'):
  data_config = config.data
  max_sequence_length = config.train_params.max_sequence_length

  return getattr(datasets, data_config.dataset)(
    data_dir=data_config.data_dir,
    metadata_dirname=Path.cwd() / 'metadata' / config.data.metadata_dirname,
    image_height=data_config.image.height,
    max_sequence_length=max_sequence_length,
    num_special_tokens=data_config.sequence.num_special_tokens,
    data_config=data_config,
  ).get_single_data_split(split, augment=False)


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
    "--checkpoint",
    required=False,
    type=str,
    default='latest',
    help="select checkpoint, 'latest', 'best' or iteration number",
  )
  parser.add_argument(
    "--data_split",
    required=False,
    type=str,
    choices=['train', 'valid', 'test', 'test_scanned', 'test_synth', 'test_gs', 'test_ossq'],
    default='test',
    help="select data split from dataset in the wandb config file",
  )
  parser.add_argument(
    "--max_length",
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
  
  return parser


def eval_omr_ned(args, device):
  wandb_dir = Path(args.experiment)
  config = load_config(wandb_dir)
  
  if config.nn_params.decoder_params.name == 'ZeusDecoder':
    config.train_params.max_length = args.max_length
  
  if args.batch_size > 0:
    config.train_params.batch_size = args.batch_size
  
  if args.beam_size > 1:
    config.train_params.batch_size = 1  # beam search only supports batch size 1 for now
  
  pt_path, iter_cnt = parse_checkpoint_arg(wandb_dir, args.checkpoint)
  
  # create output directory if not exists
  output_dir = wandb_dir / 'files' / 'eval_results'
  output_dir.mkdir(parents=False, exist_ok=True)
  
  iter_cnt_str = args.checkpoint if isinstance(args.checkpoint, str) else f'iter{iter_cnt}'
  
  inference_output_dir = output_dir / f'{iter_cnt_str}_{args.data_split}'
  inference_output_dir.mkdir(parents=False, exist_ok=True)
  
  # if inference output already exists, load it
  if (inference_output_dir / 'metrics.tsv').exists():
    print(f"Already evaluated {args.data_split} dataset with {iter_cnt_str} model")

    df = pd.read_csv(inference_output_dir / 'metrics.tsv', delimiter='\t')
    df_success = df[ df['success'] == 1 ]
    
    numsyms_sum = df_success['gt_numsyms'].sum() + df_success['pred_numsyms'].sum()
    omr_ed_sum = df_success['omr_edit_distance'].sum()
    
    micro_average_omr_ned = omr_ed_sum / numsyms_sum
    macro_average_omr_ned = df_success['omr_ned'].mean()
    
    total_num_success = df_success.shape[0]

    return (
      SimpleNamespace(
        output_file_path=inference_output_dir / 'metrics.tsv',
        macro_average_omr_ned=macro_average_omr_ned,
        micro_average_omr_ned=micro_average_omr_ned,
        total_numsyms=numsyms_sum,
        total_edit_distance=omr_ed_sum,
        total_num_samples=total_num_success,
      ), 
      inference_output_dir
    )
  
  # else, run inference
  else:
    # load data
    print(f"Loading data from {args.data_split} split")
    dataset = get_dataset(config, split=args.data_split)

    vocab = getattr(dataset, 'vocab', None)
    if vocab is None:
      vocab = get_vocab(config)
    
    data_loader = generate_data_loader(config, dataset, vocab)
    
    # load model from checkpoint
    model = load_model(config, vocab, pt_path)
    print(f"Loaded model from {iter_cnt_str} checkpoint")
    
    model.eval()
    model.to(device)
    
    metrics, _ = inference_and_calc_omr_ned(
      config=config,
      model=model,
      vocab=vocab,
      dataset=dataset,
      loader=data_loader,
      device=device,
      output_dir=inference_output_dir,
      include_image_type_in_seg_id=False,
    )
    
    return metrics, inference_output_dir


def calc_ser(args, GT_list, pred_list, log_path):
  with open(log_path, 'a') as log_file:
    print(f"Evaluation results: {args.data_split}", file=log_file)
  
  # eval: clac SER
  print("Calculating SER...")

  ser_metric = calc_ser_metric( GT_list, pred_list )
  ser = ser_metric['SER']
  sert = ser_metric['SERnotuplets']

  print(f"SER: {ser}")
  print(f"SERnotuplets: {sert}")

  # log SER results
  with open(log_path, 'a') as log_file:
    print(f"SER: {ser}", file=log_file)
    print(f"SERnotuplets: {sert}", file=log_file)
  
  return ser, sert


def main():
  device = set_device()
  
  parser = get_argument_parser()
  args = parser.parse_args()
  
  omr_ned_metrics, inference_output_dir = eval_omr_ned(args, device)
  
  log_path = inference_output_dir / f'omr_ned_summary.txt'
  with open(log_path, 'w') as log_file:
    print(f"Evaluation results: {args.data_split}", file=log_file)
    print(f"OMR-NED Macro Avg: {omr_ned_metrics.macro_average_omr_ned:.4f}", file=log_file)
    print(f"OMR-NED Micro Avg: {omr_ned_metrics.micro_average_omr_ned:.4f}", file=log_file)
    print(f"Total Successful Samples: {omr_ned_metrics.total_num_success}", file=log_file)
    print(f"Detailed results saved to: {omr_ned_metrics.output_file_path}", file=log_file)


if __name__ == '__main__':
  main()