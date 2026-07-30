import sys
import os
import argparse
from pathlib import Path
from types import SimpleNamespace

import csv
import json

from omegaconf import OmegaConf

from tqdm import tqdm

import torch
from PIL import Image
# from transformers import AutoProcessor, AutoTokenizer, GenerationConfig

from musicdiff import DetailLevel

from modules.lmxe.lmxe.evaluation.omr_ned import calc_omr_ned
from modules.omrdp.omrdp.utils.symbolic import inject_time_signatures
from modules.omrdp.omrdp.utils.symbolic.abc import eabc_to_abc
# from modules.legato.legato.models import LegatoModel

from sqomr.utils.eval import sum_partwise_omr_ned, aggregate_omr_ned

# os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_argument_parser():
  parser = argparse.ArgumentParser(
    description=(
    "Evaluation script using the Legato OMR model. "
    "Input TSV must follow sqomr's standard format with columns: 'sub_directory_path', 'seg_id', 'img_type'"
    )
  )
  parser.add_argument(
    "-d", "--data-path",
    required=True,
    type=str,
    help="path to a dataset config yaml file"
  )
  parser.add_argument(
    "--data-split",
    required=True,
    type=str,
    choices=['train', 'valid', 'test', 'test_scanned', 'test_synth', 'test_gs', 'test_ossq'],
    help="select data split from dataset in the metadata dir",
  )
  parser.add_argument(
    "--model-path",
    required=False,
    type=str,
    default="guangyangmusic/legato",
    help="HuggingFace model ID or local path to the Legato checkpoint",
  )
  parser.add_argument(
    "--max-length",
    required=True,
    type=int,
    help="maximum token length for generation",
  )
  parser.add_argument(
    "--output-dir",
    required=True,
    type=str,
    help="directory to write evaluation results (default: next to input TSV)",
  )
  parser.add_argument(
    "--processor-path",
    required=False,
    type=str,
    default=None,
    help="processor path (defaults to --model-path if not set)",
  )
  parser.add_argument(
    "--batch-size",
    required=False,
    type=int,
    default=1,
    help="batch size for inference (default: 1)",
  )
  parser.add_argument(
    "--max-eval-worker",
    required=False,
    type=int,
    default=4,
    help="number of workers for metric computation (default: 4)",
  )
  parser.add_argument(
    "--device",
    required=False,
    type=str,
    default=None,
    help="device override, e.g. 'cuda:1' (default: cuda if available, else cpu)",
  )
  parser.add_argument(
    "--eval-only",
    required=False,
    type=int,
    choices=[0, 1],
    default=1,
    help="only evaluate (1) or evaluate and save predictions (0) (default: 1; generation mode is currently disabled)",
  )
  parser.add_argument(
    "--inject-time-signatures",
    required=False,
    type=int,
    choices=[0, 1],
    default=0,
    help="inject time signatures into the generated ABC (default: 0)",
  )
  return parser


def resolve_device(device_arg):
  if device_arg:
    return torch.device(device_arg)
  return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_csv(
  base_dir:Path, 
  data_path:Path,
  data_config,
) -> tuple[list[Path], list[str]]:
  assert data_path.suffix == ".tsv", "Input data file must be a .tsv"
  
  with open(data_path) as f:
    reader = csv.reader(f, delimiter="\t")
    header = next(reader)
    metadata = list(reader)
  
  c2i = {col: idx for idx, col in enumerate(header)}
  assert len(set(c2i.keys()) & {"sub_directory_path", "seg_id", "img_type"}) == 3, "Input TSV must contain columns: 'sub_directory_path', 'seg_id', 'img_type'"
  
  image_paths, gt_paths = [], []
  for row in metadata:
    sub_dir = row[c2i["sub_directory_path"]]
    seg_id = row[c2i["seg_id"]]
    img_type = row[c2i["img_type"]]
    
    img_path = base_dir / sub_dir / 'images' / img_type / data_config.sequence.level / f"{seg_id}.png"
    gt_path = base_dir / sub_dir / 'abc' / img_type /  data_config.sequence.level / f"{seg_id}.eabc"
    
    image_paths.append(img_path)
    gt_paths.append(gt_path)
  
  return image_paths, gt_paths


def batched(lst, n):
  for i in range(0, len(lst), n):
    yield lst[i : i + n]


def main():
  parser = get_argument_parser()
  args = parser.parse_args()
  
  output_dir = Path(args.output_dir)
  eval_only = bool(args.eval_only)
  inject_time_signatures_flag = bool(args.inject_time_signatures)
  
  if not output_dir.exists():
    output_dir.mkdir(parents=True, exist_ok=True)
  
  data_config = args.data_path
  data_config = OmegaConf.load(data_config)
  
  base_dir = Path(data_config.data_dir)
  data_path = Path.cwd() / 'metadata' / data_config.metadata_dirname / f"{args.data_split}-segments.tsv"
  print(data_path)
  
  image_paths, gt_paths = load_csv(base_dir, data_path, data_config)
  print(f"Loaded {len(image_paths)} sample(s) from {data_path.name}")
  
  pred_dir = output_dir / 'pred'
  pred_dir.mkdir(exist_ok=True)
  
  if not eval_only:
    raise NotImplementedError("generation mode is disabled; run with --eval-only 1")
    # device = resolve_device(args.device)
    # processor_path = args.processor_path or args.model_path

    # print(f"Loading model from {args.model_path}")
    # model = LegatoModel.from_pretrained(args.model_path)
    # processor = AutoProcessor.from_pretrained(processor_path)
    # tokenizer = AutoTokenizer.from_pretrained(processor_path)
    # generation_config = GenerationConfig(
    #   max_length=args.max_length,
    #   beam_size=1,
    #   repetition_penalty=1.1,
    # )
    
    # model = model.to(device)
    # model.eval()
    
    # indices = list(range(len(image_paths)))
    
    # pred_abcs: list[str] = []
    # for batch_idx in tqdm(list(batched(indices, args.batch_size)), desc="Predicting", dynamic_ncols=True):
    #   images = [Image.open(image_paths[i]).convert("RGB") for i in batch_idx]
    #   inputs = processor(images=images, truncation=True, return_tensors="pt")
    #   inputs = {k: v.to(device) for k, v in inputs.items()}
      
    #   with torch.inference_mode():
    #     outputs = model.generate(
    #       **inputs,
    #       generation_config=generation_config,
    #       use_model_defaults=False,
    #     )
      
    #   batch_tokens = outputs.tolist()
    #   batch_abc = processor.batch_decode(batch_tokens, skip_special_tokens=True)
    #   pred_abcs.extend(batch_abc)
    
  else:
    pred_abcs = [
      (output_dir / 'pred' / f"{gt_path.stem}.abc").read_text()
      for gt_path in gt_paths
    ]
  
  metadata_paths = [
    gt_path.parent.parent.parent.parent / 'metadata' /  gt_path.parent.parent.name / gt_path.parent.name / f"{gt_path.stem}.yaml"
    for gt_path in gt_paths
  ]
  
  pred_paths = []
  for idx, (gt_path, pred_abc, metadata_path) in enumerate(tqdm(
    list(zip(gt_paths, pred_abcs, metadata_paths)), 
    desc="Processing Predictions", 
    dynamic_ncols=True
  )):
    save_path = pred_dir / f"{gt_path.stem}.abc"
    if not save_path.exists():
      save_path.write_text(pred_abc)
    
    pred_with_time_path = save_path.with_stem(save_path.stem + "_with_time")
    if not pred_with_time_path.exists():
      pred_with_time = inject_time_signatures(
        'abc',
        pred_abc,
        data_config.sequence.level,
        metadata_path,
      )
      pred_with_time_path.write_text(pred_with_time)
    
    pred_paths.append(
      pred_with_time_path 
      if inject_time_signatures_flag 
      else save_path
    )
  
  copied_gt_dir = output_dir / 'gt'
  copied_gt_dir.mkdir(exist_ok=True)
  
  new_gt_paths = []
  for gt_path, metadata_path in tqdm(
    list(zip(gt_paths, metadata_paths)),
    desc="Processing Ground Truths",
    dynamic_ncols=True
  ):
    copied_gt_path = copied_gt_dir / f"{gt_path.stem}.abc"
    copied_gt_path.write_text(eabc_to_abc(gt_path.read_text()))
    # if not copied_gt_path.exists():
    # copied_gt_path.write_text(gt_path.read_text())
    
    gt_with_time_path = copied_gt_path.with_stem(copied_gt_path.stem + "_with_time")
    if not gt_with_time_path.exists():
      gt_with_time = inject_time_signatures(
        'abc',
        copied_gt_path.read_text(),
        data_config.sequence.level,
        metadata_path,
      )
      gt_with_time_path.write_text(gt_with_time)
    
    new_gt_paths.append(
      gt_with_time_path
      if inject_time_signatures_flag
      else copied_gt_path
    )
  
  gt_paths = new_gt_paths
  
  omr_ned_metrics:SimpleNamespace = calc_omr_ned(
    image_paths=image_paths,
    max_length=args.max_length,
    prediction_paths=pred_paths,
    ground_truth_paths=gt_paths,
    output_file_path=output_dir / 'omr_ned_metrics.tsv',
    multi_process=True,
    max_workers=args.max_eval_worker,
    detail=DetailLevel.Default&~DetailLevel.Directions&~DetailLevel.Lyrics
  )
  
  if data_config.sequence.level == 'partwise':
    omr_ned_metrics = sum_partwise_omr_ned(
      omr_ned_metrics=omr_ned_metrics, 
      config=None,
      seq_type='abc',
      seq_variant='abcbpe',
    )
  
  print(f"Evaluation results: {args.data_split}")
  print(f"OMR-NED Macro Avg: {omr_ned_metrics.macro_average_omr_ned:.4f}")
  print(f"OMR-NED Micro Avg: {omr_ned_metrics.micro_average_omr_ned:.4f}")
  print(f"Total Successful Samples: {omr_ned_metrics.total_num_success}")
  print(f"Detailed results saved to: {omr_ned_metrics.output_file_path}")
  
  log_path = output_dir / 'omr_ned_summary.txt'
  with open(log_path, 'w') as log_file:
    print(f"Evaluation results: {args.data_split}", file=log_file)
    print(f"OMR-NED Macro Avg: {omr_ned_metrics.macro_average_omr_ned:.4f}", file=log_file)
    print(f"OMR-NED Micro Avg: {omr_ned_metrics.micro_average_omr_ned:.4f}", file=log_file)
    print(f"Total Successful Samples: {omr_ned_metrics.total_num_success}", file=log_file)
    print(f"Detailed results saved to: {omr_ned_metrics.output_file_path}", file=log_file)
  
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
  
  aggregate_omr_ned(
    omr_ned_metrics.output_file_path,
    output_dir / 'omr_ned_summary.tsv',
    columns=table_columns[3:]
  )


if __name__ == "__main__":
  main()
