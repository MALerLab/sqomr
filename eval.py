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

from sqomr import data_utils
from sqomr.train_utils import (
  remove_consecutive_duplicates, 
  get_data_id_from_image_path,
  count_measures, 
  sum_partwise_omr_ned,
)

from inference import (
  set_device, 
  load_config, 
  parse_checkpoint_arg, 
  prepare_model, 
  get_vocab, 
  generate_data_loader, 
  inference
)


partition = lambda lst, n: [ lst[i:i + n] for i in range(0, len(lst), n) ]


def get_dataset(config, split='test'):
  data_config = config.data
  max_sequence_length = config.train_params.max_sequence_length

  return getattr(data_utils, data_config.dataset)(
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
    "--beam-size",
    required=False,
    type=int,
    default=1,
    help="beam size for beam search decoding (default: 1, greedy decoding)",
  )
  parser.add_argument(
    "--tedn",
    required=False,
    action=argparse.BooleanOptionalAction,
    help="calculate TEDn metric",
  )
  
  return parser


def eval_omr_ned(args, device):
  wandb_dir = Path(args.experiment)
  config = load_config(wandb_dir)
  
  if config.nn_params.decoder_params.name == 'ZeusDecoder':
    config.train_params.max_length = args.max_length
  
  if args.beam_size > 1:
    config.train_params.batch_size = 1  # beam search only supports batch size 1 for now
  
  pt_path, iter_cnt = parse_checkpoint_arg(wandb_dir, args.checkpoint)
  
  # create output directory if not exists
  output_dir = wandb_dir / 'files' / 'eval_results'
  output_dir.mkdir(parents=False, exist_ok=True)
  
  inference_output_dir = output_dir / f'inference_iter{iter_cnt}_{args.data_split}_{args.beam_size}'
  inference_output_dir.mkdir(parents=False, exist_ok=True)
  
  inference_output_gt_dir = inference_output_dir / 'gt'
  inference_output_gt_dir.mkdir(exist_ok=True)
  inference_output_pred_dir = inference_output_dir / 'pred'
  inference_output_pred_dir.mkdir(exist_ok=True)
  
  # if inference output already exists, load it
  if (inference_output_dir / 'metrics.tsv').exists():
    print(f"Already evaluated {args.data_split} dataset with iter{iter_cnt} model")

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
      df, inference_output_dir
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
    model = prepare_model(config, vocab, pt_path)
    if isinstance(iter_cnt, str):
      print(f"Loaded {iter_cnt} model checkpoint")
    else:
      print(f"Loaded model checkpoint from iteration {iter_cnt}")
    
    model.eval()
    model.to(device)
    
    gt_list, pred_list = inference(config, model, data_loader, vocab, device, beam_size=args.beam_size)
    
    # is seq partwise? what seq type?
    encoding = config.data.sequence.type # {lmxe, krn, abc}
    level = config.data.sequence.level # {partwise, systemwise}
    
    is_krn = encoding == 'krn'
    is_lmx = encoding == 'lmxe'
    
    image_paths = []
    gt_paths = []
    pred_paths = []
    nomdiff_list = []
    for i, (gt, pred) in enumerate(zip(gt_list, pred_list)): 
      image_path, sym_path = dataset.get_data_path(i)
      image_paths.append(image_path)
      
      data_type = image_path.parent.parent.stem # { synthetic, scanned }
      seg_fname = ':'.join([data_type, sym_path.name])
      if is_krn:
        seg_fname = ':'.join([data_type, sym_path.stem+'.krn'])
      
      gt_num_measures = count_measures(gt, is_krn=is_krn)
      pred_num_measures = count_measures(pred, is_krn=is_krn)
      nomdiff = pred_num_measures - gt_num_measures
      
      nomdiff_list.append(abs(nomdiff))
      
      # convert single-line to multi-line LMXE
      if is_lmx:
        gt = single_line_to_multi_line_lmxe(gt)
        pred = single_line_to_multi_line_lmxe(pred)
      
      
      # save gt, pred
      gt_path = inference_output_gt_dir / seg_fname
      gt_eval_path = gt_path.with_suffix('.musicxml')
      if is_krn:
        gt_eval_path = gt_path
      gt_path = ( gt_path, gt_eval_path )
      gt_paths.append(gt_path)
      
      pred_path = inference_output_pred_dir / seg_fname
      pred_eval_path = pred_path.with_suffix('.musicxml')
      if is_krn:
        pred_eval_path = pred_path  
      pred_path = ( pred_path, pred_eval_path )
      pred_paths.append(pred_path)
      
      for (tok_fmt_path, eval_fmt_path), decoded in [ 
        (gt_path, gt), 
        (pred_path, pred) 
      ]:
        if is_lmx:
          measures = decoded.split('\n')
          lmxe = LMXEFile(measures=measures)
          lmxe.write(tok_fmt_path)
          
          musicxml = delinearize_lmxe(lmxe)
          musicxml.write(eval_fmt_path)
        
        else:
          with open(tok_fmt_path, 'w', encoding='utf-8') as f:
            f.write(decoded)

    # calc OMR-NED, NoMDiff
    nomdiff_mean = sum(nomdiff_list) / len(nomdiff_list)
    
    metrics = calc_omr_ned(
      image_paths=image_paths,
      max_length=config.train_params.max_sequence_length,
      prediction_paths=[ eval_path for _, eval_path in pred_paths ],
      ground_truth_paths=[ eval_path for _, eval_path in gt_paths ],
      output_file_path=inference_output_dir / 'omr_ned.tsv',
    )
    
    # re-calc OMR-NED, NoMDiff system-wise
    if level == 'partwise':
      metrics = sum_partwise_omr_ned(
        omr_ned_metrics=metrics, 
        config=config,
        is_lmx=is_lmx,
        is_krn=is_krn,
      )
      
      # re-calc nomdiff_mean
      nomdiff_groups = defaultdict(list)
      for img_path, nomidff in zip(image_paths, nomdiff_list):
        data_id = get_data_id_from_image_path(
          image_path=Path(img_path),
          config=config,
        )
        nomdiff_groups[data_id].append(nomidff)
      
      nomdiff_groups = list(nomdiff_groups.values())
      
      nomdiff_sum = 0
      for counts in nomdiff_groups:
        nomdiff_sum += max(counts)
      
      nomdiff_mean = nomdiff_sum / len(nomdiff_groups)
    
    df = pd.read_csv(metrics.output_file_path, delimiter='\t') 
    
    return metrics, df, inference_output_dir


def calc_ser(args, GT_list, pred_list, img_paths, lmx_paths, iter_cnt, log_path):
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


def eval_result(args, GT_list, pred_list, img_paths, lmx_paths, xml_paths, iter_cnt, output_dir):
  # Evaluation
  print(f"Evaluating {args.data_split} dataset with iter{iter_cnt} model")
  log_path = output_dir / f'log_iter{iter_cnt}_{args.data_split}_{args.beam_size}.txt'
  
  calc_ser(args, GT_list, pred_list, img_paths, lmx_paths, iter_cnt, log_path)

  # if not calculate TEDn, exit
  if not args.tedn:
    sys.exit(0)
  
  # eval: calc TEDn

  # load musicxml files
  xml_paths = [ Path(p) for p in xml_paths ]
  assert all([ p.exists() for p in xml_paths ]), f"Missing some musicxml files in {args.data_split} split"

  xml_list = []
  for xml_path in xml_paths:
    with open(xml_path, 'r') as f:
      xml_list.append(f.read())
  
  msg_template = "TEDn-{} {} Avg: {:.3f}%"
  
  # calc TEDn-full
  print("Calculating TEDn-full...")

  def TEDn_full_metric(data):
    GT, pred = data
    return TEDn_lmx_xml(pred, GT, flavor='full')

  full_tedn_total = []
  full_total_gold_cost, full_total_edit_cost = [], []
  full_total_time = []
  with multiprocessing.Pool(16) as pool:
    for result in pool.imap_unordered(TEDn_full_metric, sorted(zip(xml_list, pred_list[0]), key=lambda x: len(x[1]), reverse=True)):
      full_total_gold_cost.append(result.gold_cost)
      full_total_edit_cost.append(result.edit_cost)
      full_total_time.append(result.evaluation_time_seconds)
      full_tedn_total.append((result.gold_cost, result.edit_cost, result.evaluation_time_seconds))
  
  full_micro_avg = 100 * sum(full_total_edit_cost) / sum(full_total_gold_cost)
  full_macro_avg = 100 * sum([ e/g for e, g in zip(full_total_edit_cost, full_total_gold_cost)]) / len(full_total_gold_cost)
  full_time = sum(full_total_time)

  print(f"TEDn full DONE in {full_time:.3f}s")
  full_micro_avg_msg = msg_template.format('full', 'Micro', full_micro_avg)
  full_macro_avg_msg = msg_template.format('full', 'Macro', full_macro_avg)

  print(full_micro_avg_msg)
  print(full_macro_avg_msg)

  with open(log_path, 'a') as log_file:
    print(full_micro_avg_msg, file=log_file)
    print(full_macro_avg_msg, file=log_file)

  with open(output_dir / f'tedn_full_iter{iter_cnt}_{args.data_split}.csv', 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['Gold Cost', 'Edit Cost', 'Time'])
    writer.writerows(full_tedn_total)

  # calc TEDn-lmx
  print("Calculating TEDn-lmx...")

  calc_TEDn_lmx_metric = lambda data: TEDn_lmx_xml(data[1], data[0], flavor='lmx')

  lmx_tedn_total = []
  lmx_total_gold_cost, lmx_total_edit_cost = [], [] 
  lmx_total_time = []
  with multiprocessing.Pool(16) as pool:
    for result in pool.imap_unordered(calc_TEDn_lmx_metric, sorted(zip(xml_list, pred_list[0]), key=lambda x: len(x[1]), reverse=True)):
      lmx_total_gold_cost.append(result.gold_cost)
      lmx_total_edit_cost.append(result.edit_cost)
      lmx_total_time.append(result.evaluation_time_seconds)
      lmx_tedn_total.append((result.gold_cost, result.edit_cost, result.evaluation_time_seconds))

  lmx_micro_avg = 100 * sum(lmx_total_edit_cost) / sum(lmx_total_gold_cost)
  lmx_macro_avg = 100 * sum([ e/g for e, g in zip(lmx_total_edit_cost, lmx_total_gold_cost)]) / len(lmx_total_gold_cost)
  lmx_time = sum(lmx_total_time)

  print(f"TEDn lmx DONE in {lmx_time:.3f}s")
  lmx_micro_avg_msg = msg_template.format('lmx', 'Micro', lmx_micro_avg)
  lmx_macro_avg_msg = msg_template.format('lmx', 'Macro', lmx_macro_avg)

  print(lmx_micro_avg_msg)
  print(lmx_macro_avg_msg)
  with open(log_path, 'a') as log_file:
    print(lmx_micro_avg_msg, file=log_file)
    print(lmx_macro_avg_msg, file=log_file)
  
  with open(output_dir / f'tedn_lmx_iter{iter_cnt}_{args.data_split}.csv', 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['Gold Cost', 'Edit Cost', 'Time'])
    writer.writerows(lmx_tedn_total)


def main():
  device = set_device()
  
  parser = get_argument_parser()
  args = parser.parse_args()
  
  omr_ned_metrics, df, inference_output_dir = eval_omr_ned(args, device)
  
  log_path = inference_output_dir / f'omr_ned_summary.txt'
  with open(log_path, 'w') as log_file:
    print(f"Evaluation results: {args.data_split}", file=log_file)
    print(f"OMR-NED Macro Avg: {omr_ned_metrics.macro_average_omr_ned:.4f}", file=log_file)
    print(f"OMR-NED Micro Avg: {omr_ned_metrics.micro_average_omr_ned:.4f}", file=log_file)
    print(f"Total Successful Samples: {omr_ned_metrics.total_num_success}", file=log_file)
    print(f"Detailed results saved to: {omr_ned_metrics.output_file_path}", file=log_file)


if __name__ == '__main__':
  main()