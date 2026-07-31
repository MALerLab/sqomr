import time
from pathlib import Path
import shutil
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import csv
import pandas as pd

from tqdm.auto import tqdm
from omegaconf import DictConfig

from modules.lmxe.lmxe import delinearize_lmxe
from modules.lmxe.lmxe.LMXEFile import LMXEFile, merge_partwise_lmxes
from modules.lmxe.lmxe.evaluation.omr_ned import calc_omr_ned

from modules.omrdp.omrdp.utils.symbolic import inject_time_signatures
from modules.omrdp.omrdp.utils.symbolic.abc import merge_partwise_abcs

from sqomr.utils.inference import inference



def get_data_id_from_image_path(*, image_path:Path, config:DictConfig) -> str:
  sub_directory = str(image_path).replace(config.data.data_dir, '')
  composer_score = '/'.join(sub_directory.split('/')[2:4])
  
  seg_id = image_path.stem
  if config.data.sequence.level == 'partwise':
    seg_id = ':'.join(seg_id.split(':')[:-1])
  
  return f"{composer_score}/{seg_id}"


def remove_consecutive_duplicates(seq:list, get_item=None, with_index=False) -> list:
  if not seq:
    return seq

  deduped_indices = [0]
  deduped, seq = seq[:1], seq[1:]
  
  for i, d in enumerate(seq, start=1):
    last = deduped[-1]
    cur = d
    
    # extract sub-item for comparison
    if get_item:
      last = get_item(last)
      cur = get_item(cur)
    
    if cur != last:
      deduped.append(d)
      deduped_indices.append(i)
  
  if with_index:
    return list(zip(deduped_indices, deduped))
  else:
    return deduped


def count_measures(
  *,
  seq:Path|str, 
  encoding,
  level,
):
  if isinstance(seq, Path):
    if encoding == 'lmxe':
      seq = LMXEFile.load(seq, include_metadata=False).to_single_line_str()
    elif encoding == 'krn':
      if level == 'systemwise':
        seq = seq.read_text()
      elif level == 'partwise':
        seq = seq.parent.glob(f"{seq.stem}:*.krn")
        seq = [
          p.read_text()
          for p in seq
        ]
    else:
      seq = seq.read_text()
  
  if encoding == 'lmxe':
    return Counter(seq.split())['measure']
  
  elif encoding == 'krn':
    if level == 'systemwise':
      return len([
        l
        for l in seq.split('\n')
        if set(l.split('\t')) == {'='}
      ]) - 1 # exclude last measure line
    elif level == 'partwise':
      measure_counts = []
      for part in seq:
        m_cnt = len([
          l
          for l in part.split('\n')
          if set(l.split('\t')) == {'='}
        ]) - 1 # exclude last measure line
        measure_counts.append(m_cnt)
      return max(measure_counts) if len(measure_counts) > 0 else 0
  
  elif encoding == 'abc':
    lines = seq.split('\n')
    
    notes_start = []
    for i, line in enumerate(lines):
      s = line.strip()
      if s.startswith('V:'):
        tokens = s[2:].split()  # tokens after "V:"
        if len(tokens) > 1:
          continue # voice declaration
        else:
          notes_start.append(i)
    
    measure_counts = []
    for i in range(len(notes_start)):
      cur_line_idx = notes_start[i]
      
      next_line_idx = None
      if i+1 < len(notes_start):      
        next_line_idx = notes_start[i+1]
      
      music_lines = ' '.join(lines[cur_line_idx:next_line_idx])
      m_cnt = Counter(music_lines.split())['|']
      measure_counts.append(m_cnt)
    
    return max(measure_counts) if measure_counts else 0


def _save_inference_output_pair(
  *,
  data_idx,
  gt,
  pred,
  image_path,
  orig_gt_path,
  metadata_path,
  output_gt_dir,
  output_pred_dir,
  encoding,
  variant,
  level,
  include_image_type_in_seg_id,
):
  img_type = image_path.parent.parent.stem # { synthetic, scanned }
  seg_id = orig_gt_path.stem # <sqid>:<page_idx>:<system_idx>[:<part_idx>]

  if include_image_type_in_seg_id:
    seg_id = f"{img_type}:{seg_id}"
  seg_fname = f"{seg_id}.{encoding}"

  gt_num_measures = count_measures(
    seq=gt,
    encoding=encoding,
    level=level,
  )
  pred_num_measures = count_measures(
    seq=pred,
    encoding=encoding,
    level=level,
  )
  nomdiff = pred_num_measures - gt_num_measures

  gt_tok_path = output_gt_dir / seg_fname
  gt_eval_path = gt_tok_path
  if encoding == 'lmxe':
    gt_eval_path = gt_eval_path.with_suffix('.musicxml')
  else: # for krn and abc, use time-signature injected version
    gt_eval_path = gt_eval_path.with_name(f"{gt_tok_path.stem}_with_time{gt_tok_path.suffix}")
  gt_path = ( gt_tok_path, gt_eval_path )

  pred_tok_path = output_pred_dir / seg_fname
  pred_eval_path = pred_tok_path
  if encoding == 'lmxe':
    pred_eval_path = pred_eval_path.with_suffix('.musicxml')
  else: # for krn and abc, use time-signature injected version
    pred_eval_path = pred_eval_path.with_name(f"{pred_tok_path.stem}_with_time{pred_tok_path.suffix}")
  pred_path = ( pred_tok_path, pred_eval_path )

  for (tok_path, eval_path), decoded in [
    (gt_path, gt),
    (pred_path, pred)
  ]:
    if encoding == 'lmxe':
      lmxe = LMXEFile.from_single_line_str(decoded, variant=variant)
      lmxe.write(tok_path)

      if variant == 'plmxe':
        lmxe = lmxe.get_lmxe() # convert plmxe to lmxe for evaluation

      try:
        musicxml = delinearize_lmxe(lmxe, quiet=True)
      except Exception as e:
        print(f"Error occurred while delinearizing LMXE file: {e}")
        musicxml = None

      if musicxml:
        musicxml.write(eval_path)

    else:
      tok_path.write_text(decoded, encoding='utf-8')

      decoded_with_time = inject_time_signatures(
        encoding,
        decoded,
        level,
        metadata_path,
      )
      eval_path.write_text(decoded_with_time, encoding='utf-8')

  return data_idx, image_path, gt_path, pred_path, (seg_id, nomdiff)


def inference_and_calc_omr_ned(
  *,
  config, 
  model, 
  vocab, 
  dataset,
  loader, 
  device, 
  output_dir,
  include_image_type_in_seg_id=False,
):
  # run inference and save output for OMR-NED evaluation
  # output_file_path should be a .tsv file with columns: 
  # ['image_path', 'gt_path', 'pred_path', 'max_seq_len', 'omr_ned', 'numsyms', 'num_success', 'edit_distance']
  assert output_dir.exists(), f"Output directory {output_dir} does not exist"
  
  encoding = config.data.sequence.type # {lmxe, krn, abc}
  variant = config.data.sequence.variant
  level = config.data.sequence.level # {partwise, systemwise}
  
  gt_list, pred_list = inference(
    model=model,
    data_loader=loader,
    vocab=vocab,
    device=device,
  )
  
  output_gt_dir = output_dir / 'gt'
  output_gt_dir.mkdir(exist_ok=True)
  output_pred_dir = output_dir / 'pred'
  output_pred_dir.mkdir(exist_ok=True)
  
  image_paths = [] # list of image paths
  gt_paths = [] # list of (sym_fmt_path, eval_fmt_path)
  pred_paths = [] # list of (sym_fmt_path, eval_fmt_path)
  nomdiff_list = []
  
  # Pre-fetch dataset paths sequentially since `dataset` may hold non-picklable state
  prefetched = []
  for data_idx in range(len(gt_list)):
    image_path, orig_gt_path = dataset.get_data_path(data_idx)
    metadata_path = dataset.get_metadata_path(data_idx) if encoding != 'lmxe' else None
    prefetched.append((image_path, orig_gt_path, metadata_path))

  max_workers = config.eval_params.max_workers
  results = [None] * len(gt_list)

  with ProcessPoolExecutor(max_workers=max_workers) as executor:
    futures = [
      executor.submit(
        _save_inference_output_pair,
        data_idx=data_idx,
        gt=gt,
        pred=pred,
        image_path=image_path,
        orig_gt_path=orig_gt_path,
        metadata_path=metadata_path,
        output_gt_dir=output_gt_dir,
        output_pred_dir=output_pred_dir,
        encoding=encoding,
        variant=variant,
        level=level,
        include_image_type_in_seg_id=include_image_type_in_seg_id,
      )
      for data_idx, ((gt, pred), (image_path, orig_gt_path, metadata_path))
      in enumerate(zip(zip(gt_list, pred_list), prefetched))
    ]

    for fut in tqdm(
      as_completed(futures),
      total=len(futures),
      desc='Saving inference outputs',
      dynamic_ncols=True,
    ):
      data_idx, image_path, gt_path, pred_path, nomdiff_entry = fut.result()
      results[data_idx] = (image_path, gt_path, pred_path, nomdiff_entry)

  for image_path, gt_path, pred_path, nomdiff_entry in results:
    image_paths.append(image_path)
    gt_paths.append(gt_path)
    pred_paths.append(pred_path)
    nomdiff_list.append(nomdiff_entry)
  
  nomdiff_mean = (
    sum([nomdiff for _, nomdiff in nomdiff_list]) / len(nomdiff_list) 
    if nomdiff_list 
    else 0
  )
  
  omr_ned_metrics:SimpleNamespace = calc_omr_ned(
    image_paths=image_paths,
    max_length=config.train_params.max_sequence_length,
    prediction_paths=[eval_path for tok_path, eval_path in pred_paths],
    ground_truth_paths=[eval_path for tok_path, eval_path in gt_paths],
    output_file_path=output_dir / 'omr_ned_results.tsv',
    multi_process=True,
    max_workers=config.eval_params.max_workers,
  )
  
  if level == 'partwise':
    omr_ned_metrics = sum_partwise_omr_ned(
      omr_ned_metrics=omr_ned_metrics, 
      config=config,
      seq_type=encoding,
      seq_variant=variant,
    )
  
    # re-calc nomdiff_mean
    nomdiff_groups = defaultdict(list)
    for seg_id, nomdiff in nomdiff_list:
      seg_id = ':'.join(seg_id.split(':')[:-1]) # remove part_idx
      nomdiff_groups[seg_id].append(nomdiff)
    
    nomdiff_groups = list(nomdiff_groups.values())
    
    nomdiff_sum = 0
    for counts in nomdiff_groups:
      nomdiff_sum += max(counts)
    
    nomdiff_mean = nomdiff_sum / len(nomdiff_groups)
  
  return omr_ned_metrics, nomdiff_mean


def sum_partwise_omr_ned(
  *,
  omr_ned_metrics, 
  config:DictConfig, 
  seq_type:str,
  seq_variant:str,
):
  # copy existing omr_ned.tsv to omr_ned_pw.tsv
  output_file_path = omr_ned_metrics.output_file_path
  pw_output_file_path = Path(output_file_path).parent / f'omr_ned_pw.tsv'
  shutil.copy(output_file_path, pw_output_file_path)
  
  with open(output_file_path, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)
    rows = list(reader)
  
  header2idx = {
    h:i
    for i, h in enumerate(header)
  }
  
  rows_by_data_id = defaultdict(list)
  for row in rows:
    image_path = Path(row[header2idx['image_path']])
    img_type = image_path.parent.parent.stem # 'synthetic' or 'scanned'
    seg_id = image_path.stem # <...seg_id>:<part_id>
    seg_id = ':'.join(seg_id.split(':')[:-1]) # <seg_id>
    data_id = f"{img_type}:{seg_id}"
    rows_by_data_id[data_id].append(row)
  
  merged_rows = []
  for data_id, group in rows_by_data_id.items():
    img_type, *seg_id = data_id.split(':')
    seg_id = ':'.join(seg_id)
    
    row = []
    col_groups = list(zip(*group))
    
    # row[0]: success
    success = [ int(col) for col in col_groups[header2idx['success']] ]
    row.append( int(all(success)) )
    
    # row[1]: image path
    i_p = Path(col_groups[header2idx['image_path']][0])
    i_p = i_p.parent.parent / 'systemwise' / f"{seg_id}.png"
    row.append( str(i_p) )
    
    # row[2]: gt path
    # row[3]: pred path
    # merge partwise gt/pred into systemwise gt/pred
    for cols in col_groups[header2idx['gt_path']:header2idx['pred_path']+1]:
      sym_path = Path(cols[0])
      sym_path = sym_path.parent / f"{img_type}:{seg_id}.{seq_type}"
      row.append( str(sym_path) )
      
      if seq_type == 'lmxe':
        lmx_merged = merge_partwise_lmxes([
          Path(c).with_suffix('.lmxe') 
          for c in cols
        ])
        lmx_merged.write(sym_path)
        
        if seq_variant == 'plmxe':
          lmx_merged = lmx_merged.get_lmxe() # convert plmxe to lmxe for evaluation
        
        try:
          musicxml = delinearize_lmxe(sym_path, quiet=True)
        except Exception as e:
          print(f"Error occurred while delinearizing {sym_path}: {e}")
          musicxml = None
        
        if musicxml:
          musicxml.write(sym_path.with_suffix('.musicxml'))
      
      elif seq_type == 'abc':
        abc_merged_path = merge_partwise_abcs(
          partwise_paths=[
            Path(c) 
            for c in cols
          ],
          output_path=sym_path
        )
    
    # row[4]: max seq len
    max_seq_len = int(col_groups[header2idx['max_length']][0])
    row.append( max_seq_len )
    
    # row[5]: placeholder for omr_ned
    row.append(0)
    
    # row[6:]: sum of numsyms, num_success per sym type
    for cols in col_groups[header2idx['gt_numsyms']:]:
      summed = sum( 
        int(c) 
        for c in cols 
        if c
      )
      row.append( summed )
    
    if row[header2idx['success']]:
      row[header2idx['omr_ned']] = (
        row[header2idx['omr_edit_distance']] / (row[header2idx['gt_numsyms']] + row[header2idx['pred_numsyms']])
      ) if (row[header2idx['gt_numsyms']] + row[header2idx['pred_numsyms']]) > 0 else 1.
    else:
      row[header2idx['omr_ned']] = None
    
    merged_rows.append(row)
  
  # save merged omr_ned.tsv
  with open(omr_ned_metrics.output_file_path, 'w', encoding='utf-8') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(header)
    writer.writerows(merged_rows)
  
  total_num_success = sum([
    1 
    for row in merged_rows 
    if row[header2idx['success']]
  ])
  total_numsyms = sum([ 
    row[header2idx['gt_numsyms']] + row[header2idx['pred_numsyms']] 
    for row in merged_rows 
    if row[header2idx['success']]
  ])
  total_edit_distance = sum([
    row[header2idx['omr_edit_distance']]
    for row in merged_rows
    if row[header2idx['success']]
  ])
  
  macro_average_omr_ned = sum([ 
    row[header2idx['omr_ned']] 
    for row in merged_rows 
    if row[header2idx['success']] 
  ])
  macro_average_omr_ned = macro_average_omr_ned / total_num_success if total_num_success else 1.
  micro_average_omr_ned = total_edit_distance / total_numsyms if total_numsyms else 1.
  
  omr_ned_metrics = SimpleNamespace(
    output_file_path=omr_ned_metrics.output_file_path,
    macro_average_omr_ned=macro_average_omr_ned,
    micro_average_omr_ned=micro_average_omr_ned,
    total_numsyms=total_numsyms,
    total_num_success=total_num_success
  )
  
  return omr_ned_metrics


def aggregate_omr_ned(
  csv_path:Path|str, 
  output_path:Path|str, 
  columns:list[str],
) -> Path:
  df = pd.read_csv(csv_path, delimiter='\t')
  sample_count = df.shape[0]
  
  df = df[ df['success'] == 1 ]
  df = df [ columns ]
  
  sample_count_success = df.shape[0]
  
  success_rate = sample_count_success / sample_count if sample_count > 0 else 0.0
  
  gt_num_syms = df['gt_numsyms'].sum()
  pred_num_syms = df['pred_numsyms'].sum()
  
  omr_ed = df['omr_edit_distance'].sum()
  
  omr_ned = omr_ed / (gt_num_syms + pred_num_syms) if (gt_num_syms + pred_num_syms) > 0 else 0.0
  
  categorical_omr_ned = []
  for rn in columns[3:]: # skip gt_numsyms, pred_numsyms, omr_edit_distance
    error_count = df[rn].sum()
    ned = error_count / (gt_num_syms + pred_num_syms) if (gt_num_syms + pred_num_syms) > 0 else 0.0
    categorical_omr_ned.append( ned )
  
  summary = pd.DataFrame(
    [ [ success_rate, omr_ned, gt_num_syms, pred_num_syms, omr_ed, ] + categorical_omr_ned ],
    columns=['success_rate', 'omr_ned', *columns]
  )
  
  summary.to_csv(output_path, index=False, sep='\t')
  
  return output_path