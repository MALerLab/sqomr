import time
from pathlib import Path
import shutil
from collections import defaultdict, Counter
from types import SimpleNamespace

import csv
import pandas as pd

from tqdm.auto import tqdm
from omegaconf import DictConfig

from modules.lmxe.lmxe import delinearize_lmxe
from modules.lmxe.lmxe.LMXEFile import LMXEFile, merge_partwise_lmxes
from modules.lmxe.lmxe.evaluation.omr_ned import calc_omr_ned

from modules.omrdp.omrdp.utils.symbolic import inject_time_signatures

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
):
  if isinstance(seq, Path):
    if encoding == 'lmxe':
      seq = LMXEFile.load(seq, include_metadata=False).to_single_line_str()
    else:
      seq = seq.read_text()
  
  if encoding == 'lmxe':
    return Counter(seq.split())['measure']
  
  elif encoding == 'krn':
    return len([
      l
      for l in seq.split('\n')
      if set(l.split('\t')) == {'='}
    ]) - 1 # exclude last measure line
  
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
  
  for data_idx, (gt, pred) in enumerate(tqdm(
    zip(gt_list, pred_list), 
    total=len(gt_list), 
    desc='Saving inference outputs'
  )):
    image_path, gt_path = dataset.get_data_path(data_idx)
    image_paths.append(image_path)
    
    img_type = image_path.parent.parent.stem # { synthetic, scanned }
    seg_id = gt_path.stem # <sqid>:<page_idx>:<system_idx>[:<part_idx>]
    
    if include_image_type_in_seg_id:
      seg_id = f"{img_type}:{seg_id}"
    seg_fname = f"{seg_id}.{encoding}"
    
    gt_num_measures = count_measures(gt, encoding=encoding)
    pred_num_measures = count_measures(pred, encoding=encoding)
    nomdiff = pred_num_measures - gt_num_measures
    
    nomdiff_list.append((
      seg_id, nomdiff
    ))
    
    gt_path = output_gt_dir / seg_fname
    gt_eval_path = gt_path
    if encoding == 'lmxe':
      gt_eval_path = gt_eval_path.with_suffix('.musicxml')
    else: # for krn and abc, use time-signature injected version
      gt_eval_path = gt_eval_path.with_name(f"{gt_path.stem}_with_time.{gt_path.suffix}") 
    gt_path = ( gt_path, gt_eval_path )
    gt_paths.append(gt_path)
    
    pred_path = output_pred_dir / seg_fname
    pred_eval_path = pred_path
    if encoding == 'lmxe':
      pred_eval_path = pred_eval_path.with_suffix('.musicxml')
    else: # for krn and abc, use time-signature injected version
      pred_eval_path = pred_eval_path.with_name(f"{pred_path.stem}_with_time.{pred_path.suffix}")
    pred_path = ( pred_path, pred_eval_path )
    pred_paths.append(pred_path)
    
    for (tok_path, eval_path), decoded in [ 
      (gt_path, gt), 
      (pred_path, pred) 
    ]:
      if encoding == 'lmxe':
        lmxe = LMXEFile.from_single_line_str(decoded)
        lmxe.write(tok_path)
        
        musicxml = delinearize_lmxe(lmxe, quiet=True)
        musicxml.write(eval_path)
      
      else:
        tok_path.write_text(decoded, encoding='utf-8')
        
        seg_metadata_path = dataset.get_metadata_path(data_idx)
        decoded_with_time = inject_time_signatures(
          encoding,
          decoded, 
          level,
          seg_metadata_path,
        )
        eval_path.write_text(decoded_with_time, encoding='utf-8')
  
  nomdiff_mean = (
    sum([nomdiff for _, nomdiff in nomdiff_list]) / len(nomdiff_list) 
    if nomdiff_list 
    else 0
  )
  
  omr_ned_metrics:SimpleNamespace = calc_omr_ned(
    image_paths=image_paths,
    max_length=config.data.sequence.max_length,
    prediction_paths=[eval_path for tok_path, eval_path in pred_paths],
    ground_truth_paths=[eval_path for tok_path, eval_path in gt_paths],
    output_file_path=output_dir / 'omr_ned_results.tsv',
    multi_process=True,
  )
  
  if level == 'partwise':
    omr_ned_metrics = sum_partwise_omr_ned(
      omr_ned_metrics=omr_ned_metrics, 
      config=config,
      seq_type=encoding,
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
        
        musicxml = delinearize_lmxe(sym_path, quiet=True)
        musicxml.write(sym_path.with_suffix('.musicxml'))
      
      elif seq_type == 'abc':
        abc_merged = merge_partwise_abcs(
          partwise_paths=[
            Path(c) 
            for c in cols
          ],
          output_path=sym_path
        )
    
    # row[4]: max seq len
    max_seq_len = int(col_groups[header2idx['max_seq_len']][0])
    row.append( max_seq_len )
    
    # row[5]: placeholder for omr_ned
    row.append(0)
    
    # row[6:]: sum of numsyms, num_success per sym type
    for cols in col_groups[header2idx['numsyms']:]:
      summed = sum( 
        int(c) 
        for c in cols 
        if c
      )
      row.append( summed )
    
    if row[header2idx['success']]:
      row[header2idx['omr_ned']] = (
        row[header2idx['edit_distance']] / (row[header2idx['numsyms']] + row[header2idx['num_success']])
      ) if (row[header2idx['numsyms']] + row[header2idx['num_success']]) > 0 else 1.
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
    row[header2idx['numsyms']] + row[header2idx['num_success']] 
    for row in merged_rows 
    if row[header2idx['success']]
  ])
  total_edit_distance = sum([
    row[header2idx['edit_distance']]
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


def merge_partwise_abcs(
  partwise_paths:list[Path|str],
  output_path:Path|str,
) -> Path:
  """Convert partwise ABC files into a single systemwise ABC file.

  Each partwise file has the structure:
  L:<unit>
  M:<meter>
  K:<key>
  V:1 <clef>
  V:1
    <notes line(s)>

  The systemwise output re-numbers voices (1..N) and adds a %%score header:
  %%score [ 1 2 ... N ]
  L:...
  M:...
  K:...
  V:1 <clef1>
  ...
  V:N <clefN>
  V:1
    <notes1>
  V:2
    <notes2>
  ...
  """
  partwise_paths = [
    Path(p) 
    for p in partwise_paths
  ]
  
  output_path = Path(output_path)
  
  if not output_path.suffix:
    output_path = output_path.with_suffix('.abc')

  header_lines = None  # get headers line (L:, M:, K:) from the first part
  voice_clefs = [] # clef strings e.g. ["treble", "treble", "alto", "bass"]
  voice_notes = [] # list of note line lists (notes can span multiple lines)

  for path in partwise_paths:
    content = path.read_text()
    lines = content.split('\n')
    # Drop trailing empty string produced by a final newline
    if lines and lines[-1] == '':
      lines = lines[:-1]
    
    part_headers = []
    part_clef = None
    notes_start = None

    for i, line in enumerate(lines):
      s = line.strip()
      if s.startswith(('L:', 'M:', 'K:')):
        part_headers.append(line)
      elif s.startswith('V:'):
        tokens = s[2:].split()  # tokens after "V:"
        if len(tokens) > 1:
          # Voice declaration with clef: "V:1 treble"
          part_clef = ' '.join(tokens[1:])
        else:
          # Voice notes marker: "V:1" — all remaining lines are notes
          notes_start = i + 1

    if header_lines is None:
      header_lines = part_headers

    voice_clefs.append(part_clef)
    voice_notes.append(
      lines[notes_start:] 
      if notes_start is not None 
      else []
    )

  n = len(partwise_paths)
  score_nums = ' '.join(
    str(i) 
    for i in range(1, n + 1)
  )

  output_lines = [f"%%score [ {score_nums} ]"]
  output_lines += header_lines
  
  for i, clef in enumerate(voice_clefs, start=1):
    output_lines.append(f"V:{i} {clef}")
  
  for i, notes_lines in enumerate(voice_notes, start=1):
    output_lines.append(f"V:{i}")
    output_lines += notes_lines

  output_path.write_text('\n'.join(output_lines) + '\n')

  return output_path