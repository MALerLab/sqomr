import math
import operator
from pathlib import Path
import shutil
from collections import defaultdict, Counter
from types import SimpleNamespace

import csv
import pandas as pd

import numpy as np
import cv2

from omegaconf import OmegaConf, DictConfig

from modules.lmxe.lmxe import delinearize_lmxe
from modules.lmxe.lmxe.LMXEFile import LMXEFile, LMXEMetadata, merge_partwise_lmxes


class Config_Related:
  pass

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


def load_config(wandb_dir):
  config = OmegaConf.load(wandb_dir / 'files'/ "config.yaml")
  config = wandb_style_config_to_omega_config(config)

  return config



class Utilities:
  pass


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


def get_data_id_from_image_path(*, image_path:Path, config:DictConfig) -> str:  
  sub_directory = str(image_path).replace(config.data.data_dir, '')
  composer_score = '/'.join(sub_directory.split('/')[2:4])
  
  seg_id = image_path.stem
  if config.data.sequence.level == 'partwise':
    seg_id = ':'.join(seg_id.split(':')[:-1])
  
  return f"{composer_score}/{seg_id}"


class Image_Related:
  pass


def search_letter_box_by_axis(img, nrange, axis, ratio, margin, default=None, compare_fn=operator.gt):
  line_size = img.shape[1-axis]
  nrange = list(nrange)
  
  for i in nrange:
    slice_tup = tuple( i if d == axis else slice(None) for d in range(2) )
    line = img[slice_tup]
    
    # default: (line.sum() / line_size) > ratio
    if compare_fn(line.sum() / line_size, ratio):
      return i + margin
  
  return default if default is not None else nrange[0]


def crop_white_space(img, margin=10, ratio=0.5, compare_fn=operator.gt):
  h, w = img.shape[:2]

  i_g = img.copy()
  _, ith = cv2.threshold(i_g, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
  
  inrm = 1 - (ith / 255)

  # scan through y axis until meet some non-black things
  yaxis = range(h)
  yst = search_letter_box_by_axis(inrm, yaxis, 0, ratio, -margin, compare_fn=compare_fn)
  yed = search_letter_box_by_axis(inrm, reversed(yaxis), 0, ratio, margin, compare_fn=compare_fn)
  yst = max(0, yst)
  yed = min(h, yed)
  
  # scan through x axis until meet some non-black things
  xaxis = range(w)
  xst = search_letter_box_by_axis(inrm, xaxis, 1, ratio, -margin, compare_fn=compare_fn)
  xed = search_letter_box_by_axis(inrm, reversed(xaxis), 1, ratio, margin, compare_fn=compare_fn)
  xst = max(0, xst)
  xed = min(w, xed)
  
  return img[yst:yed, xst:xed]


def make_background_white(img):
  # create mask of the transparent pixels
  trans_mask = img[:, :, 3] == 0
  img[trans_mask] = [255, 255, 255, 255] # Also set alpha to 255 (fully opaque) in these areas
  img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB) # convert to 3 channel RGB
  
  return img



class Symbolic_Processing_Related:
  pass


def count_measures(seq, is_krn:bool=False):
  if is_krn:
    return len([
      l
      for l in seq.split('\n')
      if set(l.split('\t')) == {'='}
    ]) - 1 # exclude last measure line
  else:
    return Counter(seq.split())['measure']


def sum_partwise_omr_ned(
  *,
  omr_ned_metrics, 
  config:DictConfig, 
  is_lmx:bool, 
  is_krn:bool,
):
  # copy existing omr_ned.tsv to omr_ned_pw.tsv
  output_file_path = omr_ned_metrics.output_file_path
  pw_output_file_path = Path(output_file_path).parent / f'omr_ned_pw.tsv'
  shutil.copy(output_file_path, pw_output_file_path)
  
  with open(output_file_path, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)
    rows = list(reader)
  
  rows_by_data_id = defaultdict(list)
  for row in rows:
    image_path = Path(row[1])
    data_id = image_path.stem # <img_type>:<...seg_id>:<part_idx>
    data_id = ':'.join(data_id.split(':')[:-1]) # remove part_idx for partwise merging
    rows_by_data_id[data_id].append(row)
  
  merged_rows = []
  for data_id, group in rows_by_data_id.items():
    row = []
    col_groups = list(zip(*group))
    
    # row[0]: success
    success = [ int(col) for col in col_groups[0] ]
    row.append( int(all(success)) )
    
    # row[1]: image path
    i_p = Path(col_groups[1][0])
    i_p = i_p.parent.parent / 'systemwise' / data_id.split(':')[0]
    i_p = i_p / (':'.join(data_id.split(':')[1:]) + '.png') # <seg_id>.png
    row.append( str(i_p) )
    
    # row[2]: gt path
    # row[3]: pred path
    for cols in col_groups[2:4]:
      if is_lmx:
        lmx_path = Path(cols[0])
        img_type = lmx_path.stem.split(':')[0]
        lmx_path = lmx_path.parent / (
          img_type + ':' + ':'.join(data_id.split(':')[:-1]) + '.lmxe' 
        )
        
        lmx_merged = merge_partwise_lmxes([
          Path(c).with_suffix('.lmxe') 
          for c in cols
        ])
        lmx_merged.write(lmx_path)
        
        musicxml = delinearize_lmxe(lmx_path)
        musicxml.write(lmx_path.with_suffix('.musicxml'))
        
        row.append( str(lmx_path) )
        
      
      elif is_krn:
        row.append( str(cols[0]) ) # just take the first one
    
    # row[4]: max seq len
    max_seq_len = int(col_groups[4][0])
    row.append( max_seq_len )
    
    # row[5]: placeholder for omr_ned
    row.append(0)
    
    # row[6:]: sum of numsyms, num_success per sym type
    for cols in col_groups[6:]:
      summed = sum( 
        int(c) 
        for c in cols 
        if c
      )
      row.append( summed )
    
    if row[0]:
      row[5] = (row[8] / (row[6] + row[7])) if (row[6] + row[7]) > 0 else 1.
    else:
      row[5] = None
    
    merged_rows.append(row)
  
  # save merged omr_ned.tsv
  with open(omr_ned_metrics.output_file_path, 'w', encoding='utf-8') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(header)
    writer.writerows(merged_rows)
  
  total_num_success = sum([
    1 
    for row in merged_rows 
    if row[0]
  ])
  total_numsyms = sum([ 
    row[6] + row[7] 
    for row in merged_rows 
    if row[0] 
  ])
  total_edit_distance = sum([
    row[8]
    for row in merged_rows
    if row[0]
  ])
  
  macro_average_omr_ned = sum([ row[5] for row in merged_rows if row[0] ]) / total_num_success if total_num_success else 1.
  micro_average_omr_ned = total_edit_distance / total_numsyms if total_numsyms else 1.
  
  omr_ned_metrics = SimpleNamespace(
    output_file_path=omr_ned_metrics.output_file_path,
    macro_average_omr_ned=macro_average_omr_ned,
    micro_average_omr_ned=micro_average_omr_ned,
    total_numsyms=total_numsyms,
    total_num_success=total_num_success
  )
  
  return omr_ned_metrics

