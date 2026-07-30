"""Rearrange omr_ned_summary_<ts>.tsv into the layout used by
`exp_results - ossq_summary.tsv`.

Layout produced:
  - 1 aggregate block: mean (std) of omr_ned across folds 0..3
  - 4 per-fold blocks (fold 0..3) showing raw omr_ned values

Each block lays out rows by (encoding, tokenization, model) and columns by
(level x testset) = systemwise/synth, systemwise/scanned, partwise/synth,
partwise/scanned.
"""

import argparse
import csv
import glob
import math
import os
from collections import defaultdict


ENCODING_MAP = {
  'lmxe':       ('lmxe', 'lmxe-m'),
  'plmxe':      ('lmxe', 'lmxe-p'),
  'bekrn':      ('krn',  'bekrn'),
  'ekrn':       ('krn',  'ekrn'),
  'abcbpe':     ('abc',  'BPE (4096)'),
  'abcbpe1024': ('abc',  'BPE (1024)'),
  'abcbpe512':  ('abc',  'BPE (512)'),
  'abcbpe256':  ('abc',  'BPE (256)'),
  'cabc':       ('abc',  'Char-ABC'),
}

MODEL_MAP = {'zeus': 'Zeus', 'smt': 'SMT'}

ROW_ORDER = [
  ('lmxe', 'lmxe-m'),
  ('lmxe', 'lmxe-p'),
  ('krn',  'bekrn'),
  ('krn',  'ekrn'),
  ('abc',  'BPE (4096)'),
  ('abc',  'BPE (1024)'),
  ('abc',  'BPE (512)'),
  ('abc',  'BPE (256)'),
  ('abc',  'Char-ABC'),
]

MODELS = ['Zeus', 'SMT']
LEVEL_TESTSET_COLS = [
  ('systemwise', 'synth'),
  ('systemwise', 'scanned'),
  ('partwise',   'synth'),
  ('partwise',   'scanned'),
]


def find_latest_summary(directory='.'):
  files = glob.glob(os.path.join(directory, 'omr_ned_summary_*.tsv'))
  files = [f for f in files if 'agg' not in os.path.basename(f)]
  if not files:
    raise FileNotFoundError('no omr_ned_summary_*.tsv files found')
  return max(files, key=os.path.getmtime)


def load_records(path):
  """Returns dict[(fold, model_disp, enc, tok, level, testset)] -> omr_ned."""
  out = {}
  with open(path, 'r') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
      fold = row['fold']
      try:
        fold = int(fold)
      except ValueError:
        continue
      model = MODEL_MAP.get(row['model'])
      if model is None:
        continue
      mapping = ENCODING_MAP.get(row['encoding'])
      if mapping is None:
        continue
      enc, tok = mapping
      level = row['level']
      testset = row['testset']
      try:
        omr_ned = float(row['omr_ned'])
      except (TypeError, ValueError):
        continue
      key = (fold, model, enc, tok, level, testset)
      out[key] = omr_ned
  return out


def fmt(v, decimals=4):
  if v is None or (isinstance(v, float) and math.isnan(v)):
    return ''
  return f'{v:.{decimals}f}'


def fmt_mean_std(values, decimals=4):
  vals = [v for v in values if v is not None and not math.isnan(v)]
  if not vals:
    return ''
  mean = sum(vals) / len(vals)
  if len(vals) > 1:
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    std = math.sqrt(var)
  else:
    std = 0.0
  return f'{fmt(mean, decimals)} ({fmt(std, decimals)})'


def block_rows(records, folds, header_label):
  """Build the rows for one block.

  - records: dict from load_records
  - folds: list of folds to include (single fold for per-fold; all for aggregate)
  - header_label: 'mean (std)' or 'fold N'
  """
  aggregate = len(folds) > 1

  rows = []
  rows.append(['', 'OSSQ v2.4.1', '', '', '', '', '', '', ''])
  rows.append(['', header_label,   '', '', '', '', '', '', ''])
  rows.append(['', 'encoding', 'tokenization', 'model', 'omr_ned ⬇', '', '', '', ''])
  rows.append(['', '', '', '', 'systemwise', '', 'partwise', '', ''])
  rows.append(['', '', '', '', 'synthetic', 'scanned', 'synthetic', 'scanned', ''])

  prev_enc = None
  prev_tok = None
  for enc, tok in ROW_ORDER:
    for model in MODELS:
      enc_cell = enc if enc != prev_enc else ''
      tok_cell = tok if (tok != prev_tok or enc != prev_enc) else ''
      cells = ['', enc_cell, tok_cell, model]
      for level, testset in LEVEL_TESTSET_COLS:
        vals = [records.get((f, model, enc, tok, level, testset)) for f in folds]
        if aggregate:
          cells.append(fmt_mean_std(vals))
        else:
          cells.append(fmt(vals[0]))
      cells.append('')
      rows.append(cells)
      prev_enc = enc
      prev_tok = tok
  rows.append([''] * 9)
  return rows


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('input', nargs='?', help='path to omr_ned_summary_*.tsv (default: most recent in cwd)')
  ap.add_argument('-o', '--output', help='output tsv path (default: <input>.rearranged.tsv)')
  args = ap.parse_args()

  in_path = args.input or find_latest_summary()
  out_path = args.output or in_path.replace('.tsv', '.rearranged.tsv')

  records = load_records(in_path)
  folds_present = sorted({k[0] for k in records.keys()})

  all_rows = []
  all_rows += block_rows(records, folds_present, 'mean (std)')
  for fold in folds_present:
    all_rows += block_rows(records, [fold], f'fold {fold}')

  with open(out_path, 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerows(all_rows)

  print(f'read:  {in_path}')
  print(f'wrote: {out_path}  ({len(records)} records, folds={folds_present})')


if __name__ == '__main__':
  main()
