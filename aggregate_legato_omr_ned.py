import csv
import re
from pathlib import Path

ROOT = Path('./wandb/eval_legato')
OUT = Path('./legato_omr_ned_summary.tsv')

csv_columns_meta = ['dataset', 'fold', 'level', 'testset']
csv_columns = [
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

pat = re.compile(r'^(?P<dataset>ossq_v[\d.]+_\d+)_fold(?P<fold>\d+)(?P<suffix>.*)$')

rows = []
for summary in sorted(ROOT.glob('*/test_*/omr_ned_summary.tsv')):
  exp_dir = summary.parent.parent.name
  testset = summary.parent.name.removeprefix('test_')

  m = pat.match(exp_dir)
  if not m:
    print(f'skip (unrecognized dir): {exp_dir}')
    continue
  dataset = m['dataset']
  fold = m['fold']
  if fold == '4':
    print(f'skip fold 4: {exp_dir}')
    continue
  
  suffix = m['suffix']
  if suffix == '':
    level = 'systemwise'
  elif suffix == '_partwise':
    level = 'partwise'
  else:
    print(f'skip (unknown suffix {suffix!r}): {exp_dir}')
    continue

  with summary.open() as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)
    header2idx = {c: i for i, c in enumerate(header)}
    data = next(reader)

  row = [dataset, fold, level, testset]
  row += [data[header2idx[c]] for c in csv_columns]
  rows.append(row)

rows.sort(key=lambda r: (r[0], int(r[1]), r[2], r[3]))

with OUT.open('w', newline='') as f:
  writer = csv.writer(f, delimiter='\t')
  writer.writerow(csv_columns_meta + csv_columns)
  writer.writerows(rows)

print(f'wrote {len(rows)} rows to {OUT}')
