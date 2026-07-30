import atexit
import shutil
import subprocess
from io import StringIO
from pathlib import Path, PurePosixPath
from operator import __add__
import tempfile

import csv
import json

from tqdm import tqdm

from sqomr.utils import get_ts
from sqomr.utils.eval import aggregate_omr_ned

from importlib import machinery
GPU_HOSTS = machinery.SourceFileLoader('env', './.env.py').load_module().GPU_HOSTS


_SSH_CONTROL_DIR = tempfile.mkdtemp(prefix='sqomr_ssh_cm_')
_SSH_CONTROL_OPTS = [
  '-o', 'ControlMaster=auto',
  '-o', f'ControlPath={_SSH_CONTROL_DIR}/cm-%C',
  '-o', 'ControlPersist=600',
]
_ssh_hosts_seen = set()


def _close_ssh_masters():
  for args in _ssh_hosts_seen:
    subprocess.run(
      ['ssh', *_SSH_CONTROL_OPTS, *args, '-O', 'exit'],
      capture_output=True,
    )
  shutil.rmtree(_SSH_CONTROL_DIR, ignore_errors=True)


atexit.register(_close_ssh_masters)


def ssh_run(ssh_args, remote_cmd):
  if ssh_args is None:
    return subprocess.run(
      ['bash', '-c', remote_cmd],
      capture_output=True, text=True,
    )
  _ssh_hosts_seen.add(tuple(ssh_args))
  return subprocess.run(
    ['ssh', *_SSH_CONTROL_OPTS, *ssh_args, remote_cmd],
    capture_output=True, text=True,
  )


with open('exp_list_250421_001.tsv', 'r') as f:
  reader = csv.reader(f, delimiter='\t')
  header = next(reader)
  exp_list = list(reader)

exp_list = [
  (state, *row)
  for state, *row in exp_list
  if state != 'running'
]


img_types = ['synth', 'scanned']

csv_columns_meta = [
  'wandb_id',
  'dataset',
  'fold',
  'testset',
  'model',
  'encoding',
  'level',
  'max_length',
]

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

# test_synth
total_rows = []
for _, wandb_id, dataset_alias, fold, model, encoding, level, max_length, notes, gpu_name in tqdm(exp_list):
  if gpu_name not in GPU_HOSTS:
    print(f"Error: unknown GPU {gpu_name!r} for wandb_id {wandb_id}")
    continue

  host_cfg = GPU_HOSTS[gpu_name]
  ssh_args = host_cfg['ssh_args']
  remote_wandb = PurePosixPath(host_cfg['wandb_dir'])

  for it in img_types:
    res = ssh_run(ssh_args, f"ls -d {remote_wandb}/run-*-{wandb_id} 2>/dev/null")
    exp_dirs = [ l.strip() for l in res.stdout.splitlines() if l.strip() ]

    if len(exp_dirs) != 1:
      print(f"Error: Found {len(exp_dirs)} directories for wandb_id {wandb_id} on {ssh_args}")
      continue

    exp_dir = PurePosixPath(exp_dirs[0])
    output_path = exp_dir / 'files' / 'eval_results' / f'best_test_{it}' / 'omr_ned_summary.tsv'

    res = ssh_run(ssh_args, f"test -f {output_path} && cat {output_path}")
    if res.returncode != 0 or not res.stdout.strip():
      # summary missing on remote — pull results.tsv and aggregate locally
      results_path = output_path.with_name('omr_ned_results.tsv')
      res = ssh_run(ssh_args, f"cat {results_path}")
      if res.returncode != 0:
        print(f"Error: Failed to retrieve summary nor results for wandb_id {wandb_id} on {ssh_args}")
        continue
      with tempfile.TemporaryDirectory() as tmp:
        local_results = Path(tmp) / 'omr_ned_results.tsv'
        local_summary = Path(tmp) / 'omr_ned_summary.tsv'
        local_results.write_text(res.stdout)
        aggregate_omr_ned(local_results, local_summary, csv_columns[2:])
        content = local_summary.read_text()
    else:
      content = res.stdout
    
    
    reader = csv.reader(StringIO(content), delimiter='\t')
    header = next(reader)
    header2idx = {
      col_name: idx
      for idx, col_name in enumerate(header)
    }
    omr_ned_summary = list(reader)[0]
    
    row = [ wandb_id, dataset_alias, fold, it, model, encoding, level, max_length ]
    row += [
      omr_ned_summary[header2idx[col_name]]
      for col_name in csv_columns
    ]
    
    total_rows.append(row)


header = csv_columns_meta + csv_columns

with open(f'omr_ned_summary_{get_ts()}.tsv', 'w', newline='') as f:
  writer = csv.writer(f, delimiter='\t')
  writer.writerow(header)
  writer.writerows(total_rows)
