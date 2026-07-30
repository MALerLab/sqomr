#!/usr/bin/env python3
"""Transform a wandb CSV export into exp_list.tsv format."""

import argparse
import csv
import re
import sys
from pathlib import Path

re_evaled_runs = {
  "se4hdjwf",
  "tmypeizk",
  "ojdi2alr",
  "xd05orfn",
  "xrc0temf",
}

re_evaled_runs_gpu = {
  "se4hdjwf": 'A5000',
  "tmypeizk": 'A5000',
  "ojdi2alr": 'A5000',
  "xd05orfn": 'A5000',
  "xrc0temf": 'A5000',
}

OUTPUT_COLUMNS = [
  "state",
  "ID",
  "dataset",
  "fold",
  "model",
  "encoding",
  "seg_level",
  "max_len",
  "note",
  "GPU Type",
]

def extract_fold(metadata_dirname: str, model: str) -> str:
  if model and "-" in model:
    return "ablation"
  match = re.search(r"_fold(\d+)", metadata_dirname or "")
  if match:
    return match.group(1)
  return "0"


def transform_row(row: dict) -> dict:
  model = (row.get("nn_params.model_type") or "").strip()
  new_row = {
    "state": (row.get("State") or "").strip(),
    "ID": (row.get("ID") or "").strip(),
    "dataset": (row.get("data.alias") or "").strip(),
    "fold": extract_fold(row.get("data.metadata_dirname") or "", model),
    "model": model,
    "encoding": (row.get("data.sequence.variant") or "").strip(),
    "seg_level": (row.get("data.sequence.level") or "").strip(),
    "max_len": (row.get("train_params.max_sequence_length") or "").strip(),
    "note": (row.get("Notes") or "").strip(),
    "GPU Type": (row.get("GPU Type") or "").strip(),
  }
  
  if new_row["ID"] in re_evaled_runs:
    new_row["GPU Type"] = re_evaled_runs_gpu.get(new_row["ID"], new_row["GPU Type"])
  
  return new_row


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("input", type=Path, help="wandb export CSV")
  parser.add_argument("output", type=Path, help="exp_list.tsv destination")
  args = parser.parse_args()

  with args.input.open(newline="") as f_in:
    reader = csv.DictReader(f_in)
    rows = [transform_row(row) for row in reader]

  with args.output.open("w", newline="") as f_out:
    writer = csv.DictWriter(f_out, fieldnames=OUTPUT_COLUMNS, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)

  print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
