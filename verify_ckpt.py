"""Verify checkpoints from old wandb runs load cleanly into current model code."""
import sys
import argparse
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from sqomr.utils.train import load_config
from sqomr.utils.inference import get_vocab, parse_checkpoint_arg, load_model


def check(wandb_dir_str: str):
  wandb_dir = Path(wandb_dir_str)
  print(f"\n=== {wandb_dir.name} ===")
  config = load_config(wandb_dir)

  print(f"encoder={config.nn_params.encoder_params.name} decoder={config.nn_params.decoder_params.name}")

  config.data.metadata_dirname = Path.cwd() / 'metadata' / config.data.metadata_dirname
  vocab = get_vocab(config)
  pt_path, iter_cnt = parse_checkpoint_arg(wandb_dir, 'best')
  print(f"checkpoint: {pt_path.name}")

  # Try strict load first
  from sqomr.utils.train import prepare_model
  model = prepare_model(config, vocab)
  ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
  sd = ckpt["model"]

  ckpt_keys = set(sd.keys())
  model_keys = set(model.state_dict().keys())

  missing = sorted(model_keys - ckpt_keys)
  unexpected = sorted(ckpt_keys - model_keys)
  print(f"missing={len(missing)} unexpected={len(unexpected)}")
  if missing:
    print("  missing[:5]:", missing[:5])
  if unexpected:
    print("  unexpected[:5]:", unexpected[:5])

  # Check shape mismatches even when keys match
  matched = ckpt_keys & model_keys
  shape_mismatch = []
  msd = model.state_dict()
  for k in matched:
    if sd[k].shape != msd[k].shape:
      shape_mismatch.append((k, tuple(sd[k].shape), tuple(msd[k].shape)))
  print(f"shape_mismatch={len(shape_mismatch)}")
  for k, s_ckpt, s_mdl in shape_mismatch[:10]:
    print(f"  {k}: ckpt={s_ckpt} model={s_mdl}")

  # Category summary of unexpected/missing keys
  from collections import Counter
  prefix = lambda k: '.'.join(k.split('.')[:2])
  print(f"unexpected prefixes: {Counter(prefix(k) for k in unexpected).most_common()}")
  print(f"missing prefixes: {Counter(prefix(k) for k in missing).most_common()}")

  try:
    model.load_state_dict(sd, strict=True)
    print("strict load OK")
  except Exception as e:
    print(f"strict load FAILED: {type(e).__name__}: {str(e)[:200]}")


def get_argument_parser():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--wandb-dir",
    required=True,
    nargs="+",
    type=str,
    help=(
      "wandb run directories to verify, e.g. "
      "/home/dongmin/userdata/dongmin/sqomr/wandb/run-20260414_151926-pn1cxgih "
      "/home/dongmin/userdata/dongmin/sqomr/wandb/run-20260415_142308-vvrik4c6"
    ),
  )
  return parser


if __name__ == "__main__":
  args = get_argument_parser().parse_args()
  for wandb_dir in args.wandb_dir:
    check(wandb_dir)
