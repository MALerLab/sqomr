"""Run current code on a small subset and compare predictions with old wandb run's saved preds.

For each run we:
 - load checkpoint with a compat shim (rename SMT keys; pad Zeus vocab by one slot for <unk>)
 - run inference on N samples via the normal pipeline
 - compare decoded kern strings against the stored pred/*.krn files produced at train time
"""
import sys
import csv
import argparse
from pathlib import Path
from collections import OrderedDict

import torch

sys.path.insert(0, str(Path(__file__).parent))

from sqomr import datasets
from sqomr.utils.train import load_config, prepare_model
from sqomr.utils.inference import get_vocab, parse_checkpoint_arg, generate_data_loader, set_device


N_SAMPLES = 5


def remap_smt_keys(sd):
  """Old SMT checkpoints stored ConvNext/pos_enc_2D under decoder.*;
  current code puts them under encoder.*. Rename prefixes."""
  new_sd = OrderedDict()
  for k, v in sd.items():
    if k.startswith("decoder.encoder."):
      k = "encoder.encoder." + k[len("decoder.encoder."):]
    elif k.startswith("decoder.pos_enc_2D."):
      k = "encoder.pos_enc_2D." + k[len("decoder.pos_enc_2D."):]
    new_sd[k] = v
  return new_sd


def pad_vocab_rows(sd, model_sd, keys):
  """Zero-pad specified embedding/linear rows in ckpt to match current model size."""
  for k in keys:
    if k not in sd:
      continue
    target_shape = model_sd[k].shape
    current = sd[k]
    if current.shape == target_shape:
      continue
    pad = torch.zeros(target_shape, dtype=current.dtype)
    pad[: current.shape[0]] = current
    sd[k] = pad
  return sd


def load_with_compat(model, sd):
  model_sd = model.state_dict()
  sd = remap_smt_keys(sd)
  sd = pad_vocab_rows(
    sd, model_sd,
    keys=["decoder.embedding.weight", "decoder.fc.weight", "decoder.fc.bias"],
  )
  missing, unexpected = model.load_state_dict(sd, strict=False)
  print(f"  load: missing={len(missing)} unexpected={len(unexpected)}")
  if missing:
    print(f"    missing[:3]: {list(missing)[:3]}")
  if unexpected:
    print(f"    unexpected[:3]: {list(unexpected)[:3]}")
  return model


def build_test_subset(config, n_samples=5, split="test_scanned"):
  """Build eval's test split dataset, then slice to first N samples."""
  data_config = config.data
  ds_full = getattr(datasets, data_config.dataset)(
    data_dir=data_config.data_dir,
    metadata_dirname=config.data.metadata_dirname,
    image_height=data_config.image.height,
    max_sequence_length=config.train_params.max_sequence_length,
    num_special_tokens=data_config.sequence.num_special_tokens,
    data_config=data_config,
  ).get_single_data_split(split, augment=False)

  ds_full.data_path_list = ds_full.data_path_list[:n_samples]
  ds_full.data_length_list = ds_full.data_length_list[:n_samples]
  ds_full.total_length = len(ds_full.data_path_list)
  return ds_full


def get_argument_parser():
  parser = argparse.ArgumentParser(
    description=__doc__
  )
  parser.add_argument(
    "--wandb-dir",
    required=True,
    nargs="+",
    type=str,
    help=(
      "wandb run directories to compare, in order, e.g. "
      "/home/dongmin/userdata/dongmin/sqomr/wandb/run-20260414_151926-pn1cxgih "
      "/home/dongmin/userdata/dongmin/sqomr/wandb/run-20260415_142308-vvrik4c6"
    ),
  )
  parser.add_argument(
    "--max-length",
    required=True,
    nargs="+",
    type=int,
    help="max_length per run (only used for ZeusDecoder runs), matching --wandb-dir order, e.g. 540 1400",
  )
  return parser


def main():
  parser = get_argument_parser()
  args = parser.parse_args()
  if len(args.wandb_dir) != len(args.max_length):
    parser.error("--wandb-dir and --max-length must have the same number of entries")

  RUNS = [
    dict(name=Path(wandb_dir).name, wandb_dir=wandb_dir, max_length=max_length)
    for wandb_dir, max_length in zip(args.wandb_dir, args.max_length)
  ]

  device = set_device()

  for run in RUNS:
    print(f"\n===== {run['name']} =====")
    wandb_dir = Path(run["wandb_dir"])
    config = load_config(wandb_dir)
    config.data.metadata_dirname = Path.cwd() / "metadata" / config.data.metadata_dirname
    if config.nn_params.decoder_params.name == "ZeusDecoder":
      config.train_params.max_length = run["max_length"]

    # slim batch size
    config.train_params.batch_size = N_SAMPLES

    # read first N sample paths from best_test_scanned results
    res_tsv = wandb_dir / "files/eval_results/best_test_scanned/omr_ned_results.tsv"
    rows = []
    with open(res_tsv) as f:
      reader = csv.DictReader(f, delimiter="\t")
      for row in reader:
        rows.append(row)
        if len(rows) >= N_SAMPLES:
          break

    vocab = get_vocab(config)
    ds = build_test_subset(config, n_samples=N_SAMPLES, split="test_scanned")
    loader = generate_data_loader(config, ds, vocab)

    image_paths = [ip for ip, _ in ds.data_path_list]
    seg_ids = [ip.stem for ip in image_paths]
    pred_dir = wandb_dir / "files/eval_results/best_test_scanned/pred"
    old_pred_paths = [pred_dir / f"{sid}.krn" for sid in seg_ids]

    # Build model
    model = prepare_model(config, vocab)
    pt_path, iter_cnt = parse_checkpoint_arg(wandb_dir, "best")
    print(f"  checkpoint: {pt_path.name}")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = load_with_compat(model, ckpt["model"])
    model.eval().to(device)

    # Inference on the N samples
    preds_decoded = []
    with torch.inference_mode():
      for batch in loader:
        image, _, _, target, _ = batch
        image = image.to(device)
        output = model.inference(input_img=image, beam_size=1)
        if isinstance(output, torch.Tensor):
          output = output.to("cpu")
        for out in output:
          preds_decoded.append(vocab.decode(out))

    # Compare with stored predictions
    print(f"  compared {len(preds_decoded)} samples against stored preds")
    for i, (img_p, old_p) in enumerate(zip(image_paths, old_pred_paths)):
      new_pred = preds_decoded[i]
      try:
        old_pred = Path(old_p).read_text()
      except FileNotFoundError:
        print(f"    [{i}] MISSING stored pred: {old_p}")
        continue
      identical = new_pred.strip() == old_pred.strip()
      if identical:
        print(f"    [{i}] IDENTICAL ({len(new_pred)} chars) {img_p.name}")
      else:
        # Per-char similarity
        n_match = sum(1 for a, b in zip(new_pred, old_pred) if a == b)
        n_max = max(len(new_pred), len(old_pred))
        print(f"    [{i}] DIFF {img_p.name}: new_len={len(new_pred)} old_len={len(old_pred)} "
              f"per-char-match={n_match}/{n_max}")
        # Show first diverging snippet
        for j in range(min(len(new_pred), len(old_pred))):
          if new_pred[j] != old_pred[j]:
            lo = max(0, j - 15)
            hi = min(len(new_pred), j + 30)
            hi2 = min(len(old_pred), j + 30)
            print(f"        diverge@{j}: new={new_pred[lo:hi]!r}")
            print(f"                    old={old_pred[lo:hi2]!r}")
            break


if __name__ == "__main__":
  main()
