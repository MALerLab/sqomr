"""
Convert pre-existing .lmxe files in valid_out to .musicxml and recalculate OMR-NED.
Usage: python3 recalc_valid_omr_ned.py -w <run_dir>
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from tqdm.auto import tqdm

from modules.lmxe.lmxe import delinearize_lmxe
from modules.lmxe.lmxe.LMXEFile import LMXEFile
from modules.lmxe.lmxe.evaluation.omr_ned import calc_omr_ned


def convert_lmxe_dir(lmxe_dir: Path):
    """Convert all .lmxe files in dir to .musicxml. Returns dict: stem -> musicxml_path."""
    musicxml_paths = {}
    lmxe_files = sorted(lmxe_dir.glob("*.lmxe"))
    for lmxe_path in tqdm(lmxe_files, desc=f"Converting {lmxe_dir.name}", leave=False):
        mxml_path = lmxe_path.with_suffix(".musicxml")
        if not mxml_path.exists():
            try:
                lmxe = LMXEFile.load(lmxe_path, include_metadata=False)
                musicxml = delinearize_lmxe(lmxe, quiet=True)
                if musicxml:
                    musicxml.write(mxml_path)
            except Exception as e:
                print(f"  [WARN] Failed to convert {lmxe_path.name}: {e}")
        musicxml_paths[lmxe_path.stem] = mxml_path
    return musicxml_paths


def recalc_iter(iter_dir: Path, max_length: int, max_workers: int):
    omr_ned_tsv = iter_dir / "omr_ned_results.tsv"
    if not omr_ned_tsv.exists():
        print(f"  [SKIP] No omr_ned_results.tsv in {iter_dir.name}")
        return None

    df = pd.read_csv(omr_ned_tsv, sep="\t")

    gt_dir = iter_dir / "gt"
    pred_dir = iter_dir / "pred"

    print(f"  Converting gt lmxe files...")
    gt_mxml = convert_lmxe_dir(gt_dir)
    print(f"  Converting pred lmxe files...")
    pred_mxml = convert_lmxe_dir(pred_dir)

    image_paths = []
    gt_paths = []
    pred_paths = []

    for _, row in df.iterrows():
        image_paths.append(Path(row["image_path"]))
        # Derive stem from gt_path (which points to .musicxml that may not exist yet)
        gt_p = Path(row["gt_path"])
        stem = gt_p.stem
        gt_paths.append(gt_dir / f"{stem}.musicxml")
        pred_paths.append(pred_dir / f"{stem}.musicxml")

    # Filter to pairs where both musicxml files exist
    valid_indices = [
        i for i, (g, p) in enumerate(zip(gt_paths, pred_paths))
        if g.exists() and p.exists()
    ]
    missing = len(image_paths) - len(valid_indices)
    if missing:
        print(f"  [WARN] {missing} sample(s) missing musicxml — will be marked failed")

    filtered_image = [image_paths[i] for i in valid_indices]
    filtered_gt = [gt_paths[i] for i in valid_indices]
    filtered_pred = [pred_paths[i] for i in valid_indices]

    if not filtered_image:
        print(f"  [SKIP] No valid samples in {iter_dir.name}")
        return None

    metrics = calc_omr_ned(
        image_paths=filtered_image,
        max_length=max_length,
        prediction_paths=filtered_pred,
        ground_truth_paths=filtered_gt,
        output_file_path=omr_ned_tsv,
        multi_process=True,
        max_workers=max_workers,
    )

    # Write summary
    summary_path = iter_dir / "omr_ned_summary.txt"
    micro = metrics.micro_average_omr_ned
    macro = metrics.macro_average_omr_ned
    n = metrics.total_num_success
    with open(summary_path, "w") as f:
        f.write(f"Evaluation results: valid\n")
        f.write(f"OMR-NED Macro Avg: {macro:.4f}\n")
        f.write(f"OMR-NED Micro Avg: {micro:.4f}\n")
        f.write(f"Total Successful Samples: {n}\n")
        f.write(f"Total Samples: {len(image_paths)}\n")

    print(f"  -> micro={micro:.4f}, macro={macro:.4f}, n_success={n}/{len(image_paths)}")
    return SimpleNamespace(micro=micro, macro=macro, n=n, total=len(image_paths))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-w", "--experiment", required=True, help="wandb run dir")
    parser.add_argument("--max_length", type=int, default=800)
    parser.add_argument("--max_workers", type=int, default=20)
    args = parser.parse_args()

    run_dir = Path(args.experiment)
    valid_out_dir = run_dir / "files" / "valid_out"

    iter_dirs = sorted(valid_out_dir.glob("iter*"), key=lambda d: int(d.name.replace("iter", "")))
    print(f"Found {len(iter_dirs)} iteration dirs in {valid_out_dir}\n")

    results = []
    for iter_dir in iter_dirs:
        iter_num = int(iter_dir.name.replace("iter", ""))
        print(f"=== {iter_dir.name} ===")
        metrics = recalc_iter(iter_dir, args.max_length, args.max_workers)
        if metrics is not None:
            results.append({"iter": iter_num, "micro": metrics.micro, "macro": metrics.macro, "n": metrics.n})

    if not results:
        print("\nNo results computed.")
        return

    print("\n=== Summary ===")
    print(f"{'Iter':>10}  {'Micro NED':>10}  {'Macro NED':>10}  {'N success':>10}")
    for r in results:
        print(f"{r['iter']:>10}  {r['micro']:>10.4f}  {r['macro']:>10.4f}  {r['n']:>10}")

    best = min(results, key=lambda x: x["micro"])
    print(f"\nBest checkpoint: iter{best['iter']}  (micro OMR-NED = {best['micro']:.4f})")

    # Save summary tsv
    summary_tsv = run_dir / "files" / "valid_omr_ned_summary.tsv"
    pd.DataFrame(results).sort_values("iter").to_csv(summary_tsv, sep="\t", index=False)
    print(f"Summary saved to: {summary_tsv}")


if __name__ == "__main__":
    main()
