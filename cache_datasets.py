"""
Pre-build binary dataset caches for fast subsequent loading.

Each cache is saved alongside the metadata as:
  metadata/<config_name>/cache/<split>_<enc>_<variant>_<level>_msl<max_seq_len>.pt

The script iterates over (encoding, variant, level) combos and caches each
for every fold. The `level` picks between the systemwise config
(ossq_v2.4.1_256_fold{N}.yaml) and the partwise config
(ossq_v2.4.1_256_fold{N}_partwise.yaml). `sequence.type` and
`sequence.variant` are overridden per-combo.

Usage examples:
  # Priority run: the vocab combos the user wants first
  python cache_datasets.py --priority

  # All combos, all folds, all splits
  python cache_datasets.py

  # Only fold 0, only train/valid, only the krn combos
  python cache_datasets.py --folds 0 --splits train valid \
      --variants krn:ekrn:systemwise:1100 krn:ekrn:partwise:390
"""

import argparse
import os
from pathlib import Path

from omegaconf import OmegaConf

from sqomr import datasets

PROJECT_ROOT = Path(__file__).parent
METADATA_BASE = PROJECT_ROOT / 'metadata'
DATA_DIR = os.environ.get('OSSQ_DATA_DIR')
if DATA_DIR is None:
    raise SystemExit("OSSQ_DATA_DIR is not set; export it to the directory containing the dataset (e.g. /home/dongmin/userdata/)")
ALL_SPLITS = ['train', 'valid', 'test_scanned', 'test_synth']

# (encoding, variant, level)
PRIORITY_COMBOS = [
    ('krn', 'bekrn', 'systemwise', 1400),
    ('krn', 'bekrn', 'partwise', 540),
    ('krn', 'ekrn', 'systemwise', 1100),
    ('krn', 'ekrn', 'partwise', 390),
    ('abc', 'abcbpe256', 'systemwise', 640),
    ('abc', 'abcbpe256', 'partwise', 340),
    ('abc', 'abcbpe512', 'systemwise', 500),
    ('abc', 'abcbpe512', 'partwise', 260),
    ('abc', 'abcbpe1024', 'systemwise', 430),
    ('abc', 'abcbpe1024', 'partwise', 210),
]

# All currently-built vocabs (see metadata/<config>/*-vocabulary.{txt,json})
ALL_COMBOS = [
    ('lmxe', 'lmxe', 'systemwise', 800),
    ('lmxe', 'lmxe', 'partwise', 430),
    ('lmxe', 'plmxe', 'systemwise', 790),  # no plmxe vocab in partwise folds
    ('krn', 'ekrn', 'systemwise', 1100),
    ('krn', 'ekrn', 'partwise', 390),
    ('krn', 'bekrn', 'systemwise', 1400),
    ('krn', 'bekrn', 'partwise', 540),
    ('abc', 'cabc', 'systemwise', 1170),
    ('abc', 'cabc', 'partwise', 500),
    ('abc', 'abcbpe', 'systemwise', 340),
    ('abc', 'abcbpe', 'partwise', 160),
    ('abc', 'abcbpe256', 'systemwise', 640),
    ('abc', 'abcbpe256', 'partwise', 340),
    ('abc', 'abcbpe512', 'systemwise', 500),
    ('abc', 'abcbpe512', 'partwise', 260),
    ('abc', 'abcbpe1024', 'systemwise', 430),
    ('abc', 'abcbpe1024', 'partwise', 210),
]


def config_name_for(fold: int, level: str) -> str:
    if level == 'systemwise':
        return f'ossq_v2.4.1_256_fold{fold}'
    if level == 'partwise':
        return f'ossq_v2.4.1_256_fold{fold}_partwise'
    raise ValueError(f"Unknown level: {level}")


def build_caches_for_combo(
    fold: int,
    encoding: str,
    variant: str,
    level: str,
    max_sequence_length: int,
    splits: list[str],
):
    config_name = config_name_for(fold, level)
    config_path = PROJECT_ROOT / 'config' / 'data' / f'{config_name}.yaml'
    if not config_path.exists():
        print(f"  [skip] config file not found: {config_path}")
        return

    data_config = OmegaConf.load(config_path)
    OmegaConf.update(data_config, 'on_memory', True)
    OmegaConf.update(data_config, 'debug', False)
    OmegaConf.update(data_config, 'sequence.type', encoding)
    OmegaConf.update(data_config, 'sequence.variant', variant)
    OmegaConf.update(data_config, 'sequence.level', level)
    OmegaConf.update(data_config, 'loader_workers', 20)

    metadata_dirname = METADATA_BASE / data_config.metadata_dirname

    # Check vocab file exists before trying to load
    vocab_ext = '.json' if 'abcbpe' in variant else '.txt'
    vocab_fn = metadata_dirname / f'{encoding}_{variant}-vocabulary{vocab_ext}'
    if not vocab_fn.exists():
        print(f"  [skip] vocab not found: {vocab_fn}")
        return

    maker = datasets.OMRDatasetMaker(
        data_dir=DATA_DIR,
        metadata_dirname=metadata_dirname,
        image_height=data_config.image.height,
        max_sequence_length=max_sequence_length,
        num_special_tokens=data_config.sequence.num_special_tokens,
        data_config=data_config,
    )

    for split in splits:
        tsv = metadata_dirname / f'{split}-segments.tsv'
        if not tsv.exists():
            print(f"    [skip] {split}: TSV not found")
            continue

        cache_path = maker._get_cache_path(split)
        if cache_path.exists():
            print(f"    [skip] {split}: cache exists at {cache_path}")
            continue

        print(f"    Building cache: {split}")
        maker.get_single_data_split(split)
        print(f"    Saved: {cache_path}")


def parse_variant_arg(s: str) -> tuple[str, str, str, int]:
    parts = s.split(':')
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"--variants entry must be 'encoding:variant:level:max_seq_len', got: {s}"
        )
    enc, var, lvl, msl = parts
    try:
        msl_int = int(msl)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"max_seq_len must be an integer, got: {msl}"
        ) from e
    return (enc, var, lvl, msl_int)


def main():
    parser = argparse.ArgumentParser(description='Pre-build binary dataset caches')
    parser.add_argument('--folds', nargs='+', type=int, default=list(range(5)),
                        help='Which folds to cache (default: 0 1 2 3 4)')
    parser.add_argument('--splits', nargs='+', default=ALL_SPLITS,
                        help='Which splits to cache (default: all 4)')
    parser.add_argument('--variants', nargs='+', type=parse_variant_arg, default=None,
                        help='Explicit (encoding:variant:level) combos to cache')
    parser.add_argument('--priority', action='store_true',
                        help='Use the priority combo list (ekrn/bekrn/abcbpe{256,512,1024})')
    parser.add_argument('--all', action='store_true',
                        help='Cache every known vocab combo (default if no other selector)')
    args = parser.parse_args()

    if args.variants:
        combos = args.variants
    elif args.priority:
        combos = PRIORITY_COMBOS
    else:
        combos = ALL_COMBOS

    print(f"Folds: {args.folds}")
    print(f"Splits: {args.splits}")
    print(f"Combos: {len(combos)}")
    for enc, var, lvl, msl in combos:
        print(f"  - {enc}:{var}:{lvl} (msl={msl})")
    print()

    for enc, var, lvl, msl in combos:
        for fold in args.folds:
            print(f"{'='*60}")
            print(f"fold{fold} | {enc}:{var}:{lvl} | msl={msl}")
            build_caches_for_combo(fold, enc, var, lvl, msl, args.splits)

    print("\nDone.")


if __name__ == '__main__':
    main()
