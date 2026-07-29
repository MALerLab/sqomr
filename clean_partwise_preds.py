"""Strip non-first voices from partwise eval prediction .abc files."""

import re
import sys
from glob import glob
from pathlib import Path

VOICE_RE = re.compile(r"^(\s*)V:(\d+)(.*)$")
SCORE_RE = re.compile(r"(%%score\s*)\[[^\]]*\]")


def clean_abc(text: str) -> str:
    out = []
    in_voice = None  # None while in header; int while inside a voice content section
    for line in text.splitlines(keepends=True):
        m = VOICE_RE.match(line.rstrip("\n"))
        if m:
            voice_num = int(m.group(2))
            rest = m.group(3).strip()
            if rest:
                # Voice declaration line (e.g. `V:1 treble nm="..."`).
                if voice_num == 1:
                    out.append(line)
            else:
                # Voice content start marker (e.g. bare `V:1`).
                in_voice = voice_num
                if voice_num == 1:
                    out.append(line)
            continue
        if in_voice is None:
            # Header: simplify %%score to a single voice.
            out.append(SCORE_RE.sub(r"\1[ 1 ]", line))
        elif in_voice == 1:
            out.append(line)
    return "".join(out)


def main(patterns: list[str], dry_run: bool = False) -> None:
    files: list[str] = []
    for pattern in patterns:
        files.extend(glob(pattern, recursive=True))
    print(f"Found {len(files)} files")
    changed = 0
    for fp in files:
        p = Path(fp)
        original = p.read_text()
        cleaned = clean_abc(original)
        if cleaned != original:
            changed += 1
            if not dry_run:
                p.write_text(cleaned)
    action = "would change" if dry_run else "changed"
    print(f"{action} {changed}/{len(files)} files")


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    if not args:
        args = [
            "./wandb/eval_legato/ossq_v2.4.1_256_fold*_partwise/*/pred/*.abc",
        ]
    main(args, dry_run=dry)
