"""Merge the newest per-model checkpoints published on GitHub into the workspace.

Why: the Colab session may start before a local CPU run (Tesseract/RapidOCR) has
finished.  A plain ``git pull`` cannot be used because ``results/`` is a symlink
into Drive, so this script fetches only the CSV files over HTTPS and keeps
whichever version has more completed rows.

Usage::

    python src/sync_from_github.py                 # inside the Colab checkout
    python src/sync_from_github.py --dry-run       # only report differences

The repository must be public (raw.githubusercontent.com).  Network errors are
reported but never abort the caller: the notebook continues with the local copy.
"""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
import urllib.request
from pathlib import Path

from common import PER_IMAGE_DIR, SAMPLES_CSV

MODELS = ("tesseract", "rapidocr", "easyocr", "doctr", "florence2")
RAW = "https://raw.githubusercontent.com/{repo}/{branch}/{path}"

csv.field_size_limit(10**9)  # transcripts can exceed the 128 KB default


def _rows(path: Path) -> int:
    """Number of CSV records (transcripts may contain embedded newlines)."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return max(0, sum(1 for _ in csv.reader(handle)) - 1)
    except Exception:
        return -1


def fetch(url: str, dest: Path, timeout: int = 120) -> bool:
    """Download url to dest atomically; keep dest if the download is smaller."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] {url}: {exc!r}")
        return False
    if not payload:
        print(f"[warn] {url}: empty response")
        return False
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        tmp = Path(tmp_name)
        if _rows(tmp) > _rows(dest):
            os.replace(tmp, dest)
            print(f"[update] {dest.name}: {_rows(dest):,} rows")
        else:
            print(f"[keep]   {dest.name}: local {_rows(dest):,} >= remote {_rows(tmp):,}")
    finally:
        Path(tmp_name).unlink(missing_ok=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="KienBuiTan-ichica-1/NLP_project2")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    targets = [(f"results/per_image/{m}.csv", PER_IMAGE_DIR / f"{m}.csv")
               for m in args.models]
    targets.append(("data/samples.csv", SAMPLES_CSV))

    for remote, local in targets:
        url = RAW.format(repo=args.repo, branch=args.branch, path=remote)
        print(f"[get] {url}")
        if args.dry_run:
            continue
        fetch(url, local)


if __name__ == "__main__":
    main()
