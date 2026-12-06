"""Prepare a Colab checkout: keep results/report on Google Drive.

Why: a free Colab session can die after ~4 h, and the Florence-2 pass takes ~3 h.
Checkpoints must survive the restart, so ``results/`` and ``report/`` are symlinked
into ``MyDrive/OPRB_Lab02``.

``data/`` stays on the fast local disk: reading 9,000 JPEGs through the Drive FUSE
mount would inflate the measured inference time.  ``samples.csv`` is copied from
Drive/repo so the sample list is identical across machines.

Usage (inside the notebook, after cloning and mounting Drive)::

    python src/colab_bootstrap.py \
        --repo /content/NLP_project2 \
        --drive /content/drive/MyDrive/OPRB_Lab02

Pass ``--data-mode drive`` to put ``data/`` on Drive as well (old behaviour).
The script is idempotent and safe to re-run.  When both the repo snapshot and
Drive contain a per-model CSV, the file with more completed rows wins, so a
newer Drive checkpoint is never overwritten by an older git snapshot.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path

PERSIST = ("results", "report")
csv.field_size_limit(10**9)  # transcripts can exceed the 128 KB default


def _rows(path: Path) -> int:
    """Number of CSV records (transcripts may contain embedded newlines)."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return max(0, sum(1 for _ in csv.reader(handle)) - 1)
    except Exception:
        return -1


def _merge_tree(source: Path, destination: Path) -> None:
    """Copy files from source to destination, keeping the richer CSV."""
    if not source.exists():
        return
    for item in source.rglob("*"):
        if not item.is_file():
            continue
        if source.name == "data" and "oprb" in item.parts:
            continue  # dataset is downloaded locally / already on Drive
        target = destination / item.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(item, target)
        elif item.suffix == ".csv" and _rows(item) > _rows(target):
            shutil.copy2(item, target)


def _link(path: Path, target: Path) -> None:
    if path.is_symlink():
        return
    if path.exists():
        shutil.rmtree(path)
    try:
        os.symlink(target, path, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        # Windows without Developer Mode: directory junction needs no admin rights.
        subprocess.run(["cmd", "/c", "mklink", "/J", str(path), str(target)],
                       check=True, capture_output=True)
    print(f"[link] {path} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--data-mode", choices=("local", "drive"), default="local")
    parser.add_argument("--no-seed", action="store_true",
                        help="do not copy the git snapshot of results/report into Drive")
    args = parser.parse_args()

    repo, drive = args.repo.resolve(), args.drive
    drive.mkdir(parents=True, exist_ok=True)
    for sub in PERSIST + ("data",):
        (drive / sub).mkdir(parents=True, exist_ok=True)

    # Merge the git snapshot into Drive before replacing directories.
    # --no-seed is used for a clean same-machine Colab run: checkpoints measured
    # on another machine must not overwrite fresh Colab results.
    if not args.no_seed:
        for sub in PERSIST:
            local = repo / sub
            if local.exists() and not local.is_symlink():
                _merge_tree(local, drive / sub)

    # Sample list: keep the longer version (repo 3,000 rows vs Drive after a 4k run).
    local_samples = repo / "data" / "samples.csv"
    drive_samples = drive / "data" / "samples.csv"
    if args.data_mode == "local":
        if drive_samples.exists() and _rows(drive_samples) > _rows(local_samples):
            local_samples.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(drive_samples, local_samples)
            print(f"[samples] copied {_rows(local_samples):,} rows from Drive")
        elif local_samples.exists():
            drive_samples.parent.mkdir(parents=True, exist_ok=True)
            if not drive_samples.exists():
                shutil.copy2(local_samples, drive_samples)
    else:
        _merge_tree(repo / "data", drive / "data")
        _link(repo / "data", drive / "data")

    for sub in PERSIST:
        _link(repo / sub, drive / sub)

    samples = local_samples if args.data_mode == "local" else drive / "data" / "samples.csv"
    print(f"[samples] {samples}: {_rows(samples):,} rows")
    for model_csv in sorted((drive / "results" / "per_image").glob("*.csv")):
        print(f"[checkpoint] {model_csv.name}: {_rows(model_csv):,} rows")
    print("[done] Drive-backed workspace ready at", drive)


if __name__ == "__main__":
    main()
