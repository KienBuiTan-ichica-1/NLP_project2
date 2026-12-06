"""Prepare a Colab checkout: keep data/results/report on Google Drive.

The repository itself stays on the ephemeral Colab disk, while the three
directories that must survive a session restart are symlinked into
``MyDrive/OPRB_Lab02``.

Usage (inside the notebook, after cloning and mounting Drive)::

    python src/colab_bootstrap.py \
        --repo /content/NLP_project2 \
        --drive /content/drive/MyDrive/OPRB_Lab02

The script is idempotent and safe to re-run.  When both the repo snapshot and
Drive contain a per-model CSV, the file with more completed rows wins, so a
newer Drive checkpoint is never overwritten by an older git snapshot.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

SUBDIRS = ("data", "results", "report")


def _rows(path: Path) -> int:
    try:
        with path.open(encoding="utf-8") as handle:
            return max(0, sum(1 for _ in handle) - 1)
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
            continue  # dataset is downloaded directly into Drive
        target = destination / item.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(item, target)
        elif item.suffix == ".csv" and _rows(item) > _rows(target):
            shutil.copy2(item, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--drive", type=Path, required=True)
    args = parser.parse_args()

    repo, drive = args.repo.resolve(), args.drive
    drive.mkdir(parents=True, exist_ok=True)
    for sub in SUBDIRS:
        (drive / sub).mkdir(parents=True, exist_ok=True)

    # Merge the git snapshot into Drive before replacing directories.
    for sub in ("data", "results", "report"):
        local = repo / sub
        if local.exists() and not local.is_symlink():
            _merge_tree(local, drive / sub)

    # Make sure the evaluator can always find its sample list.
    samples = drive / "data" / "samples.csv"
    if not samples.exists():
        fallback = repo / "data" / "samples.csv"
        if fallback.exists():
            shutil.copy2(fallback, samples)

    for sub in SUBDIRS:
        local = repo / sub
        if local.is_symlink():
            continue
        if local.exists():
            shutil.rmtree(local)
        os.symlink(drive / sub, local, target_is_directory=True)
        print(f"[link] {local} -> {drive / sub}")

    for model_csv in sorted((drive / "results" / "per_image").glob("*.csv")):
        print(f"[checkpoint] {model_csv.name}: {_rows(model_csv):,} rows")
    print("[done] Drive-backed workspace ready at", drive)


if __name__ == "__main__":
    main()
