"""Download OPRB test images + ground-truth annotations and extract them flat.

Only the test split is downloaded:
  test/text/img.tar.gz      (6,000 occluded page images)
  test/text/gt.tar.gz       (6,000 clean-page token annotations)
  test/nontext/img.tar.gz   (3,000 occluded page images)
  test/nontext/gt.tar.gz    (3,000 clean-page token annotations)

The clean images (`img_gt`) and occluded annotations (`annots`) are NOT
downloaded: the evaluated models never see clean text.
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "kpurkayastha/OPRB"
EXPECTED = {"text": (6000, 6000), "nontext": (3000, 3000)}  # (img, gt)


def extract_flat(archive_path: str, destination: Path, suffix: str) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(suffix):
                continue
            target = destination / Path(member.name).name
            if not target.exists():
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream, target.open("wb") as out:
                    shutil.copyfileobj(stream, out)
            count += 1
    return count


def download_category(root: Path, category: str) -> None:
    exp_img, exp_gt = EXPECTED[category]
    for kind, suffix, expected in (("img", ".jpg", exp_img), ("gt", ".txt", exp_gt)):
        target_dir = root / "test" / category / kind
        existing = list(target_dir.glob(f"*{suffix}")) if target_dir.exists() else []
        if len(existing) >= expected:
            print(f"[skip] {category}/{kind}: {len(existing):,} files already present", flush=True)
            continue
        repo_path = f"test/{category}/{kind}.tar.gz"
        print(f"[download] {repo_path}", flush=True)
        t0 = time.time()
        tar_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=repo_path)
        print(f"[download] done in {time.time()-t0:.1f}s -> {tar_path}", flush=True)
        n = extract_flat(tar_path, target_dir, suffix)
        print(f"[extract] {category}/{kind}: {n:,} files -> {target_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "oprb")
    args = parser.parse_args()
    for category in ("text", "nontext"):
        download_category(args.root, category)
    print("[done] dataset ready at", args.root, flush=True)


if __name__ == "__main__":
    main()
