"""Show evaluation progress for every model (used locally and in Colab).

Reads the checkpoint CSVs under ``results/per_image`` and prints how many pages
of the target sample each model has completed, plus an ETA from the observed
mean inference time.  Safe to run while the evaluation is writing files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common import PER_IMAGE_DIR, SAMPLES_CSV

MODELS = ["tesseract", "rapidocr", "easyocr", "doctr", "florence2"]
DISPLAY = {
    "tesseract": "Tesseract 5",
    "rapidocr": "RapidOCR",
    "easyocr": "EasyOCR",
    "doctr": "docTR",
    "florence2": "Florence-2",
}


def _read(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if "status" in df.columns:
        df = df[df["status"] == "ok"]
    return df


def _eta(remaining: int, mean_sec: float) -> str:
    if remaining <= 0:
        return "done"
    if not mean_sec or mean_sec != mean_sec:  # 0 / NaN
        return "?"
    seconds = remaining * mean_sec
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds/60:.0f}m"
    return f"{seconds/3600:.1f}h"


def collect(target: int) -> list[dict]:
    rows = []
    for model in MODELS:
        path = PER_IMAGE_DIR / f"{model}.csv"
        df = _read(path) if path.exists() else pd.DataFrame()
        done = min(len(df), target)
        mean_sec = float(df["latency_sec"].mean()) if len(df) and "latency_sec" in df else 0.0
        rows.append({
            "model": model,
            "display": DISPLAY.get(model, model),
            "done": done,
            "target": target,
            "pct": 100.0 * done / target if target else 0.0,
            "mean_sec": mean_sec,
            "remaining": max(0, target - done),
            "eta": _eta(max(0, target - done), mean_sec),
            "status": "done" if done >= target else ("partial" if done else "pending"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=0,
                        help="pages per model; default = rows in data/samples.csv")
    parser.add_argument("--model", default=None, help="only show one model")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    target = args.target
    if not target:
        try:
            target = len(pd.read_csv(SAMPLES_CSV))
        except Exception:
            target = 0
    rows = collect(target)
    if args.model:
        rows = [r for r in rows if r["model"] == args.model or r["display"] == args.model]

    if args.json:
        done = sum(r["done"] for r in rows)
        total = sum(r["target"] for r in rows)
        print(json.dumps({"target": target, "done": done, "total": total,
                          "models": rows}, indent=2))
        return

    header = f"{'Model':<13}{'Done':>8}{'Target':>8}{'%':>8}{'s/page':>9}{'ETA':>9}  Status"
    print(f"=== OPRB evaluation progress (target {target:,} pages/model) ===")
    print(header)
    print("-" * len(header))
    for r in rows:
        mean = f"{r['mean_sec']:.2f}" if r["mean_sec"] else "-"
        print(f"{r['display']:<13}{r['done']:>8,}{r['target']:>8,}"
              f"{r['pct']:>7.1f}%{mean:>9}{r['eta']:>9}  {r['status']}")
    done = sum(r["done"] for r in rows)
    total = sum(r["target"] for r in rows)
    print("-" * len(header))
    print(f"Overall: {done:,} / {total:,} model-pages ({100.0*done/total:.1f}%)"
          if total else "Overall: no target")


if __name__ == "__main__":
    main()
