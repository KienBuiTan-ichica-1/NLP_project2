"""Run a single model over the sampled OPRB test pages (zero-shot inference).

Usage:
    python src/run_eval.py --model tesseract --limit 1000
    python src/run_eval.py --model florence2 --limit 1000
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import traceback
import types
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from common import (PER_IMAGE_DIR, RESULTS_DIR, ROOT, ensure_samples, read_gt_text,
                    safe_metrics)
from models import MODEL_REGISTRY, create_model

METRIC_KEYS = ["cer", "wer", "token_precision", "token_recall", "token_f1",
               "gt_chars", "gt_words", "pred_chars", "pred_words"]


def _save(rows: list[dict], path: Path) -> None:
    """Atomic checkpoint write: a crash or a second writer cannot truncate the CSV."""
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def run(model_name: str, limit: int, sample_size: int, resume: bool) -> Path:
    samples = ensure_samples(sample_size)[:limit]
    out_csv = PER_IMAGE_DIR / f"{model_name}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    rows: list[dict] = []
    if resume and out_csv.exists():
        try:
            previous = pd.read_csv(out_csv, on_bad_lines="skip").to_dict(orient="records")
        except Exception as exc:  # noqa: BLE001  (truncated checkpoint, e.g. power loss)
            print(f"[resume] could not parse {out_csv}: {exc!r}; starting fresh", flush=True)
            previous = []
        rows = [r for r in previous if r.get("status") == "ok" and r.get("sample_id")]
        done = {r["sample_id"] for r in rows}
        print(f"[resume] {len(done)} completed rows loaded from {out_csv}")

    print(f"[model] {model_name}: loading ...", flush=True)
    t0 = time.perf_counter()
    model = create_model(model_name)
    load_sec = time.perf_counter() - t0
    print(f"[model] {model.display_name} on {model.device}, load={load_sec:.2f}s", flush=True)

    try:
        import torch
    except Exception as exc:  # noqa: BLE001  (e.g. blocked DLL: Windows Smart App Control)
        print("[warn] torch unavailable:", repr(exc)[:200], flush=True)
        noop = lambda *a, **k: None  # noqa: E731
        torch = types.SimpleNamespace(
            __version__="unavailable",
            cuda=types.SimpleNamespace(is_available=lambda: False, synchronize=noop,
                                       empty_cache=noop, get_device_name=lambda *_: "cpu"),
        )

    # Warm-up outside the measured loop (CUDA kernels/lazy imports).
    todo = [s for s in samples if s["sample_id"] not in done]
    if todo:
        try:
            model.predict(str(ROOT / todo[0]["image_path"]))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            print("[warn] warm-up failed:", repr(exc), flush=True)

    failures = 0
    pending = 0
    for sample in tqdm(todo, desc=model_name, unit="page"):
        result = {
            "model": model_name,
            "category": sample["category"],
            "sample_id": sample["sample_id"],
            "occlusion_type": sample["occlusion_type"],
            "occlusion_density": sample["occlusion_density"],
            "density_pct": sample["density_pct"],
        }
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = model.predict(str(ROOT / sample["image_path"]))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency = time.perf_counter() - start
            ground_truth = read_gt_text(sample["gt_path"])
            metrics = safe_metrics(ground_truth, prediction)
            result.update({
                "status": "ok",
                "prediction": prediction,
                "ground_truth": ground_truth,
                "latency_sec": latency,
                **metrics,
            })
        except Exception as exc:  # noqa: BLE001
            failures += 1
            result.update({"status": "error", "error": repr(exc),
                           "prediction": "", "ground_truth": "",
                           "latency_sec": float("nan"),
                           **{k: float("nan") for k in METRIC_KEYS}})
            print(f"\n[fail] {sample['sample_id']}: {exc!r}", flush=True)
            traceback.print_exc()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append(result)
        pending += 1
        # Checkpointing the whole CSV after every page becomes O(n^2) once the
        # transcripts are large; flush in small batches instead.
        if pending >= 10:
            _save(rows, out_csv)
            pending = 0
        if failures >= 10:
            print("[stop] too many failures", flush=True)
            break

    _save(rows, out_csv)

    model.close()
    info = {
        "model": model_name,
        "display_name": model.display_name,
        "family": model.family,
        "device": model.device,
        "load_sec": load_sec,
        "samples": len(samples),
        "completed": len([r for r in rows if r.get("status") == "ok"]),
        "failures": failures,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    info_path = RESULTS_DIR / "model_info" / f"{model_name}.json"
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("[done]", json.dumps(info, indent=2), flush=True)
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run(args.model, args.limit, args.sample_size, not args.no_resume)


if __name__ == "__main__":
    main()
