"""Shared utilities for the OPRB occlusion-robust OCR benchmark."""
from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "oprb"
RESULTS_DIR = ROOT / "results"
PER_IMAGE_DIR = RESULTS_DIR / "per_image"
REPORT_DIR = ROOT / "report"
SAMPLES_CSV = ROOT / "data" / "samples.csv"

CATEGORIES = ("text", "nontext")
RANDOM_SEED = 42
SAMPLE_SIZE = 3000


# --------------------------------------------------------------------------- #
# Dataset indexing / sampling
# --------------------------------------------------------------------------- #
def parse_metadata(stem: str) -> dict:
    """Parse `{OcclusionType}__{density}__{batch...}` from an OPRB stem.

    Most types use ``Type__2p0pct__105.tar_...`` but ``Sim`` pages omit the
    density segment (``Sim__11.tar_...``), so density is optional.
    """
    parts = stem.split("__", 2)
    occlusion_type = parts[0] if parts else "unknown"
    density = "n/a"
    if len(parts) > 1 and re.search(r"pct", parts[1]):
        density = parts[1]
    match = re.search(r"([0-9]+(?:p[0-9]+)?)pct", density)
    density_pct = float(match.group(1).replace("p", ".")) if match else None
    return {
        "occlusion_type": occlusion_type,
        "occlusion_density": density,
        "density_pct": density_pct,
    }


def index_dataset() -> list[dict]:
    rows = []
    for category in CATEGORIES:
        image_dir = DATA_ROOT / "test" / category / "img"
        gt_dir = DATA_ROOT / "test" / category / "gt"
        images = {p.stem: p for p in image_dir.glob("*.jpg")}
        gts = {p.stem: p for p in gt_dir.glob("*.txt")}
        for stem in sorted(images.keys() & gts.keys()):
            rows.append(
                {
                    "category": category,
                    "sample_id": stem,
                    # Persist portable paths so a samples.csv created on
                    # Windows also works when the repository is run on Linux.
                    "image_path": images[stem].relative_to(ROOT).as_posix(),
                    "gt_path": gts[stem].relative_to(ROOT).as_posix(),
                    **parse_metadata(stem),
                }
            )
    return rows


def make_samples(size: int = SAMPLE_SIZE, seed: int = RANDOM_SEED) -> list[dict]:
    """Simple random sample from ALL 9,000 test pages (proportional by category)."""
    rows = index_dataset()
    if size >= len(rows):
        return rows
    rng = random.Random(seed)
    picked = rng.sample(rows, size)
    return sorted(picked, key=lambda r: (r["category"], r["sample_id"]))


def load_samples(path: Path = SAMPLES_CSV) -> list[dict]:
    import pandas as pd

    rows = pd.read_csv(path).to_dict(orient="records")
    # Existing committed samples.csv files may have been written on Windows,
    # where pathlib serializes relative paths with backslashes. Linux treats
    # those backslashes as ordinary filename characters.
    for row in rows:
        for key in ("image_path", "gt_path"):
            value = row.get(key)
            if isinstance(value, str):
                row[key] = value.replace("\\", "/")
    return rows


def ensure_samples(size: int = SAMPLE_SIZE, seed: int = RANDOM_SEED) -> list[dict]:
    """Return the evaluated sample, extending it in place if a larger size is asked.

    Existing rows keep their positions so that per-model CSV checkpoints remain
    valid when the sample is extended (e.g. 1,000 -> 1,200 pages).
    """
    import pandas as pd

    if SAMPLES_CSV.exists():
        rows = load_samples()
        if len(rows) >= size:
            return rows[:size]
        existing = {r["sample_id"] for r in rows}
        pool = [r for r in index_dataset() if r["sample_id"] not in existing]
        rng = random.Random(seed + len(rows))
        extra = rng.sample(pool, size - len(rows))
        extra.sort(key=lambda r: (r["category"], r["sample_id"]))
        rows = rows + extra
        pd.DataFrame(rows).to_csv(SAMPLES_CSV, index=False)
        return rows
    rows = make_samples(size, seed)
    SAMPLES_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SAMPLES_CSV, index=False)
    return rows


# --------------------------------------------------------------------------- #
# Ground truth and text normalisation
# --------------------------------------------------------------------------- #
def read_gt_tokens(gt_path: str | Path) -> list[str]:
    tokens: list[str] = []
    path = Path(str(gt_path).replace("\\", "/"))
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r",
              encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            # OPRB rows are: token, 7 numeric geometry fields, font, category.
            # (The dataset card says 8 coordinates, but the released files
            # contain 7, i.e. 10 tab-separated fields in total.)
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) >= 9 and fields[0].strip():
                tokens.append(fields[0].strip())
    return tokens


def read_gt_text(gt_path: str | Path) -> str:
    return " ".join(read_gt_tokens(gt_path))


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text.casefold()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance (C++ fast path, O(min(n, m)) memory)."""
    try:
        from rapidfuzz.distance import Levenshtein

        return int(Levenshtein.distance(a, b))
    except Exception:
        pass
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def bag_of_words_prf(reference: str, prediction: str) -> tuple[float, float, float]:
    ref = Counter(reference.split())
    hyp = Counter(prediction.split())
    matched = sum((ref & hyp).values())
    ref_n, hyp_n = sum(ref.values()), sum(hyp.values())
    precision = matched / hyp_n if hyp_n else (1.0 if ref_n == 0 else 0.0)
    recall = matched / ref_n if ref_n else (1.0 if hyp_n == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def compute_metrics(ground_truth: str, prediction: str) -> dict:
    ref, hyp = clean_text(ground_truth), clean_text(prediction)
    ref_chars, hyp_chars = list(ref), list(hyp)
    ref_words, hyp_words = ref.split(), hyp.split()
    if not ref_chars:
        raise ValueError("empty reference")
    char_edits = edit_distance(ref_chars, hyp_chars)
    word_edits = edit_distance(ref_words, hyp_words)
    precision, recall, f1 = bag_of_words_prf(ref, hyp)
    return {
        "cer": char_edits / len(ref_chars),
        "wer": word_edits / max(1, len(ref_words)),
        "token_precision": precision,
        "token_recall": recall,
        "token_f1": f1,
        "gt_chars": len(ref_chars),
        "gt_words": len(ref_words),
        "pred_chars": len(hyp_chars),
        "pred_words": len(hyp_words),
        "char_edits": char_edits,
        "word_edits": word_edits,
    }


def safe_metrics(ground_truth: str, prediction: str) -> dict:
    try:
        return compute_metrics(ground_truth, prediction)
    except Exception:
        return {
            "cer": 1.0, "wer": 1.0, "token_precision": 0.0, "token_recall": 0.0,
            "token_f1": 0.0, "gt_chars": len(ground_truth), "gt_words": len(ground_truth.split()),
            "pred_chars": len(prediction), "pred_words": len(prediction.split()),
            "char_edits": len(ground_truth), "word_edits": len(ground_truth.split()),
        }


def json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
