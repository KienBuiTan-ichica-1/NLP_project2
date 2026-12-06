"""Aggregate per-image results, dataset statistics, plots and qualitative examples."""
from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (DATA_ROOT, PER_IMAGE_DIR, REPORT_DIR, RESULTS_DIR, clean_text,
                    index_dataset, load_samples, read_gt_text)

MODEL_ORDER = ["tesseract", "rapidocr", "easyocr", "doctr", "trocr", "florence2"]
DISPLAY = {
    "tesseract": "Tesseract 5",
    "rapidocr": "RapidOCR (PP-OCRv4)",
    "easyocr": "EasyOCR",
    "doctr": "docTR",
    "trocr": "TrOCR-base",
    "florence2": "Florence-2-base-ft",
    "qwen2_5_vl": "Qwen2.5-VL-3B",
}
FAMILY = {
    "tesseract": "OCR", "rapidocr": "OCR", "easyocr": "OCR", "doctr": "OCR",
    "trocr": "VLM-OCR", "florence2": "VLM", "qwen2_5_vl": "VLM",
}
METRICS = ["cer", "wer", "token_precision", "token_recall", "token_f1",
           "latency_sec", "gt_words", "pred_words"]


def load_results() -> pd.DataFrame:
    frames = []
    for path in sorted(PER_IMAGE_DIR.glob("*.csv")):
        df = pd.read_csv(path)
        if "status" in df.columns:
            df = df[df["status"] == "ok"]
        if len(df):
            frames.append(df)
    if not frames:
        raise SystemExit("No successful per-image results found.")
    return pd.concat(frames, ignore_index=True)


def dataset_statistics() -> dict:
    full = pd.DataFrame(index_dataset())
    sample = pd.DataFrame(load_samples())
    stats = {}
    for name, df in (("full_test", full), ("sample", sample)):
        stats[name] = {
            "pages": int(len(df)),
            "by_category": df["category"].value_counts().to_dict(),
            "by_occlusion_type": df["occlusion_type"].value_counts().to_dict(),
            "by_density": df["occlusion_density"].value_counts().to_dict(),
        }
    # GT transcript size on the evaluated sample.
    tokens, words, chars = [], [], []
    for path in sample["gt_path"]:
        text = read_gt_text(path)
        tokens.append(len(text.split()))
        words.append(len(clean_text(text).split()))
        chars.append(len(clean_text(text)))
    stats["gt_sample"] = {
        "mean_tokens": float(pd.Series(tokens).mean()),
        "median_tokens": float(pd.Series(tokens).median()),
        "mean_chars": float(pd.Series(chars).mean()),
        "total_chars": int(sum(chars)),
        "total_words": int(sum(words)),
    }
    return stats


def corpus_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in df.groupby("model"):
        rows.append({
            "model": model,
            "display": DISPLAY.get(model, model),
            "family": FAMILY.get(model, ""),
            "n": len(group),
            "cer_corpus": group["char_edits"].sum() / max(1, group["gt_chars"].sum()),
            "wer_corpus": group["word_edits"].sum() / max(1, group["gt_words"].sum()),
            "cer_macro": group["cer"].mean(),
            "wer_macro": group["wer"].mean(),
            "precision": group["token_precision"].mean(),
            "recall": group["token_recall"].mean(),
            "f1": group["token_f1"].mean(),
            "latency_mean": group["latency_sec"].mean(),
            "latency_median": group["latency_sec"].median(),
            "latency_p95": group["latency_sec"].quantile(0.95),
        })
    out = pd.DataFrame(rows)
    out["order"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    return out.sort_values("order").drop(columns="order").reset_index(drop=True)


def grouped_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = df.groupby(["model", by]).agg(
        n=("sample_id", "count"),
        cer=("cer", "mean"),
        wer=("wer", "mean"),
        precision=("token_precision", "mean"),
        recall=("token_recall", "mean"),
        f1=("token_f1", "mean"),
        latency=("latency_sec", "mean"),
    ).reset_index()
    out["display"] = out["model"].map(DISPLAY).fillna(out["model"])
    out["order"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    return out.sort_values(["order", by]).drop(columns="order").reset_index(drop=True)


def first_error_window(gt: str, pred: str, context: int = 14) -> dict:
    """Return GT/pred context around the first word-level mismatch."""
    ref, hyp = clean_text(gt).split(), clean_text(pred).split()
    if not ref:
        return {"gt": "", "pred": ""}
    matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    pos_ref = pos_hyp = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            pos_ref, pos_hyp = i1, j1
            break
        pos_ref, pos_hyp = i2, j2
    lo_r, hi_r = max(0, pos_ref - context), min(len(ref), pos_ref + context)
    lo_h, hi_h = max(0, pos_hyp - context), min(len(hyp), pos_hyp + context)
    prefix = "..." if lo_r > 0 else ""
    suffix = "..." if hi_r < len(ref) else ""
    return {
        "gt": prefix + " ".join(ref[lo_r:hi_r]) + suffix,
        "pred": prefix + " ".join(hyp[lo_h:hi_h]) + suffix,
    }


def qualitative_examples(df: pd.DataFrame) -> list[dict]:
    examples = []
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        group = df[df["model"] == model]
        best = group.nsmallest(1, "cer").iloc[0]
        text_group = group[group["category"] == "text"]
        worst = (text_group if len(text_group) else group).nlargest(1, "cer").iloc[0]
        for label, row in (("success", best), ("failure", worst)):
            window = first_error_window(row["ground_truth"], row["prediction"])
            examples.append({
                "model": model,
                "display": DISPLAY.get(model, model),
                "type": label,
                "sample_id": row["sample_id"],
                "category": row["category"],
                "occlusion_type": row["occlusion_type"],
                "cer": float(row["cer"]),
                "wer": float(row["wer"]),
                "gt": window["gt"],
                "pred": window["pred"],
            })
    return examples


def make_plots(overall: pd.DataFrame, by_cat: pd.DataFrame, by_type: pd.DataFrame,
               n_pages: int) -> None:
    fig_dir = REPORT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = overall["display"].tolist()
    colors = ["#4C72B0" if FAMILY.get(m) == "OCR" else "#C44E52" for m in overall["model"]]

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = range(len(overall))
    ax.bar([i - 0.19 for i in x], overall["cer_macro"], width=0.38, label="CER", color="#4C72B0")
    ax.bar([i + 0.19 for i in x], overall["wer_macro"], width=0.38, label="WER", color="#DD8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Mean error rate")
    ax.set_title(f"Recognition error by model (macro average, {n_pages:,} pages)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(overall["wer_macro"].max(), overall["cer_macro"].max()) * 1.18)
    for i, (c, w) in enumerate(zip(overall["cer_macro"], overall["wer_macro"])):
        ax.text(i - 0.19, c + 0.012, f"{c:.2f}", ha="center", fontsize=6.5)
        ax.text(i + 0.19, w + 0.012, f"{w:.2f}", ha="center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_cer_wer.png", dpi=220)
    plt.close(fig)

    pivot = by_cat.pivot(index="display", columns="category", values="cer")
    pivot = pivot.reindex(overall["display"])
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    pivot.plot(kind="bar", ax=ax, color={"text": "#C44E52", "nontext": "#55A868"}, width=0.72)
    ax.set_ylabel("Mean CER")
    ax.set_xlabel("")
    ax.set_title("CER on text-region vs non-text-region occlusions", fontsize=10)
    ax.tick_params(axis="x", rotation=18, labelsize=8)
    ax.legend(title="Occlusion region", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_category.png", dpi=220)
    plt.close(fig)

    pivot = by_type.pivot(index="display", columns="occlusion_type", values="cer")
    pivot = pivot.reindex(overall["display"])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=25, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                    color="black" if value < 0.55 * pivot.values.max() else "white")
    ax.set_title("Mean CER by occlusion type", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_type.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    for _, row in overall.iterrows():
        marker = "o" if FAMILY.get(row["model"]) == "OCR" else "s"
        ax.scatter(row["latency_mean"], row["cer_macro"], s=42, marker=marker,
                   color="#4C72B0" if FAMILY.get(row["model"]) == "OCR" else "#C44E52")
        ax.annotate(row["display"], (row["latency_mean"], row["cer_macro"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax.set_xlabel("Mean latency per page (s)")
    ax.set_ylabel("Mean CER")
    ax.set_title("Accuracy vs. inference cost", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_efficiency.png", dpi=220)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    df = load_results()
    stats = dataset_statistics()
    (RESULTS_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Keep only models with a meaningful number of pages.
    counts = df["model"].value_counts()
    df = df[df["model"].isin(counts[counts >= 50].index)]

    overall = corpus_summary(df)
    by_cat = grouped_summary(df, "category")
    by_type = grouped_summary(df, "occlusion_type")
    by_density = grouped_summary(df, "occlusion_density")

    overall.to_csv(RESULTS_DIR / "summary_overall.csv", index=False)
    by_cat.to_csv(RESULTS_DIR / "summary_by_category.csv", index=False)
    by_type.to_csv(RESULTS_DIR / "summary_by_type.csv", index=False)
    by_density.to_csv(RESULTS_DIR / "summary_by_density.csv", index=False)

    examples = qualitative_examples(df)
    (RESULTS_DIR / "qualitative.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")

    make_plots(overall, by_cat, by_type, n_pages=df["sample_id"].nunique())

    payload = {
        "dataset": stats,
        "overall": overall.to_dict(orient="records"),
        "by_category": by_cat.to_dict(orient="records"),
        "by_type": by_type.to_dict(orient="records"),
        "by_density": by_density.to_dict(orient="records"),
        "counts": {k: int(v) for k, v in counts.items()},
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(overall.to_string(index=False))
    print("\nBy category:")
    print(by_cat.to_string(index=False))
    print("\nBy type (CER):")
    print(by_type.pivot(index="display", columns="occlusion_type", values="cer").to_string())
    print("\nDataset:", json.dumps(stats, indent=2)[:1200])


if __name__ == "__main__":
    main()
