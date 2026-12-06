# Lab 02 — Evaluating lightweight VLM/OCR models on occluded documents (OPRB)

Zero-shot evaluation of five lightweight recognizers on **3,000 randomly sampled pages**
from the OPRB test split (6,000 text-region + 3,000 non-text-region occlusions).
No model is trained or fine-tuned on OPRB.

## Model panel

| # | Model | Family | Backbone / approach | Params | Device |
|---|-------|--------|---------------------|--------|--------|
| 1 | Tesseract 5 | OCR | LSTM + legacy engine, page segmentation | ~15M | CPU |
| 2 | RapidOCR | OCR | PP-OCRv4 mobile: DBNet + SVTR-LCNet (ONNX) | ~8M | CPU |
| 3 | EasyOCR | OCR | CRAFT (VGG16-BN) + SVTR recognizer | ~25M | GPU |
| 4 | docTR | OCR | DBNet MobileNetV3 + CRNN MobileNetV3 | ~12M | GPU |
| 5 | Florence-2-base-ft | VLM | DaViT encoder + BART decoder, `<OCR>` task | 232M | GPU |

## Dataset

* `kpurkayastha/OPRB` — test split only.
* Inputs: `test/{text,nontext}/img/*.jpg` (occluded pages).
* References: `test/{text,nontext}/gt/*.txt` (clean-page token annotations, evaluation only).
* Sample: 3,000 pages drawn uniformly at random from the 9,000 test pages
  (`seed = 42`), giving 1,996 text / 1,004 non-text pages (a 2,000-page base
  sample plus a 1,000-page extension for bonus credit).
* Clean images (`img_gt/`) and occluded annotations (`annots/`) are never downloaded
  or passed to the models.

The released OPRB annotation files contain **10 tab-separated fields**
(`token`, 7 geometry numbers, `font`, `category`), not 11 as the dataset card states.
`src/common.py` therefore accepts rows with at least 9 fields; the reference notebook's
`>= 11` check silently produces empty ground truth on this release.

## Metrics

* **CER / WER** — Levenshtein edit distance on characters / words, normalised by the
  reference length. Macro average over pages (matching the reference notebook).
* **Token Precision / Recall / F1** — order-insensitive bag-of-words overlap.
* **Latency** — end-to-end seconds per page (image load, detection, recognition,
  post-processing), measured after a warm-up page; model loading excluded.
* Normalisation: NFKC, whitespace collapse, casefold.

## Layout

```
data/
  oprb/test/{text,nontext}/{img,gt}/     downloaded test data
  samples.csv                             evaluated page list (3,000 rows)
src/
  download_data.py                        download + flat extraction
  common.py                               dataset index, sampling, GT parsing, metrics
  models.py                               five model adapters
  run_eval.py                             per-model inference + checkpointing
  aggregate.py                            summaries, plots, qualitative examples
  make_report.py                          HTML -> A4 PDF (< 4 pages)
scripts/
  run_cpu.ps1, run_gpu.ps1                batch runners
results/
  per_image/<model>.csv                   one row per page (transcript + metrics)
  summary_overall.csv, summary_by_*.csv
  dataset_stats.json, qualitative.json, model_info/
report/
  Lab02_OPRB_Report.pdf                   final submission
  report.html, figures/
```

## Reproduce

```powershell
python -m pip install -r requirements.txt
python src/download_data.py
python src/run_eval.py --model tesseract --sample-size 3000 --limit 3000
python src/run_eval.py --model rapidocr  --sample-size 3000 --limit 3000
python src/run_eval.py --model easyocr   --sample-size 3000 --limit 3000
python src/run_eval.py --model doctr     --sample-size 3000 --limit 3000
python src/run_eval.py --model florence2 --sample-size 3000 --limit 3000
python src/aggregate.py
python src/make_report.py --student-id 24120401
```

Every runner checkpoints after each page and resumes automatically, so an interrupted
run can simply be restarted.

## Google Colab

`notebooks/OPRB_Colab.ipynb` runs the same pipeline on Colab: clone → mount Drive →
install → download OPRB → run the models with a live progress table → aggregate →
export PDF.

Drive is **optional but recommended**: only `results/` and `report/` are symlinked into
`MyDrive/OPRB_Lab02`, so checkpoints survive a dead session. `data/oprb` stays on the
local Colab disk because reading 9,000 JPEGs through the Drive FUSE mount would inflate
the measured latency. `src/colab_bootstrap.py` keeps whichever checkpoint CSV has more
completed rows, so local and Colab runs merge safely. Without mounting Drive, skip
cell 4 and the notebook keeps everything in `/content` (lost when the runtime dies).

Progress at any time:

```powershell
python src/progress.py            # table: done / target, s/page, ETA
python src/progress.py --json     # machine-readable
```

## Hardware

AMD Ryzen 5 5600H, 12 threads; NVIDIA GTX 1650 4 GB; Windows 11; Python 3.11;
PyTorch 2.5.1+cu118; Transformers 4.46.3.

> **Windows Smart App Control** can block PyTorch's unsigned DLLs
> (`OSError: [WinError 4551] ... asmjit.dll`). The CPU models keep working because
> `run_eval.py` treats torch as optional; the GPU models then need Colab (or Smart App
> Control turned off). This is an OS policy, not a project dependency issue.
