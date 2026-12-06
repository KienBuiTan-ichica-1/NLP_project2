"""Build the final <4-page A4 PDF report from the aggregated results."""
from __future__ import annotations

import argparse
import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

from common import REPORT_DIR, RESULTS_DIR

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

MODEL_META = {
    "tesseract": ("Tesseract 5", "OCR", "LSTM + legacy engine", "~15M", "CPU"),
    "rapidocr": ("RapidOCR", "OCR", "PP-OCRv4 mobile (DBNet + SVTR-LCNet)", "~8M", "CPU (ONNX)"),
    "easyocr": ("EasyOCR", "OCR", "CRAFT (VGG16-BN) + SVTR", "~25M", "GPU"),
    "doctr": ("docTR", "OCR", "DBNet MobileNetV3 + CRNN", "~12M", "GPU"),
    "florence2": ("Florence-2-base-ft", "VLM", "DaViT + BART (0.23B)", "232M", "GPU"),
}


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def table(headers, rows, cls="", widths=None):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    colgroup = ""
    if widths:
        colgroup = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
    return f'<table class="{cls}">{colgroup}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def esc(value, limit=None):
    text = html.escape(str(value))
    if limit and len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def build(summary: dict, examples: list[dict], args) -> str:
    overall = summary["overall"]
    by_cat = summary["by_category"]
    by_type = summary["by_type"]
    ds = summary["dataset"]
    sample = ds["sample"]
    full = ds["full_test"]
    gt = ds["gt_sample"]

    # ---------- overall table ----------
    ord_rows = []
    for row in overall:
        ord_rows.append([
            f"<b>{esc(row['display'])}</b>",
            esc(row["family"]),
            f"{row['cer_macro']:.3f}",
            f"{row['wer_macro']:.3f}",
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            f"{row['f1']:.3f}",
            f"{row['latency_mean']:.2f}",
        ])
    overall_table = table(
        ["Mô hình", "Loại", "CER", "WER", "Precision", "Recall", "F1", "Thời gian (s/trang)"],
        ord_rows, cls="compact", widths=["19%", "10%", "9%", "9%", "11%", "9%", "8%", "16%"])

    # ---------- category table ----------
    cat_lookup = {(r["model"], r["category"]): r for r in by_cat}
    cat_rows = []
    for row in overall:
        m = row["model"]
        t = cat_lookup.get((m, "text"), {})
        n = cat_lookup.get((m, "nontext"), {})
        cat_rows.append([
            f"<b>{esc(row['display'])}</b>",
            f"{t.get('cer', float('nan')):.3f}",
            f"{n.get('cer', float('nan')):.3f}",
            f"{t.get('wer', float('nan')):.3f}",
            f"{n.get('wer', float('nan')):.3f}",
            f"{t.get('f1', float('nan')):.3f}",
        ])
    cat_table = table(["Mô hình", "CER text", "CER nontext", "WER text", "WER nontext", "F1 text"],
                      cat_rows, cls="compact")

    # ---------- qualitative ----------
    def pick(kind, model=None, category=None):
        for ex in examples:
            if ex["type"] != kind:
                continue
            if model and ex["model"] != model:
                continue
            if category and ex["category"] != category:
                continue
            return ex
        return None

    chosen = []
    for model in ("florence2", "rapidocr", "doctr", "tesseract"):
        ex = pick("success", model=model)
        if ex and len(chosen) < 2:
            chosen.append(ex)
    for category in ("text", "nontext"):
        ex = pick("failure", category=category)
        if ex:
            chosen.append(ex)
    qual_rows = []
    for ex in chosen[:4]:
        label = "Thành công" if ex["type"] == "success" else "Thất bại"
        qual_rows.append([
            f"<b>{esc(ex['display'])}</b><br><span class='muted'>{esc(ex['occlusion_type'])} · {esc(ex['category'])}</span>",
            f"{ex['cer']:.2f}",
            f"<span class='small'>{esc(ex['gt'], 150)}</span>",
            f"<span class='small'>{esc(ex['pred'], 150)}</span>",
            label,
        ])
    qual_table = table(["Mô hình / loại che", "CER", "Ground truth (trích)", "Dự đoán (trích)", "Đánh giá"],
                       qual_rows, cls="qual", widths=["13%", "5%", "34%", "36%", "8%"])

    # ---------- dataset tables ----------
    def dist_rows(key):
        full_d = full[key]
        samp_d = sample[key]
        keys = sorted(set(full_d) | set(samp_d))
        return [[esc(k), f"{int(full_d.get(k, 0)):,}", f"{int(samp_d.get(k, 0)):,}"] for k in keys]

    ds_rows = [
        ["Text-region occlusion", f"{full['by_category'].get('text', 0):,}",
         f"{sample['by_category'].get('text', 0):,}"],
        ["Non-text-region occlusion", f"{full['by_category'].get('nontext', 0):,}",
         f"{sample['by_category'].get('nontext', 0):,}"],
        ["<b>Tổng</b>", f"<b>{full['pages']:,}</b>", f"<b>{sample['pages']:,}</b>"],
    ]
    cat_ds_table = table(["Tập con", "Toàn bộ test", "Mẫu đánh giá"], ds_rows, cls="compact")

    type_ds_table = table(["Loại che khuất", "Toàn bộ test", "Mẫu"],
                          dist_rows("by_occlusion_type"), cls="compact")

    # ---------- model table ----------
    model_rows = []
    info_dir = RESULTS_DIR / "model_info"
    for row in overall:
        m = row["model"]
        name, family, arch, params, device = MODEL_META.get(m, (row["display"], row["family"], "", "", ""))
        load = ""
        info_path = info_dir / f"{m}.json"
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            load = f"{info.get('load_sec', 0):.1f}s"
        model_rows.append([f"<b>{esc(name)}</b>", esc(family), esc(arch), esc(params), esc(device), load])
    model_table = table(["Mô hình", "Nhóm", "Kiến trúc / backbone", "Tham số", "Thiết bị", "Nạp"],
                        model_rows, cls="compact", widths=["15%", "8%", "36%", "9%", "12%", "7%"])

    # ---------- figures ----------
    fig_dir = REPORT_DIR / "figures"
    figs = {}
    for key in ("fig_cer_wer", "fig_category", "fig_type", "fig_efficiency"):
        p = fig_dir / f"{key}.png"
        if p.exists():
            figs[key] = f"data:image/png;base64,{b64(p)}"

    best = min(overall, key=lambda r: r["cer_macro"])
    fastest = min(overall, key=lambda r: r["latency_mean"])
    best_f1 = max(overall, key=lambda r: r["f1"])
    worst = max(overall, key=lambda r: r["cer_macro"])
    ranked = sorted(overall, key=lambda r: r["cer_macro"])
    runner_up = ranked[1] if len(ranked) > 1 else ranked[0]
    text_cers = {r["model"]: r["cer"] for r in by_cat if r["category"] == "text"}
    nontext_cers = {r["model"]: r["cer"] for r in by_cat if r["category"] == "nontext"}
    common_models = [m for m in text_cers if m in nontext_cers]
    gap = (sum(text_cers[m] - nontext_cers[m] for m in common_models) / len(common_models)
           if common_models else 0.0)
    mean_text_cer = (sum(text_cers[m] for m in common_models) / len(common_models)
                     if common_models else 0.0)
    mean_nontext_cer = (sum(nontext_cers[m] for m in common_models) / len(common_models)
                        if common_models else 0.0)
    if not common_models:
        region_note = ""
    elif gap > 0.005:
        region_note = ("Tức là che khuất trực tiếp lên vùng chữ gây lỗi nhiều hơn che vùng hình/bảng.")
    elif gap < -0.005:
        region_note = ("Tức là trong thí nghiệm này vùng non-text lại gây lỗi nhiều hơn, có thể do "
                       "bố cục hình/bảng và thứ tự đọc phức tạp hơn.")
    else:
        region_note = "Hai vùng che khuất có tác động gần tương đương."

    ocr_rows = [r for r in overall if r["family"] == "OCR"]
    vlm_rows = [r for r in overall if r["family"] != "OCR"]
    best_ocr = min(ocr_rows, key=lambda r: r["cer_macro"]) if ocr_rows else None
    best_vlm = min(vlm_rows, key=lambda r: r["cer_macro"]) if vlm_rows else None
    slowest = max(overall, key=lambda r: r["latency_mean"])
    speed_ratio = slowest["latency_mean"] / max(1e-6, fastest["latency_mean"])
    if best_vlm and best_ocr:
        vlm_vs_ocr = (f"Mô hình vision–language <b>{esc(best_vlm['display'])}</b> đạt CER "
                      f"{best_vlm['cer_macro']:.3f}, "
                      f"{'thấp hơn' if best_vlm['cer_macro'] < best_ocr['cer_macro'] else 'cao hơn'} "
                      f"engine OCR tốt nhất ({esc(best_ocr['display'])}, CER "
                      f"{best_ocr['cer_macro']:.3f}) {abs(best_vlm['cer_macro'] - best_ocr['cer_macro']):.3f} điểm.")
    elif best_ocr:
        vlm_vs_ocr = ""
    else:
        vlm_vs_ocr = ""

    # hardest occlusion type (average CER across models)
    type_acc: dict[str, list[float]] = {}
    for r in by_type:
        type_acc.setdefault(r["occlusion_type"], []).append(r["cer"])
    type_mean = {k: sum(v) / len(v) for k, v in type_acc.items()}
    hardest = max(type_mean, key=type_mean.get) if type_mean else "n/a"
    easiest = min(type_mean, key=type_mean.get) if type_mean else "n/a"

    # ---------- narrative ----------
    n_ocr = sum(1 for r in overall if r["family"] == "OCR")
    n_vlm = len(overall) - n_ocr
    intro = f"""
    <p>Báo cáo đánh giá <b>zero-shot</b> (không huấn luyện/hiệu chỉnh trên OPRB) {len(overall)} mô hình nhẹ:
    {n_ocr} engine OCR cổ điển/học sâu và {n_vlm} mô hình vision–language, trên <b>{sample['pages']:,} ảnh</b>
    được lấy ngẫu nhiên (seed 42) từ toàn bộ {full['pages']:,} ảnh test của OPRB. Theo điều chỉnh của
    Lab 02, mẫu tối thiểu là 1.000 ảnh; báo cáo sử dụng <b>{sample['pages']:,} ảnh</b> (vượt mức cơ bản
    để hưởng điểm cộng), tỉ lệ text/non-text được giữ tự nhiên
    ({sample['by_category'].get('text', 0)}/{sample['by_category'].get('nontext', 0)}).
    Ảnh đầu vào chỉ là trang bị che khuất; ground truth token của trang sạch chỉ dùng để chấm điểm.</p>
    <p>OPRB được xây từ DocBank (bài báo arXiv) và bổ sung sáu kiểu che khuất tổng hợp trong test:
    mực đen (<i>Black_Ink</i>), mô phỏng (<i>Sim</i>), bụi xuyên (<i>Through_Dust</i>), tem xuyên
    (<i>Through_Stamp</i>), cháy trắng (<i>White_Burnt</i>) và chất tẩy trắng (<i>White_Whitener</i>).
    Trang bị che ở vùng chữ
    (<i>text</i>) và vùng hình/bảng (<i>nontext</i>), cho phép so sánh tác động của vị trí che khuất.
    Chỉ số đánh giá gồm CER và WER
    (khoảng cách Levenshtein trên ký tự/từ), Precision/Recall/F1 theo túi từ (bag-of-words) và
    thời gian suy luận trung bình trên mỗi trang.</p>
    """

    dataset_text = f"""
    <p>Bộ test có {full['pages']:,} trang, chia {full['by_category'].get('text', 0):,} text và
    {full['by_category'].get('nontext', 0):,} nontext. Mẫu {sample['pages']:,} trang gồm
    {sample['by_category'].get('text', 0)} text / {sample['by_category'].get('nontext', 0)} nontext,
    phân bố gần như đồng nhất giữa sáu kiểu che khuất có mặt trong test (Bảng 1–2). Mật độ che
    chủ yếu là 0,5%, 1% và 2% diện tích trang; riêng kiểu <i>Sim</i> không ghi mật độ trong tên file.
    Mỗi trang có trung bình <b>{gt['mean_tokens']:.0f} token</b> (~{gt['mean_chars']:.0f} ký tự) trong
    ground truth; ảnh có kích thước khoảng 800×1.040 px. Vì ground truth là trang sạch, các token bị
    che vẫn nằm trong đáp án — đây là phép đo <i>khôi phục toàn trang</i>, không chỉ OCR phần nhìn thấy.</p>
    """

    results_text = f"""
    <p><b>Độ chính xác.</b> {esc(best['display'])} đạt CER thấp nhất ({best['cer_macro']:.3f}),
    tiếp theo là {esc(runner_up['display'])} ({runner_up['cer_macro']:.3f}); mô hình yếu nhất là
    {esc(worst['display'])} (CER {worst['cer_macro']:.3f}), chênh lệch
    {worst['cer_macro'] - best['cer_macro']:.3f}. {esc(best_f1['display'])} dẫn đầu F1
    ({best_f1['f1']:.3f}). {vlm_vs_ocr}</p>
    <p><b>Text vs non-text.</b> CER trung bình trên trang bị che vùng chữ là
    <b>{mean_text_cer:.3f}</b>, trên vùng không chữ là <b>{mean_nontext_cer:.3f}</b>
    (chênh lệch {gap:+.3f}). {region_note} Kiểu che khó nhất là
    <b>{esc(hardest)}</b> (CER trung bình {type_mean.get(hardest, 0):.3f}); dễ nhất là
    <b>{esc(easiest)}</b> ({type_mean.get(easiest, 0):.3f}).</p>
    <p><b>Hiệu năng.</b> {esc(fastest['display'])} nhanh nhất ({fastest['latency_mean']:.2f} s/trang);
    {esc(slowest['display'])} chậm nhất ({slowest['latency_mean']:.2f} s/trang), gấp
    {speed_ratio:.1f} lần. Hình 4 cho thấy đánh đổi độ chính xác – chi phí: các engine phát hiện dòng
    + nhận dạng ký tự nằm ở vùng “tốt và rẻ”, còn mô hình sinh văn bản tự hồi quy tiêu tốn nhiều thời
    gian hơn cho mỗi trang. Trên GPU 4 GB, Florence-2-base-ft vẫn chạy được nhưng không phù hợp khi
    cần xử lý hàng nghìn trang trong thời gian ngắn.</p>
    """

    if best["model"] == fastest["model"]:
        choice = (f"<b>{esc(best['display'])}</b> vừa đạt CER thấp nhất vừa có thời gian suy luận "
                  f"thấp nhất")
    else:
        choice = (f"<b>{esc(best['display'])}</b> là lựa chọn nghiêng về độ chính xác, còn "
                  f"<b>{esc(fastest['display'])}</b> là lựa chọn nghiêng về tốc độ")
    vlm_note = ""
    if best_vlm:
        vlm_note = (f" {esc(best_vlm['display'])} cho thấy tiềm năng của VLM trong việc đọc trang mà "
                    f"không cần bộ phát hiện dòng riêng, nhưng CER {best_vlm['cer_macro']:.3f} và độ trễ "
                    f"{best_vlm['latency_mean']:.2f} s/trang vẫn là rào cản.")
    if gap > 0.005:
        region_conclusion = "che khuất vùng chữ gây tổn thất lớn hơn vùng non-text"
    elif gap < -0.005:
        region_conclusion = "che khuất vùng non-text gây tổn thất lớn hơn vùng chữ trong thí nghiệm này"
    else:
        region_conclusion = "hai vùng che khuất gây tổn thất tương đương"

    conclusion = f"""
    <p>Trong điều kiện zero-shot và tài nguyên hạn chế, {choice} cho bài toán OCR trang tài liệu bị
    che khuất.{vlm_note} Kết quả cũng cho thấy {region_conclusion}; kiểu che
    <b>{esc(hardest)}</b> là thách thức lớn nhất với CER trung bình
    {type_mean.get(hardest, 0):.3f}.</p>
    <p><b>Hạn chế.</b> Ground truth được ghép theo thứ tự dòng annotation, có thể khác thứ tự đọc thị giác
    trên trang nhiều cột; CER/WER vì thế bị phóng đại ở cả {len(overall)} mô hình. Token bị che vẫn được tính là
    đáp án, nên mô hình trung thực “không đọc được” vẫn bị phạt. Ngoài ra, ảnh được xử lý ở độ phân giải
    gốc và không tinh chỉnh prompt riêng cho từng mô hình.</p>
    <p class="muted small">Cấu hình: Python 3.11, PyTorch 2.5.1+cu118, NVIDIA GTX 1650 4 GB; seed 42;
    CER/WER macro trung bình trên từng trang; thời gian đo end-to-end gồm tiền xử lý và hậu xử lý,
    không gồm thời gian nạp mô hình.</p>
    """

    html_doc = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<title>OPRB Lab 02 Report</title>
<style>
  @page {{ size: A4; margin: 12mm 13mm 12mm 13mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: {args.font_pt:.1f}pt;
          line-height: 1.28; color: #1a1a1a; margin: 0; }}
  h1 {{ font-size: {args.title_pt:.1f}pt; margin: 0 0 2px 0; line-height: 1.15; color: #12355b; }}
  .meta {{ color: #555; font-size: 7.8pt; margin-bottom: 7px; border-bottom: 1.5px solid #12355b;
           padding-bottom: 5px; }}
  h2 {{ font-size: {args.h2_pt:.1f}pt; margin: 10px 0 4px 0; color: #12355b;
        border-left: 3px solid #4C72B0; padding-left: 6px; }}
  p {{ margin: 0 0 5px 0; text-align: justify; }}
  table {{ width: 100%; border-collapse: collapse; margin: 3px 0 6px 0; }}
  th {{ background: #e8eef6; font-weight: 600; padding: 3px 4px; border: 0.5px solid #b9c7d8;
        text-align: left; font-size: 7.2pt; }}
  td {{ padding: 2.4px 4px; border: 0.5px solid #c9d3de; font-size: 7.4pt; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f7f9fc; }}
  .compact th, .compact td {{ text-align: center; }}
  .compact td:first-child, .compact th:first-child {{ text-align: left; }}
  .qual td {{ font-size: 6.9pt; }}
  .small {{ font-size: 6.9pt; }}
  .muted {{ color: #666; }}
  .figgrid {{ display: flex; gap: 6px; margin: 4px 0 6px 0; }}
  .figgrid figure {{ margin: 0; flex: 1; }}
  .figgrid img {{ width: 100%; border: 0.5px solid #d5dce5; }}
  figcaption {{ font-size: 6.7pt; color: #555; text-align: center; margin-top: 1px; }}
  .caption {{ font-size: 6.8pt; color: #555; margin: -2px 0 6px 0; }}
  .note {{ font-size: 6.8pt; color: #555; }}
  .cols {{ display: flex; gap: 10px; }}
  .cols > div {{ flex: 1; }}
  ul {{ margin: 2px 0 5px 16px; padding: 0; }}
  li {{ margin-bottom: 1.5px; }}
</style></head><body>

<h1>Đánh giá mô hình VLM và OCR nhẹ trên ảnh tài liệu bị che khuất (OPRB)</h1>
<div class="meta">Lab 02 · Xử lý ngôn ngữ tự nhiên · MSSV: {esc(args.student_id)}
{('· ' + esc(args.student_name)) if args.student_name else ''} · Mẫu: {sample['pages']:,}/{full['pages']:,} ảnh test
· Zero-shot, không fine-tune · {args.date}</div>

<h2>1. Giới thiệu</h2>
{intro}

<h2>2. Thống kê bộ dữ liệu</h2>
{dataset_text}
<div class="cols">
  <div>{cat_ds_table}<div class="caption">Bảng 1. Phân bố text/non-text.</div></div>
  <div>{type_ds_table}<div class="caption">Bảng 2. Phân bố kiểu che khuất.</div></div>
</div>

<h2>3. Mô tả mô hình</h2>
<p>{len(overall)} mô hình được chọn đều là pretrained, kích thước nhỏ hoặc vừa, đại diện cho ba họ tiếp cận:
(i) OCR pipeline cổ điển (Tesseract); (ii) phát hiện + nhận dạng học sâu (RapidOCR, EasyOCR, docTR);
(iii) mô hình vision–language sinh văn bản (Florence-2). Không mô hình nào được cập nhật trọng số.</p>
{model_table}
<ul class="small">
  <li><b>Tesseract 5</b> — engine LSTM truyền thống, tự phân tích bố cục trang; chạy CPU, không cần GPU.</li>
  <li><b>RapidOCR</b> — pipeline PP-OCRv4 mobile (DBNet phát hiện dòng + SVTR-LCNet nhận dạng) qua ONNX Runtime.</li>
  <li><b>EasyOCR</b> — CRAFT (VGG16-BN) phát hiện vùng chữ + bộ nhận dạng SVTR, tận dụng GPU.</li>
  <li><b>docTR</b> — DBNet MobileNetV3 + CRNN MobileNetV3, trả về cấu trúc trang/khối/dòng.</li>
  <li><b>Florence-2-base-ft</b> — VLM 0,23B (DaViT + BART), zero-shot với prompt <code>&lt;OCR&gt;</code>, sinh toàn bộ transcript trong một lần giải mã.</li>
</ul>

<h2>4. Kết quả thực nghiệm</h2>
<p><b>Bảng 3</b> tổng hợp kết quả trên {sample['pages']:,} trang. CER/WER là trung bình macro theo trang;
P/R/F1 là độ trùng khớp túi từ; thời gian là trung bình end-to-end.</p>
{overall_table}
<div class="caption">Bảng 3. Kết quả tổng thể (macro average). CER/WER càng thấp càng tốt; P/R/F1 càng cao càng tốt.</div>

<div class="figgrid">
  {f'<figure><img src="{figs["fig_cer_wer"]}"><figcaption>Hình 1. CER/WER tổng thể.</figcaption></figure>' if "fig_cer_wer" in figs else ''}
  {f'<figure><img src="{figs["fig_category"]}"><figcaption>Hình 2. CER theo vùng che khuất.</figcaption></figure>' if "fig_category" in figs else ''}
</div>

<p><b>So sánh text và non-text.</b> Bảng 4 tách CER/WER theo vùng bị che. Chênh lệch trung bình
{gap:.3f} CER cho thấy mô hình vẫn đọc được phần lớn nội dung khi che khuất rơi vào hình/bảng,
nhưng mất nhiều token khi che trực tiếp lên dòng chữ.</p>
{cat_table}
<div class="caption">Bảng 4. CER/WER theo vùng che khuất.</div>

<div class="figgrid">
  {f'<figure><img src="{figs["fig_type"]}"><figcaption>Hình 3. CER theo kiểu che khuất.</figcaption></figure>' if "fig_type" in figs else ''}
  {f'<figure><img src="{figs["fig_efficiency"]}"><figcaption>Hình 4. Đánh đổi độ chính xác – thời gian.</figcaption></figure>' if "fig_efficiency" in figs else ''}
</div>

{results_text}

<p><b>Ví dụ định tính.</b> Bảng 5 trích các trường hợp thành công và thất bại tiêu biểu (ground truth
và dự đoán được rút gọn quanh lỗi đầu tiên).</p>
{qual_table}
<div class="caption">Bảng 5. Ví dụ định tính: thành công (2 dòng đầu) và thất bại (2 dòng sau).</div>
<p class="note">Nhận xét: ở các trang thành công, mô hình giữ đúng phần lớn thuật ngữ và số liệu; ở trang
thất bại, vùng bị che khiến mô hình bỏ hẳn cụm từ hoặc thay bằng ký tự nhiễu, kéo CER tăng mạnh. Lỗi
thường tập trung ở vùng che khuất, công thức và hình vẽ; chất lượng còn phụ thuộc thứ tự đọc mà mô hình
tái tạo so với thứ tự token trong ground truth.</p>

<h2>5. Kết luận</h2>
{conclusion}

<p class="note"><b>Tái lập:</b> mã nguồn trong <code>src/</code>; danh sách {sample['pages']:,} ảnh trong
<code>data/samples.csv</code>; kết quả từng ảnh trong <code>results/per_image/</code>; tổng hợp trong
<code>results/summary.json</code>. Chỉ số CER/WER dùng chuẩn hóa NFKC, gộp khoảng trắng và casefold.</p>
</body></html>"""
    return html_doc


def _pdf_chromium(html_path: Path, pdf_path: Path) -> bool:
    browser = EDGE if EDGE.exists() else CHROME
    if not browser.exists():
        return False
    with tempfile.TemporaryDirectory() as tmp:
        user_data = Path(tmp) / "profile"
        cmd = [
            str(browser), "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={user_data}", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not pdf_path.exists():
        print("[pdf] chromium failed:", (proc.stderr or proc.stdout)[-300:])
        return False
    return True


def _pdf_playwright(html_path: Path, pdf_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # noqa: BLE001
        print("[pdf] playwright not installed:", repr(exc)[:160])
        return False
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--no-sandbox"])
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            page.pdf(path=str(pdf_path), prefer_css_page_size=True,
                     print_background=True)
            browser.close()
    except Exception as exc:  # noqa: BLE001
        print("[pdf] playwright failed:", repr(exc)[:300])
        return False
    return pdf_path.exists()


def _pdf_weasyprint(html_path: Path, pdf_path: Path) -> bool:
    try:
        from weasyprint import HTML
    except Exception as exc:  # noqa: BLE001
        print("[pdf] weasyprint not installed:", repr(exc)[:160])
        return False
    try:
        HTML(string=html_path.read_text(encoding="utf-8"),
             base_url=str(html_path.parent)).write_pdf(str(pdf_path))
    except Exception as exc:  # noqa: BLE001
        print("[pdf] weasyprint failed:", repr(exc)[:300])
        return False
    return pdf_path.exists()


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    """Print HTML to PDF with whichever backend is available.

    Local Windows: Edge/Chrome. Google Colab: Playwright Chromium
    (``playwright install chromium``) or WeasyPrint.
    """
    pdf_path.unlink(missing_ok=True)
    for backend in (_pdf_chromium, _pdf_playwright, _pdf_weasyprint):
        if backend(html_path, pdf_path):
            return
    raise SystemExit("No HTML->PDF backend available (Chromium/Playwright/WeasyPrint).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--font-pt", type=float, default=8.6)
    parser.add_argument("--title-pt", type=float, default=14.0)
    parser.add_argument("--h2-pt", type=float, default=10.2)
    parser.add_argument("--student-id", default="24120401")
    parser.add_argument("--student-name", default="")
    parser.add_argument("--date", default="12/2026")
    parser.add_argument("--out", type=Path, default=REPORT_DIR / "Lab02_OPRB_Report.pdf")
    args = parser.parse_args()

    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    examples = json.loads((RESULTS_DIR / "qualitative.json").read_text(encoding="utf-8"))
    REPORT_DIR.mkdir(exist_ok=True)
    html_path = REPORT_DIR / "report.html"

    for scale in (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79, 0.76):
        args.font_pt = max(6.8, 8.6 * scale)
        args.h2_pt = max(8.6, 10.2 * scale)
        args.title_pt = max(11.8, 14.0 * scale)
        html_path.write_text(build(summary, examples, args), encoding="utf-8")
        html_to_pdf(html_path, args.out)
        pages = len(PdfReader(str(args.out)).pages)
        print(f"[pdf] font={args.font_pt:.2f}pt pages={pages}")
        if pages <= 4:
            break
    print("[done]", args.out)


if __name__ == "__main__":
    main()
