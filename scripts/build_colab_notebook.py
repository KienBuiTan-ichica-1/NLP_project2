"""Generate notebooks/OPRB_Colab.ipynb (run once, commit the result)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "OPRB_Colab.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# OPRB Lab02 — Google Colab runner

Notebook này chạy đánh giá 5 mô hình nhẹ trên mẫu 3.000 ảnh (có thể tăng lên 4.000) OPRB, **resume từ checkpoint hiện có**.

**Chuẩn bị**
1. `Runtime → Change runtime type → T4 GPU`.
2. Chạy lần lượt các cell từ trên xuống.
3. Kết quả (`data/`, `results/`, `report/`) được lưu trên **Google Drive** tại `MyDrive/OPRB_Lab02`,
   nên Colab ngắt phiên vẫn chạy tiếp được.

**Cấu trúc Drive**

```
MyDrive/OPRB_Lab02/
  data/samples.csv      danh sách ảnh (bản sao để resume)
  results/per_image/    checkpoint từng mô hình
  report/               PDF cuối
```

> `data/oprb` (1.9 GB ảnh) được tải vào **đĩa local của Colab**, không nằm trên Drive:
> đọc ảnh qua Drive sẽ làm sai lệch thời gian suy luận. Chỉ `results/` và `report/`
> cần sống sót qua phiên Colab.
> Lần đầu chạy: Drive trống → notebook tự copy snapshot kết quả từ git sang Drive.
> Các lần sau: file nào có nhiều dòng hơn sẽ được giữ lại.
"""),
    md("## 1. Cấu hình"),
    code("""REPO_URL = "https://github.com/KienBuiTan-ichica-1/NLP_project2.git"
REPO_DIR = "/content/NLP_project2"
DRIVE_DIR = "/content/drive/MyDrive/OPRB_Lab02"

# 3000 = mức hiện tại; đổi thành 4000 nếu muốn lấy thêm điểm cộng.
TARGET = 3000
"""),
    md("## 2. Mount Google Drive"),
    code("""from google.colab import drive
drive.mount("/content/drive")
"""),
    md("## 3. Clone code (luôn lấy bản mới nhất)"),
    code("""import os, shutil, subprocess

RESET_REPO = True  # xoá checkout cũ; dữ liệu/kết quả trên Drive vẫn an toàn
if os.path.isdir(REPO_DIR) and RESET_REPO:
    shutil.rmtree(REPO_DIR)
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)

os.chdir(REPO_DIR)
print("repo:", os.getcwd())
"""),
    md("## 4. Nối `results/` + `report/` vào Drive (data giữ local)"),
    code("""import subprocess, sys

subprocess.run([sys.executable, "src/colab_bootstrap.py",
                "--repo", REPO_DIR, "--drive", DRIVE_DIR], check=True)
"""),
    md("""## 5. Cài môi trường

Mất khoảng 5–10 phút. **Không pin torch/torchvision**: dùng bản CUDA có sẵn của Colab.
Pin cứng (`torch==2.5.1`, `torchvision==0.20.1`) dễ lỗi
`No matching distribution` khi ảnh Colab đổi phiên bản Python. Mọi lệnh pip dùng
`sys.executable` để chắc chắn cài đúng interpreter của kernel."""),
    code("""import importlib.util, subprocess, sys

print("python:", sys.version.split()[0])
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "pip"], check=False)

# 1) Tesseract + font tiếng Việt cho PDF
!apt-get -qq update
!apt-get -qq install -y tesseract-ocr tesseract-ocr-eng fonts-noto-core > /dev/null

# 2) torch: dùng bản có sẵn; chỉ cài nếu runtime thật sự thiếu
if importlib.util.find_spec("torch") is None:
    print("torch not found -> installing from PyPI")
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "torch", "torchvision"], check=True)
else:
    print("torch already installed")

# 3) Các thư viện còn lại (không kéo theo torch/torchvision)
pkgs = ["transformers==4.46.3", "huggingface-hub==0.36.2", "accelerate", "timm",
        "einops", "tiktoken", "pytesseract", "pypdf", "playwright",
        "easyocr==1.7.2", "python-doctr[torch]==1.2.0"]
subprocess.run([sys.executable, "-m", "pip", "-q", "install", *pkgs], check=True)
subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
"""),
    code("""import torch, torchvision, transformers

print("torch       ", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu         ", torch.cuda.get_device_name(0))
print("torchvision ", torchvision.__version__)
print("transformers", transformers.__version__)
"""),
    md("## 5.1 Preflight — kiểm tra engine trước khi chạy dài"),
    code("""# Import từng engine một lần để lỗi cài đặt lộ ra ngay, không phải sau 1 giờ chạy.
import importlib
for mod in ["pytesseract", "easyocr", "doctr", "transformers", "timm", "einops", "tiktoken"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod:<24} ok   {getattr(m, '__version__', '')}")
    except Exception as exc:
        print(f"{mod:<24} FAIL {exc!r}")

import torch
if not torch.cuda.is_available():
    print("\\n[!] Không thấy GPU: Runtime -> Change runtime type -> T4 GPU rồi chạy lại cell 5.")
"""),
    code("""!tesseract --version | head -1"""),
    md("""## 6. Tải dữ liệu OPRB (1.9 GB, chỉ test split)

Nếu đã có `data/oprb` thì bước này tự bỏ qua."""),
    code("""import subprocess, sys
subprocess.run([sys.executable, "src/download_data.py"], check=True)

from pathlib import Path
for cat in ("text", "nontext"):
    print(cat, "images:", len(list(Path(f"data/oprb/test/{cat}/img").glob("*.jpg"))),
          "| gt:", len(list(Path(f"data/oprb/test/{cat}/gt").glob("*.txt"))))
"""),
    md("## 7. Mở rộng mẫu tới `TARGET` và xem tiến độ"),
    code("""import subprocess, sys
sys.path.insert(0, "src")
from common import ensure_samples

rows = ensure_samples(TARGET)
print("sample size:", len(rows))
subprocess.run([sys.executable, "src/progress.py", "--target", str(TARGET)], check=False)
"""),
    md("""## 8. Hàm chạy + bảng tiến độ

Cell **8.0** chạy toàn bộ mô hình còn thiếu và tự cập nhật bảng tiến độ mỗi 20 giây
(số trang đã xong, % hoàn thành, giây/trang, ETA). Các cell 8.1–8.5 dùng để chạy
riêng từng mô hình khi cần. Log đầy đủ nằm trong `logs/`."""),
    code("""import json, subprocess, sys, time
from pathlib import Path
from IPython.display import clear_output

def _row(model, target=None):
    target = target or TARGET
    out = subprocess.run([sys.executable, "src/progress.py", "--target", str(target), "--json"],
                         capture_output=True, text=True)
    try:
        data = json.loads(out.stdout)
    except Exception:
        return None
    for row in data["models"]:
        if row["model"] == model:
            return row
    return None

def is_complete(model, target=None):
    row = _row(model, target)
    return bool(row and row["done"] >= row["target"])

def show_progress(target=None, model=None, clear=True):
    target = target or TARGET
    cmd = [sys.executable, "src/progress.py", "--target", str(target)]
    if model:
        cmd += ["--model", model]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if clear:
        clear_output(wait=True)
    print(out.stdout or out.stderr)

def run_model(model, target=None, skip_if_done=True):
    target = target or TARGET
    if skip_if_done and is_complete(model, target):
        print(f"[skip] {model}: đã đủ {target:,} trang")
        return 0
    Path("logs").mkdir(exist_ok=True)
    log = Path("logs") / f"{model}.log"
    print(f"[{model}] starting, target={target:,}. Log: {log}")
    with log.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [sys.executable, "src/run_eval.py", "--model", model,
             "--sample-size", str(target), "--limit", str(target)],
            stdout=handle, stderr=subprocess.STDOUT,
        )
        while proc.poll() is None:
            time.sleep(20)
            show_progress(target, model)
        show_progress(target, model)
    tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
    print(f"[{model}] exit={proc.returncode}")
    print("\\n".join(tail))
    return proc.returncode

def run_all(models=("easyocr", "doctr", "florence2"), retries=1):
    for model in models:
        if is_complete(model):
            print(f"[skip] {model}: đã đủ {TARGET:,} trang")
            continue
        for attempt in range(1, retries + 2):
            print(f"=== {model}: lần chạy {attempt} ===")
            run_model(model, skip_if_done=False)
            if is_complete(model):
                break
            time.sleep(5)
    show_progress()
    print("\\nHoàn tất phần chạy mô hình. Chuyển sang mục 9 để tổng hợp và xuất PDF.")

show_progress()
"""),
    md("""### 8.0 RUN ALL — chạy mọi mô hình còn thiếu

Tesseract và RapidOCR đã/đang hoàn tất trên máy local (checkpoint đồng bộ qua Drive),
nên mặc định cell dưới chỉ chạy 3 mô hình GPU. Muốn chạy lại cả 5 trên Colab:

```python
run_all(["tesseract", "rapidocr", "easyocr", "doctr", "florence2"])
```"""),
    code("""run_all(["easyocr", "doctr", "florence2"])"""),
    md("### 8.1 EasyOCR — ~40 phút / 3.000 ảnh (T4)"),
    code("run_model(\"easyocr\")"),
    md("### 8.2 docTR — ~25 phút / 3.000 ảnh"),
    code("run_model(\"doctr\")"),
    md("""### 8.3 Florence-2 — ~2,5–3 giờ / 3.000 ảnh

Mô hình chậm nhất; nên chạy khi còn đủ thời gian phiên Colab."""),
    code("run_model(\"florence2\")"),
    md("### 8.4 RapidOCR — CPU (mặc định tắt vì đã chạy trên máy local)"),
    code("""RUN_CPU_ON_COLAB = False  # đặt True nếu muốn chạy lại RapidOCR trên Colab
if RUN_CPU_ON_COLAB:
    run_model("rapidocr")"""),
    md("### 8.5 Tesseract — CPU (mặc định tắt vì đã chạy trên máy local)"),
    code("""if RUN_CPU_ON_COLAB:
    run_model("tesseract")"""),
    md("""## 9. Tổng hợp kết quả và xuất PDF

### 9.0 Đồng bộ checkpoint mới nhất từ GitHub (tuỳ chọn)

Nếu Tesseract/RapidOCR chạy xong trên máy local **sau** khi phiên Colab bắt đầu, cell
dưới kéo CSV mới hơn từ GitHub (file nào nhiều dòng hơn thì thắng) trước khi tổng hợp."""),
    code("""import subprocess, sys
subprocess.run([sys.executable, "src/sync_from_github.py"], check=False)
"""),
    code("""import subprocess, sys
subprocess.run([sys.executable, "src/aggregate.py"], check=True)
subprocess.run([sys.executable, "src/make_report.py", "--student-id", "24120401"], check=True)
"""),
    code("""from pathlib import Path
from pypdf import PdfReader

pdf = Path("report/Lab02_OPRB_Report.pdf")
print("PDF pages:", len(PdfReader(str(pdf)).pages))
from google.colab import files
files.download(str(pdf))
"""),
    md("### 9.1 Tải checkpoint CSV về máy (tuỳ chọn)"),
    code("""import shutil
from google.colab import files

shutil.make_archive("/content/oprb_per_image", "zip", "results/per_image")
files.download("/content/oprb_per_image.zip")
"""),
    md("## 10. Kiểm tra tiến độ lần cuối"),
    code("""import subprocess, sys
subprocess.run([sys.executable, "src/progress.py", "--target", str(TARGET)], check=False)
"""),
    md("""## Ghi chú khi phiên Colab bị ngắt

1. Mở lại notebook, chạy từ **cell 2** (mount Drive) đến **cell 7**.
2. Kết quả đã nằm trên Drive; `run_model` sẽ tự bỏ qua các trang đã xong.
3. Không cần chạy lại mô hình đã hoàn thành — bảng tiến độ sẽ hiện `100%`.

Muốn tăng lên 4.000 ảnh: sửa `TARGET` ở cell 1 rồi chạy lại cell 7 và các cell mô hình.
`ensure_samples` sẽ bổ sung ảnh một cách xác định (deterministic) và giữ nguyên các dòng cũ.
"""),
]

notebook = nbf.v4.new_notebook()
notebook["cells"] = cells
notebook["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUT)
print("wrote", OUT)
