"""Smoke-test locally installed OCR engines on a synthetic document image."""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp"
TMP.mkdir(exist_ok=True)


def make_image() -> Path:
    img = Image.new("RGB", (1100, 500), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)
    lines = [
        "Attention Is All You Need",
        "The dominant sequence transduction models are based on complex",
        "recurrent or convolutional neural networks. We propose a new",
        "simple network architecture, the Transformer, based solely on",
        "attention mechanisms. Experiments show state of the art results.",
    ]
    y = 40
    for line in lines:
        draw.text((50, y), line, fill="black", font=font)
        y += 70
    draw.rectangle([500, 170, 760, 240], fill=(20, 20, 20))
    draw.line([80, 300, 900, 300], fill=(120, 120, 120), width=12)
    path = TMP / "sample.png"
    img.save(path)
    return path


def run_tesseract(path: Path) -> str:
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    return pytesseract.image_to_string(Image.open(path), lang="eng", config="--psm 3")


def run_rapidocr(path: Path) -> str:
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    result, _ = engine(str(path))
    return "\n".join(x[1] for x in (result or []))


def run_paddleocr(path: Path) -> str:
    from paddleocr import PaddleOCR

    engine = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
    result = engine.ocr(str(path), cls=False)
    lines = []
    for page in result or []:
        for box, (text, score) in page or []:
            lines.append(text)
    return "\n".join(lines)


def run_easyocr(path: Path) -> str:
    import easyocr

    engine = easyocr.Reader(["en"], gpu=False, verbose=False)
    result = engine.readtext(str(path), detail=0, paragraph=True)
    return "\n".join(result)


def bench(name: str, fn, path: Path) -> None:
    t0 = time.perf_counter()
    try:
        text = fn(path)
        dt = time.perf_counter() - t0
        print(f"\n=== {name} ({dt:.2f}s) ===")
        print(text[:800])
    except Exception as exc:  # noqa: BLE001
        print(f"\n=== {name} FAILED: {exc!r}")


if __name__ == "__main__":
    p = make_image()
    print("image:", p)
    bench("tesseract", run_tesseract, p)
    bench("rapidocr", run_rapidocr, p)
    bench("paddleocr", run_paddleocr, p)
    bench("easyocr", run_easyocr, p)
