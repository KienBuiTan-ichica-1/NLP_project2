"""Model adapters. Every adapter receives an occluded page image path and returns
the transcribed text only. Models are pretrained and frozen (zero-shot)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# Keep model downloads out of the (small) Windows user profile if desired.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _lines_from_quads(quads, texts, y_tol_ratio: float = 0.6):
    """Group detection boxes into visual lines, then order lines top->bottom.

    Boxes are 4-point polygons. Grouping uses vertical overlap so that a line
    of text is emitted once even when the detector returns word-level boxes.
    """
    items = []
    for quad, text in zip(quads, texts):
        if not str(text).strip():
            continue
        pts = np.asarray(quad, dtype=float).reshape(-1, 2)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        items.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "yc": (y1 + y2) / 2, "h": max(1.0, y2 - y1), "text": str(text)})
    if not items:
        return ""
    items.sort(key=lambda d: (d["yc"], d["x1"]))
    lines, current = [], [items[0]]
    for item in items[1:]:
        ref = current[-1]
        tol = y_tol_ratio * min(ref["h"], item["h"])
        if abs(item["yc"] - ref["yc"]) <= tol:
            current.append(item)
        else:
            lines.append(sorted(current, key=lambda d: d["x1"]))
            current = [item]
    lines.append(sorted(current, key=lambda d: d["x1"]))
    return "\n".join(" ".join(d["text"] for d in line) for line in lines)


def _load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class BaseModel:
    name = "base"
    display_name = "Base"
    family = "OCR"
    device = "cpu"

    def __init__(self) -> None:  # pragma: no cover - interface
        pass

    def predict(self, image_path: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class TesseractModel(BaseModel):
    name = "tesseract"
    display_name = "Tesseract 5 (LSTM)"
    family = "OCR"

    def __init__(self) -> None:
        import pytesseract

        candidates = [
            os.environ.get("TESSERACT_CMD", ""),
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            "tesseract",
        ]
        for candidate in candidates:
            if not candidate:
                continue
            if candidate == "tesseract" or Path(candidate).exists():
                pytesseract.pytesseract.tesseract_cmd = candidate
                break
        self.pt = pytesseract
        self.version = str(pytesseract.get_tesseract_version())

    def predict(self, image_path: str) -> str:
        image = _load_rgb(image_path).convert("L")
        return self.pt.image_to_string(image, lang="eng", config="--oem 3 --psm 3")


class RapidOCRModel(BaseModel):
    name = "rapidocr"
    display_name = "RapidOCR (PP-OCRv4, ONNX)"
    family = "OCR"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        # Recognition is much faster with batch=1 on this ONNX build (dynamic
        # sequence length triggers a very slow path for batched crops).
        self.engine = RapidOCR(rec_batch_num=1, intra_op_num_threads=8,
                               use_cls=False, det_limit_side_len=736)

    def predict(self, image_path: str) -> str:
        result, _ = self.engine(image_path)
        if not result:
            return ""
        quads = [item[0] for item in result]
        texts = [item[1] for item in result]
        return _lines_from_quads(quads, texts)


class EasyOCRModel(BaseModel):
    name = "easyocr"
    display_name = "EasyOCR (CRAFT + SVTR)"
    family = "OCR"

    def __init__(self) -> None:
        import easyocr
        import torch

        self.gpu = torch.cuda.is_available()
        self.device = "cuda" if self.gpu else "cpu"
        self.engine = easyocr.Reader(["en"], gpu=self.gpu, verbose=False)

    def predict(self, image_path: str) -> str:
        result = self.engine.readtext(image_path, detail=1, paragraph=False,
                                      batch_size=32, workers=0)
        if not result:
            return ""
        quads = [item[0] for item in result]
        texts = [item[1] for item in result]
        return _lines_from_quads(quads, texts)


class DocTRModel(BaseModel):
    name = "doctr"
    display_name = "docTR (DBNet + CRNN)"
    family = "OCR"

    def __init__(self) -> None:
        from doctr.models import ocr_predictor

        self.predictor = ocr_predictor(
            det_arch="db_mobilenet_v3_large",
            reco_arch="crnn_mobilenet_v3_small",
            pretrained=True,
            assume_straight_pages=True,
        )
        try:
            import torch

            if torch.cuda.is_available():
                self.predictor = self.predictor.cuda()
                self.device = "cuda"
        except Exception:
            pass

    def predict(self, image_path: str) -> str:
        image = np.asarray(_load_rgb(image_path))
        result = self.predictor([image])
        page = result.pages[0]
        lines = []
        for block in page.blocks:
            for line in block.lines:
                words = [w.value for w in line.words if w.value.strip()]
                if words:
                    lines.append((line.geometry[0][1], line.geometry[0][0], " ".join(words)))
        lines.sort(key=lambda t: (t[0], t[1]))
        return "\n".join(t[2] for t in lines)


class TrOCRModel(BaseModel):
    """Transformer encoder-decoder recognizer over RapidOCR line proposals."""

    name = "trocr"
    display_name = "TrOCR-base (ViT + RoBERTa)"
    family = "VLM-OCR"
    model_id = "microsoft/trocr-base-printed"

    def __init__(self, batch_size: int = 12) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from rapidocr_onnxruntime import RapidOCR

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector = RapidOCR(use_rec=False, use_cls=False, intra_op_num_threads=8)
        self.processor = TrOCRProcessor.from_pretrained(self.model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_id)
        self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.batch_size = batch_size

    def _crop(self, image: Image.Image, quad) -> Image.Image:
        pts = np.asarray(quad, dtype=float).reshape(-1, 2)
        x1, y1 = np.floor(pts.min(axis=0)).astype(int)
        x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
        pad = 2
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(image.width, x2 + pad), min(image.height, y2 + pad)
        if x2 <= x1 or y2 <= y1:
            return Image.new("RGB", (8, 8), "white")
        return image.crop((x1, y1, x2, y2))

    def predict(self, image_path: str) -> str:
        image = _load_rgb(image_path)
        quads, _ = self.detector(image_path)
        if not quads:
            return ""
        items = []
        for quad in quads:
            pts = np.asarray(quad, dtype=float).reshape(-1, 2)
            items.append((pts[:, 1].min(), pts[:, 0].min(), quad))
        items.sort(key=lambda t: (t[0], t[1]))
        crops = [self._crop(image, quad) for _, _, quad in items]
        texts: list[str] = []
        with self.torch.inference_mode():
            for start in range(0, len(crops), self.batch_size):
                batch = crops[start:start + self.batch_size]
                pixel_values = self.processor(images=batch, return_tensors="pt").pixel_values
                pixel_values = pixel_values.to(self.device)
                if self.device == "cuda":
                    pixel_values = pixel_values.half()
                ids = self.model.generate(pixel_values, max_new_tokens=64, num_beams=1,
                                          do_sample=False)
                texts.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return "\n".join(t.strip() for t in texts if t.strip())


class Florence2Model(BaseModel):
    name = "florence2"
    display_name = "Florence-2-base-ft (VLM)"
    family = "VLM"
    model_id = "microsoft/Florence-2-base-ft"

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, trust_remote_code=True, torch_dtype=dtype,
            attn_implementation="sdpa" if self.device == "cuda" else "eager",
        ).to(self.device).eval()

    def predict(self, image_path: str) -> str:
        image = _load_rgb(image_path)
        prompt = "<OCR>"
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        if self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with self.torch.inference_mode():
            generated = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=1,
                do_sample=False,
            )
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        return text.replace("</s>", "").strip()


MODEL_REGISTRY = {
    "tesseract": TesseractModel,
    "rapidocr": RapidOCRModel,
    "easyocr": EasyOCRModel,
    "doctr": DocTRModel,
    "trocr": TrOCRModel,
    "florence2": Florence2Model,
}


def create_model(name: str) -> BaseModel:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; options: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]()
