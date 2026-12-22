"""Pluggable OCR inference backends (RapidOCR/PaddleOCR ONNX, PaddleOCR, Tesseract)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from receiptguard.config import OCRConfig


@dataclass
class OCRLine:
    """Single detected text region with bounding polygon and recognition confidence."""

    text: str
    confidence: float
    bbox: List[List[float]]

    @property
    def x_min(self) -> float:
        return min(pt[0] for pt in self.bbox)

    @property
    def x_max(self) -> float:
        return max(pt[0] for pt in self.bbox)

    @property
    def y_min(self) -> float:
        return min(pt[1] for pt in self.bbox)

    @property
    def y_max(self) -> float:
        return max(pt[1] for pt in self.bbox)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


class BaseOCREngine(ABC):
    """Abstract interface for receipt OCR backends."""

    name: str

    @abstractmethod
    def recognize(self, image: np.ndarray) -> List[OCRLine]:
        """Run text detection and recognition on a BGR or grayscale image."""


class RapidOCREngine(BaseOCREngine):
    """CPU-optimized PaddleOCR ONNX inference via rapidocr-onnxruntime."""

    name = "rapidocr"

    def __init__(self, config: OCRConfig) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.config = config
        self._engine = RapidOCR(
            use_angle_cls=config.use_angle_cls,
            intra_op_num_threads=config.cpu_threads,
            inter_op_num_threads=1,
        )

    def recognize(self, image: np.ndarray) -> List[OCRLine]:
        result, _ = self._engine(image)
        if not result:
            return []
        lines: List[OCRLine] = []
        for item in result:
            bbox, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text or score < self.config.min_line_confidence:
                continue
            norm_box = [[float(pt[0]), float(pt[1])] for pt in bbox]
            lines.append(OCRLine(text=text, confidence=score, bbox=norm_box))
        lines.sort(key=lambda ln: (ln.y_center, ln.x_min))
        return lines


class PaddleOCREngine(BaseOCREngine):
    """Optional native PaddleOCR backend when paddleocr is installed."""

    name = "paddle"

    def __init__(self, config: OCRConfig) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "paddleocr is not installed. Install optional extra `pip install .[paddle]` "
                "or use default `rapidocr` backend."
            ) from exc

        self.config = config
        self._engine = PaddleOCR(
            use_angle_cls=config.use_angle_cls,
            lang="en",
            show_log=False,
        )

    def recognize(self, image: np.ndarray) -> List[OCRLine]:
        raw = self._engine.ocr(image, cls=self.config.use_angle_cls)
        if not raw or not raw[0]:
            return []
        lines: List[OCRLine] = []
        for item in raw[0]:
            bbox = [[float(pt[0]), float(pt[1])] for pt in item[0]]
            text = str(item[1][0]).strip()
            score = float(item[1][1])
            if not text or score < self.config.min_line_confidence:
                continue
            lines.append(OCRLine(text=text, confidence=score, bbox=bbox))
        lines.sort(key=lambda ln: (ln.y_center, ln.x_min))
        return lines


class TesseractOCREngine(BaseOCREngine):
    """Optional Tesseract OCR backend via pytesseract."""

    name = "tesseract"

    def __init__(self, config: OCRConfig) -> None:
        try:
            import pytesseract
        except ImportError as exc:
            raise RuntimeError(
                "pytesseract is not installed. Install with `pip install .[tesseract]`."
            ) from exc
        self.config = config
        self._pytesseract = pytesseract

    def recognize(self, image: np.ndarray) -> List[OCRLine]:
        from pytesseract import Output

        data = self._pytesseract.image_to_data(
            image,
            config="--psm 6",
            output_type=Output.DICT,
        )
        n = len(data["text"])
        lines: List[OCRLine] = []
        for idx in range(n):
            text = str(data["text"][idx]).strip()
            conf_raw = float(data["conf"][idx])
            if not text or conf_raw < 0:
                continue
            conf = max(0.0, min(1.0, conf_raw / 100.0))
            if conf < self.config.min_line_confidence:
                continue
            x = float(data["left"][idx])
            y = float(data["top"][idx])
            w = float(data["width"][idx])
            h = float(data["height"][idx])
            bbox = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
            lines.append(OCRLine(text=text, confidence=conf, bbox=bbox))
        lines.sort(key=lambda ln: (ln.y_center, ln.x_min))
        return lines


def build_ocr_engine(config: OCRConfig) -> BaseOCREngine:
    """Instantiate the configured OCR backend."""
    backend = config.backend.lower()
    if backend == "rapidocr":
        return RapidOCREngine(config)
    if backend == "paddle":
        return PaddleOCREngine(config)
    if backend == "tesseract":
        return TesseractOCREngine(config)
    raise ValueError(f"Unsupported OCR backend: {config.backend!r}")


def group_lines_into_rows(
    lines: Sequence[OCRLine], y_tolerance_ratio: float = 0.55
) -> List[Tuple[str, float, List[OCRLine]]]:
    """Merge horizontal OCR detections on the same receipt row into left-to-right strings."""
    if not lines:
        return []

    sorted_lines = sorted(lines, key=lambda ln: (ln.y_center, ln.x_min))
    heights = sorted(ln.height for ln in sorted_lines)
    median_h = heights[len(heights) // 2]
    tol = max(6.0, median_h * y_tolerance_ratio)

    rows: List[List[OCRLine]] = []
    current_row: List[OCRLine] = [sorted_lines[0]]
    current_y = sorted_lines[0].y_center

    for line in sorted_lines[1:]:
        if abs(line.y_center - current_y) <= tol:
            current_row.append(line)
            current_y = sum(item.y_center for item in current_row) / len(current_row)
        else:
            rows.append(current_row)
            current_row = [line]
            current_y = line.y_center
    rows.append(current_row)

    merged: List[Tuple[str, float, List[OCRLine]]] = []
    for row in rows:
        row.sort(key=lambda ln: ln.x_min)
        row_text = " ".join(ln.text for ln in row).strip()
        row_conf = sum(ln.confidence for ln in row) / len(row)
        merged.append((row_text, row_conf, row))
    return merged
