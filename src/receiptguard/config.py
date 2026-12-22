"""Configuration dataclasses for ReceiptGuard preprocessing, OCR, and triage."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "triage_router.joblib"
DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "schemas" / "receipt_output.schema.json"
)


@dataclass
class PreprocessConfig:
    """Parameters controlling OpenCV document restoration and thresholding."""

    enabled: bool = True
    target_width: int = 760
    enable_shadow_removal: bool = True
    enable_deskew: bool = True
    max_skew_angle_deg: float = 20.0
    min_skew_angle_deg: float = 0.4
    enable_denoise: bool = True
    denoise_method: Literal["bilateral", "median", "nlmeans", "auto"] = "auto"
    enable_adaptive_threshold: bool = True
    adaptive_block_size: int = 35
    adaptive_c: int = 18
    enable_morphology: bool = True
    clahe_clip_limit: float = 1.4
    ocr_input_variant: Literal["adaptive_cleaned", "binary", "restored_gray"] = "restored_gray"


@dataclass
class OCRConfig:
    """Parameters for the OCR inference backend."""

    backend: Literal["rapidocr", "paddle", "tesseract"] = "rapidocr"
    min_line_confidence: float = 0.30
    use_angle_cls: bool = False
    cpu_threads: int = 2


@dataclass
class RouterConfig:
    """Parameters for the Scikit-learn confidence triage router."""

    model_path: Optional[Path] = DEFAULT_MODEL_PATH
    auto_approve_threshold: float = 0.80
    review_suggested_threshold: float = 0.50


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating preprocessing, OCR, and triage."""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    workers: int = 1
