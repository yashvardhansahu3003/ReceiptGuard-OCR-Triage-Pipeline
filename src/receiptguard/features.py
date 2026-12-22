"""Feature extraction for the Scikit-learn confidence triage router."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from receiptguard.ocr_engine import OCRLine
from receiptguard.parser import ParseDiagnostics
from receiptguard.schemas import OCRSummaryStats, PreprocessTelemetry

FEATURE_NAMES: List[str] = [
    "mean_ocr_conf",
    "min_ocr_conf",
    "std_ocr_conf",
    "low_conf_line_ratio",
    "ocr_line_count",
    "blur_laplacian_var_log",
    "contrast_ratio",
    "noise_estimate",
    "abs_skew_angle_deg",
    "foreground_density",
    "has_vendor",
    "vendor_len",
    "vendor_alpha_ratio",
    "has_valid_date",
    "has_total",
    "line_item_count",
    "arithmetic_consistent",
    "relative_arithmetic_error",
    "total_candidate_ambiguity",
]


def summarize_ocr_stats(
    ocr_lines: Sequence[OCRLine], low_conf_cutoff: float = 0.75
) -> OCRSummaryStats:
    if not ocr_lines:
        return OCRSummaryStats(
            line_count=0,
            mean_confidence=0.0,
            min_confidence=0.0,
            std_confidence=0.0,
            low_conf_line_ratio=1.0,
            raw_lines=[],
        )

    confs = np.asarray([ln.confidence for ln in ocr_lines], dtype=np.float64)
    low_ratio = float(np.mean(confs < low_conf_cutoff))
    return OCRSummaryStats(
        line_count=len(ocr_lines),
        mean_confidence=round(float(np.mean(confs)), 4),
        min_confidence=round(float(np.min(confs)), 4),
        std_confidence=round(float(np.std(confs)), 4),
        low_conf_line_ratio=round(low_ratio, 4),
        raw_lines=[ln.text for ln in ocr_lines],
    )


def extract_router_features(
    ocr_stats: OCRSummaryStats,
    telemetry: PreprocessTelemetry,
    diagnostics: ParseDiagnostics,
) -> Dict[str, float]:
    ext = diagnostics.extracted
    vendor = ext.vendor or ""
    vendor_alpha = (
        sum(ch.isalpha() for ch in vendor) / float(len(vendor)) if vendor else 0.0
    )

    if ext.total and ext.total > 0:
        rel_err = min(1.0, diagnostics.arithmetic_diff / ext.total)
    else:
        rel_err = 1.0

    return {
        "mean_ocr_conf": float(ocr_stats.mean_confidence),
        "min_ocr_conf": float(ocr_stats.min_confidence),
        "std_ocr_conf": float(ocr_stats.std_confidence),
        "low_conf_line_ratio": float(ocr_stats.low_conf_line_ratio),
        "ocr_line_count": float(ocr_stats.line_count),
        "blur_laplacian_var_log": float(np.log1p(max(0.0, telemetry.blur_laplacian_var))),
        "contrast_ratio": float(telemetry.contrast_ratio),
        "noise_estimate": float(telemetry.noise_estimate),
        "abs_skew_angle_deg": float(abs(telemetry.skew_angle_deg)),
        "foreground_density": float(telemetry.foreground_density),
        "has_vendor": 1.0 if ext.vendor else 0.0,
        "vendor_len": float(len(vendor)),
        "vendor_alpha_ratio": float(vendor_alpha),
        "has_valid_date": 1.0 if diagnostics.has_valid_date else 0.0,
        "has_total": 1.0 if ext.total is not None else 0.0,
        "line_item_count": float(len(ext.line_items)),
        "arithmetic_consistent": 1.0 if diagnostics.arithmetic_consistent else 0.0,
        "relative_arithmetic_error": float(rel_err),
        "total_candidate_ambiguity": float(max(0, diagnostics.total_candidate_count - 1)),
    }


def feature_dict_to_vector(features: Dict[str, float]) -> np.ndarray:
    return np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float64)
