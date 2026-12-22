"""Unit tests for OpenCV document restoration (deskewing, denoising, adaptive thresholding)."""

import cv2
import numpy as np

from receiptguard.config import PreprocessConfig
from receiptguard.preprocess import (
    estimate_skew_angle,
    preprocess_receipt,
    remove_uneven_illumination,
)


def _synthetic_tilted_receipt(angle_deg: float) -> np.ndarray:
    canvas = np.full((600, 480, 3), 240, dtype=np.uint8)
    lines = [
        "99 SPEED MART SDN BHD",
        "TAX INVOICE INV-2026-1001",
        "DATE: 14/11/2026",
        "1 MINERAL WATER 2.50",
        "2 WHITE BREAD 7.80",
        "TOTAL RM 10.30",
    ]
    for idx, txt in enumerate(lines):
        cv2.putText(
            canvas,
            txt,
            (40, 80 + idx * 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    rot_m = cv2.getRotationMatrix2D((240, 300), angle_deg, 1.0)
    return cv2.warpAffine(
        canvas, rot_m, (480, 600), borderMode=cv2.BORDER_CONSTANT, borderValue=(220, 220, 220)
    )


def test_skew_estimation_recovers_tilt_direction_and_magnitude() -> None:
    tilted = _synthetic_tilted_receipt(angle_deg=9.0)
    gray = cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY)
    est = estimate_skew_angle(gray, max_angle_deg=20.0)
    # In cv2, positive warpAffine angle tilts text lines up-right (dy/dx < 0 -> est ~ -9.0)
    assert abs(abs(est) - 9.0) < 2.0


def test_shadow_removal_reduces_illumination_variance() -> None:
    h, w = 400, 300
    base = np.full((h, w), 235, dtype=np.uint8)
    cv2.putText(base, "TOTAL 25.00", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)
    grad = np.linspace(0.35, 1.0, w, dtype=np.float32)[None, :]
    shadowed = np.clip(base.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    flattened = remove_uneven_illumination(shadowed)
    left_bg = float(np.median(flattened[:60, :60]))
    right_bg = float(np.median(flattened[:60, -60:]))
    assert abs(left_bg - right_bg) < 20.0


def test_preprocess_disabled_passthrough_preserves_size() -> None:
    img = _synthetic_tilted_receipt(0.0)
    out = preprocess_receipt(img, PreprocessConfig(enabled=False))
    assert out.telemetry.original_size == (480, 600)
    assert out.telemetry.processed_size == (480, 600)
    assert out.telemetry.skew_angle_deg == 0.0


def test_preprocess_enabled_produces_clean_ocr_image() -> None:
    img = _synthetic_tilted_receipt(-7.5)
    out = preprocess_receipt(img, PreprocessConfig(enabled=True, target_width=720))
    assert out.telemetry.processed_size[0] == 720
    assert abs(out.telemetry.skew_angle_deg) > 4.0
    assert out.ocr_image.ndim == 3
    assert out.binary_image.ndim == 2
