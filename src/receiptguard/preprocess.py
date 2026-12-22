"""OpenCV document restoration and preprocessing pipeline for noisy receipt scans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from receiptguard.config import PreprocessConfig
from receiptguard.schemas import PreprocessTelemetry


@dataclass
class PreprocessOutput:
    """Artifacts and telemetry produced by the OpenCV preprocessing stage."""

    ocr_image: np.ndarray
    binary_image: np.ndarray
    deskewed_gray: np.ndarray
    telemetry: PreprocessTelemetry


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_for_ocr(image: np.ndarray, target_width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w == 0 or h == 0 or target_width <= 0:
        return image
    if w == target_width:
        return image
    scale = target_width / float(w)
    new_h = max(32, int(round(h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(image, (target_width, new_h), interpolation=interp)


def compute_image_quality(gray: np.ndarray) -> Tuple[float, float, float]:
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    p5, p95 = np.percentile(gray, [5, 95])
    contrast_ratio = float(max(0.0, (p95 - p5) / 255.0))

    median_ref = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - median_ref.astype(np.float32))
    noise_est = float(np.median(residual) * 1.4826)
    return blur_var, contrast_ratio, noise_est


def remove_uneven_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten shadows and thermal paper gradients via downsampled background division."""
    h, w = gray.shape[:2]
    small_w = max(64, w // 4)
    small_h = max(64, h // 4)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    kernel_size = max(9, (min(small_h, small_w) // 10) | 1)
    kernel_size = min(kernel_size, 25)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=4, sigmaY=4)

    background = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    safe_bg = np.maximum(background.astype(np.float32), 1.0)
    normalized = (gray.astype(np.float32) / safe_bg) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 20.0) -> float:
    """Estimate receipt text skew angle via horizontal text-line Hough projection."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Connect adjacent characters into horizontal text bars
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 3))
    dilated = cv2.dilate(inv, h_kernel, iterations=1)
    edges = cv2.Canny(dilated, 50, 150, apertureSize=3)

    min_line_len = max(30, gray.shape[1] // 8)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 360.0,
        threshold=40,
        minLineLength=min_line_len,
        maxLineGap=15,
    )

    angles = []
    weights = []
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = line
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            length = float(np.hypot(dx, dy))
            if length < min_line_len or abs(dx) < 1e-3:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            # Keep near-horizontal text line candidates only
            if -max_angle_deg <= angle <= max_angle_deg:
                angles.append(angle)
                weights.append(length)

    if len(angles) >= 3:
        order = np.argsort(angles)
        sorted_angles = np.asarray(angles)[order]
        sorted_weights = np.asarray(weights)[order]
        cum_w = np.cumsum(sorted_weights)
        median_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
        median_idx = min(median_idx, len(sorted_angles) - 1)
        return float(sorted_angles[median_idx])

    # Fallback: minAreaRect over foreground text coordinates
    coords = np.column_stack(np.where(inv > 0))
    if len(coords) < 50:
        return 0.0
    # coords are (y, x); convert to (x, y)
    xy = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(xy)
    raw_angle = float(rect[-1])
    if raw_angle < -45.0:
        raw_angle += 90.0
    elif raw_angle > 45.0:
        raw_angle -= 90.0
    if abs(raw_angle) <= max_angle_deg:
        return raw_angle
    return 0.0


def deskew_image(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    # In cv2 (counter-clockwise positive), +angle_deg corrects clockwise tilt (dy/dx > 0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    bg_fill = int(np.percentile(gray, 90))
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_fill,
    )


def apply_denoising(gray: np.ndarray, method: str, noise_est: float = 0.0) -> np.ndarray:
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoising(gray, None, h=9, templateWindowSize=7, searchWindowSize=21)
    if method == "auto":
        work = gray
        if noise_est >= 4.0:
            work = cv2.medianBlur(work, 3)
        if noise_est >= 12.0:
            work = cv2.GaussianBlur(work, (3, 3), 0.7)
        work = cv2.bilateralFilter(work, d=5, sigmaColor=42, sigmaSpace=42)
        return work
    # Default: bilateral filter preserves crisp character edges
    return cv2.bilateralFilter(gray, d=5, sigmaColor=38, sigmaSpace=38)


def remove_isolated_speckles(binary_white_bg: np.ndarray, min_area: int = 8) -> np.ndarray:
    """Remove tiny isolated dark speckles and huge border lines via connected components."""
    h, w = binary_white_bg.shape[:2]
    inv = 255 - binary_white_bg
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    cleaned_inv = np.zeros_like(inv)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        comp_w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if area < min_area:
            continue
        # Reject scan border streaks spanning > 40% height or > 92% width with huge height
        if comp_h > int(0.35 * h):
            continue
        if comp_w > int(0.92 * w) and comp_h > int(0.08 * h):
            continue
        cleaned_inv[labels == label_id] = 255
    return 255 - cleaned_inv


def adaptive_binarize_and_clean(
    gray: np.ndarray,
    block_size: int = 35,
    c_val: int = 18,
    clahe_clip_limit: float = 1.4,
    enable_morphology: bool = True,
    noise_est: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Contrast-enhance, adaptively threshold, and morphologically denoise a receipt scan."""
    valid_block = block_size if block_size % 2 == 1 else block_size + 1
    valid_block = max(15, valid_block)

    thresh_input = cv2.GaussianBlur(gray, (3, 3), 0) if noise_est >= 6.0 else gray
    otsu_t, _ = cv2.threshold(thresh_input, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    effective_c = max(c_val, int(round(16 + min(noise_est, 20.0) * 0.4)))

    binary = cv2.adaptiveThreshold(
        thresh_input,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        valid_block,
        effective_c,
    )

    # Gate out faint paper-grain triggers above global Otsu paper boundary
    paper_cutoff = min(220, int(otsu_t) + 22)
    binary = np.where(thresh_input <= paper_cutoff, binary, 255).astype(np.uint8)

    if enable_morphology:
        binary = remove_isolated_speckles(binary, min_area=10)
        # Light closing on dark ink bridges faint thermal dot-matrix stroke breaks
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        ink = 255 - binary
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
        binary = 255 - ink

    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Keep soft anti-aliased ink pixels inside clean 1px-dilated ink mask, pure white elsewhere
    ink_mask = cv2.dilate(255 - binary, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    adaptive_cleaned = np.where(ink_mask > 0, np.minimum(gray, enhanced), 255).astype(np.uint8)
    p2, p98 = np.percentile(adaptive_cleaned, [2, 98])
    if p98 > p2 + 12:
        adaptive_cleaned = np.clip(
            (adaptive_cleaned.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255
        ).astype(np.uint8)

    return binary, adaptive_cleaned


def preprocess_receipt(image: np.ndarray, config: PreprocessConfig) -> PreprocessOutput:
    orig_h, orig_w = image.shape[:2]
    gray_orig = to_grayscale(image)
    blur_var, contrast_ratio, noise_est = compute_image_quality(gray_orig)

    if not config.enabled:
        _, otsu_bin = cv2.threshold(gray_orig, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_density = float(np.mean(otsu_bin == 0))
        telemetry = PreprocessTelemetry(
            skew_angle_deg=0.0,
            blur_laplacian_var=round(blur_var, 2),
            contrast_ratio=round(contrast_ratio, 4),
            foreground_density=round(fg_density, 4),
            noise_estimate=round(noise_est, 2),
            original_size=(orig_w, orig_h),
            processed_size=(orig_w, orig_h),
        )
        ocr_bgr = cv2.cvtColor(gray_orig, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        return PreprocessOutput(
            ocr_image=ocr_bgr,
            binary_image=otsu_bin,
            deskewed_gray=gray_orig,
            telemetry=telemetry,
        )

    resized = resize_for_ocr(gray_orig, config.target_width)

    work = resized
    if config.enable_shadow_removal:
        work = remove_uneven_illumination(work)

    _, _, post_norm_noise = compute_image_quality(work)

    if config.enable_denoise:
        work = apply_denoising(work, config.denoise_method, noise_est=post_norm_noise)

    skew_angle = 0.0
    if config.enable_deskew:
        skew_angle = estimate_skew_angle(work, max_angle_deg=config.max_skew_angle_deg)
        if abs(skew_angle) >= config.min_skew_angle_deg:
            work = deskew_image(work, skew_angle)

    if config.enable_adaptive_threshold:
        binary, adaptive_cleaned = adaptive_binarize_and_clean(
            work,
            block_size=config.adaptive_block_size,
            c_val=config.adaptive_c,
            clahe_clip_limit=config.clahe_clip_limit,
            enable_morphology=config.enable_morphology,
            noise_est=post_norm_noise,
        )
    else:
        _, binary = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive_cleaned = work

    if config.ocr_input_variant == "binary":
        selected = binary
    elif config.ocr_input_variant == "restored_gray":
        p2, p94 = np.percentile(work, [2, 94])
        if p94 > p2 + 12:
            selected = np.clip(
                (work.astype(np.float32) - p2) * (255.0 / (p94 - p2)), 0, 255
            ).astype(np.uint8)
        else:
            selected = work
    else:
        selected = adaptive_cleaned

    ocr_bgr = cv2.cvtColor(selected, cv2.COLOR_GRAY2BGR)
    proc_h, proc_w = selected.shape[:2]
    fg_density = float(np.mean(binary == 0))

    telemetry = PreprocessTelemetry(
        skew_angle_deg=round(skew_angle, 2),
        blur_laplacian_var=round(blur_var, 2),
        contrast_ratio=round(contrast_ratio, 4),
        foreground_density=round(fg_density, 4),
        noise_estimate=round(noise_est, 2),
        original_size=(orig_w, orig_h),
        processed_size=(proc_w, proc_h),
    )

    return PreprocessOutput(
        ocr_image=ocr_bgr,
        binary_image=binary,
        deskewed_gray=work,
        telemetry=telemetry,
    )
