"""Evaluation metrics for OCR character accuracy, field exact match, and latency."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) < len(b):
        a, b = b, a

    previous_row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        current_row = [i]
        for j, ch_b in enumerate(b, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if ch_a == ch_b else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row
    return previous_row[-1]


def normalize_field_text(value: Optional[str]) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"\s+", " ", value.strip().upper())
    return cleaned


def character_error_rate(reference: Optional[str], hypothesis: Optional[str]) -> float:
    ref = normalize_field_text(reference)
    hyp = normalize_field_text(hypothesis)
    if not ref and not hyp:
        return 0.0
    if not ref:
        return 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def format_amount(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.2f}"


def compute_receipt_field_metrics(
    gt_vendor: Optional[str],
    gt_date: Optional[str],
    gt_total: Optional[float],
    pred_vendor: Optional[str],
    pred_date: Optional[str],
    pred_total: Optional[float],
) -> Dict[str, float]:
    vendor_cer = character_error_rate(gt_vendor, pred_vendor)
    date_cer = character_error_rate(gt_date, pred_date)
    total_cer = character_error_rate(format_amount(gt_total), format_amount(pred_total))

    vendor_em = float(normalize_field_text(gt_vendor) == normalize_field_text(pred_vendor))
    date_em = float(normalize_field_text(gt_date) == normalize_field_text(pred_date))
    total_em = float(
        gt_total is not None and pred_total is not None and abs(gt_total - pred_total) <= 0.01
    )

    mean_cer = (vendor_cer + date_cer + total_cer) / 3.0
    all_fields_em = float(vendor_em == 1.0 and date_em == 1.0 and total_em == 1.0)

    return {
        "vendor_cer": vendor_cer,
        "date_cer": date_cer,
        "total_cer": total_cer,
        "mean_field_cer": mean_cer,
        "vendor_em": vendor_em,
        "date_em": date_em,
        "total_em": total_em,
        "all_fields_em": all_fields_em,
    }


def summarize_metrics(records: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not records:
        return {}
    keys = list(records[0].keys())
    n = float(len(records))
    return {k: sum(r[k] for r in records) / n for k in keys}


def percentile(values: Iterable[float], pct: float) -> float:
    sorted_vals: List[float] = sorted(values)
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = rank - low
    return float(sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac)
