"""Unit tests for CER, Levenshtein distance, and aggregation helpers."""

from receiptguard.metrics import (
    character_error_rate,
    compute_receipt_field_metrics,
    levenshtein_distance,
    percentile,
)


def test_levenshtein_exact_and_edits() -> None:
    assert levenshtein_distance("TOTAL", "TOTAL") == 0
    assert levenshtein_distance("", "ABC") == 3
    assert levenshtein_distance("KITTEN", "SITTING") == 3


def test_cer_normalization_and_field_metrics() -> None:
    assert character_error_rate("99 SPEED MART", "  99  speed mart ") == 0.0
    assert character_error_rate("123.45", "123.46") == 1.0 / 6.0
    assert character_error_rate("VENDOR", None) == 1.0

    m = compute_receipt_field_metrics(
        gt_vendor="AEON CO. (M) BHD",
        gt_date="2025-04-12",
        gt_total=45.90,
        pred_vendor="AEON CO. (M) BHD",
        pred_date="2025-04-12",
        pred_total=45.90,
    )
    assert m["mean_field_cer"] == 0.0
    assert m["all_fields_em"] == 1.0


def test_percentile_interpolation() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 50.0) == 30.0
    assert percentile(vals, 95.0) == 48.0
    assert percentile([], 95.0) == 0.0
