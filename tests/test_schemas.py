"""Schema validation tests against Pydantic models and Draft 2020-12 JSON Schema."""

import pytest
from jsonschema import ValidationError

from receiptguard.schemas import (
    ExtractedReceipt,
    LineItem,
    OCRSummaryStats,
    PreprocessTelemetry,
    ReceiptResult,
    TimingMetrics,
    TriageDecision,
    build_receipt_json_schema,
    validate_against_schema,
)


def _sample_result() -> ReceiptResult:
    return ReceiptResult(
        source_file="receipt_001.jpg",
        ocr_backend="rapidocr",
        preprocessing_applied=True,
        extracted=ExtractedReceipt(
            vendor="99 SPEED MART SDN BHD",
            date="2026-03-14",
            raw_date="14/03/2026",
            receipt_id="INV-2026-10021",
            currency="MYR",
            subtotal=18.00,
            tax=1.08,
            total=19.08,
            line_items=[
                LineItem(
                    description="MINERAL WATER 1.5L", quantity=2.0, unit_price=2.50, amount=5.00
                ),
                LineItem(description="CAFE LATTE", quantity=1.0, unit_price=13.00, amount=13.00),
            ],
        ),
        triage=TriageDecision(
            status="AUTO_APPROVE",
            confidence_score=0.94,
            router_source="sklearn_classifier",
            reasons=[],
        ),
        telemetry=PreprocessTelemetry(
            skew_angle_deg=-3.4,
            blur_laplacian_var=245.5,
            contrast_ratio=0.78,
            foreground_density=0.09,
            noise_estimate=3.2,
            original_size=(600, 950),
            processed_size=(960, 1520),
        ),
        ocr_stats=OCRSummaryStats(
            line_count=18,
            mean_confidence=0.96,
            min_confidence=0.84,
            std_confidence=0.04,
            low_conf_line_ratio=0.0,
            raw_lines=["99 SPEED MART SDN BHD", "TOTAL RM 19.08"],
        ),
        timing_ms=TimingMetrics(
            preprocess_ms=14.2,
            ocr_ms=92.5,
            parse_ms=1.1,
            triage_ms=0.8,
            total_ms=108.6,
        ),
    )


def test_valid_receipt_result_passes_schema() -> None:
    payload = _sample_result().model_dump(mode="json")
    schema = build_receipt_json_schema()
    validate_against_schema(payload, schema=schema)


def test_invalid_date_format_rejected_by_schema() -> None:
    payload = _sample_result().model_dump(mode="json")
    payload["extracted"]["date"] = "14/03/2026"  # Must be ISO YYYY-MM-DD
    with pytest.raises(ValidationError):
        validate_against_schema(payload)
