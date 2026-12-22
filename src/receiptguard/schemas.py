"""Pydantic v2 output models and JSON Schema utilities for ReceiptGuard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import jsonschema
from pydantic import BaseModel, Field

TriageStatus = Literal["AUTO_APPROVE", "REVIEW_SUGGESTED", "HUMAN_REVIEW_REQUIRED"]


class LineItem(BaseModel):
    """Single purchased line item parsed from a receipt."""

    description: str = Field(..., min_length=1, description="Item name or description.")
    quantity: float = Field(default=1.0, ge=0.0, description="Item quantity.")
    unit_price: Optional[float] = Field(default=None, ge=0.0, description="Per-unit price.")
    amount: float = Field(..., ge=0.0, description="Line total price.")


class ExtractedReceipt(BaseModel):
    """Normalized structured receipt fields."""

    vendor: Optional[str] = Field(default=None, description="Merchant or store name.")
    date: Optional[str] = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Normalized ISO-8601 receipt date (YYYY-MM-DD).",
    )
    raw_date: Optional[str] = Field(default=None, description="Original date string seen in OCR.")
    receipt_id: Optional[str] = Field(default=None, description="Invoice or receipt identifier.")
    currency: str = Field(default="MYR", description="Detected or default ISO currency code.")
    subtotal: Optional[float] = Field(default=None, ge=0.0)
    tax: Optional[float] = Field(default=None, ge=0.0)
    total: Optional[float] = Field(default=None, ge=0.0)
    line_items: List[LineItem] = Field(default_factory=list)


class PreprocessTelemetry(BaseModel):
    """Image-quality and geometry measurements collected during preprocessing."""

    skew_angle_deg: float = Field(..., description="Estimated document skew angle in degrees.")
    blur_laplacian_var: float = Field(..., ge=0.0, description="Variance of Laplacian sharpness.")
    contrast_ratio: float = Field(..., ge=0.0, description="Foreground-to-background contrast.")
    foreground_density: float = Field(..., ge=0.0, le=1.0, description="Ink pixel ratio.")
    noise_estimate: float = Field(..., ge=0.0, description="High-frequency residual noise score.")
    original_size: Tuple[int, int] = Field(..., description="(width, height) in pixels.")
    processed_size: Tuple[int, int] = Field(..., description="(width, height) in pixels.")


class TriageDecision(BaseModel):
    """Confidence routing output used to decide whether human review is required."""

    status: TriageStatus
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    router_source: Literal["sklearn_classifier", "heuristic_fallback"]
    reasons: List[str] = Field(default_factory=list)


class OCRSummaryStats(BaseModel):
    """Summary statistics from the OCR recognition step."""

    line_count: int = Field(..., ge=0)
    mean_confidence: float = Field(..., ge=0.0, le=1.0)
    min_confidence: float = Field(..., ge=0.0, le=1.0)
    std_confidence: float = Field(..., ge=0.0)
    low_conf_line_ratio: float = Field(..., ge=0.0, le=1.0)
    raw_lines: List[str] = Field(default_factory=list)


class TimingMetrics(BaseModel):
    """Per-stage CPU execution latency in milliseconds."""

    preprocess_ms: float = Field(..., ge=0.0)
    ocr_ms: float = Field(..., ge=0.0)
    parse_ms: float = Field(..., ge=0.0)
    triage_ms: float = Field(..., ge=0.0)
    total_ms: float = Field(..., ge=0.0)


class ReceiptResult(BaseModel):
    """Top-level validated JSON output for one processed receipt image."""

    schema_version: str = Field(default="1.0.0")
    source_file: str
    ocr_backend: str
    preprocessing_applied: bool
    extracted: ExtractedReceipt
    triage: TriageDecision
    telemetry: PreprocessTelemetry
    ocr_stats: OCRSummaryStats
    timing_ms: TimingMetrics


class BatchSummary(BaseModel):
    """Aggregate report emitted after processing a directory of receipts."""

    total_files: int = Field(..., ge=0)
    succeeded: int = Field(..., ge=0)
    failed: int = Field(..., ge=0)
    auto_approved: int = Field(..., ge=0)
    review_suggested: int = Field(..., ge=0)
    human_review_required: int = Field(..., ge=0)
    avg_total_ms: float = Field(..., ge=0.0)
    p95_total_ms: float = Field(..., ge=0.0)
    throughput_imgs_per_sec: float = Field(..., ge=0.0)
    results_dir: str
    triage_queue_path: str


def build_receipt_json_schema() -> Dict[str, Any]:
    """Generate the JSON Schema dictionary for ReceiptResult."""
    schema = ReceiptResult.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "ReceiptGuardOutput"
    return schema


def export_json_schema(output_path: Path) -> Path:
    """Write the ReceiptResult JSON Schema to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = build_receipt_json_schema()
    output_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return output_path


def validate_against_schema(
    payload: Dict[str, Any], schema: Optional[Dict[str, Any]] = None
) -> None:
    """Validate a parsed JSON object against the ReceiptGuard schema and Pydantic model."""
    target_schema = schema if schema is not None else build_receipt_json_schema()
    jsonschema.validate(instance=payload, schema=target_schema)
    ReceiptResult.model_validate(payload)
