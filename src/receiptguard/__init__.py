"""ReceiptGuard OCR & Triage Pipeline."""

from receiptguard.config import OCRConfig, PipelineConfig, PreprocessConfig, RouterConfig
from receiptguard.pipeline import ReceiptGuardPipeline
from receiptguard.schemas import (
    BatchSummary,
    ExtractedReceipt,
    LineItem,
    ReceiptResult,
    TriageDecision,
)

__version__ = "1.0.0"

__all__ = [
    "BatchSummary",
    "ExtractedReceipt",
    "LineItem",
    "OCRConfig",
    "PipelineConfig",
    "PreprocessConfig",
    "ReceiptGuardPipeline",
    "ReceiptResult",
    "RouterConfig",
    "TriageDecision",
    "__version__",
]
