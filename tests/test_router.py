"""Unit tests for the confidence triage router and reason codes."""

from pathlib import Path

from receiptguard.config import RouterConfig
from receiptguard.features import FEATURE_NAMES
from receiptguard.router import TriageRouter


def _clean_feature_dict() -> dict:
    return {
        "mean_ocr_conf": 0.96,
        "min_ocr_conf": 0.85,
        "std_ocr_conf": 0.03,
        "low_conf_line_ratio": 0.0,
        "ocr_line_count": 20.0,
        "blur_laplacian_var_log": 5.8,
        "contrast_ratio": 0.80,
        "noise_estimate": 2.5,
        "abs_skew_angle_deg": 3.0,
        "foreground_density": 0.09,
        "has_vendor": 1.0,
        "vendor_len": 22.0,
        "vendor_alpha_ratio": 0.85,
        "has_valid_date": 1.0,
        "has_total": 1.0,
        "line_item_count": 4.0,
        "arithmetic_consistent": 1.0,
        "relative_arithmetic_error": 0.0,
        "total_candidate_ambiguity": 0.0,
    }


def test_feature_schema_matches_constants() -> None:
    feats = _clean_feature_dict()
    assert list(feats.keys()) == FEATURE_NAMES


def test_missing_required_field_forces_human_review_guardrail() -> None:
    router = TriageRouter(RouterConfig(model_path=None))
    feats = _clean_feature_dict()
    feats["has_total"] = 0.0
    decision = router.predict(feats)
    assert decision.status == "HUMAN_REVIEW_REQUIRED"
    assert "missing_total" in decision.reasons
    assert decision.router_source == "heuristic_fallback"


def test_trained_sklearn_router_loads_if_present() -> None:
    default_model = Path(__file__).resolve().parents[1] / "models" / "triage_router.joblib"
    if not default_model.exists():
        return
    router = TriageRouter(RouterConfig(model_path=default_model))
    assert router.uses_sklearn_model is True
    decision = router.predict(_clean_feature_dict())
    assert decision.router_source == "sklearn_classifier"
    assert decision.status in {"AUTO_APPROVE", "REVIEW_SUGGESTED", "HUMAN_REVIEW_REQUIRED"}
