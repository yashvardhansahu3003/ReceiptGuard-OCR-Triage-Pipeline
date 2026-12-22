"""Scikit-learn confidence router for flagging low-certainty receipt scans."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from receiptguard.config import RouterConfig
from receiptguard.features import FEATURE_NAMES, feature_dict_to_vector
from receiptguard.schemas import TriageDecision, TriageStatus


def collect_reason_codes(features: Dict[str, float]) -> List[str]:
    reasons: List[str] = []
    if features["has_vendor"] < 0.5:
        reasons.append("missing_vendor")
    if features["has_valid_date"] < 0.5:
        reasons.append("missing_or_invalid_date")
    if features["has_total"] < 0.5:
        reasons.append("missing_total")
    if features["mean_ocr_conf"] < 0.80:
        reasons.append("low_mean_ocr_confidence")
    if features["low_conf_line_ratio"] > 0.25:
        reasons.append("high_ratio_low_conf_lines")
    if features["blur_laplacian_var_log"] < 4.5:
        reasons.append("blurry_scan")
    if features["noise_estimate"] > 10.0:
        reasons.append("elevated_image_noise")
    if features["abs_skew_angle_deg"] > 12.0:
        reasons.append("severe_document_skew")
    if features["line_item_count"] > 0 and features["arithmetic_consistent"] < 0.5:
        reasons.append("line_item_total_mismatch")
    if features["total_candidate_ambiguity"] >= 1.0:
        reasons.append("ambiguous_total_candidates")
    if features["ocr_line_count"] < 5:
        reasons.append("sparse_ocr_output")
    return reasons


class TriageRouter:
    """Routes receipts to AUTO_APPROVE, REVIEW_SUGGESTED, or HUMAN_REVIEW_REQUIRED."""

    def __init__(self, config: RouterConfig) -> None:
        self.config = config
        self._model: Optional[Any] = None
        self._feature_names: List[str] = list(FEATURE_NAMES)
        self._load_model_if_available(config.model_path)

    def _load_model_if_available(self, model_path: Optional[Path]) -> None:
        if model_path is None or not Path(model_path).exists():
            self._model = None
            return
        bundle = joblib.load(model_path)
        if isinstance(bundle, dict) and "model" in bundle:
            self._model = bundle["model"]
            self._feature_names = list(bundle.get("feature_names", FEATURE_NAMES))
        else:
            self._model = bundle

    @property
    def uses_sklearn_model(self) -> bool:
        return self._model is not None

    def _heuristic_score(self, features: Dict[str, float]) -> float:
        score = 0.45 * features["mean_ocr_conf"] + 0.15 * features["min_ocr_conf"]
        score += 0.15 * features["has_vendor"]
        score += 0.10 * features["has_valid_date"]
        score += 0.10 * features["has_total"]
        score += 0.05 * features["arithmetic_consistent"]
        if features["ocr_line_count"] < 5:
            score -= 0.25
        if features["blur_laplacian_var_log"] < 4.0:
            score -= 0.15
        return float(np.clip(score, 0.0, 1.0))

    def predict(self, features: Dict[str, float]) -> TriageDecision:
        reasons = collect_reason_codes(features)
        missing_required = (
            features["has_vendor"] < 0.5
            or features["has_valid_date"] < 0.5
            or features["has_total"] < 0.5
        )

        if self._model is not None:
            vec = np.asarray(
                [features[name] for name in self._feature_names], dtype=np.float64
            ).reshape(1, -1)
            prob_clean = float(self._model.predict_proba(vec)[0, 1])
            source = "sklearn_classifier"
        else:
            vec = feature_dict_to_vector(features)
            _ = vec  # keeps signature aligned
            prob_clean = self._heuristic_score(features)
            source = "heuristic_fallback"

        # Hard safety guardrail: never auto-approve when a mandatory field is missing
        if missing_required:
            prob_clean = min(prob_clean, self.config.review_suggested_threshold - 0.05)

        if prob_clean >= self.config.auto_approve_threshold:
            status: TriageStatus = "AUTO_APPROVE"
        elif prob_clean >= self.config.review_suggested_threshold:
            status = "REVIEW_SUGGESTED"
        else:
            status = "HUMAN_REVIEW_REQUIRED"

        return TriageDecision(
            status=status,
            confidence_score=round(prob_clean, 4),
            router_source=source,
            reasons=reasons,
        )
