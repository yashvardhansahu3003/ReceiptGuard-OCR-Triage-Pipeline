"""Train, calibrate, and evaluate the Scikit-learn confidence triage router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from receiptguard.features import FEATURE_NAMES


def train_and_evaluate(
    features_json_path: Path,
    model_out: Path,
    metrics_out: Path,
    auto_approve_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Train candidate Scikit-learn classifiers and persist the best calibrated router."""
    rows: List[Dict[str, Any]] = json.loads(features_json_path.read_text(encoding="utf-8"))
    X = np.asarray(
        [[float(r["features"][name]) for name in FEATURE_NAMES] for r in rows],
        dtype=np.float64,
    )
    y = np.asarray([int(r["label_clean"]) for r in rows], dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidates = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        C=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=7,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=160,
            min_samples_leaf=10,
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results: Dict[str, Dict[str, float]] = {}
    best_name = ""
    best_auc = -1.0

    for name, est in candidates.items():
        aucs = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc")
        mean_auc = float(np.mean(aucs))
        cv_results[name] = {
            "cv_roc_auc_mean": round(mean_auc, 4),
            "cv_roc_auc_std": round(float(np.std(aucs)), 4),
        }
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_name = name

    base_est = candidates[best_name]
    calibrated = CalibratedClassifierCV(base_est, method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)

    probs = calibrated.predict_proba(X_test)[:, 1]
    preds_05 = (probs >= 0.50).astype(int)
    auto_mask = probs >= auto_approve_threshold
    flagged_mask = probs < auto_approve_threshold

    auto_approve_precision = (
        float(np.mean(y_test[auto_mask] == 1)) if np.any(auto_mask) else 1.0
    )
    flag_recall_on_errors = (
        float(np.mean(flagged_mask[y_test == 0])) if np.any(y_test == 0) else 1.0
    )
    cm = confusion_matrix(y_test, preds_05).tolist()

    # Fit an uncalibrated copy just to inspect feature importances when available
    base_est.fit(X_train, y_train)
    feature_importance: Dict[str, float] = {}
    if hasattr(base_est, "feature_importances_"):
        importances = base_est.feature_importances_
        feature_importance = {
            name: round(float(val), 4)
            for name, val in sorted(
                zip(FEATURE_NAMES, importances), key=lambda kv: kv[1], reverse=True
            )
        }
    elif isinstance(base_est, Pipeline) and hasattr(base_est.named_steps["clf"], "coef_"):
        coefs = np.abs(base_est.named_steps["clf"].coef_[0])
        feature_importance = {
            name: round(float(val), 4)
            for name, val in sorted(
                zip(FEATURE_NAMES, coefs), key=lambda kv: kv[1], reverse=True
            )
        }
    else:
        perm = permutation_importance(
            base_est, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc"
        )
        feature_importance = {
            name: round(float(val), 4)
            for name, val in sorted(
                zip(FEATURE_NAMES, perm.importances_mean), key=lambda kv: kv[1], reverse=True
            )
        }

    metrics = {
        "total_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "clean_positive_rate": round(float(np.mean(y)), 4),
        "selected_model": best_name,
        "cv_comparison": cv_results,
        "test_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds_05)), 4),
            "precision": round(float(precision_score(y_test, preds_05, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds_05, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds_05, zero_division=0)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
            "confusion_matrix": cm,
        },
        "triage_operating_point": {
            "auto_approve_threshold": auto_approve_threshold,
            "auto_approve_rate": round(float(np.mean(auto_mask)), 4),
            "auto_approve_precision": round(auto_approve_precision, 4),
            "error_flag_recall": round(flag_recall_on_errors, 4),
        },
        "top_features": feature_importance,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": calibrated,
            "feature_names": FEATURE_NAMES,
            "selected_model": best_name,
        },
        model_out,
    )
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ReceiptGuard Scikit-learn triage router.")
    parser.add_argument("--dataset", type=Path, default=Path("data/sroie_synthetic"))
    parser.add_argument("--model-out", type=Path, default=Path("models/triage_router.joblib"))
    parser.add_argument(
        "--metrics-out", type=Path, default=Path("models/triage_router_metrics.json")
    )
    args = parser.parse_args()

    features_path = args.dataset / "router_features.json"
    if not features_path.exists():
        raise FileNotFoundError(
            f"Missing {features_path}. Run `python scripts/run_benchmark.py` first."
        )
    train_and_evaluate(features_path, args.model_out, args.metrics_out)


if __name__ == "__main__":
    main()
