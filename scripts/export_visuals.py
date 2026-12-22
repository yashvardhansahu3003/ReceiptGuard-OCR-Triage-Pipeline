"""Generate static benchmark charts and the interactive GitHub Pages dashboard under docs/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from receiptguard.config import PipelineConfig
from receiptguard.pipeline import ReceiptGuardPipeline
from receiptguard.preprocess import preprocess_receipt, remove_uneven_illumination, to_grayscale


def _plot_cer_benchmark(bench: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    profiles = ["mild", "moderate", "heavy", "severe", "overall"]
    labels = ["Mild\n(n=120)", "Moderate\n(n=287)", "Heavy\n(n=155)", "Severe\n(n=78)", "Overall\n(n=640)"]

    raw_vals = [
        bench["profile_breakdown"][p]["raw_mean_field_cer"] * 100.0 for p in profiles[:-1]
    ] + [bench["raw_baseline"]["mean_field_cer"] * 100.0]
    cv_vals = [
        bench["profile_breakdown"][p]["pipeline_mean_field_cer"] * 100.0 for p in profiles[:-1]
    ] + [bench["opencv_pipeline"]["mean_field_cer"] * 100.0]
    reductions = [
        bench["profile_breakdown"][p]["cer_reduction_pct"] for p in profiles[:-1]
    ] + [bench["cer_relative_reduction_pct"]]

    x = np.arange(len(labels))
    w = 0.36
    bars_raw = ax1.bar(x - w / 2, raw_vals, width=w, color="#94a3b8", label="Raw OCR Baseline")
    bars_cv = ax1.bar(x + w / 2, cv_vals, width=w, color="#0f766e", label="OpenCV Restored Pipeline")

    for i, (b_raw, b_cv, red) in enumerate(zip(bars_raw, bars_cv, reductions)):
        ax1.text(
            b_raw.get_x() + b_raw.get_width() / 2,
            b_raw.get_height() + 1.4,
            f"{raw_vals[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
            fontweight="bold",
        )
        ax1.text(
            b_cv.get_x() + b_cv.get_width() / 2,
            b_cv.get_height() + 1.4,
            f"{cv_vals[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0f766e",
            fontweight="bold",
        )
        if red >= 5.0:
            y_top = max(raw_vals[i], cv_vals[i]) + 8.5
            ax1.text(
                x[i],
                min(y_top, 108.0),
                f"-{red:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#065f46",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#d1fae5", edgecolor="#6ee7b7"),
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Mean Field CER (%) — Lower is Better", fontsize=9.5, fontweight="bold")
    ax1.set_title("Field-Level CER by Scan Degradation (n=640)", fontsize=11, fontweight="bold", pad=12)
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)

    em_keys = ["vendor_em", "date_em", "total_em", "all_fields_em"]
    em_labels = ["Vendor EM", "Date EM", "Total EM", "All Fields EM"]
    raw_em = [bench["raw_baseline"][k] * 100.0 for k in em_keys]
    cv_em = [bench["opencv_pipeline"][k] * 100.0 for k in em_keys]

    x2 = np.arange(len(em_labels))
    b2_raw = ax2.bar(x2 - w / 2, raw_em, width=w, color="#94a3b8", label="Raw OCR Baseline")
    b2_cv = ax2.bar(x2 + w / 2, cv_em, width=w, color="#0284c7", label="OpenCV Restored Pipeline")

    for i, (br, bc) in enumerate(zip(b2_raw, b2_cv)):
        ax2.text(
            br.get_x() + br.get_width() / 2,
            br.get_height() + 1.4,
            f"{raw_em[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
            fontweight="bold",
        )
        ax2.text(
            bc.get_x() + bc.get_width() / 2,
            bc.get_height() + 1.4,
            f"{cv_em[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0369a1",
            fontweight="bold",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(em_labels, fontsize=9)
    ax2.set_ylabel("Exact Match Accuracy (%) — Higher is Better", fontsize=9.5, fontweight="bold")
    ax2.set_title("Exact Field Extraction Accuracy (n=640)", fontsize=11, fontweight="bold", pad=12)
    ax2.set_ylim(0, 96)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_router_performance(router_metrics: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    cv_comp = router_metrics["cv_comparison"]
    model_names = ["Logistic\nRegression", "Random\nForest", "HistGradient\nBoosting (Selected)"]
    cv_keys = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    means = [cv_comp[k]["cv_roc_auc_mean"] for k in cv_keys]
    stds = [cv_comp[k]["cv_roc_auc_std"] for k in cv_keys]
    colors = ["#94a3b8", "#38bdf8", "#0f766e"]

    x = np.arange(len(model_names))
    bars = ax1.bar(x, means, yerr=stds, capsize=5, width=0.52, color=colors, edgecolor="#0f172a", linewidth=0.5)
    for b, m, s in zip(bars, means, stds):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            m + s + 0.012,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    tm = router_metrics["test_metrics"]
    op = router_metrics["triage_operating_point"]
    callout = (
        f"Held-Out Test Split (n={router_metrics['test_samples']})\n"
        f"• Test ROC-AUC: {tm['roc_auc']:.4f}\n"
        f"• Test PR-AUC:  {tm['pr_auc']:.4f}\n"
        f"• Auto-Approve Prec: {op['auto_approve_precision']*100:.1f}%\n"
        f"• Error Flag Recall: {op['error_flag_recall']*100:.1f}%"
    )
    ax1.text(
        0.03,
        0.95,
        callout,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, fontsize=9)
    ax1.set_ylabel("5-Fold Stratified CV ROC-AUC", fontsize=9.5, fontweight="bold")
    ax1.set_title("Triage Router Model Selection & Test Metrics", fontsize=11, fontweight="bold", pad=12)
    ax1.set_ylim(0.70, 1.04)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    top_items = [
        (k, v) for k, v in router_metrics["top_features"].items() if v > 0.0005
    ][:8]
    top_items.reverse()
    feat_names = [k.replace("_", " ") for k, _ in top_items]
    feat_vals = [v for _, v in top_items]
    y = np.arange(len(feat_names))

    bars2 = ax2.barh(y, feat_vals, height=0.58, color="#0284c7")
    for b, v in zip(bars2, feat_vals):
        ax2.text(
            v + 0.002,
            b.get_y() + b.get_height() / 2,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#0f172a",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(feat_names, fontsize=9)
    ax2.set_xlabel("Permutation Importance (ROC-AUC Drop)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Top Triage Router Signals", fontsize=11, fontweight="bold", pad=12)
    ax2.set_xlim(0, max(feat_vals) * 1.22 if feat_vals else 0.15)
    ax2.grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_restoration_strip(
    sample_img_path: Path, pipeline: ReceiptGuardPipeline, out_path: Path
) -> None:
    raw_bgr = cv2.imread(str(sample_img_path))
    assert raw_bgr is not None
    gray = to_grayscale(raw_bgr)
    illum_flat = remove_uneven_illumination(gray)
    prep = preprocess_receipt(raw_bgr, pipeline.config.preprocess)
    ocr_lines = pipeline.ocr_engine.recognize(prep.ocr_image)
    res = pipeline.process_array(raw_bgr, source_name=sample_img_path.name)

    overlay = prep.ocr_image.copy()
    for line in ocr_lines:
        pts = np.asarray(line.bbox, dtype=np.int32).reshape((-1, 1, 2))
        color = (34, 150, 60) if line.confidence >= 0.85 else (0, 145, 240)
        cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)

    stages = [
        ("1. Raw Noisy & Skewed Scan", cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)),
        ("2. Shadow Flattening", cv2.cvtColor(illum_flat, cv2.COLOR_GRAY2RGB)),
        ("3. Deskewed & Restored", cv2.cvtColor(prep.ocr_image, cv2.COLOR_BGR2RGB)),
        ("4. OCR Detection Overlay", cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14.0, 5.0), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    for ax, (title, img_rgb) in zip(axes, stages):
        ax.imshow(img_rgb)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(
        f"Sample Restoration Pipeline ({sample_img_path.name}): "
        f"Skew {res.telemetry.skew_angle_deg:+.2f}° | Vendor: {res.extracted.vendor} | "
        f"Date: {res.extracted.date} | Total: {res.extracted.currency} {res.extracted.total:.2f} | "
        f"Triage: {res.triage.status} ({res.triage.confidence_score:.2f})",
        fontsize=10.2,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _prepare_sample_showcase(
    samples_dir: Path, docs_assets_dir: Path, pipeline: ReceiptGuardPipeline
) -> List[Dict[str, Any]]:
    sample_imgs = sorted((samples_dir / "images").glob("*.jpg"))
    out_samples_dir = docs_assets_dir / "samples"
    if out_samples_dir.exists():
        for old_file in out_samples_dir.iterdir():
            if old_file.is_file():
                old_file.unlink()
    out_samples_dir.mkdir(parents=True, exist_ok=True)

    showcase: List[Dict[str, Any]] = []
    for img_path in sample_imgs:
        gt_path = samples_dir / "ground_truth" / f"{img_path.stem}.json"
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        raw_bgr = cv2.imread(str(img_path))
        assert raw_bgr is not None

        res = pipeline.process_file(img_path, save_debug_dir=out_samples_dir)
        raw_out = out_samples_dir / f"{img_path.stem}_raw.jpg"
        cv2.imwrite(str(raw_out), raw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

        # Re-encode overlay PNG -> compact JPEG for fast GitHub Pages loading
        overlay_png = out_samples_dir / f"{img_path.stem}_overlay.png"
        overlay_jpg = out_samples_dir / f"{img_path.stem}_overlay.jpg"
        overlay_img = cv2.imread(str(overlay_png))
        if overlay_img is not None:
            cv2.imwrite(str(overlay_jpg), overlay_img, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        for unused in (overlay_png, out_samples_dir / f"{img_path.stem}_restored.png"):
            if unused.exists():
                unused.unlink()

        showcase.append(
            {
                "id": img_path.stem,
                "profile": gt.get("degradation", {}).get("profile", "unknown"),
                "applied_skew_deg": gt.get("degradation", {}).get("applied_skew_deg", 0.0),
                "raw_image": f"assets/samples/{img_path.stem}_raw.jpg",
                "overlay_image": f"assets/samples/{img_path.stem}_overlay.jpg",
                "ground_truth": {
                    "vendor": gt.get("vendor"),
                    "date": gt.get("date"),
                    "total": gt.get("total"),
                },
                "result": res.model_dump(mode="json"),
            }
        )
    return showcase


def _build_dashboard_html(
    bench: Dict[str, Any],
    router_metrics: Dict[str, Any],
    schema_obj: Dict[str, Any],
    showcase: List[Dict[str, Any]],
) -> str:
    payload = json.dumps(
        {
            "benchmark": bench,
            "router": router_metrics,
            "schema": schema_obj,
            "samples": showcase,
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ReceiptGuard OCR &amp; Triage Pipeline</title>
  <style>
    :root {{
      --bg: #0b111b;
      --surface: #111a29;
      --surface-2: #172336;
      --border: #24324a;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --teal: #14b8a6;
      --teal-soft: rgba(20, 184, 166, 0.14);
      --blue: #38bdf8;
      --amber: #f59e0b;
      --amber-soft: rgba(245, 158, 11, 0.15);
      --red: #f87171;
      --red-soft: rgba(248, 113, 113, 0.15);
      --green: #34d399;
      --green-soft: rgba(52, 211, 153, 0.15);
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(circle at top right, #132238 0%, var(--bg) 52%);
      color: var(--text);
      line-height: 1.55;
    }}
    a {{ color: var(--blue); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 28px 20px 64px; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      padding-bottom: 24px;
      border-bottom: 1px solid var(--border);
    }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: var(--teal-soft);
      color: var(--teal);
      border: 1px solid rgba(20, 184, 166, 0.35);
      margin-bottom: 8px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); max-width: 720px; margin: 0; font-size: 15px; }}
    .header-actions {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 14px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      cursor: pointer;
    }}
    .btn-primary {{ background: var(--teal); color: #042f2e; border-color: var(--teal); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin: 24px 0 32px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-val {{ font-size: 26px; font-weight: 700; margin: 4px 0 2px; color: #f8fafc; }}
    .kpi-sub {{ font-size: 12px; color: var(--teal); }}
    .section {{ margin-bottom: 36px; }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 14px;
    }}
    h2 {{ margin: 0; font-size: 19px; }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .tab {{
      padding: 6px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }}
    .tab.active {{ background: var(--teal-soft); color: var(--teal); border-color: var(--teal); }}
    .inspector {{
      display: grid;
      grid-template-columns: 270px 1fr;
      gap: 18px;
      align-items: start;
    }}
    @media (max-width: 900px) {{
      .inspector {{ grid-template-columns: 1fr; }}
    }}
    .sample-list {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      max-height: 620px;
      overflow-y: auto;
      padding: 8px;
    }}
    .sample-item {{
      width: 100%;
      text-align: left;
      background: transparent;
      border: 1px solid transparent;
      border-radius: 8px;
      padding: 10px 11px;
      color: var(--text);
      cursor: pointer;
      margin-bottom: 4px;
    }}
    .sample-item:hover {{ background: var(--surface-2); }}
    .sample-item.active {{ background: var(--surface-2); border-color: var(--teal); }}
    .sample-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 13px; font-weight: 600; }}
    .sample-meta {{ font-size: 11.5px; color: var(--muted); margin-top: 3px; }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }}
    .pill-AUTO_APPROVE {{ background: var(--green-soft); color: var(--green); }}
    .pill-REVIEW_SUGGESTED {{ background: var(--amber-soft); color: var(--amber); }}
    .pill-HUMAN_REVIEW_REQUIRED {{ background: var(--red-soft); color: var(--red); }}
    .detail-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }}
    .image-pair {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }}
    @media (max-width: 720px) {{
      .image-pair {{ grid-template-columns: 1fr; }}
    }}
    .img-box {{
      background: #070b12;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      text-align: center;
    }}
    .img-box span {{ display: block; font-size: 12px; color: var(--muted); margin-bottom: 8px; font-weight: 600; }}
    .img-box img {{ max-width: 100%; max-height: 410px; border-radius: 6px; object-fit: contain; }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .meta-cell {{
      background: var(--surface-2);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .meta-cell small {{ display: block; color: var(--muted); font-size: 11px; }}
    .meta-cell strong {{ font-size: 13.5px; }}
    .reasons {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
    .reason-chip {{
      font-family: var(--mono);
      font-size: 11.5px;
      padding: 3px 8px;
      border-radius: 6px;
      background: var(--amber-soft);
      color: #fcd34d;
      border: 1px solid rgba(245, 158, 11, 0.3);
    }}
    pre {{
      background: #070b12;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 12px;
      color: #cbd5e1;
      max-height: 310px;
      margin: 0;
    }}
    .charts-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 18px;
    }}
    .chart-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }}
    .chart-card h3 {{ margin: 0 0 10px; font-size: 15px; color: #f1f5f9; }}
    .chart-card img {{ width: 100%; border-radius: 8px; background: #fff; }}
    .sim-box {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }}
    input[type="range"] {{ width: 260px; accent-color: var(--teal); }}
    footer {{
      margin-top: 40px;
      padding-top: 20px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 13px;
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <span class="badge">OpenCV &bull; RapidOCR / PaddleOCR ONNX &bull; Scikit-learn Triage</span>
        <h1>ReceiptGuard OCR &amp; Triage Pipeline</h1>
        <p class="subtitle">
          Automated thermal receipt restoration, structured field extraction, calibrated confidence routing,
          and Draft 2020-12 schema validation across 640 noisy SROIE-style scans.
        </p>
      </div>
      <div class="header-actions">
        <a class="btn btn-primary" href="https://github.com/yashvardhansahu3003/ReceiptGuard-OCR-Triage-Pipeline" target="_blank" rel="noopener">GitHub Repository</a>
        <a class="btn" href="#benchmarks">Benchmarks</a>
        <a class="btn" href="#schema">JSON Schema</a>
      </div>
    </header>

    <section class="kpi-grid" id="kpi-grid"></section>

    <section class="section">
      <div class="section-head">
        <h2>Interactive Sample Receipt Inspector (12 Held-Out Profiles)</h2>
        <div class="tabs" id="filter-tabs">
          <button class="tab active" data-filter="ALL">All (12)</button>
          <button class="tab" data-filter="AUTO_APPROVE">AUTO_APPROVE</button>
          <button class="tab" data-filter="REVIEW_SUGGESTED">REVIEW_SUGGESTED</button>
          <button class="tab" data-filter="HUMAN_REVIEW_REQUIRED">HUMAN_REVIEW_REQUIRED</button>
        </div>
      </div>
      <div class="inspector">
        <div class="sample-list" id="sample-list"></div>
        <div class="detail-card" id="sample-detail"></div>
      </div>
    </section>

    <section class="section" id="simulator">
      <div class="section-head">
        <h2>Confidence Threshold Triage Simulator</h2>
      </div>
      <div class="sim-box">
        <div style="display:flex; flex-wrap:wrap; gap:18px; align-items:center; justify-content:space-between;">
          <div>
            <label for="thresh-slider" style="font-weight:600; font-size:14px;">
              AUTO_APPROVE Threshold: <span id="thresh-val" style="color:var(--teal);">0.80</span>
            </label>
            <div style="margin-top:6px;">
              <input id="thresh-slider" type="range" min="0.50" max="0.95" step="0.05" value="0.80">
            </div>
          </div>
          <div id="sim-stats" style="display:flex; gap:18px; flex-wrap:wrap;"></div>
        </div>
      </div>
    </section>

    <section class="section" id="benchmarks">
      <div class="section-head">
        <h2>Static Visual Benchmarks (640 Noisy SROIE-Style Scans)</h2>
      </div>
      <div class="charts-grid">
        <div class="chart-card">
          <h3>OpenCV Restoration Pipeline Stages (Before vs. After)</h3>
          <img src="assets/pipeline_restoration_strip.png" alt="OpenCV restoration stages">
        </div>
        <div class="chart-card">
          <h3>Field-Level CER Reduction &amp; Exact Match Accuracy (n=640)</h3>
          <img src="assets/cer_benchmark.png" alt="CER benchmark chart">
        </div>
        <div class="chart-card">
          <h3>Scikit-learn Triage Router Calibration &amp; Feature Importance</h3>
          <img src="assets/router_performance.png" alt="Triage router performance chart">
        </div>
      </div>
    </section>

    <section class="section" id="schema">
      <div class="section-head">
        <h2>Validated Output Contract (JSON Schema Draft 2020-12)</h2>
      </div>
      <pre id="schema-pre"></pre>
    </section>

    <footer>
      <span>ReceiptGuard OCR &amp; Triage Pipeline &mdash; Built by Yashvardhan Sahu</span>
      <span>Live at <a href="https://receiptguard.dihh.in">receiptguard.dihh.in</a></span>
    </footer>
  </div>

  <script>
    const DATA = {payload};

    function renderKPIs() {{
      const b = DATA.benchmark;
      const r = DATA.router;
      const items = [
        {{ label: "Evaluated Scans", val: b.dataset_size, sub: "Mild, Moderate, Heavy, Severe" }},
        {{ label: "CER Reduction vs Raw", val: "-" + b.cer_relative_reduction_pct.toFixed(1) + "%", sub: `${{(b.raw_baseline.mean_field_cer*100).toFixed(1)}}% -> ${{(b.opencv_pipeline.mean_field_cer*100).toFixed(1)}}% CER` }},
        {{ label: "Total Exact Match", val: (b.opencv_pipeline.total_em * 100).toFixed(1) + "%", sub: `Up from ${{(b.raw_baseline.total_em*100).toFixed(1)}}% raw baseline` }},
        {{ label: "Router Test ROC-AUC", val: r.test_metrics.roc_auc.toFixed(3), sub: `${{(r.triage_operating_point.error_flag_recall*100).toFixed(1)}}% error-flag recall` }},
        {{ label: "Batch CPU Throughput", val: "~353 ms/img", sub: "2.83 img/s (4 workers) | 734 ms/img (1 worker)" }}
      ];
      document.getElementById("kpi-grid").innerHTML = items.map(k => `
        <div class="kpi">
          <div class="kpi-label">${{k.label}}</div>
          <div class="kpi-val">${{k.val}}</div>
          <div class="kpi-sub">${{k.sub}}</div>
        </div>
      `).join("");
    }}

    let activeFilter = "ALL";
    let selectedId = DATA.samples[0]?.id;

    function filteredSamples() {{
      if (activeFilter === "ALL") return DATA.samples;
      return DATA.samples.filter(s => s.result.triage.status === activeFilter);
    }}

    function renderList() {{
      const list = filteredSamples();
      if (!list.find(s => s.id === selectedId) && list.length) {{
        selectedId = list[0].id;
      }}
      const container = document.getElementById("sample-list");
      if (!list.length) {{
        container.innerHTML = `<div style="padding:14px;color:var(--muted);font-size:13px;">No samples in this bucket.</div>`;
        return;
      }}
      container.innerHTML = list.map(s => {{
        const st = s.result.triage.status;
        const conf = (s.result.triage.confidence_score * 100).toFixed(0);
        return `
          <button class="sample-item ${{s.id === selectedId ? "active" : ""}}" data-id="${{s.id}}">
            <div class="sample-top">
              <span>${{s.id}}</span>
              <span class="pill pill-${{st}}">${{conf}}%</span>
            </div>
            <div class="sample-meta">${{s.profile.toUpperCase()}} &bull; skew ${{s.applied_skew_deg}}&deg; &bull; ${{st}}</div>
          </button>
        `;
      }}).join("");

      container.querySelectorAll(".sample-item").forEach(btn => {{
        btn.addEventListener("click", () => {{
          selectedId = btn.dataset.id;
          renderList();
          renderDetail();
        }});
      }});
    }}

    function renderDetail() {{
      const item = DATA.samples.find(s => s.id === selectedId) || DATA.samples[0];
      if (!item) return;
      const res = item.result;
      const ext = res.extracted;
      const tri = res.triage;
      const tel = res.telemetry;
      const reasonsHtml = tri.reasons.length
        ? tri.reasons.map(r => `<span class="reason-chip">${{r}}</span>`).join("")
        : `<span class="reason-chip" style="background:var(--green-soft);color:var(--green);border-color:rgba(52,211,153,0.35);">no_flags_clean_extraction</span>`;

      document.getElementById("sample-detail").innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
          <div>
            <strong style="font-size:16px;">${{ext.vendor || "(Vendor unreadable)"}}</strong>
            <div style="font-size:12px;color:var(--muted);">
              Ground Truth: ${{item.ground_truth.vendor}} &bull; ${{item.ground_truth.date}} &bull; MYR ${{item.ground_truth.total.toFixed(2)}}
            </div>
          </div>
          <span class="pill pill-${{tri.status}}">${{tri.status}} (p=${{tri.confidence_score.toFixed(3)}})</span>
        </div>

        <div class="image-pair">
          <div class="img-box">
            <span>Input: Noisy Scan (${{item.profile}}, skew ${{item.applied_skew_deg}}&deg;)</span>
            <img src="${{item.raw_image}}" alt="Raw noisy scan">
          </div>
          <div class="img-box">
            <span>Output: Restored + OCR Boxes (corr ${{tel.skew_angle_deg}}&deg;)</span>
            <img src="${{item.overlay_image}}" alt="Restored OCR overlay">
          </div>
        </div>

        <div class="meta-grid">
          <div class="meta-cell"><small>Extracted Date</small><strong>${{ext.date || "None"}}</strong></div>
          <div class="meta-cell"><small>Extracted Total</small><strong>${{ext.total !== null ? ext.currency + " " + ext.total.toFixed(2) : "None"}}</strong></div>
          <div class="meta-cell"><small>Line Items Parsed</small><strong>${{ext.line_items.length}}</strong></div>
          <div class="meta-cell"><small>Mean OCR Conf</small><strong>${{(res.ocr_stats.mean_confidence * 100).toFixed(1)}}%</strong></div>
          <div class="meta-cell"><small>CPU Latency</small><strong>${{res.timing_ms.total_ms.toFixed(1)}} ms</strong></div>
        </div>

        <div class="reasons">${{reasonsHtml}}</div>
        <pre>${{JSON.stringify(res, null, 2)}}</pre>
      `;
    }}

    function updateSimulator() {{
      const t = parseFloat(document.getElementById("thresh-slider").value);
      document.getElementById("thresh-val").textContent = t.toFixed(2);
      const samples = DATA.samples;
      let autoN = 0, revN = 0, humN = 0;
      samples.forEach(s => {{
        const p = s.result.triage.confidence_score;
        if (p >= t) autoN++;
        else if (p >= 0.50) revN++;
        else humN++;
      }});
      document.getElementById("sim-stats").innerHTML = `
        <div class="meta-cell"><small>AUTO_APPROVE</small><strong style="color:var(--green);">${{autoN}} / ${{samples.length}}</strong></div>
        <div class="meta-cell"><small>REVIEW_SUGGESTED</small><strong style="color:var(--amber);">${{revN}} / ${{samples.length}}</strong></div>
        <div class="meta-cell"><small>HUMAN_REVIEW_REQUIRED</small><strong style="color:var(--red);">${{humN}} / ${{samples.length}}</strong></div>
      `;
    }}

    document.querySelectorAll("#filter-tabs .tab").forEach(tab => {{
      tab.addEventListener("click", () => {{
        document.querySelectorAll("#filter-tabs .tab").forEach(t => t.classList.remove("active"));
        tab.classList.add("active");
        activeFilter = tab.dataset.filter;
        renderList();
        renderDetail();
      }});
    }});
    document.getElementById("thresh-slider").addEventListener("input", updateSimulator);
    document.getElementById("schema-pre").textContent = JSON.stringify(DATA.schema, null, 2);

    renderKPIs();
    renderList();
    renderDetail();
    updateSimulator();
  </script>
</body>
</html>
"""


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    bench = json.loads((root / "reports" / "benchmark_results.json").read_text(encoding="utf-8"))
    router_metrics = json.loads(
        (root / "models" / "triage_router_metrics.json").read_text(encoding="utf-8")
    )
    schema_obj = json.loads(
        (root / "schemas" / "receipt_output.schema.json").read_text(encoding="utf-8")
    )

    charts_dir = root / "reports" / "charts"
    docs_dir = root / "docs"
    docs_assets_dir = docs_dir / "assets"
    docs_assets_dir.mkdir(parents=True, exist_ok=True)

    _plot_cer_benchmark(bench, charts_dir / "cer_benchmark.png")
    _plot_router_performance(router_metrics, charts_dir / "router_performance.png")

    pipeline = ReceiptGuardPipeline(PipelineConfig())
    _plot_restoration_strip(
        root / "data" / "samples" / "images" / "sroie_receipt_0000.jpg",
        pipeline,
        charts_dir / "pipeline_restoration_strip.png",
    )

    for chart_file in charts_dir.glob("*.png"):
        (docs_assets_dir / chart_file.name).write_bytes(chart_file.read_bytes())

    showcase = _prepare_sample_showcase(root / "data" / "samples", docs_assets_dir, pipeline)
    html = _build_dashboard_html(bench, router_metrics, schema_obj, showcase)
    (docs_dir / "index.html").write_text(html, encoding="utf-8")
    (docs_dir / "CNAME").write_text("receiptguard.dihh.in\n", encoding="utf-8")
    print(f"Exported charts to {charts_dir} and dashboard to {docs_dir / 'index.html'}")


if __name__ == "__main__":
    main()
