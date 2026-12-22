# ReceiptGuard OCR & Triage Pipeline

**[Live Interactive Dashboard](https://receiptguard.dihh.in)** | **[GitHub Repository](https://github.com/yashvardhansahu3003/ReceiptGuard-OCR-Triage-Pipeline)**

Automated document restoration, structured receipt extraction, and confidence-based human-in-the-loop triage on noisy thermal scans. ReceiptGuard repairs skewed, shadowed, and speckled receipt scans with an OpenCV pipeline before running CPU OCR inference (RapidOCR / PaddleOCR ONNX by default, with optional native PaddleOCR and Tesseract backends), validating arithmetic consistency, and routing low-certainty scans via a calibrated Scikit-learn classifier into Draft 2020-12 schema-validated JSON.

---

## Visual Pipeline Walkthrough

![OpenCV Receipt Restoration Strip](reports/charts/pipeline_restoration_strip.png)

---

## Architecture

```
Receipt Scan (.jpg/.png)
   │
   ▼
OpenCV Document Restoration (src/receiptguard/preprocess.py)
   ├─ 0.25x downsampled morphological background division (shadow flattening)
   ├─ Noise-adaptive denoising (median speckle removal + bilateral smoothing)
   ├─ Text-line Hough projection deskewing (+/-20 deg)
   └─ Adaptive thresholding + connected-component telemetry
   │
   ▼
OCR Engine (src/receiptguard/ocr_engine.py)
   ├─ Primary: RapidOCR (PaddleOCR PP-OCRv4 ONNX on CPU)
   ├─ Optional: PaddleOCR / Tesseract (`--backend paddle | tesseract`)
   └─ Spatial Y-tolerance row grouping for multi-column receipt rows
   │
   ▼
Receipt Information Extraction (src/receiptguard/parser.py)
   ├─ Vendor scoring, multi-format date normalization (ISO-8601)
   ├─ Line-item quantity/amount parsing & subtotal/tax/total cross-checking
   └─ Diagnostic consistency signals
   │
   ▼
Scikit-learn Confidence Router (src/receiptguard/router.py)
   ├─ 19 image-quality, OCR confidence, and parser consistency features
   ├─ Isotonic-calibrated HistGradientBoostingClassifier (`models/triage_router.joblib`)
   └─ Validated JSON (`schemas/receipt_output.schema.json`) + `triage_queue.jsonl`
```

---

## Verified Benchmark Results (640 Noisy SROIE-Style Scans)

Evaluated across **640** synthetic SROIE-style thermal receipt scans (`120` mild, `287` moderate, `155` heavy, `78` severe degradation profiles) comparing raw scans directly into RapidOCR against the OpenCV-restored pipeline ([reports/benchmark_results.json](reports/benchmark_results.json)):

![Field-Level CER and Exact Match Benchmark](reports/charts/cer_benchmark.png)

| Metric | Raw OCR Baseline | OpenCV Pipeline | Delta |
| :--- | :---: | :---: | :---: |
| **Mean Field CER** (`vendor`, `date`, `total`) | `0.3665` | **`0.1929`** | **-47.36% relative** |
| **Vendor CER** | `0.2613` | **`0.1846`** | -29.35% relative |
| **Total CER** | `0.6220` | **`0.1809`** | -70.92% relative |
| **Total Exact Match** | `19.38%` | **`77.81%`** | **+58.43 pts** |
| **All-Fields Exact Match** | `12.34%` | **`39.37%`** | **+27.03 pts** |

### CER Breakdown by Scan Degradation Profile

| Profile | Count | Raw Mean CER | Pipeline Mean CER | Relative CER Reduction |
| :--- | :---: | :---: | :---: | :---: |
| `mild` | 120 | `0.0730` | `0.0199` | **72.67%** |
| `moderate` | 287 | `0.2835` | `0.0437` | **84.59%** |
| `heavy` | 155 | `0.4329` | `0.2053` | **52.57%** |
| `severe` | 78 | `0.9915` | `0.9837` | **0.79%** *(routed to human review)* |

### Scikit-learn Confidence Router ([models/triage_router_metrics.json](models/triage_router_metrics.json))

Trained on 512 stratified scans and evaluated on a held-out 128-scan test split (`HistGradientBoostingClassifier` with 5-fold isotonic calibration selected over Logistic Regression and Random Forest):

![Triage Router Calibration and Feature Importance](reports/charts/router_performance.png)

| Metric | Value |
| :--- | :---: |
| **5-Fold CV ROC-AUC** | `0.9140 ± 0.0110` |
| **Held-Out Test ROC-AUC** | **`0.9579`** |
| **Held-Out Test PR-AUC** | **`0.9075`** |
| **Test Accuracy / F1** | `88.28%` / `0.8454` |
| **Auto-Approve Precision** (`p >= 0.80`) | **`90.91%`** |
| **Imperfect-Scan Flag Recall** | **`96.15%`** |

### CPU Inference Latency & Batch CLI Throughput

- **Single-worker CPU inference** (`receiptguard process data/samples/images --workers 1`, 12 scans): **`734.21 ms/image`** average (`982.31 ms` P95, `1.30 img/sec`).
- **Multi-worker batch CLI** (`receiptguard process data/sroie_synthetic/images --workers 4`, 640 scans): **`2.83 img/sec`** (**~`353 ms/image`** amortized wall-clock CPU throughput), with **640/640** outputs passing Draft 2020-12 JSON Schema validation (`166` `AUTO_APPROVE`, `72` `REVIEW_SUGGESTED`, `402` `HUMAN_REVIEW_REQUIRED`).

---

## Quickstart

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools
pip install -e ".[dev]"
```

Optional backends (`paddleocr` or `pytesseract` + system `tesseract-ocr`):

```bash
pip install -e ".[tesseract]"   # or ".[paddle]"
```

### 2. Process Sample Receipts

Twelve representative noisy receipts (`mild`, `moderate`, `heavy`, `severe`) are included under `data/samples/`:

```bash
receiptguard process data/samples/images --out outputs/samples --save-debug
receiptguard validate outputs/samples/json
```

This writes:
- `outputs/samples/json/<receipt>.json` — schema-validated structured extraction + triage decision
- `outputs/samples/triage_queue.jsonl` — low-certainty scans flagged for human review with reason codes
- `outputs/samples/batch_summary.json` — batch latency and triage summary
- `outputs/samples/debug/` — restored receipt images and confidence-colored OCR bounding box overlays

### 3. Regenerate Dataset, Benchmark, Router & Visuals

```bash
make generate-data   # creates 640 noisy SROIE-style receipts in data/sroie_synthetic/
make benchmark       # runs Raw OCR vs OpenCV pipeline comparison -> reports/benchmark_results.json
make train-router    # trains & evaluates calibrated Scikit-learn router -> models/triage_router.joblib
make visuals         # exports PNG charts to reports/charts/ and dashboard to docs/
```

### 4. Run Tests & Linter

```bash
make test
make lint
```

---

## Output JSON Schema

All outputs conform to [schemas/receipt_output.schema.json](schemas/receipt_output.schema.json) (JSON Schema Draft 2020-12), containing:
- `extracted`: `vendor`, ISO `date`, `raw_date`, `receipt_id`, `currency`, `subtotal`, `tax`, `total`, and `line_items[]`
- `triage`: `status`, calibrated `confidence_score`, `router_source`, and interpretable `reasons[]` (`blurry_scan`, `line_item_total_mismatch`, `low_mean_ocr_confidence`, `missing_total`, etc.)
- `telemetry`: `skew_angle_deg`, `blur_laplacian_var`, `contrast_ratio`, `foreground_density`, `noise_estimate`, `original_size`, `processed_size`
- `ocr_stats` & `timing_ms`: per-stage CPU latency breakdown (`preprocess_ms`, `ocr_ms`, `parse_ms`, `triage_ms`, `total_ms`)

---

## Project Layout

```
├── data/samples/                   # 12 curated sample scans + ground truth
├── docs/                           # Live GitHub Pages dashboard (index.html, CNAME, assets/)
├── models/                         # Trained Scikit-learn router & test metrics
├── reports/
│   ├── benchmark_results.json      # 640-scan Raw vs OpenCV evaluation report
│   └── charts/                     # Static matplotlib PNG charts embedded above
├── schemas/                        # Exported JSON Schema (Draft 2020-12)
├── scripts/                        # Dataset generator, benchmark, router training, visual export
├── src/receiptguard/               # Core library & Typer CLI
├── tests/                          # Unit and end-to-end integration tests
├── Dockerfile
├── Makefile
└── pyproject.toml
```
