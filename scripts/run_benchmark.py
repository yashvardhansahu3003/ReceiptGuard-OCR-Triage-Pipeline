"""Benchmark Raw OCR baseline vs. OpenCV-preprocessed ReceiptGuard pipeline across 640 scans."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from receiptguard.config import OCRConfig, PipelineConfig, PreprocessConfig, RouterConfig
from receiptguard.metrics import (
    compute_receipt_field_metrics,
    percentile,
    summarize_metrics,
)
from receiptguard.pipeline import ReceiptGuardPipeline

_RAW_PIPELINE: Optional[ReceiptGuardPipeline] = None
_CV_PIPELINE: Optional[ReceiptGuardPipeline] = None


def _init_bench_worker() -> None:
    global _RAW_PIPELINE, _CV_PIPELINE
    _RAW_PIPELINE = ReceiptGuardPipeline(
        PipelineConfig(
            preprocess=PreprocessConfig(enabled=False),
            ocr=OCRConfig(backend="rapidocr", cpu_threads=1),
            router=RouterConfig(model_path=None),
        )
    )
    _CV_PIPELINE = ReceiptGuardPipeline(
        PipelineConfig(
            preprocess=PreprocessConfig(enabled=True),
            ocr=OCRConfig(backend="rapidocr", cpu_threads=1),
            router=RouterConfig(model_path=None),
        )
    )


def _eval_one_pair(args: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    img_path = Path(args[0])
    gt_path = Path(args[1])
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    profile = str(gt.get("degradation", {}).get("profile", "unknown"))

    image = cv2.imread(str(img_path))
    if image is None:
        return None

    assert _RAW_PIPELINE is not None and _CV_PIPELINE is not None
    raw_res = _RAW_PIPELINE.process_array(image, source_name=img_path.name)
    cv_res, features = _CV_PIPELINE.process_with_diagnostics(image, source_name=img_path.name)

    raw_m = compute_receipt_field_metrics(
        gt.get("vendor"),
        gt.get("date"),
        gt.get("total"),
        raw_res.extracted.vendor,
        raw_res.extracted.date,
        raw_res.extracted.total,
    )
    cv_m = compute_receipt_field_metrics(
        gt.get("vendor"),
        gt.get("date"),
        gt.get("total"),
        cv_res.extracted.vendor,
        cv_res.extracted.date,
        cv_res.extracted.total,
    )
    is_clean = int(
        cv_m["vendor_em"] == 1.0
        and cv_m["date_em"] == 1.0
        and cv_m["total_em"] == 1.0
        and cv_m["mean_field_cer"] <= 0.02
    )
    return {
        "id": img_path.stem,
        "profile": profile,
        "raw_m": raw_m,
        "cv_m": cv_m,
        "raw_total_ms": raw_res.timing_ms.total_ms,
        "cv_total_ms": cv_res.timing_ms.total_ms,
        "cv_prep_ms": cv_res.timing_ms.preprocess_ms,
        "cv_ocr_ms": cv_res.timing_ms.ocr_ms,
        "is_clean": is_clean,
        "features": features,
    }


def run_benchmark(
    dataset_dir: Path, out_path: Path, max_images: int = 0, workers: int = 4
) -> Dict[str, Any]:
    """Run Raw OCR baseline and OpenCV Pipeline on all dataset images and save JSON report."""
    images_dir = dataset_dir / "images"
    gt_dir = dataset_dir / "ground_truth"
    image_paths = sorted(images_dir.glob("*.jpg"))
    if max_images > 0:
        image_paths = image_paths[:max_images]

    tasks = [(str(p), str(gt_dir / f"{p.stem}.json")) for p in image_paths]
    total_n = len(tasks)

    raw_records: List[Dict[str, float]] = []
    cv_records: List[Dict[str, float]] = []
    raw_by_profile: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    cv_by_profile: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    cv_total_ms: List[float] = []
    cv_prep_ms: List[float] = []
    cv_ocr_ms: List[float] = []
    raw_total_ms: List[float] = []
    router_dataset: List[Dict[str, Any]] = []

    t_bench_start = time.perf_counter()

    def _consume(item: Optional[Dict[str, Any]], idx: int) -> None:
        if item is None:
            return
        prof = str(item["profile"])
        raw_m = item["raw_m"]
        cv_m = item["cv_m"]
        raw_records.append(raw_m)
        cv_records.append(cv_m)
        raw_by_profile[prof].append(raw_m)
        cv_by_profile[prof].append(cv_m)
        raw_total_ms.append(float(item["raw_total_ms"]))
        cv_total_ms.append(float(item["cv_total_ms"]))
        cv_prep_ms.append(float(item["cv_prep_ms"]))
        cv_ocr_ms.append(float(item["cv_ocr_ms"]))
        router_dataset.append(
            {
                "id": item["id"],
                "profile": prof,
                "label_clean": item["is_clean"],
                "mean_field_cer": cv_m["mean_field_cer"],
                "features": item["features"],
            }
        )
        if idx % 100 == 0 or idx == total_n:
            print(f"Benchmarked {idx}/{total_n} receipts...", flush=True)

    if workers <= 1 or total_n <= 1:
        _init_bench_worker()
        for idx, t in enumerate(tasks, start=1):
            _consume(_eval_one_pair(t), idx)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_bench_worker) as pool:
            for idx, res in enumerate(pool.map(_eval_one_pair, tasks, chunksize=8), start=1):
                _consume(res, idx)

    raw_summary = summarize_metrics(raw_records)
    cv_summary = summarize_metrics(cv_records)

    raw_cer = raw_summary.get("mean_field_cer", 1.0)
    cv_cer = cv_summary.get("mean_field_cer", 1.0)
    cer_reduction_pct = ((raw_cer - cv_cer) / raw_cer * 100.0) if raw_cer > 0 else 0.0

    profile_breakdown = {}
    for prof in sorted(cv_by_profile.keys()):
        r_sum = summarize_metrics(raw_by_profile[prof])
        c_sum = summarize_metrics(cv_by_profile[prof])
        r_cer = r_sum["mean_field_cer"]
        c_cer = c_sum["mean_field_cer"]
        red = ((r_cer - c_cer) / r_cer * 100.0) if r_cer > 0 else 0.0
        profile_breakdown[prof] = {
            "count": len(cv_by_profile[prof]),
            "raw_mean_field_cer": round(r_cer, 4),
            "pipeline_mean_field_cer": round(c_cer, 4),
            "cer_reduction_pct": round(red, 2),
            "raw_all_fields_em": round(r_sum["all_fields_em"], 4),
            "pipeline_all_fields_em": round(c_sum["all_fields_em"], 4),
        }

    report = {
        "dataset_size": len(cv_records),
        "ocr_backend": "rapidocr",
        "raw_baseline": {k: round(v, 4) for k, v in raw_summary.items()},
        "opencv_pipeline": {k: round(v, 4) for k, v in cv_summary.items()},
        "cer_relative_reduction_pct": round(cer_reduction_pct, 2),
        "cpu_timing_ms": {
            "raw_avg_ms_per_image": round(sum(raw_total_ms) / len(raw_total_ms), 2),
            "pipeline_avg_ms_per_image": round(sum(cv_total_ms) / len(cv_total_ms), 2),
            "pipeline_p95_ms_per_image": round(percentile(cv_total_ms, 95.0), 2),
            "preprocess_avg_ms": round(sum(cv_prep_ms) / len(cv_prep_ms), 2),
            "ocr_avg_ms": round(sum(cv_ocr_ms) / len(cv_ocr_ms), 2),
            "total_benchmark_wall_sec": round(time.perf_counter() - t_bench_start, 2),
        },
        "profile_breakdown": profile_breakdown,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (dataset_dir / "router_features.json").write_text(
        json.dumps(router_dataset, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ReceiptGuard Raw vs OpenCV pipeline.")
    parser.add_argument("--dataset", type=Path, default=Path("data/sroie_synthetic"))
    parser.add_argument("--out", type=Path, default=Path("reports/benchmark_results.json"))
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_benchmark(args.dataset, args.out, max_images=args.max_images, workers=args.workers)


if __name__ == "__main__":
    main()
