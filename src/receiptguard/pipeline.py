"""End-to-end ReceiptGuard pipeline orchestrating preprocessing, OCR, parsing, and triage."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from receiptguard.config import PipelineConfig
from receiptguard.features import extract_router_features, summarize_ocr_stats
from receiptguard.metrics import percentile
from receiptguard.ocr_engine import BaseOCREngine, OCRLine, build_ocr_engine
from receiptguard.parser import ParseDiagnostics, parse_receipt
from receiptguard.preprocess import PreprocessOutput, preprocess_receipt
from receiptguard.router import TriageRouter
from receiptguard.schemas import (
    BatchSummary,
    ReceiptResult,
    TimingMetrics,
    build_receipt_json_schema,
    validate_against_schema,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

_WORKER_PIPELINE: Optional[ReceiptGuardPipeline] = None


def _init_worker(config: PipelineConfig) -> None:
    global _WORKER_PIPELINE
    _WORKER_PIPELINE = ReceiptGuardPipeline(config)


def _worker_process_one(args: Tuple[str, str, bool, bool]) -> Dict[str, object]:
    img_path_str, out_json_dir_str, save_debug, validate_json = args
    assert _WORKER_PIPELINE is not None
    img_path = Path(img_path_str)
    out_json_dir = Path(out_json_dir_str)
    debug_dir = out_json_dir.parent / "debug" if save_debug else None

    result = _WORKER_PIPELINE.process_file(img_path, save_debug_dir=debug_dir)
    payload = result.model_dump(mode="json")
    if validate_json:
        validate_against_schema(payload)
    out_file = out_json_dir / f"{img_path.stem}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "stem": img_path.stem,
        "status": result.triage.status,
        "confidence_score": result.triage.confidence_score,
        "reasons": result.triage.reasons,
        "total_ms": result.timing_ms.total_ms,
        "extracted": payload["extracted"],
        "source_file": result.source_file,
    }


def _render_debug_overlay(
    prep_out: PreprocessOutput,
    ocr_lines: Sequence[OCRLine],
    debug_dir: Path,
    stem: str,
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    canvas = prep_out.ocr_image.copy()
    for line in ocr_lines:
        pts = np.asarray(line.bbox, dtype=np.int32).reshape((-1, 1, 2))
        if line.confidence >= 0.85:
            color = (40, 170, 60)
        elif line.confidence >= 0.65:
            color = (0, 165, 255)
        else:
            color = (30, 30, 220)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

    cv2.imwrite(str(debug_dir / f"{stem}_restored.png"), prep_out.ocr_image)
    cv2.imwrite(str(debug_dir / f"{stem}_overlay.png"), canvas)


class ReceiptGuardPipeline:
    """High-throughput CPU receipt restoration, OCR extraction, and triage pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.ocr_engine: BaseOCREngine = build_ocr_engine(self.config.ocr)
        self.router = TriageRouter(self.config.router)

    def process_array(
        self,
        image: np.ndarray,
        source_name: str = "in_memory.png",
        save_debug_dir: Optional[Path] = None,
    ) -> ReceiptResult:
        result, _ = self.process_with_diagnostics(
            image, source_name=source_name, save_debug_dir=save_debug_dir
        )
        return result

    def process_with_diagnostics(
        self,
        image: np.ndarray,
        source_name: str = "in_memory.png",
        save_debug_dir: Optional[Path] = None,
    ) -> Tuple[ReceiptResult, Dict[str, float]]:
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        prep_out = preprocess_receipt(image, self.config.preprocess)
        t_prep_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ocr_lines = self.ocr_engine.recognize(prep_out.ocr_image)
        t_ocr_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        diagnostics: ParseDiagnostics = parse_receipt(ocr_lines)
        ocr_stats = summarize_ocr_stats(ocr_lines)
        t_parse_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        features = extract_router_features(ocr_stats, prep_out.telemetry, diagnostics)
        triage = self.router.predict(features)
        t_triage_ms = (time.perf_counter() - t3) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0

        if save_debug_dir is not None:
            _render_debug_overlay(prep_out, ocr_lines, save_debug_dir, Path(source_name).stem)

        result = ReceiptResult(
            source_file=source_name,
            ocr_backend=self.ocr_engine.name,
            preprocessing_applied=self.config.preprocess.enabled,
            extracted=diagnostics.extracted,
            triage=triage,
            telemetry=prep_out.telemetry,
            ocr_stats=ocr_stats,
            timing_ms=TimingMetrics(
                preprocess_ms=round(t_prep_ms, 2),
                ocr_ms=round(t_ocr_ms, 2),
                parse_ms=round(t_parse_ms, 2),
                triage_ms=round(t_triage_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )
        return result, features

    def process_file(
        self, image_path: Path, save_debug_dir: Optional[Path] = None
    ) -> ReceiptResult:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not decode image file: {image_path}")
        return self.process_array(
            image, source_name=image_path.name, save_debug_dir=save_debug_dir
        )

    def process_batch(
        self,
        input_path: Path,
        output_dir: Path,
        workers: Optional[int] = None,
        save_debug: bool = False,
        validate_schema: bool = True,
    ) -> BatchSummary:
        if input_path.is_file():
            files = [input_path]
        elif input_path.is_dir():
            files = sorted(
                p for p in input_path.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        else:
            raise FileNotFoundError(f"Input path does not exist: {input_path}")

        json_dir = output_dir / "json"
        json_dir.mkdir(parents=True, exist_ok=True)
        debug_dir = output_dir / "debug" if save_debug else None
        triage_queue_path = output_dir / "triage_queue.jsonl"

        schema = build_receipt_json_schema() if validate_schema else None
        num_workers = workers if workers is not None else self.config.workers

        wall_start = time.perf_counter()
        records: List[Dict[str, object]] = []
        failed = 0

        if num_workers <= 1 or len(files) <= 1:
            for img_path in files:
                try:
                    result = self.process_file(img_path, save_debug_dir=debug_dir)
                    payload = result.model_dump(mode="json")
                    if validate_schema:
                        validate_against_schema(payload, schema=schema)
                    (json_dir / f"{img_path.stem}.json").write_text(
                        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                    )
                    records.append(
                        {
                            "stem": img_path.stem,
                            "status": result.triage.status,
                            "confidence_score": result.triage.confidence_score,
                            "reasons": result.triage.reasons,
                            "total_ms": result.timing_ms.total_ms,
                            "extracted": payload["extracted"],
                            "source_file": result.source_file,
                        }
                    )
                except Exception as exc:
                    logging.warning("Failed processing %s: %s", img_path, exc)
                    failed += 1
        else:
            tasks = [
                (str(p), str(json_dir), save_debug, validate_schema) for p in files
            ]
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_worker,
                initargs=(self.config,),
            ) as pool:
                for rec in pool.map(_worker_process_one, tasks):
                    records.append(rec)

        wall_elapsed_sec = max(1e-6, time.perf_counter() - wall_start)
        latencies = [float(r["total_ms"]) for r in records]
        auto_approved = sum(1 for r in records if r["status"] == "AUTO_APPROVE")
        review_suggested = sum(1 for r in records if r["status"] == "REVIEW_SUGGESTED")
        human_review = sum(1 for r in records if r["status"] == "HUMAN_REVIEW_REQUIRED")

        queue_lines = [
            json.dumps(
                {
                    "source_file": r["source_file"],
                    "status": r["status"],
                    "confidence_score": r["confidence_score"],
                    "reasons": r["reasons"],
                    "extracted": r["extracted"],
                }
            )
            for r in records
            if r["status"] != "AUTO_APPROVE"
        ]
        triage_queue_path.write_text(
            ("\n".join(queue_lines) + "\n") if queue_lines else "",
            encoding="utf-8",
        )

        avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
        p95_ms = percentile(latencies, 95.0) if latencies else 0.0
        throughput = len(records) / wall_elapsed_sec

        summary = BatchSummary(
            total_files=len(files),
            succeeded=len(records),
            failed=failed,
            auto_approved=auto_approved,
            review_suggested=review_suggested,
            human_review_required=human_review,
            avg_total_ms=round(avg_ms, 2),
            p95_total_ms=round(p95_ms, 2),
            throughput_imgs_per_sec=round(throughput, 2),
            results_dir=str(json_dir),
            triage_queue_path=str(triage_queue_path),
        )
        (output_dir / "batch_summary.json").write_text(
            json.dumps(summary.model_dump(), indent=2) + "\n", encoding="utf-8"
        )
        return summary
