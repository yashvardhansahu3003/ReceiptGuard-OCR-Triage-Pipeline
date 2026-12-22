"""Command-line interface for ReceiptGuard OCR & Triage Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.table import Table

from receiptguard.config import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SCHEMA_PATH,
    OCRConfig,
    PipelineConfig,
    PreprocessConfig,
    RouterConfig,
)
from receiptguard.pipeline import ReceiptGuardPipeline
from receiptguard.schemas import export_json_schema, validate_against_schema

app = typer.Typer(
    name="receiptguard",
    help=(
        "ReceiptGuard: OpenCV restoration, PaddleOCR/Tesseract extraction, "
        "and Scikit-learn triage."
    ),
    add_completion=False,
)
console = Console()


@app.command()
def process(
    input_path: Path = typer.Argument(
        ..., exists=True, help="Receipt image or directory of scans."
    ),
    out: Path = typer.Option(Path("outputs/run"), "--out", "-o", help="Output directory."),
    backend: Literal["rapidocr", "paddle", "tesseract"] = typer.Option(
        "rapidocr", "--backend", "-b", help="OCR backend to use."
    ),
    no_preprocess: bool = typer.Option(
        False, "--no-preprocess", help="Disable OpenCV restoration (raw OCR baseline mode)."
    ),
    model_path: Optional[Path] = typer.Option(
        DEFAULT_MODEL_PATH, "--model", "-m", help="Trained Scikit-learn triage router (.joblib)."
    ),
    workers: int = typer.Option(1, "--workers", "-w", min=1, help="CPU worker processes."),
    save_debug: bool = typer.Option(
        False, "--save-debug", help="Save restored images and OCR bounding-box overlays."
    ),
    no_validate: bool = typer.Option(
        False, "--no-validate", help="Skip strict JSON schema validation."
    ),
) -> None:
    """Process one receipt or a batch directory into validated JSON outputs and triage queue."""
    config = PipelineConfig(
        preprocess=PreprocessConfig(enabled=not no_preprocess),
        ocr=OCRConfig(backend=backend),
        router=RouterConfig(model_path=model_path),
        workers=workers,
    )
    pipeline = ReceiptGuardPipeline(config)
    summary = pipeline.process_batch(
        input_path=input_path,
        output_dir=out,
        workers=workers,
        save_debug=save_debug,
        validate_schema=not no_validate,
    )

    table = Table(title="ReceiptGuard Batch Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Total Files", str(summary.total_files))
    table.add_row("Succeeded / Failed", f"{summary.succeeded} / {summary.failed}")
    table.add_row("AUTO_APPROVE", str(summary.auto_approved))
    table.add_row("REVIEW_SUGGESTED", str(summary.review_suggested))
    table.add_row("HUMAN_REVIEW_REQUIRED", str(summary.human_review_required))
    table.add_row("Avg Latency (ms/image)", f"{summary.avg_total_ms:.2f}")
    table.add_row("P95 Latency (ms/image)", f"{summary.p95_total_ms:.2f}")
    table.add_row("Throughput (img/sec)", f"{summary.throughput_imgs_per_sec:.2f}")
    table.add_row("JSON Output Dir", summary.results_dir)
    table.add_row("Triage Queue", summary.triage_queue_path)
    console.print(table)


@app.command()
def validate(
    target: Path = typer.Argument(..., exists=True, help="JSON file or directory of JSON outputs."),
) -> None:
    """Validate extracted JSON outputs against the ReceiptGuard output schema."""
    files = [target] if target.is_file() else sorted(target.glob("*.json"))
    if not files:
        console.print(f"[yellow]No JSON files found at {target}[/yellow]")
        raise typer.Exit(code=1)

    failures = 0
    for fpath in files:
        try:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            validate_against_schema(payload)
        except Exception as exc:
            failures += 1
            console.print(f"[red]INVALID[/red] {fpath}: {exc}")

    if failures:
        console.print(f"[red]{failures}/{len(files)} files failed schema validation.[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]All {len(files)} JSON files passed schema validation.[/green]")


@app.command("export-schema")
def export_schema(
    out: Path = typer.Option(
        DEFAULT_SCHEMA_PATH, "--out", "-o", help="Destination path for JSON Schema."
    ),
) -> None:
    """Export the formal JSON Schema (Draft 2020-12) for ReceiptGuard outputs."""
    written = export_json_schema(out)
    console.print(f"[green]Exported JSON schema to {written}[/green]")


if __name__ == "__main__":
    app()
