"""End-to-end integration tests for ReceiptGuardPipeline and CLI."""

from pathlib import Path

from typer.testing import CliRunner

from receiptguard.cli import app
from receiptguard.config import OCRConfig, PipelineConfig, PreprocessConfig, RouterConfig
from receiptguard.pipeline import ReceiptGuardPipeline
from receiptguard.schemas import validate_against_schema


def test_end_to_end_pipeline_on_sample_receipt(tmp_path: Path) -> None:
    sample_img = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "samples"
        / "images"
        / "sroie_receipt_0000.jpg"
    )
    if not sample_img.exists():
        return

    pipeline = ReceiptGuardPipeline(
        PipelineConfig(
            preprocess=PreprocessConfig(enabled=True),
            ocr=OCRConfig(backend="rapidocr"),
            router=RouterConfig(model_path=None),
        )
    )
    res = pipeline.process_file(sample_img, save_debug_dir=tmp_path / "debug")
    validate_against_schema(res.model_dump(mode="json"))
    assert res.extracted.vendor is not None
    assert res.extracted.total is not None
    assert (tmp_path / "debug" / "sroie_receipt_0000_restored.png").exists()
    assert (tmp_path / "debug" / "sroie_receipt_0000_overlay.png").exists()


def test_cli_batch_process_and_validate(tmp_path: Path) -> None:
    samples_dir = Path(__file__).resolve().parents[1] / "data" / "samples" / "images"
    if not samples_dir.exists():
        return

    runner = CliRunner()
    out_dir = tmp_path / "batch_out"
    res = runner.invoke(app, ["process", str(samples_dir), "--out", str(out_dir)])
    assert res.exit_code == 0, res.stdout
    assert (out_dir / "batch_summary.json").exists()

    val_res = runner.invoke(app, ["validate", str(out_dir / "json")])
    assert val_res.exit_code == 0, val_res.stdout
