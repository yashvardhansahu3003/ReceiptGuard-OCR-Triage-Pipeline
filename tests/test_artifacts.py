from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_docs_and_cname_exist() -> None:
    index_html = ROOT / "docs" / "index.html"
    cname = ROOT / "docs" / "CNAME"
    assert index_html.exists() and index_html.stat().st_size > 1024
    assert cname.exists()
    assert cname.read_text(encoding="utf-8").strip() == "receiptguard.dihh.in"


def test_static_report_charts_exist() -> None:
    expected = [
        "cer_benchmark.png",
        "router_performance.png",
        "pipeline_restoration_strip.png",
    ]
    for fname in expected:
        chart = ROOT / "reports" / "charts" / fname
        docs_chart = ROOT / "docs" / "assets" / fname
        assert chart.exists() and chart.stat().st_size > 5000
        assert docs_chart.exists() and docs_chart.stat().st_size > 5000


def test_schema_and_model_artifacts_exist() -> None:
    assert (ROOT / "schemas" / "receipt_output.schema.json").exists()
    assert (ROOT / "models" / "triage_router.joblib").exists()
    assert (ROOT / "models" / "triage_router_metrics.json").exists()
    assert (ROOT / "reports" / "benchmark_results.json").exists()
