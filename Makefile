PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff
PYTEST := .venv/bin/pytest

.PHONY: install lint test generate-data benchmark train-router process-samples clean

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip setuptools
	.venv/bin/pip install -e ".[dev]"

lint:
	$(RUFF) check src tests scripts

format:
	$(RUFF) check --fix src tests scripts

test:
	$(PYTEST) -v

generate-data:
	$(PYTHON) scripts/generate_sroie_dataset.py --count 640 --out data/sroie_synthetic --samples-out data/samples

benchmark:
	$(PYTHON) scripts/run_benchmark.py --dataset data/sroie_synthetic --out reports/benchmark_results.json

train-router:
	$(PYTHON) scripts/train_triage_router.py --dataset data/sroie_synthetic --model-out models/triage_router.joblib --metrics-out models/triage_router_metrics.json

visuals:
	$(PYTHON) scripts/export_visuals.py

process-samples:
	.venv/bin/receiptguard process data/samples/images --out outputs/samples --save-debug

clean:
	rm -rf outputs .pytest_cache .ruff_cache build dist *.egg-info
