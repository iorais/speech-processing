.PHONY: setup download manifests benchmark-mps eda report app test lint format

setup:
	uv sync --extra app --dev

download:
	uv run python scripts/download_data.py

manifests:
	uv run python scripts/build_manifests.py --build-cache

benchmark-mps:
	PYTORCH_ENABLE_MPS_FALLBACK=0 uv run python scripts/benchmark_mps.py

eda:
	uv run python scripts/generate_eda.py

report:
	uv run --no-sync python scripts/build_report.py

app:
	uv run streamlit run apps/eda_app.py

test:
	uv run pytest -v

lint:
	uv run ruff format --check src scripts apps tests
	uv run ruff check src scripts apps tests

format:
	uv run ruff format src scripts apps tests
