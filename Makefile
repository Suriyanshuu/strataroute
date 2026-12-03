.PHONY: setup train serve dashboard test lint bench docker-up docker-down k8s-check tf-validate

setup:
	uv sync --python 3.12 --extra dev --extra dashboard

train:
	uv run python -m strataroute.ml.train

serve:
	uv run uvicorn strataroute.gateway.app:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	uv run streamlit run src/strataroute/dashboard/app.py --server.port 8501

test:
	uv run pytest -v

lint:
	uv run ruff check src tests benchmarks

bench:
	uv run python benchmarks/run_benchmarks.py

docker-up:
	docker compose -f infra/docker/docker-compose.yml up --build -d

docker-down:
	docker compose -f infra/docker/docker-compose.yml down -v

tf-validate:
	cd infra/terraform && terraform init -backend=false && terraform validate
