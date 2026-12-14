.PHONY: help install lint format typecheck test ingest serve eval podman-up podman-down graph

PYTHON ?= python3.11
PIP ?= pip
BACKEND ?= pgvector
MODE ?= agentic
TENANT ?= acme-corp
DATA_DIR ?= data/sample_docs

help:
	@echo "Enterprise Agentic RAG - Available targets:"
	@echo "  make install      Install package + dev dependencies in editable mode"
	@echo "  make lint         Run ruff linter and format check"
	@echo "  make format       Auto-format code with ruff"
	@echo "  make typecheck    Run mypy static type analysis"
	@echo "  make test         Run offline pytest test suite (no external API keys)"
	@echo "  make ingest       Ingest sample docs (BACKEND=pgvector|pinecone TENANT=acme-corp)"
	@echo "  make serve        Start FastAPI server locally on port 8000"
	@echo "  make eval         Run LangSmith offline evaluation (BACKEND=... MODE=...)"
	@echo "  make graph        Render Mermaid diagrams for CRAG & Agentic LangGraphs"
	@echo "  make podman-up    Start PostgreSQL PgVector + FastAPI via Podman Compose"
	@echo "  make podman-down  Stop and remove Podman Compose containers"

install:
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

lint:
	ruff check src tests evals
	ruff format --check src tests evals

format:
	ruff check --fix src tests evals
	ruff format src tests evals

typecheck:
	mypy src

test:
	pytest -v

ingest:
	rag-cli ingest --path $(DATA_DIR) --tenant-id $(TENANT) --backend $(BACKEND)

serve:
	uvicorn rag_pipeline.api:app --host 0.0.0.0 --port 8000 --reload

eval:
	$(PYTHON) evals/run_langsmith_eval.py --backend $(BACKEND) --mode $(MODE) --tenant-id $(TENANT)

graph:
	rag-cli graph --mode crag
	rag-cli graph --mode agentic

podman-up:
	podman compose up --build -d

podman-down:
	podman compose down
