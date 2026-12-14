"""Typer CLI for document ingestion, multi-mode RAG querying, and graph visualization."""

from __future__ import annotations

import json
from typing import Literal

import typer

from rag_pipeline.config import get_settings
from rag_pipeline.schemas import IngestRequest, QueryRequest, RAGMode, VectorBackend
from rag_pipeline.service import EnterpriseRAGService

app = typer.Typer(
    name="rag-cli",
    help="Enterprise Agentic RAG CLI for ingestion, querying, and LangGraph visualization.",
    no_args_is_help=True,
)


@app.command()
def ingest(
    path: str = typer.Option("data/sample_docs", "--path", help="File or directory to ingest."),
    tenant_id: str = typer.Option("acme-corp", "--tenant-id", help="Tenant isolation identifier."),
    backend: VectorBackend | None = typer.Option(
        None,
        "--backend",
        help="Vector store backend override: pgvector | pinecone.",
    ),
) -> None:
    """Ingest MD, TXT, or PDF files into the configured vector store."""
    service = EnterpriseRAGService(settings=get_settings())
    result = service.ingest(
        IngestRequest(source_path=path, tenant_id=tenant_id, backend=backend),
    )
    typer.echo(json.dumps(result.model_dump(), indent=2))


@app.command()
def query(
    question: str = typer.Argument(..., help="User question to answer."),
    mode: RAGMode = typer.Option(
        "agentic",
        "--mode",
        help="RAG architecture: standard | hybrid | crag | agentic.",
    ),
    backend: VectorBackend | None = typer.Option(
        None,
        "--backend",
        help="Vector store backend override: pgvector | pinecone.",
    ),
    tenant_id: str = typer.Option("acme-corp", "--tenant-id", help="Tenant isolation identifier."),
    thread_id: str | None = typer.Option(
        None,
        "--thread-id",
        help="Conversation thread ID for Agentic MemorySaver checkpointing.",
    ),
    top_k: int = typer.Option(4, "--top-k", min=1, max=20, help="Number of chunks to retrieve."),
    as_json: bool = typer.Option(False, "--json", help="Emit full structured JSON output."),
) -> None:
    """Query the Enterprise Agentic RAG pipeline across any architecture and backend."""
    service = EnterpriseRAGService(settings=get_settings())
    response = service.query(
        QueryRequest(
            query=question,
            rag_mode=mode,
            backend=backend,
            tenant_id=tenant_id,
            thread_id=thread_id,
            top_k=top_k,
        )
    )
    if as_json:
        typer.echo(json.dumps(response.model_dump(), indent=2))
        return

    typer.echo(
        f"\nMode: {response.rag_mode} | Backend: {response.backend} | "
        f"Tenant: {response.tenant_id} | Run ID: {response.run_id}"
    )
    typer.echo("-" * 72)
    typer.echo(response.answer)
    if response.citations:
        typer.echo("\nCitations:")
        for cite in response.citations:
            score_label = f" (score={cite.score:.4f})" if cite.score is not None else ""
            typer.echo(f"  - [{cite.source}] chunk #{cite.chunk_index}{score_label}")


@app.command()
def graph(
    mode: Literal["crag", "agentic"] = typer.Option(
        "agentic",
        "--mode",
        help="LangGraph mode to export as Mermaid syntax: crag | agentic.",
    ),
    backend: VectorBackend | None = typer.Option(None, "--backend"),
) -> None:
    """Print Mermaid state diagram for CRAG or Agentic LangGraph workflows."""
    service = EnterpriseRAGService(settings=get_settings())
    mermaid = service.render_mermaid(mode=mode, backend=backend)
    typer.echo(mermaid)


if __name__ == "__main__":
    app()
