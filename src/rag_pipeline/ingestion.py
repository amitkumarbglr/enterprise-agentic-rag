"""Enterprise document ingestion pipeline supporting MD, TXT, and PDF files."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_pipeline.config import Settings
from rag_pipeline.schemas import IngestResponse, VectorBackend
from rag_pipeline.vectorstores import VectorStoreFactory

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def load_single_file(file_path: Path) -> list[Document]:
    """Load a Markdown, text, or PDF file into raw LangChain Document objects."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{suffix}' for {file_path}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if not extracted:
                continue
            docs.append(
                Document(
                    page_content=extracted,
                    metadata={
                        "source": file_path.name,
                        "source_path": str(file_path),
                        "file_type": "pdf",
                        "page": page_num,
                    },
                )
            )
        return docs

    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "source_path": str(file_path),
                "file_type": suffix.lstrip("."),
            },
        )
    ]


def load_documents_from_path(source_path: str | Path) -> list[Document]:
    """Recursively load all supported documents from a file or directory."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Ingestion source path does not exist: {path}")

    files = (
        [path]
        if path.is_file()
        else sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )

    loaded: list[Document] = []
    for file_path in files:
        loaded.extend(load_single_file(file_path))
    return loaded


def split_and_tag_documents(
    documents: list[Document],
    tenant_id: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split documents into overlapping chunks and enrich with deterministic tenant metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    per_source_counter: dict[str, int] = {}
    tagged: list[Document] = []
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        chunk_index = per_source_counter.get(source, 0)
        per_source_counter[source] = chunk_index + 1

        digest = hashlib.sha256(
            f"{tenant_id}:{source}:{chunk_index}:{chunk.page_content[:80]}".encode()
        ).hexdigest()[:16]
        chunk_id = f"{tenant_id}-{digest}"

        meta = dict(chunk.metadata)
        meta.update(
            {
                "tenant_id": tenant_id,
                "source": source,
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
            }
        )
        tagged.append(Document(page_content=chunk.page_content.strip(), metadata=meta))
    return tagged


class DocumentIngestor:
    """High-level ingestion service targeting either PgVector or Pinecone Serverless."""

    def __init__(self, settings: Settings, store_factory: VectorStoreFactory) -> None:
        self._settings = settings
        self._store_factory = store_factory

    def ingest_path(
        self,
        source_path: str | Path,
        tenant_id: str,
        backend: VectorBackend | None = None,
    ) -> IngestResponse:
        """Load, split, tag, and index documents into the selected vector backend."""
        selected_backend: VectorBackend = backend or self._settings.vector_store
        raw_docs = load_documents_from_path(source_path)
        chunks = split_and_tag_documents(
            documents=raw_docs,
            tenant_id=tenant_id,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )

        store = self._store_factory.get_store(selected_backend)
        indexed_count = store.add_documents(chunks, tenant_id=tenant_id)
        sources = sorted({str(doc.metadata.get("source", "unknown")) for doc in raw_docs})

        return IngestResponse(
            backend=selected_backend,
            tenant_id=tenant_id,
            documents_loaded=len(raw_docs),
            chunks_indexed=indexed_count,
            sources=sources,
        )
