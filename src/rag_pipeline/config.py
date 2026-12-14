"""Application settings loaded via Pydantic v2 BaseSettings."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized runtime configuration for Enterprise Agentic RAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment
    app_env: Literal["dev", "staging", "prod"] = Field(default="dev", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    default_tenant_id: str = Field(default="acme-corp", alias="DEFAULT_TENANT_ID")

    # LLM & Embeddings (OpenAI or OpenAI-compatible such as Google Gemini)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")
    openai_chat_model: str = Field(default="gemini-3.5-flash-lite", alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(
        default="gemini-embedding-001",
        alias="OPENAI_EMBEDDING_MODEL",
    )
    openai_embedding_dimensions: int = Field(
        default=1536,
        alias="OPENAI_EMBEDDING_DIMENSIONS",
    )
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0, alias="LLM_TEMPERATURE")

    # Vector Store & Retrieval
    vector_store: Literal["pgvector", "pinecone"] = Field(
        default="pgvector",
        alias="VECTOR_STORE",
    )
    default_top_k: int = Field(default=4, ge=1, le=20, alias="DEFAULT_TOP_K")
    rrf_k: int = Field(default=60, ge=1, alias="RRF_K")
    chunk_size: int = Field(default=800, ge=100, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, ge=0, alias="CHUNK_OVERLAP")

    # PostgreSQL + PgVector
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_user: str = Field(default="rag_user", alias="POSTGRES_USER")
    postgres_password: str = Field(default="rag_password", alias="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="enterprise_rag", alias="POSTGRES_DB")
    pgvector_collection_name: str = Field(
        default="enterprise_rag_chunks",
        alias="PGVECTOR_COLLECTION_NAME",
    )

    # Pinecone Serverless
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(
        default="enterprise-agentic-rag",
        alias="PINECONE_INDEX_NAME",
    )
    pinecone_cloud: str = Field(default="aws", alias="PINECONE_CLOUD")
    pinecone_region: str = Field(default="us-east-1", alias="PINECONE_REGION")

    # LangSmith Observability
    langchain_tracing_v2: bool = Field(default=True, alias="LANGCHAIN_TRACING_V2")
    langchain_endpoint: str = Field(
        default="https://api.smith.langchain.com",
        alias="LANGCHAIN_ENDPOINT",
    )
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(
        default="enterprise-agentic-rag",
        alias="LANGCHAIN_PROJECT",
    )

    # LangGraph Safeguards
    crag_min_relevant_docs: int = Field(default=1, ge=1, alias="CRAG_MIN_RELEVANT_DOCS")
    crag_max_retries: int = Field(default=2, ge=0, le=5, alias="CRAG_MAX_RETRIES")
    agentic_max_reflections: int = Field(default=2, ge=0, le=5, alias="AGENTIC_MAX_REFLECTIONS")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def resolved_llm_api_key(self) -> str:
        """Return Gemini API key when configured, otherwise fall back to OpenAI API key."""
        return self.gemini_api_key or self.openai_api_key

    @computed_field  # type: ignore[prop-decorator]
    @property
    def postgres_connection_uri(self) -> str:
        """Return SQLAlchemy psycopg3 connection string for PgVector and FTS."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def configure_langsmith_env(self) -> None:
        """Propagate LangSmith tracing settings to process environment variables."""
        os.environ["LANGCHAIN_TRACING_V2"] = "true" if self.langchain_tracing_v2 else "false"
        os.environ["LANGCHAIN_ENDPOINT"] = self.langchain_endpoint
        os.environ["LANGCHAIN_PROJECT"] = self.langchain_project
        if self.langchain_api_key:
            os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    settings = Settings()
    settings.configure_langsmith_env()
    return settings
