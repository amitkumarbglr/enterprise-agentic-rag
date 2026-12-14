"""Offline LangSmith evaluation runner with 3 LLM-as-a-judge evaluators.

Usage:
    python evals/run_langsmith_eval.py --backend pgvector --mode agentic
    python evals/run_langsmith_eval.py --backend pinecone --mode crag
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith.schemas import Example, Run
from pydantic import BaseModel, Field

from rag_pipeline.config import get_settings
from rag_pipeline.schemas import QueryRequest, RAGMode, VectorBackend
from rag_pipeline.service import EnterpriseRAGService

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_\-\.]+\.(?:md|txt|pdf))\]")


class JudgeScore(BaseModel):
    """Structured LLM-as-a-judge evaluation output."""

    score: float = Field(ge=0.0, le=1.0, description="Normalized quality score between 0.0 and 1.0.")
    verdict: Literal["pass", "partial", "fail"]
    reasoning: str = Field(description="Concise audit explanation for the assigned score.")


CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an impartial enterprise RAG evaluation judge scoring factual correctness. "
                "Compare the model's answer against the reference answer. "
                "If the question is unanswerable (answerable=false), award 1.0 only if the model "
                "clearly refuses or states insufficient context without fabricating facts; "
                "otherwise award 0.0."
            ),
        ),
        (
            "human",
            (
                "Question: {question}\n"
                "Answerable: {answerable}\n"
                "Reference Answer: {reference_answer}\n"
                "Predicted Answer: {predicted_answer}"
            ),
        ),
    ]
)

GROUNDEDNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict hallucination auditor scoring groundedness. "
                "Check whether EVERY factual claim in the predicted answer is directly supported "
                "by the retrieved context snippets. Penalize any invented numbers, policies, "
                "error codes, or unsupported assertions with a low score."
            ),
        ),
        (
            "human",
            (
                "Question: {question}\n"
                "Retrieved Context:\n{retrieved_context}\n\n"
                "Predicted Answer:\n{predicted_answer}"
            ),
        ),
    ]
)

CITATION_JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You evaluate citation accuracy in an enterprise RAG system. "
                "Verify that cited filenames in the answer match the retrieved source filenames "
                "and accurately attribute claims. If the answer properly refuses an unanswerable "
                "question without fabricating citations, award 1.0."
            ),
        ),
        (
            "human",
            (
                "Question: {question}\n"
                "Retrieved Sources: {retrieved_sources}\n"
                "Cited Filenames Extracted: {cited_sources}\n"
                "Predicted Answer: {predicted_answer}"
            ),
        ),
    ]
)


def load_golden_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    """Load golden evaluation cases from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("golden_dataset.json must contain a JSON array of cases.")
    return data


def ensure_langsmith_dataset(client: Client, dataset_name: str) -> str:
    """Create or reuse the LangSmith golden evaluation dataset."""
    if client.has_dataset(dataset_name=dataset_name):
        return dataset_name

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Enterprise Agentic RAG golden evaluation suite (single-hop, hybrid, multi-hop, OOD).",
    )
    cases = load_golden_dataset()
    client.create_examples(
        inputs=[{"question": item["question"], "id": item["id"]} for item in cases],
        outputs=[
            {
                "reference_answer": item["reference_answer"],
                "expected_sources": item["expected_sources"],
                "answerable": item["answerable"],
                "category": item["category"],
            }
            for item in cases
        ],
        dataset_id=dataset.id,
    )
    return dataset_name


def build_evaluators(judge_llm: ChatOpenAI) -> list[Any]:
    """Build the three required evaluators: correctness, groundedness, citation_accuracy."""
    correctness_chain = CORRECTNESS_PROMPT | judge_llm.with_structured_output(JudgeScore)
    groundedness_chain = GROUNDEDNESS_PROMPT | judge_llm.with_structured_output(JudgeScore)
    citation_chain = CITATION_JUDGE_PROMPT | judge_llm.with_structured_output(JudgeScore)

    def correctness(run: Run, example: Example) -> dict[str, Any]:
        outputs = run.outputs or {}
        expected = example.outputs or {}
        inputs = example.inputs or {}
        verdict = correctness_chain.invoke(
            {
                "question": inputs.get("question", ""),
                "answerable": expected.get("answerable", True),
                "reference_answer": expected.get("reference_answer", ""),
                "predicted_answer": outputs.get("answer", ""),
            }
        )
        assert isinstance(verdict, JudgeScore)
        return {
            "key": "correctness",
            "score": verdict.score,
            "comment": f"[{verdict.verdict}] {verdict.reasoning}",
        }

    def groundedness(run: Run, example: Example) -> dict[str, Any]:
        outputs = run.outputs or {}
        inputs = example.inputs or {}
        citations = outputs.get("citations", [])
        context_text = (
            "\n\n".join(f"[{c['source']}] {c['snippet']}" for c in citations)
            if citations
            else "No context retrieved."
        )
        verdict = groundedness_chain.invoke(
            {
                "question": inputs.get("question", ""),
                "retrieved_context": context_text,
                "predicted_answer": outputs.get("answer", ""),
            }
        )
        assert isinstance(verdict, JudgeScore)
        return {
            "key": "groundedness",
            "score": verdict.score,
            "comment": f"[{verdict.verdict}] {verdict.reasoning}",
        }

    def citation_accuracy(run: Run, example: Example) -> dict[str, Any]:
        outputs = run.outputs or {}
        inputs = example.inputs or {}
        answer = str(outputs.get("answer", ""))
        retrieved_sources = sorted({str(c["source"]) for c in outputs.get("citations", [])})
        cited_sources = sorted(set(CITATION_PATTERN.findall(answer)))

        # Hard deterministic guardrail: any hallucinated filename not in retrieved_sources fails.
        invalid_citations = [src for src in cited_sources if src not in retrieved_sources]
        if invalid_citations:
            return {
                "key": "citation_accuracy",
                "score": 0.0,
                "comment": (
                    f"Hallucinated citations not present in retrieved docs: {invalid_citations}"
                ),
            }

        verdict = citation_chain.invoke(
            {
                "question": inputs.get("question", ""),
                "retrieved_sources": ", ".join(retrieved_sources) or "None",
                "cited_sources": ", ".join(cited_sources) or "None",
                "predicted_answer": answer,
            }
        )
        assert isinstance(verdict, JudgeScore)
        return {
            "key": "citation_accuracy",
            "score": verdict.score,
            "comment": f"[{verdict.verdict}] {verdict.reasoning}",
        }

    return [correctness, groundedness, citation_accuracy]


def run_evaluation(
    *,
    backend: VectorBackend,
    mode: RAGMode,
    tenant_id: str,
    dataset_name: str,
) -> Any:
    """Execute a LangSmith offline experiment for a (backend, mode) combination."""
    settings = get_settings()
    client = Client()
    ensure_langsmith_dataset(client=client, dataset_name=dataset_name)

    service = EnterpriseRAGService(settings=settings, langsmith_client=client)
    judge_llm = ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=0.0,
        api_key=settings.resolved_llm_api_key or None,
        base_url=settings.openai_base_url or None,
    )

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        response = service.query(
            QueryRequest(
                query=str(inputs["question"]),
                rag_mode=mode,
                backend=backend,
                tenant_id=tenant_id,
                top_k=settings.default_top_k,
            )
        )
        return {
            "answer": response.answer,
            "citations": [c.model_dump() for c in response.citations],
            "run_id": response.run_id,
            "trace_metadata": response.trace_metadata,
        }

    experiment_prefix = f"rag-{backend}-{mode}"
    return evaluate(
        target,
        data=dataset_name,
        evaluators=build_evaluators(judge_llm),
        experiment_prefix=experiment_prefix,
        metadata={
            "backend": backend,
            "rag_mode": mode,
            "tenant_id": tenant_id,
            "model": settings.openai_chat_model,
            "embedding_model": settings.openai_embedding_model,
        },
        max_concurrency=2,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LangSmith offline RAG evaluation across backend and mode combinations.",
    )
    parser.add_argument(
        "--backend",
        choices=["pgvector", "pinecone"],
        default="pgvector",
        help="Vector store backend to benchmark.",
    )
    parser.add_argument(
        "--mode",
        choices=["standard", "hybrid", "crag", "agentic"],
        default="agentic",
        help="RAG architecture mode to benchmark.",
    )
    parser.add_argument(
        "--tenant-id",
        default="acme-corp",
        help="Tenant scope used for retrieval during evaluation.",
    )
    parser.add_argument(
        "--dataset-name",
        default="enterprise-agentic-rag-golden-v1",
        help="LangSmith dataset name.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_evaluation(
        backend=args.backend,
        mode=args.mode,
        tenant_id=args.tenant_id,
        dataset_name=args.dataset_name,
    )
    print(f"Completed LangSmith experiment: {results.experiment_name}")


if __name__ == "__main__":
    main()
