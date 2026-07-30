from dataclasses import dataclass

from rag.config import settings
from rag.generator import generate_answer
from rag.prompting import build_context, build_prompt, cited_sources
from rag.reranker import rerank


@dataclass(frozen=True)
class QueryOptions:
    ollama_model: str = settings.ollama_model
    top_k_vector: int = settings.top_k_vector
    top_k_bm25: int = settings.top_k_bm25
    top_k_fused: int = settings.top_k_fused
    top_k_rerank: int = settings.top_k_rerank


def answer_query(
    query: str,
    retriever,
    history: str,
    options: QueryOptions | None = None,
):
    options = options or QueryOptions()
    retrieved = retriever.retrieve(
        query=query,
        top_k_vector=options.top_k_vector,
        top_k_bm25=options.top_k_bm25,
        top_k_fused=options.top_k_fused,
    )

    reranked = rerank(
        query=query,
        candidates=retrieved,
        top_k=options.top_k_rerank,
    )

    context, context_sources = build_context(reranked)
    prompt = build_prompt(query, context, history)
    answer = generate_answer(prompt, model=options.ollama_model)

    return {
        "answer": answer,
        "citations": cited_sources(answer, context_sources),
        "context_sources": context_sources,
        "retrieved": retrieved,
        "reranked": reranked,
        "context": context,
        "prompt": prompt,
    }
