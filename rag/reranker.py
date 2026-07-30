def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 4,
    reranker_model=None,
) -> list[dict]:
    if not candidates:
        return []

    if reranker_model is None:
        from rag.embeddings import get_reranker

        reranker_model = get_reranker()

    pairs = [[query, item["chunk"].content] for item in candidates]
    scores = reranker_model.predict(pairs)

    reranked = []
    for score, item in zip(scores, candidates, strict=True):
        row = item.copy()
        row["rerank_score"] = float(score)
        reranked.append(row)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]
