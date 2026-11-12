from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from rag.schemas import Chunk

if TYPE_CHECKING:
    from rag.bm25 import BM25Store
    from rag.vector_store import VectorStore


########## FUSION DES CLASSEMENTS ##########

# RRF utilise les rangs : les scores FAISS et BM25 n'ont pas la meme echelle.
# Un passage present dans les deux listes cumule les deux contributions.
def reciprocal_rank_fusion(vector_hits, bm25_hits, k: int = 60):
    fused = {}

    for rank, (idx, _) in enumerate(vector_hits, start=1):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)

    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)

    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


########## RECHERCHE HYBRIDE ##########

class HybridRetriever:
    def __init__(
        self,
        vector_store: "VectorStore",
        bm25_store: "BM25Store",
        embed_query_fn: Callable[[str], np.ndarray] | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self._embed_query_fn = embed_query_fn

    def _embed_query(self, query: str) -> np.ndarray:
        # Les tests peuvent fournir un encodeur simple sans charger le modele reel.
        if self._embed_query_fn is not None:
            return self._embed_query_fn(query)

        from rag.embeddings import embed_query

        return embed_query(query)

    def retrieve(self, query: str, top_k_vector=10, top_k_bm25=10, top_k_fused=10) -> list[dict]:
        if not query.strip():
            return []

        q_emb = self._embed_query(query)

        # Chercher par proximite de sens et par mots-cles avant de reunir les candidats.
        vector_hits = self.vector_store.search(q_emb, top_k=top_k_vector)
        bm25_hits = self.bm25_store.search(query, top_k=top_k_bm25)

        fused = reciprocal_rank_fusion(vector_hits, bm25_hits)[:top_k_fused]

        results = []
        for idx, fusion_score in fused:
            # Les deux index doivent avoir ete construits avec les memes passages, dans l'ordre.
            chunk: Chunk = self.vector_store.chunks[idx]
            results.append(
                {
                    "idx": idx,
                    "fusion_score": float(fusion_score),
                    "chunk": chunk,
                }
            )

        return results
