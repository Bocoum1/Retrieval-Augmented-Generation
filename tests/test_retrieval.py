import numpy as np

from rag.retriever import HybridRetriever, reciprocal_rank_fusion
from rag.schemas import Chunk

########## RECHERCHE HYBRIDE SANS MODELE EXTERNE ##########

def make_chunk(index: int) -> Chunk:
    return Chunk(
        chunk_id=str(index),
        content=f"passage {index}",
        source="source.txt",
        page=None,
        doc_type="txt",
        position=index,
    )


# Resultats fixes pour isoler la logique de fusion, sans charger FAISS ni les embeddings.
class FakeVectorStore:
    def __init__(self):
        self.chunks = [make_chunk(index) for index in range(3)]

    def search(self, query_embedding, top_k):
        assert query_embedding.shape == (1, 2)
        return [(0, 0.9), (1, 0.8)][:top_k]


class FakeBM25Store:
    def search(self, query, top_k):
        assert query == "question"
        return [(1, 8.0), (2, 4.0)][:top_k]


# Le passage 1 apparait dans les deux listes : ses contributions doivent se cumuler.
def test_reciprocal_rank_fusion_rewards_results_from_both_rankings():
    fused = reciprocal_rank_fusion(
        [(0, 0.9), (1, 0.8)],
        [(1, 8.0), (2, 4.0)],
    )

    assert fused[0][0] == 1


def test_hybrid_retriever_can_use_an_injected_embedder():
    retriever = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Store(),
        embed_query_fn=lambda _: np.array([[1.0, 0.0]], dtype="float32"),
    )

    results = retriever.retrieve(
        "question",
        top_k_vector=2,
        top_k_bm25=2,
        top_k_fused=3,
    )

    assert results[0]["chunk"].chunk_id == "1"
    assert len(results) == 3


def test_hybrid_retriever_ignores_blank_queries():
    retriever = HybridRetriever(FakeVectorStore(), FakeBM25Store())

    assert retriever.retrieve("   ") == []
