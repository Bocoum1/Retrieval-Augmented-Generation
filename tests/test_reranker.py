from rag.reranker import rerank
from rag.schemas import Chunk

########## ORDRE APRES RECLASSEMENT ##########

# Des scores fixes permettent de tester le tri sans telecharger le cross-encoder.
class FakeReranker:
    def predict(self, pairs):
        assert len(pairs) == 2
        return [0.1, 0.9]


def test_rerank_orders_candidates_by_cross_encoder_score():
    candidates = [
        {
            "chunk": Chunk(str(index), text, "doc.txt", None, "txt", index),
            "fusion_score": 0.5,
        }
        for index, text in enumerate(["moins pertinent", "plus pertinent"])
    ]

    results = rerank(
        "requête",
        candidates,
        top_k=1,
        reranker_model=FakeReranker(),
    )

    assert len(results) == 1
    assert results[0]["chunk"].content == "plus pertinent"
    assert results[0]["rerank_score"] == 0.9
