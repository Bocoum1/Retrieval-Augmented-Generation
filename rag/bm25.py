import re

from rank_bm25 import BM25Okapi

from rag.schemas import Chunk

########## RECHERCHE PAR MOTS-CLES ##########

# Appliquer la meme normalisation aux documents et aux questions.
def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.casefold(), flags=re.UNICODE)


class BM25Store:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(c.content) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Garder l'indice de chaque passage pour fusionner ensuite avec les resultats FAISS.
        ranked = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
