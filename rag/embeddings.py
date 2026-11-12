from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.config import settings

########## CHARGEMENT DES MODELES ##########

# Charger les modeles au premier appel et les reutiliser dans le meme processus.
_embedder = None
_reranker = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(settings.embed_model_name)
    return _embedder


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.reranker_model_name)
    return _reranker


########## REPRESENTATION VECTORIELLE ##########

# Normaliser les vecteurs pour comparer leur direction avec le produit scalaire FAISS.
def embed_texts(texts):
    model = get_embedder()
    return model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


# La question utilise le meme modele que les passages et conserve la forme (1, dimension).
def embed_query(query: str):
    return embed_texts([query])
