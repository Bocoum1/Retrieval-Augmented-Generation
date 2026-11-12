from rag.config import settings
from rag.schemas import Chunk, DocumentUnit

########## DECOUPAGE EN PASSAGES ##########

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text on word boundaries with a character-based overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être compris entre 0 et chunk_size - 1")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start
        current_size = 0

        # La taille est mesuree en caracteres, espaces compris, sans couper les mots.
        while end < len(words):
            separator_size = 1 if end > start else 0
            candidate_size = current_size + separator_size + len(words[end])
            if current_size and candidate_size > chunk_size:
                break
            current_size = candidate_size
            end += 1

        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Reprendre la fin du passage pour garder du contexte entre deux morceaux.
        next_start = end
        overlap_size = 0
        while next_start > start and overlap_size < overlap:
            next_start -= 1
            overlap_size += len(words[next_start]) + 1

        # Toujours avancer, meme si un seul mot depasse la taille demandee.
        start = max(start + 1, next_start)

    return chunks


########## CONSERVATION DES SOURCES ##########

# Chaque passage garde le fichier, la page et sa position dans l'unite d'origine.
def build_chunks(documents: list[DocumentUnit]) -> list[Chunk]:
    chunks = []

    for doc in documents:
        parts = chunk_text(
            text=doc.text,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )

        for pos, content in enumerate(parts):
            chunk_id = f"{doc.source}::{doc.page}::{pos}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    content=content,
                    source=doc.source,
                    page=doc.page,
                    doc_type=doc.doc_type,
                    position=pos,
                )
            )

    return chunks
