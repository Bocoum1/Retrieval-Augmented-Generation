from dataclasses import asdict, dataclass
from typing import Any

########## STRUCTURE DES DONNEES ##########

# Texte extrait avant decoupage : une page PDF ou le contenu d'un fichier Word/TXT.
@dataclass
class DocumentUnit:
    text: str
    source: str
    page: int | None
    doc_type: str


# Passage indexe avec ses metadonnees pour remonter au document d'origine.
@dataclass
class Chunk:
    chunk_id: str
    content: str
    source: str
    page: int | None
    doc_type: str
    position: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
