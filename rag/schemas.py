from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class DocumentUnit:
    text: str
    source: str
    page: int | None
    doc_type: str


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
