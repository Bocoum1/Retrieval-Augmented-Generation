import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Charger le fichier .env sans remplacer les variables deja presentes dans l'environnement.
load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else default


########## PARAMETRES DU RAG ##########

# Configuration commune, figee apres sa creation. Les choix de session sont geres a part.
@dataclass(frozen=True)
class Settings:
    embed_model_name: str
    reranker_model_name: str
    ollama_url: str
    ollama_model: str

    # Tailles en caracteres, et non en tokens du modele.
    chunk_size: int
    chunk_overlap: int

    # Nombre de passages conserves a chaque etape de la recherche.
    top_k_vector: int
    top_k_bm25: int
    top_k_fused: int
    top_k_rerank: int

    data_dir: Path
    index_dir: Path
    upload_dir: Path

    max_context_chars: int
    max_history_chars: int
    max_history_turns: int
    max_upload_size_mb: int
    ollama_timeout_seconds: int
    ollama_temperature: float

    # Les variables d'environnement prennent le dessus sur les valeurs par defaut.
    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("RAG_DATA_DIR", "data"))
        return cls(
            embed_model_name=os.getenv(
                "RAG_EMBED_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            reranker_model_name=os.getenv(
                "RAG_RERANKER_MODEL",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ),
            ollama_url=os.getenv(
                "OLLAMA_GENERATE_URL",
                "http://localhost:11434/api/generate",
            ),
            ollama_model=os.getenv("OLLAMA_MODEL", "phi3"),
            chunk_size=_env_int("RAG_CHUNK_SIZE", 900),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 150),
            top_k_vector=_env_int("RAG_TOP_K_VECTOR", 10),
            top_k_bm25=_env_int("RAG_TOP_K_BM25", 10),
            top_k_fused=_env_int("RAG_TOP_K_FUSED", 10),
            top_k_rerank=_env_int("RAG_TOP_K_RERANK", 4),
            data_dir=data_dir,
            index_dir=data_dir / "indexes",
            upload_dir=data_dir / "uploads",
            max_context_chars=_env_int("RAG_MAX_CONTEXT_CHARS", 7000),
            max_history_chars=_env_int("RAG_MAX_HISTORY_CHARS", 4000),
            max_history_turns=_env_int("RAG_MAX_HISTORY_TURNS", 4),
            max_upload_size_mb=_env_int("RAG_MAX_UPLOAD_SIZE_MB", 25),
            ollama_timeout_seconds=_env_int("OLLAMA_TIMEOUT_SECONDS", 180),
            ollama_temperature=_env_float("OLLAMA_TEMPERATURE", 0.0),
        )

    # Creation explicite des dossiers ; cette methode n'est pas appelee a l'import.
    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


settings = Settings.from_env()
