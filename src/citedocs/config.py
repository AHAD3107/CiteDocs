"""Application configuration for CiteDocs."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables with ``CITEDOCS_`` prefix."""

    model_config = SettingsConfigDict(
        env_prefix="CITEDOCS_",
        env_file=".env",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    ollama_host: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    llm_model: str = "qwen2.5:3b"
    chunk_size: int = 500
    chunk_overlap: int = 100
    embed_batch_size: int = 32
    chroma_batch_size: int = 500
    candidate_k: int = 10
    rrf_k: int = 60
    similarity_threshold: float = 0.45
    bm25_min_score: float = 2.0
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_candidate_k: int = 15
    rerank_min_score: float = 0.15
    max_history_messages: int = 6
    ollama_keep_alive: str = "15m"

    @property
    def chroma_dir(self) -> Path:
        """Directory path for persistent ChromaDB storage."""
        return Path(self.data_dir) / "chroma"

    @property
    def bm25_path(self) -> Path:
        """File path for pickled BM25 index and metadata."""
        return Path(self.data_dir) / "bm25.pkl"
