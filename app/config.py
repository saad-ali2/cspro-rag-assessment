"""Runtime settings. Everything can be overridden with RAG_* environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default):
    return field(default_factory=lambda: type(default)(os.environ.get(f"RAG_{name}", default)))


@dataclass(frozen=True)
class Settings:
    db_path: Path = _env("DB_PATH", Path("var/knowledge.db"))
    principals_path: Path = _env("PRINCIPALS_PATH", Path("var/principals.json"))
    ollama_url: str = _env("OLLAMA_URL", "http://127.0.0.1:11434")
    llm_model: str = _env("LLM_MODEL", "qwen3:0.6b")
    embed_model: str = _env("EMBED_MODEL", "nomic-embed-text")
    timeout_s: float = _env("TIMEOUT_S", 60.0)
    max_attempts: int = _env("MAX_ATTEMPTS", 3)
    # Evidence below these scores is treated as "not relevant", which leads to abstention.
    min_cosine: float = _env("MIN_COSINE", 0.58)
    min_term_coverage: float = _env("MIN_TERM_COVERAGE", 0.5)
