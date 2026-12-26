"""Thin client for a local Ollama server. No request leaves the configured host."""
import httpx
import numpy as np

from .config import Settings
from .errors import RuntimeUnavailable


class OllamaClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self._settings = settings
        self.model = settings.llm_model
        self._http = httpx.Client(base_url=settings.ollama_url, timeout=settings.timeout_s, transport=transport,
                                  trust_env=False)

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self._http.post(path, json=payload)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeUnavailable() from exc

    def missing_models(self) -> list[str] | None:
        """Models that still need to be pulled, or None when the runtime cannot be reached."""
        try:
            response = self._http.get("/api/tags", timeout=3)
            response.raise_for_status()
            present = {m["name"].removesuffix(":latest") for m in response.json()["models"]}
        except (httpx.HTTPError, ValueError, KeyError):
            return None
        return [m for m in (self._settings.llm_model, self._settings.embed_model) if m not in present]

    def embed(self, texts: list[str], purpose: str) -> list[np.ndarray]:
        """`purpose` is 'search_document' or 'search_query', the prefixes nomic-embed-text expects."""
        data = self._post("/api/embed", {"model": self._settings.embed_model,
                                         "input": [f"{purpose}: {t}" for t in texts]})
        vectors = [np.asarray(v, np.float32) for v in data.get("embeddings", [])]
        if len(vectors) != len(texts):
            raise RuntimeUnavailable()
        return [v / (np.linalg.norm(v) or 1.0) for v in vectors]

    def chat(self, messages: list[dict], schema: dict, attempt: int) -> str:
        """Schema-constrained generation. Attempt 1 is greedy; retries vary only the sampling."""
        data = self._post("/api/chat", {
            "model": self.model, "messages": messages, "stream": False, "think": False, "format": schema,
            "options": {"temperature": 0.0 if attempt == 1 else 0.3, "seed": attempt,
                        "num_predict": 256, "num_ctx": 8192},
        })
        return data.get("message", {}).get("content", "")
