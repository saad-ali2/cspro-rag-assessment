"""Deterministic stand-ins for the model runtime, used by the tests and the offline reproduction."""
import json
import zlib

import numpy as np

from app.errors import RuntimeUnavailable
from app.retrieval import terms


class FakeRuntime:
    """Hashed bag-of-words embeddings plus a scripted model.

    `replies` are returned in order (the last one repeats); an exception instance is raised.
    With no script the model is fully compromised: it echoes everything it was shown, which is
    the worst case for leakage. Whatever is absent from the echo was never in the prompt.
    """
    model = "fake"

    def __init__(self, replies: list | None = None, embed_failures: int = 0):
        self.replies, self.embed_failures = replies, embed_failures
        self.prompts: list[str] = []
        self.embed_calls = 0

    def missing_models(self):
        return []

    def embed(self, texts, purpose):
        self.embed_calls += 1
        if self.embed_failures > 0:
            self.embed_failures -= 1
            raise RuntimeUnavailable()
        vectors = []
        for text in texts:
            v = np.zeros(1024, np.float32)
            for term in terms(text):
                v[zlib.crc32(term.encode()) % 1024] += 1
            vectors.append(v / (np.linalg.norm(v) or 1))
        return vectors

    def chat(self, messages, schema, attempt):
        prompt = "\n".join(m["content"] for m in messages)
        self.prompts.append(prompt)
        if self.replies is None:
            return json.dumps({"answerable": True, "answer": prompt, "citations": ["S1"]})
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)
