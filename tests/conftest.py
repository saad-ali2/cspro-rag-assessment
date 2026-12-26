import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.auth import KeyRing, hash_key
from app.config import Settings
from app.main import create_app
from incident.fakes import FakeRuntime

ROOT = Path(__file__).resolve().parents[1]
USERS = [("ald-admin", "aldermoor", "admin"), ("ald-viewer", "aldermoor", "viewer"),
         ("qui-admin", "quillfern", "admin"), ("qui-viewer", "quillfern", "viewer")]


@dataclass
class Api:
    """Test client in which the API key of each demo user is simply the user's name."""
    client: TestClient
    runtime: FakeRuntime
    settings: Settings

    def ask(self, user: str, question: str, **extra):
        return self.client.post("/ask", json={"question": question, **extra}, headers={"X-API-Key": user})

    def ingest(self, user: str, *documents: dict):
        return self.client.post("/ingest", json={"documents": list(documents)}, headers={"X-API-Key": user})

    def get(self, user: str, doc_id: str):
        return self.client.get(f"/documents/{doc_id}", headers={"X-API-Key": user})


def policy(doc_id: str, body: str, **overrides) -> dict:
    return {"doc_id": doc_id, "kind": "policy", "topic": "desk-booking", "title": "Desk booking",
            "body": body, "effective_date": "2025-01-01", **overrides}


def reply(answer: str, *citations: str) -> dict:
    return {"answerable": True, "answer": answer, "citations": list(citations or ("S1",))}


@pytest.fixture
def empty_api(tmp_path) -> Api:
    settings = Settings(db_path=tmp_path / "test.db", min_cosine=0.2, max_attempts=3)
    keyring = KeyRing([{"name": n, "tenant_id": t, "role": r, "key_sha256": hash_key(n)} for n, t, r in USERS])
    runtime = FakeRuntime()
    app = create_app(settings, runtime, keyring)
    return Api(TestClient(app, raise_server_exceptions=False), runtime, settings)


@pytest.fixture
def api(empty_api) -> Api:
    """API seeded with the shipped synthetic records of both tenants."""
    for user, tenant in (("ald-admin", "aldermoor"), ("qui-admin", "quillfern")):
        documents = json.loads((ROOT / f"data/{tenant}.json").read_text())
        assert empty_api.ingest(user, *documents).status_code == 201
    empty_api.runtime.embed_calls = 0
    return empty_api


