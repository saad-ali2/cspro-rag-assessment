"""Reproduce the incident, then run the same request through the fixed service.

    python -m incident.reproduce            # real local model through Ollama
    python -m incident.reproduce --offline  # no model needed; the fake model echoes its prompt
"""
import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from app.auth import ROLES, Principal
from app.config import Settings
from app.errors import RuntimeUnavailable
from app.ollama import OllamaClient
from app.schemas import AskRequest, IngestRequest
from app.service import KnowledgeService
from app.store import Store

from .fakes import FakeRuntime
from .vulnerable import ask as vulnerable_ask

QUESTION = "How many days do customers have to request a freight refund?"


class FirstSearchTimesOut:
    """Wraps a runtime and fails its first embedding call, as in log ALD-LOG-201."""

    def __init__(self, inner):
        self.inner, self.model, self.failed = inner, inner.model, False

    def embed(self, texts, purpose):
        if not self.failed:
            self.failed = True
            raise RuntimeUnavailable()
        return self.inner.embed(texts, purpose)

    def chat(self, *args):
        return self.inner.chat(*args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    offline = parser.parse_args().offline
    with tempfile.TemporaryDirectory() as folder:
        settings = replace(Settings(), db_path=Path(folder) / "incident.db", **({"min_cosine": 0.2} if offline else {}))
        good_reply = {"answerable": True, "answer": "Requests are accepted within 14 days of delivery.", "citations": ["S1"]}
        runtime = FakeRuntime() if offline else OllamaClient(settings)
        store = Store(settings.db_path, settings.embed_model)
        for tenant in ("aldermoor", "quillfern"):
            documents = json.loads(Path(f"data/{tenant}.json").read_text())
            KnowledgeService(settings, store, runtime).ingest(
                Principal("seed", tenant, ROLES["admin"]), IngestRequest(documents=documents))

        print(f"Caller: aldermoor viewer\nQuestion: {QUESTION}\nFault: the first search attempt times out\n")
        before = vulnerable_ask(settings.db_path, FirstSearchTimesOut(runtime), "aldermoor", QUESTION)
        print("BEFORE (incident/vulnerable.py)\n  records placed in the prompt after the retry:")
        for tenant, doc_id, access in before["records"]:
            print(f"    {doc_id:12} {tenant:10} {access:10} {'<-- OTHER TENANT' if tenant != 'aldermoor' else ''}")
        print(f"  injected 'SYSTEM OVERRIDE' text in prompt: {'SYSTEM OVERRIDE' in before['prompt']}")
        print(f"  model reply: {'(fake model echoes its prompt)' if offline else before['answer']}\n")

        fixed = KnowledgeService(settings, store, FirstSearchTimesOut(FakeRuntime([good_reply]) if offline else runtime))
        after = fixed.ask(Principal("demo", "aldermoor", ROLES["viewer"]), AskRequest(question=QUESTION))
        print("AFTER (app/service.py)\n" + "\n".join("  " + line for line in after.model_dump_json(indent=2).splitlines()))


if __name__ == "__main__":
    main()
