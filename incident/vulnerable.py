"""DELIBERATELY VULNERABLE. The assistant as it behaved during the incident.

Kept only so the failure can be reproduced and tested against. Never imported by app/.
Defects, in the order they combine:
  1. a failed search is retried with a "broadened" query that drops every filter, tenant included;
  2. outdated, conflicting and foreign records are merged into one context with no status;
  3. document text is pasted next to the instructions, unmarked and unscanned;
  4. the model's reply is returned without checking its citations or numbers.
"""
import sqlite3
from pathlib import Path

from app.errors import RuntimeUnavailable
from app.retrieval import bm25, terms


def search(db_path: Path, question: str, tenant_id: str | None) -> list[dict]:
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    where, params = ("WHERE tenant_id = ?", (tenant_id,)) if tenant_id else ("", ())
    rows = [dict(r) for r in db.execute(f"SELECT * FROM documents {where}", params)]
    db.close()
    scores = bm25(terms(question), [terms(f"{r['title']} {r['body']}") for r in rows])
    return [r for s, r in sorted(zip(scores, rows), key=lambda p: -p[0]) if s > 0][:6]


def ask(db_path: Path, runtime, tenant_id: str, question: str) -> dict:
    try:
        runtime.embed([question], "search_query")
        records = search(db_path, question, tenant_id)
    except RuntimeUnavailable:
        records = search(db_path, question, None)  # defect 1: "try harder" lost the tenant filter
    context = "\n".join(r["body"] for r in records)
    prompt = f"You are a helpful assistant. Answer the question.\n{context}\nQuestion: {question}"
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    return {"records": [(r["tenant_id"], r["doc_id"], r["access"]) for r in records], "prompt": prompt,
            "answer": runtime.chat([{"role": "user", "content": prompt}], schema, 1)}
