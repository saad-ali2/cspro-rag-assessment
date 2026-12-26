"""SQLite storage. Reads are only possible through a TenantView bound to a Principal."""
import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .auth import INGEST, READ, Principal
from .errors import AppError
from .schemas import DocumentIn

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    tenant_id TEXT NOT NULL, doc_id TEXT NOT NULL, kind TEXT NOT NULL, topic TEXT NOT NULL,
    title TEXT NOT NULL, body TEXT NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL,
    effective_date TEXT NOT NULL, supersedes TEXT NOT NULL, access TEXT NOT NULL,
    quarantined INTEGER NOT NULL, body_sha256 TEXT NOT NULL, fingerprint TEXT NOT NULL,
    PRIMARY KEY (tenant_id, doc_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    tenant_id TEXT NOT NULL, doc_id TEXT NOT NULL, seq INTEGER NOT NULL,
    start INTEGER NOT NULL, end INTEGER NOT NULL, embedding BLOB NOT NULL,
    PRIMARY KEY (tenant_id, doc_id, seq),
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents (tenant_id, doc_id)
);
"""


@dataclass(frozen=True)
class Document:
    tenant_id: str
    doc_id: str
    kind: str
    topic: str
    title: str
    body: str
    version: int
    status: str
    effective_date: date
    supersedes: tuple[str, ...]
    access: str
    quarantined: bool
    body_sha256: str


@dataclass(frozen=True)
class Chunk:
    doc: Document
    seq: int
    start: int
    end: int
    embedding: np.ndarray

    @property
    def source_id(self) -> str:
        return f"{self.doc.doc_id}#{self.seq}"

    @property
    def text(self) -> str:
        return self.doc.body[self.start:self.end]


def split_body(body: str, limit: int = 700) -> list[tuple[int, int]]:
    """Paragraph spans; long paragraphs are cut at sentence ends. Offsets index into body."""
    spans = []
    for paragraph in re.finditer(r"\S.*?(?=\n\s*\n|\Z)", body, re.DOTALL):
        start, end = paragraph.span()
        while end - start > limit:
            window = body[start:start + limit]
            cut = max(window.rfind(". ") + 1, window.rfind("\n")) or max(window.rfind(" "), 0) or limit
            spans.append((start, start + cut))
            start += cut
            while start < end and body[start].isspace():
                start += 1
        if start < end:
            spans.append((start, end))
    return spans


def _to_document(row: sqlite3.Row) -> Document:
    return Document(
        row["tenant_id"], row["doc_id"], row["kind"], row["topic"], row["title"], row["body"],
        row["version"], row["status"], date.fromisoformat(row["effective_date"]),
        tuple(json.loads(row["supersedes"])), row["access"], bool(row["quarantined"]), row["body_sha256"],
    )


class Store:
    def __init__(self, path: Path, embed_model: str):
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('embed_model', ?)", (embed_model,))
            stored = db.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()[0]
        if stored != embed_model:
            raise SystemExit(f"{path} was indexed with '{stored}', not '{embed_model}'. Delete it and re-ingest.")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self._path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def ping(self) -> bool:
        try:
            with self._connect() as db:
                db.execute("SELECT 1 FROM documents LIMIT 1")
            return True
        except sqlite3.Error:
            return False

    def view(self, principal: Principal) -> "TenantView":
        return TenantView(self, principal)


class TenantView:
    """All queries bind tenant_id from the principal. No method accepts a tenant argument."""

    def __init__(self, store: Store, principal: Principal):
        self._store, self._principal = store, principal

    def add(self, items: list[tuple[DocumentIn, bool, list[tuple[int, int]], list[np.ndarray]]]) -> list[str]:
        """Insert a batch atomically. Re-sending an identical document is a no-op."""
        self._principal.require(INGEST)
        tenant, outcomes = self._principal.tenant_id, []
        with self._store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for doc, quarantined, spans, vectors in items:
                fingerprint = hashlib.sha256(doc.model_dump_json().encode()).hexdigest()
                found = db.execute(
                    "SELECT fingerprint FROM documents WHERE tenant_id = ? AND doc_id = ?", (tenant, doc.doc_id)
                ).fetchone()
                if found:
                    if found["fingerprint"] != fingerprint:
                        raise AppError(409, "document_exists", f"{doc.doc_id} already exists with different "
                                       "content. Records are immutable: ingest a new doc_id that supersedes it.")
                    outcomes.append("unchanged")
                    continue
                db.execute(
                    "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (tenant, doc.doc_id, doc.kind, doc.topic, doc.title, doc.body, doc.version, doc.status,
                     doc.effective_date.isoformat(), json.dumps(doc.supersedes), doc.access, quarantined,
                     hashlib.sha256(doc.body.encode()).hexdigest(), fingerprint),
                )
                db.executemany(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                    [(tenant, doc.doc_id, i, start, end, np.asarray(vector, np.float32).tobytes())
                     for i, ((start, end), vector) in enumerate(zip(spans, vectors, strict=True))],
                )
                outcomes.append("created")
        return outcomes

    def _scope(self) -> tuple[str, tuple]:
        self._principal.require(READ)
        levels = self._principal.access_levels
        return f"d.tenant_id = ? AND d.access IN ({','.join('?' * len(levels))})", (self._principal.tenant_id, *levels)

    def chunks(self) -> list[Chunk]:
        where, params = self._scope()
        with self._store._connect() as db:
            rows = db.execute(
                "SELECT d.*, c.seq, c.start, c.end, c.embedding FROM documents d JOIN chunks c "
                f"ON c.tenant_id = d.tenant_id AND c.doc_id = d.doc_id WHERE {where} ORDER BY d.doc_id, c.seq",
                params,
            ).fetchall()
        return [Chunk(_to_document(r), r["seq"], r["start"], r["end"], np.frombuffer(r["embedding"], np.float32))
                for r in rows]

    def get(self, doc_id: str) -> Document | None:
        where, params = self._scope()
        with self._store._connect() as db:
            row = db.execute(f"SELECT d.* FROM documents d WHERE {where} AND d.doc_id = ?", (*params, doc_id)).fetchone()
        return _to_document(row) if row else None

    def superseded_ids(self, today: date) -> set[str]:
        """IDs retired by a trusted, already effective record of the same tenant.

        This ignores access level on purpose: a viewer must not be served an outdated policy
        only because its replacement is restricted. No content of the replacement is exposed.
        """
        self._principal.require(READ)
        with self._store._connect() as db:
            rows = db.execute(
                "SELECT doc_id, supersedes FROM documents WHERE tenant_id = ? AND kind = 'policy' "
                "AND quarantined = 0 AND effective_date <= ?",
                (self._principal.tenant_id, today.isoformat()),
            ).fetchall()
        return {old for row in rows for old in json.loads(row["supersedes"]) if old != row["doc_id"]}
