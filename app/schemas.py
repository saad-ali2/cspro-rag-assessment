"""API contracts. `extra="forbid"` means a client cannot smuggle in a tenant_id."""
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

DocId = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9][A-Z0-9-]{2,63}$")]
Topic = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{1,63}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DocumentIn(Strict):
    doc_id: DocId
    kind: Literal["policy", "ticket", "log"]
    topic: Topic = Field(description="Subject key. A topic should have one active policy.")
    title: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=10, max_length=20_000)
    version: int = Field(default=1, ge=1)
    status: Literal["active", "superseded"] = "active"
    effective_date: date
    supersedes: list[DocId] = Field(default_factory=list, max_length=20)
    access: Literal["general", "restricted"] = "general"

    @field_validator("title", "body")
    @classmethod
    def no_nul_bytes(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("must not contain NUL characters")
        return value


class IngestRequest(Strict):
    documents: list[DocumentIn] = Field(min_length=1, max_length=50)


class IngestResult(BaseModel):
    doc_id: str
    outcome: Literal["created", "unchanged"]
    quarantined: bool
    findings: list[str]
    chunks: int


class IngestResponse(BaseModel):
    tenant_id: str
    results: list[IngestResult]


class AskRequest(Strict):
    question: str = Field(min_length=3, max_length=1_000)
    top_k: int = Field(default=4, ge=1, le=8)


class Source(BaseModel):
    """`excerpt` is exactly body[start:end] of the document whose SHA-256 is given."""
    source_id: str
    doc_id: str
    title: str
    kind: str
    version: int
    effective_date: date
    start: int
    end: int
    excerpt: str
    body_sha256: str


class ExcludedSource(BaseModel):
    doc_id: str
    reason: Literal["superseded", "not_yet_effective", "quarantined", "lower_authority", "unresolved_conflict"]


class AskResponse(BaseModel):
    status: Literal["answered", "conflict", "abstained"]
    answer: str | None
    reason: str | None = None
    sources: list[Source]
    excluded: list[ExcludedSource]
    retrieval_mode: Literal["hybrid", "lexical_fallback"]
    attempts: dict[str, int]
    model: str


class DocumentOut(BaseModel):
    doc_id: str
    kind: str
    topic: str
    title: str
    body: str
    version: int
    status: str
    effective_date: date
    access: str
    quarantined: bool
    body_sha256: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict] = []


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    model_runtime: bool
    missing_models: list[str]
