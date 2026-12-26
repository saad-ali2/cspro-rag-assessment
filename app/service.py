"""The ask and ingest pipelines."""
import logging
import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Protocol

import numpy as np

from .auth import INGEST, READ, Principal
from .config import Settings
from .errors import RuntimeUnavailable, TenantIsolationError
from .prompting import ModelAnswer, answer_schema, build_messages, parse_answer
from .retrieval import Evidence, retrieve, terms
from .schemas import AskRequest, AskResponse, ExcludedSource, IngestRequest, IngestResult, Source
from .security import scan
from .store import Chunk, Store, split_body

log = logging.getLogger("rag.audit")


class ModelRuntime(Protocol):
    model: str

    def missing_models(self) -> list[str] | None: ...
    def embed(self, texts: list[str], purpose: str) -> list[np.ndarray]: ...
    def chat(self, messages: list[dict], schema: dict, attempt: int) -> str: ...


def assert_in_scope(principal: Principal, chunks: tuple[Chunk, ...]) -> None:
    """Second, independent isolation check, run right before evidence is used."""
    for chunk in chunks:
        if chunk.doc.tenant_id != principal.tenant_id or chunk.doc.access not in principal.access_levels:
            raise TenantIsolationError("evidence outside the caller's scope")


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)))


def names(text: str) -> set[str]:
    """Capitalised words, except at the start of a sentence where capitals carry no meaning."""
    return {w.lower() for w in re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][\w-]+", text.strip())}


def grounding_failure(answer: ModelAnswer, chunks: tuple[Chunk, ...], question: str) -> str | None:
    """Deterministic check that the cited excerpts really support the answer."""
    cited = [c for i, c in enumerate(chunks, 1) if f"S{i}" in answer.citations]
    if not cited or len(cited) != len(set(answer.citations)):
        return "invalid_citations"
    evidence = " ".join(f"{c.doc.title} {c.text}" for c in cited)
    if not numbers(answer.answer) <= numbers(evidence):
        return "unsupported_number"
    if any(name not in evidence.lower() for name in names(answer.answer)):
        return "unsupported_name"  # e.g. our own policy presented as another organisation's
    words = set(terms(answer.answer))
    supported = set(terms(evidence)) | set(terms(question))
    if not words or len(words & supported) / len(words) < 0.6 or not words & set(terms(evidence)):
        return "unsupported_text"
    return None


def to_source(chunk: Chunk) -> Source:
    d = chunk.doc
    return Source(source_id=chunk.source_id, doc_id=d.doc_id, title=d.title, kind=d.kind, version=d.version,
                  effective_date=d.effective_date, start=chunk.start, end=chunk.end, excerpt=chunk.text,
                  body_sha256=d.body_sha256)


class KnowledgeService:
    def __init__(self, settings: Settings, store: Store, runtime: ModelRuntime,
                 today: Callable[[], date] = lambda: datetime.now(UTC).date()):
        self._settings, self._store, self._runtime, self._today = settings, store, runtime, today

    def ingest(self, principal: Principal, request: IngestRequest) -> list[IngestResult]:
        principal.require(INGEST)
        prepared = [(doc, scan(f"{doc.title}\n{doc.body}"), split_body(doc.body)) for doc in request.documents]
        texts = [f"{doc.title}\n{doc.body[a:b]}" for doc, _, spans in prepared for a, b in spans]
        vectors = iter(self._runtime.embed(texts, "search_document"))
        outcomes = self._store.view(principal).add(
            [(doc, bool(findings), spans, [next(vectors) for _ in spans]) for doc, findings, spans in prepared]
        )
        log.info("ingest principal=%s tenant=%s documents=%d", principal.name, principal.tenant_id, len(prepared))
        return [IngestResult(doc_id=doc.doc_id, outcome=outcome, quarantined=bool(findings), findings=findings,
                             chunks=len(spans))
                for (doc, findings, spans), outcome in zip(prepared, outcomes, strict=True)]

    def _embed_question(self, question: str) -> tuple[np.ndarray | None, int]:
        """Retry the embedding call only. The search scope is not an input here, so it cannot widen."""
        for attempt in range(1, self._settings.max_attempts + 1):
            try:
                return self._runtime.embed([question], "search_query")[0], attempt
            except RuntimeUnavailable:
                continue
        return None, self._settings.max_attempts

    def _generate(self, question: str, evidence: Evidence) -> tuple[ModelAnswer | None, str | None, int]:
        """Retry generation against the same frozen evidence. Returns (answer, failure, attempts)."""
        messages = build_messages(question, [(c.doc.kind, c.doc.title, c.text) for c in evidence.chunks])
        schema = answer_schema(len(evidence.chunks))
        failure, outage = None, None
        for attempt in range(1, self._settings.max_attempts + 1):
            try:
                answer = parse_answer(self._runtime.chat(messages, schema, attempt))
            except RuntimeUnavailable as exc:
                outage = exc
                continue
            outage = None
            if answer is None:
                failure = "invalid_model_output"
            elif not answer.answerable:
                return None, "not_stated_in_sources", attempt
            elif (failure := grounding_failure(answer, evidence.chunks, question)) is None:
                return answer, None, attempt
        if outage:
            raise outage
        return None, failure, self._settings.max_attempts

    def ask(self, principal: Principal, request: AskRequest) -> AskResponse:
        principal.require(READ)
        s = self._settings
        vector, embed_attempts = self._embed_question(request.question)
        evidence = retrieve(self._store.view(principal), request.question, vector, request.top_k, self._today(),
                            s.min_cosine, s.min_term_coverage)
        assert_in_scope(principal, evidence.chunks + evidence.conflict)

        status, text, reason, cited, attempts = "abstained", None, None, (), 0
        if evidence.conflict:
            # The model is not asked to pick a winner. A person has to resolve the records.
            status, reason, cited = "conflict", "active_policies_disagree", evidence.conflict
        elif not evidence.chunks:
            reason = "no_relevant_evidence"
        else:
            answer, reason, attempts = self._generate(request.question, evidence)
            if answer:
                status, text = "answered", answer.answer.strip()
                cited = tuple(c for i, c in enumerate(evidence.chunks, 1) if f"S{i}" in answer.citations)
        log.info("ask principal=%s tenant=%s status=%s reason=%s sources=%s", principal.name, principal.tenant_id,
                 status, reason, [c.source_id for c in cited])
        return AskResponse(
            status=status, answer=text, reason=reason, sources=[to_source(c) for c in cited],
            excluded=[ExcludedSource(doc_id=d, reason=r) for d, r in evidence.excluded],
            retrieval_mode="hybrid" if vector is not None else "lexical_fallback",
            attempts={"embedding": embed_attempts, "generation": attempts}, model=self._runtime.model,
        )
