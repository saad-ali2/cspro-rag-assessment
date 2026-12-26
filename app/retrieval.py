"""Hybrid retrieval (dense + BM25) over an already tenant-scoped list of chunks."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

import numpy as np

from .store import Chunk, Document, TenantView

STOPWORDS = frozenset(
    "a an and any are as at be been before but by can could did do does for from had has have how i if in into is it "
    "its long many may me much must my need of on or our shall should so than that the their them then there these "
    "they this to us was we were what when where which who why will with would you your".split()
)


def terms(text: str) -> list[str]:
    """Lower-cased words without stopwords, with a light plural fold."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


def bm25(query: list[str], corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Statistics come from the caller's visible chunks only, so scores leak nothing about others."""
    average = sum(map(len, corpus)) / len(corpus) or 1.0
    counts = [Counter(tokens) for tokens in corpus]
    scores = [0.0] * len(corpus)
    for term in set(query):
        frequency = sum(term in c for c in counts)
        if not frequency:
            continue
        idf = math.log(1 + (len(corpus) - frequency + 0.5) / (frequency + 0.5))
        for i, c in enumerate(counts):
            scores[i] += idf * c[term] * (k1 + 1) / (c[term] + k1 * (1 - b + b * len(corpus[i]) / average))
    return scores


@dataclass(frozen=True)
class Evidence:
    """Frozen result of retrieval. Generation retries reuse this object and never search again."""
    chunks: tuple[Chunk, ...]
    conflict: tuple[Chunk, ...]
    excluded: tuple[tuple[str, str], ...]


def _exclusion(doc: Document, retired: set[str], today: date) -> str | None:
    if doc.quarantined:
        return "quarantined"
    if doc.status == "superseded" or doc.doc_id in retired:
        return "superseded"
    if doc.effective_date > today:
        return "not_yet_effective"
    return None


def _rank(chunks: list[Chunk], question: str, query_vector: np.ndarray | None,
          min_cosine: float, min_coverage: float) -> list[Chunk]:
    query = terms(question)
    corpus = [terms(f"{c.doc.title} {c.text}") for c in chunks]
    lexical = bm25(query, corpus)
    if query_vector is None:
        # Without embeddings, demand that a chunk contains a good share of the question's words.
        wanted = set(query)
        relevant = [i for i, tokens in enumerate(corpus)
                    if wanted and len(wanted & set(tokens)) / len(wanted) >= min_coverage]
        return [chunks[i] for i in sorted(relevant, key=lambda i: -lexical[i])]
    dense = [float(c.embedding @ query_vector) for c in chunks]
    fused = [0.0] * len(chunks)
    for scores in (dense, lexical):
        for position, i in enumerate(sorted(range(len(chunks)), key=lambda i: -scores[i])):
            if scores[i] > 0:
                fused[i] += 1 / (60 + position)  # reciprocal rank fusion
    return [chunks[i] for i in sorted(range(len(chunks)), key=lambda i: -fused[i]) if dense[i] >= min_cosine]


def retrieve(view: TenantView, question: str, query_vector: np.ndarray | None, top_k: int, today: date,
             min_cosine: float, min_coverage: float) -> Evidence:
    visible = view.chunks()
    if not visible:
        return Evidence((), (), ())
    ranked = _rank(visible, question, query_vector, min_cosine, min_coverage)
    retired = view.superseded_ids(today)
    reasons = {c.doc.doc_id: _exclusion(c.doc, retired, today) for c in visible}
    governed = {d.topic for d in (c.doc for c in visible) if d.kind == "policy" and reasons[d.doc_id] is None}
    for c in visible:
        # Tickets and logs are written by anyone. They never compete with the policy of their topic.
        if reasons[c.doc.doc_id] is None and c.doc.kind != "policy" and c.doc.topic in governed:
            reasons[c.doc.doc_id] = "lower_authority"
    usable = [c for c in ranked if reasons[c.doc.doc_id] is None]
    excluded = {c.doc.doc_id: reasons[c.doc.doc_id] for c in ranked if reasons[c.doc.doc_id]}

    # A topic must have one active policy. Look at *all* visible policies of a topic, not just the
    # ones that ranked, so a conflict cannot appear or vanish with small ranking changes.
    contested: dict[str, list[Chunk]] = {}
    for topic in dict.fromkeys(c.doc.topic for c in usable):
        policies = [c for c in visible
                    if c.doc.topic == topic and c.doc.kind == "policy" and reasons[c.doc.doc_id] is None]
        if len({" ".join(c.doc.body.split()).lower() for c in policies}) > 1:
            contested[topic] = policies
    if usable and usable[0].doc.topic in contested:
        # Show, for each contested policy, its best ranked chunk (or its first one).
        order = {c.source_id: i for i, c in enumerate(ranked)}
        best: dict[str, Chunk] = {}
        for c in sorted(contested[usable[0].doc.topic], key=lambda c: (order.get(c.source_id, len(order)), c.seq)):
            best.setdefault(c.doc.doc_id, c)
        return Evidence((), tuple(best.values()), tuple(excluded.items()))

    for c in usable:
        if c.doc.topic in contested and c.doc.kind == "policy":
            excluded[c.doc.doc_id] = "unresolved_conflict"
    kept = [c for c in usable if c.doc.doc_id not in excluded][:top_k]
    kept.sort(key=lambda c: c.doc.kind != "policy")  # stable: policies first, then tickets and logs
    return Evidence(tuple(kept), (), tuple(excluded.items()))
