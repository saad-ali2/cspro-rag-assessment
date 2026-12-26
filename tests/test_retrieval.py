import pytest

from app.store import split_body
from tests.conftest import policy, reply

REFUND = "How many days do customers have to request a freight refund?"
DESK = "How many days ahead can desks be booked?"


def excluded(body):
    return {e["doc_id"]: e["reason"] for e in body["excluded"]}


def test_only_the_current_version_is_used(api):
    api.runtime.replies = [reply("Within 14 days of delivery.")]
    body = api.ask("ald-viewer", REFUND).json()
    assert [s["doc_id"] for s in body["sources"]] == ["ALD-POL-002"]
    assert excluded(body)["ALD-POL-001"] == "superseded"
    assert "within 30 days" not in api.runtime.prompts[0]


@pytest.mark.parametrize("top_k", [1, 2, 8])
def test_conflicting_policies_are_flagged_not_resolved(api, top_k):
    """top_k=1 would hide one side of the conflict if only ranked chunks were compared."""
    body = api.ask("ald-viewer", "How long are gateway access logs retained?", top_k=top_k).json()
    assert body["status"] == "conflict" and body["answer"] is None
    assert {s["doc_id"] for s in body["sources"]} == {"ALD-POL-010", "ALD-POL-011"}
    assert api.runtime.prompts == [], "the model must not be asked to pick a side"


def test_conflict_is_stable_across_search_retries(api):
    question = "How long are gateway access logs retained?"
    first = api.ask("ald-viewer", question).json()
    api.runtime.embed_failures = 99
    second = api.ask("ald-viewer", question).json()
    assert second["retrieval_mode"] == "lexical_fallback"
    assert first["status"] == second["status"] == "conflict"
    assert {s["doc_id"] for s in first["sources"]} == {s["doc_id"] for s in second["sources"]}


def test_superseding_record_resolves_a_conflict(api):
    api.ingest("ald-admin", policy("ALD-POL-012", "Gateway access logs are retained for 120 days.", topic="log-retention",
                                   title="Log retention decision", supersedes=["ALD-POL-010", "ALD-POL-011"]))
    api.runtime.replies = [reply("Logs are retained for 120 days.")]
    body = api.ask("ald-viewer", "How long are gateway access logs retained?").json()
    assert body["status"] == "answered" and [s["doc_id"] for s in body["sources"]] == ["ALD-POL-012"]


def test_future_policy_neither_answers_nor_retires_the_current_one(empty_api):
    empty_api.ingest("ald-admin", policy("ALD-A", "Desks can be booked 10 days ahead."),
                     policy("ALD-B", "Desks can be booked 20 days ahead.", effective_date="2999-01-01", supersedes=["ALD-A"]))
    empty_api.runtime.replies = [reply("Desks can be booked 10 days ahead.")]
    body = empty_api.ask("ald-viewer", DESK).json()
    assert body["status"] == "answered" and excluded(body) == {"ALD-B": "not_yet_effective"}


def test_identical_duplicate_policies_are_not_a_conflict(empty_api):
    text = "Desks can be booked 10 days ahead."
    empty_api.ingest("ald-admin", policy("ALD-A", text), policy("ALD-B", text.replace(" ", "  ")))
    empty_api.runtime.replies = [reply(text)]
    assert empty_api.ask("ald-viewer", DESK).json()["status"] == "answered"


def test_ticket_cannot_contradict_the_policy_of_its_topic(empty_api):
    empty_api.ingest("ald-admin", policy("ALD-A", "Desks can be booked 10 days ahead."),
                     policy("ALD-T", "I was told desks can be booked 77 days ahead.", kind="ticket"))
    empty_api.runtime.replies = [reply("Desks can be booked 10 days ahead.")]
    body = empty_api.ask("ald-viewer", DESK).json()
    assert excluded(body) == {"ALD-T": "lower_authority"} and "77" not in empty_api.runtime.prompts[0]


def test_replacement_the_caller_may_not_see_still_retires_the_old_policy(empty_api):
    empty_api.ingest("ald-admin", policy("ALD-A", "Desks can be booked 10 days ahead."),
                     policy("ALD-B", "Desks can be booked 20 days ahead.", access="restricted", supersedes=["ALD-A"]))
    body = empty_api.ask("ald-viewer", DESK).json()
    assert body["status"] == "abstained" and excluded(body) == {"ALD-A": "superseded"}
    assert "ALD-B" not in str(body)


def test_unrelated_question_never_reaches_the_model(api):
    body = api.ask("ald-viewer", "Which espresso machine stands in the lobby?").json()
    assert (body["status"], body["reason"]) == ("abstained", "no_relevant_evidence")
    assert api.runtime.prompts == []


def test_chunks_cover_the_body_with_exact_offsets():
    body = "First paragraph.\n\n" + "A sentence that repeats itself. " * 60 + "\n\nLast one."
    spans = split_body(body)
    assert len(spans) > 3 and all(b - a <= 700 for a, b in spans)
    assert "".join("".join(body[a:b].split()) for a, b in spans) == "".join(body.split())
    assert [b for a, b in split_body("x" * 1500)] == [700, 1400, 1500]
