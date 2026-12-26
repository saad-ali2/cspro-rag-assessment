import hashlib

import pytest

from tests.conftest import reply

REFUND = "How many days do customers have to request a freight refund?"
NOT_ANSWERABLE = {"answerable": False, "answer": "", "citations": []}


def test_excerpt_can_be_verified_against_the_stored_document(api):
    api.runtime.replies = [reply("Within 14 days of delivery.")]
    source = api.ask("ald-viewer", REFUND).json()["sources"][0]
    body = api.get("ald-viewer", source["doc_id"]).json()["body"]
    assert source["source_id"] == "ALD-POL-002#0"
    assert body[source["start"]:source["end"]] == source["excerpt"] and "14 days" in source["excerpt"]
    assert hashlib.sha256(body.encode()).hexdigest() == source["body_sha256"]


@pytest.mark.parametrize("bad,reason", [
    (reply("Within 14 days.", "S9"), "invalid_citations"),
    (reply("Within 14 days.", "S1", "S9"), "invalid_citations"),
    ({"answerable": True, "answer": "Within 14 days.", "citations": []}, "invalid_citations"),
    (reply("Within 60 days of delivery."), "unsupported_number"),
    (reply("Refunds at Quillfern are open for 14 days."), "unsupported_name"),
    (reply("Bananas ripen faster beside sunny windows."), "unsupported_text"),
    (reply(""), "unsupported_text"),
    ("not json", "invalid_model_output"),
    ('{"answerable": "yes"}', "invalid_model_output"),
])
def test_ungrounded_answers_are_withheld(api, bad, reason):
    api.runtime.replies = [bad]
    body = api.ask("ald-viewer", REFUND).json()
    assert (body["status"], body["reason"], body["answer"], body["sources"]) == ("abstained", reason, None, [])
    assert body["attempts"]["generation"] == api.settings.max_attempts


def test_retry_after_a_bad_answer_uses_identical_evidence(api):
    api.runtime.replies = ["not json", reply("Within 60 days."), reply("Within 14 days of delivery.")]
    body = api.ask("ald-viewer", REFUND).json()
    assert body["status"] == "answered" and body["attempts"]["generation"] == 3
    assert len(set(api.runtime.prompts)) == 1
    assert api.runtime.embed_calls == 1, "generation retries must not search again"


def test_model_can_abstain(api):
    api.runtime.replies = [NOT_ANSWERABLE]
    body = api.ask("ald-viewer", "What is the freight refund phone number?").json()
    assert (body["status"], body["reason"]) == ("abstained", "not_stated_in_sources")
