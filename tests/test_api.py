import pytest

from app.errors import RuntimeUnavailable
from tests.conftest import policy, reply

VALID = policy("ALD-T-1", "Desks can be booked 10 days ahead.")


def test_health_ok_and_degraded(empty_api):
    assert empty_api.client.get("/health").json() == {
        "status": "ok", "database": True, "model_runtime": True, "missing_models": []}
    empty_api.runtime.missing_models = lambda: None
    assert empty_api.client.get("/health").json()["status"] == "degraded"
    empty_api.runtime.missing_models = lambda: ["qwen3:0.6b"]
    body = empty_api.client.get("/health").json()
    assert body["status"] == "degraded" and body["missing_models"] == ["qwen3:0.6b"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}])
@pytest.mark.parametrize("path,body", [("/ask", {"question": "Any question?"}), ("/ingest", {"documents": [VALID]})])
def test_requests_need_a_valid_key(empty_api, headers, path, body):
    response = empty_api.client.post(path, json=body, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"


@pytest.mark.parametrize("body,field", [
    ({}, "body.question"),
    ({"question": "   "}, "body.question"),
    ({"question": "x" * 1001}, "body.question"),
    ({"question": "Valid question?", "top_k": 0}, "body.top_k"),
    ({"question": "Valid question?", "tenant_id": "quillfern"}, "body.tenant_id"),
])
def test_ask_validation(api, body, field):
    response = api.client.post("/ask", json=body, headers={"X-API-Key": "ald-viewer"})
    assert response.status_code == 422
    assert [d["field"] for d in response.json()["error"]["details"]] == [field]
    assert api.runtime.prompts == []


@pytest.mark.parametrize("change", [
    {"doc_id": "lower case"}, {"doc_id": "../../etc"}, {"kind": "memo"}, {"body": "short"}, {"version": 0},
    {"effective_date": "yesterday"}, {"topic": "Not A Slug"}, {"access": "secret"}, {"body": "nul \x00 byte here"},
    {"tenant_id": "quillfern"},
])
def test_ingest_validation(empty_api, change):
    response = empty_api.ingest("ald-admin", VALID | change)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert empty_api.get("ald-admin", "ALD-T-1").status_code == 404


def test_validation_error_does_not_echo_input(empty_api):
    response = empty_api.client.post("/ask", json={"question": 5, "note": "do-not-echo"}, headers={"X-API-Key": "ald-viewer"})
    assert response.status_code == 422 and "do-not-echo" not in response.text


def test_ingest_requires_permission(empty_api):
    response = empty_api.ingest("ald-viewer", VALID)
    assert response.status_code == 403 and response.json()["error"]["code"] == "forbidden"


def test_ingest_is_idempotent_and_immutable(empty_api):
    assert empty_api.ingest("ald-admin", VALID).json()["results"][0]["outcome"] == "created"
    assert empty_api.ingest("ald-admin", VALID).json()["results"][0]["outcome"] == "unchanged"
    changed = VALID | {"body": "Desks can be booked 99 days ahead."}
    response = empty_api.ingest("ald-admin", policy("ALD-T-2", "Another valid record body."), changed)
    assert response.status_code == 409 and "ALD-T-1" in response.json()["error"]["message"]
    assert empty_api.get("ald-admin", "ALD-T-2").status_code == 404, "a failed batch must store nothing"


def test_ingest_fails_cleanly_when_runtime_is_down(empty_api):
    empty_api.runtime.embed_failures = 1
    response = empty_api.ingest("ald-admin", VALID)
    assert response.status_code == 503 and response.json()["error"]["code"] == "model_runtime_unavailable"
    assert empty_api.get("ald-admin", "ALD-T-1").status_code == 404


def test_ask_returns_503_when_model_stays_down(api):
    api.runtime.replies = [RuntimeUnavailable()]
    response = api.ask("ald-viewer", "How many days for a freight refund?")
    assert response.status_code == 503
    assert len(api.runtime.prompts) == api.settings.max_attempts


def test_ask_recovers_from_a_transient_model_failure(api):
    api.runtime.replies = [RuntimeUnavailable(), reply("Within 14 days of delivery.")]
    body = api.ask("ald-viewer", "How many days for a freight refund?").json()
    assert body["status"] == "answered" and body["attempts"] == {"embedding": 1, "generation": 2}


def test_unexpected_errors_are_generic(api):
    api.runtime.replies = [ValueError("internal detail")]
    response = api.ask("ald-viewer", "How many days for a freight refund?")
    assert response.status_code == 500 and "internal detail" not in response.text


def test_empty_knowledge_base_abstains(empty_api):
    body = empty_api.ask("ald-viewer", "What is the refund window?").json()
    assert (body["status"], body["reason"]) == ("abstained", "no_relevant_evidence")


def test_ui_is_served_without_data_or_unsafe_html(api):
    response = api.client.get("/")
    assert response.status_code == 200 and "text/html" in response.headers["content-type"]
    assert "connect-src 'self'" in response.headers["content-security-policy"]
    assert "innerHTML" not in response.text and "within 14 days" not in response.text
