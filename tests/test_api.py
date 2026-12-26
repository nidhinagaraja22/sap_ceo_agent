"""
Tests for src/api.py. The agent is replaced with a stand-in, so they run in seconds and need
no model, no internet and no knowledge base. They check the API, not the quality of answers
(src/evaluate.py measures the validation guard).

Run with:  python -m pytest
"""

import pytest
from fastapi.testclient import TestClient

from src import api
from src.llm import LLMError

client = TestClient(api.app)
QUESTION = "What is SAP doing about AI?"


def fake_answer(question, verbose=True):
    return {
        "question": question,
        "answer": "SAP is adding Joule to its cloud products [1].",
        "route": "kb",
        "trace": [{"step": "ROUTE", "detail": "chose KB"}],
        "evidence": [{"n": 1, "source_type": "rss", "title": "Joule", "url": "http://x"}],
    }


@pytest.fixture
def agent(monkeypatch):
    """Every question is in scope and gets the same answer."""
    monkeypatch.setattr(api, "in_scope", lambda question: (True, 0.8))
    monkeypatch.setattr(api, "agentic_answer", fake_answer)


def test_health_reports_the_model():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model"]


def test_answer_comes_with_evidence_and_steps(agent):
    response = client.post("/ask", json={"question": QUESTION})
    body = response.json()
    assert response.status_code == 200
    assert body["in_scope"] is True
    assert body["answer"].endswith("[1].")
    assert body["tool"] == "kb"
    assert body["evidence"][0]["title"] == "Joule"
    assert body["steps"][0]["step"] == "ROUTE"


def test_off_topic_question_never_reaches_the_agent(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the agent ran on an off-topic question")

    monkeypatch.setattr(api, "in_scope", lambda question: (False, 0.1))
    monkeypatch.setattr(api, "agentic_answer", must_not_run)
    response = client.post("/ask", json={"question": "Best pizza recipe?"})
    assert response.status_code == 200
    assert response.json()["in_scope"] is False
    assert response.json()["answer"] is None


@pytest.mark.parametrize("body", [
    {},                              # question missing
    {"question": "        "},        # only spaces
    {"question": "x" * 501},         # too long
])
def test_bad_request_is_refused(agent, body):
    assert client.post("/ask", json=body).status_code == 422


def test_model_down_gives_503(monkeypatch):
    def model_down(question):
        raise LLMError("connection refused")

    monkeypatch.setattr(api, "in_scope", model_down)
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 503
    assert "connection refused" not in response.text      # internal details stay internal
