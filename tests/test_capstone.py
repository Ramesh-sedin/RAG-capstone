import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.grounded_generation import ABSTAIN_MESSAGE, GroundedAnswerer, extract_citations
from app.ingestion import COLLECTION_NAME, QDRANT_URL, run_ingestion, upsert_single_entry
from app.service import app

FAKE_ANSWER = "Open the project's Members page and choose Remove access [FAQ-005]."


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    """Replace the only method that calls the hosted LLM, so no test needs an API key or network.

    Returns the list of questions the fake LLM received, so a test can check whether it was called.
    """
    calls: list[str] = []

    def fake_stream_llm(self, question, context):
        calls.append(question)
        # Yield in two pieces, like a real streamed response.
        yield FAKE_ANSWER[:20]
        yield FAKE_ANSWER[20:]

    monkeypatch.setattr(GroundedAnswerer, "_stream_llm", fake_stream_llm)
    return calls


def test_ingestion_is_idempotent():
    # Fresh collection state is not guaranteed in a shared local dev environment,
    # so we delete the collection before checking and assert the count stays stable.
    from qdrant_client import QdrantClient

    qclient = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    try:
        qclient.delete_collection(collection_name=COLLECTION_NAME)
    except Exception:
        pass

    first_count = run_ingestion()
    second_count = run_ingestion()
    assert first_count == second_count
    assert first_count > 0


def test_retrieval_filtering_returns_team_results():
    from app.retrieval_demo import hybrid_search

    hits = hybrid_search("I need to remove a teammate from a project after they left", category="team", limit=3)
    assert len(hits) >= 1
    assert all(hit.payload.get("category") == "team" for hit in hits)
    assert any(hit.payload.get("title") == "How can I remove someone from a project?" for hit in hits)


def test_query_endpoint_abstains_for_unanswerable_question(client: TestClient, fake_llm):
    question = "Does Northstar offer live phone support for all paid plans?"
    response = client.post("/query", json={"question": question})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == ABSTAIN_MESSAGE
    assert data["citations"] == []
    # The abstention gates stop the request before the LLM, so it is never called.
    assert fake_llm == []


def test_query_endpoint_returns_cited_answer_from_llm(client: TestClient, fake_llm):
    response = client.post("/query", json={"question": "How can I remove someone from a project?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == FAKE_ANSWER
    # Citations are parsed from the answer text, not just the top retrieved ids.
    assert data["citations"] == ["FAQ-005"]
    assert fake_llm == ["How can I remove someone from a project?"]


def test_query_stream_endpoint_streams_llm_text(client: TestClient):
    with client.stream("POST", "/query/stream", json={"question": "How can I remove someone from a project?"}) as response:
        assert response.status_code == 200
        streamed = "".join(response.iter_text())
    assert streamed == FAKE_ANSWER


def test_extract_citations_ignores_ids_that_were_not_retrieved():
    context = [{"source_id": "FAQ-005"}, {"source_id": "FAQ-009"}]
    answer = "Remove access from Members [FAQ-005]. Admins need another admin [FAQ-005] [FAQ-123]."
    # FAQ-005 is kept once; FAQ-123 was never retrieved, so it is dropped.
    assert extract_citations(answer, context) == ["FAQ-005"]


def test_query_endpoint_invalid_question_rejected(client: TestClient):
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422


def test_ingest_endpoint_requires_fields(client: TestClient):
    response = client.post(
        "/ingest",
        json={
            "id": "FAQ-999",
            "title": "Test entry",
            "category": "billing",
        },
    )
    assert response.status_code == 422
