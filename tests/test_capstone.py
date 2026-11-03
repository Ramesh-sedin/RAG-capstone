import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.grounded_generation import ABSTAIN_MESSAGE, GroundedAnswerer
from app.ingestion import COLLECTION_NAME, QDRANT_URL, run_ingestion, upsert_single_entry
from app.service import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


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


def test_query_endpoint_abstains_for_unanswerable_question(client: TestClient):
    question = "Does Northstar offer live phone support for all paid plans?"
    response = client.post("/query", json={"question": question})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == ABSTAIN_MESSAGE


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
