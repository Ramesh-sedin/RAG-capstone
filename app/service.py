from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.grounded_generation import GroundedAnswerer
from app.ingestion import QDRANT_URL, upsert_single_entry


app = FastAPI(title="Support Ticket & FAQ RAG Assistant", version="1.0.0")
answerer = GroundedAnswerer()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    category: str | None = None

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question cannot be empty")
        return value.strip()


class EntryRequest(BaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    last_updated: str = Field(..., min_length=1)


class QueryResponse(BaseModel):
    answer: str
    citations: list[str] = []


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "success", "qdrant_url": QDRANT_URL}


async def stream_answer(text: str):
    for char in text:
        yield char
        await asyncio.sleep(0.02)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    try:
        result = answerer.answer(request.question, category=request.category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return QueryResponse(answer=result["answer"], citations=result.get("citations", []))


@app.post("/query/stream")
async def query_stream(request: QueryRequest) -> StreamingResponse:
    result = answerer.answer(request.question, category=request.category)
    return StreamingResponse(stream_answer(result["answer"]), media_type="text/plain")


@app.post("/ingest")
async def ingest(entry: EntryRequest) -> dict[str, Any]:
    required_fields = ["id", "title", "body", "category", "last_updated"]
    missing = [field for field in required_fields if not getattr(entry, field, None)]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required fields: {', '.join(missing)}",
        )

    try:
        stored = upsert_single_entry(entry.model_dump())
    except Exception as exc:  # pragma: no cover - backend dependency failure path
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return {"message": "Entry ingested successfully", "entry": stored}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.service:app", host="0.0.0.0", port=8000, reload=True)
