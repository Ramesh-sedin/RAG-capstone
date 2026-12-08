import json
import re
import time
import uuid
from pathlib import Path
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "support_corpus.json"
COLLECTION_NAME = "support_faq_chunks"
QDRANT_URL = "http://localhost:6335"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def wait_for_qdrant(client: QdrantClient, timeout_seconds: int = 30) -> None:
    """Qdrant may take a few seconds to become ready after Docker startup."""
    deadline = time.time() + timeout_seconds
    last_error: Exception | None = None

    while time.time() < deadline:
        try:
            client.get_collections()
            return
        except Exception as exc:  # pragma: no cover - environment-dependent check
            last_error = exc
            time.sleep(1)

    if last_error is not None:
        raise RuntimeError(f"Qdrant was not reachable within {timeout_seconds} seconds: {last_error}")


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and strip repeated spaces while preserving readable sentences."""
    text = raw_text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_corpus(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data


def split_faq_text(title: str, body: str, tokenizer: Any, max_tokens: int = 256) -> list[str]:
    """Split FAQ text so each chunk fits the embedding model's token limit."""
    combined = f"{title}. {body}"
    cleaned = clean_text(combined)
    # Count special tokens too, as the model does. Leave room under the configured limit
    # for tokenizer/model variations and ensure an oversized sentence is split as well.
    chunk_limit = max_tokens - 2
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        words = sentence.split()
        # A single very long sentence still needs token-bounded pieces.
        sentence_parts: list[str] = []
        part = ""
        for word in words:
            candidate = f"{part} {word}".strip()
            if len(tokenizer.encode(candidate, add_special_tokens=True)) <= chunk_limit:
                part = candidate
            else:
                if part:
                    sentence_parts.append(part)
                part = word
        if part:
            sentence_parts.append(part)

        for part in sentence_parts:
            candidate = f"{current} {part}".strip()
            if len(tokenizer.encode(candidate, add_special_tokens=True)) <= chunk_limit:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part

    if current:
        chunks.append(clean_text(current))

    return chunks or [cleaned]


# def split_faq_text(title: str, body: str) -> list[str]:
#     """FAQ entries are short and self-contained, so the default strategy is one chunk per entry.
#     If a body becomes unusually long, we split only at sentence boundaries to avoid shattering
#     the answer into fragments that lose context.
#     """
#     combined = f"{title}. {body}"
#     cleaned = clean_text(combined)

#     if len(cleaned) <= 500:
#         return [cleaned]

#     sentences = re.split(r"(?<=[.!?])\s+", cleaned)
#     chunks: list[str] = []
#     current = ""

#     for sentence in sentences:
#         candidate = f"{current} {sentence}".strip()
#         if len(candidate) <= 500:
#             current = candidate
#         else:
#             if current:
#                 chunks.append(clean_text(current))
#             current = clean_text(sentence)

#     if current:
#         chunks.append(clean_text(current))

#     return chunks or [cleaned]
def build_point_payload(entry: dict[str, Any], chunk_index: int, chunk_text: str) -> dict[str, Any]:
    return {
        "source_id": entry["id"],
        "title": entry["title"],
        "category": entry["category"],
        "last_updated": entry["last_updated"],
        "chunk_index": chunk_index,
        "text": chunk_text,
    }


def ensure_category_payload_index(client: QdrantClient) -> None:
    """Create a category index for efficient filtered retrieval on the metadata field."""
    try:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="category",
            field_schema="keyword",
        )
    except Exception as exc:  # pragma: no cover - environment-specific response text
        message = str(exc).lower()
        if "already exists" not in message and "index already exists" not in message and "exists" not in message:
            raise


def ensure_collection(client: QdrantClient, vector_size: int) -> None:
    exists = client.collection_exists(collection_name=COLLECTION_NAME)
    if not exists:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        ensure_category_payload_index(client)
        return

    info = client.get_collection(collection_name=COLLECTION_NAME)
    current_size = info.config.params.vectors.size
    if current_size != vector_size:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' has vector size {current_size}, but model expects {vector_size}. "
            "Delete the collection or recreate it before ingesting."
        )

    # Create the metadata index once so category-filtered searches stay fast.
    try:
        ensure_category_payload_index(client)
    except Exception:
        pass


def stable_point_id(source_id: str, chunk_index: int) -> uuid.UUID:
    raw = f"{source_id}:{chunk_index}"
    return uuid.uuid5(uuid.NAMESPACE_URL, raw)


def run_ingestion() -> int:
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    wait_for_qdrant(client)

    model = SentenceTransformer(MODEL_NAME)
    entries = load_corpus(CORPUS_PATH)

    ensure_collection(client, model.get_embedding_dimension())

    points: list[PointStruct] = []
    for entry in entries:
        chunks = split_faq_text(entry["title"], entry["body"], model.tokenizer)
        for index, chunk in enumerate(chunks):
            encoded = model.encode(chunk, convert_to_numpy=True)
            payload = build_point_payload(entry, index, chunk)
            point = PointStruct(
                id=stable_point_id(entry["id"], index),
                vector=encoded.tolist(),
                payload=payload,
            )
            points.append(point)

    if points:
        client.upsert(collection_name=COLLECTION_NAME, wait=True, points=points,)

    count = client.count(collection_name=COLLECTION_NAME).count
    print(f"Ingested {len(points)} chunks into '{COLLECTION_NAME}'. Total points: {count}")
    return count


def upsert_single_entry(entry: dict[str, Any], client: QdrantClient | None = None, model: SentenceTransformer | None = None) -> dict[str, Any]:
    """Insert or update one FAQ/ticket entry as a single vectorized chunk."""
    if client is None:
        client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    wait_for_qdrant(client)

    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    ensure_collection(client, model.get_embedding_dimension())

    text = clean_text(f"{entry['title']}. {entry['body']}")
    vector = model.encode(text, convert_to_numpy=True).tolist()

    point = PointStruct(
        id=stable_point_id(entry["id"], 0),
        vector=vector,
        payload = build_point_payload(entry, 0, text)
    )
    client.upsert(collection_name=COLLECTION_NAME, wait=True, points=[point])

    return {
        "source_id": entry["id"],
        "category": entry["category"],
        "title": entry["title"],
        "inserted": True,
    }


# def print_chunks(path: Path = CORPUS_PATH) -> None:
#     """Print FAQ text chunks for quick local testing."""
#     for entry in load_corpus(path):
#         print(f"\n{entry['id']} - {entry['title']}")
#         chunks = split_faq_text(entry["title"], entry["body"])
#         for index, chunk in enumerate(chunks):
#             print(f"[Chunk {index}] {chunk}")


if __name__ == "__main__":
    # print_chunks()
    run_ingestion()
