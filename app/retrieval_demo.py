import re
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

from app.ingestion import COLLECTION_NAME, MODEL_NAME, QDRANT_URL


def tokenize(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9']+", text.lower())
        if len(token) > 2
    }


def rewrite_query(query_text: str) -> str:
    """A tiny query rewrite layer that adds missing context for ambiguous support requests."""
    lowered = query_text.lower()

    if "remove" in lowered and ("member" in lowered or "teammate" in lowered or "user" in lowered):
        return f"{query_text} remove project member access team membership"

    if "forgot" in lowered or "reset" in lowered:
        return f"{query_text} password reset login email"

    if "billing" in lowered or "invoice" in lowered or "charged" in lowered:
        return f"{query_text} billing invoice subscription payment"

    if "picture" in lowered or "photo" in lowered or "avatar" in lowered or "profile image" in lowered:
        return f"{query_text} profile photo avatar image account settings"

    return query_text


def build_category_filter(category: str | None) -> Filter | None:
    if category is None:
        return None
    return Filter(must=[FieldCondition(key="category", match=MatchValue(value=category))])


def raw_similarity_search(query_text: str, category: str | None = None, limit: int = 5) -> list[Any]:
    """Run a plain vector-only search. This is the baseline for comparison."""
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    model = SentenceTransformer(MODEL_NAME)
    query_vector = model.encode(query_text, convert_to_numpy=True).tolist()

    extra: dict[str, Any] = {
        "collection_name": COLLECTION_NAME, 
        "query": query_vector, 
        "limit": limit, 
        "with_payload": True
    }
    
    category_filter = build_category_filter(category)
    if category_filter is not None:
        extra["query_filter"] = category_filter

    response = client.query_points(**extra)
    return response.points


def rerank_hits(hits: list[Any], query_text: str) -> list[Any]:
    """The reranker is intentionally lightweight: combine vector score with lexical overlap.

    This keeps the implementation easy to explain and audit while still improving ambiguous queries.
    Hosted rerankers are more powerful, but this heuristic is transparent and works well here because
    the corpus is short, FAQ-style text with repeated terminology.
    """
    query_terms = tokenize(query_text)

    reranked: list[tuple[float, Any]] = []
    for hit in hits:
        payload = hit.payload or {}
        text_blob = " ".join([
            payload.get("title", ""),
            payload.get("text", ""),
        ])

        content_terms = tokenize(text_blob)
        overlap = len(query_terms & content_terms) / max(len(query_terms | content_terms), 1)
        title_boost = 1.0 if query_text.lower() in (payload.get("title", "") or "").lower() else 0.0
        vector_score = float(hit.score)

        final_score = (0.7 * vector_score) + (0.25 * overlap) + (0.05 * title_boost)
        reranked.append((final_score, hit))

    reranked.sort(key=lambda item: item[0], reverse=True)
    return [hit for _, hit in reranked]


def hybrid_search(query_text: str, category: str | None = None, limit: int = 5) -> list[Any]:
    """Apply a small rewrite, optional category filter, and a transparent reranker.

    The category filter is useful for ambiguous terms like 'member' or 'invoice', while the rewrite
    adds missing context like 'remove project member access'.
    """
    rewritten = rewrite_query(query_text)
    initial_hits = raw_similarity_search(rewritten, category=category, limit=max(limit * 3, 10))
    return rerank_hits(initial_hits, rewritten)[:limit]


def print_results(label: str, hits: list[Any]) -> None:
    print(f"\n{label}")
    for index, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        print(f"  {index}. score={hit.score:.4f} | {payload.get('title')} | category={payload.get('category')} | source={payload.get('source_id')}")


if __name__ == "__main__":
    # Before/after example for Part 4:
    # Query: "I need to remove a teammate from a project after they left"
    # A plain vector search can mix in irrelevant results like billing or account items because
    # the words 'member' and 'access' are broad. By rewriting the query and filtering to the
    # 'team' category, we focus on the project membership result.
    example_query = "I need to remove a teammate from a project after they left"

    before_hits = raw_similarity_search(example_query, limit=3)
    after_hits = hybrid_search(example_query, category="team", limit=3)

    print_results("BEFORE (plain similarity search)", before_hits)
    print_results("AFTER (rewritten + filtered + reranked)", after_hits)
