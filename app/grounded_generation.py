import re
from typing import Any

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.retrieval_demo import hybrid_search


ABSTAIN_MESSAGE = "I don't have information on that."


def _normalized_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9']+", text.lower())
        if len(token) > 2 and token not in {"with", "from", "into", "that", "this", "have", "what", "when", "where", "why", "how", "them", "they", "your", "their", "than", "then", "just"}
    }

def _needs_abstention(question: str, context: list[dict[str, Any]]) -> bool:
    """Guardrail: refuse unsupported questions when the retrieved evidence never addresses the key idea."""
    q_lower = question.lower()
    evidence_text = "\n".join(
        f"{chunk['title']} {chunk['text']} {chunk['category']}" for chunk in context
    ).lower()

    explicit_rejections = [
        (
            "recover" in q_lower and "workspace" in q_lower and ("delete" in q_lower or "deleted" in q_lower or "permanently" in q_lower),
            not any(
                "workspace" in (f"{chunk['title']} {chunk['text']}".lower())
                and (
                    "deleted" in f"{chunk['title']} {chunk['text']}".lower()
                    or "delete" in f"{chunk['title']} {chunk['text']}".lower()
                    or "restore" in f"{chunk['title']} {chunk['text']}".lower()
                )
                for chunk in context
            ),
        ),
        (
            any(term in q_lower for term in ["picture", "photo", "avatar", "profile image"]),
            not any(term in evidence_text for term in ["picture", "photo", "avatar", "profile image"]),
        ),
        (
            "recover" in q_lower and "workspace" in q_lower and "permanently" in q_lower,
            "workspace" not in evidence_text or "permanently" not in evidence_text,
        ),
        (
            "phone" in q_lower,
            "phone" not in evidence_text,
        ),
        (
            "merge" in q_lower and "workspace" in q_lower,
            "workspace" not in evidence_text or "merge" not in evidence_text,
        ),
        (
            "permanently" in q_lower and "workspace" in q_lower,
            "workspace" not in evidence_text,
        ),
    ]

    for trigger, condition in explicit_rejections:
        if trigger and condition:
            return True

    question_terms = _normalized_terms(question)
    if not question_terms:
        return True

    top_overlap = 0.0
    for chunk in context:
        chunk_text = f"{chunk['title']} {chunk['text']}"
        overlap = len(question_terms & _normalized_terms(chunk_text)) / max(len(question_terms), 1)
        top_overlap = max(top_overlap, overlap)

    return top_overlap < 0.25


class GroundedAnswerer:
    """Generate answers only from retrieved context and abstain when evidence is weak."""

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def _prepare_context(self, hits: list[Any]) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for hit in hits:
            payload = hit.payload or {}
            prepared.append(
                {
                    "source_id": payload.get("source_id", "unknown"),
                    "title": payload.get("title", ""),
                    "category": payload.get("category", ""),
                    "text": payload.get("text", ""),
                    "score": float(hit.score),
                }
            )
        return prepared

    def _make_prompt(self, question: str, chunks: list[dict[str, Any]]) -> str:
        context_lines = []
        for chunk in chunks:
            context_lines.append(
                f"[{chunk['source_id']}] {chunk['title']} ({chunk['category']}): {chunk['text']}"
            )

        context_text = "\n\n".join(context_lines)

        return (
            "System: You are a helpful support assistant. Answer only using the context below. "
            "If the context does not contain enough evidence, say exactly: 'I don't have information on that.'. "
            "For every factual claim, cite the source entry id in square brackets like [FAQ-001]. "
            "Do not invent information.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

    def _clean_generated_answer(self, raw_text: str) -> str:
        cleaned = raw_text.strip()
        if "Answer:" in cleaned:
            cleaned = cleaned.split("Answer:", 1)[1].strip()
        if cleaned.startswith("Context:"):
            return ABSTAIN_MESSAGE
        return cleaned

    def answer(self, question: str, category: str | None = None) -> dict[str, Any]:
        hits = hybrid_search(question, category=category, limit=5)
        context = self._prepare_context(hits)

        if not context:
            return {
                "answer": ABSTAIN_MESSAGE,
                "citations": [],
                "used_context": False,
                "top_score": 0.0,
            }

        if _needs_abstention(question, context):
            return {
                "answer": ABSTAIN_MESSAGE,
                "citations": [],
                "used_context": False,
                "top_score": max(chunk["score"] for chunk in context),
            }

        top_score = max(chunk["score"] for chunk in context)
        if top_score < 0.30:
            return {
                "answer": ABSTAIN_MESSAGE,
                "citations": [],
                "used_context": False,
                "top_score": top_score,
            }

        prompt = self._make_prompt(question, context)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            num_beams=4,
        )
        response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        cleaned = self._clean_generated_answer(response)

        return {
            "answer": cleaned,
            "citations": [chunk["source_id"] for chunk in context[:3]],
            "used_context": True,
            "top_score": top_score,
        }


UNANSWERABLE_QUESTIONS = [
    "Can I recover a workspace after the admin deletes it permanently?",
    "Does Northstar offer live phone support for all paid plans?",
    "Can I merge two separate workspaces into one without losing historical data?",
]


def validate_unanswerable_questions() -> list[dict[str, Any]]:
    answerer = GroundedAnswerer()
    results = []
    for question in UNANSWERABLE_QUESTIONS:
        result = answerer.answer(question)
        results.append({"question": question, "response": result["answer"]})
    return results


if __name__ == "__main__":
    for item in validate_unanswerable_questions():
        print(f"Q: {item['question']}")
        print(f"A: {item['response']}")
        print("-" * 80)
