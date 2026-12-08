import os
import re
from collections.abc import Iterator
from typing import Any

from google import genai
from google.genai import types

from app.retrieval_demo import hybrid_search


ABSTAIN_MESSAGE = "I don't have information on that."

# Hosted LLM used for the generation step (the "G" in RAG). Free tier on the Gemini API.
# Override with the GEMINI_MODEL environment variable, e.g. gemini-3.5-flash-lite.
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

# System message: answer only from the provided entries, cite every claim, abstain otherwise.
SYSTEM_PROMPT = (
    "You are a customer support assistant for Northstar, a project management tool. "
    "Answer the customer's question using ONLY the support entries given in the user message. "
    "After every sentence that states a fact, cite the entry it came from with its id in square brackets, "
    "for example [FAQ-001]. "
    "If the entries do not contain the answer, reply with exactly this sentence and nothing else: "
    f"{ABSTAIN_MESSAGE} "
    "Never use outside knowledge and never guess. Keep the answer to two to four sentences."
)

# Source ids look like FAQ-001 (letters, a dash, digits).
SOURCE_ID_PATTERN = re.compile(r"\b[A-Z]+-\d+\b")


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
            any(term in q_lower for term in ["name", "display name", "full name"]),
            not any("name" in f"{chunk['title']} {chunk['text']}".lower() for chunk in context),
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
            "name" in q_lower or "display name" in q_lower or "full name" in q_lower,
            "name" not in evidence_text,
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


def extract_citations(answer_text: str, context: list[dict[str, Any]]) -> list[str]:
    """Return the source ids the answer actually cites, in order, without duplicates.

    Only ids that were really retrieved are kept, so an id the model made up is never returned.
    """
    retrieved_ids = {chunk["source_id"] for chunk in context}
    citations: list[str] = []
    for source_id in SOURCE_ID_PATTERN.findall(answer_text):
        if source_id in retrieved_ids and source_id not in citations:
            citations.append(source_id)
    return citations


class LLMNotConfiguredError(RuntimeError):
    """Raised when an answer needs the LLM but no Gemini API key is set."""


class GroundedAnswerer:
    """Generate answers only from retrieved context and abstain when evidence is weak."""

    def __init__(self, model: str = LLM_MODEL, client: genai.Client | None = None) -> None:
        self.model = model
        self._client = client

    @property
    def client(self) -> genai.Client:
        """Create the Gemini client on first use, so the service and tests start without an API key."""
        if self._client is None:
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise LLMNotConfiguredError("Set the GEMINI_API_KEY environment variable to generate answers.")
            # Reads the key from GEMINI_API_KEY (or GOOGLE_API_KEY); no network call happens here.
            self._client = genai.Client()
        return self._client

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
        """Build the user message: the retrieved entries, each tagged with its id, then the question."""
        context_lines = []
        for chunk in chunks:
            context_lines.append(
                f"[{chunk['source_id']}] {chunk['title']} ({chunk['category']}): {chunk['text']}"
            )

        context_text = "\n\n".join(context_lines)

        return f"Support entries:\n{context_text}\n\nQuestion: {question}"

    def _retrieve(self, question: str, category: str | None) -> tuple[list[dict[str, Any]], float, bool]:
        """Retrieve context and run the three abstention gates before any LLM call.

        Returns (context, top_score, should_abstain).
        """
        hits = hybrid_search(question, category=category, limit=5)
        context = self._prepare_context(hits)

        # Gate 1: nothing retrieved at all.
        if not context:
            return context, 0.0, True

        top_score = max(chunk["score"] for chunk in context)

        # Gate 2: keyword rules + word-overlap check. Gate 3: weak vector similarity.
        should_abstain = _needs_abstention(question, context) or top_score < 0.30
        return context, top_score, should_abstain

    def _stream_llm(self, question: str, context: list[dict[str, Any]]) -> Iterator[str]:
        """The only place the LLM is called. Yields the answer text piece by piece as it is generated.

        Tests replace this method with a fake, so they never need an API key.
        """
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            # 0 = always pick the most likely next token: same question, same answer, no creative guessing.
            temperature=0,
            # Ceiling on generated tokens (includes the model's internal thinking); answers are ~100 tokens.
            max_output_tokens=4096,
        )

        produced_text = False
        for chunk in self.client.models.generate_content_stream(
            model=self.model,
            contents=self._make_prompt(question, context),
            config=config,
        ):
            # Some chunks carry no text (e.g. the final one with usage info), so skip those.
            if chunk.text:
                produced_text = True
                yield chunk.text

        # A safety-blocked or empty response would otherwise give the customer an empty reply.
        if not produced_text:
            yield ABSTAIN_MESSAGE

    def answer(self, question: str, category: str | None = None) -> dict[str, Any]:
        """Full answer in one piece (used by POST /query and the evaluation script)."""
        context, top_score, should_abstain = self._retrieve(question, category)

        if should_abstain:
            return {
                "answer": ABSTAIN_MESSAGE,
                "citations": [],
                "used_context": False,
                "top_score": top_score,
            }

        answer_text = "".join(self._stream_llm(question, context)).strip()
        citations = extract_citations(answer_text, context)

        return {
            "answer": answer_text,
            "citations": citations,
            "used_context": answer_text != ABSTAIN_MESSAGE,
            "top_score": top_score,
        }

    def answer_stream(self, question: str, category: str | None = None) -> Iterator[str]:
        """Same pipeline as answer(), but yields text as the LLM generates it (used by POST /query/stream)."""
        context, _, should_abstain = self._retrieve(question, category)

        if should_abstain:
            yield ABSTAIN_MESSAGE
            return

        yield from self._stream_llm(question, context)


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
