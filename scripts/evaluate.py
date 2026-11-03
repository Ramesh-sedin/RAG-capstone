#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.grounded_generation import ABSTAIN_MESSAGE, GroundedAnswerer
from app.retrieval_demo import hybrid_search

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "evaluation.md"

EVALUATION_SET = [
    {
        "question": "How do I reset my password?",
        "expected_ids": ["FAQ-001", "FAQ-002"],
    },
    {
        "question": "I forgot my login password",
        "expected_ids": ["FAQ-002"],
    },
    {
        "question": "How can I remove someone from a project?",
        "expected_ids": ["FAQ-005"],
    },
    {
        "question": "How do I invite team members to my workspace?",
        "expected_ids": ["FAQ-004"],
    },
    {
        "question": "Who can restore an archived project?",
        "expected_ids": ["FAQ-044"],
    },
    {
        "question": "What is the difference between a project and a workspace?",
        "expected_ids": ["FAQ-010"],
    },
    {
        "question": "Why are my notifications not arriving?",
        "expected_ids": ["FAQ-023"],
    },
    {
        "question": "Does Northstar support Microsoft Teams?",
        "expected_ids": ["FAQ-028"],
    },
    {
        "question": "Can I add extra team seats later?",
        "expected_ids": ["FAQ-039"],
    },
    {
        "question": "Can I recover a workspace after the admin deletes it permanently?",
        "expected_ids": [],
    },
    {
        "question": "Does Northstar offer live phone support for all paid plans?",
        "expected_ids": [],
    },
    {
        "question": "Can I merge two separate workspaces into one without losing historical data?",
        "expected_ids": [],
    },
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "i", "if", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "we", "what", "when", "where", "which", "who",
    "why", "with", "you", "your", "can", "do", "does", "did", "not", "but"
}


def tokenize(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9']+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def get_retrieved_ids(question: str, limit: int = 5) -> list[str]:
    hits = hybrid_search(question, limit=limit)
    retrieved: list[str] = []
    for hit in hits:
        payload = hit.payload or {}
        source_id = payload.get("source_id")
        if source_id:
            retrieved.append(str(source_id))
    return retrieved


def context_recall(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    if not expected_ids:
        return 1.0 if not retrieved_ids else 0.0
    expected = set(expected_ids)
    found = set(retrieved_ids) & expected
    return len(found) / len(expected)


def faithfulness(question: str, answer: str, retrieved_ids: list[str], expected_ids: list[str]) -> float:
    if not expected_ids and answer == ABSTAIN_MESSAGE:
        return 1.0
    if not expected_ids and answer != ABSTAIN_MESSAGE:
        return 0.0

    if answer == ABSTAIN_MESSAGE:
        return 0.0

    context_text = "\n".join(
        hit.payload.get("title", "") + " " + hit.payload.get("text", "")
        for hit in hybrid_search(question, limit=5)
        if hit.payload
    )
    answer_tokens = tokenize(answer)
    context_tokens = tokenize(context_text)
    if not answer_tokens:
        return 0.0

    unseen = [token for token in answer_tokens if token not in context_tokens]
    return 1.0 - min(len(unseen) / len(answer_tokens), 1.0)


def answer_relevancy(question: str, answer: str, expected_ids: list[str]) -> float:
    if answer == ABSTAIN_MESSAGE:
        return 1.0 if not expected_ids else 0.0

    question_tokens = tokenize(question)
    answer_tokens = tokenize(answer)
    if not question_tokens:
        return 1.0 if answer else 0.0

    overlap = len(question_tokens & answer_tokens) / len(question_tokens)
    return max(0.0, min(1.0, overlap))


def evaluate_dataset() -> list[dict[str, Any]]:
    answerer = GroundedAnswerer()
    rows: list[dict[str, Any]] = []

    for item in EVALUATION_SET:
        question = item["question"]
        expected_ids = item["expected_ids"]
        retrieved_ids = get_retrieved_ids(question, limit=5)
        result = answerer.answer(question)
        answer = result["answer"]

        row = {
            "question": question,
            "expected_ids": expected_ids,
            "retrieved_ids": retrieved_ids,
            "answer": answer,
            "context_recall": context_recall(retrieved_ids, expected_ids),
            "faithfulness": faithfulness(question, answer, retrieved_ids, expected_ids),
            "answer_relevancy": answer_relevancy(question, answer, expected_ids),
        }
        rows.append(row)

    return rows


def build_markdown(rows: list[dict[str, Any]]) -> str:
    average_context = sum(row["context_recall"] for row in rows) / len(rows)
    average_faithfulness = sum(row["faithfulness"] for row in rows) / len(rows)
    average_relevancy = sum(row["answer_relevancy"] for row in rows) / len(rows)

    lines: list[str] = [
        "# Evaluation summary",
        "",
        "This file was generated by `scripts/evaluate.py` from live retrieval + generation runs.",
        "",
        "## Dataset",
        "",
        "The evaluation set includes 12 questions covering both grounded support questions and intentionally unanswerable questions.",
        "",
    ]

    for index, row in enumerate(rows, start=1):
        lines.append(
            f"{index}. \"{row['question']}\" -> expected={row['expected_ids'] or '[]'} | retrieved={row['retrieved_ids']}"
        )

    lines.extend([
        "",
        "## Metric choices",
        "",
        "- Context recall: proportion of expected relevant documents retrieved in the top-k results.",
        "- Faithfulness: checks whether the answer includes only content supported by the retrieved context.",
        "- Answer relevancy: checks whether the answer addresses the actual user question rather than drifting to nearby topics.",
        "",
        "## Live run results",
        "",
        f"- Context recall: {average_context:.2f}",
        f"- Faithfulness: {average_faithfulness:.2f}",
        f"- Answer relevancy: {average_relevancy:.2f}",
        "",
        "## Per-question detail",
        "",
    ])

    for row in rows:
        lines.append(
            f"- Q: \"{row['question']}\" | expected={row['expected_ids'] or '[]'} | retrieved={row['retrieved_ids']} | answer={row['answer']} | context_recall={row['context_recall']:.2f} | faithfulness={row['faithfulness']:.2f} | answer_relevancy={row['answer_relevancy']:.2f}"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    rows = evaluate_dataset()
    markdown = build_markdown(rows)
    OUTPUT_PATH.write_text(markdown, encoding="utf-8")
    print(f"Wrote evaluation summary to {OUTPUT_PATH}")
    print(markdown)


if __name__ == "__main__":
    main()
