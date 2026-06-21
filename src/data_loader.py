from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from datasets import load_dataset

from src.config import CORPUS_CONFIG, DATASET_NAME, DATASET_SPLIT, QA_CONFIG


@dataclass(frozen=True)
class Document:
    article_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    expected_article_ids: list[str]
    answer: str | None = None


def load_wixqa():
    corpus = load_dataset(DATASET_NAME, CORPUS_CONFIG, split=DATASET_SPLIT)
    simulated = load_dataset(DATASET_NAME, QA_CONFIG, split=DATASET_SPLIT)
    return corpus, simulated


def normalize_corpus_rows(rows: Iterable[dict[str, Any]]) -> list[Document]:
    return [_normalize_document(row, idx) for idx, row in enumerate(rows)]


def normalize_question_rows(rows: Iterable[dict[str, Any]]) -> list[Question]:
    return [_normalize_question(row, idx) for idx, row in enumerate(rows)]


def load_normalized_wixqa() -> tuple[list[Document], list[Question]]:
    corpus, questions = load_wixqa()
    return normalize_corpus_rows(corpus), normalize_question_rows(questions)


def _normalize_document(row: dict[str, Any], idx: int) -> Document:
    article_id = _first_value(
        row,
        [
            "article_id",
            "document_id",
            "doc_id",
            "id",
            "page_id",
            "kb_id",
            "source_id",
        ],
    )
    title = _first_value(row, ["title", "article_title", "name", "heading"], default="")
    text = _first_value(
        row,
        [
            "text",
            "contents",
            "article_text",
            "content",
            "body",
            "passage",
            "document",
            "markdown",
        ],
        default="",
    )

    if not text:
        text = _join_text_like_values(row)
    if not article_id:
        article_id = f"doc_{idx}"

    return Document(article_id=str(article_id), title=str(title), text=str(text))


def _normalize_question(row: dict[str, Any], idx: int) -> Question:
    question_id = _first_value(row, ["question_id", "query_id", "id", "qid"], default=f"q_{idx}")
    question = _first_value(row, ["question", "query", "user_query", "prompt"], default="")
    expected = _first_value(
        row,
        [
            "expected_article_ids",
            "article_ids",
            "relevant_article_ids",
            "document_ids",
            "doc_ids",
            "answer_article_ids",
            "source_ids",
            "gold_article_ids",
            "article_id",
            "document_id",
            "doc_id",
        ],
        default=[],
    )
    answer = _first_value(
        row,
        ["answer", "ground_truth", "ground_truth_answer", "response", "reference_answer"],
    )

    return Question(
        question_id=str(question_id),
        question=str(question),
        expected_article_ids=_coerce_id_list(expected),
        answer=None if answer is None else str(answer),
    )


def _first_value(row: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    lower_to_key = {key.lower(): key for key in row}
    for key in keys:
        actual = lower_to_key.get(key.lower())
        if actual is not None and row[actual] not in (None, ""):
            return row[actual]
    return default


def _coerce_id_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        if "," in value:
            return [part.strip() for part in value.split(",") if part.strip()]
        return [value]
    if isinstance(value, dict):
        for key in ["article_id", "document_id", "doc_id", "id"]:
            if key in value:
                return _coerce_id_list(value[key])
        return [str(item) for item in value.values() if item not in (None, "")]
    if isinstance(value, Iterable):
        ids: list[str] = []
        for item in value:
            ids.extend(_coerce_id_list(item))
        return ids
    return [str(value)]


def _join_text_like_values(row: dict[str, Any]) -> str:
    parts = []
    for key, value in row.items():
        if isinstance(value, str) and key.lower() not in {"id", "article_id", "document_id"}:
            parts.append(value)
    return "\n".join(parts)
