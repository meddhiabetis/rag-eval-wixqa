from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from src.data_loader import Document


TOKEN_PATTERN = re.compile(r"\b\w+\b")


@dataclass(frozen=True)
class RetrievalResult:
    article_id: str
    title: str
    text: str
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self._tokenized_corpus = [tokenize(_document_text(doc)) for doc in documents]
        self._index = BM25Okapi(self._tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        scores = self.score_all(query)
        if len(scores) == 0:
            return []
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievalResult(
                article_id=self.documents[idx].article_id,
                title=self.documents[idx].title,
                text=self.documents[idx].text,
                score=float(scores[idx]),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]

    def score_all(self, query: str) -> np.ndarray:
        return np.asarray(self._index.get_scores(tokenize(query)), dtype=np.float32)


def _document_text(document: Document) -> str:
    if document.title:
        return f"{document.title}\n{document.text}"
    return document.text

