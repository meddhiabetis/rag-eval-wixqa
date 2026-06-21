from __future__ import annotations

import numpy as np

from src.data_loader import Document
from src.retrievers.bm25 import BM25Retriever, RetrievalResult
from src.retrievers.dense import DenseRetriever


class HybridRetriever:
    def __init__(
        self,
        documents: list[Document],
        bm25_retriever: BM25Retriever | None = None,
        dense_retriever: DenseRetriever | None = None,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
    ):
        self.documents = documents
        self.bm25 = bm25_retriever or BM25Retriever(documents)
        self.dense = dense_retriever or DenseRetriever(documents)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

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
        bm25_scores = _min_max_normalize(self.bm25.score_all(query))
        dense_scores = _min_max_normalize(self.dense.score_all(query))
        return self.bm25_weight * bm25_scores + self.dense_weight * dense_scores


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) == 0:
        return scores
    min_score = float(np.min(scores))
    max_score = float(np.max(scores))
    if max_score == min_score:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores - min_score) / (max_score - min_score)

