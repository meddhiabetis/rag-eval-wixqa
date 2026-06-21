from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import CACHE_DIR, EMBEDDING_MODEL
from src.data_loader import Document
from src.retrievers.bm25 import RetrievalResult


class DenseRetriever:
    def __init__(
        self,
        documents: list[Document],
        model_name: str = EMBEDDING_MODEL,
        cache_dir: Path = CACHE_DIR,
        use_cache: bool = True,
    ):
        self.documents = documents
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.model = SentenceTransformer(model_name)
        self.embeddings = self._load_or_build_embeddings()
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        scores, indices = self.search_indices(query, top_k)
        return [
            RetrievalResult(
                article_id=self.documents[idx].article_id,
                title=self.documents[idx].title,
                text=self.documents[idx].text,
                score=float(score),
                rank=rank,
            )
            for rank, (idx, score) in enumerate(zip(indices, scores), start=1)
            if idx >= 0
        ]

    def search_indices(self, query: str, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        query_embedding = self._encode_queries([query])
        scores, indices = self.index.search(query_embedding, top_k)
        return scores[0], indices[0]

    def score_all(self, query: str) -> np.ndarray:
        query_embedding = self._encode_queries([query])
        return np.matmul(self.embeddings, query_embedding[0])

    def _load_or_build_embeddings(self) -> np.ndarray:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / _embedding_cache_name(self.model_name, len(self.documents))
        if self.use_cache and cache_path.exists():
            return np.load(cache_path).astype("float32")

        texts = [_document_text(doc) for doc in self.documents]
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")
        if self.use_cache:
            np.save(cache_path, embeddings)
        return embeddings

    def _encode_queries(self, queries: list[str]) -> np.ndarray:
        return self.model.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")


def _document_text(document: Document) -> str:
    if document.title:
        return f"{document.title}\n{document.text}"
    return document.text


def _embedding_cache_name(model_name: str, doc_count: int) -> str:
    safe_model = model_name.replace("/", "__").replace(":", "_")
    return f"{safe_model}_{doc_count}_embeddings.npy"

