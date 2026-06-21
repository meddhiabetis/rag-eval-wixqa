import numpy as np

from src.data_loader import Document
from src.retrievers.hybrid import HybridRetriever, _min_max_normalize


class FakeRetriever:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def score_all(self, query):
        return self.scores


def test_min_max_normalize_handles_constant_scores():
    assert np.array_equal(_min_max_normalize(np.array([2.0, 2.0])), np.array([0.0, 0.0]))


def test_hybrid_weighted_score_fusion_ranks_expected_document():
    docs = [
        Document(article_id="a", title="", text=""),
        Document(article_id="b", title="", text=""),
    ]
    retriever = HybridRetriever(
        docs,
        bm25_retriever=FakeRetriever([10, 0]),
        dense_retriever=FakeRetriever([0, 10]),
        bm25_weight=0.2,
        dense_weight=0.8,
    )

    assert retriever.search("query", top_k=1)[0].article_id == "b"

