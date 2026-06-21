from evaluation.retrieval_metrics import (
    aggregate_metrics,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_counts_expected_matches():
    assert recall_at_k(["a", "b"], ["x", "a", "y"], 3) == 0.5


def test_precision_at_k_uses_k_denominator():
    assert precision_at_k(["a", "b"], ["a", "x", "b"], 5) == 0.4


def test_hit_at_k_detects_any_match():
    assert hit_at_k(["a"], ["x", "a"], 1) == 0.0
    assert hit_at_k(["a"], ["x", "a"], 2) == 1.0


def test_reciprocal_rank_uses_first_correct_rank():
    assert reciprocal_rank(["a", "b"], ["x", "b", "a"]) == 0.5


def test_aggregate_metrics_handles_empty_rows():
    assert aggregate_metrics([]) == {}
