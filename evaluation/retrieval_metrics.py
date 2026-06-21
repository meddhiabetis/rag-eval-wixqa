from __future__ import annotations


def recall_at_k(expected_ids: list[str], retrieved_ids: list[str], k: int) -> float:
    expected = _as_set(expected_ids)
    if not expected:
        return 0.0
    retrieved = set(retrieved_ids[:k])
    return len(expected & retrieved) / len(expected)


def precision_at_k(expected_ids: list[str], retrieved_ids: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    expected = _as_set(expected_ids)
    retrieved = retrieved_ids[:k]
    if not retrieved:
        return 0.0
    return sum(1 for article_id in retrieved if article_id in expected) / k


def hit_at_k(expected_ids: list[str], retrieved_ids: list[str], k: int) -> float:
    expected = _as_set(expected_ids)
    return 1.0 if expected & set(retrieved_ids[:k]) else 0.0


def reciprocal_rank(expected_ids: list[str], retrieved_ids: list[str]) -> float:
    expected = _as_set(expected_ids)
    for rank, article_id in enumerate(retrieved_ids, start=1):
        if article_id in expected:
            return 1.0 / rank
    return 0.0


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def _as_set(ids: list[str]) -> set[str]:
    return {str(article_id) for article_id in ids if article_id not in (None, "")}

