from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import yaml

from evaluation.report import write_retrieval_report
from evaluation.retrieval_metrics import (
    aggregate_metrics,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.config import EXPERIMENTS_DIR, REPORTS_DIR
from src.data_loader import Question, load_normalized_wixqa
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.dense import DenseRetriever
from src.retrievers.hybrid import HybridRetriever


RESULT_COLUMNS = [
    "experiment_name",
    "retriever",
    "top_k",
    "num_questions",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "precision_at_5",
    "hit_at_5",
    "mrr",
    "avg_latency_ms",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WixQA retrieval benchmarks.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--experiment", type=Path, help="Path to one experiment YAML file.")
    group.add_argument("--all", action="store_true", help="Run every YAML experiment in experiments/.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "retrieval_results.csv")
    parser.add_argument("--limit", type=int, default=None, help="Optional question limit for smoke runs.")
    parser.add_argument("--corpus-limit", type=int, default=None, help="Optional corpus limit for smoke runs.")
    parser.add_argument("--print-sample", action="store_true", help="Print one sample question and retrieved IDs.")
    args = parser.parse_args()

    experiment_paths = sorted(EXPERIMENTS_DIR.glob("*.yaml")) if args.all else [args.experiment]
    results = run_experiments(
        experiment_paths,
        limit=args.limit,
        corpus_limit=args.corpus_limit,
        print_sample=args.print_sample,
    )
    write_results(args.output, results)
    write_retrieval_report(args.output, REPORTS_DIR / "retrieval_report.md")
    print(f"Wrote {args.output}")
    print(f"Wrote {REPORTS_DIR / 'retrieval_report.md'}")


def run_experiments(
    experiment_paths: list[Path],
    limit: int | None = None,
    corpus_limit: int | None = None,
    print_sample: bool = False,
) -> list[dict[str, Any]]:
    documents, questions = load_normalized_wixqa()
    if corpus_limit:
        documents = documents[:corpus_limit]
        available_ids = {document.article_id for document in documents}
        questions = [
            question
            for question in questions
            if available_ids.intersection(question.expected_article_ids)
        ]
    questions = [question for question in questions if question.expected_article_ids and question.question]
    if limit:
        questions = questions[:limit]

    bm25 = BM25Retriever(documents)
    dense: DenseRetriever | None = None
    results = []

    for path in experiment_paths:
        config = _load_yaml(path)
        retriever_name = config["retriever"]
        top_k = int(config["top_k"])

        if retriever_name == "bm25":
            retriever = bm25
        elif retriever_name == "dense":
            dense = dense or DenseRetriever(documents)
            retriever = dense
        elif retriever_name == "hybrid":
            dense = dense or DenseRetriever(documents)
            retriever = HybridRetriever(
                documents,
                bm25_retriever=bm25,
                dense_retriever=dense,
                bm25_weight=float(config.get("bm25_weight", 0.5)),
                dense_weight=float(config.get("dense_weight", 0.5)),
            )
        else:
            raise ValueError(f"Unknown retriever: {retriever_name}")

        results.append(
            evaluate_experiment(
                config["name"],
                retriever_name,
                top_k,
                retriever,
                questions,
                print_sample=print_sample,
            )
        )

    return results


def evaluate_experiment(
    experiment_name: str,
    retriever_name: str,
    top_k: int,
    retriever: Any,
    questions: list[Question],
    print_sample: bool = False,
) -> dict[str, Any]:
    metric_rows = []
    latencies = []
    retrieval_depth = max(10, top_k)

    for question in questions:
        start = time.perf_counter()
        retrieved = retriever.search(question.question, top_k=retrieval_depth)
        latencies.append((time.perf_counter() - start) * 1000)
        retrieved_ids = [result.article_id for result in retrieved]
        if print_sample and len(metric_rows) == 0:
            print(f"\n[{experiment_name}]")
            print(f"Question: {question.question}")
            print(f"Expected article IDs: {question.expected_article_ids}")
            print(f"Retrieved top {top_k} article IDs: {retrieved_ids[:top_k]}")
        expected_ids = question.expected_article_ids
        metric_rows.append(
            {
                "recall_at_1": recall_at_k(expected_ids, retrieved_ids, 1),
                "recall_at_3": recall_at_k(expected_ids, retrieved_ids, 3),
                "recall_at_5": recall_at_k(expected_ids, retrieved_ids, 5),
                "recall_at_10": recall_at_k(expected_ids, retrieved_ids, 10),
                "precision_at_5": precision_at_k(expected_ids, retrieved_ids, 5),
                "hit_at_5": hit_at_k(expected_ids, retrieved_ids, 5),
                "mrr": reciprocal_rank(expected_ids, retrieved_ids),
            }
        )

    aggregate = aggregate_metrics(metric_rows)
    if not aggregate:
        aggregate = {
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "precision_at_5": 0.0,
            "hit_at_5": 0.0,
            "mrr": 0.0,
        }
    return {
        "experiment_name": experiment_name,
        "retriever": retriever_name,
        "top_k": top_k,
        "num_questions": len(questions),
        **{key: round(value, 4) for key, value in aggregate.items()},
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def write_results(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


if __name__ == "__main__":
    main()
