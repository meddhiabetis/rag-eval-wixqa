from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from src.config import REPORTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a markdown retrieval report.")
    parser.add_argument("--input", type=Path, default=REPORTS_DIR / "retrieval_results.csv")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "retrieval_report.md")
    args = parser.parse_args()
    write_retrieval_report(args.input, args.output)
    print(f"Wrote {args.output}")


def write_retrieval_report(input_path: Path, output_path: Path) -> None:
    rows = _read_rows(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best = _best_row(rows)
    lines = [
        "# WixQA Retrieval Benchmark",
        "",
        "This report compares BM25, dense FAISS, and hybrid retrieval on WixQA simulated questions.",
        "",
    ]
    if best:
        lines.extend(
            [
                "## Best Experiment",
                "",
                (
                    f"Best by Recall@5 then MRR: **{best['experiment_name']}** "
                    f"(Recall@5={best['recall_at_5']}, MRR={best['mrr']}, "
                    f"avg latency={best['avg_latency_ms']} ms)."
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Results",
            "",
            _markdown_table(rows),
            "",
            "## Notes",
            "",
            "- Recall@K measures whether expected source articles are retrieved in the top K.",
            "- MRR rewards placing the first correct article higher in the ranking.",
            "- Hybrid retrieval uses per-query min-max normalization before score fusion.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda row: (float(row["recall_at_5"]), float(row["mrr"])))


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    columns = [
        "experiment_name",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "mrr",
        "hit_at_5",
        "avg_latency_ms",
    ]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows]
    return "\n".join([header, separator, *body])


if __name__ == "__main__":
    main()

