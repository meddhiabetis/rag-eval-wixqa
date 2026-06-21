# WixQA Retrieval Benchmark

This report compares BM25, dense FAISS, and hybrid retrieval on WixQA simulated questions.

## Best Experiment

Best by Recall@5 then MRR: **bm25_top10** (Recall@5=1.0, MRR=1.0, avg latency=7.58 ms).

## Results

| experiment_name | recall_at_1 | recall_at_5 | recall_at_10 | mrr | hit_at_5 | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- |
| bm25_top10 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 7.58 |
| bm25_top5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 5.93 |
| dense_top10 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 80.92 |
| dense_top5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 54.1 |
| hybrid_top10 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 125.33 |
| hybrid_top5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 56.58 |

## Notes

- Recall@K measures whether expected source articles are retrieved in the top K.
- MRR rewards placing the first correct article higher in the ranking.
- Hybrid retrieval uses per-query min-max normalization before score fusion.
