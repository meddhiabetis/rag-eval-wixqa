# Enterprise RAG Evaluation Platform on WixQA

Retrieval MVP for benchmarking enterprise support knowledge-base retrieval on WixQA.

This first milestone compares:

- BM25 lexical retrieval
- Dense FAISS retrieval with `intfloat/multilingual-e5-base`
- Hybrid BM25 + dense retrieval with configurable score fusion

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run Retrieval Benchmark

Run all configured experiments:

```powershell
python -m evaluation.run_retrieval_eval --all
```

Run a quick smoke benchmark on a small question subset:

```powershell
python -m evaluation.run_retrieval_eval --all --limit 20
```

Run a faster local smoke benchmark with a reduced corpus and sample retrieved IDs:

```powershell
python -m evaluation.run_retrieval_eval --all --limit 5 --corpus-limit 200 --print-sample
```

Run one experiment:

```powershell
python -m evaluation.run_retrieval_eval --experiment experiments/bm25_top5.yaml
```

Generate the markdown report from an existing CSV:

```powershell
python -m evaluation.report --input reports/retrieval_results.csv
```

## Outputs

- `reports/retrieval_results.csv`
- `reports/retrieval_report.md`
- Dense embedding cache under `data/cache/`

## Current Scope

This milestone is retrieval-only. RAG generation, RAGAS, DeepEval, Langfuse, FastAPI, and Docker are intentionally deferred until the retrieval benchmark is stable.
