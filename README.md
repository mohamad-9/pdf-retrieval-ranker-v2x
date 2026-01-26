# pdf_retrieval_ranker_v2

Retrieval-first RAG (Phase 1 = retrieval only).

## Goal
Given a fixed PDF in `data/latest.pdf`, rank ALL chunks for any user question using embeddings + cosine similarity.

## Quickstart (Phase 1)
```bash
source .venv/bin/activate
python -m src.main --hello
