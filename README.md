---
title: Hybrid Search Enterprise RAG
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Hybrid BM25 + vector RAG with reranking and citations
---

# Hybrid Search Enterprise RAG System

Ingests PDF documents, indexes them with dense vectors (ChromaDB + all-mpnet-base-v2) and sparse keywords (BM25),
fuses results with Reciprocal Rank Fusion, reranks with a cross-encoder, and generates cited answers
(Groq, with Gemini as fallback).

## Architecture
PDFs → loader → splitter → ChromaDB (dense) + BM25 (sparse)
Query → dense top-10 + BM25 top-10 → RRF → cross-encoder rerank → top-k → LLM → answer with [n] citations

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt gradio==5.49.1
cp .env.example .env   # add GROQ_API_KEY / GOOGLE_API_KEY
python main.py ingest
python app.py          # opens the Gradio UI
```

## CLI
```bash
python main.py ask "What is a mutual fund?"
python main.py eval-retrieval
python main.py eval-rag
pytest
```

## Deploying on Hugging Face Spaces
Set `GROQ_API_KEY` (and optionally `GOOGLE_API_KEY`) as **Secrets** in the Space settings.
The index is rebuilt automatically on startup because Space storage is ephemeral.

## Evaluation results
(paste the table from `python main.py eval-retrieval` here)

## Project layout
`ingestion/` loading and chunking · `retrieval/` dense, BM25, fusion, rerank · `generation/` prompts, LLM, chain ·
`evaluation/` retrieval and RAG metrics · `app.py` Gradio UI · `tests/`