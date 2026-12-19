# Hybrid Search Enterprise RAG System

A retrieval-augmented generation (RAG) system that answers questions about finance documents and cites the passages it used.

Instead of relying on one search method, it combines two: **dense vector search** (finds passages by meaning) and **BM25 keyword search** (finds passages by exact words). The results are merged, re-scored by a cross-encoder, and passed to an LLM that must answer only from the retrieved text.

---

## Table of contents

1. [What this project does](#what-this-project-does)
2. [How it works](#how-it-works)
3. [Tech stack](#tech-stack)
4. [Project structure](#project-structure)
5. [Setup (Windows and Mac/Linux)](#setup)
6. [Configuration](#configuration)
7. [Usage](#usage)
8. [Testing and evaluation](#testing-and-evaluation)
9. [Deploying to Hugging Face Spaces](#deploying-to-hugging-face-spaces)
10. [Project history: what was built, what failed, what was fixed](#project-history)
11. [Known limitations](#known-limitations)
12. [How to improve the project](#how-to-improve-the-project)
13. [Lessons learned](#lessons-learned)

---

## What this project does

**Documents indexed**

| Document | Size | Content |
|---|---|---|
| SEBI Financial Education Booklet | 73 pages | Explanatory prose about saving and investing |
| CBIC GST Ready Reckoner (CGST rates on goods) | 94 pages | Dense tables of tariff items and rates |

The two documents were chosen on purpose. Prose favours semantic search, while tables full of codes and product names favour keyword search, so together they show why hybrid search is worth building. In total, 167 pages become 961 chunks.

**Example questions**

- What is a mutual fund?
- What are the three pillars of investment?
- What is the rate on Portland cement?

Every answer comes with numbered sources such as `[1]`, `[2]`, so each claim can be checked against the original passage.

---

## How it works

```
PDFs -> loader -> splitter (500 chars, 100 overlap)
     -> embeddings (all-mpnet-base-v2) -> ChromaDB      (dense index)
     -> BM25 index built from the stored chunks          (sparse index)

Question -> dense top 10 + BM25 top 10
         -> Reciprocal Rank Fusion (k = 60), keep best 20 candidates
         -> cross-encoder scores all 20
         -> blend retrieval order and reranker order (RRF), keep top 6
         -> LLM (Groq, Gemini fallback) -> answer with [n] citations
```

1. **Ingest.** Download the PDFs, split them into 500-character chunks with 100 characters of overlap, embed with `all-mpnet-base-v2`, and store them in ChromaDB. Chunk IDs are stable content hashes, so re-ingesting replaces old chunks instead of duplicating them.
2. **Retrieve.** Top 10 from dense search plus top 10 from BM25. BM25 ignores a small list of filler words.
3. **Fuse.** Reciprocal Rank Fusion merges the two ranked lists and keeps the best 20.
4. **Rerank.** A MiniLM cross-encoder scores every candidate. The final order blends the retrieval order and the reranker order with RRF, so one weak reranker verdict cannot remove a chunk the retrieval stage ranked well.
5. **Generate.** Groq (`openai/gpt-oss-120b`) answers, with Gemini (`gemini-3.5-flash-lite`) as an automatic fallback. The prompt demands `[n]` citations, tells the model to name tax rates exactly as the document labels them, and sets a fixed refusal sentence when the context has no answer.
6. **Serve.** A Gradio web interface (white theme, green accent) and a command-line interface.

---

## Tech stack

| Layer | Choice |
|---|---|
| PDF loading and splitting | pypdf, LangChain text splitters |
| Embeddings | sentence-transformers/all-mpnet-base-v2 |
| Vector store | ChromaDB |
| Keyword search | rank-bm25 with a small stopword list |
| Fusion | Reciprocal Rank Fusion |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Groq primary, Gemini fallback (LangChain) |
| UI | Gradio (planned for Hugging Face Spaces) |
| Tests and evaluation | pytest, a simple retrieval check, Ragas |

---

## Project structure

```
.
├── app.py                    Gradio UI (entry point for Hugging Face Spaces)
├── main.py                   Command line: ingest, ask, eval-retrieval, eval-rag
├── config.py                 All settings in one place
├── requirements.txt
├── pyproject.toml            Includes pytest settings
├── .env.example              Template for API keys (copy to .env)
├── ingestion/
│   ├── loader.py             Download and read PDFs
│   ├── splitter.py           Chunking
│   └── pipeline.py           run_ingestion() and ensure_index()
├── retrieval/
│   ├── embeddings.py         Embedding model
│   ├── vector_store.py       ChromaDB: lazy init, stable IDs, dense search
│   ├── bm25.py               Keyword index and search
│   ├── fusion.py             Reciprocal Rank Fusion
│   ├── reranker.py           Cross-encoder
│   └── hybrid.py             One entry point: dense, sparse or hybrid; rerank on/off
├── generation/
│   ├── prompts.py            Cite-only-from-context prompt
│   ├── llm.py                Groq with Gemini fallback
│   └── chain.py              Retrieve, prompt, answer, sources
├── evaluation/
│   ├── eval_dataset.json     Small question set with keywords
│   ├── retrieval_eval.py     Is the right passage in the top 5?
│   ├── rag_eval.py           Optional LLM-judged scores
│   └── ragas_eval.py         Faithfulness and answer relevancy with Ragas
└── tests/                    11 unit tests (fusion, chunking, BM25)
```

---

## Setup

**1. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell says running scripts is disabled, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Mac/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
pip install gradio==5.49.1
```

Gradio is not listed in `requirements.txt` on purpose: a Hugging Face Space installs it from `sdk_version` in the settings above, so you only install it by hand for local runs.

**3. Add your API keys**

Copy `.env.example` to `.env` and fill in the keys. You can use one or both; with both set, Groq answers first and Gemini is the automatic fallback.

```
GROQ_API_KEY=your_groq_key
GOOGLE_API_KEY=your_google_key
```

Use no quotes and no spaces around `=`. Groq keys come from console.groq.com, Gemini keys from aistudio.google.com. Never commit `.env`.

---

## Configuration

Everything lives in `config.py`.

| Setting | Value | Meaning |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 100 | Chunking (smaller chunks fixed the table-row problem) |
| `DENSE_K` / `SPARSE_K` | 10 / 10 | Results taken from each search method |
| `RRF_K` | 60 | Constant in the fusion formula |
| `RERANK_CANDIDATES` | 20 | Candidates scored by the reranker |
| `FINAL_K` | 6 | Passages sent to the LLM |
| `EMBEDDING_MODEL` | all-mpnet-base-v2 | Dense embeddings |
| `RERANKER_MODEL` | ms-marco-MiniLM-L-6-v2 | Cross-encoder |
| `GROQ_MODEL` | openai/gpt-oss-120b | Primary LLM |
| `GEMINI_MODEL` | gemini-3.5-flash-lite | Fallback LLM |

The two model names can be overridden with `GROQ_MODEL` and `GEMINI_MODEL` in `.env`. Model names get retired over time, so if you see a 404 "model not found" error, change the name there.

---

## Usage

```bash
python main.py ingest                          # build the index (first run downloads models and PDFs)
python main.py ask "What is a mutual fund?"    # answer a question in the terminal
python main.py ask "..." --mode sparse         # modes: dense, sparse, hybrid
python main.py ask "..." --no-rerank           # skip the reranker
python app.py                                  # open the web UI at http://127.0.0.1:7860
```

The web UI has example questions, a retrieval-settings panel (mode, reranking on or off, number of passages sent to the LLM), an answer panel, and a numbered sources panel.

---

## Testing and evaluation

**Unit tests** (no API keys or model downloads needed):

```bash
pytest
```

11 tests cover fusion, chunking and BM25, and all pass.

**Retrieval check** (8 questions, 4 from each document; a question counts as a success when a top-5 passage contains the required keyword):

```bash
python main.py eval-retrieval
```

It compares four methods: dense only, BM25 only, hybrid, and hybrid with rerank.

**Ragas** (faithfulness: are the answer's claims supported by the passages; answer relevancy: does the answer address the question; both scored 0 to 1 with a Groq judge and the local embedding model):

```bash
pip install ragas        # local only, do not add it to requirements.txt
python -m evaluation.ragas_eval
```

**Results** (fill these in after running the two commands):

| Method | Questions found in top 5 (of 8) |
|---|---|
| Dense only | to be filled |
| BM25 only | to be filled |
| Hybrid | to be filled |
| Hybrid + rerank | to be filled |

| Ragas metric | Average (0 to 1) |
|---|---|
| Faithfulness | to be filled |
| Answer relevancy | to be filled |

What debugging already showed: dense-only search missed keyword-style lookups that BM25 and hybrid found, which supports the hybrid design. It also showed that an off-the-shelf reranker can hurt on table text. With only 8 questions and a judge from the same model family as the answer generator, treat these numbers as rough signals, not a benchmark.

---

## Deploying to Hugging Face Spaces

Hugging Face Spaces no longer offers Streamlit as a native SDK, so the UI is built with Gradio. `app.py` sits in the repository root and the settings block at the top of this file configures the Space.

1. Make sure `.env` is not tracked by git (`git rm --cached .env`) and rotate any key that was ever committed. Old commits still contain it.
2. Create a new Space at huggingface.co: SDK **Gradio**, hardware **CPU basic (free)**.
3. In the Space under **Settings -> Variables and secrets**, add secrets named exactly `GROQ_API_KEY` and `GOOGLE_API_KEY`. Do not upload `.env`.
4. Push the code:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push space main
   ```
   When asked for a password, use a Hugging Face access token with write permission.
5. Watch the **Logs** tab. The first start takes a few minutes: install packages, download two models, download both PDFs, build the index, then it prints "Ready".

**Things to know**

- The Space disk is wiped on every restart. `app.py` calls `ensure_index()` at startup, which rebuilds the index when it is empty, so a cold start repeats the ingestion.
- A public Space spends your API quota. The app limits questions to 500 characters and runs a small queue (max 20 waiting, 2 at once). Make the Space private or add a login if it gets busy.
- Gradio is pinned to 5.49.1 and the app has not been tested on newer major versions.
- `requirements.txt` pins `huggingface-hub<2` (see the troubleshooting table below).

---

## Project history

### Where the project started

- Done: document loader, text splitter, embedding helper, config and requirements. The pipeline only loaded and chunked; nothing was stored.
- A 539-line prototype (`docs_loader.py`) held a working all-in-one version of Chroma, BM25, RRF and reranking, but built everything at import time.
- Empty: all retrieval modules, the generation package, evaluation, the app, `main.py`, tests and the README.
- A `.env` file had been committed to the public repository.

### What was built

- **Retrieval package:** lazy Chroma with stable chunk IDs and replace-on-reingest, BM25, RRF, reranker, and one `hybrid_search` entry point.
- **Generation package:** cite-only-from-context prompt, Groq with Gemini fallback, answer chain with sources.
- **Ingestion:** the pipeline now embeds and stores chunks, plus `ensure_index()` for automatic rebuilds.
- **Interfaces:** command line (`ingest`, `ask`, `eval-retrieval`, `eval-rag`) and a Gradio UI.
- **Quality:** 11 unit tests, a small retrieval check, and a Ragas script.
- **Housekeeping:** `.gitignore`, `.env.example`, and this README with the Space configuration.

### What failed and how it was fixed

| Problem | Cause | Fix |
|---|---|---|
| API key file in the public repo | `.env` was committed before it was git-ignored | Stop tracking it (`git rm --cached .env`), add `.env.example`, rotate the key if it was real. The old key still exists in git history. |
| PowerShell refused to activate the virtual environment | Windows script execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| pytest: `No module named 'retrieval'` / `'config'` | `pyproject.toml` had no pytest path settings | Added `pythonpath = ["."]` under `[tool.pytest.ini_options]` |
| `main.py` printed nothing | The file was empty | Wrote the command-line interface |
| `ImportError` on `sentence_transformers` | Installing Gradio pinned `huggingface-hub` to 1.33, but `transformers` needed 2.4 or newer | Reinstalled with `huggingface-hub<2` and added that pin to `requirements.txt` |
| Groq 404: model not found | `llama-3.3-70b-versatile` was not available to the key | Switched to `openai/gpt-oss-120b` |
| Gemini fallback never rescued the request | `gemini-2.0-flash` was shut down in June 2026 | Switched to `gemini-3.5-flash-lite` |
| Streamlit UI could not be deployed natively | Spaces no longer offers Streamlit as a native SDK | Rebuilt the UI in Gradio as a single `app.py` |
| Index lost on every Space restart | Space storage is ephemeral | `ensure_index()` ingests on startup when the index is empty |
| Model citations in the wrong format and called GST instead of CGST | gpt-oss uses its own citation style and the prompt was too loose | Stricter prompt rules, and `clean_answer()` converts the markers into `[5]`. The first version only deleted them, which left no citations at all |
| Ragas script crashed with `FileNotFoundError` | `evaluation/eval_dataset.json` did not exist yet | Created the dataset file. The Ragas deprecation warnings are harmless. |

### The hardest bug: the cement question

Asking "What GST rate applies to cement?" returned "I couldn't find this in the provided documents", even though the answer exists on page 29 (Portland cement, Schedule II, 9%). The investigation went stage by stage:

1. **Checked the data.** The row was in the index, so ingestion was fine.
2. **Dense search never retrieved it, while BM25 did.** The embedding model handles table rows made of codes and short names poorly.
3. **The row sat at the end of a 1000-character chunk** that was mostly about nicotine products, marble and granite, so the chunk's meaning did not match the question. Fix: chunk size 500 with overlap 100 (502 chunks became 961).
4. **BM25 was ranking on filler words** such as "what", "applies" and "rate". Fix: a small stopword list.
5. **The reranker then pushed the right chunk out.** Position of the target chunk: 5th after fusion, 6th after the MiniLM reranker, 10th after the larger BGE reranker. Fixes: kept MiniLM (smaller and better here), pass all 20 candidates to the reranker, blend the retrieval order with the reranker order instead of trusting the reranker alone, and send 6 passages to the LLM.
6. **The debug script used 4 results while the app used 5,** which made early diagnostics misleading. It was rewritten to read the same setting as the app.

After these changes, hybrid search with reranking returned the target chunk in the top 6 and the pipeline produced a correct answer.

### Current status

**Working:** ingestion, hybrid retrieval, reranking, cited answers, command line and Gradio UI, unit tests.

**Still to do:**

- Deploy to Hugging Face Spaces.
- Run both evaluations and record the numbers above.
- Clean up: delete `docs_loader.py` and the old `app/` folder, remove or git-ignore helper scripts (`list_models.py`, `debug_retrieval.py`, `debug_rank.py`), and confirm `.env` is no longer tracked.
- Small UI fixes suggested after reviewing a screenshot: remove the raw reranker score from the sources panel, make the passages slider default to `FINAL_K`, and give the example buttons visible borders.

---

## Known limitations

- Tables are extracted as plain text, so the link between a row and its section heading (for example "Schedule II - 9%") can be lost inside a chunk.
- The GST document lists **CGST rates only**. A rate of 9% means CGST 9%. The total GST rate is not stated in the document, so the system does not claim one.
- The free Space sleeps when idle and rebuilds the index on wake-up, which takes a few minutes.
- The evaluation set is tiny (8 questions), and the Ragas judge is from the same model family as the answer generator.
- A public Space spends the owner's API quota.
- Overlapping chunks sometimes appear twice in the sources.
- The reranker was tuned while debugging one question, so its benefit is unproven until the evaluation table is filled.

---

## How to improve the project

**Quick wins**

1. Grow the evaluation set to 20 or more questions and publish the results table here.
2. Remove duplicate or heavily overlapping passages before sending them to the LLM.
3. Add a note in the UI that the GST figures are CGST rates.
4. Add a rate limit or a simple login if the Space becomes public and popular.

**Medium effort, biggest expected gain**

5. **Table-aware parsing:** extract each tariff row as its own chunk and attach its section heading and rate (for example "Schedule II, 9%") as metadata. This targets the weakest part of the system.
6. **Query routing or metadata filters:** detect whether a question is about GST or investing and search only the relevant document.
7. Use the evaluation table to choose between rerankers, or to drop reranking if it does not help. Also try weighting BM25 higher in the fusion step.
8. Persist the index (for example in a Hugging Face dataset repo, or ship a prebuilt index) so a restart does not trigger re-ingestion.
9. Add the IGST and SGST documents so total-tax questions can be answered from the sources.

**Longer term**

10. Streaming answers and chat history with follow-up questions.
11. Query rewriting for vague questions.
12. Private per-session document upload.
13. Continuous integration that runs the tests and the retrieval check on every push.
14. Logging and tracing of questions, retrieved passages and latency.

---

## Lessons learned

- Test retrieval stage by stage (dense, keyword, fused, reranked) before blaming the language model.
- Chunk size can matter as much as the choice of model.
- Model names get retired. Keep them configurable through environment variables.
- Pin or check dependency versions, especially around `huggingface-hub`.
- Do not tune a system on a single question. Use a small evaluation set to decide.
- Keep secrets out of git from the first commit.

---

## Data sources

- SEBI Financial Education Booklet (investor.sebi.gov.in)
- CBIC GST Ready Reckoner indicating updated CGST rates on goods (hosted by a2ztaxcorp.net)

Answers are generated from these documents for learning and demonstration. They are not tax or investment advice.
