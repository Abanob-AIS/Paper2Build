# Paper2Build: A RAG-Powered Chatbot for Understanding RAG and Large Language Models

## 1. Project Overview

**Paper2Build** is an academic Retrieval-Augmented Generation (RAG) chatbot built for course **AIE417**. It answers questions on Retrieval-Augmented Generation, Large Language Models, Transformers, Text Embeddings, RLHF, and Generative AI using a curated corpus of **30 peer-reviewed arXiv research papers**, returning context-grounded answers with paper titles, page numbers, cosine similarity scores, and retrieved excerpts.

### Problem Statement

Students and early-stage practitioners who want to learn how RAG and modern LLMs actually work usually have to read dense, lengthy research papers (often 20–100+ pages each) spread across many sources. General-purpose chatbots answer these questions from memory, so their explanations can be outdated, vague, or simply hallucinated (e.g., inventing how a method works), and they give no way to check where an answer came from. Paper2Build solves this by answering **only from the original research papers** and showing the exact paper, page, and passage behind every answer, so the user can trust and verify what they learn.

### Target Users

- **University students** (e.g., AI/CS courses such as AIE417) studying RAG, Transformers, embeddings, and LLMs who need clear, source-backed explanations.
- **Instructors and teaching assistants** preparing lectures or assignments who want quick, cited references to the original papers.
- **Developers and engineers** building RAG/LLM systems who need grounded answers about design choices (chunking, retrieval, embeddings, alignment) without reading every paper end to end.
- **Junior researchers** doing literature review who want to locate the relevant paper and page quickly.

---

## 2. Main Objectives

1. Implement a complete end-to-end RAG pipeline from scratch in Python without high-level orchestration abstractions.
2. Compute vector similarity manually using NumPy (`np.linalg.norm` and `np.dot`).
3. Ground LLM responses strictly in retrieved academic evidence with source title and page attribution.
4. Provide an interactive Streamlit web interface with transparent chunk inspection.
5. Evaluate Without-RAG vs. With-RAG performance across 15 curated AI questions.

---

## 3. Key Features

- Natural-language Q&A over **30 verified academic papers** (`1,367` chunks).
- Expandable source citations displaying **paper title**, **page range**, **similarity percentage**, and **chunk text**.
- Explicit refusal behavior when retrieved context lacks sufficient evidence (preventing unsupported hallucination).
- Configurable Top-K slider (`1–10`, default `5`) and similarity threshold filtering (`0.25`).
- Dual OpenAI-compatible API architecture supporting **Groq (`openai/gpt-oss-20b`)** as the verified working provider (plus optional Google Gemini config via `.env`).
- Full 15-question Without-RAG vs. With-RAG evaluation pipeline with automated metrics and a manual rubric review.

---

## 4. RAG Architecture

```text
+-------------------------------------------------------------------+
|                   STREAMLIT WEB UI (app.py)                       |
|   Provider selector (Groq / Gemini) | Top-K slider | Source view  |
+---------------------------------+---------------------------------+
                                  | user question
                                  v
+-------------------------------------------------------------------+
|                   RAG PIPELINE (rag_pipeline.py)                  |
|                                                                   |
|  1. Query Embedding   -> embeddings.py (all-MiniLM-L6-v2, 384d)   |
|  2. Cosine Similarity -> retriever.py  (manual NumPy dot / norm)  |
|  3. Top-K Selection   -> retriever.py  (K=5, threshold=0.25)      |
|  4. Context Builder   -> retriever.py  ([Source: "Title", Page X])|
|  5. LLM Generation    -> llm.py        (Groq: openai/gpt-oss-20b) |
|  6. Response + Trace  -> answer + titles + page numbers + scores  |
+-------------------------------------------------------------------+
                                  ^
                                  | pre-computed index
+-------------------------------------------------------------------+
|                 OFFLINE KNOWLEDGE BASE PIPELINE                   |
|  PDFs (data/papers/) -> document_loader.py -> text_cleaner.py     |
|  -> chunker.py (450 words, 60 overlap) -> processed_chunks.json   |
|  -> embeddings.py -> storage/document_embeddings.npy (1367 x 384) |
+-------------------------------------------------------------------+
```

---

## 5. End-to-End Pipeline Explanation

1. **Query Encoding**: `EmbeddingManager.embed_query` converts the question into a 384-dimensional vector using `sentence-transformers/all-MiniLM-L6-v2`.
2. **Vector Comparison**: `cosine_similarity` compares the query vector against all `1,367` precomputed chunk vectors.
3. **Top-K Retrieval & Filtering**: `top_k_retrieval` ranks indices via `np.argsort` in descending order, retains Top-K chunks (`K=5`), and removes results below `MIN_SIMILARITY_THRESHOLD` (`0.25`).
4. **Prompt & Context Formatting**: `build_context` formats each chunk as `[Source: "Paper Title", Page X]` up to `max_context_tokens` (`6,000`).
5. **Grounded Generation**: `OpenAICompatibleLLM` sends the system grounding prompt, retrieved context, and user question to the selected API provider.

---

## 6. Knowledge Base Description

The corpus consists of **30 verified arXiv papers** (`2013–2024`, `54.01 MB` total, largest single PDF `9.79 MB`) verified `30/30` in `data/verification_report.csv` and cataloged in `data/metadata.csv`:

| Topic | Papers | Paper IDs |
|---|---:|---|
| Retrieval-Augmented Generation (RAG) | 12 | `paper_01` – `paper_12` |
| Large Language Models (LLMs) | 6 | `paper_13` – `paper_18` |
| Transformers Architecture | 4 | `paper_19` – `paper_22` |
| Embeddings and Semantic Search | 4 | `paper_23` – `paper_26` |
| RLHF and Alignment | 2 | `paper_27` – `paper_28` |
| Generative AI | 2 | `paper_29` – `paper_30` |

*Redistribution note*: Original arXiv e-prints are included for academic reproducibility (course AIE417) with full arXiv IDs and attributions in `data/metadata.csv`. Each paper can also be re-downloaded from `https://arxiv.org/abs/<arxiv_id>` using the IDs listed there.

---

## 7. Document Extraction & Cleaning

- `document_loader.py` extracts text page-by-page using **PyMuPDF (`fitz`)**, binding every page string to `paper_id`, `paper_title`, `page_number`, and `topic`.
- `text_cleaner.py` normalizes Unicode ligatures (`ﬁ`, `ﬂ`), strips boilerplate running headers/footers and standalone page numbers, and collapses whitespace while preserving equations and academic terminology.

---

## 8. Chunking Strategy

`chunker.py` splits cleaned document pages using a word-based sliding window:
- `CHUNK_SIZE_WORDS = 450` words per chunk
- `CHUNK_OVERLAP_WORDS = 60` overlapping words (`390`-word step size)
- Output: `1,367` structured chunk records stored in `data/processed_chunks.json`.

---

## 9. Embedding Model

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Output shape: `(1367, 384)` stored as `float32` in `storage/document_embeddings.npy` (`0` NaNs, `0` Infs, `0` zero vectors)
- Metadata tracked in `storage/document_embeddings.meta.json`.

---

## 10. Manual NumPy Cosine Similarity

`retriever.py` implements cosine similarity directly in NumPy without FAISS, SciPy, or scikit-learn:

$$\text{cosine\_similarity}(\mathbf{q}, \mathbf{d}_i) = \frac{\mathbf{d}_i \cdot \mathbf{q}}{\max(\|\mathbf{d}_i\|_2 \, \|\mathbf{q}\|_2,\; 10^{-10})}$$

- `query_norm = np.linalg.norm(query_embedding)`
- `document_norms = np.linalg.norm(document_embeddings, axis=1)`
- `dot_products = np.dot(document_embeddings, query_embedding)`

---

## 11. Top-K Retrieval

`top_k_retrieval` sorts cosine similarity scores descending (`np.argsort(scores)[::-1][:k]`), applies `MIN_SIMILARITY_THRESHOLD = 0.25`, and returns chunk metadata (`paper_title`, `paper_id`, `page_number`, `topic`, `similarity_score`, `chunk_text`).

---

## 12. LLM Integration

- Implemented via `OpenAICompatibleLLM` in `llm.py` (`requests`-based HTTP client reading credentials exclusively from environment variables / `.env`).
- **Verified Working Provider**: **`groq`** using model **`openai/gpt-oss-20b`** (`https://api.groq.com/openai/v1`). Passed direct API tests, end-to-end RAG tests, Streamlit `AppTest`, and all `30/30` evaluation runs.
- **Google Gemini Status**: Configured optionally (`gemini-3.8-flash` at `https://generativelanguage.googleapis.com/v1beta/openai`), **not operationally verified** because Google's endpoint returned `ReadTimeout` (`60.375s`) and repeated `HTTP 503` (*"currently experiencing high demand"*) errors during Phases 4 and 4B. No automatic cross-provider fallback occurs.
- Local HuggingFace profiles (`cpu_default`, `gpu_mid`, etc.) also exist in `config.py` for offline use, though API mode (`LLM_PROFILE=api`) avoids multi-gigabyte model downloads.

---

## 13. Streamlit Interface

`app.py` provides:
- Sidebar **LLM Provider** selector (`Groq (openai/gpt-oss-20b)` default; `Google Gemini (gemini-3.8-flash)` selectable), **Top-K** slider (`1–10`), paper catalog viewer, and pipeline status panel.
- Quick sample prompts and chat input.
- Collapsible **Sources & Retrieved Chunks** section listing paper titles, page numbers, cosine similarity %, retrieved text excerpts, and latency caption.
- Clear error alerts on missing keys or API failures without exposing secrets.

---

## 14. Evaluation Methodology

`evaluation.py` evaluates `15` questions (`evaluation/evaluation_questions.json`) across `5` AI topics (`RAG`, `Embeddings`, `Transformers`, `RLHF`, `LLM`) and `3` difficulty levels under two matched conditions (**30 cases total**):
- **Condition A (Without RAG)**: Question sent directly to Groq `openai/gpt-oss-20b` with no retrieved context.
- **Condition B (With RAG)**: Query embedded via `all-MiniLM-L6-v2`, Top-5 chunks retrieved via NumPy cosine similarity, formatted context sent to Groq `openai/gpt-oss-20b`.


---

## 15. With-RAG vs. Without-RAG Comparison & Evaluation Results (`groq` / `openai/gpt-oss-20b`)

| Metric | Without RAG (`n=15`) | With RAG (`n=15`) | Notes |
|---|---:|---:|---|
| Successful Runs / Errors | `15` / `0` | `15` / `0` | All `30` genuine Groq responses |
| Avg Retrieval Latency | `—` | `0.004s` | `1367 x 384` NumPy matrix |
| Avg Total Latency | `1.460s` | `1.634s` | Retrieval + generation |
| Expected Topic Coverage | `62.333%` | `68.667%` | Keyword recall across expected topics |
| Citation Formatting Rate | `—` | `60.0%` | `9/15` explicit inline citations |
| Auto Answer Relevance (`1–5`) | `3.422` | `3.600` | Automated embedding similarity |
| Auto Answer Correctness (`1–5`) | `3.299` | `3.427` | Automated topic + embedding formula |
| Auto Context Relevance (`1–5`) | `—` | `3.490` | Automated Top-5 context relevance |
| Auto Faithfulness (`1–5`) | `—` | `2.859` | Automated sentence-support metric |
| **Manual Rubric Relevance (`1–5`)** | `4.800` | `4.733` | Manual review of the 15 answer pairs |
| **Manual Rubric Correctness (`1–5`)** | `3.800` | **`4.133`** | **`+0.333` gain** with RAG |

*Automated scores* are deterministic formulas (see `evaluation/results/groq_comparison_report.md`, section 2) and are stored per question in the result CSVs. *Manual rubric scores* were assigned by reading each generated answer against the expected answer and the retrieved paper excerpts (Relevance: does it answer the question asked; Correctness: is it factually accurate).


### Key Qualitative Takeaways
- **Major RAG win (`Q11` — *Self-RAG*)**: Without RAG hallucinated a nonexistent hidden-state retrieval loop `(Rel=2, Corr=1)`. With RAG retrieved *Self-RAG* (pp. 9, 16–17) and explained adaptive `Retrieve` and `ISREL` reflection tokens `(Rel=5, Corr=4)`.
- **Chunking realism (`Q4`)**: With RAG replaced No-RAG's unrealistic `1,500–2,000`-word chunk recommendation with grounded `100–256` vs. `512`-token trade-offs and *Small2Big* `(Corr: 3 -> 5)`.
- **Retrieval miss & grounded refusal (`Q14` — *Sentence-BERT*)**: Dense cosine similarity matched parent *BERT* chunks instead of *Sentence-BERT*; RAG obeyed strict grounding and abstained cleanly `(Rel=2, Corr=1)` rather than fabricating facts.
- **Mixed outcomes**: `Q9` (survey future-work chunks omitted noise/context-length issues) and `Q15` (formula errors appeared in both modes) show that retrieval precision and mathematical verification still matter.

---

## 16. Known Limitations

1. **Google Gemini unverified operationally**: `gemini-3.8-flash` failed live tests with `ReadTimeout` and repeated `HTTP 503` high-demand errors; **Groq (`openai/gpt-oss-20b`) is the verified operational provider**.
2. **Groq free-tier TPM throttling**: `openai/gpt-oss-20b` enforces an `8,000 TPM` limit (`on_demand` tier); large Top-5 RAG evaluation prompts require `~38s` spacing between requests.
3. **Dense-only lexical overlap**: Without BM25 hybrid retrieval or cross-encoder re-ranking, parent-paper terms (e.g., *BERT* inside *Sentence-BERT* on `Q14`) can outrank the target paper.
4. **Citation consistency (`60.0%`) & math sign verification**: Models occasionally synthesize retrieved equations inaccurately (`Q15` sign error) or blend adjacent retrieved papers (`Q11` CRAG/Self-RAG labels).

---

## 17. Installation Instructions (Windows)

```bat
cd Paper2Build

:: 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

:: 2. Upgrade pip inside the new venv, then install CPU-only PyTorch
python -m pip install --upgrade pip
pip install "torch==2.14.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu

:: 3. Install project dependencies
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

> Use `--extra-index-url` (rather than `--index-url`) so PyPI build dependencies remain reachable alongside the CPU-only PyTorch wheel.

Verified on Windows 64-bit with **Python 3.10.11**.

---

## 18. Environment Variable Configuration

```bat
copy .env.example .env
```

Edit `.env` locally (never commit `.env` or expose keys):

```env
LLM_PROFILE=api
LLM_PROVIDER=groq

GROQ_API_KEY=your_groq_api_key_here
GROQ_API_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=openai/gpt-oss-20b

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_API_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
GEMINI_MODEL=gemini-3.8-flash
```

---

## 19. How to Run the Application

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

Then open `http://localhost:8501` in your browser, confirm **Groq (`openai/gpt-oss-20b`)** is selected, and ask a research question.

CLI quick test:
```bat
.venv\Scripts\python.exe rag_pipeline.py --question "What is Retrieval-Augmented Generation?"
```

Offline unit tests for the NumPy cosine similarity, Top-K retrieval, and context builder:
```bat
.venv\Scripts\python.exe retriever.py
```

---

## 20. How to Prepare the Knowledge Base (If Rebuilding From Scratch)

The repository already ships with `data/processed_chunks.json` and `storage/document_embeddings.npy`. To rebuild them from the 30 PDFs in `data/papers/`:

```bat
:: Rebuild chunks + 384-dim document embeddings
.venv\Scripts\python.exe rag_pipeline.py --prepare
```

---

## 21. How to Run Evaluation

```bat
:: Run 15-question Groq-only evaluation (38s delay avoids 8,000 TPM HTTP 429)
.venv\Scripts\python.exe evaluation.py --groq-phase5 --delay 38

:: Resume only failed rows if interrupted
.venv\Scripts\python.exe evaluation.py --groq-phase5 --resume-failed --delay 38
```

---

## 22. Project Directory Structure

```text
Paper2Build/
├── app.py                                # Streamlit web UI
├── config.py                             # Central settings & API provider defaults
├── document_loader.py                    # PyMuPDF PDF extraction
├── text_cleaner.py                       # Academic text normalization & cleaning
├── chunker.py                            # 450-word / 60-overlap sliding-window chunker
├── embeddings.py                         # Sentence-Transformers embedding manager
├── retriever.py                          # Manual NumPy cosine similarity & context builder
├── llm.py                                # Groq & Gemini OpenAI-compatible API client
├── rag_pipeline.py                       # End-to-end RAG orchestration
├── evaluation.py                         # 15-question evaluation runner & report generator
├── requirements.txt                      # Pinned Python dependencies
├── .env.example                          # Placeholder environment template (no real secrets)
├── .gitignore                            # Excludes .env, .venv, __pycache__, backups
├── README.md                             # Project documentation
├── data/
│   ├── DATASET_DOCUMENTATION.md          # Corpus structure & arXiv attribution
│   ├── metadata.csv                      # Metadata for all 30 papers
│   ├── verification_report.csv           # 30/30 PDF integrity verification log
│   ├── processed_chunks.json             # 1,367 extracted & cleaned text chunks
│   └── papers/                           # 30 academic PDFs (paper_01.pdf - paper_30.pdf)
├── storage/
│   ├── document_embeddings.npy           # Precomputed (1367, 384) float32 embeddings
│   └── document_embeddings.meta.json     # Embedding provenance metadata
└── evaluation/
    ├── evaluation_questions.json         # 15 curated questions across 5 AI topics
    └── results/
        ├── groq_no_rag_results.csv       # 15 Without-RAG Groq responses & metrics
        ├── groq_rag_results.csv          # 15 With-RAG Groq responses & metrics
        └── groq_comparison_report.md     # Side-by-side comparison report
```
