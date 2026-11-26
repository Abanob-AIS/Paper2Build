# Dataset Documentation — AI Research Assistant (AIE417)

## Overview

The knowledge base contains **30 real, peer-reviewed academic research papers** sourced from [arXiv](https://arxiv.org/) (`2013–2024`), focused on Retrieval-Augmented Generation, Large Language Models, Transformers, Embeddings, RLHF, and Generative AI.

## Topic Breakdown (`30` Papers)

| Topic | Count | Paper IDs |
|---|---:|---|
| Retrieval-Augmented Generation (RAG) | 12 | `paper_01` – `paper_12` |
| Large Language Models (LLMs) | 6 | `paper_13` – `paper_18` |
| Transformers Architecture | 4 | `paper_19` – `paper_22` |
| Embeddings and Semantic Search | 4 | `paper_23` – `paper_26` |
| RLHF and Alignment | 2 | `paper_27` – `paper_28` |
| Generative AI | 2 | `paper_29` – `paper_30` |

## Dataset & Storage Files

| File | Description | Verified State |
|---|---|---|
| `data/papers/paper_01.pdf` – `paper_30.pdf` | Raw academic PDFs downloaded from arXiv | `30` files (`54.03 MB`) |
| `data/metadata.csv` | Paper catalog (`paper_id`, `title`, `authors`, `year`, `topic`, `arxiv_id`, `pdf_path`) | `30` rows |
| `data/verification_report.csv` | Automated PDF integrity, title-match, and text-extraction verification log | `30/30` `VERIFIED` |
| `data/processed_chunks.json` | Cleaned sliding-window chunks (`450` words, `60`-word overlap) | `1,367` chunks (`4.12 MB`) |
| `storage/document_embeddings.npy` | Precomputed chunk vectors generated with `sentence-transformers/all-MiniLM-L6-v2` | Shape `(1367, 384)`, `float32`, `0` NaN/Inf/zero vectors (`2.0 MB`) |
| `storage/document_embeddings.meta.json` | Embedding provenance metadata (`num_chunks=1367`, `embedding_dim=384`, `model_name`) | Verified match |

## Preservation Notice

Original dataset files and embeddings were preserved unmodified throughout Phases 1–6. In this submission directory, `data/papers/`, `data/metadata.csv`, `data/verification_report.csv`, `data/processed_chunks.json`, `storage/document_embeddings.npy`, and `storage/document_embeddings.meta.json` are included so the application and evaluation artifacts are complete and immediately runnable after installing `.venv` dependencies and adding a `.env` file locally.
