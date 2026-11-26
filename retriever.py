"""
retriever.py - NumPy-based cosine similarity, Top-K retrieval, and context building (Phase 4).

This module implements semantic retrieval from scratch using pure NumPy:
- `cosine_similarity`: manual L2-norm + dot-product cosine similarity over all document vectors.
- `top_k_retrieval`: ranks chunks with `np.argsort`, takes Top-K, and filters below threshold.
- `Retriever`: stateful wrapper around chunks and embeddings with formatting and file loading.
- `build_context`: formats retrieved chunks as `[Source: "Paper Title", Page X]` within the
  active LLM profile's `max_context_tokens` budget.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    DEFAULT_TOP_K,
    EMBEDDINGS_PATH,
    MIN_SIMILARITY_THRESHOLD,
    PROCESSED_CHUNKS_PATH,
    get_llm_profile,
)


def cosine_similarity(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between a query vector and a matrix of document vectors."""
    query_embedding = np.asarray(query_embedding, dtype=np.float64)
    document_embeddings = np.asarray(document_embeddings, dtype=np.float64)

    if query_embedding.ndim == 2 and query_embedding.shape[0] == 1:
        query_embedding = query_embedding.squeeze(0)
    if query_embedding.ndim != 1:
        raise ValueError(
            f"query_embedding must be 1-D (or shape (1, D)), got shape {query_embedding.shape}"
        )

    if document_embeddings.size == 0:
        if (
            document_embeddings.ndim == 2
            and document_embeddings.shape[1] != query_embedding.shape[0]
        ):
            raise ValueError(
                f"Embedding dimension mismatch: query has {query_embedding.shape[0]}, "
                f"documents have {document_embeddings.shape[1]}"
            )
        return np.empty(0, dtype=np.float64)

    if document_embeddings.ndim == 1:
        document_embeddings = document_embeddings.reshape(1, -1)
    if document_embeddings.ndim != 2:
        raise ValueError(
            f"document_embeddings must be 2-D, got shape {document_embeddings.shape}"
        )
    if document_embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError(
            f"Embedding dimension mismatch: query has {query_embedding.shape[0]}, "
            f"documents have {document_embeddings.shape[1]}"
        )

    # Step 1: Calculate L2 norm of query vector
    query_norm = np.linalg.norm(query_embedding)
    # Step 2: Calculate L2 norm of each document vector
    document_norms = np.linalg.norm(document_embeddings, axis=1)
    # Step 3: Product of norms
    denominator = document_norms * query_norm
    # Step 4: Avoid division by zero
    denominator = np.maximum(denominator, 1e-10)
    # Step 5: Dot products
    dot_products = np.dot(document_embeddings, query_embedding)
    # Step 6: Cosine similarity
    similarities = dot_products / denominator
    return similarities


def _get_field(chunk: dict[str, Any], *keys: str, default: Any = "") -> Any:
    """Return the first non-None field value matching `keys`, or `default`."""
    for key in keys:
        if key in chunk and chunk[key] is not None:
            return chunk[key]
    return default


def _build_result_record(
    chunk: dict[str, Any],
    index: int,
    score: float,
) -> dict[str, Any]:
    """Normalize a retrieved chunk and its similarity score into the standard result dict."""
    return {
        "chunk_text": _get_field(chunk, "chunk_text", "text", "content", default=""),
        "paper_title": _get_field(chunk, "paper_title", "title", default=""),
        "paper_id": _get_field(chunk, "paper_id", default=""),
        "page_number": _get_field(chunk, "page_number", "page", default=0),
        "topic": _get_field(chunk, "topic", default=""),
        "similarity_score": float(score),
        "chunk_id": _get_field(chunk, "chunk_id", "id", default=int(index)),
    }


def top_k_retrieval(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray,
    chunks: list[dict[str, Any]],
    k: int = DEFAULT_TOP_K,
    min_similarity: float | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the Top-K most similar chunks above `MIN_SIMILARITY_THRESHOLD`.

    Args:
        query_embedding: 1-D query vector of shape (D,).
        document_embeddings: 2-D matrix of chunk vectors of shape (N, D).
        chunks: Sequence of N chunk metadata dictionaries.
        k: Maximum number of results to return (defaults to `config.DEFAULT_TOP_K`).
        min_similarity: Optional override for `config.MIN_SIMILARITY_THRESHOLD`.

    Returns:
        List of result dicts ordered by descending `similarity_score`.
    """
    embeddings_arr = np.asarray(document_embeddings)
    if embeddings_arr.ndim == 1 and len(chunks) == 1 and embeddings_arr.size > 0:
        embeddings_arr = embeddings_arr.reshape(1, -1)

    num_docs = 0 if embeddings_arr.size == 0 else embeddings_arr.shape[0]
    if len(chunks) != num_docs:
        raise ValueError(
            f"Mismatch between number of chunks ({len(chunks)}) and "
            f"document_embeddings rows ({num_docs})"
        )

    if k is None:
        k = DEFAULT_TOP_K
    if k <= 0 or num_docs == 0:
        return []

    threshold = MIN_SIMILARITY_THRESHOLD if min_similarity is None else min_similarity
    scores = cosine_similarity(query_embedding, embeddings_arr)

    # Sort all indices in descending similarity order, then keep top-K
    ranked_indices = np.argsort(scores)[::-1][:k]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score < threshold:
            continue
        results.append(_build_result_record(chunks[int(idx)], int(idx), score))

    return results


def load_chunks(path: Path | str = PROCESSED_CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load processed chunk dictionaries from a JSON file."""
    chunks_path = Path(path)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    with chunks_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if isinstance(data, dict) and "chunks" in data:
        data = data["chunks"]
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of chunks in {chunks_path}, got {type(data).__name__}")
    return data


def load_embeddings(path: Path | str = EMBEDDINGS_PATH) -> np.ndarray:
    """Load precomputed document embeddings from a `.npy` file."""
    embeddings_path = Path(path)
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    return np.load(embeddings_path)


class Retriever:
    """In-memory Top-K semantic retriever backed by NumPy cosine similarity."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
        min_similarity: float | None = None,
    ) -> None:
        self.chunks = list(chunks)
        embeddings_arr = np.asarray(embeddings)
        if embeddings_arr.ndim == 1 and len(self.chunks) == 1 and embeddings_arr.size > 0:
            embeddings_arr = embeddings_arr.reshape(1, -1)

        num_docs = 0 if embeddings_arr.size == 0 else embeddings_arr.shape[0]
        if len(self.chunks) != num_docs:
            raise ValueError(
                f"Mismatch between chunks ({len(self.chunks)}) and "
                f"embeddings rows ({num_docs})"
            )

        self.embeddings = embeddings_arr
        self.min_similarity = min_similarity

    @classmethod
    def from_files(
        cls,
        chunks_path: Path | str = PROCESSED_CHUNKS_PATH,
        embeddings_path: Path | str = EMBEDDINGS_PATH,
        min_similarity: float | None = None,
    ) -> Retriever:
        """Instantiate a Retriever from the project's saved chunks and embeddings."""
        return cls(
            chunks=load_chunks(chunks_path),
            embeddings=load_embeddings(embeddings_path),
            min_similarity=min_similarity,
        )

    def retrieve(
        self,
        query_embedding: np.ndarray,
        k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the Top-K matching chunks for `query_embedding`."""
        top_k = DEFAULT_TOP_K if k is None else k
        return top_k_retrieval(
            query_embedding=query_embedding,
            document_embeddings=self.embeddings,
            chunks=self.chunks,
            k=top_k,
            min_similarity=self.min_similarity,
        )

    def format_results(self, results: list[dict[str, Any]]) -> str:
        """Format retrieval results into a readable summary string."""
        if not results:
            return "No relevant chunks found above the similarity threshold."

        lines: list[str] = []
        for rank, item in enumerate(results, start=1):
            title = item.get("paper_title") or "Unknown"
            paper_id = item.get("paper_id") or "N/A"
            page = item.get("page_number", "?")
            topic = item.get("topic") or "N/A"
            chunk_id = item.get("chunk_id", "N/A")
            score = item.get("similarity_score", 0.0)
            text = str(item.get("chunk_text", "")).strip()

            lines.append(
                f"[{rank}] Score: {score:.4f} | "
                f'Paper: "{title}" ({paper_id}, Page {page}) | '
                f"Topic: {topic} | Chunk: {chunk_id}\n{text}"
            )
        return "\n\n".join(lines)


def _estimate_tokens(text: str) -> int:
    """Conservative token count estimate without requiring a model tokenizer."""
    if not text:
        return 0
    word_estimate = math.ceil(len(text.split()) * 1.3)
    char_estimate = math.ceil(len(text) / 4)
    return max(word_estimate, char_estimate)


def _truncate_text_to_tokens(header: str, chunk_text: str, max_tokens: int) -> str:
    """Truncate `chunk_text` so `f'{header}\\n{truncated}'` stays within `max_tokens`."""
    if _estimate_tokens(header) >= max_tokens:
        return ""

    words = chunk_text.split()
    if not words:
        return header

    low, high = 0, len(words)
    best = 0
    while low <= high:
        mid = (low + high) // 2
        if mid == 0:
            candidate = header
        else:
            suffix = "..." if mid < len(words) else ""
            candidate = f"{header}\n{' '.join(words[:mid])}{suffix}"

        if _estimate_tokens(candidate) <= max_tokens:
            best = mid
            low = mid + 1
        else:
            high = mid - 1

    if best > 0:
        suffix = "..." if best < len(words) else ""
        return f"{header}\n{' '.join(words[:best])}{suffix}"

    # Single massive token with no spaces: fall back to character slicing.
    low_c, high_c = 0, len(chunk_text)
    best_c = 0
    while low_c <= high_c:
        mid_c = (low_c + high_c) // 2
        candidate = header if mid_c == 0 else f"{header}\n{chunk_text[:mid_c]}..."
        if _estimate_tokens(candidate) <= max_tokens:
            best_c = mid_c
            low_c = mid_c + 1
        else:
            high_c = mid_c - 1

    if best_c == 0:
        return ""
    return f"{header}\n{chunk_text[:best_c]}..."


def build_context(
    results: list[dict[str, Any]],
    max_context_tokens: int | None = None,
) -> str:
    """
    Build a structured context string for the LLM from retrieval results.

    Each included chunk is formatted as:
        [Source: "Paper Title", Page X]
        <chunk_text>

    Respects `max_context_tokens` from the active config profile when not explicitly given.
    """
    if not results:
        return ""

    budget = (
        get_llm_profile().max_context_tokens
        if max_context_tokens is None
        else max_context_tokens
    )
    if budget <= 0:
        return ""

    context_blocks: list[str] = []
    for item in results:
        title = str(item.get("paper_title") or "Unknown")
        page = item.get("page_number")
        page_label = "?" if page is None or page == "" else page
        chunk_text = str(item.get("chunk_text", "")).strip()

        header = f'[Source: "{title}", Page {page_label}]'
        block = f"{header}\n{chunk_text}" if chunk_text else header

        candidate = "\n\n".join([*context_blocks, block])
        if _estimate_tokens(candidate) <= budget:
            context_blocks.append(block)
        else:
            if not context_blocks:
                truncated = _truncate_text_to_tokens(header, chunk_text, budget)
                if truncated:
                    context_blocks.append(truncated)
            break

    return "\n\n".join(context_blocks)


if __name__ == "__main__":
    all_passed = True

    def _report(name: str, condition: bool, detail: str = "") -> None:
        global all_passed
        status = "PASS" if condition else "FAIL"
        if not condition:
            all_passed = False
        suffix = f" ({detail})" if detail else ""
        print(f"[{status}] {name}{suffix}")

    print("=== Testing cosine_similarity ===")
    q = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    identical = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=np.float64)
    orthogonal = np.array([[0.0, 3.0, -2.0]], dtype=np.float64)  # 1*0 + 2*3 + 3*(-2) = 0
    opposite = np.array([[-1.0, -2.0, -3.0]], dtype=np.float64)
    zero_doc = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)

    sim_identical = cosine_similarity(q, identical)
    _report(
        "Identical / scaled vectors -> ~1.0",
        bool(np.allclose(sim_identical, [1.0, 1.0], atol=1e-6)),
        f"got {sim_identical.tolist()}",
    )

    sim_orthogonal = cosine_similarity(q, orthogonal)
    _report(
        "Orthogonal vector -> ~0.0",
        bool(np.allclose(sim_orthogonal, [0.0], atol=1e-6)),
        f"got {sim_orthogonal.tolist()}",
    )

    sim_opposite = cosine_similarity(q, opposite)
    _report(
        "Opposite vector -> ~-1.0",
        bool(np.allclose(sim_opposite, [-1.0], atol=1e-6)),
        f"got {sim_opposite.tolist()}",
    )

    sim_zero_doc = cosine_similarity(q, zero_doc)
    sim_zero_query = cosine_similarity(np.zeros(3), identical)
    sim_both_zero = cosine_similarity(np.zeros(3), zero_doc)
    zero_ok = (
        bool(np.allclose(sim_zero_doc, [0.0], atol=1e-6))
        and bool(np.allclose(sim_zero_query, [0.0, 0.0], atol=1e-6))
        and bool(np.allclose(sim_both_zero, [0.0], atol=1e-6))
        and bool(np.all(np.isfinite(sim_zero_doc)))
        and bool(np.all(np.isfinite(sim_zero_query)))
    )
    _report(
        "Zero vector handling (query=0, doc=0, both=0)",
        zero_ok,
        f"doc0={sim_zero_doc.tolist()}, q0={sim_zero_query.tolist()}, both0={sim_both_zero.tolist()}",
    )

    print("\n=== Testing top_k_retrieval, Retriever, and build_context ===")
    sample_chunks = [
        {
            "chunk_id": "p1_c0",
            "paper_id": "paper_01",
            "paper_title": "Retrieval-Augmented Generation",
            "page_number": 1,
            "topic": "RAG",
            "chunk_text": "RAG combines dense retrieval with sequence-to-sequence generation.",
        },
        {
            "chunk_id": "p2_c0",
            "paper_id": "paper_19",
            "paper_title": "Attention Is All You Need",
            "page_number": 3,
            "topic": "Transformers",
            "chunk_text": "Scaled dot-product attention maps queries and key-value pairs.",
        },
        {
            "chunk_id": "p3_c0",
            "paper_id": "paper_02",
            "paper_title": "Dense Passage Retrieval",
            "page_number": 2,
            "topic": "RAG",
            "chunk_text": "DPR uses dual BERT encoders trained with in-batch negatives.",
        },
        {
            "chunk_id": "p4_c0",
            "paper_id": "paper_30",
            "paper_title": "Generative Adversarial Networks",
            "page_number": 1,
            "topic": "Generative AI",
            "chunk_text": "A generator and discriminator play a minimax two-player game.",
        },
    ]
    sample_embeddings = np.array(
        [
            [1.0, 0.0, 0.0],   # exact match with query [1, 0, 0] -> 1.0
            [0.8, 0.6, 0.0],   # cosine 0.8
            [0.1, 0.99, 0.0],  # cosine ~0.1005 (< 0.25 threshold)
            [-1.0, 0.0, 0.0],  # cosine -1.0 (< 0.25 threshold)
        ],
        dtype=np.float64,
    )
    sample_query = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    retriever = Retriever(sample_chunks, sample_embeddings)
    retrieved = retriever.retrieve(sample_query, k=3)
    expected_keys = {
        "chunk_text",
        "paper_title",
        "paper_id",
        "page_number",
        "topic",
        "similarity_score",
        "chunk_id",
    }
    retrieval_ok = (
        len(retrieved) == 2
        and retrieved[0]["chunk_id"] == "p1_c0"
        and retrieved[1]["chunk_id"] == "p2_c0"
        and all(set(r.keys()) == expected_keys for r in retrieved)
        and all(r["similarity_score"] >= MIN_SIMILARITY_THRESHOLD for r in retrieved)
    )
    _report(
        "Retriever Top-K ranking & MIN_SIMILARITY_THRESHOLD filter",
        retrieval_ok,
        f"returned {len(retrieved)} chunks: {[r['chunk_id'] for r in retrieved]}",
    )

    formatted = retriever.format_results(retrieved)
    _report(
        "Retriever.format_results produces non-empty formatted text",
        "[1]" in formatted and "Retrieval-Augmented Generation" in formatted,
    )

    ctx = build_context(retrieved)
    ctx_ok = (
        '[Source: "Retrieval-Augmented Generation", Page 1]' in ctx
        and '[Source: "Attention Is All You Need", Page 3]' in ctx
        and "RAG combines dense retrieval" in ctx
    )
    _report("build_context source header format", ctx_ok)

    tight_ctx = build_context(retrieved, max_context_tokens=25)
    tight_ok = (
        bool(tight_ctx)
        and _estimate_tokens(tight_ctx) <= 25
        and "Attention Is All You Need" not in tight_ctx
    )
    _report(
        "build_context respects max_context_tokens budget",
        tight_ok,
        f"tokens={_estimate_tokens(tight_ctx)} <= 25",
    )

    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'}")
    sys.exit(0 if all_passed else 1)
