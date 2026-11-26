"""
chunker.py - Text chunking with configurable sliding window (Phase 2, Stage 3).

What this module does
---------------------
Splits cleaned document pages into overlapping text chunks of a controlled
size, while preserving the metadata (paper_id, title, page_number, topic)
that links each chunk back to its source paper.

Why chunking is needed for RAG
------------------------------
Large Language Models have a limited context window and cannot efficiently
process entire research papers for every question.  By splitting documents
into smaller, semantically coherent chunks, the retrieval system can find
the *specific* paragraphs that are most relevant to a user's question,
rather than sending an entire paper to the model.

The chunk size affects the trade-off between:
- **Too small**: chunks lack enough context to be useful
- **Too large**: chunks dilute relevant information with unrelated text
- **Overlap**: ensures that sentences at chunk boundaries are not lost

Input
-----
Page-level document dicts from ``document_loader.py`` (after cleaning by
``text_cleaner.py``).

Output
------
A list of chunk dictionaries saved to ``data/processed_chunks.json``.
Each chunk has: chunk_id, text, paper_id, paper_title, page_number, topic,
word_count.

Connection to the next stage
-----------------------------
The chunks are passed to ``embeddings.py`` to be converted into numerical
vectors for similarity search.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from config import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    PROCESSED_CHUNKS_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Core chunking logic
# ---------------------------------------------------------------------------

def chunk_document(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[dict[str, Any]]:
    """
    Split a single document's pages into overlapping text chunks.

    Algorithm (sliding window):
    1. Concatenate all page texts into one word list, tracking which page
       each word came from.
    2. Slide a window of ``chunk_size`` words across the list, advancing
       by ``chunk_size - overlap`` words each step.
    3. Each window becomes a chunk, tagged with the page range it spans.

    Args:
        pages: List of page dicts from one paper.  Each must have at least:
               paper_id, title (or paper_title), topic, page_number, text.
        chunk_size: Target number of words per chunk (default from config).
        overlap: Number of overlapping words between consecutive chunks.

    Returns:
        List of chunk dicts with keys:
            chunk_id, text, paper_id, paper_title, page_number, topic,
            word_count
    """
    if not pages:
        return []

    # Validate parameters
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )

    # Extract metadata from the first page (same for all pages of one paper)
    paper_id = str(pages[0].get("paper_id", "unknown"))
    paper_title = str(pages[0].get("title", pages[0].get("paper_title", "")))
    topic = str(pages[0].get("topic", ""))

    # Build a word list with page-number tracking
    # Each entry is (word, page_number)
    word_page_pairs: list[tuple[str, int]] = []
    for page in pages:
        text = str(page.get("text", ""))
        page_num = int(page.get("page_number", 0))
        words = text.split()
        for word in words:
            word_page_pairs.append((word, page_num))

    if not word_page_pairs:
        return []

    # Sliding window chunking
    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap  # How far the window advances each iteration
    total_words = len(word_page_pairs)
    chunk_index = 0

    start = 0
    while start < total_words:
        end = min(start + chunk_size, total_words)
        window = word_page_pairs[start:end]

        # Extract words and page numbers for this window
        chunk_words = [w for w, _ in window]
        chunk_pages = [p for _, p in window]

        # Determine the page range this chunk covers
        min_page = min(chunk_pages)
        max_page = max(chunk_pages)
        page_label = str(min_page) if min_page == max_page else f"{min_page}-{max_page}"

        chunk_text = " ".join(chunk_words)

        chunks.append({
            "chunk_id": f"{paper_id}_chunk_{chunk_index:04d}",
            "text": chunk_text,
            "paper_id": paper_id,
            "paper_title": paper_title,
            "page_number": page_label,
            "topic": topic,
            "word_count": len(chunk_words),
        })

        chunk_index += 1
        start += step

        # If the last window was smaller than chunk_size, we're done
        if end == total_words:
            break

    return chunks


# ---------------------------------------------------------------------------
# Multi-document chunking
# ---------------------------------------------------------------------------

def chunk_all_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[dict[str, Any]]:
    """
    Chunk all documents (pages) into a flat list of chunks.

    Groups page dicts by paper_id, chunks each paper independently, then
    concatenates all results.

    Args:
        documents: Flat list of page dicts (output of load_all_documents).
        chunk_size: Words per chunk.
        overlap: Overlapping words between consecutive chunks.

    Returns:
        Flat list of chunk dicts across all papers.
    """
    # Group pages by paper_id
    papers: dict[str, list[dict[str, Any]]] = {}
    for page in documents:
        pid = str(page.get("paper_id", "unknown"))
        papers.setdefault(pid, []).append(page)

    # Sort pages within each paper by page_number
    for pid in papers:
        papers[pid].sort(key=lambda p: int(p.get("page_number", 0)))

    all_chunks: list[dict[str, Any]] = []
    for pid in sorted(papers.keys()):
        paper_chunks = chunk_document(papers[pid], chunk_size, overlap)
        all_chunks.extend(paper_chunks)
        logger.info(
            "Chunked %s: %d pages -> %d chunks",
            pid,
            len(papers[pid]),
            len(paper_chunks),
        )

    logger.info(
        "Total chunking result: %d papers -> %d chunks",
        len(papers),
        len(all_chunks),
    )
    return all_chunks


# ---------------------------------------------------------------------------
# Persistence (save / load)
# ---------------------------------------------------------------------------

def save_chunks(
    chunks: list[dict[str, Any]],
    path: Path | str = PROCESSED_CHUNKS_PATH,
) -> Path:
    """
    Save chunks to a JSON file.

    Args:
        chunks: List of chunk dictionaries.
        path: Output file path.

    Returns:
        The Path where chunks were saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as fh:
        json.dump(chunks, fh, indent=2, ensure_ascii=False)

    logger.info("Saved %d chunks to %s", len(chunks), path)
    return path


def load_chunks(
    path: Path | str = PROCESSED_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """
    Load chunks from a JSON file.

    Returns:
        List of chunk dictionaries.

    Raises:
        FileNotFoundError if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    # Handle both list format and {"chunks": [...]} format
    if isinstance(data, dict) and "chunks" in data:
        data = data["chunks"]
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of chunks, got {type(data).__name__}")

    logger.info("Loaded %d chunks from %s", len(data), path)
    return data


# ---------------------------------------------------------------------------
# Full pipeline: load -> clean -> chunk -> save
# ---------------------------------------------------------------------------

def process_and_save(
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
    output_path: Path | str = PROCESSED_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """
    Run the full document processing pipeline and save results.

    Steps:
    1. Load all documents from PDFs (document_loader)
    2. Clean each page's text (text_cleaner)
    3. Chunk all documents (chunker)
    4. Save chunks to JSON

    Returns:
        The list of chunk dictionaries.
    """
    from document_loader import load_all_documents
    from text_cleaner import clean_page_text

    ensure_directories()

    # Step 1: Load all documents
    print("Step 1/3: Loading PDF documents...")
    documents = load_all_documents()
    if not documents:
        logger.error("No documents loaded. Cannot proceed with chunking.")
        return []

    # Step 2: Clean each page's text
    print("Step 2/3: Cleaning extracted text...")
    cleaned_docs: list[dict[str, Any]] = []
    for doc in documents:
        cleaned_text = clean_page_text(doc["text"], doc.get("page_number", 0))
        if cleaned_text.strip():  # Only keep pages with content after cleaning
            doc_copy = dict(doc)
            doc_copy["text"] = cleaned_text
            cleaned_docs.append(doc_copy)

    logger.info(
        "Cleaning: %d pages -> %d pages with content",
        len(documents),
        len(cleaned_docs),
    )

    # Step 3: Chunk all documents
    print("Step 3/3: Chunking documents...")
    chunks = chunk_all_documents(cleaned_docs, chunk_size, overlap)

    # Step 4: Save
    save_chunks(chunks, output_path)
    print(f"\nDone! {len(chunks)} chunks saved to {output_path}")

    return chunks


# ---------------------------------------------------------------------------
# Main: run pipeline and show statistics
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Chunker - Processing all documents")
    print(f"  Chunk size : {CHUNK_SIZE_WORDS} words")
    print(f"  Overlap    : {CHUNK_OVERLAP_WORDS} words")
    print("=" * 60)

    chunks = process_and_save()

    if not chunks:
        print("No chunks produced. Check that PDFs exist in data/papers/.")
        sys.exit(1)

    # Print statistics
    word_counts = [c["word_count"] for c in chunks]
    papers = set(c["paper_id"] for c in chunks)
    topics = {}
    for c in chunks:
        t = c.get("topic", "Unknown")
        topics[t] = topics.get(t, 0) + 1

    print(f"\n--- Chunking Statistics ---")
    print(f"  Total chunks  : {len(chunks)}")
    print(f"  Total papers  : {len(papers)}")
    print(f"  Avg words     : {sum(word_counts) / len(word_counts):.0f}")
    print(f"  Min words     : {min(word_counts)}")
    print(f"  Max words     : {max(word_counts)}")
    print(f"\n  Chunks by topic:")
    for topic, count in sorted(topics.items()):
        print(f"    {topic}: {count}")

    # Show a sample chunk
    print(f"\n--- Sample chunk ---")
    sample = chunks[0]
    print(f"  ID     : {sample['chunk_id']}")
    print(f"  Paper  : {sample['paper_title']}")
    print(f"  Page   : {sample['page_number']}")
    print(f"  Topic  : {sample['topic']}")
    print(f"  Words  : {sample['word_count']}")
    print(f"  Text   : {sample['text'][:300]}...")
