"""
document_loader.py - PDF text extraction using PyMuPDF (Phase 2, Stage 1).

What this module does
---------------------
Reads every PDF file listed in ``data/metadata.csv``, extracts text page by
page using PyMuPDF (``fitz``), and associates each page's text with the
paper's metadata (paper_id, title, authors, year, topic).

Why it is needed
----------------
The RAG pipeline cannot work directly with PDF binary files.  This module
converts raw PDFs into structured Python dictionaries of text, one per page,
so the downstream cleaner and chunker can process them.

Input
-----
- PDF files in ``data/papers/``
- ``data/metadata.csv`` with columns: paper_id, title, authors, year, topic,
  local_filename (and others).

Output
------
A list of page dictionaries, each containing:
  paper_id, title, authors, year, topic, page_number, text

Connection to the next stage
-----------------------------
The output list is passed to ``text_cleaner.py`` for cleaning, then to
``chunker.py`` for splitting into chunks.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# PyMuPDF (prefer modern `pymupdf` import to avoid deprecation warning)
try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    try:
        import fitz  # PyMuPDF fallback for older versions
    except ImportError:
        print(
            "ERROR: PyMuPDF is not installed.  Run:  pip install pymupdf",
            file=sys.stderr,
        )
        raise

from config import METADATA_CSV, PAPERS_DIR

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------

def load_metadata(csv_path: Path | str = METADATA_CSV) -> pd.DataFrame:
    """
    Load the paper metadata CSV into a DataFrame.

    Returns a DataFrame with at least these columns:
        paper_id, title, authors, year, topic, local_filename

    Raises FileNotFoundError if the CSV is missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")

    # Validate required columns
    required = {"paper_id", "title", "authors", "year", "topic", "local_filename"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {missing}")

    logger.info("Loaded metadata for %d papers from %s", len(df), csv_path)
    return df


# ---------------------------------------------------------------------------
# Single-PDF extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(
    pdf_path: Path | str,
) -> list[dict[str, Any]]:
    """
    Extract text from a single PDF, page by page.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of dicts, one per page:
            { "page_number": int (1-based), "text": str }

    Pages that contain no extractable text are included with an empty string
    so that page numbering stays consistent.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[dict[str, Any]] = []

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        logger.error("Could not open PDF %s: %s", pdf_path.name, exc)
        return pages

    for page_idx in range(len(doc)):
        try:
            page = doc[page_idx]
            text = page.get_text("text")  # plain-text extraction
        except Exception as exc:
            logger.warning(
                "Error extracting page %d from %s: %s",
                page_idx + 1,
                pdf_path.name,
                exc,
            )
            text = ""

        pages.append({
            "page_number": page_idx + 1,  # 1-based for human readability
            "text": text or "",
        })

    doc.close()
    logger.debug(
        "Extracted %d pages from %s (total chars: %d)",
        len(pages),
        pdf_path.name,
        sum(len(p["text"]) for p in pages),
    )
    return pages


# ---------------------------------------------------------------------------
# Full dataset loading
# ---------------------------------------------------------------------------

def load_single_document(
    row: pd.Series,
    papers_dir: Path | str = PAPERS_DIR,
) -> list[dict[str, Any]]:
    """
    Load one paper's pages and merge with its metadata row.

    Returns a list of page dicts, each containing:
        paper_id, title, authors, year, topic, page_number, text
    """
    papers_dir = Path(papers_dir)
    filename = str(row["local_filename"])
    pdf_path = papers_dir / filename

    if not pdf_path.exists():
        logger.warning("PDF missing for %s: %s", row["paper_id"], pdf_path)
        return []

    raw_pages = extract_text_from_pdf(pdf_path)
    if not raw_pages:
        logger.warning("No pages extracted from %s", pdf_path.name)
        return []

    # Merge metadata into every page dict
    result: list[dict[str, Any]] = []
    for page in raw_pages:
        # Skip pages with no text at all (empty/image-only pages)
        if not page["text"].strip():
            continue

        result.append({
            "paper_id": str(row["paper_id"]),
            "title": str(row["title"]),
            "authors": str(row.get("authors", "")),
            "year": int(row["year"]) if pd.notna(row["year"]) else 0,
            "topic": str(row.get("topic", "")),
            "page_number": page["page_number"],
            "text": page["text"],
        })

    return result


def load_all_documents(
    csv_path: Path | str = METADATA_CSV,
    papers_dir: Path | str = PAPERS_DIR,
) -> list[dict[str, Any]]:
    """
    Load and extract text from every PDF listed in metadata.csv.

    Returns:
        A flat list of page dictionaries across all papers.
        Each dict has keys: paper_id, title, authors, year, topic,
        page_number, text.

    Skips papers whose PDFs are missing or unreadable, logging a warning
    for each.
    """
    metadata = load_metadata(csv_path)
    all_pages: list[dict[str, Any]] = []
    papers_loaded = 0
    papers_skipped = 0

    for _, row in metadata.iterrows():
        pages = load_single_document(row, papers_dir)
        if pages:
            all_pages.extend(pages)
            papers_loaded += 1
        else:
            papers_skipped += 1

    logger.info(
        "Document loading complete: %d papers loaded, %d skipped, %d total pages",
        papers_loaded,
        papers_skipped,
        len(all_pages),
    )

    if papers_loaded == 0:
        logger.error("No papers could be loaded! Check data/papers/ directory.")

    return all_pages


# ---------------------------------------------------------------------------
# Main: quick test / demonstration
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Document Loader - Loading all papers")
    print("=" * 60)

    pages = load_all_documents()

    if not pages:
        print("No pages extracted. Check that PDFs exist in data/papers/.")
        sys.exit(1)

    # Collect per-paper statistics
    paper_stats: dict[str, dict[str, Any]] = {}
    for p in pages:
        pid = p["paper_id"]
        if pid not in paper_stats:
            paper_stats[pid] = {
                "title": p["title"],
                "pages": 0,
                "chars": 0,
            }
        paper_stats[pid]["pages"] += 1
        paper_stats[pid]["chars"] += len(p["text"])

    print(f"\nTotal papers loaded: {len(paper_stats)}")
    print(f"Total pages with text: {len(pages)}")
    print(f"Total characters extracted: {sum(len(p['text']) for p in pages):,}")
    print(f"\nPer-paper breakdown:")
    print(f"{'Paper ID':<12} {'Pages':>6} {'Chars':>10}  Title")
    print("-" * 80)
    for pid, stats in sorted(paper_stats.items()):
        title = stats["title"][:45] + "..." if len(stats["title"]) > 45 else stats["title"]
        print(f"{pid:<12} {stats['pages']:>6} {stats['chars']:>10,}  {title}")

    # Show a sample page
    sample = pages[0]
    print(f"\n--- Sample page (paper={sample['paper_id']}, page={sample['page_number']}) ---")
    print(sample["text"][:500])
    print("...")
