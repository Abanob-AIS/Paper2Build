"""
text_cleaner.py - Text cleaning for extracted PDF content (Phase 2, Stage 2).

What this module does
---------------------
Takes raw text extracted from academic PDFs and removes noise while carefully
preserving the scientific content, terminology, equations, and citations.

Why it is needed
----------------
PDF extraction often introduces artifacts: extra whitespace, repeated
headers/footers, page numbers embedded in the text, ligature characters,
and broken hyphenation across line breaks.  Cleaning improves the quality of
downstream chunking and embedding generation.

Input
-----
Raw text strings from ``document_loader.py``.

Output
------
Cleaned text strings ready for ``chunker.py``.

Important design decision
--------------------------
We do NOT aggressively strip content.  Academic papers contain formulas,
abbreviations, and technical terms that look "odd" to a generic cleaner.
Every cleaning rule is intentionally conservative to avoid destroying
meaningful research content.
"""

from __future__ import annotations

import re
import unicodedata


# ---------------------------------------------------------------------------
# Unicode normalization
# ---------------------------------------------------------------------------

def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode to NFC form and replace common problematic characters.

    - NFC normalization merges combining characters into precomposed forms.
    - Replaces typographic quotes, dashes, and ligatures with ASCII equivalents
      so the text is more uniform for embedding models.
    """
    # Normalize to NFC (Canonical Decomposition followed by Canonical Composition)
    text = unicodedata.normalize("NFC", text)

    # Replace common typographic characters with simpler equivalents
    replacements = {
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2013": "-",   # en dash
        "\u2014": "--",  # em dash
        "\u2026": "...", # ellipsis
        "\ufb01": "fi",  # fi ligature
        "\ufb02": "fl",  # fl ligature
        "\ufb00": "ff",  # ff ligature
        "\ufb03": "ffi", # ffi ligature
        "\ufb04": "ffl", # ffl ligature
        "\u00a0": " ",   # non-breaking space -> normal space
        "\u200b": "",    # zero-width space -> remove
        "\u200c": "",    # zero-width non-joiner
        "\u200d": "",    # zero-width joiner
        "\ufeff": "",    # byte order mark
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


# ---------------------------------------------------------------------------
# Whitespace and line cleaning
# ---------------------------------------------------------------------------

def clean_whitespace(text: str) -> str:
    """
    Normalize whitespace without destroying paragraph structure.

    - Collapses multiple spaces/tabs on a single line into one space.
    - Removes trailing whitespace from each line.
    - Collapses runs of 3+ blank lines into 2 blank lines.
    - Strips leading/trailing whitespace from the whole text.
    """
    # Collapse horizontal whitespace (spaces + tabs) and trim line edges
    lines = text.split("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]
    text = "\n".join(lines)

    # Collapse 3+ consecutive newlines into 2 (preserving paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# PDF artifact removal
# ---------------------------------------------------------------------------

def remove_page_numbers(text: str) -> str:
    """
    Remove standalone page numbers that appear as isolated lines.

    Matches lines that contain only a number (possibly with surrounding
    whitespace or simple decorations like dashes).
    Does NOT remove numbers that are part of running text or section headings.
    """
    # Lines that are just a number, optionally with dashes: "- 5 -", "12", etc.
    text = re.sub(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$", "", text, flags=re.MULTILINE)
    return text


def remove_header_footer_patterns(text: str) -> str:
    """
    Remove common header/footer artifacts from academic PDFs.

    Targets:
    - arXiv identifiers appearing as headers
    - "Published in..." or "Proceedings of..." single-line footers
    - "Under review" / "Preprint" notices on their own line
    """
    # arXiv ID lines (e.g., "arXiv:2005.11401v3  [cs.CL]  12 Apr 2021")
    text = re.sub(
        r"^\s*arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[.*?\].*$",
        "",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    # Repeated short lines that look like running headers
    # (single line, mostly uppercase or title case, < 80 chars, appears alone)
    # We only target very specific patterns to avoid removing real content
    text = re.sub(
        r"^\s*(Preprint\.?|PREPRINT|Under review\.?|UNDER REVIEW)\s*$",
        "",
        text,
        flags=re.MULTILINE,
    )

    return text


def fix_hyphenation(text: str) -> str:
    """
    Rejoin words broken by end-of-line hyphenation.

    When a PDF extractor breaks a word across lines, it typically produces
    something like "implemen-\\ntation".  This function rejoins them.

    Only applies to lowercase letter sequences to avoid breaking intentional
    hyphens in technical terms like "pre-training" or "self-attention".
    """
    # Pattern: lowercase letter, hyphen, optional trailing spaces, newline,
    # optional leading spaces, lowercase letter (handles CRLF & indented PDF lines)
    text = re.sub(r"([a-z])-[ \t]*\r?\n[ \t]*([a-z])", r"\1\2", text)
    return text


# ---------------------------------------------------------------------------
# Main cleaning functions
# ---------------------------------------------------------------------------

def clean_page_text(text: str, page_num: int = 0) -> str:
    """
    Clean text extracted from a single PDF page.

    Args:
        text: Raw text from one page of a PDF.
        page_num: The 1-based page number (used for context-aware cleaning).

    Returns:
        Cleaned text string.

    The page_num parameter allows for page-specific cleaning logic.
    For example, the first page often has different formatting (title,
    abstract) than body pages.
    """
    if not text or not text.strip():
        return ""

    # Step 1: Unicode normalization
    text = normalize_unicode(text)

    # Step 2: Fix end-of-line hyphenation before other processing
    text = fix_hyphenation(text)

    # Step 3: Remove standalone page numbers
    text = remove_page_numbers(text)

    # Step 4: Remove common header/footer artifacts
    text = remove_header_footer_patterns(text)

    # Step 5: Clean whitespace
    text = clean_whitespace(text)

    return text


def clean_text(text: str) -> str:
    """
    Clean a text string (can span multiple pages or be a chunk).

    This is the general-purpose cleaning function. For page-level cleaning
    with page-number awareness, use ``clean_page_text`` instead.

    Args:
        text: Raw or partially cleaned text.

    Returns:
        Cleaned text string with normalized whitespace and Unicode.
    """
    if not text or not text.strip():
        return ""

    text = normalize_unicode(text)
    text = fix_hyphenation(text)
    text = remove_page_numbers(text)
    text = remove_header_footer_patterns(text)
    text = clean_whitespace(text)

    return text


# ---------------------------------------------------------------------------
# Main: demonstrate cleaning on sample text
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_raw = """
    arXiv:2005.11401v3  [cs.CL]  12 Apr 2021

    Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

    Patrick Lewis   et al.

    - 1 -

    Abstract

    Large    pre-trained   language    models   have been
    shown to store factual knowl-
    edge in their parameters, and achieve state-of-the-art results when \ufb01ne-
    tuned on downstream NLP tasks.

    However, their ability to access and precisely manipulate knowl-
    edge is still limited.

    Preprint.

    We explore a general-purpose \ufb01ne-tuning
    recipe for retrieval-augmented generation (RAG) \u2014 models which combine
    pre-trained parametric and non-parametric memories.

    - 2 -
    """

    print("=" * 60)
    print("Text Cleaner - Demonstration")
    print("=" * 60)

    print("\n--- RAW TEXT ---")
    print(sample_raw)

    cleaned = clean_text(sample_raw)
    print("\n--- CLEANED TEXT ---")
    print(cleaned)

    print("\n--- Changes applied ---")
    print(f"  Original length : {len(sample_raw)} chars")
    print(f"  Cleaned length  : {len(cleaned)} chars")
    print(f"  Reduction       : {len(sample_raw) - len(cleaned)} chars removed")
    print(f"  arXiv header    : {'removed' if 'arXiv:' not in cleaned else 'kept'}")
    print(f"  Page numbers    : {'removed' if '- 1 -' not in cleaned else 'kept'}")
    print(f"  Ligatures (fi)  : {'fixed' if chr(0xfb01) not in cleaned and 'fine-tuning' in cleaned else 'still present'}")
    print(f"  Hyphenation     : {'fixed' if 'knowl-' not in cleaned else 'still broken'}")
    print(f"  Preprint notice : {'removed' if 'Preprint.' not in cleaned else 'kept'}")
