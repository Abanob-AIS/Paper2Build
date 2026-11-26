"""
embeddings.py - Text embedding generation and management (Phase 3, Stage 4).

What this module does
---------------------
Converts text chunks into numerical vectors (embeddings) using the
``sentence-transformers/all-MiniLM-L6-v2`` pretrained model.  These vectors
capture the **semantic meaning** of the text: chunks about similar topics
will have vectors that point in similar directions in a 384-dimensional
space.

Why embeddings are needed
-------------------------
Computers cannot directly compare the "meaning" of two text passages.
Embeddings map text into a numerical vector space where **semantic
similarity** corresponds to **geometric proximity**.  Two texts about
"retrieval-augmented generation" will have nearby vectors even if they use
different words, while a text about "image classification" will be far away.

The model ``all-MiniLM-L6-v2`` produces 384-dimensional vectors.  Each
dimension captures some aspect of meaning learned during training on over
1 billion sentence pairs.  The *same model* must be used for both documents
and queries so they share the same vector space.

Input
-----
List of text chunks from ``chunker.py`` (or any list of strings).

Output
------
A NumPy array of shape ``(num_chunks, 384)`` saved to
``storage/document_embeddings.npy``.

Connection to the next stage
-----------------------------
The embedding array is loaded by ``retriever.py`` to calculate cosine
similarity between a query embedding and all document embeddings.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
    EXPECTED_EMBEDDING_DIM,
    PROCESSED_CHUNKS_PATH,
    STORAGE_DIR,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class EmbeddingManager:
    """
    Manages embedding generation and persistence using sentence-transformers.

    The manager wraps a SentenceTransformer model and provides methods to:
    - Embed lists of texts in batches
    - Embed a single query
    - Save / load embeddings from disk
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Load the sentence-transformers model.

        Args:
            model_name: HuggingFace model identifier.  Defaults to the value
                        in config.EMBEDDING_MODEL_NAME (all-MiniLM-L6-v2).

        Raises:
            ImportError: If sentence-transformers is not installed.
            RuntimeError: If the model's dimension does not match the expected 384.
        """
        self.model_name = model_name or EMBEDDING_MODEL_NAME

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print(
                "ERROR: sentence-transformers is not installed.\n"
                "Run:  pip install sentence-transformers",
                file=sys.stderr,
            )
            raise

        print(f"Loading embedding model: {self.model_name} ...")
        self.model = SentenceTransformer(self.model_name)

        # Verify embedding dimension
        test_embedding = self.model.encode(["test"], show_progress_bar=False)
        self.embedding_dim = test_embedding.shape[1]

        if self.embedding_dim != EXPECTED_EMBEDDING_DIM:
            raise RuntimeError(
                f"Embedding dimension mismatch: model produces {self.embedding_dim}, "
                f"but config expects {EXPECTED_EMBEDDING_DIM}"
            )

        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")

    # -------------------------------------------------------------------
    # Embedding generation
    # -------------------------------------------------------------------

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """
        Convert a list of text strings into embeddings.

        Args:
            texts: List of N text strings.
            batch_size: Number of texts to process at once (default from config).

        Returns:
            NumPy array of shape (N, 384).
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        bs = batch_size or EMBEDDING_BATCH_SIZE

        print(f"Generating embeddings for {len(texts)} texts (batch_size={bs})...")
        start = time.time()

        embeddings = self.model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False,  # We normalize in cosine_similarity
        )

        elapsed = max(time.time() - start, 1e-6)
        print(
            f"Embedding generation complete: {embeddings.shape} in {elapsed:.1f}s "
            f"({len(texts) / elapsed:.0f} texts/sec)"
        )

        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Convert a single query string into an embedding vector.

        Args:
            query: The user's question.

        Returns:
            1-D NumPy array of shape (384,).
        """
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")

        embedding = self.model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embedding[0], dtype=np.float32)

    def generate_document_embeddings(
        self,
        chunks: list[dict[str, Any]],
        text_key: str = "text",
    ) -> np.ndarray:
        """
        Generate embeddings for all document chunks.

        Args:
            chunks: List of chunk dictionaries (each must have a text_key field).
            text_key: The dictionary key containing the text to embed.

        Returns:
            NumPy array of shape (num_chunks, 384).
        """
        texts = [str(chunk.get(text_key, "")) for chunk in chunks]

        empty_count = sum(1 for t in texts if not t.strip())
        if empty_count:
            logger.warning(
                "%d chunks have empty text and will produce zero vectors.",
                empty_count,
            )

        return self.embed_texts(texts)

    # -------------------------------------------------------------------
    # Persistence
    # -------------------------------------------------------------------

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        path: Path | str | None = None,
    ) -> Path:
        """
        Save embeddings to a .npy file with a metadata sidecar.

        The sidecar JSON file (same name + .meta.json) records:
        - num_chunks, embedding_dim, model_name, timestamp

        Args:
            embeddings: Array to save.
            path: File path (default: config.EMBEDDINGS_PATH).

        Returns:
            The Path where embeddings were saved.
        """
        ensure_directories()
        save_path = Path(path or EMBEDDINGS_PATH)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(save_path, embeddings)

        # Save metadata sidecar
        meta_path = save_path.with_suffix(".meta.json")
        meta = {
            "num_chunks": int(embeddings.shape[0]),
            "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim > 1 else 0,
            "model_name": self.model_name,
            "dtype": str(embeddings.dtype),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        print(f"Saved embeddings ({embeddings.shape}) to {save_path}")
        print(f"Saved metadata to {meta_path}")
        return save_path

    @staticmethod
    def load_embeddings(path: Path | str | None = None) -> np.ndarray | None:
        """
        Load embeddings from a .npy file.

        Returns None if the file does not exist (so callers can fall back
        to generating new embeddings).
        """
        load_path = Path(path or EMBEDDINGS_PATH)
        if not load_path.exists():
            logger.info("No saved embeddings at %s", load_path)
            return None

        embeddings = np.load(load_path)
        if embeddings.ndim != 2 or embeddings.shape[1] != EXPECTED_EMBEDDING_DIM:
            raise ValueError(
                f"Invalid embeddings shape {embeddings.shape} in {load_path}; "
                f"expected (N, {EXPECTED_EMBEDDING_DIM})."
            )
        logger.info("Loaded embeddings: shape=%s from %s", embeddings.shape, load_path)
        return embeddings

    @staticmethod
    def embeddings_exist(path: Path | str | None = None) -> bool:
        """Check whether a saved embeddings file exists."""
        return Path(path or EMBEDDINGS_PATH).exists()


# ---------------------------------------------------------------------------
# Main: generate or load embeddings, print stats
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from chunker import load_chunks

    print("=" * 60)
    print("Embedding Manager")
    print(f"  Model: {EMBEDDING_MODEL_NAME}")
    print(f"  Expected dimension: {EXPECTED_EMBEDDING_DIM}")
    print("=" * 60)

    # Load chunks
    try:
        chunks = load_chunks()
        print(f"\nLoaded {len(chunks)} chunks from {PROCESSED_CHUNKS_PATH}")
    except FileNotFoundError:
        print(
            f"\nChunks file not found at {PROCESSED_CHUNKS_PATH}."
            "\nRun 'python chunker.py' first to process the PDFs."
        )
        sys.exit(1)

    # Initialize embedding manager
    manager = EmbeddingManager()

    # Check for existing embeddings
    existing = manager.load_embeddings()
    if existing is not None and existing.shape[0] == len(chunks):
        print(f"\nUsing existing embeddings: {existing.shape}")
        embeddings = existing
    else:
        if existing is not None:
            print(
                f"\nExisting embeddings ({existing.shape[0]} rows) don't match "
                f"chunk count ({len(chunks)}). Regenerating..."
            )
        print("\nGenerating new embeddings...")
        embeddings = manager.generate_document_embeddings(chunks)
        manager.save_embeddings(embeddings)

    # Print statistics
    print(f"\n--- Embedding Statistics ---")
    print(f"  Shape        : {embeddings.shape}")
    print(f"  Dtype        : {embeddings.dtype}")
    print(f"  Memory       : {embeddings.nbytes / 1024 / 1024:.1f} MB")
    print(f"  Mean norm    : {np.mean(np.linalg.norm(embeddings, axis=1)):.4f}")
    print(f"  Std norm     : {np.std(np.linalg.norm(embeddings, axis=1)):.4f}")

    # Demo: similarity between first two chunks
    if len(embeddings) >= 2:
        a, b = embeddings[0], embeddings[1]
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
        print(f"\n  Cosine similarity between chunk 0 and chunk 1: {sim:.4f}")
        print(f"    Chunk 0: {chunks[0].get('paper_title', '?')}")
        print(f"    Chunk 1: {chunks[1].get('paper_title', '?')}")
