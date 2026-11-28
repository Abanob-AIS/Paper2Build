"""
rag_pipeline.py - Complete RAG pipeline orchestration (Phase 6, Stage 9).

What this module does
---------------------
Connects every stage of the RAG pipeline into a single, easy-to-use class:

    User question
        -> Query embedding  (embeddings.py)
        -> Cosine similarity + Top-K retrieval  (retriever.py)
        -> Context construction  (retriever.py)
        -> LLM answer generation  (llm.py)
        -> Answer + sources

Why it is needed
----------------
Each pipeline stage lives in its own module for modularity and clarity,
but the user (and the Streamlit app) should not need to call them one by
one.  ``RAGPipeline`` loads everything once and exposes a single
``answer(question)`` method.

Input
-----
A natural-language question from the user.

Output
------
A dictionary containing the answer, the sources used, similarity scores,
and pipeline metadata.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

from config import (
    DEFAULT_TOP_K,
    EMBEDDINGS_PATH,
    PROCESSED_CHUNKS_PATH,
    ensure_directories,
    get_llm_profile,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Typical usage::

        pipeline = RAGPipeline()          # loads chunks, embeddings, LLM
        result = pipeline.answer("What is RAG?")
        print(result["answer"])
        for src in result["sources"]:
            print(src["paper_title"], src["similarity_score"])
    """

    def __init__(
        self,
        profile_name: str | None = None,
        provider: str | None = None,
    ) -> None:
        """
        Initialize the pipeline by loading all required components.

        Args:
            profile_name: LLM profile name (from config.LLM_PROFILES).
            provider: Explicit API provider ("groq" or "gemini").

        Raises:
            FileNotFoundError: If chunks or embeddings have not been generated.
            RuntimeError: If the LLM fails to load.
        """
        from chunker import load_chunks
        from embeddings import EmbeddingManager
        from retriever import Retriever

        # Load processed chunks
        print("Loading processed chunks...")
        try:
            self.chunks = load_chunks()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Chunks file not found at {PROCESSED_CHUNKS_PATH}.\n"
                "Run data preparation first:\n"
                "  python chunker.py      # Process PDFs into chunks\n"
                "  python embeddings.py   # Generate embeddings"
            )

        # Load or verify embeddings
        print("Loading embeddings...")
        embeddings = EmbeddingManager.load_embeddings()
        if embeddings is None:
            raise FileNotFoundError(
                f"Embeddings file not found at {EMBEDDINGS_PATH}.\n"
                "Run:  python embeddings.py"
            )

        if embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                f"Mismatch: {embeddings.shape[0]} embeddings vs "
                f"{len(self.chunks)} chunks. Regenerate embeddings."
            )

        # Initialize embedding manager (for query embedding)
        print("Loading embedding model...")
        self.embedding_manager = EmbeddingManager()

        # Initialize retriever
        self.retriever = Retriever(self.chunks, embeddings)

        # Initialize LLM
        print("Loading LLM...")
        from llm import create_llm
        self.llm = create_llm(profile_name=profile_name, provider=provider)
        self._profile_name = profile_name

        # Store metadata
        self._num_papers = len(set(c.get("paper_id", "") for c in self.chunks))
        self._model_name = self.llm.get_model_name()
        self._provider_name = self.llm.get_provider_name()

        print(f"\nRAG Pipeline initialized successfully!")
        print(f"  Chunks    : {len(self.chunks)}")
        print(f"  Papers    : {self._num_papers}")
        print(f"  Embed dim : {embeddings.shape[1]}")
        print(f"  Provider  : {self._provider_name}")
        print(f"  LLM       : {self._model_name}")

    # -------------------------------------------------------------------
    # Main pipeline method
    # -------------------------------------------------------------------

    def answer(
        self,
        question: str,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """
        Run the full RAG pipeline for a question.

        Steps:
        1. Generate query embedding.
        2. Retrieve top-K relevant chunks via cosine similarity.
        3. Build context from retrieved chunks.
        4. Generate answer using the LLM with context.
        5. Return answer + source information.

        Args:
            question: The user's question.
            top_k: Number of chunks to retrieve (default: config.DEFAULT_TOP_K).

        Returns:
            Dictionary with keys:
                - question: The input question.
                - answer: The generated answer string.
                - sources: List of source dicts (paper_title, paper_id,
                  page_number, similarity_score, chunk_text).
                - num_chunks_retrieved: How many chunks were used.
                - model_name: The LLM model identifier.
                - retrieval_time_s: Time spent on retrieval.
                - generation_time_s: Time spent on LLM generation.
        """
        from retriever import build_context

        if not question or not question.strip():
            return {
                "question": question,
                "answer": "Please provide a question.",
                "sources": [],
                "num_chunks_retrieved": 0,
                "model_name": self._model_name,
                "retrieval_time_s": 0.0,
                "generation_time_s": 0.0,
            }

        k = top_k if top_k is not None else DEFAULT_TOP_K

        # Step 1: Generate query embedding
        query_embedding = self.embedding_manager.embed_query(question)

        # Step 2: Retrieve top-K chunks
        t0 = time.time()
        results = self.retriever.retrieve(query_embedding, k=k)
        retrieval_time = time.time() - t0

        # Step 3: Build context using the active LLM's context budget
        profile = getattr(self.llm, "profile", None)
        max_ctx = getattr(profile, "max_context_tokens", None)
        context = build_context(results, max_context_tokens=max_ctx)

        # Step 4: Generate answer
        t1 = time.time()
        if results:
            answer = self.llm.generate(question, context)
        else:
            answer = (
                "I could not find relevant information in the available "
                "research papers to answer this question. The 30 papers in "
                "the knowledge base may not cover this specific topic."
            )
        generation_time = time.time() - t1

        # Step 5: Build response
        sources = [
            {
                "paper_title": r.get("paper_title", ""),
                "paper_id": r.get("paper_id", ""),
                "page_number": r.get("page_number", ""),
                "similarity_score": r.get("similarity_score", 0.0),
                "chunk_text": r.get("chunk_text", ""),
                "topic": r.get("topic", ""),
                "chunk_id": r.get("chunk_id", ""),
            }
            for r in results
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "num_chunks_retrieved": len(sources),
            "provider": self._provider_name,
            "model_name": self._model_name,
            "retrieval_time_s": round(retrieval_time, 3),
            "generation_time_s": round(generation_time, 3),
        }

    # -------------------------------------------------------------------
    # No-RAG mode (for evaluation comparison)
    # -------------------------------------------------------------------

    def answer_without_rag(self, question: str) -> str:
        """
        Generate an answer WITHOUT any retrieved context.

        Uses the same LLM but with a simpler system prompt and no context.
        This is used in evaluation to compare RAG vs no-RAG answers.
        """
        from llm import generate_without_rag
        return generate_without_rag(self.llm, question)

    # -------------------------------------------------------------------
    # Pipeline information
    # -------------------------------------------------------------------

    def get_pipeline_info(self) -> dict[str, Any]:
        """
        Return information about the loaded pipeline components.

        Useful for displaying in the UI sidebar.
        """
        return {
            "num_chunks": len(self.chunks),
            "num_papers": self._num_papers,
            "embedding_dim": self.retriever.embeddings.shape[1] if self.retriever.embeddings.size else 0,
            "embedding_model": self.embedding_manager.model_name,
            "llm_provider": self._provider_name,
            "llm_model": self._model_name,
            "default_top_k": DEFAULT_TOP_K,
        }


# ---------------------------------------------------------------------------
# Data preparation (run once before using the pipeline)
# ---------------------------------------------------------------------------

def prepare_data(
    rebuild_chunks: bool = False,
    force_embeddings: bool = False,
) -> None:
    """
    Run the data preparation pipeline safely and idempotently.

    1. Load existing ``data/processed_chunks.json`` if present (unless
       ``rebuild_chunks=True``); otherwise process all PDFs into chunks.
    2. Load existing ``storage/document_embeddings.npy`` if present and
       row-count matches (unless ``force_embeddings=True``); otherwise
       generate and save 384-dim embeddings.
    """
    from chunker import load_chunks, process_and_save
    from embeddings import EmbeddingManager

    ensure_directories()

    # Step 1: Reuse valid processed chunks or extract from PDFs
    print("=" * 60)
    print("Step 1: Preparing text chunks")
    print("=" * 60)
    chunks = None
    if PROCESSED_CHUNKS_PATH.exists() and not rebuild_chunks:
        try:
            chunks = load_chunks(PROCESSED_CHUNKS_PATH)
            if chunks:
                print(
                    f"Reusing existing {len(chunks)} chunks from {PROCESSED_CHUNKS_PATH}\n"
                    "  (Use --rebuild-chunks to re-extract from PDFs.)"
                )
        except Exception as exc:
            logger.warning("Could not load existing chunks (%s); rebuilding...", exc)
            chunks = None

    if not chunks:
        chunks = process_and_save()

    if not chunks:
        print("ERROR: No chunks produced. Check PDF files.")
        return

    # Step 2: Generate embeddings (or reuse matching saved embeddings)
    print("\n" + "=" * 60)
    print("Step 2: Preparing embeddings")
    print("=" * 60)
    existing_emb = None if force_embeddings else EmbeddingManager.load_embeddings()
    if existing_emb is not None and existing_emb.shape[0] == len(chunks):
        print(
            f"Reusing existing embeddings {existing_emb.shape} from {EMBEDDINGS_PATH}\n"
            "  (Use --force-embeddings to regenerate.)"
        )
        embeddings = existing_emb
    else:
        manager = EmbeddingManager()
        embeddings = manager.generate_document_embeddings(chunks)
        manager.save_embeddings(embeddings)

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print(f"  Chunks    : {len(chunks)}")
    print(f"  Embeddings: {embeddings.shape}")
    print("=" * 60)
    print("\nYou can now run the chatbot:  streamlit run app.py")


# ---------------------------------------------------------------------------
# Main: test the pipeline
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    # Windows consoles default to cp1252, which cannot print characters such as
    # non-breaking hyphens that the LLM often returns. Force UTF-8 output.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="RAG Pipeline")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Run data preparation (reuse/create chunks + generate embeddings)",
    )
    parser.add_argument(
        "--rebuild-chunks",
        action="store_true",
        help="Force re-extracting PDFs into processed_chunks.json during --prepare",
    )
    parser.add_argument(
        "--force-embeddings",
        action="store_true",
        help="Force regenerating document_embeddings.npy during --prepare",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="What is Retrieval-Augmented Generation?",
        help="Question to ask the pipeline",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["groq", "gemini"],
        help="Override LLM provider (groq or gemini)",
    )
    args = parser.parse_args()

    if args.prepare:
        prepare_data(
            rebuild_chunks=args.rebuild_chunks,
            force_embeddings=args.force_embeddings,
        )
    else:
        print("=" * 60)
        print("RAG Pipeline - Test")
        print("=" * 60)

        try:
            pipeline = RAGPipeline(provider=args.provider)
        except FileNotFoundError as exc:
            print(f"\n{exc}")
            print("\nRun:  python rag_pipeline.py --prepare")
            sys.exit(1)

        # Ask a question
        print(f"\nQuestion: {args.question}")
        print("-" * 40)

        result = pipeline.answer(args.question)

        print(f"\nAnswer:\n{result['answer']}")
        print(f"\n--- Sources ({result['num_chunks_retrieved']} chunks) ---")
        for i, src in enumerate(result["sources"], 1):
            print(
                f"  [{i}] {src['paper_title']} (Page {src['page_number']}) "
                f"- Score: {src['similarity_score']:.4f}"
            )

        print(f"\nRetrieval time : {result['retrieval_time_s']:.3f}s")
        print(f"Generation time: {result['generation_time_s']:.3f}s")
        print(f"Model          : {result['model_name']}")

        # Pipeline info
        info = pipeline.get_pipeline_info()
        print(f"\n--- Pipeline Info ---")
        for k, v in info.items():
            print(f"  {k}: {v}")
