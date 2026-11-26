"""
app.py - Streamlit chatbot interface for the AI Research Assistant (Phase 7).

What this module does
---------------------
Provides a web-based chat interface where users can ask questions about AI
research topics and receive answers grounded in 30 academic papers.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from config import (
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    METADATA_CSV,
    SUPPORTED_API_PROVIDERS,
    ensure_directories,
    get_active_api_provider,
    get_llm_profile,
)


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .source-box {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 10px 15px;
        margin: 5px 0;
        border-left: 3px solid #4CAF50;
    }
    .score-badge {
        display: inline-block;
        background-color: #4CAF50;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.85em;
        font-weight: bold;
    }
    .stChatMessage { max-width: 100%; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pipeline initialization (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_pipeline(provider: str):
    """Load the RAG pipeline for the selected provider (cached per provider)."""
    from rag_pipeline import RAGPipeline
    return RAGPipeline(provider=provider)


@st.cache_data
def load_paper_metadata():
    """Load paper metadata for sidebar display."""
    csv_path = Path(METADATA_CSV)
    if csv_path.exists():
        return pd.read_csv(csv_path, encoding="utf-8")
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "loaded_providers" not in st.session_state:
    st.session_state.loaded_providers = set()

if "pipeline_error" not in st.session_state:
    st.session_state.pipeline_error = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🤖 AI Research Assistant")
    st.markdown(
        "An academic chatbot powered by **Retrieval-Augmented Generation (RAG)** "
        "that answers questions using 30 research papers on AI, LLMs, and Transformers."
    )

    st.divider()

    # --- Pipeline info ---
    st.subheader("⚙️ Pipeline Configuration")

    try:
        default_provider = get_active_api_provider()
    except ValueError:
        default_provider = SUPPORTED_API_PROVIDERS[0]
    if default_provider not in SUPPORTED_API_PROVIDERS:
        default_provider = SUPPORTED_API_PROVIDERS[0]

    provider_options = list(SUPPORTED_API_PROVIDERS)
    selected_provider = st.selectbox(
        "LLM Provider",
        options=provider_options,
        index=provider_options.index(default_provider),
        format_func=lambda p: "Groq (openai/gpt-oss-20b)" if p == "groq" else "Google Gemini (gemini-3.8-flash)",
        help="Switch between Groq and Gemini API backends without editing code.",
    )

    active_profile = get_llm_profile(provider=selected_provider)

    top_k = st.slider(
        "Top-K chunks to retrieve",
        min_value=1,
        max_value=10,
        value=DEFAULT_TOP_K,
        help="Number of most relevant text chunks to retrieve for each question.",
    )

    # Show pipeline details if loaded for this provider
    if selected_provider in st.session_state.loaded_providers:
        try:
            pipeline = load_pipeline(selected_provider)
            info = pipeline.get_pipeline_info()
            st.markdown(f"**Papers:** {info['num_papers']}")
            st.markdown(f"**Chunks:** {info['num_chunks']}")
            st.markdown(f"**Embedding Model:** `{info['embedding_model']}`")
            st.markdown(f"**Provider:** `{info.get('llm_provider', selected_provider)}`")
            st.markdown(f"**LLM:** `{info['llm_model']}`")
        except Exception:
            pass
    else:
        st.markdown(f"**Embedding Model:** `{EMBEDDING_MODEL_NAME}`")
        st.markdown(f"**Selected Provider:** `{selected_provider}` (`{active_profile.model_name}`)")
        st.info("Pipeline loads automatically on your first question.")

    st.divider()

    # --- Clear chat ---
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # --- Available papers ---
    with st.expander("📚 Available Research Papers", expanded=False):
        metadata = load_paper_metadata()
        if not metadata.empty:
            for _, row in metadata.iterrows():
                topic_color = {
                    "RAG": "🟢",
                    "LLM": "🔵",
                    "Transformers": "🟡",
                    "Embeddings and Semantic Search": "🟠",
                    "RLHF and Alignment": "🟣",
                    "Generative AI": "🔴",
                }.get(row.get("topic", ""), "⚪")
                title = row.get("title", "Unknown")
                year = row.get("year", "")
                st.markdown(f"{topic_color} **{title}** ({year})")
        else:
            st.warning("metadata.csv not found.")

    st.divider()

    # --- About ---
    with st.expander("ℹ️ About the RAG Pipeline", expanded=False):
        st.markdown("""
        **How it works:**
        1. Your question is converted to a numerical embedding.
        2. Cosine similarity is calculated against all document chunks.
        3. The top-K most relevant chunks are retrieved.
        4. The chunks and your question are sent to the LLM.
        5. The LLM generates an answer grounded in the retrieved papers.

        **Key components:**
        - **Embeddings:** `all-MiniLM-L6-v2` (384 dimensions)
        - **Similarity:** Manual NumPy cosine similarity
        - **LLM:** API mode (`Groq` or `Gemini`) configured in `.env`
        """)


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("🤖 AI Research Assistant")
st.markdown(
    "Ask questions about **RAG, LLMs, Transformers, Embeddings, RLHF, and Generative AI** "
    "research. Answers are grounded in 30 academic papers."
)

# --- Sample questions ---
st.markdown("**💡 Try a sample question:**")
sample_questions = [
    "What is Retrieval-Augmented Generation?",
    "How does cosine similarity work for semantic search?",
    "What is the Transformer architecture?",
    "How can RAG reduce hallucinations in LLMs?",
    "What is RLHF and why is it important?",
]

cols = st.columns(len(sample_questions))
for i, q in enumerate(sample_questions):
    with cols[i]:
        if st.button(q, key=f"sample_{i}", use_container_width=True):
            # Add sample question to session state
            st.session_state.messages.append({"role": "user", "content": q})
            st.session_state.pending_question = q
            st.rerun()

st.divider()

# ---------------------------------------------------------------------------
# Chat history display
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show sources for assistant messages
        if msg["role"] == "assistant" and "sources" in msg:
            sources = msg["sources"]
            if sources:
                with st.expander(
                    f"📚 Sources & Retrieved Chunks ({len(sources)} chunks)",
                    expanded=False,
                ):
                    for i, src in enumerate(sources, 1):
                        score_pct = src["similarity_score"] * 100
                        st.markdown(
                            f"**[{i}] {src['paper_title']}** | "
                            f"Page {src['page_number']} | "
                            f"Similarity: **{score_pct:.1f}%**"
                        )
                        st.code(src.get("chunk_text", "")[:1000], language=None)
                        if i < len(sources):
                            st.divider()

# ---------------------------------------------------------------------------
# Chat input handling
# ---------------------------------------------------------------------------

# Handle pending question from sample buttons
pending = st.session_state.pop("pending_question", None)
user_input = st.chat_input("Ask a question about AI research...")

question = pending or user_input

if question:
    # Add user message if not already added (from sample button)
    if not pending:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):
        # Initialize pipeline for selected provider on first use
        if selected_provider not in st.session_state.loaded_providers:
            with st.spinner(f"🔄 Loading RAG pipeline ({selected_provider})..."):
                try:
                    pipeline = load_pipeline(selected_provider)
                    st.session_state.loaded_providers.add(selected_provider)
                except Exception as exc:
                    error_msg = (
                        f"⚠️ Failed to initialize provider `{selected_provider}`:\n\n`{exc}`\n\n"
                        "**Check:**\n"
                        "1. `.env` has a valid `GROQ_API_KEY` or `GEMINI_API_KEY`\n"
                        "2. `storage/document_embeddings.npy` exists (`python rag_pipeline.py --prepare`)"
                    )
                    st.error(error_msg)
                    st.session_state.pipeline_error = str(exc)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })
                    st.stop()

        pipeline = load_pipeline(selected_provider)

        with st.spinner(f"🔍 Searching papers & querying {selected_provider}..."):
            try:
                result = pipeline.answer(question, top_k=top_k)
            except Exception as exc:
                error_msg = f"⚠️ API Error ({selected_provider}): `{exc}`"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
                st.stop()

        # Display the answer
        st.markdown(result["answer"])

        # Display sources
        sources = result.get("sources", [])
        if sources:
            with st.expander(
                f"📚 Sources & Retrieved Chunks ({len(sources)} chunks)",
                expanded=False,
            ):
                for i, src in enumerate(sources, 1):
                    score_pct = src["similarity_score"] * 100
                    st.markdown(
                        f"**[{i}] {src['paper_title']}** | "
                        f"Page {src['page_number']} | "
                        f"Similarity: **{score_pct:.1f}%**"
                    )
                    st.code(src.get("chunk_text", "")[:1000], language=None)
                    if i < len(sources):
                        st.divider()

                st.caption(
                    f"Provider: {result.get('provider', selected_provider)} | "
                    f"Model: {result['model_name']} | "
                    f"Retrieval: {result['retrieval_time_s']:.3f}s | "
                    f"Generation: {result['generation_time_s']:.3f}s"
                )
        else:
            st.warning(
                "No relevant chunks were found above the similarity threshold. "
                "The available papers may not cover this specific topic."
            )

        # Save to chat history
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": sources,
        })
