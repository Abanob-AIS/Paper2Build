"""
config.py - single source of truth for every setting in the project.

Why this module exists
----------------------
Paths, chunk sizes, model names and the LLM choice are needed by many modules.
Keeping them here means you can change the LLM (for example CPU -> GPU) or the
chunk size by editing ONE file (or one environment variable) without touching
the RAG pipeline code.

Secrets (API keys) are never written here. They are read from environment
variables / a local `.env` file (see `.env.example`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

# python-dotenv is optional at import time so that lightweight scripts can run
# with only PyMuPDF installed. If it is installed, `.env` is loaded.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
METADATA_CSV = DATA_DIR / "metadata.csv"
VERIFICATION_REPORT_CSV = DATA_DIR / "verification_report.csv"
PROCESSED_CHUNKS_PATH = DATA_DIR / "processed_chunks.json"

STORAGE_DIR = BASE_DIR / "storage"
EMBEDDINGS_PATH = STORAGE_DIR / "document_embeddings.npy"

EVALUATION_DIR = BASE_DIR / "evaluation"
EVALUATION_QUESTIONS_PATH = EVALUATION_DIR / "evaluation_questions.json"
EVALUATION_RESULTS_PATH = EVALUATION_DIR / "evaluation_results.csv"
EVALUATION_REPORT_PATH = EVALUATION_DIR / "evaluation_report.md"


def ensure_directories() -> None:
    """Create the folders the project writes into (safe to call repeatedly)."""
    for folder in (DATA_DIR, PAPERS_DIR, STORAGE_DIR, EVALUATION_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Dataset collection and PDF validation (used when building the knowledge base)
# --------------------------------------------------------------------------- #
TARGET_PAPERS = 30            # the goal
MIN_PAPERS_REQUIRED = 20      # the assignment minimum

ARXIV_API_URL = "https://export.arxiv.org/api/query"
# Tried in this order; the second is arXiv's mirror intended for scripts.
ARXIV_PDF_URL_TEMPLATES = (
    "https://arxiv.org/pdf/{arxiv_id}",
    "https://export.arxiv.org/pdf/{arxiv_id}",
)
ARXIV_ABS_URL_TEMPLATE = "https://arxiv.org/abs/{arxiv_id}"

# arXiv asks automated clients to be polite: at most ~1 request / 3 seconds.
DOWNLOAD_DELAY_SECONDS = 3.0
HTTP_TIMEOUT_SECONDS = 60
HTTP_RETRIES = 3
USER_AGENT = "AI-Research-Assistant-university-project/1.0 (educational use)"

# Thresholds a PDF must pass before it is marked verified.
MIN_PDF_BYTES = 30_000        # a real paper is far larger than an error page
MIN_PDF_PAGES = 4
SAMPLE_PAGES = 8              # pages (evenly spread) inspected for text
MIN_SAMPLED_TEXT_RATIO = 0.7  # share of sampled pages that must contain text
MIN_TEXT_CHARS = 1500         # non-space characters over the sampled pages
MIN_ALPHA_RATIO = 0.5         # letters / non-space chars (detects garbage text)
TITLE_MATCH_THRESHOLD = 0.8   # share of title words found on pages 1-2 of the PDF
RECORD_TITLE_THRESHOLD = 0.85 # catalog title vs title in the arXiv record


# --------------------------------------------------------------------------- #
# Chunking (Phase 2)
# --------------------------------------------------------------------------- #
CHUNK_SIZE_WORDS = 450
CHUNK_OVERLAP_WORDS = 60


# --------------------------------------------------------------------------- #
# Embeddings (Phase 3)
# --------------------------------------------------------------------------- #
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIM = 384  # checked against the real model output at runtime
EMBEDDING_BATCH_SIZE = 32


# --------------------------------------------------------------------------- #
# Retrieval (Phase 4)
# --------------------------------------------------------------------------- #
DEFAULT_TOP_K = 5
# PROVISIONAL: chunks scoring below this are treated as "not relevant".
# It will be calibrated in Phase 4 from real similarity scores, not guessed.
MIN_SIMILARITY_THRESHOLD = 0.25


# --------------------------------------------------------------------------- #
# LLM (Phase 5) - profiles make CPU -> GPU switching a one-line change
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LLMProfile:
    """Everything llm.py needs to know about one model setup."""

    provider: str                 # "huggingface_local" or "openai_compatible"
    model_name: str
    device: str = "cpu"           # "cpu", "cuda", "mps" or "auto"
    torch_dtype: str = "float32"  # "float32", "float16", "bfloat16" or "auto"
    load_in_4bit: bool = False    # GPU only; needs the bitsandbytes package
    max_new_tokens: int = 400
    temperature: float = 0.1
    max_context_tokens: int = 3000  # budget for retrieved text in the prompt
    notes: str = ""
    api_provider: str = ""        # "groq", "gemini", or "custom" (API mode only)
    api_base_url: str = ""        # Endpoint base URL (API mode only)
    api_key_env: str = ""         # Name of env var holding API key (never the key itself)


SUPPORTED_API_PROVIDERS: tuple[str, ...] = ("groq", "gemini")
DEFAULT_API_PROVIDER = "groq"

# Verified official OpenAI-compatible endpoints and production model IDs (Nov 2026)
API_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model_name": "openai/gpt-oss-20b",
        "api_key_env": "GROQ_API_KEY",
        "base_url_env": "GROQ_API_BASE_URL",
        "model_env": "GROQ_MODEL",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model_name": "gemini-3.8-flash",
        "api_key_env": "GEMINI_API_KEY",
        "base_url_env": "GEMINI_API_BASE_URL",
        "model_env": "GEMINI_MODEL",
    },
}


# VRAM / RAM numbers in the notes are rough estimates, not measurements.
LLM_PROFILES: dict[str, LLMProfile] = {
    # Default for a CPU-only machine when no API provider is configured.
    "cpu_default": LLMProfile(
        provider="huggingface_local",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        device="cpu",
        torch_dtype="float32",
        notes="CPU only. Slow but free. Needs several GB of RAM.",
    ),
    # Fallback if cpu_default is too slow or runs out of memory.
    "cpu_light": LLMProfile(
        provider="huggingface_local",
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        device="cpu",
        torch_dtype="float32",
        max_context_tokens=2500,
        notes="Smaller and faster, but weaker answers.",
    ),
    # Switch to these when you get a GPU.
    "gpu_mid": LLMProfile(
        provider="huggingface_local",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        device="cuda",
        torch_dtype="float16",
        max_context_tokens=4000,
        notes="Roughly 8 GB of VRAM. Check the model licence on its page.",
    ),
    "gpu_large": LLMProfile(
        provider="huggingface_local",
        model_name="Qwen/Qwen2.5-7B-Instruct",
        device="cuda",
        torch_dtype="float16",
        max_context_tokens=6000,
        notes="Roughly 16 GB+ of VRAM.",
    ),
    # Hosted, OpenAI-compatible chat API supporting Groq and Gemini.
    # Keys come strictly from .env / environment variables and are never logged.
    "api": LLMProfile(
        provider="openai_compatible",
        model_name="",
        device="n/a",
        torch_dtype="n/a",
        max_new_tokens=1500,
        max_context_tokens=6000,
        notes="API mode (Groq or Gemini). Configured via LLM_PROVIDER and provider keys in .env.",
    ),
}

LLM_PROFILE_NAME = os.getenv("LLM_PROFILE", "cpu_default")

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE_URL = os.getenv("LLM_API_BASE_URL", "")


def get_active_api_provider(explicit_provider: str | None = None) -> str:
    """
    Resolve which API provider should be used ("groq", "gemini", or "custom").

    Priority:
    1. `explicit_provider` argument if provided.
    2. `LLM_PROVIDER` environment variable if set.
    3. Infer from available key (`GROQ_API_KEY`, then `GEMINI_API_KEY`, then `LLM_API_KEY`).
    4. `DEFAULT_API_PROVIDER` ("groq").
    """
    if explicit_provider is not None and explicit_provider.strip():
        chosen = explicit_provider.strip().lower()
    else:
        env_prov = os.getenv("LLM_PROVIDER", "").strip().lower()
        if env_prov:
            chosen = env_prov
        elif os.getenv("GROQ_API_KEY", "").strip():
            chosen = "groq"
        elif os.getenv("GEMINI_API_KEY", "").strip():
            chosen = "gemini"
        elif os.getenv("LLM_API_KEY", "").strip():
            chosen = "custom"
        else:
            chosen = DEFAULT_API_PROVIDER

    if chosen not in SUPPORTED_API_PROVIDERS and chosen != "custom":
        valid = ", ".join(SUPPORTED_API_PROVIDERS)
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{chosen}'. Supported providers: {valid}."
        )
    return chosen


def get_llm_profile(
    name: str | None = None,
    provider: str | None = None,
) -> LLMProfile:
    """
    Return the active LLM profile.

    If `provider` ("groq" or "gemini") is given (or `name` is "groq"/"gemini"),
    the `"api"` profile is resolved for that provider without ever falling back
    to another provider.

    Selection order when `name` and `provider` are omitted:
    1. `LLM_PROFILE` environment variable if set.
    2. `"api"` automatically if `LLM_PROVIDER`, `GROQ_API_KEY`, `GEMINI_API_KEY`,
       or `LLM_API_KEY` is configured.
    3. `"cpu_default"` fallback for offline CPU execution.
    """
    explicit_prov = provider.strip().lower() if provider and provider.strip() else None
    profile_arg = name.strip() if name and name.strip() else None

    if profile_arg and profile_arg.lower() in SUPPORTED_API_PROVIDERS:
        explicit_prov = profile_arg.lower()
        profile_name = "api"
    elif explicit_prov is not None:
        profile_name = "api"
    elif profile_arg:
        profile_name = profile_arg
    else:
        env_profile = os.getenv("LLM_PROFILE", "").strip()
        if env_profile:
            profile_name = env_profile
        elif any(
            os.getenv(k, "").strip()
            for k in ("LLM_PROVIDER", "GROQ_API_KEY", "GEMINI_API_KEY", "LLM_API_KEY")
        ):
            profile_name = "api"
        else:
            profile_name = LLM_PROFILE_NAME

    if profile_name not in LLM_PROFILES:
        valid = ", ".join(sorted(LLM_PROFILES))
        raise ValueError(f"Unknown LLM profile '{profile_name}'. Valid: {valid}")

    profile = LLM_PROFILES[profile_name]
    overrides: dict = {}

    if profile.provider == "openai_compatible":
        api_prov = get_active_api_provider(explicit_prov)
        overrides["api_provider"] = api_prov
        if api_prov in API_PROVIDER_DEFAULTS:
            defaults = API_PROVIDER_DEFAULTS[api_prov]
            overrides["api_key_env"] = defaults["api_key_env"]
            overrides["api_base_url"] = (
                os.getenv(defaults["base_url_env"], "").strip()
                or os.getenv("LLM_API_BASE_URL", "").strip()
                or defaults["base_url"]
            )
            overrides["model_name"] = (
                os.getenv(defaults["model_env"], "").strip()
                or os.getenv("LLM_API_MODEL", "").strip()
                or defaults["model_name"]
            )
        else:
            overrides["api_key_env"] = "LLM_API_KEY"
            overrides["api_base_url"] = os.getenv("LLM_API_BASE_URL", "").strip()
            overrides["model_name"] = os.getenv("LLM_API_MODEL", "").strip()

    if os.getenv("LLM_MODEL_NAME", "").strip():
        overrides["model_name"] = os.environ["LLM_MODEL_NAME"].strip()
    if os.getenv("LLM_DEVICE", "").strip():
        overrides["device"] = os.environ["LLM_DEVICE"].strip()
    if os.getenv("LLM_MAX_NEW_TOKENS", "").strip():
        overrides["max_new_tokens"] = int(os.environ["LLM_MAX_NEW_TOKENS"].strip())

    return replace(profile, **overrides) if overrides else profile
