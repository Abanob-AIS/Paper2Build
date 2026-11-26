"""
llm.py - Large Language Model integration (Phase 5, Stage 8).

What this module does
---------------------
Provides a pluggable interface to generate text using a pretrained LLM.
The module supports two providers:

1. **HuggingFace Local** - Runs a model locally using the ``transformers``
   library (e.g., Qwen/Qwen2.5-1.5B-Instruct).  No API key needed.
2. **OpenAI-Compatible API** - Sends requests to any OpenAI-compatible
   endpoint (requires an API key in ``.env``).

Why it is needed
----------------
The RAG pipeline retrieves relevant text chunks, but it still needs an LLM
to synthesize a coherent, human-readable answer from those chunks.  The LLM
receives the user's question together with retrieved context and generates
an answer grounded in the academic papers.

Key concepts
------------
- **System prompt**: Instructions that tell the LLM how to behave (e.g.,
  "answer only from the provided context").
- **Temperature**: Controls randomness.  Low values (0.1) produce
  deterministic, focused answers.  High values (0.9) produce more varied
  but potentially less accurate outputs.
- **max_new_tokens**: Limits how long the generated answer can be.
- **Context grounding**: By including retrieved text in the prompt, we
  ground the LLM's answer in real sources, reducing hallucination.

Input
-----
A user question (str) and retrieved context (str) from ``retriever.py``.

Output
------
A generated answer string.

Connection to the next stage
-----------------------------
Used by ``rag_pipeline.py`` to generate the final answer.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from abc import ABC, abstractmethod
from typing import Any

from config import (
    LLM_API_BASE_URL,
    LLM_API_KEY,
    LLMProfile,
    get_llm_profile,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an academic AI research assistant. Answer the user's question "
    "using only the provided research context.\n\n"
    "Rules:\n"
    "1. Use the retrieved context as the primary source of information.\n"
    "2. Do not invent facts, research findings, or citations.\n"
    "3. If the context does not contain enough information, clearly say that "
    "the available papers do not provide sufficient information.\n"
    "4. Explain complex concepts in clear and understandable language.\n"
    "5. Include relevant technical terminology.\n"
    "6. Cite the paper title and page number when supporting information is used.\n"
    "7. Distinguish between information directly supported by the papers and "
    "any limitations in the available context."
)

NO_RAG_SYSTEM_PROMPT = (
    "You are a knowledgeable AI assistant. Answer the question based on your "
    "training knowledge. Be accurate, clear, and concise."
)


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class LLMInterface(ABC):
    """
    Abstract base class for LLM providers.

    Every provider must implement ``generate(question, context) -> str``.
    The ``context`` parameter contains the formatted text chunks retrieved
    by the RAG pipeline.
    """

    @abstractmethod
    def generate(self, question: str, context: str) -> str:
        """
        Generate an answer given a question and retrieved context.

        Args:
            question: The user's question.
            context: Retrieved text from academic papers, formatted with
                     source citations (or empty string for no-RAG mode).

        Returns:
            The generated answer as a string.
        """
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier for display/logging."""
        ...

    def get_provider_name(self) -> str:
        """Return the provider identifier (e.g., 'groq', 'gemini', 'huggingface_local')."""
        return "unknown"


# ---------------------------------------------------------------------------
# HuggingFace local model
# ---------------------------------------------------------------------------

class HuggingFaceLocalLLM(LLMInterface):
    """
    Local LLM using the HuggingFace ``transformers`` library.

    Loads a causal language model (e.g., Qwen2.5-1.5B-Instruct) and runs
    inference on CPU or GPU depending on the profile configuration.
    """

    def __init__(self, profile: LLMProfile) -> None:
        self.profile = profile
        self._model_name = profile.model_name
        self._device = profile.device
        self._max_new_tokens = profile.max_new_tokens
        self._temperature = profile.temperature

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            print(
                "ERROR: transformers and torch are required for local LLM.\n"
                "Run:  pip install transformers torch",
                file=sys.stderr,
            )
            raise

        # Determine torch dtype
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "auto": "auto",
        }
        torch_dtype = dtype_map.get(profile.torch_dtype, torch.float32)

        print(f"Loading LLM: {self._model_name}")
        print(f"  Device: {self._device} | Dtype: {profile.torch_dtype}")
        print("  This may take a few minutes on first run (downloading model)...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self._model_name,
            trust_remote_code=True,
        )

        # Load model
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
        }
        if torch_dtype != "auto":
            model_kwargs["torch_dtype"] = torch_dtype

        if profile.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                )
            except ImportError:
                logger.warning(
                    "bitsandbytes not installed; ignoring load_in_4bit=True."
                )

        if self._device == "auto":
            model_kwargs["device_map"] = "auto"
        elif self._device == "cpu":
            model_kwargs["device_map"] = {"": "cpu"}
        else:
            model_kwargs["device_map"] = {"": self._device}

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                **model_kwargs,
            )
        except Exception as exc:
            logger.error("Failed to load model %s: %s", self._model_name, exc)
            raise RuntimeError(
                f"Could not load model '{self._model_name}'. "
                f"Make sure it is downloaded and you have enough RAM. "
                f"Error: {exc}"
            ) from exc

        print(f"LLM loaded successfully: {self._model_name}")

    def _build_prompt(self, question: str, context: str, system: str) -> str:
        """
        Build the full prompt using the model's chat template if available.

        Falls back to a simple text format if no chat template is set.
        """
        messages = [{"role": "system", "content": system}]

        if context:
            user_content = (
                f"Research Context:\n{context}\n\n"
                f"Question: {question}"
            )
        else:
            user_content = f"Question: {question}"

        messages.append({"role": "user", "content": user_content})

        # Try using the model's chat template
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return prompt
        except Exception:
            # Fallback: simple text format
            prompt = f"System: {system}\n\nUser: {user_content}\n\nAssistant:"
            return prompt

    def _generate_from_prompt(self, prompt: str) -> str:
        """Run model.generate on a formatted prompt and decode new tokens."""
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            eos = self.tokenizer.eos_token_id
            pad_id = eos[0] if isinstance(eos, list) else eos

        gen_kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "max_new_tokens": self._max_new_tokens,
            "do_sample": self._temperature > 0.01,
            "pad_token_id": pad_id,
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = self._temperature

        with torch.no_grad():
            outputs = self.model.generate(input_ids, **gen_kwargs)

        new_tokens = outputs[0][input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(self, question: str, context: str) -> str:
        """Generate an answer using the local HuggingFace model."""
        prompt = self._build_prompt(question, context, SYSTEM_PROMPT)
        return self._generate_from_prompt(prompt)

    def get_model_name(self) -> str:
        return self._model_name

    def get_provider_name(self) -> str:
        return "huggingface_local"


# ---------------------------------------------------------------------------
# OpenAI-compatible API (Groq, Gemini, or custom endpoint)
# ---------------------------------------------------------------------------

_PLACEHOLDER_KEYS = {
    "your-api-key-here",
    "your-groq-api-key",
    "your-gemini-api-key",
    "your-groq-api-key-here",
    "your-gemini-api-key-here",
}


class OpenAICompatibleLLM(LLMInterface):
    """
    LLM via an OpenAI-compatible chat completions API (Groq or Gemini).

    Strictly uses the selected provider's API key, base URL, and model without
    ever falling back to a different provider or printing secret keys.
    """

    def __init__(self, profile: LLMProfile) -> None:
        self.profile = profile
        self._api_provider = (profile.api_provider or "custom").lower()
        self._model_name = profile.model_name or os.getenv("LLM_API_MODEL", "").strip()
        self._max_new_tokens = profile.max_new_tokens
        self._temperature = profile.temperature

        key_env = profile.api_key_env or "LLM_API_KEY"
        api_key = os.getenv(key_env, "").strip()
        if not api_key and key_env == "LLM_API_KEY":
            api_key = LLM_API_KEY.strip()

        base_url = (profile.api_base_url or os.getenv("LLM_API_BASE_URL", LLM_API_BASE_URL)).strip()

        if not api_key or api_key.lower() in _PLACEHOLDER_KEYS:
            raise ValueError(
                f"{key_env} is not configured for provider '{self._api_provider}'. "
                f"Add a valid {key_env} to your local .env file."
            )
        if not base_url:
            raise ValueError(
                f"API base URL is not set for provider '{self._api_provider}'."
            )
        if not self._model_name:
            raise ValueError(
                f"Model name is not set for provider '{self._api_provider}'."
            )

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        print(f"API provider configured: {self._api_provider}")
        print(f"  Endpoint: {self._base_url}")
        print(f"  Model   : {self._model_name}")

    @staticmethod
    def _extract_error_detail(response) -> str:
        """Safely extract provider error message without exposing any secret headers."""
        try:
            err_json = response.json()
            if isinstance(err_json, dict) and "error" in err_json:
                err_obj = err_json["error"]
                if isinstance(err_obj, dict):
                    return str(err_obj.get("message") or err_obj)
                return str(err_obj)
            if isinstance(err_json, list) and err_json:
                first = err_json[0]
                if isinstance(first, dict) and "error" in first:
                    return str(first["error"].get("message", first["error"]))
            return str(err_json)[:300]
        except Exception:
            return (response.text or "")[:300].strip()

    def _post_chat_completion(self, messages: list[dict[str, str]]) -> str:
        """Send a chat completion request with explicit, provider-specific errors."""
        import requests

        url = (
            self._base_url
            if self._base_url.endswith("/chat/completions")
            else f"{self._base_url}/chat/completions"
        )
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        model_lower = self._model_name.lower()
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": self._temperature,
        }
        # Groq's openai/gpt-oss-* reasoning models expect max_completion_tokens
        # rather than legacy max_tokens, and support reasoning_effort (low/medium/high).
        if self._api_provider == "groq" and "gpt-oss" in model_lower:
            payload["max_completion_tokens"] = self._max_new_tokens
            payload["reasoning_effort"] = "low"
        elif self._api_provider == "gemini" and (
            "gemini-3" in model_lower or "gemini-2.5" in model_lower
        ):
            payload["max_tokens"] = self._max_new_tokens
            payload["reasoning_effort"] = "low"
        else:
            payload["max_tokens"] = self._max_new_tokens

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"[{self._api_provider}] Request timed out after 120s for model '{self._model_name}'."
            ) from exc
        except requests.exceptions.RequestException as exc:
            # Never log request headers/Authorization; log only exception type/message.
            raise RuntimeError(
                f"[{self._api_provider}] Network error calling API: {type(exc).__name__}"
            ) from exc

        status = response.status_code
        if status >= 400:
            detail = self._extract_error_detail(response)
            if status in (401, 403):
                raise RuntimeError(
                    f"[{self._api_provider}] Authentication failed (HTTP {status}). "
                    f"Check {self.profile.api_key_env or 'API key'} in .env. Detail: {detail}"
                )
            if status == 429:
                raise RuntimeError(
                    f"[{self._api_provider}] Rate limit or quota exceeded (HTTP 429) for model "
                    f"'{self._model_name}'. Not switching providers. Detail: {detail}"
                )
            if status in (400, 404):
                raise RuntimeError(
                    f"[{self._api_provider}] Invalid request or unsupported model '{self._model_name}' "
                    f"(HTTP {status}). Detail: {detail}"
                )
            raise RuntimeError(
                f"[{self._api_provider}] API error (HTTP {status}) for model '{self._model_name}'. "
                f"Detail: {detail}"
            )

        data = response.json()

        try:
            content = data["choices"][0]["message"]["content"]
            if content is None:
                raise ValueError("Assistant message content was null.")
            return str(content).strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.error("Unexpected API response structure from %s", self._api_provider)
            raise RuntimeError(
                f"[{self._api_provider}] Unexpected response structure: {str(data)[:300]}"
            ) from exc

    def generate(self, question: str, context: str) -> str:
        """Generate an answer via the configured API provider."""
        if context:
            user_content = (
                f"Research Context:\n{context}\n\n"
                f"Question: {question}"
            )
        else:
            user_content = f"Question: {question}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        return self._post_chat_completion(messages)

    def get_model_name(self) -> str:
        return self._model_name

    def get_provider_name(self) -> str:
        return self._api_provider


# ---------------------------------------------------------------------------
# Factory and helpers
# ---------------------------------------------------------------------------

def create_llm(
    profile_name: str | None = None,
    provider: str | None = None,
) -> LLMInterface:
    """
    Create the appropriate LLM instance based on the active profile and provider.

    Args:
        profile_name: Profile from config.LLM_PROFILES (or "groq"/"gemini").
        provider: Explicit API provider ("groq" or "gemini"). Never falls back
                  to another provider if missing/invalid.
    """
    profile = get_llm_profile(name=profile_name, provider=provider)

    print(f"\nCreating LLM (profile={profile_name or 'auto'}, provider={profile.api_provider or profile.provider})")
    print(f"  Backend    : {profile.provider}")
    print(f"  Model      : {profile.model_name}")
    if profile.api_base_url:
        print(f"  Endpoint   : {profile.api_base_url}")
    else:
        print(f"  Device     : {profile.device}")

    if profile.provider == "huggingface_local":
        return HuggingFaceLocalLLM(profile)
    elif profile.provider == "openai_compatible":
        return OpenAICompatibleLLM(profile)
    else:
        raise ValueError(f"Unknown LLM provider: {profile.provider}")


def generate_without_rag(llm: LLMInterface, question: str) -> str:
    """
    Generate an answer WITHOUT any RAG context.

    Uses a simpler system prompt that does not reference retrieved documents.
    This is used in the evaluation to compare RAG vs no-RAG answers.

    Args:
        llm: An LLMInterface instance.
        question: The user's question.

    Returns:
        The generated answer string.
    """
    if isinstance(llm, HuggingFaceLocalLLM):
        prompt = llm._build_prompt(question, "", NO_RAG_SYSTEM_PROMPT)
        return llm._generate_from_prompt(prompt)

    if isinstance(llm, OpenAICompatibleLLM):
        messages = [
            {"role": "system", "content": NO_RAG_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}"},
        ]
        return llm._post_chat_completion(messages)

    return llm.generate(question, "")


# ---------------------------------------------------------------------------
# Main: test LLM generation
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("LLM Module - Test")
    print("=" * 60)

    try:
        llm = create_llm()
    except Exception as exc:
        print(f"\nFailed to create LLM: {exc}")
        print("\nMake sure the model is downloaded and you have enough RAM.")
        print("For CPU with limited RAM, try: LLM_PROFILE=cpu_light")
        sys.exit(1)

    # Test 1: Simple question without context
    print("\n--- Test 1: Question without context ---")
    q1 = "What is retrieval-augmented generation in one sentence?"
    try:
        a1 = generate_without_rag(llm, q1)
        print(f"Q: {q1}")
        print(f"A: {a1}")
    except Exception as exc:
        print(f"Error: {exc}")

    # Test 2: Question with sample context
    print("\n--- Test 2: Question with context ---")
    sample_context = (
        '[Source: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", Page 1]\n'
        "RAG models combine pre-trained parametric and non-parametric memories "
        "for language generation. The parametric memory is a pre-trained seq2seq "
        "model and the non-parametric memory is a dense vector index of Wikipedia, "
        "accessed with a pre-trained neural retriever."
    )
    q2 = "What is RAG and how does it work?"
    try:
        a2 = llm.generate(q2, sample_context)
        print(f"Q: {q2}")
        print(f"Context: {sample_context[:100]}...")
        print(f"A: {a2}")
    except Exception as exc:
        print(f"Error: {exc}")

    print("\nLLM test complete.")
