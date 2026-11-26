"""
evaluation.py - RAG evaluation & multi-provider comparison (Phase 5).

Evaluates the same 15 academic questions across:
1. No-RAG baseline  -> evaluation/evaluation_results_no_rag.csv
2. RAG with Groq    -> evaluation/evaluation_results_groq.csv
3. RAG with Gemini  -> evaluation/evaluation_results_gemini.csv

Also builds:
- evaluation/comparison_summary.csv
- evaluation/evaluation_comparison_report.md

Manual human evaluation columns (1-5 scale) are ALWAYS left empty (NaN) on
generation and must never be fabricated. Automatic auxiliary metrics are
reported in a separate section from human-assigned scores.

Usage:
    python evaluation.py --compare-all           # Run No-RAG, Groq RAG, Gemini RAG
    python evaluation.py --mode rag --provider groq
    python evaluation.py --mode rag --provider gemini
    python evaluation.py --mode no_rag --provider groq
    python evaluation.py --summarize             # Rebuild comparison report from CSVs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DEFAULT_TOP_K,
    EVALUATION_DIR,
    EVALUATION_QUESTIONS_PATH,
    EVALUATION_REPORT_PATH,
    EVALUATION_RESULTS_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

MANUAL_SCORE_COLUMNS = [
    "relevance_score",
    "correctness_score",
    "grounding_score",
    "source_accuracy_score",
    "overall_score",
]

MODE_OUTPUT_PATHS: dict[str, Path] = {
    "no_rag": EVALUATION_DIR / "evaluation_results_no_rag.csv",
    "groq": EVALUATION_DIR / "evaluation_results_groq.csv",
    "gemini": EVALUATION_DIR / "evaluation_results_gemini.csv",
}

COMPARISON_SUMMARY_CSV = EVALUATION_DIR / "comparison_summary.csv"
COMPARISON_REPORT_MD = EVALUATION_DIR / "evaluation_comparison_report.md"


class EvaluationRunner:
    """Runs single-pipeline or multi-provider RAG evaluations."""

    def __init__(self, pipeline: Any = None) -> None:
        self.pipeline = pipeline
        self.questions = self._load_questions()
        ensure_directories()

    def _load_questions(self) -> list[dict[str, Any]]:
        path = Path(EVALUATION_QUESTIONS_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Evaluation questions not found at {path}.")
        with path.open("r", encoding="utf-8") as fh:
            questions = json.load(fh)
        if not isinstance(questions, list) or len(questions) < 10:
            raise ValueError("Expected at least 10 evaluation questions.")
        return questions

    @staticmethod
    def _compute_aux_metrics(
        answer: str,
        expected_topics: list[str],
        sources: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ans_lower = str(answer or "").lower()
        hits = sum(1 for kw in expected_topics if kw in ans_lower)
        total_kw = len(expected_topics)
        cites_source = bool(sources) and (
            any(
                str(s.get("paper_title", "")).lower()[:20] in ans_lower
                for s in sources
                if s.get("paper_title")
            )
            or ("page" in ans_lower)
        )
        sims = [float(s.get("similarity_score", 0.0)) for s in sources]
        return {
            "top1_similarity": round(sims[0], 4) if sims else 0.0,
            "mean_similarity": round(sum(sims) / len(sims), 4) if sims else 0.0,
            "expected_topic_count": total_kw,
            "expected_topic_hits": hits,
            "expected_topic_coverage": round((hits / total_kw) * 100, 1) if total_kw else 0.0,
            "cites_source_in_answer": cites_source,
            "answer_word_count": len(str(answer or "").split()),
        }

    def run_single_config(
        self,
        mode: str,
        config_label: str,
        top_k: int = DEFAULT_TOP_K,
        delay_seconds: float = 0.8,
    ) -> pd.DataFrame:
        """
        Evaluate all questions for one configuration:
        - mode == "no_rag": calls pipeline.answer_without_rag(question)
        - mode == "rag":    calls pipeline.answer(question, top_k=top_k)
        """
        if self.pipeline is None:
            raise ValueError("A RAGPipeline instance is required to run evaluation.")

        info = self.pipeline.get_pipeline_info()
        provider = info.get("llm_provider", "unknown")
        model_name = info.get("llm_model", "unknown")

        rows: list[dict[str, Any]] = []
        total = len(self.questions)

        for idx, q_data in enumerate(self.questions, 1):
            question = q_data["question"]
            q_id = q_data.get("id", idx)
            topic = q_data.get("topic", "")
            difficulty = q_data.get("difficulty", "")
            expected_topics = [str(t).lower() for t in q_data.get("expected_topics", [])]

            print(f"[{config_label}] ({idx}/{total}) {question}")
            sources: list[dict[str, Any]] = []
            error_msg = ""

            t0 = time.time()
            try:
                if mode == "no_rag":
                    answer = self.pipeline.answer_without_rag(question)
                    retrieval_time = 0.0
                    generation_time = time.time() - t0
                elif mode == "rag":
                    res = self.pipeline.answer(question, top_k=top_k)
                    answer = res["answer"]
                    sources = res.get("sources", [])
                    retrieval_time = float(res.get("retrieval_time_s", 0.0))
                    generation_time = float(res.get("generation_time_s", time.time() - t0))
                else:
                    raise ValueError(f"Unsupported evaluation mode: {mode}")
            except Exception as exc:
                answer = f"ERROR: {exc}"
                error_msg = str(exc)
                retrieval_time = 0.0
                generation_time = time.time() - t0
                print(f"  ERROR: {error_msg}")

            total_latency = time.time() - t0
            aux = self._compute_aux_metrics(answer, expected_topics, sources)

            rows.append({
                "config_label": config_label,
                "mode": mode,
                "provider": provider,
                "model_name": model_name,
                "question_id": q_id,
                "question": question,
                "topic": topic,
                "difficulty": difficulty,
                "answer": answer,
                "error": error_msg,
                "retrieved_papers": "; ".join(s.get("paper_title", "?") for s in sources),
                "retrieved_pages": "; ".join(str(s.get("page_number", "?")) for s in sources),
                "similarity_scores": "; ".join(f"{s.get('similarity_score', 0):.4f}" for s in sources),
                "num_chunks_retrieved": len(sources),
                "retrieval_time_s": round(retrieval_time, 3),
                "generation_time_s": round(generation_time, 3),
                "total_latency_s": round(total_latency, 3),
                **aux,
                # Manual scoring columns (1-5) - NEVER fabricated
                "relevance_score": None,
                "correctness_score": None,
                "grounding_score": None,
                "source_accuracy_score": None,
                "overall_score": None,
                "notes": "",
            })

            if delay_seconds > 0 and idx < total:
                time.sleep(delay_seconds)

        return pd.DataFrame(rows)

    def run_evaluation(self) -> pd.DataFrame:
        """
        Backward-compatible single-pipeline No-RAG vs With-RAG comparison.
        """
        if self.pipeline is None:
            raise ValueError("A RAGPipeline instance is required.")
        results = []
        total = len(self.questions)
        for i, q_data in enumerate(self.questions, 1):
            question = q_data["question"]
            q_id = q_data.get("id", i)
            topic = q_data.get("topic", "")
            difficulty = q_data.get("difficulty", "")
            expected_topics = [str(t).lower() for t in q_data.get("expected_topics", [])]

            t0 = time.time()
            try:
                ans_no = self.pipeline.answer_without_rag(question)
            except Exception as exc:
                ans_no = f"ERROR: {exc}"
            t_no = time.time() - t0

            t1 = time.time()
            try:
                rag_res = self.pipeline.answer(question)
                ans_yes = rag_res["answer"]
                sources = rag_res.get("sources", [])
            except Exception as exc:
                ans_yes = f"ERROR: {exc}"
                sources = []
            t_yes = time.time() - t1

            aux_no = self._compute_aux_metrics(ans_no, expected_topics, [])
            aux_yes = self._compute_aux_metrics(ans_yes, expected_topics, sources)

            results.append({
                "question_id": q_id,
                "question": question,
                "topic": topic,
                "difficulty": difficulty,
                "answer_without_rag": ans_no,
                "answer_with_rag": ans_yes,
                "retrieved_papers": "; ".join(s.get("paper_title", "?") for s in sources),
                "retrieved_pages": "; ".join(str(s.get("page_number", "?")) for s in sources),
                "similarity_scores": "; ".join(f"{s.get('similarity_score', 0):.4f}" for s in sources),
                "top1_similarity": aux_yes["top1_similarity"],
                "num_chunks_retrieved": len(sources),
                "expected_topic_count": len(expected_topics),
                "expected_topic_hits_no_rag": aux_no["expected_topic_hits"],
                "expected_topic_hits_with_rag": aux_yes["expected_topic_hits"],
                "cites_source_in_answer": aux_yes["cites_source_in_answer"],
                "time_no_rag_s": round(t_no, 2),
                "time_with_rag_s": round(t_yes, 2),
                "relevance_score_without_rag": None,
                "relevance_score_with_rag": None,
                "retrieval_relevance_score": None,
                "correctness_score_without_rag": None,
                "correctness_score_with_rag": None,
                "grounding_score": None,
                "source_accuracy_score": None,
                "notes": "",
            })
        return pd.DataFrame(results)

    def evaluate_results(self, results_df: pd.DataFrame) -> pd.DataFrame:
        for col in [
            "relevance_score_without_rag",
            "relevance_score_with_rag",
            "retrieval_relevance_score",
            "correctness_score_without_rag",
            "correctness_score_with_rag",
            "grounding_score",
            "source_accuracy_score",
        ]:
            if col not in results_df.columns:
                results_df[col] = None
        return results_df

    @staticmethod
    def _format_blockquote(text: str, max_chars: int = 700) -> str:
        cleaned = str(text or "").strip()[:max_chars]
        if not cleaned:
            return "> *(empty)*"
        return "\n".join(f"> {line}" if line.strip() else ">" for line in cleaned.splitlines())

    def generate_report(self, results_df: pd.DataFrame, pipeline_info: dict[str, Any] | None = None) -> str:
        lines = [
            "# Evaluation Report: RAG vs No-RAG",
            "",
            f"- **Questions evaluated:** {len(results_df)}",
            "",
            "## Per-Question Results",
            "",
        ]
        for _, row in results_df.iterrows():
            lines.extend([
                f"### Question {row.get('question_id', '?')}: {row.get('question', '')}",
                self._format_blockquote(row.get("answer_without_rag", "")),
                "",
                self._format_blockquote(row.get("answer_with_rag", "")),
                "",
            ])
        return "\n".join(lines)

    def save_results(
        self,
        results_df: pd.DataFrame,
        report: str,
        csv_path: Path | str = EVALUATION_RESULTS_PATH,
        report_path: Path | str = EVALUATION_REPORT_PATH,
    ) -> None:
        ensure_directories()
        Path(csv_path).write_text("", encoding="utf-8") if False else results_df.to_csv(Path(csv_path), index=False, encoding="utf-8")
        Path(report_path).write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Multi-configuration comparison summary & report
# ---------------------------------------------------------------------------

def summarize_config_df(df: pd.DataFrame, label: str) -> dict[str, Any]:
    """Compute measured automatic metrics and any present human scores for one CSV."""
    errors = int(df["answer"].astype(str).str.startswith("ERROR:").sum()) if "answer" in df.columns else 0
    valid_df = df[~df["answer"].astype(str).str.startswith("ERROR:")] if "answer" in df.columns else df

    def _num_mean(col: str) -> float | None:
        if col not in valid_df.columns:
            return None
        s = pd.to_numeric(valid_df[col], errors="coerce").dropna()
        return round(float(s.mean()), 3) if not s.empty else None

    provider = str(df["provider"].iloc[0]) if "provider" in df.columns and len(df) else "unknown"
    model = str(df["model_name"].iloc[0]) if "model_name" in df.columns and len(df) else "unknown"
    mode = str(df["mode"].iloc[0]) if "mode" in df.columns and len(df) else "unknown"

    cite_rate = None
    if "cites_source_in_answer" in valid_df.columns and len(valid_df):
        cite_rate = round(float(valid_df["cites_source_in_answer"].astype(bool).mean()) * 100, 1)

    return {
        "config_label": label,
        "mode": mode,
        "provider": provider,
        "model_name": model,
        "total_questions": len(df),
        "successful_responses": len(valid_df),
        "errors": errors,
        # Automatic auxiliary metrics (measured)
        "avg_latency_s": _num_mean("total_latency_s"),
        "avg_top1_similarity": _num_mean("top1_similarity"),
        "avg_mean_similarity": _num_mean("mean_similarity"),
        "avg_topic_coverage_pct": _num_mean("expected_topic_coverage"),
        "citation_rate_pct": cite_rate,
        "avg_answer_words": _num_mean("answer_word_count"),
        # Manual human evaluation averages (None unless filled in CSV)
        "manual_relevance_avg": _num_mean("relevance_score"),
        "manual_correctness_avg": _num_mean("correctness_score"),
        "manual_grounding_avg": _num_mean("grounding_score"),
        "manual_source_accuracy_avg": _num_mean("source_accuracy_score"),
        "manual_overall_avg": _num_mean("overall_score"),
    }


def build_comparison_report(
    config_dfs: dict[str, pd.DataFrame],
    summary_csv: Path = COMPARISON_SUMMARY_CSV,
    report_md: Path = COMPARISON_REPORT_MD,
) -> tuple[pd.DataFrame, str]:
    """Generate comparison_summary.csv and evaluation_comparison_report.md from real CSVs."""
    ensure_directories()
    summary_rows = [summarize_config_df(df, label) for label, df in config_dfs.items()]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    lines = [
        "# RAG Evaluation & Provider Comparison Report",
        "",
        "This report compares measured results across configurations using the exact same",
        "15 evaluation questions, `sentence-transformers/all-MiniLM-L6-v2` embeddings,",
        f"NumPy cosine similarity, and Top-K={DEFAULT_TOP_K} retrieval settings.",
        "",
        "## 1. Automatic Auxiliary Metrics (Measured)",
        "",
        "| Configuration | Provider | Model | Success | Errors | Avg Latency (s) | Avg Top-1 Sim | Topic Coverage (%) | Citation Rate (%) | Avg Words |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for r in summary_rows:
        lines.append(
            f"| {r['config_label']} | {r['provider']} | `{r['model_name']}` | "
            f"{r['successful_responses']}/{r['total_questions']} | {r['errors']} | "
            f"{r['avg_latency_s']} | {r['avg_top1_similarity']} | "
            f"{r['avg_topic_coverage_pct']} | {r['citation_rate_pct']} | {r['avg_answer_words']} |"
        )

    lines.extend([
        "",
        "> **Important Distinction:** The table above shows *automatic auxiliary metrics* only "
        "(latency, cosine similarity, expected-keyword coverage, and source/page mention rate). "
        "They do not replace human evaluation of factual correctness or reasoning quality.",
        "",
        "## 2. Human-Assigned Quality Scores (1–5 Rubric)",
        "",
    ])

    has_any_manual = any(r["manual_overall_avg"] is not None or r["manual_correctness_avg"] is not None for r in summary_rows)
    if has_any_manual:
        lines.extend([
            "| Configuration | Relevance (1-5) | Correctness (1-5) | Grounding (1-5) | Source Accuracy (1-5) | Overall Avg (1-5) |",
            "|---|---|---|---|---|---|",
        ])
        for r in summary_rows:
            lines.append(
                f"| {r['config_label']} | {r['manual_relevance_avg']} | "
                f"{r['manual_correctness_avg']} | {r['manual_grounding_avg']} | "
                f"{r['manual_source_accuracy_avg']} | {r['manual_overall_avg']} |"
            )
    else:
        lines.extend([
            "> **Manual scores not yet filled in (left empty / NaN — never fabricated).**",
            "> To record human scores, open the separate CSVs in `evaluation/`:",
            "> - `evaluation/evaluation_results_no_rag.csv`",
            "> - `evaluation/evaluation_results_groq.csv`",
            "> - `evaluation/evaluation_results_gemini.csv`",
            "> Fill `relevance_score`, `correctness_score`, `grounding_score`, `source_accuracy_score`, and `overall_score` (1–5), then run:",
            "> `python evaluation.py --summarize`",
        ])

    lines.extend(["", "## 3. Measured Comparison Assessment", ""])

    rag_rows = [r for r in summary_rows if r["mode"] == "rag" and r["successful_responses"] > 0]
    if len(rag_rows) == 2:
        a, b = rag_rows[0], rag_rows[1]
        if a["manual_overall_avg"] is not None and b["manual_overall_avg"] is not None:
            winner = a if a["manual_overall_avg"] >= b["manual_overall_avg"] else b
            lines.append(
                f"- **Better-performing provider (human overall score):** `{winner['provider']}` "
                f"({winner['manual_overall_avg']}/5 vs "
                f"{b['manual_overall_avg'] if winner is a else a['manual_overall_avg']}/5)."
            )
        else:
            lines.append(
                "- **Human quality winner:** Pending manual 1–5 grading."
            )
        lines.append(
            f"- **Measured automatic comparison:** `{a['provider']}` vs `{b['provider']}` — "
            f"latency `{a['avg_latency_s']}s` vs `{b['avg_latency_s']}s`, "
            f"citation rate `{a['citation_rate_pct']}%` vs `{b['citation_rate_pct']}%`, "
            f"concept coverage `{a['avg_topic_coverage_pct']}%` vs `{b['avg_topic_coverage_pct']}%`."
        )
    elif len(rag_rows) == 1:
        only = rag_rows[0]
        lines.append(f"- Only `{only['provider']}` RAG results are currently available.")
    else:
        lines.append("- Insufficient successful RAG runs to compare providers yet.")

    lines.extend(["", "## 4. Side-by-Side Sample Outputs", ""])
    first_df = next(iter(config_dfs.values()))
    for idx in range(len(first_df)):
        q_id = first_df.iloc[idx].get("question_id", idx + 1)
        q_text = first_df.iloc[idx].get("question", "")
        lines.append(f"### Q{q_id}: {q_text}")
        for label, df in config_dfs.items():
            if idx < len(df):
                row = df.iloc[idx]
                lines.append(
                    f"**{label}** (`{row.get('model_name', '')}`, "
                    f"{row.get('total_latency_s', '?')}s, "
                    f"cites={row.get('cites_source_in_answer', False)}):"
                )
                lines.append(EvaluationRunner._format_blockquote(row.get("answer", ""), max_chars=500))
                if row.get("retrieved_papers"):
                    lines.append(f"*Sources:* {row.get('retrieved_papers')} (Pages: {row.get('retrieved_pages')})")
                lines.append("")
        lines.append("---")

    report_text = "\n".join(lines)
    report_md.write_text(report_text, encoding="utf-8")
    return summary_df, report_text


def run_or_load_config(
    key: str,
    mode: str,
    provider: str,
    label: str,
    overwrite: bool = False,
    delay_seconds: float = 0.8,
) -> pd.DataFrame:
    """Run one evaluation config or reuse its saved CSV if already present."""
    from rag_pipeline import RAGPipeline

    out_path = MODE_OUTPUT_PATHS[key]
    if out_path.exists() and not overwrite:
        print(f"Reusing existing results at {out_path} (pass --overwrite to re-run).")
        return pd.read_csv(out_path, encoding="utf-8")

    pipeline = RAGPipeline(provider=provider)
    runner = EvaluationRunner(pipeline)
    df = runner.run_single_config(mode=mode, config_label=label, delay_seconds=delay_seconds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved {label} results to {out_path}")
    return df


def summarize_existing(evaluation_dir: Path = EVALUATION_DIR) -> tuple[pd.DataFrame, Path]:
    """Read existing per-configuration CSVs without overwriting any CSV."""
    found: dict[str, pd.DataFrame] = {}
    labels = {
        "no_rag": "No-RAG Baseline",
        "groq": "RAG (Groq)",
        "gemini": "RAG (Gemini)",
    }
    for key, path in MODE_OUTPUT_PATHS.items():
        target = evaluation_dir / path.name
        if target.exists():
            found[labels[key]] = pd.read_csv(target, encoding="utf-8")
    if not found:
        raise FileNotFoundError("No evaluation result CSVs found in evaluation/.")
    summary_df, _ = build_comparison_report(
        found,
        summary_csv=evaluation_dir / COMPARISON_SUMMARY_CSV.name,
        report_md=evaluation_dir / COMPARISON_REPORT_MD.name,
    )
    print(f"Comparison summary saved to {evaluation_dir / COMPARISON_SUMMARY_CSV.name}")
    print(f"Comparison report saved to {evaluation_dir / COMPARISON_REPORT_MD.name}")
    return summary_df, evaluation_dir / COMPARISON_REPORT_MD.name


# ---------------------------------------------------------------------------
# Phase 5: Groq-only 15-question evaluation (No-RAG vs With-RAG)
# ---------------------------------------------------------------------------

def _sentence_split(text: str) -> list[str]:
    """Split generated answer into meaningful sentences (>= 20 chars) for faithfulness checks."""
    import re
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", str(text or "")) if len(s.strip()) >= 20]
    return parts if parts else ([str(text).strip()] if str(text or "").strip() else [])


def _clip01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _call_with_single_retry(fn, delay_on_retry: float = 4.0):
    """Run `fn()`; if transient 429/5xx/timeout/network error occurs, perform at most ONE retry."""
    import re

    try:
        return fn(), False, ""
    except Exception as exc:
        msg = str(exc)
        transient = any(tok in msg for tok in ("429", "HTTP 5", "timed out", "Timeout", "Network error"))
        if not transient:
            return None, False, msg
        wait_s = delay_on_retry
        m = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
        if m:
            wait_s = max(wait_s, float(m.group(1)) + 2.0)
        time.sleep(wait_s)
        try:
            return fn(), True, ""
        except Exception as exc2:
            return None, True, f"Initial: {msg} | Retry: {exc2}"


def run_groq_phase5_evaluation(
    delay_seconds: float = 1.5,
    top_k: int = DEFAULT_TOP_K,
    resume_only_failed: bool = False,
) -> dict[str, Any]:
    """
    Execute the 15-question Groq-only evaluation (Without RAG vs With RAG).

    Saves outputs to `evaluation/results/`:
      - groq_no_rag_results.csv
      - groq_rag_results.csv
      - groq_comparison_report.md
      - groq_evaluation_summary.json
    """
    import numpy as np
    from retriever import cosine_similarity

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from rag_pipeline import RAGPipeline

    results_dir = EVALUATION_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    no_rag_csv = results_dir / "groq_no_rag_results.csv"
    rag_csv = results_dir / "groq_rag_results.csv"
    report_md = results_dir / "groq_comparison_report.md"
    summary_json = results_dir / "groq_evaluation_summary.json"

    pipeline = RAGPipeline(provider="groq")
    runner = EvaluationRunner(pipeline)
    em = pipeline.embedding_manager
    questions = runner.questions
    total = len(questions)

    no_rag_rows: list[dict[str, Any]] = []
    rag_rows: list[dict[str, Any]] = []

    existing_no_rag: dict[int, dict[str, Any]] = {}
    existing_rag: dict[int, dict[str, Any]] = {}
    if resume_only_failed:
        if no_rag_csv.exists():
            for row in pd.read_csv(no_rag_csv, encoding="utf-8").to_dict("records"):
                if row.get("error_status") == "OK":
                    existing_no_rag[int(row["question_id"])] = row
        if rag_csv.exists():
            for row in pd.read_csv(rag_csv, encoding="utf-8").to_dict("records"):
                if row.get("error_status") == "OK":
                    existing_rag[int(row["question_id"])] = row

    print(f"\nRunning Groq-only Phase 5 evaluation across {total} questions (30 cases total)...")
    print(f"Model: {pipeline.get_pipeline_info()['llm_model']} | Top-K: {top_k} | Delay: {delay_seconds}s | Resume={resume_only_failed}\n")

    for idx, q_data in enumerate(questions, 1):
        q_id = q_data.get("id", idx)
        question = q_data["question"]
        topic = q_data.get("topic", "")
        difficulty = q_data.get("difficulty", "")
        expected_list = [str(t) for t in q_data.get("expected_topics", [])]
        expected_str = ", ".join(expected_list)
        expected_lower = [t.lower() for t in expected_list]

        q_vec = em.embed_query(question)
        ref_vec = em.embed_query(expected_str) if expected_str else q_vec

        # --- Condition A: Without RAG ---
        if int(q_id) in existing_no_rag:
            print(f"[{idx}/{total}] No-RAG -> REUSED OK (Q{q_id})")
            no_rag_rows.append(existing_no_rag[int(q_id)])
            ran_no = False
        else:
            ran_no = True
            print(f"[{idx}/{total}] No-RAG -> {question}")
            t0 = time.time()
            ans_no, retried_no, err_no = _call_with_single_retry(
                lambda: pipeline.answer_without_rag(question)
            )
            gen_lat_no = round(time.time() - t0, 3)

            if err_no or not ans_no:
                err_msg_no = err_no or "Empty answer returned"
                no_rag_rows.append({
                    "question_id": q_id,
                    "question": question,
                    "topic": topic,
                    "difficulty": difficulty,
                    "expected_answer": expected_str,
                    "generated_answer": f"ERROR: {err_msg_no}",
                    "retrieved_sources": "",
                    "retrieved_pages": "",
                    "similarity_scores": "",
                    "retrieval_latency_s": 0.0,
                    "generation_latency_s": gen_lat_no,
                    "total_latency_s": gen_lat_no,
                    "query_answer_cosine": None,
                    "expected_topic_hits": None,
                    "expected_topic_coverage_pct": None,
                    "auto_answer_relevance_1_5": None,
                    "auto_answer_correctness_1_5": None,
                    "human_relevance_score": None,
                    "human_correctness_score": None,
                    "error_status": "ERROR",
                    "error_message": err_msg_no,
                    "retry_attempted": retried_no,
                    "human_notes": "",
                })
            else:
                a_vec = em.embed_query(ans_no)
                sim_qa = float(cosine_similarity(q_vec, a_vec.reshape(1, -1))[0])
                sim_ref = float(cosine_similarity(ref_vec, a_vec.reshape(1, -1))[0])
                hits = sum(1 for kw in expected_lower if kw in ans_no.lower())
                topic_cov = hits / len(expected_lower) if expected_lower else 0.0
                auto_rel = round(1.0 + 4.0 * _clip01((sim_qa - 0.15) / 0.65), 2)
                auto_corr = round(
                    1.0 + 4.0 * (0.6 * topic_cov + 0.4 * _clip01((sim_ref - 0.15) / 0.65)),
                    2,
                )
                no_rag_rows.append({
                    "question_id": q_id,
                    "question": question,
                    "topic": topic,
                    "difficulty": difficulty,
                    "expected_answer": expected_str,
                    "generated_answer": ans_no,
                    "retrieved_sources": "",
                    "retrieved_pages": "",
                    "similarity_scores": "",
                    "retrieval_latency_s": 0.0,
                    "generation_latency_s": gen_lat_no,
                    "total_latency_s": gen_lat_no,
                    "query_answer_cosine": round(sim_qa, 4),
                    "expected_topic_hits": hits,
                    "expected_topic_coverage_pct": round(topic_cov * 100, 1),
                    "auto_answer_relevance_1_5": auto_rel,
                    "auto_answer_correctness_1_5": auto_corr,
                    "human_relevance_score": None,
                    "human_correctness_score": None,
                    "error_status": "OK",
                    "error_message": "",
                    "retry_attempted": retried_no,
                    "human_notes": "",
                })

            time.sleep(delay_seconds)

        # --- Condition B: With RAG ---
        if int(q_id) in existing_rag:
            print(f"[{idx}/{total}] With-RAG -> REUSED OK (Q{q_id})")
            rag_rows.append(existing_rag[int(q_id)])
            continue

        print(f"[{idx}/{total}] With-RAG -> {question}")
        rag_res, retried_rag, err_rag = _call_with_single_retry(
            lambda: pipeline.answer(question, top_k=top_k)
        )
        if err_rag or not rag_res or not str(rag_res.get("answer", "")).strip():
            err_msg_rag = err_rag or "Empty answer returned"
            rag_rows.append({
                "question_id": q_id,
                "question": question,
                "topic": topic,
                "difficulty": difficulty,
                "expected_answer": expected_str,
                "generated_answer": f"ERROR: {err_msg_rag}",
                "retrieved_sources": "",
                "retrieved_pages": "",
                "similarity_scores": "",
                "retrieval_latency_s": 0.0,
                "generation_latency_s": 0.0,
                "total_latency_s": 0.0,
                "query_answer_cosine": None,
                "expected_topic_hits": None,
                "expected_topic_coverage_pct": None,
                "mean_topk_similarity": None,
                "mean_sentence_support_sim": None,
                "has_valid_citation": None,
                "auto_answer_relevance_1_5": None,
                "auto_answer_correctness_1_5": None,
                "auto_faithfulness_1_5": None,
                "auto_context_relevance_1_5": None,
                "human_relevance_score": None,
                "human_correctness_score": None,
                "human_faithfulness_score": None,
                "human_context_relevance_score": None,
                "error_status": "ERROR",
                "error_message": err_msg_rag,
                "retry_attempted": retried_rag,
                "human_notes": "",
            })
        else:
            ans_rag = str(rag_res["answer"]).strip()
            sources = rag_res.get("sources", [])
            ret_lat = float(rag_res.get("retrieval_time_s", 0.0))
            gen_lat = float(rag_res.get("generation_time_s", 0.0))
            tot_lat = round(ret_lat + gen_lat, 3)

            a_vec = em.embed_query(ans_rag)
            sim_qa = float(cosine_similarity(q_vec, a_vec.reshape(1, -1))[0])
            sim_ref = float(cosine_similarity(ref_vec, a_vec.reshape(1, -1))[0])
            hits = sum(1 for kw in expected_lower if kw in ans_rag.lower())
            topic_cov = hits / len(expected_lower) if expected_lower else 0.0

            # Context relevance from real retrieved Top-K scores + concept coverage in chunks
            sims = [float(s.get("similarity_score", 0.0)) for s in sources]
            mean_topk = sum(sims) / len(sims) if sims else 0.0
            ctx_text_all = " ".join(str(s.get("chunk_text", "")) for s in sources).lower()
            ctx_hits = sum(1 for kw in expected_lower if kw in ctx_text_all)
            ctx_topic_cov = ctx_hits / len(expected_lower) if expected_lower else 0.0

            # Faithfulness: support of answer sentences against retrieved chunks + citation validity
            sentences = _sentence_split(ans_rag)
            if sentences and sources:
                sent_vecs = em.embed_texts(sentences)
                chunk_vecs = em.embed_texts([str(s.get("chunk_text", "")) for s in sources])
                support_sims = [
                    float(np.max(cosine_similarity(sv, chunk_vecs)))
                    for sv in sent_vecs
                ]
                mean_support = sum(support_sims) / len(support_sims)
            else:
                mean_support = 0.0

            ans_lower = ans_rag.lower()
            has_valid_citation = bool(sources) and (
                any(
                    str(s.get("paper_title", "")).lower()[:18] in ans_lower
                    for s in sources
                    if s.get("paper_title")
                )
                or ("page" in ans_lower)
            )

            auto_rel = round(1.0 + 4.0 * _clip01((sim_qa - 0.15) / 0.65), 2)
            auto_corr = round(
                1.0 + 4.0 * (0.6 * topic_cov + 0.4 * _clip01((sim_ref - 0.15) / 0.65)),
                2,
            )
            auto_ctx_rel = round(
                1.0 + 4.0 * (0.6 * _clip01((mean_topk - 0.20) / 0.50) + 0.4 * ctx_topic_cov),
                2,
            )
            auto_faith = round(
                1.0
                + 4.0
                * (
                    0.75 * _clip01((mean_support - 0.25) / 0.50)
                    + 0.25 * (1.0 if has_valid_citation else 0.0)
                ),
                2,
            )

            rag_rows.append({
                "question_id": q_id,
                "question": question,
                "topic": topic,
                "difficulty": difficulty,
                "expected_answer": expected_str,
                "generated_answer": ans_rag,
                "retrieved_sources": "; ".join(s.get("paper_title", "?") for s in sources),
                "retrieved_pages": "; ".join(str(s.get("page_number", "?")) for s in sources),
                "similarity_scores": "; ".join(f"{s.get('similarity_score', 0):.4f}" for s in sources),
                "retrieval_latency_s": round(ret_lat, 3),
                "generation_latency_s": round(gen_lat, 3),
                "total_latency_s": tot_lat,
                "query_answer_cosine": round(sim_qa, 4),
                "expected_topic_hits": hits,
                "expected_topic_coverage_pct": round(topic_cov * 100, 1),
                "mean_topk_similarity": round(mean_topk, 4),
                "mean_sentence_support_sim": round(mean_support, 4),
                "has_valid_citation": has_valid_citation,
                "auto_answer_relevance_1_5": auto_rel,
                "auto_answer_correctness_1_5": auto_corr,
                "auto_faithfulness_1_5": auto_faith,
                "auto_context_relevance_1_5": auto_ctx_rel,
                "human_relevance_score": None,
                "human_correctness_score": None,
                "human_faithfulness_score": None,
                "human_context_relevance_score": None,
                "error_status": "OK",
                "error_message": "",
                "retry_attempted": retried_rag,
                "human_notes": "",
            })

        if idx < total:
            time.sleep(delay_seconds)

    df_no = pd.DataFrame(no_rag_rows)
    df_rag = pd.DataFrame(rag_rows)
    df_no.to_csv(no_rag_csv, index=False, encoding="utf-8")
    df_rag.to_csv(rag_csv, index=False, encoding="utf-8")

    ok_no = df_no[df_no["error_status"] == "OK"]
    ok_rag = df_rag[df_rag["error_status"] == "OK"]

    def _avg(df_sub: pd.DataFrame, col: str) -> float | None:
        if df_sub.empty or col not in df_sub.columns:
            return None
        vals = pd.to_numeric(df_sub[col], errors="coerce").dropna()
        return round(float(vals.mean()), 3) if not vals.empty else None

    summary = {
        "provider": "groq",
        "model": pipeline.get_pipeline_info()["llm_model"],
        "embedding_model": pipeline.get_pipeline_info()["embedding_model"],
        "top_k": top_k,
        "total_questions": total,
        "total_cases": len(df_no) + len(df_rag),
        "no_rag": {
            "success_count": int(len(ok_no)),
            "error_count": int((df_no["error_status"] != "OK").sum()),
            "avg_generation_latency_s": _avg(ok_no, "generation_latency_s"),
            "avg_topic_coverage_pct": _avg(ok_no, "expected_topic_coverage_pct"),
            "auto_answer_relevance_avg_1_5": _avg(ok_no, "auto_answer_relevance_1_5"),
            "auto_answer_correctness_avg_1_5": _avg(ok_no, "auto_answer_correctness_1_5"),
        },
        "rag": {
            "success_count": int(len(ok_rag)),
            "error_count": int((df_rag["error_status"] != "OK").sum()),
            "avg_retrieval_latency_s": _avg(ok_rag, "retrieval_latency_s"),
            "avg_generation_latency_s": _avg(ok_rag, "generation_latency_s"),
            "avg_total_latency_s": _avg(ok_rag, "total_latency_s"),
            "avg_topic_coverage_pct": _avg(ok_rag, "expected_topic_coverage_pct"),
            "avg_mean_topk_similarity": _avg(ok_rag, "mean_topk_similarity"),
            "citation_rate_pct": round(float(ok_rag["has_valid_citation"].astype(bool).mean()) * 100, 1) if not ok_rag.empty else None,
            "auto_answer_relevance_avg_1_5": _avg(ok_rag, "auto_answer_relevance_1_5"),
            "auto_answer_correctness_avg_1_5": _avg(ok_rag, "auto_answer_correctness_1_5"),
            "auto_faithfulness_avg_1_5": _avg(ok_rag, "auto_faithfulness_1_5"),
            "auto_context_relevance_avg_1_5": _avg(ok_rag, "auto_context_relevance_1_5"),
        },
        "scoring_note": "All auto_* scores are deterministic embedding/keyword formulas, NOT human judgments. human_* columns are left empty for manual grading.",
        "files": {
            "no_rag_csv": str(no_rag_csv),
            "rag_csv": str(rag_csv),
            "comparison_report_md": str(report_md),
            "summary_json": str(summary_json),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build comparison report
    md_lines = [
        "# Groq-Only RAG Evaluation Comparison Report",
        "",
        f"- **Provider:** `groq` | **Model:** `{summary['model']}`",
        f"- **Embedding Model:** `{summary['embedding_model']}` (`384`-dim) | **Top-K:** `{top_k}`",
        f"- **Dataset:** `30` papers (`1,367` chunks) | **Questions:** `{total}` (`30` total cases)",
        "",
        "## 1. Automated Evaluation Summary (Not Human Judgments)",
        "",
        "> **Transparency Note:** `auto_*` scores (1–5 scale) are deterministic automated metrics computed using `all-MiniLM-L6-v2` NumPy cosine similarity, expected-concept keyword recall, and retrieved-chunk sentence support. `human_*` columns in the CSVs are left empty (`NaN`) for manual inspection.",
        "",
        "| Metric | Without RAG (Groq) | With RAG (Groq) |",
        "|---|---|---|",
        f"| Successful Cases | {summary['no_rag']['success_count']}/{total} | {summary['rag']['success_count']}/{total} |",
        f"| Failed Cases | {summary['no_rag']['error_count']} | {summary['rag']['error_count']} |",
        f"| Avg Retrieval Latency (s) | 0.0 | {summary['rag']['avg_retrieval_latency_s']} |",
        f"| Avg Generation Latency (s) | {summary['no_rag']['avg_generation_latency_s']} | {summary['rag']['avg_generation_latency_s']} |",
        f"| Avg Total Latency (s) | {summary['no_rag']['avg_generation_latency_s']} | {summary['rag']['avg_total_latency_s']} |",
        f"| Expected Concept Coverage (%) | {summary['no_rag']['avg_topic_coverage_pct']}% | {summary['rag']['avg_topic_coverage_pct']}% |",
        f"| Auto Answer Relevance (1–5) | {summary['no_rag']['auto_answer_relevance_avg_1_5']} | {summary['rag']['auto_answer_relevance_avg_1_5']} |",
        f"| Auto Answer Correctness (1–5) | {summary['no_rag']['auto_answer_correctness_avg_1_5']} | {summary['rag']['auto_answer_correctness_avg_1_5']} |",
        f"| Auto Faithfulness (1–5) | N/A | {summary['rag']['auto_faithfulness_avg_1_5']} |",
        f"| Auto Context Relevance (1–5) | N/A | {summary['rag']['auto_context_relevance_avg_1_5']} |",
        f"| Valid Source/Page Citation Rate (%) | N/A | {summary['rag']['citation_rate_pct']}% |",
        "",
        "## 2. Automated Scoring Formulas",
        "",
        "- `auto_answer_relevance_1_5 = 1 + 4 * clip((cos(question, answer) - 0.15) / 0.65, 0, 1)`",
        "- `auto_answer_correctness_1_5 = 1 + 4 * (0.6 * expected_topic_coverage + 0.4 * clip((cos(expected_topics, answer) - 0.15) / 0.65, 0, 1))`",
        "- `auto_context_relevance_1_5 = 1 + 4 * (0.6 * clip((mean_topk_sim - 0.20) / 0.50, 0, 1) + 0.4 * context_topic_coverage)`",
        "- `auto_faithfulness_1_5 = 1 + 4 * (0.75 * clip((mean_sentence_support_sim - 0.25) / 0.50, 0, 1) + 0.25 * has_valid_citation)`",
        "",
        "## 3. Side-by-Side Per-Question Results",
        "",
    ]

    for i in range(total):
        r_no = df_no.iloc[i]
        r_rag = df_rag.iloc[i]
        md_lines.extend([
            f"### Q{r_no['question_id']}: {r_no['question']} (`{r_no['topic']}`, `{r_no['difficulty']}`)",
            f"- **Without RAG:** status=`{r_no['error_status']}`, latency=`{r_no['generation_latency_s']}s`, "
            f"auto_rel=`{r_no['auto_answer_relevance_1_5']}`, auto_corr=`{r_no['auto_answer_correctness_1_5']}`, "
            f"topic_cov=`{r_no['expected_topic_coverage_pct']}%`",
            EvaluationRunner._format_blockquote(r_no["generated_answer"], max_chars=450),
            "",
            f"- **With RAG:** status=`{r_rag['error_status']}`, retrieval=`{r_rag['retrieval_latency_s']}s`, "
            f"generation=`{r_rag['generation_latency_s']}s`, auto_rel=`{r_rag['auto_answer_relevance_1_5']}`, "
            f"auto_corr=`{r_rag['auto_answer_correctness_1_5']}`, auto_faith=`{r_rag['auto_faithfulness_1_5']}`, "
            f"auto_ctx=`{r_rag['auto_context_relevance_1_5']}`",
            f"- **Retrieved Sources:** {r_rag['retrieved_sources']} (Pages: {r_rag['retrieved_pages']})",
            EvaluationRunner._format_blockquote(r_rag["generated_answer"], max_chars=450),
            "",
            "---",
        ])

    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nPhase 5 Groq evaluation complete!\n  {no_rag_csv}\n  {rag_csv}\n  {report_md}\n  {summary_json}")
    return summary
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate No-RAG vs Groq RAG vs Gemini RAG.")
    parser.add_argument(
        "--groq-phase5",
        action="store_true",
        help="Run the 15-question Groq-only No-RAG vs With-RAG evaluation into evaluation/results/.",
    )
    parser.add_argument(
        "--resume-failed",
        action="store_true",
        help="Reuse existing OK rows and re-run only failed rows in --groq-phase5.",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Run No-RAG baseline, RAG (Groq), and RAG (Gemini) and generate comparison report.",
    )
    parser.add_argument("--mode", choices=["no_rag", "rag"], default="rag")
    parser.add_argument("--provider", choices=["groq", "gemini"], default="groq")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing per-config CSV.")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay (seconds) between API requests.")
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Rebuild comparison report from existing CSVs without running API calls.",
    )
    args = parser.parse_args()

    if args.groq_phase5:
        run_groq_phase5_evaluation(
            delay_seconds=args.delay,
            resume_only_failed=args.resume_failed,
        )
        sys.exit(0)

    if args.summarize:
        summarize_existing()
        sys.exit(0)

    if args.compare_all:
        dfs = {
            "No-RAG Baseline": run_or_load_config("no_rag", "no_rag", "groq", "No-RAG Baseline", overwrite=args.overwrite, delay_seconds=args.delay),
            "RAG (Groq)": run_or_load_config("groq", "rag", "groq", "RAG (Groq)", overwrite=args.overwrite, delay_seconds=args.delay),
            "RAG (Gemini)": run_or_load_config("gemini", "rag", "gemini", "RAG (Gemini)", overwrite=args.overwrite, delay_seconds=args.delay),
        }
        build_comparison_report(dfs)
        print(f"\nComparison report ready: {COMPARISON_REPORT_MD}")
    else:
        key = "no_rag" if args.mode == "no_rag" else args.provider
        label = "No-RAG Baseline" if args.mode == "no_rag" else f"RAG ({args.provider.capitalize()})"
        run_or_load_config(key, args.mode, args.provider, label, overwrite=args.overwrite, delay_seconds=args.delay)
        summarize_existing()
