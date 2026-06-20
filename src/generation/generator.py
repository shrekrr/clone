"""
generation/generator.py — Gemini LLM call + JSON parsing.

Single entry point: generate() / format_agg_answer()
- One LLM call per question on the generative path.
- Zero LLM calls on the pure aggregation path (format_agg_answer uses
  a template unless the caller opts into narrative mode).
- Retries once on malformed JSON before returning a safe fallback.
"""
from __future__ import annotations

import json
import re

import google.generativeai as genai

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.generation.prompts import build_prompt
from src.types import AggResult, Chunk

# ── Initialise Gemini client ──────────────────────────────────────────────────

if not GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY is not set. Add it to your .env file."
    )

genai.configure(api_key=GEMINI_API_KEY)

_generation_config = genai.GenerationConfig(
    temperature=0.0,          # deterministic — we need exact citations
    top_p=1.0,
    max_output_tokens=1024,
)

_model = genai.GenerativeModel(
    model_name=GEMINI_MODEL,
    generation_config=_generation_config,
)

# ── JSON extraction helper ────────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)

_EXPECTED_KEYS = {"answer", "evidence_pages", "reasoning_note"}

_SAFE_FALLBACK = {
    "answer": "Not in file",
    "evidence_pages": [],
    "reasoning_note": "parse_error",
}


def _parse_json(text: str) -> dict | None:
    """
    Try to extract a valid JSON object from the model's raw response.
    Handles:
    - Bare JSON
    - JSON wrapped in markdown code fences
    """
    # Strip fences if present
    fence_match = _JSON_FENCE_RE.search(text)
    candidate = fence_match.group(1).strip() if fence_match else text.strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Last-ditch: find the first { ... } block
        brace_start = candidate.find("{")
        brace_end = candidate.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            try:
                parsed = json.loads(candidate[brace_start: brace_end + 1])
            except json.JSONDecodeError:
                return None
        else:
            return None

    # Validate schema
    if not isinstance(parsed, dict):
        return None
    if "answer" not in parsed:
        return None

    # Normalise missing keys
    parsed.setdefault("evidence_pages", [])
    parsed.setdefault("reasoning_note", "")

    # Ensure evidence_pages is a list of ints
    raw_pages = parsed["evidence_pages"]
    if isinstance(raw_pages, list):
        parsed["evidence_pages"] = [
            int(p) for p in raw_pages if str(p).isdigit() or isinstance(p, int)
        ]
    else:
        parsed["evidence_pages"] = []

    return parsed


def _call_gemini(prompt: str) -> str:
    """Call Gemini and return the raw text response."""
    response = _model.generate_content(prompt)
    return response.text or ""


# ── Public API ────────────────────────────────────────────────────────────────

def generate(
    kind: str,
    question: str,
    chunks: list[Chunk],
    agg_result: AggResult | None = None,
    disambiguation_note: str = "",
) -> dict:
    """
    Build a prompt, call Gemini, parse JSON output.

    Returns a dict with keys: answer, evidence_pages, reasoning_note.
    Falls back to the safe "Not in file" response if JSON cannot be parsed
    after one retry.

    Parameters
    ----------
    kind:
        Routing kind — forwarded to prompts.build_prompt().
    question:
        Original user question.
    chunks:
        Already-retrieved evidence chunks.
    agg_result:
        For aggregation paths — the pre-computed AggResult.
    disambiguation_note:
        For duplicate paths — exclusion note from disambiguator.
    """
    prompt = build_prompt(
        kind=kind,
        question=question,
        context_chunks=chunks,
        agg_result=agg_result,
        disambiguation_note=disambiguation_note,
    )

    raw = _call_gemini(prompt)
    parsed = _parse_json(raw)

    if parsed is not None:
        return parsed

    # ── Retry once with an explicit JSON reminder ─────────────────────────────
    retry_prompt = (
        prompt
        + "\n\n[SYSTEM] Your previous response was not valid JSON. "
        "Respond with ONLY a JSON object matching this schema exactly:\n"
        '{"answer": "...", "evidence_pages": [...], "reasoning_note": "..."}'
    )
    raw2 = _call_gemini(retry_prompt)
    parsed2 = _parse_json(raw2)

    return parsed2 if parsed2 is not None else dict(_SAFE_FALLBACK)


def format_agg_answer(agg_result: AggResult, question: str) -> dict:
    """
    Format a deterministic aggregation result WITHOUT calling the LLM.

    Used when agg_result.extraction_confidence is high enough that we
    trust the number and just need a clean string representation.

    Falls through to generate() for narrative formatting only when
    the question asks for a sentence rather than a number.
    """
    value = agg_result.value
    op = agg_result.agg_op

    # Format the value
    if op == "count":
        formatted = str(int(value))
    else:
        formatted = f"${value:,.2f}" if value >= 1 else f"{value:.4f}"

    answer = f"{formatted}"

    # Add a brief context phrase so the answer reads naturally
    op_labels = {
        "sum": "total",
        "max": "largest",
        "min": "smallest",
        "avg": "average",
        "count": "count",
    }
    label = op_labels.get(op, op)
    note = f"Deterministic {label} of {agg_result.doc_type}: {agg_result.note}"

    return {
        "answer": answer,
        "evidence_pages": agg_result.source_pages,
        "reasoning_note": note,
    }
