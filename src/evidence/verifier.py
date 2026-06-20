"""
evidence/verifier.py — Confidence gate + citation hallucination check.

Three jobs:
  1. Zero-retrieval gate: if top similarity < threshold → skip LLM entirely
  2. Citation consistency: every page claimed must be in the fed chunks
  3. Composite confidence score
"""
from __future__ import annotations

from src.config import (
    CONFIDENCE_BOOST_DETERMINISTIC,
    CONFIDENCE_PENALTY_HALLUCINATED_CITATION,
    CONFIDENCE_PENALTY_UNKNOWN_DOC_TYPE,
    SIMILARITY_THRESHOLD,
)
from src.types import AnswerObject, Chunk, RouteResult


def check(
    route_result: RouteResult,
    chunks_fed: list[Chunk],
    gen_output: dict,
    similarity_scores: list[float],
    is_deterministic: bool = False,
) -> AnswerObject:
    """
    Validate generation output and produce a final AnswerObject.

    Parameters
    ----------
    route_result:
        The RouteResult from the router (for kind/doc_type info).
    chunks_fed:
        The exact chunks that were passed to the generator.
    gen_output:
        Raw dict from generator.generate() or generator.format_agg_answer().
        Expected keys: answer, evidence_pages, reasoning_note.
    similarity_scores:
        Similarity scores (0–1) for each chunk in chunks_fed.
        For the deterministic aggregation path pass [1.0] * len(chunks_fed).
    is_deterministic:
        True when the answer came from the aggregator (no LLM arithmetic).

    Returns
    -------
    A fully-populated AnswerObject ready for the caller.
    """
    answer: str = gen_output.get("answer", "Not in file") or "Not in file"
    claimed_pages: list[int] = gen_output.get("evidence_pages", []) or []
    reasoning_note: str = gen_output.get("reasoning_note", "") or ""

    # Pages actually present in the chunks we fed
    fed_pages: set[int] = {c.page_index for c in chunks_fed}
    checked_doc_types: list[str] = sorted({c.doc_type for c in chunks_fed})

    # ── 1. Zero-retrieval gate ────────────────────────────────────────────────
    max_score = max(similarity_scores) if similarity_scores else 0.0

    if not is_deterministic and max_score < SIMILARITY_THRESHOLD:
        return AnswerObject(
            answer="Not in file",
            answer_type="unanswerable",
            evidence_pages=[],
            confidence=0.0,
            kind_routed_as=route_result.kind,
            checked=checked_doc_types,
            reasoning_note=(
                f"Top similarity score {max_score:.3f} below threshold "
                f"{SIMILARITY_THRESHOLD}. No relevant context found."
            ),
        )

    # ── 2. Citation consistency check ────────────────────────────────────────
    hallucinated_pages = [p for p in claimed_pages if p not in fed_pages]
    has_hallucination = bool(hallucinated_pages)

    if has_hallucination:
        # Strip hallucinated pages; if nothing valid remains, downgrade answer
        valid_pages = [p for p in claimed_pages if p in fed_pages]
        if not valid_pages and answer != "Not in file":
            answer = "Not in file"
            reasoning_note = (
                f"Hallucinated citation(s) detected (pages {hallucinated_pages} "
                f"not in retrieved context). Answer downgraded to 'Not in file'."
            )
            claimed_pages = []
        else:
            claimed_pages = valid_pages
            reasoning_note = (
                f"{reasoning_note} [Warning: {len(hallucinated_pages)} "
                f"hallucinated page(s) removed: {hallucinated_pages}]"
            )

    # ── 3. Composite confidence score ─────────────────────────────────────────
    #   Base: normalised top similarity (or 1.0 for deterministic)
    if is_deterministic:
        base_confidence = 1.0
    else:
        base_confidence = min(max_score, 1.0)

    confidence = base_confidence

    if is_deterministic:
        confidence = min(confidence + CONFIDENCE_BOOST_DETERMINISTIC, 1.0)

    if has_hallucination:
        confidence = max(confidence + CONFIDENCE_PENALTY_HALLUCINATED_CITATION, 0.0)

    # Penalise if the winning chunk's doc_type is unknown (low metadata quality)
    if chunks_fed and chunks_fed[0].doc_type == "unknown":
        confidence = max(confidence + CONFIDENCE_PENALTY_UNKNOWN_DOC_TYPE, 0.0)

    # Penalise if dates were missing during disambiguation (route confidence)
    if route_result.confidence < 0.65:
        confidence = max(confidence - 0.10, 0.0)

    # ── 4. Determine answer_type ──────────────────────────────────────────────
    answer_type = _infer_answer_type(answer, route_result.kind)

    return AnswerObject(
        answer=answer,
        answer_type=answer_type,
        evidence_pages=sorted(set(claimed_pages)),
        confidence=round(confidence, 4),
        kind_routed_as=route_result.kind,
        checked=checked_doc_types,
        reasoning_note=reasoning_note,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_answer_type(answer: str, kind: str) -> str:
    """Heuristically infer the answer_type for the output schema."""
    if answer == "Not in file":
        return "unanswerable"
    if kind in ("aggregation", "counting"):
        # Currency vs count
        if "$" in answer or any(c.isdigit() for c in answer):
            return "currency" if "$" in answer else "number"
        return "number"
    if kind == "counting":
        return "count"
    # Try to detect currency
    if answer.lstrip().startswith("$") or _looks_like_currency(answer):
        return "currency"
    # Detect date
    if _looks_like_date(answer):
        return "date"
    # Detect plain number
    try:
        float(answer.replace(",", "").replace("$", "").strip())
        return "number"
    except ValueError:
        pass
    return "string"


import re as _re

_CURRENCY_RE = _re.compile(r'^\$?\s*[\d,]+(\.\d{2})?$')
_DATE_RE = _re.compile(r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b|\b\d{4}\b')


def _looks_like_currency(s: str) -> bool:
    return bool(_CURRENCY_RE.match(s.strip()))


def _looks_like_date(s: str) -> bool:
    return bool(_DATE_RE.search(s.strip()))
