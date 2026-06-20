"""
query/disambiguator.py — Resolve duplicate/near-duplicate chunks of the same doc_type.

Given a list of candidate chunks (all same doc_type), picks the "winner"
based on date (most recent first) or falls back to page order.
Returns a full DisambiguationResult with an exclusion note for the prompt.
"""
from __future__ import annotations

import re
from datetime import datetime

from src.types import Chunk, DisambiguationResult

# ── Date parsing ─────────────────────────────────────────────────────────────

_DATE_FORMATS = [
    "%Y-%m-%d",          # ISO
    "%m/%d/%Y",          # US
    "%m-%d-%Y",
    "%d/%m/%Y",          # EU (less common in US mortgage docs)
    "%B %d, %Y",         # August 7, 2023
    "%b %d, %Y",         # Aug 7, 2023
    "%B %Y",             # August 2023  (statement period)
    "%b %Y",             # Aug 2023
    "%Y",                # tax year
]

# Patterns to pull a date string out of free text when chunk.date is missing.
_DATE_IN_TEXT_PATTERNS = [
    re.compile(
        r'(?:statement\s+(?:period|date|end(?:ing)?)?'
        r'|pay\s+date|pay\s+period\s+end|period\s+ending?|as\s+of)'
        r'\s*:?\s*'
        r'(\d{1,2}/\d{1,2}/\d{2,4}|\w+ \d{1,2},?\s*\d{4}|\w+ \d{4})',
        re.I,
    ),
    re.compile(
        r'\b(\d{1,2}/\d{1,2}/\d{4})\b',   # bare date anywhere in text
    ),
]


def _parse_date(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    s = date_str.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _extract_date_from_text(text: str) -> datetime | None:
    """Try to find a date in raw chunk text as a fallback."""
    for pat in _DATE_IN_TEXT_PATTERNS:
        m = pat.search(text)
        if m:
            dt = _parse_date(m.group(1))
            if dt:
                return dt
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def resolve(
    chunks: list[Chunk],
    wants_most_recent: bool = True,
) -> DisambiguationResult:
    """
    Pick the best chunk from a list of candidates of the same doc_type.

    Strategy
    --------
    1. Parse ``chunk.date`` for each candidate.
    2. If that fails, try to extract a date from chunk text.
    3. Sort by date (descending for most_recent, ascending for oldest).
    4. If no dates are parseable, fall back to page_index sort (descending
       for most_recent) and flag LOW confidence.

    Parameters
    ----------
    chunks:
        All candidate chunks — typically all chunks of a given doc_type.
    wants_most_recent:
        True (default) → newest first.
        False → oldest first (for "earliest" / "first" questions).

    Returns
    -------
    DisambiguationResult with the winning Chunk and an exclusion note.
    """
    if not chunks:
        raise ValueError("disambiguator.resolve() called with empty chunk list")

    if len(chunks) == 1:
        return DisambiguationResult(
            winner=chunks[0],
            excluded_count=0,
            exclusion_note="Only one instance found.",
            confidence=1.0,
            date_parsed=chunks[0].date,
        )

    # ── Annotate with parsed dates ────────────────────────────────────────────
    annotated: list[tuple[Chunk, datetime | None]] = []
    for chunk in chunks:
        dt = _parse_date(chunk.date)
        if dt is None:
            dt = _extract_date_from_text(chunk.text)
        annotated.append((chunk, dt))

    has_dates = any(dt is not None for _, dt in annotated)

    if has_dates:
        # Sort: put None dates at the end (low confidence)
        def _sort_key(item: tuple[Chunk, datetime | None]):
            chunk, dt = item
            if dt is None:
                # Send dateless chunks to the end regardless of direction
                return (1, datetime.min, chunk.page_index)
            return (0, dt, chunk.page_index)

        annotated.sort(key=_sort_key, reverse=wants_most_recent)
        confidence = 0.9
        strategy = "date"
    else:
        # No dates at all → fall back to page_index order
        annotated.sort(key=lambda x: x[0].page_index, reverse=wants_most_recent)
        confidence = 0.55
        strategy = "page_order"

    winner_chunk, winner_dt = annotated[0]
    excluded = len(annotated) - 1

    # ── Build exclusion note ──────────────────────────────────────────────────
    direction = "most recent" if wants_most_recent else "earliest"
    date_label = (
        winner_dt.strftime("%Y-%m-%d") if winner_dt else "unknown date"
    )

    if strategy == "date":
        note = (
            f"{excluded} other {winner_chunk.doc_type} instance(s) found; "
            f"{direction} is dated {date_label} (page {winner_chunk.page_index})."
        )
    else:
        note = (
            f"{excluded} other {winner_chunk.doc_type} instance(s) found; "
            f"no parseable dates — selected {direction} by page order "
            f"(page {winner_chunk.page_index}). Confidence: LOW."
        )

    return DisambiguationResult(
        winner=winner_chunk,
        excluded_count=excluded,
        exclusion_note=note,
        confidence=confidence,
        date_parsed=winner_dt.strftime("%Y-%m-%d") if winner_dt else None,
    )
