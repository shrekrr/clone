"""
retrieval/aggregator.py — Deterministic numeric aggregation over chunks.

NO LLM calls here. All arithmetic is done in Python.
The generator receives the pre-computed result + source pages for citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import mean

from src.types import AggResult, Chunk
from src.retrieval.metadata_store import MetadataStore

# ── Numeric extraction patterns (priority order) ──────────────────────────────
# Each entry: (compiled_regex, field_label, confidence)
# The first pattern that matches in a chunk wins for that chunk.
_NAMED_PATTERNS: list[tuple[re.Pattern, str, float]] = [
    # Ending / closing balance
    (re.compile(
        r'(?:ending|closing|end(?:ing)?\s+of\s+(?:month|period)?)\s*balance'
        r'[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "ending_balance", 1.0),

    # Beginning / opening balance
    (re.compile(
        r'(?:beginning|opening|start(?:ing)?)\s*balance[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "beginning_balance", 0.9),

    # Total deposits
    (re.compile(
        r'total\s+(?:deposits?|credits?)[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "total_deposits", 1.0),

    # Total withdrawals / debits
    (re.compile(
        r'total\s+(?:withdrawals?|debits?)[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "total_withdrawals", 1.0),

    # Gross pay / earnings
    (re.compile(
        r'gross\s+(?:pay|earnings?|wages?|income)[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "gross_pay", 1.0),

    # Net pay
    (re.compile(
        r'net\s+(?:pay|earnings?|wages?)[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "net_pay", 0.9),

    # Federal / state wages (W-2)
    (re.compile(
        r'(?:federal|state)\s+wages[\s:$,]*([0-9,]+\.?\d*)',
        re.I,
    ), "wages", 0.9),

    # Monthly income / salary
    (re.compile(
        r'(?:monthly|annual)\s+(?:income|salary|earnings?)[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "income", 0.85),

    # Credit limit
    (re.compile(
        r'credit\s+limit[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "credit_limit", 0.9),

    # Balance due / amount due
    (re.compile(
        r'(?:balance|amount)\s+due[\s:$]*([0-9,]+\.?\d*)',
        re.I,
    ), "balance_due", 0.85),
]

# Generic dollar-amount fallback: matches "$1,234.56" or "1,234.56" when near
# a currency word.
_DOLLAR_PATTERN = re.compile(r'\$\s*([0-9]{1,3}(?:,\d{3})*(?:\.\d{2})?)')

# ── Extraction helpers ────────────────────────────────────────────────────────

@dataclass
class _Extraction:
    value: float
    label: str
    confidence: float
    page_index: int
    instance_id: str


def _extract_value(chunk: Chunk) -> _Extraction | None:
    """Try named patterns first, fall back to first generic dollar amount."""
    for pattern, label, conf in _NAMED_PATTERNS:
        m = pattern.search(chunk.text)
        if m:
            raw = m.group(1).replace(",", "")
            try:
                return _Extraction(
                    value=float(raw),
                    label=label,
                    confidence=conf,
                    page_index=chunk.page_index,
                    instance_id=chunk.doc_instance_id or f"page_{chunk.page_index}",
                )
            except ValueError:
                continue

    # Generic dollar amount fallback
    matches = _DOLLAR_PATTERN.findall(chunk.text)
    if matches:
        try:
            return _Extraction(
                value=float(matches[0].replace(",", "")),
                label="dollar_amount",
                confidence=0.4,
                page_index=chunk.page_index,
                instance_id=chunk.doc_instance_id or f"page_{chunk.page_index}",
            )
        except ValueError:
            pass

    return None


def _group_by_instance(extractions: list[_Extraction]) -> dict[str, _Extraction]:
    """
    Group by doc_instance_id, keeping the highest-confidence extraction per group.
    This ensures each physical document (e.g. one bank statement) contributes only
    one number to the aggregation, even if multiple chunks cover the same page.
    """
    best: dict[str, _Extraction] = {}
    for ext in extractions:
        key = ext.instance_id
        if key not in best or ext.confidence > best[key].confidence:
            best[key] = ext
    return best


# ── Public API ────────────────────────────────────────────────────────────────

def compute(
    doc_type: str,
    agg_op: str,
    metadata_store: MetadataStore,
) -> AggResult:
    """
    Pull all chunks for *doc_type*, extract numeric values, apply *agg_op*.

    Parameters
    ----------
    doc_type:
        The canonical doc_type string (e.g. "bank_stmt_checking").
    agg_op:
        One of: sum | max | min | avg | count
    metadata_store:
        Fully loaded MetadataStore.

    Returns
    -------
    AggResult with the computed value, source pages, and confidence.
    Raises ValueError if no numeric data could be extracted.
    """
    chunks = metadata_store.get_by_doc_type(doc_type)
    if not chunks:
        return AggResult(
            value=0,
            agg_op=agg_op,
            doc_type=doc_type,
            note=f"No chunks found for doc_type='{doc_type}'",
            extraction_confidence=0.0,
        )

    # Extract one numeric value per chunk
    raw_extractions: list[_Extraction] = []
    for chunk in chunks:
        ext = _extract_value(chunk)
        if ext is not None:
            raw_extractions.append(ext)

    if not raw_extractions:
        return AggResult(
            value=0,
            agg_op=agg_op,
            doc_type=doc_type,
            source_pages=[c.page_index for c in chunks],
            note="Could not extract numeric values from any chunk",
            extraction_confidence=0.0,
        )

    # Deduplicate by instance (one number per physical document)
    grouped = _group_by_instance(raw_extractions)
    instance_extractions = list(grouped.values())
    values = [e.value for e in instance_extractions]

    # Apply aggregation
    if agg_op == "sum":
        result_value: float = sum(values)
    elif agg_op == "max":
        result_value = max(values)
    elif agg_op == "min":
        result_value = min(values)
    elif agg_op == "avg":
        result_value = mean(values)
    elif agg_op == "count":
        result_value = float(len(instance_extractions))
    else:
        raise ValueError(f"Unknown agg_op: '{agg_op}'")

    avg_confidence = sum(e.confidence for e in instance_extractions) / len(instance_extractions)
    source_pages = sorted({e.page_index for e in instance_extractions})
    source_instances = sorted({e.instance_id for e in instance_extractions})

    # Map back to Chunk objects for the pipeline
    page_set = set(source_pages)
    source_chunks = [c for c in chunks if c.page_index in page_set]

    note = (
        f"{agg_op.upper()} of {len(instance_extractions)} "
        f"'{instance_extractions[0].label}' values across {doc_type}"
    )

    return AggResult(
        value=result_value,
        agg_op=agg_op,
        doc_type=doc_type,
        source_pages=source_pages,
        source_instances=source_instances,
        source_chunks=source_chunks,
        extraction_confidence=avg_confidence,
        note=note,
    )
