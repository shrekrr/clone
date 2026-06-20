"""
query/router.py — Question classifier (regex/keyword, no ML).

Classifies an incoming question into a routing kind and extracts
metadata (agg_op, doc_type_hint, wants_most_recent) that the pipeline
uses to choose its retrieval strategy.
"""
from __future__ import annotations

import re

from src.types import RouteResult

# ── Doc-type keyword map ──────────────────────────────────────────────────────
# Maps regex patterns → canonical doc_type string understood by metadata_store.
DOC_TYPE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r'\b(checking\s+statement|checking\s+account|checking)\b', re.I), "bank_stmt_checking"),
    (re.compile(r'\b(savings\s+statement|savings\s+account|savings)\b', re.I), "bank_stmt_savings"),
    (re.compile(r'\b(pay\s*stub|paystub|pay\s*check|paycheck|payroll)\b', re.I), "paystub"),
    (re.compile(r'\b(w[\-\s]?2|w2\s+form|wage\s+statement)\b', re.I), "w2"),
    (re.compile(r'\b(1099|1099[\-\s]?[a-z]+)\b', re.I), "1099"),
    (re.compile(r'\b(1040|tax\s+return|federal\s+return)\b', re.I), "tax_return"),
    (re.compile(r'\b(credit\s+report|credit\s+score|fico)\b', re.I), "credit_report"),
    (re.compile(r'\b(closing\s+disclosure|cd\b|loan\s+estimate)\b', re.I), "closing_disclosure"),
    (re.compile(r'\b(1003|urla|loan\s+application)\b', re.I), "loan_application"),
    (re.compile(r'\b(bank\s+statement|account\s+statement)\b', re.I), "bank_stmt_checking"),
]

# ── Aggregation patterns ──────────────────────────────────────────────────────
_AGG_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r'\b(total|sum|add\s+up|combined|overall|aggregate)\b', re.I), "sum"),
    (re.compile(r'\b(largest|biggest|highest|maximum|max|most)\b', re.I), "max"),
    (re.compile(r'\b(smallest|lowest|minimum|min|least)\b', re.I), "min"),
    (re.compile(r'\b(average|mean|avg)\b', re.I), "avg"),
]

_COUNT_PATTERN = re.compile(
    r'\b(how\s+many|count|number\s+of|total\s+number|tally)\b', re.I
)
_ACROSS_ALL_PATTERN = re.compile(
    r'\b(across\s+all|all\s+statements?|all\s+documents?|over\s+all|throughout)\b', re.I
)

# ── Other routing patterns ────────────────────────────────────────────────────
_PLOT_PATTERN = re.compile(
    r'\b(chart|graph|plot|bar|peak|trend|visual|histogram|figure|diagram)\b', re.I
)
_MULTI_HOP_PATTERN = re.compile(
    r'\b(both|reconcile|compare|match|discrepan|cross[\s\-]?check|consistent|agree)\b', re.I
)
_DUPLICATE_PATTERN = re.compile(
    r'\b(most\s+recent|latest|current|newest|last\s+month|most\s+current)\b', re.I
)
_COMPARISON_PATTERN = re.compile(
    r'\b(higher|lower|more\s+than|less\s+than|differ|versus|vs\.?|greater|exceed|below)\b', re.I
)
_UNANSWERABLE_PATTERN = re.compile(
    r'\b(is\s+it\s+possible|could\s+it|hypothetical|if\s+\w+\s+were|what\s+if|would\s+it)\b', re.I
)


def _extract_doc_type_hints(question: str) -> list[str]:
    """Return all matching doc_type strings from the question (deduped, ordered)."""
    seen: set[str] = set()
    hints: list[str] = []
    for pattern, doc_type in DOC_TYPE_PATTERNS:
        if pattern.search(question) and doc_type not in seen:
            seen.add(doc_type)
            hints.append(doc_type)
    return hints


def classify(question: str) -> RouteResult:
    """
    Classify a question into a routing kind.

    Evaluation order (first match wins):
      plot_reading > aggregation > counting > multi_hop > duplicate >
      comparison > unanswerable_candidate > lookup
    """
    doc_type_hints = _extract_doc_type_hints(question)
    doc_type_hint = doc_type_hints[0] if doc_type_hints else None

    # 1. Plot / chart questions
    if _PLOT_PATTERN.search(question):
        return RouteResult(
            kind="plot_reading",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.9,
        )

    # 2. Aggregation (sum / max / min / avg)
    for pattern, agg_op in _AGG_PATTERNS:
        if pattern.search(question) or _ACROSS_ALL_PATTERN.search(question):
            if pattern.search(question):
                return RouteResult(
                    kind="aggregation",
                    agg_op=agg_op,
                    doc_type_hint=doc_type_hint,
                    doc_type_hints=doc_type_hints,
                    confidence=0.9,
                )

    # Check across-all even without explicit agg word → default to sum
    if _ACROSS_ALL_PATTERN.search(question):
        return RouteResult(
            kind="aggregation",
            agg_op="sum",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.8,
        )

    # 3. Counting
    if _COUNT_PATTERN.search(question):
        return RouteResult(
            kind="counting",
            agg_op="count",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.9,
        )

    # 4. Multi-hop (cross-document): needs the reconcile/compare signal AND ≥2 doc types
    if _MULTI_HOP_PATTERN.search(question) and len(doc_type_hints) >= 2:
        return RouteResult(
            kind="multi_hop",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.85,
        )

    # Also route as multi_hop if the question clearly involves two doc types without the keyword
    if len(doc_type_hints) >= 2:
        return RouteResult(
            kind="multi_hop",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.75,
        )

    # 5. Duplicate / recency disambiguation
    if _DUPLICATE_PATTERN.search(question):
        return RouteResult(
            kind="duplicate",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            wants_most_recent=True,
            confidence=0.9,
        )

    # 6. Comparison
    if _COMPARISON_PATTERN.search(question):
        return RouteResult(
            kind="comparison",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.8,
        )

    # 7. Unanswerable candidate
    if _UNANSWERABLE_PATTERN.search(question):
        return RouteResult(
            kind="unanswerable_candidate",
            doc_type_hint=doc_type_hint,
            doc_type_hints=doc_type_hints,
            confidence=0.7,
        )

    # 8. Default: lookup
    return RouteResult(
        kind="lookup",
        doc_type_hint=doc_type_hint,
        doc_type_hints=doc_type_hints,
        confidence=0.7,
    )
