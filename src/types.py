"""
Shared type definitions for the QnA layer.
All inter-module data is passed as instances of these dataclasses
so that interfaces stay explicit and type-checkable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """Represents a single chunk produced by the upstream pipeline."""
    chunk_id: str
    text: str
    page_index: int
    doc_type: str = "unknown"
    doc_instance_id: str | None = None
    date: str | None = None
    embedding: Any = None          # numpy array – may be None if not stored inline
    has_chart: bool = False
    chart_data: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(
            chunk_id=d["chunk_id"],
            text=d.get("text", ""),
            page_index=d.get("page_index", 0),
            doc_type=d.get("doc_type", "unknown"),
            doc_instance_id=d.get("doc_instance_id"),
            date=d.get("date"),
            embedding=d.get("embedding"),
            has_chart=d.get("has_chart", False),
            chart_data=d.get("chart_data") or [],
        )

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "page_index": self.page_index,
            "doc_type": self.doc_type,
            "doc_instance_id": self.doc_instance_id,
            "date": self.date,
            "has_chart": self.has_chart,
            "chart_data": self.chart_data,
            # embedding intentionally omitted – too large for serialisation
        }


@dataclass
class RouteResult:
    """Output of query/router.py – determines which retrieval strategy to use."""
    kind: str                        # lookup|aggregation|counting|multi_hop|duplicate|comparison|plot_reading|unanswerable_candidate
    agg_op: str | None = None        # sum|max|min|count|avg
    doc_type_hint: str | None = None
    doc_type_hints: list[str] = field(default_factory=list)  # for multi_hop (up to 2)
    wants_most_recent: bool = False
    confidence: float = 1.0


@dataclass
class AggResult:
    """Output of retrieval/aggregator.py – a deterministically computed value."""
    value: float | int
    agg_op: str
    doc_type: str
    source_pages: list[int] = field(default_factory=list)
    source_instances: list[str] = field(default_factory=list)
    source_chunks: list[Chunk] = field(default_factory=list)
    extraction_confidence: float = 1.0
    note: str = ""


@dataclass
class DisambiguationResult:
    """Output of query/disambiguator.py – the winning chunk after dedup."""
    winner: Chunk
    excluded_count: int = 0
    exclusion_note: str = ""
    confidence: float = 1.0
    date_parsed: str | None = None


@dataclass
class AnswerObject:
    """Final output of the pipeline – matches PRD §3.7 output schema."""
    answer: str
    answer_type: str = "string"       # string|currency|number|date|count|percent|page|unanswerable
    evidence_pages: list[int] = field(default_factory=list)
    confidence: float = 0.0
    kind_routed_as: str = ""
    question: str = ""
    id: str | None = None
    checked: list[str] = field(default_factory=list)
    reasoning_note: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "answer_type": self.answer_type,
            "evidence_pages": self.evidence_pages,
            "confidence": round(self.confidence, 4),
            "kind_routed_as": self.kind_routed_as,
            "checked": self.checked,
            "reasoning_note": self.reasoning_note,
        }
