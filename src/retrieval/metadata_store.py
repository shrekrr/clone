"""
retrieval/metadata_store.py — In-memory metadata store for chunks.

Loaded once at pipeline startup from a list of chunk dicts.
Provides fast lookup by chunk_id, doc_type, and date ranges.
No external dependencies (pure Python).
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterator

from src.types import Chunk


class MetadataStore:
    """
    Thread-unsafe but fast in-memory store for chunk metadata.

    Usage
    -----
    store = MetadataStore()
    store.load(chunk_dicts)          # list[dict] from chunks.json
    chunks = store.get_by_doc_type("paystub")
    """

    def __init__(self) -> None:
        self._by_id: dict[str, Chunk] = {}
        self._by_doc_type: dict[str, list[Chunk]] = {}

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(self, chunk_dicts: list[dict]) -> None:
        """Bulk-load chunks from a list of raw dicts (e.g. parsed from chunks.json)."""
        for d in chunk_dicts:
            try:
                chunk = Chunk.from_dict(d)
            except (KeyError, TypeError) as exc:
                # Graceful degradation: skip malformed chunks, don't crash.
                print(f"[MetadataStore] Skipping malformed chunk: {exc} — {d}")
                continue
            self._by_id[chunk.chunk_id] = chunk
            self._by_doc_type.setdefault(chunk.doc_type, []).append(chunk)

    def add(self, chunk: Chunk) -> None:
        """Add a single Chunk (useful for tests and incremental updates)."""
        self._by_id[chunk.chunk_id] = chunk
        self._by_doc_type.setdefault(chunk.doc_type, []).append(chunk)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def get_by_id(self, chunk_id: str) -> Chunk | None:
        """Return the chunk with the given id, or None if not found."""
        return self._by_id.get(chunk_id)

    def get_by_doc_type(self, doc_type: str) -> list[Chunk]:
        """Return all chunks whose doc_type matches exactly."""
        return list(self._by_doc_type.get(doc_type, []))

    def all_chunks(self) -> list[Chunk]:
        """Return every loaded chunk."""
        return list(self._by_id.values())

    def all_doc_types(self) -> list[str]:
        """Return the unique doc_types seen in the store."""
        return list(self._by_doc_type.keys())

    def filter(
        self,
        doc_type: str | None = None,
        date_range: tuple[str, str] | None = None,
    ) -> list[Chunk]:
        """
        Filter chunks by doc_type and/or date range.

        Parameters
        ----------
        doc_type:
            If given, only return chunks whose doc_type matches.
        date_range:
            A (start_iso, end_iso) tuple.  Only chunks whose ``date``
            field parses to a date within [start, end] are included.
            Chunks with unparseable / missing dates are always excluded
            when a range is specified.
        """
        chunks: Iterator[Chunk]
        if doc_type is not None:
            chunks = iter(self.get_by_doc_type(doc_type))
        else:
            chunks = iter(self.all_chunks())

        if date_range is None:
            return list(chunks)

        start_str, end_str = date_range
        start_dt = _parse_date_loose(start_str)
        end_dt = _parse_date_loose(end_str)

        result: list[Chunk] = []
        for chunk in chunks:
            chunk_dt = _parse_date_loose(chunk.date) if chunk.date else None
            if chunk_dt is None:
                continue
            if start_dt and chunk_dt < start_dt:
                continue
            if end_dt and chunk_dt > end_dt:
                continue
            result.append(chunk)
        return result

    def __len__(self) -> int:
        return len(self._by_id)

    def __repr__(self) -> str:
        return (
            f"MetadataStore(chunks={len(self._by_id)}, "
            f"doc_types={list(self._by_doc_type.keys())})"
        )


# ── Date parsing helper ───────────────────────────────────────────────────────

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%B %Y",      # "August 2023"
    "%b %Y",      # "Aug 2023"
    "%Y",
]


def _parse_date_loose(date_str: str | None) -> datetime | None:
    """Try multiple date formats; return None if none match."""
    if not date_str:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    return None
