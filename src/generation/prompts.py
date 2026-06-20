"""
generation/prompts.py — Build LLM prompts per routing kind.

All prompts share the same strict system instruction:
  - Answer ONLY from provided context
  - Cite page numbers for every fact
  - If answer is absent → "Not in file"
  - Respond in valid JSON only

The per-kind sections inject the right evidence shape so the LLM
never has to do arithmetic or guess which document is authoritative.
"""
from __future__ import annotations

from src.types import AggResult, Chunk

# ── Shared system instruction ─────────────────────────────────────────────────

_SYSTEM = """\
You are a precise mortgage document analyst. Your ONLY job is to answer the \
question using the context passages provided below.

STRICT RULES — follow all of them, no exceptions:
1. Answer ONLY using the text in the provided context. Do NOT use any outside \
knowledge.
2. Cite the page number(s) from which every fact is drawn. Every factual claim \
must have a corresponding page citation.
3. If the answer cannot be found in the provided context, respond with exactly \
the string "Not in file" (no explanation, no guessing).
4. Respond with valid JSON only — no markdown fences, no preamble. \
The JSON schema is:
   {
     "answer": "<your answer as a concise string>",
     "evidence_pages": [<integer page numbers, 0-indexed>],
     "reasoning_note": "<one sentence explaining how you derived the answer>"
   }
5. Do not fabricate citations. Only include page numbers that appear in the \
context passages below.
"""

# ── Context formatting helpers ────────────────────────────────────────────────

def _format_chunks(chunks: list[Chunk], label_prefix: str = "") -> str:
    """Render chunks as numbered context blocks for the prompt."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        label = f"{label_prefix}[Context {i}]" if label_prefix else f"[Context {i}]"
        meta = (
            f"page={chunk.page_index} | "
            f"doc_type={chunk.doc_type} | "
            f"instance={chunk.doc_instance_id or 'N/A'} | "
            f"date={chunk.date or 'N/A'}"
        )
        parts.append(f"{label}\n{meta}\n{chunk.text.strip()}")
    return "\n\n".join(parts)


def _format_chart_data(chunk: Chunk) -> str:
    if not chunk.chart_data:
        return ""
    rows = "\n".join(f"  {row.get('label','?')}: {row.get('value','?')}"
                     for row in chunk.chart_data)
    return f"\n[Chart data for page {chunk.page_index}]\n{rows}"


# ── Per-kind prompt builders ──────────────────────────────────────────────────

def build_prompt(
    kind: str,
    question: str,
    context_chunks: list[Chunk],
    agg_result: AggResult | None = None,
    disambiguation_note: str = "",
) -> str:
    """
    Assemble the full prompt for the LLM.

    Parameters
    ----------
    kind:
        Routing kind (lookup, aggregation, counting, multi_hop,
        duplicate, comparison, plot_reading, unanswerable_candidate).
    question:
        The original user question.
    context_chunks:
        The already-retrieved chunks to include as context.
        For the aggregation path this is the source_chunks from AggResult.
    agg_result:
        Populated for aggregation/counting paths. The LLM is given the
        pre-computed value and only asked to narrate/format it — NOT recompute.
    disambiguation_note:
        Human-readable note from the disambiguator (e.g. "8 other checking
        statements found; most recent is dated 2023-08-07").
    """
    if kind in ("aggregation", "counting"):
        return _prompt_aggregation(question, context_chunks, agg_result)
    elif kind == "multi_hop":
        return _prompt_multi_hop(question, context_chunks)
    elif kind == "duplicate":
        return _prompt_duplicate(question, context_chunks, disambiguation_note)
    elif kind == "plot_reading":
        return _prompt_plot(question, context_chunks)
    else:
        # lookup | comparison | unanswerable_candidate | comparison → general
        return _prompt_lookup(question, context_chunks)


# ── Specific prompt templates ─────────────────────────────────────────────────

def _prompt_lookup(question: str, chunks: list[Chunk]) -> str:
    context = _format_chunks(chunks)
    return f"""{_SYSTEM}

QUESTION: {question}

CONTEXT:
{context}

Remember: respond with valid JSON only.
"""


def _prompt_aggregation(
    question: str,
    chunks: list[Chunk],
    agg_result: AggResult | None,
) -> str:
    context = _format_chunks(chunks)

    if agg_result:
        computed_block = (
            f"\n[PRE-COMPUTED RESULT — do NOT recalculate]\n"
            f"Operation : {agg_result.agg_op.upper()}\n"
            f"Document  : {agg_result.doc_type}\n"
            f"Value     : {agg_result.value:,.2f}\n"
            f"Sources   : pages {agg_result.source_pages}, "
            f"instances {agg_result.source_instances}\n"
            f"Note      : {agg_result.note}\n"
            f"\nYour job: use the pre-computed value above verbatim in your "
            f"answer. Format it appropriately for the question. "
            f"Cite all source pages listed.\n"
        )
    else:
        computed_block = ""

    return f"""{_SYSTEM}
{computed_block}
QUESTION: {question}

CONTEXT (supporting pages for citation):
{context}

Remember: respond with valid JSON only.
"""


def _prompt_multi_hop(question: str, chunks: list[Chunk]) -> str:
    # Label chunks by their doc_type so the LLM can cross-reference explicitly
    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        label = (
            f"[Context {i} | {chunk.doc_type} | "
            f"instance={chunk.doc_instance_id or 'N/A'} | "
            f"page={chunk.page_index} | date={chunk.date or 'N/A'}]"
        )
        parts.append(f"{label}\n{chunk.text.strip()}")
    context = "\n\n".join(parts)

    return f"""{_SYSTEM}

NOTE: This question requires reconciling information across multiple document \
types. Each context passage is labeled with its document type and instance. \
Compare or combine the relevant fields explicitly.

QUESTION: {question}

CONTEXT:
{context}

Remember: respond with valid JSON only.
"""


def _prompt_duplicate(
    question: str,
    chunks: list[Chunk],
    disambiguation_note: str,
) -> str:
    context = _format_chunks(chunks)
    note_block = (
        f"\n[DISAMBIGUATION NOTE]\n{disambiguation_note}\n"
        if disambiguation_note
        else ""
    )

    return f"""{_SYSTEM}
{note_block}
NOTE: The context below has already been filtered to the most relevant \
document instance. Answer based on this instance only.

QUESTION: {question}

CONTEXT:
{context}

Remember: respond with valid JSON only.
"""


def _prompt_plot(question: str, chunks: list[Chunk]) -> str:
    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        base = (
            f"[Context {i} | page={chunk.page_index} | "
            f"doc_type={chunk.doc_type} | has_chart={chunk.has_chart}]"
        )
        body = chunk.text.strip()
        chart = _format_chart_data(chunk)
        parts.append(f"{base}\n{body}{chart}")
    context = "\n\n".join(parts)

    return f"""{_SYSTEM}

NOTE: This question may refer to a chart, graph, or visual element. \
If structured chart data is provided above (labeled [Chart data]), \
use it to answer precisely. If only text is available, answer based on \
any chart descriptions or numeric series visible in the text.

QUESTION: {question}

CONTEXT:
{context}

Remember: respond with valid JSON only.
"""
