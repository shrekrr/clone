"""
pipeline.py — Orchestrator: question → AnswerObject.

Routes each question through the correct retrieval strategy,
calls generation, then validates with the verifier.

Usage
-----
from src.pipeline import Pipeline

pipeline = Pipeline("data/sample/pkg_000024")
answer = pipeline.answer("What is the borrower's gross monthly income?")
print(answer.to_dict())
"""
from __future__ import annotations

import json
from pathlib import Path

from src.evidence import verifier
from src.generation import generator
from src.query import disambiguator, router
from src.retrieval import aggregator
from src.retrieval.metadata_store import MetadataStore
from src.retrieval.vector_store import VectorStore
from src.types import AnswerObject, RouteResult


class Pipeline:
    """
    End-to-end QnA pipeline.

    Parameters
    ----------
    package_dir:
        Path to the package directory.  Expected layout:
          <package_dir>/
            chunks.json        — list of chunk dicts (see types.Chunk)
            faiss.index        — FAISS index file built by upstream
            chunk_id_map.json  — (optional) list of chunk_ids in FAISS row order
    """

    def __init__(self, package_dir: str | Path) -> None:
        pkg = Path(package_dir)
        if not pkg.exists():
            raise FileNotFoundError(f"Package directory not found: {pkg}")

        # ── Load metadata ─────────────────────────────────────────────────────
        chunks_path = pkg / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"chunks.json not found in {pkg}")

        with open(chunks_path, encoding="utf-8") as f:
            chunk_dicts: list[dict] = json.load(f)

        self.metadata_store = MetadataStore()
        self.metadata_store.load(chunk_dicts)

        # ── Load vector store ─────────────────────────────────────────────────
        self.vector_store = VectorStore()

        faiss_path = pkg / "faiss.index"
        if faiss_path.exists():
            id_map_path = pkg / "chunk_id_map.json"
            self.vector_store.load(
                index_path=faiss_path,
                metadata_store=self.metadata_store,
                chunk_id_map_path=id_map_path if id_map_path.exists() else None,
            )
        else:
            # Fallback: build index from inline embeddings in chunks.json
            # (useful for testing when upstream hasn't written faiss.index yet)
            from src.types import Chunk
            chunks_with_emb = [
                Chunk.from_dict(d) for d in chunk_dicts if d.get("embedding")
            ]
            if chunks_with_emb:
                self.vector_store.load_from_embeddings(
                    chunks_with_emb, self.metadata_store
                )
            else:
                print(
                    "[Pipeline] WARNING: No faiss.index and no inline embeddings. "
                    "Semantic search will not work — only aggregation/metadata paths "
                    "will function correctly."
                )

    # ── Main entry point ──────────────────────────────────────────────────────

    def answer(self, question: str, question_id: str | None = None) -> AnswerObject:
        """
        Answer a natural-language question and return a fully-populated AnswerObject.

        Routing branches
        ----------------
        aggregation / counting  → aggregator (deterministic) → format_agg_answer
        duplicate               → metadata_store → disambiguator → generate
        multi_hop               → vector_store (x2 by doc_type) → generate
        lookup / comparison     → vector_store → generate
        plot_reading            → vector_store → generate
        unanswerable_candidate  → vector_store → generate
        """
        route: RouteResult = router.classify(question)

        # ── Branch: aggregation / counting ────────────────────────────────────
        if route.kind in ("aggregation", "counting"):
            doc_type = route.doc_type_hint or "unknown"
            agg_op = route.agg_op or ("count" if route.kind == "counting" else "sum")

            agg_result = aggregator.compute(doc_type, agg_op, self.metadata_store)

            if agg_result.extraction_confidence == 0.0:
                # No numeric data found → fall through to LLM lookup
                return self._llm_lookup(question, route, question_id)

            gen_out = generator.format_agg_answer(agg_result, question)
            chunks_fed = agg_result.source_chunks
            scores = [1.0] * max(len(chunks_fed), 1)

            answer_obj = verifier.check(
                route_result=route,
                chunks_fed=chunks_fed,
                gen_output=gen_out,
                similarity_scores=scores,
                is_deterministic=True,
            )

        # ── Branch: duplicate / recency ───────────────────────────────────────
        elif route.kind == "duplicate":
            doc_type = route.doc_type_hint
            if doc_type:
                candidates = self.metadata_store.get_by_doc_type(doc_type)
            else:
                candidates = self.metadata_store.all_chunks()

            if not candidates:
                return _not_in_file(question, route, question_id,
                                    note="No matching chunks for doc_type.")

            dis = disambiguator.resolve(candidates, wants_most_recent=route.wants_most_recent)
            chunks_fed = [dis.winner]
            scores = [dis.confidence]

            gen_out = generator.generate(
                kind=route.kind,
                question=question,
                chunks=chunks_fed,
                disambiguation_note=dis.exclusion_note,
            )
            answer_obj = verifier.check(
                route_result=route,
                chunks_fed=chunks_fed,
                gen_output=gen_out,
                similarity_scores=scores,
            )

        # ── Branch: multi_hop ─────────────────────────────────────────────────
        elif route.kind == "multi_hop":
            hints = route.doc_type_hints[:2]  # at most two doc types

            if not self.vector_store.is_loaded():
                return _not_in_file(question, route, question_id,
                                    note="Vector store not loaded.")

            chunks_and_scores: list[tuple] = []
            for hint in hints:
                results = self.vector_store.search(question, k=5, doc_type_filter=hint)
                chunks_and_scores.extend(results)

            # If doc_type hints are absent, fall back to plain search
            if not chunks_and_scores:
                chunks_and_scores = self.vector_store.search(question, k=10)

            if not chunks_and_scores:
                return _not_in_file(question, route, question_id)

            chunks_fed = [c for c, _ in chunks_and_scores]
            scores = [s for _, s in chunks_and_scores]

            gen_out = generator.generate(route.kind, question, chunks_fed)
            answer_obj = verifier.check(route, chunks_fed, gen_out, scores)

        # ── Default: lookup / comparison / plot_reading / other ───────────────
        else:
            answer_obj = self._llm_lookup(question, route, question_id)
            # Set id/question before early return
            answer_obj.id = question_id
            answer_obj.question = question
            answer_obj.kind_routed_as = route.kind
            return answer_obj

        # Stamp common fields
        answer_obj.id = question_id
        answer_obj.question = question
        answer_obj.kind_routed_as = route.kind
        return answer_obj

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _llm_lookup(
        self,
        question: str,
        route: RouteResult,
        question_id: str | None,
    ) -> AnswerObject:
        """Generic vector search → LLM generate → verify path."""
        if not self.vector_store.is_loaded():
            obj = _not_in_file(question, route, question_id,
                               note="Vector store not loaded.")
            obj.kind_routed_as = route.kind
            return obj

        doc_filter = route.doc_type_hint if route.doc_type_hint else None
        results = self.vector_store.search(question, k=5, doc_type_filter=doc_filter)

        # If filtered search returns nothing, retry without filter
        if not results and doc_filter:
            results = self.vector_store.search(question, k=5)

        if not results:
            obj = _not_in_file(question, route, question_id)
            obj.kind_routed_as = route.kind
            return obj

        chunks_fed = [c for c, _ in results]
        scores = [s for _, s in results]

        gen_out = generator.generate(route.kind, question, chunks_fed)
        answer_obj = verifier.check(route, chunks_fed, gen_out, scores)
        answer_obj.id = question_id
        answer_obj.question = question
        answer_obj.kind_routed_as = route.kind
        return answer_obj


# ── Utility ───────────────────────────────────────────────────────────────────

def _not_in_file(
    question: str,
    route: RouteResult,
    question_id: str | None,
    note: str = "",
) -> AnswerObject:
    return AnswerObject(
        answer="Not in file",
        answer_type="unanswerable",
        evidence_pages=[],
        confidence=0.0,
        kind_routed_as=route.kind,
        question=question,
        id=question_id,
        checked=[route.doc_type_hint or "unknown"],
        reasoning_note=note or "No relevant context found.",
    )
