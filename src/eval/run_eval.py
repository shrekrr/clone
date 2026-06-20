"""
eval/run_eval.py — Run all questions in qa.json through the pipeline and report.

Usage
-----
python -m src.eval.run_eval --package data/sample/pkg_000024
python -m src.eval.run_eval --package data/sample/pkg_000024 --output results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from tabulate import tabulate

from src.eval.scorer import ScoreResult, score_answer
from src.pipeline import Pipeline


def run(package_dir: str, output_path: str | None = None) -> None:
    pkg = Path(package_dir)
    qa_path = pkg / "qa.json"
    if not qa_path.exists():
        print(f"[run_eval] ERROR: qa.json not found at {qa_path}", file=sys.stderr)
        sys.exit(1)

    with open(qa_path, encoding="utf-8") as f:
        qa_items: list[dict] = json.load(f)

    print(f"[run_eval] Loading pipeline from {pkg} …")
    pipeline = Pipeline(package_dir)
    print(f"[run_eval] Running {len(qa_items)} questions …\n")

    results: list[ScoreResult] = []
    raw_outputs: list[dict] = []

    for item in qa_items:
        qid = item.get("id", "?")
        question = item.get("question", "")
        try:
            answer_obj = pipeline.answer(question, question_id=str(qid))
        except Exception as exc:
            print(f"  [ERROR] q={qid}: {exc}")
            answer_obj_dict = {
                "id": qid, "question": question,
                "answer": "Not in file", "evidence_pages": [],
                "confidence": 0.0, "kind_routed_as": "error",
            }
        else:
            answer_obj_dict = answer_obj.to_dict()

        score = score_answer(answer_obj_dict, item)
        results.append(score)
        raw_outputs.append({"input": item, "output": answer_obj_dict, "score": score.__dict__})

        status = "✓" if score.answer_match else "✗"
        print(
            f"  [{status}] [{score.kind:12s}] [{score.difficulty:6s}] "
            f"Q{qid}: {question[:60]}"
        )

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    _print_summary(results)

    # ── Save raw results ──────────────────────────────────────────────────────
    out_path = Path(output_path) if output_path else pkg / "eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(raw_outputs, f, indent=2, default=str)
    print(f"\n[run_eval] Results saved to {out_path}")


def _print_summary(results: list[ScoreResult]) -> None:
    total = len(results)
    if total == 0:
        print("No results to summarise.")
        return

    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    overall_acc = sum(r.answer_match for r in results) / total
    ans_acc = (
        sum(r.answer_match for r in answerable) / len(answerable)
        if answerable else 0.0
    )
    unans_acc = (
        sum(r.answer_match for r in unanswerable) / len(unanswerable)
        if unanswerable else 0.0
    )
    false_nif = sum(r.false_not_in_file for r in answerable)
    false_conf = sum(r.false_confident for r in unanswerable)
    avg_cit_recall = (
        sum(r.citation_recall for r in answerable) / len(answerable)
        if answerable else 0.0
    )

    print("\n" + "═" * 64)
    print("  EVALUATION SUMMARY")
    print("═" * 64)
    print(f"  Total questions      : {total}")
    print(f"  Overall accuracy     : {overall_acc:.1%}")
    print(f"  Answerable accuracy  : {ans_acc:.1%}  ({len(answerable)} questions)")
    print(f"  Unanswerable acc.    : {unans_acc:.1%}  ({len(unanswerable)} questions)")
    print(f"  False 'Not in file'  : {false_nif}  (answerable → NIF)")
    print(f"  False confident      : {false_conf}  (unanswerable → wrong answer)")
    print(f"  Citation recall (avg): {avg_cit_recall:.1%}")
    print("═" * 64)

    # Per-kind breakdown
    kind_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        kind_stats[r.kind]["total"] += 1
        kind_stats[r.kind]["correct"] += int(r.answer_match)

    kind_table = [
        [k, v["total"], v["correct"], f"{v['correct']/v['total']:.1%}"]
        for k, v in sorted(kind_stats.items())
    ]
    print("\n  Accuracy by Kind:")
    print(tabulate(kind_table, headers=["Kind", "Total", "Correct", "Accuracy"],
                   tablefmt="simple"))

    # Per-difficulty breakdown
    diff_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        diff_stats[r.difficulty]["total"] += 1
        diff_stats[r.difficulty]["correct"] += int(r.answer_match)

    diff_table = [
        [d, v["total"], v["correct"], f"{v['correct']/v['total']:.1%}"]
        for d, v in sorted(diff_stats.items())
    ]
    print("\n  Accuracy by Difficulty:")
    print(tabulate(diff_table, headers=["Difficulty", "Total", "Correct", "Accuracy"],
                   tablefmt="simple"))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run QnA evaluation against a sample package."
    )
    parser.add_argument(
        "--package", required=True,
        help="Path to the package directory containing chunks.json, faiss.index, qa.json",
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to write eval_results.json (default: <package>/eval_results.json)",
    )
    args = parser.parse_args()
    run(args.package, args.output)


if __name__ == "__main__":
    main()
