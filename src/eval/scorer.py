"""
eval/scorer.py — Tolerant answer matching + citation accuracy.

Supports:
  currency  — strip $, commas, whitespace; compare as float ±$0.01
  date      — normalize to YYYY-MM-DD; exact match
  number    — parse float ±0.5 tolerance
  count     — parse int, exact
  string    — case-insensitive substring match (predicted in gt OR gt in predicted)
  percent   — strip %, parse float ±0.5
  page      — parse int, exact
  unanswerable — predicted == "Not in file"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ScoreResult:
    question_id: str
    question: str
    kind: str
    difficulty: str
    answerable: bool
    predicted_answer: str
    ground_truth_answer: str
    answer_match: bool          # main correctness flag
    citation_recall: float      # overlap(pred_pages, gt_pages) / len(gt_pages)
    citation_precision: float   # overlap / len(pred_pages) if pred_pages else 0
    false_not_in_file: bool     # answerable=True but predicted "Not in file"
    false_confident: bool       # answerable=False but predicted something other than NIF
    predicted_pages: list[int] = field(default_factory=list)
    ground_truth_pages: list[int] = field(default_factory=list)


# ── Currency / number helpers ─────────────────────────────────────────────────

_STRIP_CURRENCY = re.compile(r'[$,\s]')
_STRIP_PERCENT = re.compile(r'[%,\s]')


def _parse_float(s: str) -> float | None:
    s = _STRIP_CURRENCY.sub("", s).strip()
    try:
        return float(s)
    except ValueError:
        return None


def _parse_percent(s: str) -> float | None:
    s = _STRIP_PERCENT.sub("", s).strip()
    try:
        return float(s)
    except ValueError:
        return None


# ── Date normalisation ────────────────────────────────────────────────────────

_DATE_FORMATS = [
    "%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y",
    "%B %d, %Y", "%b %d, %Y", "%B %Y", "%b %Y", "%Y",
]


def _parse_date(s: str) -> str | None:
    """Return ISO date string or None."""
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


# ── Per-type matchers ─────────────────────────────────────────────────────────

def _match_currency(pred: str, gt: str, tol: float = 0.01) -> bool:
    pv = _parse_float(pred)
    gv = _parse_float(gt)
    if pv is None or gv is None:
        return False
    return abs(pv - gv) <= tol


def _match_number(pred: str, gt: str, tol: float = 0.5) -> bool:
    pv = _parse_float(pred)
    gv = _parse_float(gt)
    if pv is None or gv is None:
        return False
    return abs(pv - gv) <= tol


def _match_count(pred: str, gt: str) -> bool:
    try:
        return int(pred.strip()) == int(gt.strip())
    except ValueError:
        return False


def _match_date(pred: str, gt: str) -> bool:
    pd = _parse_date(pred)
    gd = _parse_date(gt)
    return pd is not None and gd is not None and pd == gd


def _match_string(pred: str, gt: str) -> bool:
    p = pred.strip().lower()
    g = gt.strip().lower()
    return p in g or g in p or p == g


def _match_percent(pred: str, gt: str, tol: float = 0.5) -> bool:
    pv = _parse_percent(pred)
    gv = _parse_percent(gt)
    if pv is None or gv is None:
        return False
    return abs(pv - gv) <= tol


def _match_page(pred: str, gt: str) -> bool:
    return _match_count(pred, gt)


def _match_unanswerable(pred: str) -> bool:
    return pred.strip().lower() in ("not in file", "not in the file", "n/a", "")


# ── Citation scoring ──────────────────────────────────────────────────────────

def _citation_scores(
    pred_pages: list[int], gt_pages: list[int]
) -> tuple[float, float]:
    """Returns (recall, precision)."""
    if not gt_pages:
        return (1.0, 1.0)  # no GT pages → don't penalise
    pred_set = set(pred_pages)
    gt_set = set(gt_pages)
    overlap = pred_set & gt_set
    recall = len(overlap) / len(gt_set)
    precision = len(overlap) / len(pred_set) if pred_set else 0.0
    return recall, precision


# ── Main scoring function ─────────────────────────────────────────────────────

def score_answer(predicted: dict, ground_truth: dict) -> ScoreResult:
    """
    Score one predicted answer against one ground-truth entry.

    Parameters
    ----------
    predicted:
        AnswerObject.to_dict() output.
    ground_truth:
        One item from qa.json:
          {id, question, answer, answer_type, kind, difficulty, answerable,
           evidence: [{page_index, doc_type}]}
    """
    qid = ground_truth.get("id", "?")
    question = ground_truth.get("question", "")
    kind = ground_truth.get("kind", "lookup")
    difficulty = ground_truth.get("difficulty", "medium")
    answerable: bool = ground_truth.get("answerable", True)
    gt_answer: str = str(ground_truth.get("answer", ""))
    answer_type: str = ground_truth.get("answer_type", "string")

    pred_answer: str = str(predicted.get("answer", "Not in file"))
    pred_pages: list[int] = predicted.get("evidence_pages", [])
    gt_pages: list[int] = [
        e["page_index"] for e in ground_truth.get("evidence", [])
        if "page_index" in e
    ]

    # ── Unanswerable questions ────────────────────────────────────────────────
    if not answerable:
        correctly_abstained = _match_unanswerable(pred_answer)
        return ScoreResult(
            question_id=qid,
            question=question,
            kind=kind,
            difficulty=difficulty,
            answerable=False,
            predicted_answer=pred_answer,
            ground_truth_answer="Not in file",
            answer_match=correctly_abstained,
            citation_recall=1.0,
            citation_precision=1.0,
            false_not_in_file=False,
            false_confident=not correctly_abstained,
            predicted_pages=pred_pages,
            ground_truth_pages=gt_pages,
        )

    # ── Answerable questions ──────────────────────────────────────────────────
    false_nif = _match_unanswerable(pred_answer)  # said NIF when answer exists

    if false_nif:
        match = False
    elif answer_type == "currency":
        match = _match_currency(pred_answer, gt_answer)
    elif answer_type == "number":
        match = _match_number(pred_answer, gt_answer)
    elif answer_type == "count":
        match = _match_count(pred_answer, gt_answer)
    elif answer_type == "date":
        match = _match_date(pred_answer, gt_answer)
    elif answer_type == "percent":
        match = _match_percent(pred_answer, gt_answer)
    elif answer_type == "page":
        match = _match_page(pred_answer, gt_answer)
    else:
        match = _match_string(pred_answer, gt_answer)

    recall, precision = _citation_scores(pred_pages, gt_pages)

    return ScoreResult(
        question_id=qid,
        question=question,
        kind=kind,
        difficulty=difficulty,
        answerable=True,
        predicted_answer=pred_answer,
        ground_truth_answer=gt_answer,
        answer_match=match,
        citation_recall=recall,
        citation_precision=precision,
        false_not_in_file=false_nif,
        false_confident=False,
        predicted_pages=pred_pages,
        ground_truth_pages=gt_pages,
    )
