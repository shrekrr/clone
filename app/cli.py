"""
app/cli.py — Minimal CLI for live demo.

Usage
-----
python app/cli.py --package data/sample/pkg_000024 \\
                  --question "What is the borrower's gross monthly income?"

# Machine-readable JSON output:
python app/cli.py --package data/sample/pkg_000024 \\
                  --question "..." --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when running directly
_root = Path(__file__).parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mortgage QnA — ask a question over a loan package.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app/cli.py --package data/sample/pkg_000024 \\
      --question "What is the total of all checking account ending balances?"

  python app/cli.py --package data/sample/pkg_000024 \\
      --question "What is the borrower's most recent gross pay?" --json
        """,
    )
    parser.add_argument(
        "--package", "-p", required=True,
        help="Path to the package directory (must contain chunks.json + faiss.index)",
    )
    parser.add_argument(
        "--question", "-q", required=True,
        help="The natural-language question to answer",
    )
    parser.add_argument(
        "--json", dest="json_only", action="store_true",
        help="Output raw JSON only (no headers/formatting) — useful for piping",
    )
    parser.add_argument(
        "--id", default=None,
        help="Optional question ID to stamp in the output",
    )
    args = parser.parse_args()

    if not args.json_only:
        print(f"\n📂  Package : {args.package}")
        print(f"❓  Question: {args.question}\n")
        print("Loading pipeline …", end=" ", flush=True)

    try:
        pipeline = Pipeline(args.package)
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    if not args.json_only:
        print("done.\nRunning …\n")

    answer_obj = pipeline.answer(args.question, question_id=args.id)
    result = answer_obj.to_dict()

    if args.json_only:
        print(json.dumps(result))
    else:
        # Pretty-print for demo
        print("━" * 60)
        print(f"  Answer      : {result['answer']}")
        print(f"  Pages cited : {result['evidence_pages']}")
        print(f"  Confidence  : {result['confidence']}")
        print(f"  Routed as   : {result['kind_routed_as']}")
        print(f"  Answer type : {result['answer_type']}")
        if result.get("reasoning_note"):
            print(f"  Reasoning   : {result['reasoning_note']}")
        if result.get("checked"):
            print(f"  Searched    : {result['checked']}")
        print("━" * 60)
        print()
        print("Full JSON output:")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
