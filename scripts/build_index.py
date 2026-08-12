#!/usr/bin/env python
"""Build the vector index, then optionally ask a question from the CLI.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --ask "How long do I have to return an item?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.ingest import build_index  # noqa: E402
from app.rag.pipeline import answer_question  # noqa: E402
from app.rag.vectorstore import VectorStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", help="Ask a question against the freshly built index")
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Don't wipe the existing collection before indexing",
    )
    args = parser.parse_args()

    print("Building index from data/knowledge_base ...")
    chunk_count = build_index(reset=not args.no_reset)
    print(f"Indexed {chunk_count} chunks.")

    if args.ask:
        store = VectorStore()
        result = answer_question(args.ask, store=store)
        print("\nQ:", args.ask)
        print("A:", result.answer)
        if result.citations:
            print("\nSources:")
            for c in result.citations:
                print(f"  - {c.source_file} ({c.section_heading}): \"{c.cited_text[:80]}...\"")


if __name__ == "__main__":
    main()
