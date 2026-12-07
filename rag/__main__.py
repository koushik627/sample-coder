"""Command-line interface for searching the coding-pattern corpus."""

from __future__ import annotations

import argparse
import os

from .embeddings import DEFAULT_EMBEDDING_MODEL
from .retriever import PatternRAG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Problem statement or algorithmic description")
    parser.add_argument("--top-k", type=int, default=5, help="Number of patterns to return")
    args = parser.parse_args()

    rag = PatternRAG(
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    for result in rag.retrieve(args.query, top_k=args.top_k):
        print(f"{result['score']:.4f}  {result['name']} ({result['category']})")
        print(f"  {result['strategy']}")


if __name__ == "__main__":
    main()
