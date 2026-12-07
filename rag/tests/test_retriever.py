from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag.retriever import PatternRAG


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


class PatternRAGTests(unittest.TestCase):
    def test_retrieves_by_cosine_similarity_not_shared_keywords(self) -> None:
        patterns = [
            {"name": "Pattern A", "strategy": "Use a graph traversal."},
            {"name": "Pattern B", "strategy": "Maintain a moving range."},
        ]
        texts = [
            "name: Pattern A\nstrategy: Use a graph traversal.",
            "name: Pattern B\nstrategy: Maintain a moving range.",
        ]
        vectors = {
            texts[0]: [10.0, 0.0],
            texts[1]: [0.0, 1.0],
            "unrelated query wording": [1.0, 0.0],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            corpus = Path(temp_dir) / "patterns.json"
            corpus.write_text(json.dumps(patterns), encoding="utf-8")
            rag = PatternRAG(corpus_path=corpus, embedder=FakeEmbedder(vectors))

        results = rag.retrieve("unrelated query wording", top_k=2)

        self.assertEqual(results[0]["name"], "Pattern A")
        self.assertEqual(results[0]["score"], 1.0)
        self.assertEqual(results[1]["name"], "Pattern B")

    def test_rejects_mismatched_query_embedding_dimensions(self) -> None:
        pattern = {"name": "Pattern A", "strategy": "Use a graph traversal."}
        text = "name: Pattern A\nstrategy: Use a graph traversal."
        embedder = FakeEmbedder({text: [1.0, 0.0], "query": [1.0, 0.0, 0.0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            corpus = Path(temp_dir) / "patterns.json"
            corpus.write_text(json.dumps([pattern]), encoding="utf-8")
            rag = PatternRAG(corpus_path=corpus, embedder=embedder)

        with self.assertRaisesRegex(ValueError, "different dimensions"):
            rag.retrieve("query")


if __name__ == "__main__":
    unittest.main()
