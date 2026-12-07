"""Semantic retrieval of coding-assessment algorithm patterns."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    OllamaEmbedder,
)


DEFAULT_CORPUS = Path(__file__).with_name("coding_patterns.json")
TEXT_FIELDS = (
    "name",
    "category",
    "recognition",
    "strategy",
    "complexity",
    "pitfalls",
    "examples",
)


def _pattern_text(pattern: dict[str, Any]) -> str:
    sections = []
    for field in TEXT_FIELDS:
        value = pattern.get(field)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(item) for item in value)
        sections.append(f"{field}: {value}")
    return "\n".join(sections)


def _normalize(vector: list[float]) -> list[float]:
    if not vector:
        raise ValueError("Embedding vectors cannot be empty.")
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding vectors must contain only finite numbers.")
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        raise ValueError("Embedding vectors cannot have zero length.")
    return [value / norm for value in values]


class PatternRAG:
    """Retrieve pattern entries by cosine similarity of their embeddings."""

    def __init__(
        self,
        corpus_path: str | Path = DEFAULT_CORPUS,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        with self.corpus_path.open(encoding="utf-8") as corpus_file:
            patterns = json.load(corpus_file)

        if not isinstance(patterns, list) or not patterns:
            raise ValueError(f"Knowledge base must be a non-empty JSON list: {self.corpus_path}")
        if not all(isinstance(pattern, dict) for pattern in patterns):
            raise ValueError(f"Every knowledge-base entry must be an object: {self.corpus_path}")

        self.patterns: list[dict[str, Any]] = patterns
        self.embedder = embedder or OllamaEmbedder(embedding_model)
        self._texts = [_pattern_text(pattern) for pattern in self.patterns]
        self._pattern_vectors = self._embed(self._texts)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedder.embed(texts)
        if len(vectors) != len(texts):
            raise ValueError(
                f"Embedding provider returned {len(vectors)} vectors for {len(texts)} texts."
            )

        normalized = [_normalize(vector) for vector in vectors]
        dimensions = len(normalized[0])
        if any(len(vector) != dimensions for vector in normalized):
            raise ValueError("Embedding provider returned vectors with inconsistent dimensions.")
        return normalized

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the patterns with the highest cosine similarity to a query."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_vector = self._embed([query])[0]
        if len(query_vector) != len(self._pattern_vectors[0]):
            raise ValueError(
                "Query and corpus embeddings have different dimensions; "
                "use the same embedding model for both."
            )

        scored = []
        for index, pattern_vector in enumerate(self._pattern_vectors):
            similarity = sum(
                query_value * pattern_value
                for query_value, pattern_value in zip(query_vector, pattern_vector)
            )
            scored.append((similarity, index))

        scored.sort(key=lambda result: result[0], reverse=True)
        return [
            {**self.patterns[index], "score": round(similarity, 6)}
            for similarity, index in scored[:top_k]
        ]

    @staticmethod
    def format_context(results: list[dict[str, Any]]) -> str:
        """Format retrieved entries into compact context for a language model."""
        sections = []
        for result in results:
            sections.append(
                "\n".join(
                    (
                        f"PATTERN: {result['name']} ({result['category']})",
                        f"SIMILARITY: {result['score']:.4f}",
                        f"RECOGNITION: {result['recognition']}",
                        f"STRATEGY: {result['strategy']}",
                        f"COMPLEXITY: {result['complexity']}",
                        f"PITFALLS: {result['pitfalls']}",
                        f"EXAMPLES: {result['examples']}",
                    )
                )
            )
        return "\n\n---\n\n".join(sections)
