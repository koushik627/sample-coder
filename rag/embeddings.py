"""Embedding provider backed by Ollama."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import ollama


DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector for each input text."""


class OllamaEmbedder:
    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        if not model.strip():
            raise ValueError("Embedding model name cannot be empty.")
        self.model = model
        self.client = ollama.Client()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embed(model=self.model, input=list(texts))
        return response.embeddings
