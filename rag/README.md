# Coding-pattern RAG

This package embeds each structured entry in `coding_patterns.json` with an
Ollama embedding model, embeds the incoming problem, and ranks entries using
cosine similarity. The corpus currently contains pattern descriptions,
recognition cues, strategies, complexity, pitfalls, and example problem names;
it does not contain solution-code snippets.

## Setup

Start Ollama and pull the default embedding model:

```sh
ollama pull nomic-embed-text
```

Set `RAG_EMBEDDING_MODEL` to use a different Ollama embedding model. The same
model must be used for corpus and query embeddings.

## Search

From the project root:

```sh
python -m rag "shortest path with nonnegative edge weights"
python -m rag "longest substring with at most k distinct characters" --top-k 3
```

## Python API

```python
from rag import PatternRAG

rag = PatternRAG()
results = rag.retrieve("merge overlapping intervals", top_k=3)
context = rag.format_context(results)
```

`CodingAgent` retrieves patterns and includes them in its Ollama prompt. Add or
refine entries in `coding_patterns.json` to extend the knowledge base. Pattern
embeddings are generated in one batch when `PatternRAG` is initialized.
