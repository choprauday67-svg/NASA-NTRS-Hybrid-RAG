"""Embedding backends: local BGE (default, zero cost, GPU if available) or Gemini.

Both return L2-normalised float32 vectors of settings.embed_dim, so cosine distance in pgvector
(`<=>`) behaves the same whichever backend filled the table.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import numpy as np

from config import settings

# BGE v1.5 retrieval convention: instruction on queries only, never on passages.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    max_tokens: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LocalBGE:
    def __init__(self, model_name: str = settings.embed_model) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        if device == "cuda":
            self.model.half()
        self.name = model_name
        self.max_tokens = self.model.max_seq_length  # 512 for bge-large
        self.batch_size = 32 if device == "cuda" else 8

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([BGE_QUERY_INSTRUCTION + text])[0]


class GeminiEmbedder:
    """Gemini embeddings via google-genai. Model id from GEMINI_EMBED_MODEL (default gemini-embedding-001)."""

    def __init__(self) -> None:
        from google import genai

        self.client = genai.Client(api_key=settings.gemini_api_key or None)
        self.name = settings.gemini_embed_model
        self.max_tokens = 2048

    def _embed(self, texts: list[str], task: str) -> np.ndarray:
        from google.genai import types

        out = []
        for i in range(0, len(texts), 100):
            resp = self.client.models.embed_content(
                model=self.name, contents=texts[i:i + 100],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=settings.embed_dim),
            )
            out.extend(e.values for e in resp.embeddings)
        arr = np.asarray(out, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)  # truncated dims are not unit-norm

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    if settings.embed_backend == "gemini":
        return GeminiEmbedder()
    return LocalBGE()
