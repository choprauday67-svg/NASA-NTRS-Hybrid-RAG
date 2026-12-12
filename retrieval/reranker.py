"""Stage 2: cross-encoder reranking (BAAI/bge-reranker-large) of the fused candidates down to top-k."""
from __future__ import annotations

from functools import lru_cache

from config import settings
from retrieval.hybrid_search import Hit


class CrossEncoderReranker:
    def __init__(self, model_name: str = settings.rerank_model) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        if device == "cuda":
            self.model.model.half()
        self.name = model_name
        self.batch_size = 16 if device == "cuda" else 4

    def rerank(self, query: str, hits: list[Hit], top_k: int, use_ctx: bool = True) -> list[Hit]:
        if not hits:
            return []
        passages = [f"{h.context_header}\n\n{h.content}" if use_ctx else h.content for h in hits]
        scores = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                    show_progress_bar=False)
        for h, s in zip(hits, scores):
            h.rerank_score = float(s)
        return sorted(hits, key=lambda h: h.rerank_score, reverse=True)[:top_k]


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()
