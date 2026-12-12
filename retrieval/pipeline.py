"""Retrieval pipeline = router -> Postgres stage-1 search -> optional cross-encoder rerank.
Every stage is a flag in RetrievalConfig, and LADDER defines the one-change-per-step ablation.

    python -m retrieval.pipeline "What erosion rates were measured on the Hall thruster?"
    python -m retrieval.pipeline "Summarise NASA/TM-2019-220296" --step r5_router
"""
from __future__ import annotations

import argparse
import time

from pydantic import BaseModel

from retrieval.embedder import get_embedder
from retrieval.hybrid_search import Hit, Mode, SearchParams, Strategy, connect, search
from retrieval.router import Route, Router


class RetrievalConfig(BaseModel):
    name: str
    mode: Mode = "hybrid"
    strategy: Strategy = "fixed"
    use_ctx: bool = False
    rerank: bool = False
    router: bool = False
    k_candidates: int = 40
    top_k: int = 5


# One change per step. Generation-side steps (citation prompt, claim verification) are added in Phase 3.
LADDER: dict[str, RetrievalConfig] = {c.name: c for c in [
    RetrievalConfig(name="r0_dense",  mode="dense"),
    RetrievalConfig(name="r1_hybrid"),
    RetrievalConfig(name="r2_ctx",    use_ctx=True),
    RetrievalConfig(name="r3_layout", use_ctx=True, strategy="layout"),
    RetrievalConfig(name="r4_rerank", use_ctx=True, strategy="layout", rerank=True),
    RetrievalConfig(name="r5_router", use_ctx=True, strategy="layout", rerank=True, router=True),
]}
DEFAULT = LADDER["r5_router"]


class RetrievalResult(BaseModel):
    hits: list[Hit]
    route: Route | None
    timings_ms: dict[str, float]


class Retriever:
    def __init__(self) -> None:
        self.conn = connect()
        self.embedder = get_embedder()
        self._router: Router | None = None

    @property
    def router(self) -> Router:
        if self._router is None:
            self._router = Router(self.conn)
        return self._router

    def retrieve(self, query: str, cfg: RetrievalConfig = DEFAULT) -> RetrievalResult:
        t: dict[str, float] = {}
        t0 = time.perf_counter()

        route = self.router.route(query) if cfg.router else None
        t["route"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        qvec = self.embedder.embed_query(query)
        t["embed"] = (time.perf_counter() - t1) * 1000

        params = SearchParams(
            mode=cfg.mode, strategy=cfg.strategy, use_ctx_embedding=cfg.use_ctx,
            k_candidates=cfg.k_candidates,
            top_k=cfg.k_candidates if cfg.rerank else cfg.top_k,
            min_year=route.min_year if route else None,
            center=route.center if route else None,
            ntrs_ids=route.ntrs_ids if route else None,
        )
        t2 = time.perf_counter()
        hits = search(self.conn, query, qvec, params)
        # A filter that empties the result set is worse than no filter: fall back to unfiltered.
        if not hits and route and (route.min_year or route.center or route.ntrs_ids):
            hits = search(self.conn, query, qvec, params.model_copy(
                update={"min_year": None, "center": None, "ntrs_ids": None}))
        t["search"] = (time.perf_counter() - t2) * 1000

        if cfg.rerank:
            from retrieval.reranker import get_reranker

            t3 = time.perf_counter()
            hits = get_reranker().rerank(query, hits, cfg.top_k, use_ctx=cfg.use_ctx)
            t["rerank"] = (time.perf_counter() - t3) * 1000

        t["total"] = (time.perf_counter() - t0) * 1000
        return RetrievalResult(hits=hits, route=route, timings_ms={k: round(v, 1) for k, v in t.items()})


def _print(res: RetrievalResult) -> None:
    if res.route:
        print(f"route: {res.route.model_dump(exclude_defaults=True)}")
    for i, h in enumerate(res.hits, 1):
        score = f"rerank={h.rerank_score:.3f}" if h.rerank_score is not None else f"score={h.score:.4f}"
        print(f"{i}. [{h.report_number}, p. {h.page_start}] {score} dense#{h.dense_rank} kw#{h.keyword_rank}"
              f" ({h.chunk_type}) {h.section_path or ''}")
        print(f"   {h.content[:160].replace(chr(10), ' ')}...")
    print(f"timings (ms): {res.timings_ms}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--step", default=DEFAULT.name, choices=list(LADDER))
    args = ap.parse_args()
    _print(Retriever().retrieve(args.query, LADDER[args.step]))
