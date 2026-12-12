"""Stage 1 retrieval in Postgres: dense-only, or dense + keyword fused with Reciprocal Rank Fusion
in ONE parameterised SQL statement (filters applied inside each branch, before fusion).

    RRF(d) = sum over branches b of 1 / (k + rank_b(d)),   k = 60
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel

from config import settings

Mode = Literal["dense", "hybrid"]
Strategy = Literal["fixed", "layout"]


class SearchParams(BaseModel):
    mode: Mode = "hybrid"
    strategy: Strategy = "layout"
    use_ctx_embedding: bool = False      # embedding_ctx (header + content) vs embedding (content)
    k_candidates: int = 40               # per-branch candidate depth
    top_k: int = 5
    rrf_k: int = 60
    min_year: int | None = None
    center: str | None = None
    ntrs_ids: list[int] | None = None    # set by the router for report-ID lookups


class Hit(BaseModel):
    chunk_id: int
    ntrs_id: int
    report_number: str
    title: str
    pub_year: int | None
    center: str | None
    chunk_type: str
    section_path: str | None
    page_start: int
    page_end: int
    content: str
    context_header: str
    score: float                          # RRF score (hybrid) or cosine similarity (dense)
    dense_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None


_COLS = """c.chunk_id, c.ntrs_id, c.report_number, c.title, c.pub_year, c.center, c.chunk_type,
           c.section_path, c.page_start, c.page_end, c.content, c.context_header"""

# Shared filter, used inside BOTH branches so each returns its own top-k *after* filtering.
_FILTER = """c.strategy = %(strategy)s
        AND (%(min_year)s::int IS NULL OR c.pub_year >= %(min_year)s::int)
        AND (%(center)s::text IS NULL OR c.center = %(center)s::text)
        AND (%(ntrs_ids)s::bigint[] IS NULL OR c.ntrs_id = ANY(%(ntrs_ids)s::bigint[]))"""

# Natural-language questions rarely match with AND semantics, so the keyword branch ORs the
# parsed terms (phrases from quotes keep their <-> adjacency) and lets ts_rank_cd order them.
_TSQUERY = "to_tsquery('english', replace(websearch_to_tsquery('english', %(qtext)s)::text, ' & ', ' | '))"


def _dense_sql(col: str) -> str:
    return f"""
    SELECT {_COLS}, 1 - (c.{col} <=> %(qvec)s) AS score,
           ROW_NUMBER() OVER (ORDER BY c.{col} <=> %(qvec)s) AS dense_rank, NULL::bigint AS keyword_rank
    FROM chunks c
    WHERE {_FILTER}
    ORDER BY c.{col} <=> %(qvec)s
    LIMIT %(top_k)s
    """


def _hybrid_sql(col: str) -> str:
    return f"""
    WITH semantic AS (
        SELECT chunk_id, ROW_NUMBER() OVER () AS rank
        FROM (SELECT c.chunk_id FROM chunks c
              WHERE {_FILTER}
              ORDER BY c.{col} <=> %(qvec)s
              LIMIT %(k)s) s
    ),
    keyword AS (
        SELECT chunk_id, ROW_NUMBER() OVER () AS rank
        FROM (SELECT c.chunk_id FROM chunks c, {_TSQUERY} q
              WHERE {_FILTER} AND c.tsv @@ q
              ORDER BY ts_rank_cd(c.tsv, q, 32) DESC
              LIMIT %(k)s) kw
    ),
    fused AS (
        SELECT chunk_id,
               COALESCE(1.0 / (%(rrf_k)s + s.rank), 0) + COALESCE(1.0 / (%(rrf_k)s + kw.rank), 0) AS score,
               s.rank AS dense_rank, kw.rank AS keyword_rank
        FROM semantic s FULL OUTER JOIN keyword kw USING (chunk_id)
    )
    SELECT {_COLS}, f.score, f.dense_rank, f.keyword_rank
    FROM fused f JOIN chunks c USING (chunk_id)
    ORDER BY f.score DESC, f.dense_rank NULLS LAST
    LIMIT %(top_k)s
    """


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    register_vector(conn)
    # Filtered HNSW: keep scanning the graph until LIMIT rows pass the WHERE clause (pgvector >= 0.8).
    conn.execute("SET hnsw.iterative_scan = relaxed_order")
    conn.execute("SET hnsw.ef_search = 100")
    return conn


def search(conn: psycopg.Connection, query: str, qvec: np.ndarray, p: SearchParams) -> list[Hit]:
    col = "embedding_ctx" if p.use_ctx_embedding else "embedding"
    sql = _dense_sql(col) if p.mode == "dense" else _hybrid_sql(col)
    args = {
        "qvec": qvec, "qtext": query, "strategy": p.strategy, "k": p.k_candidates,
        "top_k": p.top_k, "rrf_k": p.rrf_k, "min_year": p.min_year, "center": p.center,
        "ntrs_ids": p.ntrs_ids,
    }
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        rows = cur.execute(sql, args).fetchall()
    return [Hit(**r) for r in rows]
