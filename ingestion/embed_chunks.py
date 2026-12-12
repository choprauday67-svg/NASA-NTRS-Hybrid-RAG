"""Fill chunks.embedding (content only) and chunks.embedding_ctx (context header + content).

    python -m ingestion.embed_chunks            # only rows with missing embeddings
    python -m ingestion.embed_chunks --all      # recompute everything (e.g. after switching backend)
"""
from __future__ import annotations

import argparse
import time

import psycopg
from pgvector.psycopg import register_vector
from tqdm import tqdm

from config import settings
from retrieval.embedder import get_embedder

BATCH = 128


def ctx_text(header: str, content: str) -> str:
    return f"{header}\n\n{content}"


def main(recompute: bool) -> None:
    emb = get_embedder()
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        where = "" if recompute else "WHERE embedding IS NULL OR embedding_ctx IS NULL"
        rows = conn.execute(f"SELECT chunk_id, context_header, content FROM chunks {where} ORDER BY chunk_id").fetchall()
        if not rows:
            print("Nothing to embed.")
            return
        print(f"Embedding {len(rows)} chunks x2 with {emb.name}...")
        t0 = time.perf_counter()
        for i in tqdm(range(0, len(rows), BATCH)):
            batch = rows[i:i + BATCH]
            plain = emb.embed_documents([r[2] for r in batch])
            ctx = emb.embed_documents([ctx_text(r[1], r[2]) for r in batch])
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE chunks SET embedding = %s, embedding_ctx = %s WHERE chunk_id = %s",
                    [(plain[j], ctx[j], r[0]) for j, r in enumerate(batch)],
                )
            conn.commit()
        dt = time.perf_counter() - t0
    print(f"Done in {dt:.0f}s ({2 * len(rows) / dt:.1f} texts/s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="recompute all embeddings")
    main(ap.parse_args().all)
