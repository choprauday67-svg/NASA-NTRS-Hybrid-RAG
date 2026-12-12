"""Load documents + chunks (both strategies) into Postgres. Embeddings are filled in Phase 2.

    python -m ingestion.load_db

Idempotent: a report's existing chunks are replaced on re-run.
Also recovers real NASA report numbers (e.g. NASA/TM-2019-220296) from the PDF's first pages
when the NTRS metadata only carries an internal ID, so citations look like real NASA citations.
"""
from __future__ import annotations

import json
import re

import psycopg
from tqdm import tqdm

from config import settings
from ingestion.fetch_ntrs import DocMeta

FULL_REPORT_RE = re.compile(r"NASA\s*/\s*(TM|TP|CR|CP|SP)\s*[-‐-―]?\s*(\d{4})\s*[-‐-―]?\s*(\d{3,})", re.I)


def find_report_number(pages: list[str]) -> str | None:
    text = "\n".join(pages[:3])
    m = FULL_REPORT_RE.search(text)
    if not m:
        return None
    kind, year, num = m.group(1).upper(), m.group(2), m.group(3)
    # NTRS-era numbers are NASA/TM-20240009644 (no inner dash); legacy are NASA/TM-2019-220296
    return f"NASA/{kind}-{year}{num}" if len(num) >= 7 else f"NASA/{kind}-{year}-{num}"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def clean_section_path(section_path: str | None, title: str, report_numbers: list[str]) -> str | None:
    """Drop path segments that just repeat the title or a report number, and consecutive duplicates
    (PDF title pages often parse as H1 headings)."""
    if not section_path:
        return None
    skip = {_norm(title), *(_norm(n) for n in report_numbers)}
    out: list[str] = []
    for seg in section_path.split(" > "):
        if _norm(seg) in skip or (out and _norm(out[-1]) == _norm(seg)):
            continue
        out.append(seg)
    return " > ".join(out) or None


def context_header(title: str, section_path: str | None, page: int) -> str:
    return " > ".join(p for p in (title, section_path, f"p. {page}") if p)


def main() -> None:
    metas = [DocMeta.model_validate_json(line) for line in settings.metadata_path.read_text(encoding="utf-8").splitlines()]
    n_docs = n_chunks = recovered = 0
    with psycopg.connect(settings.database_url) as conn:
        for m in tqdm(metas, desc="load"):
            cache = settings.parsed_dir / f"{m.ntrs_id}.pages.json"
            if not cache.exists():
                continue
            pages = json.loads(cache.read_text(encoding="utf-8"))
            report_number = m.report_number
            if not report_number.upper().startswith("NASA/") and (found := find_report_number(pages)):
                report_number = found
                recovered += 1
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO documents (ntrs_id, report_number, other_report_numbers, title, pub_year, center,
                                           sti_type, subject_categories, abstract, pdf_filename, n_pages)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (ntrs_id) DO UPDATE SET
                        report_number = EXCLUDED.report_number, other_report_numbers = EXCLUDED.other_report_numbers,
                        title = EXCLUDED.title, pub_year = EXCLUDED.pub_year, center = EXCLUDED.center,
                        sti_type = EXCLUDED.sti_type, subject_categories = EXCLUDED.subject_categories,
                        abstract = EXCLUDED.abstract, pdf_filename = EXCLUDED.pdf_filename, n_pages = EXCLUDED.n_pages
                    """,
                    (m.ntrs_id, report_number, m.other_report_numbers, m.title, m.pub_year, m.center,
                     m.sti_type, m.subject_categories, m.abstract, m.pdf_filename, len(pages)),
                )
                conn.execute("DELETE FROM chunks WHERE ntrs_id = %s", (m.ntrs_id,))
                rows = []
                for strategy in ("fixed", "layout"):
                    path = settings.parsed_dir / f"{m.ntrs_id}.{strategy}.jsonl"
                    for line in path.read_text(encoding="utf-8").splitlines():
                        c = json.loads(line)
                        path = clean_section_path(c["section_path"], m.title,
                                                  [report_number, *m.other_report_numbers])
                        heading = path.split(" > ")[-1] if path else None
                        rows.append((
                            m.ntrs_id, strategy, c["chunk_index"], c["chunk_type"], heading,
                            path, c["page_start"], c["page_end"], c["n_tokens"], c["content"],
                            context_header(m.title, path, c["page_start"]),
                            report_number, m.title, m.pub_year, m.center,
                        ))
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO chunks (ntrs_id, strategy, chunk_index, chunk_type, section_heading, section_path,
                                            page_start, page_end, n_tokens, content, context_header,
                                            report_number, title, pub_year, center)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        """,
                        rows,
                    )
            n_docs += 1
            n_chunks += len(rows)
    print(f"Loaded {n_docs} documents, {n_chunks} chunks ({recovered} NASA report numbers recovered from PDF text)")


if __name__ == "__main__":
    main()
