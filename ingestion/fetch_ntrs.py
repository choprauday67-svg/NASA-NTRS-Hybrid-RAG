"""Collect open-access NASA NTRS reports for one domain and download their PDFs.

    python -m ingestion.fetch_ntrs --limit 25          # fast smoke test
    python -m ingestion.fetch_ntrs --limit 400         # full corpus

Writes data/pdfs/<ntrs_id>.pdf and data/metadata.jsonl (one DocMeta per line).
Re-runs skip PDFs already on disk.

Why client-side filtering: the API's `subjectCategory` filter only returns ~90 propulsion
records since 2018, while a keyword search returns ~2,600. We search by keyword and then keep
records whose subject categories match the domain.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime

import httpx
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from config import settings

BASE = "https://ntrs.nasa.gov"
SEARCH_URL = f"{BASE}/api/citations/search"
PAGE_SIZE = 100
MAX_PDF_BYTES = 40 * 1024 * 1024

# Report types that are real documents (slides parse badly; abstracts have no body).
DOC_TYPES = {
    "TECHNICAL_MEMORANDUM",
    "TECHNICAL_PUBLICATION",
    "CONTRACTOR_REPORT",
    "CONFERENCE_PAPER",
    "ACCEPTED_MANUSCRIPT",
    "REPRINT",
}
SUBJECT_KEYWORDS = ("propulsion", "propellants")
NASA_REPORT_RE = re.compile(r"NASA[/ -](TM|TP|CR|CP|SP)[- ]?\d", re.I)


class DocMeta(BaseModel):
    ntrs_id: int
    report_number: str
    other_report_numbers: list[str]
    title: str
    pub_year: int | None
    center: str | None
    sti_type: str
    subject_categories: list[str]
    abstract: str | None
    pdf_filename: str
    pdf_url: str


def _clean_numbers(rec: dict) -> list[str]:
    raw = (rec.get("reportNumbers") or []) + (rec.get("otherReportNumbers") or [])
    out: list[str] = []
    for n in raw:
        n = re.sub(r"^Report Number:\s*", "", str(n)).strip()
        if n and n not in out:
            out.append(n)
    return out


def _pick_report_number(ntrs_id: int, numbers: list[str]) -> str:
    for n in numbers:
        if NASA_REPORT_RE.search(n):
            return n
    return numbers[0] if numbers else f"NTRS-{ntrs_id}"


def _pub_year(rec: dict) -> int | None:
    for pub in rec.get("publications") or []:
        if pub.get("publicationDate"):
            return int(pub["publicationDate"][:4])
    created = rec.get("created")
    return int(created[:4]) if created else None


def to_meta(rec: dict) -> DocMeta | None:
    """Return DocMeta if the record is an in-domain public document with a PDF, else None."""
    if rec.get("distribution") != "PUBLIC" or not rec.get("downloadsAvailable"):
        return None
    if rec.get("stiType") not in DOC_TYPES:
        return None
    subjects = rec.get("subjectCategories") or []
    if not any(k in s.lower() for s in subjects for k in SUBJECT_KEYWORDS):
        return None
    pdf = next(
        (d for d in rec.get("downloads") or []
         if d.get("mimetype") == "application/pdf" and not d.get("draft") and d.get("links", {}).get("pdf")),
        None,
    )
    if pdf is None:
        return None
    year = _pub_year(rec)
    if year is not None and year < settings.ntrs_min_year:
        return None
    numbers = _clean_numbers(rec)
    ntrs_id = int(rec["id"])
    return DocMeta(
        ntrs_id=ntrs_id,
        report_number=_pick_report_number(ntrs_id, numbers),
        other_report_numbers=numbers,
        title=rec["title"].strip(),
        pub_year=year,
        center=(rec.get("center") or {}).get("code"),
        sti_type=rec["stiType"],
        subject_categories=subjects,
        abstract=rec.get("abstract"),
        pdf_filename=pdf["name"],
        pdf_url=BASE + pdf["links"]["pdf"],
    )


@retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20), reraise=True)
async def _search_page(client: httpx.AsyncClient, offset: int) -> dict:
    body = {
        "q": settings.ntrs_query,
        "disseminated": "DOCUMENT_AND_METADATA",
        "distribution": "PUBLIC",
        "published": {"gte": str(settings.ntrs_min_year)},
        "page": {"size": PAGE_SIZE, "from": offset},
    }
    r = await client.post(SEARCH_URL, json=body)
    r.raise_for_status()
    return r.json()


async def collect(client: httpx.AsyncClient, limit: int) -> list[DocMeta]:
    metas: dict[int, DocMeta] = {}
    offset, total = 0, None
    while len(metas) < limit and (total is None or offset < total):
        data = await _search_page(client, offset)
        total = data["stats"]["total"]
        results = data.get("results") or []
        if not results:
            break
        for rec in results:
            m = to_meta(rec)
            if m and m.ntrs_id not in metas:
                metas[m.ntrs_id] = m
        offset += PAGE_SIZE
        print(f"  scanned {min(offset, total)}/{total} search hits -> {len(metas)} kept")
    return list(metas.values())[:limit]


@retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20), reraise=True)
async def _download(client: httpx.AsyncClient, meta: DocMeta) -> bool:
    dest = settings.pdf_dir / f"{meta.ntrs_id}.pdf"
    if dest.exists() and dest.stat().st_size > 0:
        return True
    async with client.stream("GET", meta.pdf_url) as r:
        r.raise_for_status()
        buf = bytearray()
        async for chunk in r.aiter_bytes():
            buf.extend(chunk)
            if len(buf) > MAX_PDF_BYTES:
                return False
    if not buf.startswith(b"%PDF"):
        return False
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(buf)
    tmp.replace(dest)
    return True


async def main(limit: int, concurrency: int) -> None:
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "ntrs-hybrid-rag-research/0.1"}
    timeout = httpx.Timeout(60.0, connect=15.0)
    async with httpx.AsyncClient(headers=headers, timeout=timeout, follow_redirects=True) as client:
        print(f"Searching NTRS for '{settings.ntrs_query}' (>= {settings.ntrs_min_year})...")
        metas = await collect(client, limit)
        print(f"Downloading {len(metas)} PDFs (concurrency={concurrency})...")
        sem = asyncio.Semaphore(concurrency)

        async def one(m: DocMeta) -> DocMeta | None:
            async with sem:
                try:
                    return m if await _download(client, m) else None
                except httpx.HTTPError as e:
                    tqdm.write(f"  skip {m.ntrs_id}: {e!r}")
                    return None

        ok: list[DocMeta] = []
        for fut in tqdm(asyncio.as_completed([one(m) for m in metas]), total=len(metas)):
            if (m := await fut) is not None:
                ok.append(m)

    ok.sort(key=lambda m: m.ntrs_id)
    with settings.metadata_path.open("w", encoding="utf-8") as f:
        for m in ok:
            f.write(m.model_dump_json() + "\n")
    print(f"Done: {len(ok)}/{len(metas)} PDFs saved; metadata -> {settings.metadata_path}")
    print(f"  ({datetime.now():%Y-%m-%d %H:%M})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=400, help="number of reports to collect")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    asyncio.run(main(args.limit, args.concurrency))
