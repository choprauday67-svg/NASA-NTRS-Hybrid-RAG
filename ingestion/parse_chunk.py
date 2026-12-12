"""Parse NTRS PDFs to per-page Markdown, then chunk with two strategies.

    python -m ingestion.parse_chunk                 # all PDFs in data/pdfs
    python -m ingestion.parse_chunk --workers 4 --force

Outputs (per report):
    data/parsed/<id>.pages.json         cached per-page Markdown (parsing is the slow step)
    data/parsed/<id>.fixed.jsonl        'fixed'  chunks: token windows, layout-blind (ablation baseline)
    data/parsed/<id>.layout.jsonl       'layout' chunks: heading-bounded, tables kept whole, section path kept

Both strategies use the same token budget (~600 tokens, ~15% overlap) and the same cleaning
(reference lists removed), so the only difference the ablation measures is layout awareness.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import tiktoken
from tqdm import tqdm

from config import settings

# Budget is set by the embedder, not taste: bge-large truncates at 512 WordPiece tokens, and the
# contextual header (~30-50 tokens) is prepended. 420 cl100k tokens ~= 440 WordPiece, leaving room.
TARGET_TOKENS = 420
OVERLAP_TOKENS = 63          # ~15%
HARD_MAX_TOKENS = 460        # any chunk above this is window-split (e.g. 4k-token run-on extraction)
MIN_SECTION_TOKENS = 200     # below this, a heading change does not force a new chunk
MAX_TABLE_TOKENS = 440       # larger tables are split by rows, header repeated

ENC = tiktoken.get_encoding("cl100k_base")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
CAPTION_RE = re.compile(r"^(fig(ure)?|table)\.?\s*\d", re.I)
REFERENCES_RE = re.compile(r"^(references|bibliography|works cited|literature cited)$", re.I)
PAGE_NUM_RE = re.compile(r"^\s*(page\s+)?\d{1,4}\s*(of\s+\d+)?\s*$", re.I)
PICTURE_MARK_RE = re.compile(r"^\s*<!--.*picture text.*-->\s*$", re.I)


def ntok(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


def clean_heading(raw: str) -> str:
    return re.sub(r"[*_`]+", "", raw).strip().rstrip(":").strip()


@dataclass
class Chunk:
    ntrs_id: int
    strategy: str
    chunk_index: int
    chunk_type: str
    section_heading: str | None
    section_path: str | None
    page_start: int
    page_end: int
    n_tokens: int
    content: str


# --------------------------------------------------------------------------- parsing
def parse_pdf(pdf_path: Path) -> list[str]:
    """Return one Markdown string per page (index 0 == page 1)."""
    import pymupdf4llm  # imported here so worker processes load it lazily

    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)
    return [p["text"] for p in pages]


def running_lines(pages: list[str]) -> set[str]:
    """Lines repeated on many pages: running headers/footers (conference names, report IDs)."""
    counts: dict[str, int] = {}
    for page in pages:
        for ln in {ln.strip() for ln in page.splitlines() if ln.strip()}:
            counts[ln] = counts.get(ln, 0) + 1
    threshold = max(3, int(len(pages) * 0.4))
    return {ln for ln, k in counts.items() if k >= threshold and not TABLE_ROW_RE.match(ln)}


def strip_noise(pages: list[str]) -> list[str]:
    """Drop running headers/footers, page numbers, picture-text markers, and everything
    from a late 'References' heading onward."""
    out: list[str] = []
    n = len(pages)
    repeated = running_lines(pages)
    for i, page in enumerate(pages):
        lines = [
            ln for ln in page.splitlines()
            if not PAGE_NUM_RE.match(ln) and ln.strip() not in repeated and not PICTURE_MARK_RE.match(ln)
        ]
        if i >= n * 0.5:  # reference lists are near the end; avoid cutting a TOC hit
            for j, ln in enumerate(lines):
                m = HEADING_RE.match(ln)
                txt = clean_heading(m.group(2)) if m else clean_heading(ln)
                txt = re.sub(r"^[\dIVX]+\.?\s*", "", txt)
                if REFERENCES_RE.match(txt):
                    out.append("\n".join(lines[:j]))
                    return out
        out.append("\n".join(lines))
    return out


# --------------------------------------------------------------------------- fixed strategy
def chunk_fixed(ntrs_id: int, pages: list[str]) -> list[Chunk]:
    """Layout-blind baseline: slide a token window over the concatenated text."""
    tokens: list[int] = []
    tok_page: list[int] = []
    for pno, page in enumerate(pages, start=1):
        ids = ENC.encode(page + "\n", disallowed_special=())
        tokens.extend(ids)
        tok_page.extend([pno] * len(ids))
    chunks: list[Chunk] = []
    step = TARGET_TOKENS - OVERLAP_TOKENS
    for idx, start in enumerate(range(0, max(len(tokens) - OVERLAP_TOKENS, 1), step)):
        window = tokens[start:start + TARGET_TOKENS]
        text = ENC.decode(window).strip()
        if not text:
            continue
        chunks.append(Chunk(ntrs_id, "fixed", idx, "text", None, None,
                            tok_page[start], tok_page[start + len(window) - 1], len(window), text))
    return chunks


# --------------------------------------------------------------------------- layout strategy
@dataclass
class Block:
    kind: str            # 'text' | 'table'
    text: str
    page: int
    path: tuple[str, ...]
    tokens: int = field(init=False)

    def __post_init__(self) -> None:
        self.tokens = ntok(self.text)


def to_blocks(pages: list[str]) -> list[Block]:
    """Split pages into paragraph / table blocks, tracking the heading stack."""
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []          # (level, heading)
    path: tuple[str, ...] = ()

    for pno, page in enumerate(pages, start=1):
        para: list[str] = []
        table: list[str] = []

        def flush_para() -> None:
            if para and (t := "\n".join(para).strip()):
                blocks.append(Block("text", t, pno, path))
            para.clear()

        def flush_table() -> None:
            if table:
                blocks.append(Block("table", "\n".join(table), pno, path))
            table.clear()

        for line in page.splitlines():
            if TABLE_ROW_RE.match(line):
                flush_para()
                table.append(line.rstrip())
                continue
            flush_table()
            m = HEADING_RE.match(line)
            if m and not CAPTION_RE.match(clean_heading(m.group(2))):
                flush_para()
                level, title = len(m.group(1)), clean_heading(m.group(2))
                if not title:
                    continue
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                path = tuple(h for _, h in stack)
                continue
            if not line.strip():
                flush_para()
            else:
                para.append(line.rstrip())
        flush_para()
        flush_table()
    return blocks


def split_table(block: Block) -> list[Block]:
    if block.tokens <= MAX_TABLE_TOKENS:
        return [block]
    rows = block.text.splitlines()
    header = rows[:2] if len(rows) > 1 and set(rows[1].replace("|", "").strip()) <= set("-: ") else rows[:1]
    body = rows[len(header):]
    parts, cur = [], list(header)
    for row in body:
        if ntok("\n".join(cur + [row])) > MAX_TABLE_TOKENS and len(cur) > len(header):
            parts.append(Block("table", "\n".join(cur), block.page, block.path))
            cur = list(header)
        cur.append(row)
    parts.append(Block("table", "\n".join(cur), block.page, block.path))
    return parts


def hard_split(text: str) -> list[str]:
    """Last-resort token-window split for text with no usable sentence/row boundaries."""
    ids = ENC.encode(text, disallowed_special=())
    if len(ids) <= HARD_MAX_TOKENS:
        return [text]
    step = TARGET_TOKENS - OVERLAP_TOKENS
    return [ENC.decode(ids[i:i + TARGET_TOKENS]).strip()
            for i in range(0, max(len(ids) - OVERLAP_TOKENS, 1), step)]


def split_long_text(block: Block) -> list[Block]:
    """Very long paragraphs (often bad PDF extraction) get split on sentence boundaries."""
    if block.tokens <= TARGET_TOKENS:
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+", block.text)
    parts, cur = [], ""
    for s in sentences:
        if cur and ntok(cur + " " + s) > TARGET_TOKENS:
            parts.append(Block("text", cur, block.page, block.path))
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(Block("text", cur, block.page, block.path))
    return parts


def chunk_layout(ntrs_id: int, pages: list[str]) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(blocks: list[Block], kind: str) -> None:
        text = "\n\n".join(b.text for b in blocks)
        path = blocks[-1].path
        p0, p1 = min(b.page for b in blocks), max(b.page for b in blocks)
        for piece in hard_split(text):
            chunks.append(Chunk(
                ntrs_id, "layout", len(chunks), kind,
                path[-1] if path else None,
                " > ".join(path) if path else None,
                p0, p1, ntok(piece), piece,
            ))

    cur: list[Block] = []
    cur_tokens = 0
    for raw in to_blocks(pages):
        if raw.kind == "table":
            for t in split_table(raw):
                emit([t], "table")
            continue
        for b in split_long_text(raw):
            section_changed = bool(cur) and b.path != cur[-1].path
            too_big = cur_tokens + b.tokens > TARGET_TOKENS
            if cur and (too_big or (section_changed and cur_tokens >= MIN_SECTION_TOKENS)):
                emit(cur, "text")
                # overlap: carry trailing blocks (same section only) up to OVERLAP_TOKENS
                carry: list[Block] = []
                if not section_changed:
                    for prev in reversed(cur):
                        if sum(c.tokens for c in carry) + prev.tokens > OVERLAP_TOKENS:
                            break
                        carry.insert(0, prev)
                cur, cur_tokens = carry, sum(c.tokens for c in carry)
            cur.append(b)
            cur_tokens += b.tokens
    if cur:
        emit(cur, "text")
    return chunks


# --------------------------------------------------------------------------- driver
def process(pdf_path: Path, force: bool) -> tuple[int, int, int]:
    ntrs_id = int(pdf_path.stem)
    out = settings.parsed_dir
    cache = out / f"{ntrs_id}.pages.json"
    if cache.exists() and not force:
        pages = json.loads(cache.read_text(encoding="utf-8"))
    else:
        pages = parse_pdf(pdf_path)
        cache.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    pages = strip_noise(pages)
    counts = []
    for name, fn in (("fixed", chunk_fixed), ("layout", chunk_layout)):
        chunks = fn(ntrs_id, pages)
        with (out / f"{ntrs_id}.{name}.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        counts.append(len(chunks))
    return ntrs_id, counts[0], counts[1]


def main(workers: int, force: bool) -> None:
    settings.parsed_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(settings.pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDFs found. Run: python -m ingestion.fetch_ntrs --limit 25")
    tot_fixed = tot_layout = failed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(process, p, force): p for p in pdfs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="parse+chunk"):
            try:
                _, nf, nl = fut.result()
                tot_fixed += nf
                tot_layout += nl
            except Exception as e:  # one bad PDF must not kill the run
                failed += 1
                tqdm.write(f"  FAILED {futs[fut].name}: {e!r}")
    print(f"{len(pdfs) - failed} reports -> {tot_fixed} fixed chunks, {tot_layout} layout chunks"
          f"{f' ({failed} failed)' if failed else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="re-parse PDFs even if cached")
    args = ap.parse_args()
    main(args.workers, args.force)
