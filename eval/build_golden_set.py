"""Draft a stratified golden QA set from the corpus, with automatic quality checks.

    python -m eval.build_golden_set                 # ~150 candidates -> 100-item stratified set
    python -m eval.build_golden_set --n 40          # small run for testing

Strata (final set): 30% lookup (names the report ID), 30% conceptual (paraphrased, no ID),
25% synthesis (needs two passages, half of them from two different reports), 15% unanswerable
(near-miss questions on a real topic whose answer is NOT in the corpus).

Quality controls, all recorded in auto_checks:
- quote_found: the drafted evidence quote must appear verbatim (normalised) in the report; the page(s)
  it appears on become the gold pages. Catches drafts that invent evidence.
- critic: a second model checks self-containedness, answerability from the source, and answer support.
- corpus_check (unanswerable only): top-10 retrieval over the whole corpus + a judge must agree that
  nothing answers it.
Then a human verifies the set with `python -m eval.verify_golden`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import psycopg
from pydantic import BaseModel
from tqdm import tqdm

from config import settings
from eval.schema import CANDIDATES_PATH, GOLDEN_PATH, Evidence, GoldItem, save_items
from generation.llm import QuotaExhausted, get_llm

SEED = 42
MIX = {"lookup": 0.30, "conceptual": 0.30, "synthesis": 0.25, "unanswerable": 0.15}
OVERSAMPLE = {"lookup": 1.4, "conceptual": 1.4, "synthesis": 1.5, "unanswerable": 2.0}

DRAFT_SYSTEM = """You write evaluation questions for a retrieval-augmented QA system over NASA technical reports.
Questions must sound like a real engineer or researcher asking, be fully self-contained (never "this paper",
"the passage", "the authors", "the study"), and have one clear, checkable answer.
Evidence quotes must be copied EXACTLY, character for character, from the passage (max 30 words)."""

LOOKUP = """Passage from report {display_id} ("{title}"):
<<<
{text}
>>>
Write a question that explicitly names the report as "{display_id}" and asks for ONE specific fact stated in
the passage (a value with units, a test condition, a named component or result). Answer briefly and exactly."""

CONCEPTUAL = """Passage from a NASA report:
<<<
{text}
>>>
Write a question answerable from this passage WITHOUT naming the report, its number or its title, and without
copying distinctive phrases verbatim (paraphrase where natural). Answer in 1-3 sentences."""

SYNTHESIS = """Passage A ({rn_a}):
<<<
{text_a}
>>>
Passage B ({rn_b}):
<<<
{text_b}
>>>
Write ONE question whose complete answer requires information from BOTH passages (compare, combine, or relate
them). Do not name report numbers. Answer in 2-4 sentences. Give one exact quote from EACH passage."""

UNANSWERABLE = """Passage from a NASA report:
<<<
{text}
>>>
Write a realistic question on the same specific topic that this passage does NOT answer, but that a reader
might expect NASA reports to cover (e.g. a different parameter, a later result, another configuration).
It must NOT be answerable from the passage. Do not name the report. Leave answer and quotes empty."""


class Draft(BaseModel):
    question: str
    answer: str
    evidence_quotes: list[str]


class Critique(BaseModel):
    self_contained: bool
    answerable_from_sources: bool
    answer_supported: bool
    issues: str


class CorpusCheck(BaseModel):
    answered_by_any_passage: bool
    which: str


CRITIC_SYSTEM = """You audit evaluation questions for a QA system over NASA technical reports. Be strict.
self_contained: the question makes sense with no extra context (no "this paper/passage/study/the authors").
answerable_from_sources: the given passages contain everything needed to answer it.
answer_supported: the reference answer is correct and fully supported by the passages."""


# ----------------------------------------------------------------------------- corpus helpers
def _norm(s: str) -> str:
    s = re.sub(r"[*_`#|]", " ", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


@lru_cache(maxsize=512)
def _pages(ntrs_id: int) -> tuple[str, ...]:
    path = settings.parsed_dir / f"{ntrs_id}.pages.json"
    return tuple(_norm(p) for p in json.loads(path.read_text(encoding="utf-8")))


def locate_quote(ntrs_id: int, quote: str) -> list[int]:
    """1-based pages containing the quote (normalised). Tries the full quote, then its middle 8 words
    (quotes sometimes straddle a page break or a stripped header)."""
    q = _norm(quote)
    if len(q) < 12:
        return []
    pages = _pages(ntrs_id)
    hits = [i + 1 for i, p in enumerate(pages) if q in p]
    if hits:
        return hits
    words = q.split()
    if len(words) >= 10:
        mid = " ".join(words[len(words) // 2 - 4: len(words) // 2 + 4])
        hits = [i + 1 for i, p in enumerate(pages) if mid in p]
    return hits


def source_chunks(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        """SELECT chunk_id, ntrs_id, report_number, title, chunk_type, section_path, page_start, page_end,
                  content, context_header
           FROM chunks WHERE strategy = 'layout' AND n_tokens >= 150 ORDER BY chunk_id"""
    ).fetchall()
    cols = ["chunk_id", "ntrs_id", "report_number", "title", "chunk_type", "section_path", "page_start",
            "page_end", "content", "context_header"]
    return [dict(zip(cols, r)) for r in rows]


def display_id(c: dict) -> str:
    rn = c["report_number"]
    return f"NTRS document {c['ntrs_id']}" if rn.startswith("NTRS-") else rn


def spread(chunks: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Pick n chunks round-robin across reports, so no report dominates the set."""
    by_doc: dict[int, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["ntrs_id"], []).append(c)
    for v in by_doc.values():
        rng.shuffle(v)
    docs = list(by_doc)
    rng.shuffle(docs)
    out: list[dict] = []
    while len(out) < n and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(out) < n:
                out.append(by_doc[d].pop())
    return out


def neighbour(conn: psycopg.Connection, c: dict, same_doc: bool) -> dict | None:
    op = "=" if same_doc else "<>"
    extra = "AND n.section_path IS DISTINCT FROM s.section_path AND abs(n.page_start - s.page_start) >= 2" if same_doc else ""
    row = conn.execute(
        f"""SELECT n.chunk_id, 1 - (n.embedding_ctx <=> s.embedding_ctx) AS sim
            FROM chunks s JOIN chunks n ON n.strategy = 'layout' AND n.chunk_type = 'text' AND n.n_tokens >= 150
                 AND n.ntrs_id {op} s.ntrs_id {extra}
            WHERE s.chunk_id = %s
            ORDER BY n.embedding_ctx <=> s.embedding_ctx LIMIT 1""",
        (c["chunk_id"],),
    ).fetchone()
    if not row or row[1] < (0.55 if same_doc else 0.70):
        return None
    return row[0]


# ----------------------------------------------------------------------------- drafting
def _evidence(c: dict, quote: str) -> Evidence:
    pages = locate_quote(c["ntrs_id"], quote) if quote else []
    in_range = [p for p in pages if c["page_start"] <= p <= c["page_end"]]
    return Evidence(ntrs_id=c["ntrs_id"], report_number=c["report_number"],
                    pages=in_range or pages or list(range(c["page_start"], c["page_end"] + 1)), quote=quote)


def _quote_found(c: dict, quote: str) -> bool:
    return bool(quote) and bool(locate_quote(c["ntrs_id"], quote))


def _passage(c: dict) -> str:
    return f"{c['context_header']}\n\n{c['content']}"


def _critic_passage(c: dict) -> str:
    """The critic must see the report ID, or lookup questions ("According to NASA/TM-...") look unanchored."""
    return f"Report {display_id(c)}: {_passage(c)}"


def critique(item: GoldItem, passages: list[str]) -> Critique:
    body = "\n\n".join(f"Passage {i + 1}:\n<<<\n{p}\n>>>" for i, p in enumerate(passages))
    return get_llm().generate(
        "judge", f"{body}\n\nQuestion: {item.question}\nReference answer: {item.reference_answer}",
        system=CRITIC_SYSTEM, schema=Critique, temperature=0.0)


def draft_single(kind: str, c: dict, idx: int) -> GoldItem | None:
    llm = get_llm()
    tmpl = LOOKUP if kind == "lookup" else CONCEPTUAL
    prompt = tmpl.format(display_id=display_id(c), title=c["title"], text=_passage(c))
    d: Draft = llm.generate("judge", prompt, system=DRAFT_SYSTEM, schema=Draft, temperature=0.7)
    quote = d.evidence_quotes[0] if d.evidence_quotes else ""
    item = GoldItem(
        id=f"{kind[:4]}-{idx:03d}", type=kind, question=d.question.strip(), reference_answer=d.answer.strip(),
        evidence=[_evidence(c, quote)], source_chunk_ids=[c["chunk_id"]], drafted_by=llm_model("judge"),
    )
    cr = critique(item, [_critic_passage(c)])
    item.auto_checks = {"quote_found": _quote_found(c, quote), **cr.model_dump()}
    if kind == "lookup":
        item.auto_checks["names_report"] = display_id(c).lower() in item.question.lower()
    else:
        item.auto_checks["no_id_leak"] = c["report_number"].lower() not in item.question.lower()
    return item


def draft_synthesis(a: dict, b: dict, idx: int, cross: bool) -> GoldItem | None:
    d: Draft = get_llm().generate(
        "judge", SYNTHESIS.format(rn_a=a["report_number"], rn_b=b["report_number"],
                                text_a=_passage(a), text_b=_passage(b)),
        system=DRAFT_SYSTEM, schema=Draft, temperature=0.7)
    qa = d.evidence_quotes[0] if d.evidence_quotes else ""
    qb = d.evidence_quotes[1] if len(d.evidence_quotes) > 1 else ""
    item = GoldItem(
        id=f"synt-{idx:03d}", type="synthesis", question=d.question.strip(), reference_answer=d.answer.strip(),
        evidence=[_evidence(a, qa), _evidence(b, qb)], source_chunk_ids=[a["chunk_id"], b["chunk_id"]],
        drafted_by=llm_model("judge"),
    )
    cr = critique(item, [_critic_passage(a), _critic_passage(b)])
    item.auto_checks = {"quote_found": _quote_found(a, qa) and _quote_found(b, qb), "cross_report": cross,
                        **cr.model_dump()}
    return item


def draft_unanswerable(c: dict, idx: int, retriever) -> GoldItem | None:
    from retrieval.pipeline import LADDER

    d: Draft = get_llm().generate("judge", UNANSWERABLE.format(text=_passage(c)), system=DRAFT_SYSTEM,
                                  schema=Draft, temperature=0.7)
    q = d.question.strip()
    cfg = LADDER["r5_router"].model_copy(update={"top_k": 10})
    hits = retriever.retrieve(q, cfg).hits
    body = "\n\n".join(f"[{i + 1}] {h.report_number} p.{h.page_start}\n{h.content}" for i, h in enumerate(hits))
    chk: CorpusCheck = get_llm().generate(
        "judge", f"Question: {q}\n\nPassages:\n{body}",
        system="Decide strictly whether ANY passage directly answers the question (a specific, complete answer, "
               "not just the same topic).", schema=CorpusCheck, temperature=0.0)
    return GoldItem(
        id=f"unan-{idx:03d}", type="unanswerable", question=q, reference_answer="", evidence=[],
        source_chunk_ids=[c["chunk_id"]], drafted_by=llm_model("judge"),
        auto_checks={"corpus_check_passed": not chk.answered_by_any_passage, "corpus_check_note": chk.which,
                     "top10": [f"{h.report_number} p.{h.page_start}" for h in hits]},
    )


def llm_model(role: str) -> str:
    from generation.llm import _chain
    return _chain(role)[0]


def passes(item: GoldItem) -> bool:
    a = item.auto_checks
    if item.type == "unanswerable":
        return bool(a.get("corpus_check_passed"))
    ok = a.get("quote_found") and a.get("self_contained") and a.get("answerable_from_sources") and a.get("answer_supported")
    if item.type == "lookup":
        ok = ok and a.get("names_report")
    if item.type == "conceptual":
        ok = ok and a.get("no_id_leak")
    return bool(ok)


def select(items: list[GoldItem], n: int, rng: random.Random) -> list[GoldItem]:
    out: list[GoldItem] = []
    for kind, share in MIX.items():
        pool = [i for i in items if i.type == kind and passes(i)]
        rng.shuffle(pool)
        out.extend(pool[: round(n * share)])
    return out


# ----------------------------------------------------------------------------- main
def main(n: int, workers: int) -> None:
    rng = random.Random(SEED)
    get_llm().strict = True   # one drafting model per set; stop cleanly on quota (re-run resumes from the cache)
    with psycopg.connect(settings.database_url) as conn:
        chunks = source_chunks(conn)
        text_chunks = [c for c in chunks if c["chunk_type"] == "text"]
        by_id = {c["chunk_id"]: c for c in chunks}
        want = {k: int(n * MIX[k] * OVERSAMPLE[k] + 0.5) for k in MIX}
        print(f"{len(chunks)} candidate chunks from {len({c['ntrs_id'] for c in chunks})} reports; drafting {want}")

        lookup_src = spread(chunks, want["lookup"], rng)                 # tables allowed: good lookups
        concept_src = spread(text_chunks, want["conceptual"], rng)
        unans_src = spread(text_chunks, want["unanswerable"], rng)
        pairs: list[tuple[dict, dict, bool]] = []
        for c in spread(text_chunks, want["synthesis"] * 3, rng):
            if len(pairs) >= want["synthesis"]:
                break
            cross = len(pairs) % 2 == 1
            nb = neighbour(conn, c, same_doc=not cross)
            if nb and nb in by_id:
                pairs.append((c, by_id[nb], cross))

    items: list[GoldItem] = []
    jobs = (
        [(draft_single, ("lookup", c, i)) for i, c in enumerate(lookup_src)]
        + [(draft_single, ("conceptual", c, i)) for i, c in enumerate(concept_src)]
        + [(draft_synthesis, (a, b, i, cross)) for i, (a, b, cross) in enumerate(pairs)]
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, *args) for fn, args in jobs]
        quota_hit = False
        for f in tqdm(futs, desc="draft"):
            try:
                if (it := f.result()) is not None:
                    items.append(it)
            except QuotaExhausted as e:
                quota_hit = True
                for other in futs:
                    other.cancel()
                tqdm.write(f"  {e}; stopping. Re-run later: cached drafts are reused.")
                break
            except Exception as e:
                tqdm.write(f"  draft failed: {e!r}"[:200])
    if quota_hit:
        save_items(CANDIDATES_PATH, items)
        raise SystemExit(f"Quota exhausted after {len(items)} drafts (saved to {CANDIDATES_PATH.name}).")

    # unanswerable drafts need the retriever (GPU + one DB connection), so they run sequentially
    from retrieval.pipeline import Retriever

    retriever = Retriever()
    for i, c in enumerate(tqdm(unans_src, desc="unanswerable")):
        try:
            items.append(draft_unanswerable(c, i, retriever))
        except QuotaExhausted as e:
            save_items(CANDIDATES_PATH, items)
            raise SystemExit(f"{e}; saved {len(items)} candidates. Re-run later to finish.")
        except Exception as e:
            tqdm.write(f"  unanswerable failed: {e!r}"[:200])

    save_items(CANDIDATES_PATH, items)
    final = select(items, n, rng)
    save_items(GOLDEN_PATH, final)
    print(f"\n{len(items)} candidates -> {CANDIDATES_PATH.name}")
    for kind in MIX:
        k_all = [i for i in items if i.type == kind]
        print(f"  {kind:13} drafted {len(k_all):3}  passed checks {sum(passes(i) for i in k_all):3}  "
              f"selected {sum(i.type == kind for i in final):3}")
    print(f"{len(final)} items -> {GOLDEN_PATH.name}. Next: python -m eval.verify_golden")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="size of the final golden set")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    main(args.n, args.workers)
