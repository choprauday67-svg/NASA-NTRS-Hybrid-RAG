"""Answer generation over retrieved NTRS chunks, plus the full RAG ladder (retrieval + generation).

    python -m generation.gemini_rag "What erosion was observed on the 12-kW Hall thruster?"
    python -m generation.gemini_rag "Who won the 2022 World Cup?"          # should abstain
    python -m generation.gemini_rag "..." --step g1_grounded

Two prompts, so the ablation can measure the prompt by itself:
- basic:    "answer from the context" (typical naive RAG prompt)
- grounded: every claim cited as [REPORT_NUMBER, p. N]; explicit abstention when context lacks it
"""
from __future__ import annotations

import argparse
import re
import time
from typing import Literal

from pydantic import BaseModel

from generation.llm import UsageLog, get_llm
from retrieval.hybrid_search import Hit
from retrieval.pipeline import LADDER as RETRIEVAL_LADDER
from retrieval.pipeline import RetrievalConfig, Retriever

Prompt = Literal["basic", "grounded"]
ABSTAIN_TEXT = "The retrieved NASA reports do not contain enough information to answer this question."

BASIC_SYSTEM = "You are a helpful assistant. Answer the user's question using the provided context."

GROUNDED_SYSTEM = """You are a NASA technical-reports research assistant. Answer ONLY from the numbered sources provided.

Rules:
1. Every factual sentence must end with at least one citation in exactly this form: [REPORT_NUMBER, p. PAGE]
   using the REPORT NUMBER written in the source header (not the [S1]/[S2] label) and one page from that
   source's page range, e.g. [NASA/TM-2019-220296, p. 14]. Never invent report numbers or pages.
2. Do not use outside knowledge, even if you are confident. Numbers, units and test conditions must be
   copied exactly as they appear in the sources.
3. If the sources contain NONE of the information needed, set answerable=false and leave the answer empty.
   If they answer the question fully or partly, set answerable=true and answer; for a partial answer,
   say clearly which part the sources do not cover.
4. Be concise and technical: 2-6 sentences unless the question asks for a list."""


class GeneratedAnswer(BaseModel):
    # answer first: models that must emit the flag before writing tend to mark answerable questions false
    answer: str
    answerable: bool


class Citation(BaseModel):
    report_number: str
    page: int
    valid: bool                       # matches a retrieved chunk (report + page within its range)
    chunk_ids: list[int] = []


class RAGAnswer(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[Citation]
    hits: list[Hit]
    timings_ms: dict[str, float]
    usage: dict
    verification: dict | None = None


# Any [...] group that contains a page marker. Handles the forms models actually produce:
#   [NASA/TM-2019-220296, p. 14]   [X, pp. 6-7]   [X, p. 4, p. 16]   [X, p. 4; Y, p. 9]
BRACKET_RE = re.compile(r"\[([^\[\]]*?\bpp?\.\s*\d[^\[\]]*)\]")
PART_RE = re.compile(r"^\s*(.+?),\s*(pp?\..*)$")
PAGE_RE = re.compile(r"\d+")


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        pages = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
        head = f"[S{i}] {h.report_number}, {pages} | {h.title}"
        if h.section_path:
            head += f" | {h.section_path}"
        blocks.append(f"{head}\n{h.content}")
    return "\n\n---\n\n".join(blocks)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def iter_citation_refs(text: str):
    """Yield (report_number, page) for every page reference inside citation brackets."""
    for m in BRACKET_RE.finditer(text):
        for part in m.group(1).split(";"):
            pm = PART_RE.match(part)
            if not pm:
                continue
            rn = pm.group(1).strip()
            # "pp. 6-7" -> 6 and 7; "p. 4, p. 16" -> 4 and 16
            for page in PAGE_RE.findall(pm.group(2)):
                yield rn, int(page)


SOURCE_LABEL_RE = re.compile(r"^\s*S?(\d{1,2})\s*$", re.I)   # "S1" or "1" = position in the source list


def parse_citations(answer: str, hits: list[Hit]) -> list[Citation]:
    out: list[Citation] = []
    seen: set[tuple[str, int]] = set()
    for raw_rn, page in iter_citation_refs(answer):
        # "[S1, p. 3]", "[1, p. 3]", "[1,2, p. 3]" -> the report(s) shown at those positions
        labels = [SOURCE_LABEL_RE.match(x) for x in raw_rn.split(",")]
        if all(labels) and all(1 <= int(m.group(1)) <= len(hits) for m in labels):
            names = list(dict.fromkeys(hits[int(m.group(1)) - 1].report_number for m in labels))
        else:
            names = [raw_rn]
        for rn in names:
            _add_citation(out, seen, rn, page, hits)
    return out


def _add_citation(out: list, seen: set, rn: str, page: int, hits: list[Hit]) -> None:
    if (rn, page) in seen:
        return
    seen.add((rn, page))
    ids = [h.chunk_id for h in hits if _norm(h.report_number) == _norm(rn) and h.page_start <= page <= h.page_end]
    out.append(Citation(report_number=rn, page=page, valid=bool(ids), chunk_ids=ids))


def generate(question: str, hits: list[Hit], prompt: Prompt, usage: UsageLog) -> tuple[str, bool]:
    llm = get_llm()
    sources = format_sources(hits) if hits else "(no sources retrieved)"
    if prompt == "basic":
        text = llm.generate("gen", f"Context:\n{sources}\n\nQuestion: {question}", system=BASIC_SYSTEM, usage=usage)
        return text.strip(), False
    res = llm.generate(
        "gen", f"Sources:\n\n{sources}\n\nQuestion: {question}",
        system=GROUNDED_SYSTEM, schema=GeneratedAnswer, usage=usage,
    )
    text = res.answer.strip()
    # Trust the content over the flag: a cited, substantive answer counts as an answer even if the
    # model also set answerable=false (seen with Gemma); an empty or uncited "no info" answer abstains.
    if not text or (not res.answerable and not parse_citations(text, hits)):
        return ABSTAIN_TEXT, True
    return text, False


# ----------------------------------------------------------------------------- full ladder
class RAGConfig(BaseModel):
    name: str
    retrieval: RetrievalConfig
    prompt: Prompt = "basic"
    verify: bool = False


_R = RETRIEVAL_LADDER
LADDER: dict[str, RAGConfig] = {c.name: c for c in [
    *(RAGConfig(name=n, retrieval=r) for n, r in _R.items()),                     # r0..r5, basic prompt
    RAGConfig(name="g1_grounded", retrieval=_R["r5_router"], prompt="grounded"),  # + citation/abstention prompt
    RAGConfig(name="g2_verified", retrieval=_R["r5_router"], prompt="grounded", verify=True),  # + claim check
]}
DEFAULT = LADDER["g2_verified"]


class RAG:
    def __init__(self) -> None:
        self.retriever = Retriever()

    def answer(self, question: str, cfg: RAGConfig = DEFAULT) -> RAGAnswer:
        usage = UsageLog()
        t0 = time.perf_counter()
        ret = self.retriever.retrieve(question, cfg.retrieval)
        timings = {f"retrieval_{k}": v for k, v in ret.timings_ms.items()}

        t1 = time.perf_counter()
        text, abstained = generate(question, ret.hits, cfg.prompt, usage)
        timings["generate"] = round((time.perf_counter() - t1) * 1000, 1)

        verification = None
        if cfg.verify and not abstained:
            from generation.verify_citations import verify

            t2 = time.perf_counter()
            v = verify(text, ret.hits, usage)
            timings["verify"] = round((time.perf_counter() - t2) * 1000, 1)
            verification = v.model_dump(exclude={"answer"})
            text, abstained = (v.answer, False) if v.answer else (ABSTAIN_TEXT, True)

        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        return RAGAnswer(
            question=question, answer=text, abstained=abstained,
            citations=[] if abstained else parse_citations(text, ret.hits),
            hits=ret.hits, timings_ms=timings, usage=usage.summary(), verification=verification,
        )


def _print(a: RAGAnswer) -> None:
    print(f"\nQ: {a.question}\n\nA: {a.answer}\n")
    for c in a.citations:
        print(f"  [{c.report_number}, p. {c.page}] {'ok' if c.valid else 'NOT IN RETRIEVED CHUNKS'}")
    if a.verification:
        v = a.verification
        print(f"verification: {v['supported']}/{v['checked']} cited sentences supported, "
              f"{len(v['removed'])} removed, citation precision {v['citation_precision']:.2f}")
    print(f"\nsources: {[f'{h.report_number} p.{h.page_start}' for h in a.hits]}")
    print(f"timings (ms): {a.timings_ms}\nusage: {a.usage}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--step", default=DEFAULT.name, choices=list(LADDER))
    args = ap.parse_args()
    _print(RAG().answer(args.question, LADDER[args.step]))
