"""Retrieval metrics (page-level relevance) and the LLM-as-judge for generation metrics.

Relevance: a retrieved chunk is relevant to an evidence unit if it comes from the same report and
its page range overlaps the evidence pages. Gold is page-level, so fixed and layout chunks are
scored against the same labels.

  precision@k = relevant retrieved chunks / k
  recall@k    = evidence units covered by >=1 retrieved chunk / evidence units  (synthesis has 2)
  mrr@k       = 1 / rank of the first relevant chunk (0 if none)
  doc_hit@k   = any chunk from a gold report in the top k (looser, report-level)

Generation metrics come from one judge call per answer (see JUDGE_SYSTEM):
  faithfulness       = supported claims / claims, against the context the generator actually saw
  correctness        = 0 / 0.5 / 1 vs the reference answer (answerable questions only)
  abstained          = whether the answer declines; abstention accuracy = abstained == unanswerable
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from eval.schema import Evidence, GoldItem
from generation.llm import UsageLog, get_llm


def _overlaps(ntrs_id: int, p0: int, p1: int, ev: Evidence) -> bool:
    return ntrs_id == ev.ntrs_id and any(p0 <= p <= p1 for p in ev.pages)


def retrieval_metrics(hits: list[dict], item: GoldItem, k: int = 5) -> dict | None:
    """hits: dicts with ntrs_id, page_start, page_end (ranked). None for unanswerable items."""
    if not item.answerable or not item.evidence:
        return None
    top = hits[:k]
    rel = [any(_overlaps(h["ntrs_id"], h["page_start"], h["page_end"], ev) for ev in item.evidence) for h in top]
    covered = [any(_overlaps(h["ntrs_id"], h["page_start"], h["page_end"], ev) for h in top) for ev in item.evidence]
    first = next((i for i, r in enumerate(rel, 1) if r), None)
    gold_docs = {ev.ntrs_id for ev in item.evidence}
    return {
        "precision": sum(rel) / k,
        "recall": sum(covered) / len(covered),
        "mrr": 1 / first if first else 0.0,
        "hit": float(first is not None),
        "doc_hit": float(any(h["ntrs_id"] in gold_docs for h in top)),
    }


# ----------------------------------------------------------------------------- judge
JUDGE_SYSTEM = """You grade answers from a question-answering system over NASA technical reports. Be strict and consistent.

1. abstained: true if the answer declines to answer or says the information is not available, as its main
   message. An answer that gives substantive content plus a caveat is NOT an abstention.
2. correctness (only if a reference answer is given; else 0): compare the answer's substance with the reference.
   1 = all key facts of the reference are present and nothing contradicts it;
   0.5 = partially correct (some key facts missing, or minor errors);
   0 = wrong, contradicts the reference, or abstained.
   Extra correct detail beyond the reference is fine. Ignore citation formatting.
3. claims: list each atomic factual claim the answer makes (skip citations, hedges, and restatements of the
   question). For each claim, first copy into `evidence` the exact sentence or phrase from the PROVIDED
   PASSAGES that supports it (verbatim, no paraphrase), or "" if no passage supports it. Then set
   supported=true only if that evidence states or directly implies the claim, including numbers and units.
   Outside knowledge does not count, even if true. If abstained, return no claims."""


_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def quote_in_context(quote: str, context: str, min_overlap: float = 0.6) -> bool:
    """Is `quote` (approximately) a passage from `context`? Exact match after normalisation, or >= 60% of the
    quote's word 4-grams found in the context (tolerates the small edits models make when copying)."""
    q, c = _words(quote), _words(context)
    if len(q) < 3:
        return False
    if " ".join(q) in " ".join(c):
        return True
    grams = lambda w: {tuple(w[i:i + 4]) for i in range(len(w) - 3)}
    qg = grams(q)
    return bool(qg) and len(qg & grams(c)) / len(qg) >= min_overlap


class Claim(BaseModel):
    claim: str
    evidence: str               # verbatim supporting text from the passages, checked in code below
    supported: bool


class Judgement(BaseModel):
    abstained: bool
    correctness: float          # 0, 0.5 or 1 (numeric enums aren't reliable in response schemas; snapped below)
    claims: list[Claim]
    rationale: str


def judge(item: GoldItem, answer: str, context: str, usage: UsageLog) -> dict:
    ref = item.reference_answer if item.answerable else "(none: this question is NOT answerable from the corpus)"
    prompt = (f"Question: {item.question}\n\nReference answer: {ref}\n\n"
              f"Passages the system retrieved:\n{context or '(none)'}\n\nSystem answer:\n{answer}")
    j: Judgement = get_llm().generate("judge", prompt, system=JUDGE_SYSTEM, schema=Judgement,
                                      temperature=0.0, usage=usage)
    # A claim counts as supported only if the judge says so AND its quoted evidence is really in the context:
    # without the quote check, a lenient judge marks everything supported (faithfulness was 1.000 on every step).
    for c in j.claims:
        c.supported = c.supported and quote_in_context(c.evidence, context)
    n = len(j.claims)
    return {
        "abstained": j.abstained,
        "correctness": min((0.0, 0.5, 1.0), key=lambda v: abs(v - j.correctness)) if item.answerable else None,
        "faithfulness": (sum(c.supported for c in j.claims) / n) if (n and not j.abstained) else None,
        "n_claims": n,
        "abstention_correct": float(j.abstained == (not item.answerable)),
        "unsupported_claims": [c.claim for c in j.claims if not c.supported],
        "rationale": j.rationale,
    }
