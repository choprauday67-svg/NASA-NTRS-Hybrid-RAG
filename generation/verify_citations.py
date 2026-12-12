"""Claim-level citation verification: is each cited sentence actually supported by the chunk it cites?

1. Split the answer into sentences, each with its citations (citations are masked first, so the
   "p." inside "[X, p. 16]" can't be mistaken for a sentence end).
2. Deterministic check: a citation that points to no retrieved chunk is unsupported straight away.
3. One structured LLM call (fast model) judges every remaining sentence against the exact text of
   the chunks it cites -- not the whole context -- so "supported" means "supported by the cited source".
   Sentences with no citation are judged against all retrieved chunks.
4. Unsupported sentences are removed. If nothing supported is left, the caller abstains.

Reports citation_precision = supported / checked cited sentences (the eval reuses it).
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from generation.gemini_rag import parse_citations
from generation.llm import UsageLog, get_llm
from retrieval.hybrid_search import Hit

SENT_SPLIT_RE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9(*\-])|\n+")
MASK_RE = re.compile(r"\[[^\[\]]*\]")

JUDGE_SYSTEM = """You verify citations in answers built from NASA technical reports.
For each claim you get the claim text and the exact source passages it cites.
A claim is SUPPORTED only if the cited passages state it or directly imply it, including every number,
unit, and condition. Paraphrase is fine. A claim that adds facts not in the passages, mixes up
values, or needs outside knowledge is NOT supported. Judge each claim independently."""


class ClaimVerdict(BaseModel):
    claim_id: int
    supported: bool
    reason: str


class Verdicts(BaseModel):
    verdicts: list[ClaimVerdict]


class VerificationResult(BaseModel):
    answer: str                    # answer with unsupported sentences removed ("" if none left)
    checked: int                   # sentences carrying at least one citation
    supported: int
    uncited: int                   # sentences with no citation (judged against all retrieved chunks)
    removed: list[dict]
    citation_precision: float


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends, never inside [...] (citations contain "p. 16")."""
    saved: list[str] = []

    def mask(m: re.Match) -> str:
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"

    masked = MASK_RE.sub(mask, text)
    parts = [p.strip() for p in SENT_SPLIT_RE.split(masked) if p and p.strip()]
    return [re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m.group(1))], p) for p in parts]


def verify(answer: str, hits: list[Hit], usage: UsageLog) -> VerificationResult:
    by_id = {h.chunk_id: h for h in hits}
    sentences = split_sentences(answer)
    claims: list[tuple[int, str, list[Hit]]] = []
    verdict: dict[int, tuple[bool, str]] = {}
    uncited = 0

    for i, s in enumerate(sentences):
        cites = parse_citations(s, hits)
        if not cites:
            uncited += 1
            claims.append((i, s, hits))
            continue
        if not all(c.valid for c in cites):
            verdict[i] = (False, "cites a report/page that was not retrieved")
            continue
        cited = list({cid: by_id[cid] for c in cites for cid in c.chunk_ids}.values())
        claims.append((i, s, cited))

    if claims:
        parts = []
        for i, s, cited in claims:
            passages = "\n\n".join(f"<<{h.report_number}, pp. {h.page_start}-{h.page_end}>>\n{h.content}" for h in cited)
            label = "Cited passages" if cited is not hits else "Passages (claim has no citation; judge against all)"
            parts.append(f"### Claim {i}\n{s}\n\n{label}:\n{passages}")
        res = get_llm().generate("fast", "\n\n".join(parts), system=JUDGE_SYSTEM, schema=Verdicts,
                                 temperature=0.0, usage=usage)
        got = {v.claim_id: v for v in res.verdicts}
        for i, _, _ in claims:
            v = got.get(i)
            verdict[i] = (v.supported, v.reason) if v else (False, "verifier returned no verdict")

    removed = [{"sentence": sentences[i], "reason": r} for i, (ok, r) in sorted(verdict.items()) if not ok]
    kept = [s for i, s in enumerate(sentences) if verdict.get(i, (True, ""))[0]]
    cited_ids = [i for i in verdict if parse_citations(sentences[i], hits)]
    checked = len(cited_ids)
    supported_cited = sum(verdict[i][0] for i in cited_ids)
    any_supported = any(ok for ok, _ in verdict.values())
    return VerificationResult(
        answer=" ".join(kept) if any_supported else "",
        checked=checked, supported=supported_cited, uncited=uncited, removed=removed,
        citation_precision=supported_cited / checked if checked else 0.0,
    )
