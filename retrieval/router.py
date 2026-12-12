"""Query router: turns a raw question into SearchParams overrides, before any retrieval.

1. Report-ID lookup: vector search is bad at identifiers ("NASA/TM-2019-220296", "IEPC-2019-836",
   "GRC-E-DAA-TN70505", 11-digit NTRS IDs). Any ID-like token that matches a known report
   number limits the search to that report's chunks.
2. Metadata filters: "since 2020", "after 2019" -> min_year; "reports from Glenn",
   "published by Marshall" -> center. Rule-based (deterministic, free, testable).
   A center is only a filter when the wording is about AUTHORSHIP. "tested at Marshall" is about
   where a test happened (a Goddard paper can describe a Marshall test), so it stays a search term.
"""
from __future__ import annotations

import re

import psycopg
from pydantic import BaseModel

CENTERS = {
    "GRC": ["glenn", "grc"], "MSFC": ["marshall", "msfc"], "GSFC": ["goddard", "gsfc"],
    "LaRC": ["langley", "larc"], "JPL": ["jet propulsion laboratory", "jpl"], "JSC": ["johnson space", "jsc"],
    "KSC": ["kennedy", "ksc"], "ARC": ["ames"], "AFRC": ["armstrong flight", "afrc"], "SSC": ["stennis", "ssc"],
}
# Tokens that contain a digit and look like identifiers (letters, digits, / - _ –), length >= 5.
ID_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9/_\-‐-― ]{3,}[0-9]")
YEAR_PATTERNS = [
    (re.compile(r"\b(?:since|from|starting(?: in)?|in or after)\s+((?:19|20)\d{2})\b", re.I), 0),
    (re.compile(r"\b((?:19|20)\d{2})\s+(?:or later|onwards?|and later|and after)\b", re.I), 0),
    (re.compile(r"\b(?:after|post-?)\s*((?:19|20)\d{2})\b", re.I), 1),
]


def norm_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


class Route(BaseModel):
    kind: str = "search"                 # "lookup" when a report ID was matched
    ntrs_ids: list[int] | None = None
    matched_ids: list[str] = []
    min_year: int | None = None
    center: str | None = None


class Router:
    def __init__(self, conn: psycopg.Connection) -> None:
        self.id_index: dict[str, set[int]] = {}   # one ID can belong to several records (paper + TM)
        for ntrs_id, rn, others in conn.execute(
            "SELECT ntrs_id, report_number, other_report_numbers FROM documents"
        ).fetchall():
            for ident in [str(ntrs_id), rn, *others]:
                key = norm_id(ident)
                if len(key) >= 5:
                    self.id_index.setdefault(key, set()).add(ntrs_id)

    def _match_ids(self, query: str) -> tuple[list[int], list[str]]:
        ids, names = [], []
        # try progressively shorter windows inside each ID-like span ("report NASA/TM-2019-220296 says")
        for span in ID_TOKEN_RE.findall(query):
            words = span.split()
            for n in range(len(words), 0, -1):
                for i in range(len(words) - n + 1):
                    cand = " ".join(words[i:i + n])
                    key = norm_id(cand)
                    new = sorted(self.id_index.get(key, set()) - set(ids))
                    if new:
                        ids.extend(new)
                        names.append(cand)
        return ids, names

    def route(self, query: str) -> Route:
        r = Route()
        ids, names = self._match_ids(query)
        if ids:
            r.kind, r.ntrs_ids, r.matched_ids = "lookup", ids, names
        for pat, offset in YEAR_PATTERNS:
            if m := pat.search(query):
                r.min_year = int(m.group(1)) + offset
                break
        q = query.lower()
        for code, names_ in CENTERS.items():
            if any(_authorship(q, n) for n in names_):
                r.center = code
                break
        return r


def _authorship(q: str, name: str) -> bool:
    n = re.escape(name)
    lead = rf"\b(?:from|by|authored by|published by|written by)\s+(?:nasa\s+)?{n}\b"
    trail = (rf"\b{n}(?:'s)?\s+(?:research\s+center\s+|space\s+flight\s+center\s+)?"
             rf"(?:reports?|papers?|publications?|documents?|authors?|memorand\w*)\b")
    return bool(re.search(lead, q) or re.search(trail, q))
