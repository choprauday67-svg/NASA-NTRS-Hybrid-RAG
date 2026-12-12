"""Fast unit tests: no database, GPU, network or API key needed.

    python -m pytest -q
"""
from __future__ import annotations

import pytest

from eval.metrics import retrieval_metrics
from eval.schema import Evidence, GoldItem
from eval.stats import cohen_kappa, mean_ci, paired_diff
from generation.gemini_rag import iter_citation_refs, parse_citations
from generation.verify_citations import split_sentences
from ingestion.load_db import clean_section_path, find_report_number
from ingestion.parse_chunk import HARD_MAX_TOKENS, chunk_fixed, chunk_layout, ntok, strip_noise
from retrieval.hybrid_search import Hit
from retrieval.router import Router


# ----------------------------------------------------------------------------- citations
def _hit(cid, rn, p0, p1, nid=1) -> Hit:
    return Hit(chunk_id=cid, ntrs_id=nid, report_number=rn, title="t", pub_year=2020, center="GRC",
               chunk_type="text", section_path=None, page_start=p0, page_end=p1, content="c",
               context_header="h", score=1.0)


@pytest.mark.parametrize("text,expected", [
    ("x [NASA/TM-2019-220296, p. 14].", [("NASA/TM-2019-220296", 14)]),
    ("x [A-1, pp. 6-7].", [("A-1", 6), ("A-1", 7)]),
    ("x [A, p. 4, p. 16].", [("A", 4), ("A", 16)]),
    ("x [A, p. 1; B, p. 9].", [("A", 1), ("B", 9)]),
    ("x [S1] and [Fig. 3] are not citations.", []),
])
def test_citation_forms(text, expected):
    assert list(iter_citation_refs(text)) == expected


def test_citation_validity_uses_page_range():
    hits = [_hit(1, "NASA/TM-2019-220296", 4, 6)]
    cites = parse_citations("a [NASA/TM-2019-220296, p. 5]. b [NASA/TM-2019-220296, p. 9].", hits)
    assert [c.valid for c in cites] == [True, False]


def test_source_labels_resolve_to_report_numbers():
    hits = [_hit(1, "GRC-E-DAA-TN56550", 2, 3)]
    cites = parse_citations("Altitude up to 100,000 ft [S1, p. 2-3].", hits)
    assert [(c.report_number, c.page, c.valid) for c in cites] == [("GRC-E-DAA-TN56550", 2, True), ("GRC-E-DAA-TN56550", 3, True)]


def test_numeric_source_labels_resolve():
    hits = [_hit(1, "A-1", 2, 3), _hit(2, "B-2", 7, 7)]
    got = [(c.report_number, c.page, c.valid) for c in parse_citations("x [1, p. 2]. y [1,2, p. 7].", hits)]
    assert got == [("A-1", 2, True), ("A-1", 7, False), ("B-2", 7, True)]


def test_sentence_split_keeps_citations_whole():
    s = split_sentences("Thrust was 2 N [X, p. 16]. Isp was 230 s [Y, pp. 3-4].\nNo cite.")
    assert s == ["Thrust was 2 N [X, p. 16].", "Isp was 230 s [Y, pp. 3-4].", "No cite."]


# ----------------------------------------------------------------------------- router
class _FakeConn:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, *_):
        return self

    def fetchall(self):
        return self.rows


@pytest.fixture
def router():
    return Router(_FakeConn([
        (20190031945, "NASA/TM-2019-220296", ["GRC-E-DAA-TN70505"]),
        (20230017521, "AIAA 2024-1330", []),
        (20230017796, "NASA/TM-20230017796", ["AIAA–2024–1330"]),
    ]))


def test_router_id_lookup(router):
    r = router.route("What does nasa tm 2019 220296 conclude?")
    assert r.kind == "lookup" and r.ntrs_ids == [20190031945]


def test_router_shared_id_maps_to_both_records(router):
    assert sorted(router.route("Results of AIAA 2024-1330").ntrs_ids) == [20230017521, 20230017796]


@pytest.mark.parametrize("q,center,year", [
    ("Hall thruster reports from Glenn since 2020", "GRC", 2020),
    ("hot-fire testing at Marshall", None, None),           # location, not authorship
    ("Marshall publications after 2019", "MSFC", 2020),
    ("specific impulse of green propellants", None, None),
])
def test_router_filters(router, q, center, year):
    r = router.route(q)
    assert (r.center, r.min_year) == (center, year)


# ----------------------------------------------------------------------------- chunking
PAGES = [
    "# Title of Report\n## 1. Introduction\n" + ("Intro sentence about thrusters. " * 60),
    "## 2. Results\n| a | b |\n|---|---|\n| 1 | 2 |\n\n" + ("Result sentence about erosion. " * 120),
    "## References\n[1] Someone, 2019.\nConference 2019\n",
]


def test_layout_chunks_keep_tables_sections_and_budget():
    chunks = chunk_layout(1, strip_noise(PAGES))
    assert any(c.chunk_type == "table" for c in chunks)
    assert all(c.n_tokens <= HARD_MAX_TOKENS for c in chunks)
    assert any(c.section_path and c.section_path.endswith("2. Results") for c in chunks)
    assert not any("Someone, 2019" in c.content for c in chunks)          # references stripped


def test_fixed_chunks_respect_budget_and_pages():
    chunks = chunk_fixed(1, strip_noise(PAGES))
    assert all(ntok(c.content) <= HARD_MAX_TOKENS for c in chunks)
    assert chunks[0].page_start == 1 and chunks[-1].page_end >= 2


def test_report_number_recovery_and_path_cleanup():
    assert find_report_number(["NASA/TM—2019-220296\n..."]) == "NASA/TM-2019-220296"
    assert find_report_number(["NASA/TM-20240009644"]) == "NASA/TM-20240009644"
    assert clean_section_path("My Title > My Title > 2 Results", "My Title", []) == "2 Results"


# ----------------------------------------------------------------------------- metrics + stats
def _item(evidence, kind="lookup"):
    return GoldItem(id="x", type=kind, question="q", reference_answer="a", evidence=evidence)


def test_retrieval_metrics_page_level():
    item = _item([Evidence(ntrs_id=1, report_number="R", pages=[5]),
                  Evidence(ntrs_id=2, report_number="S", pages=[9])], "synthesis")
    hits = [{"ntrs_id": 3, "page_start": 1, "page_end": 1}, {"ntrs_id": 1, "page_start": 4, "page_end": 6},
            {"ntrs_id": 2, "page_start": 1, "page_end": 2}]
    m = retrieval_metrics(hits, item, k=5)
    assert m["mrr"] == 0.5 and m["recall"] == 0.5 and m["precision"] == 0.2 and m["doc_hit"] == 1.0


def test_unanswerable_has_no_retrieval_metrics():
    assert retrieval_metrics([], _item([], "unanswerable")) is None


def test_stats():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    m, lo, hi, n = mean_ci([1, 0, 1, None, 1])
    assert n == 4 and lo <= m <= hi
    d = paired_diff([0] * 30, [1] * 30)
    assert d["diff"] == 1 and d["p"] < 0.05


def test_quote_in_context():
    from eval.metrics import quote_in_context
    ctx = "In altitude mode, conditions up to 100,000 feet (8 Torr) are maintained in the test chamber."
    assert quote_in_context("conditions up to 100,000 feet (8 Torr) are maintained", ctx)
    assert quote_in_context("Conditions up to 100,000 ft (8 Torr) are maintained in the test chamber", ctx)
    assert not quote_in_context("the chamber reaches 1e-9 Torr using cryopumps", ctx)
    assert not quote_in_context("", ctx)
