"""Quick retrieval sanity check across every ablation step (not the real eval -- that's Phase 4).

    python -m scripts.smoke_retrieval

Each probe states which report SHOULD come back; we print the rank of the first hit from that
report at each ladder step, plus per-stage latency.
"""
from __future__ import annotations

import statistics

import psycopg

from config import settings
from retrieval.pipeline import LADDER, Retriever

# (question, ntrs_id expected in top 5). IDs looked up from the 25-doc smoke corpus at runtime.
PROBES = [
    ("What does NASA/TM-2019-220296 say about control technology needs for electrified aircraft?", "NASA/TM-2019-220296"),
    ("IEPC-2019-836 solar electric propulsion project overview", "IEPC-2019-836"),
    ("What is the status of the 12-kW Hall current thruster qualification?", "NTRS-20250003901"),
    ("Dynamic analysis of the STARC-ABL turboelectric propulsion system operability", "NASA/TM-2019-220352"),
    ("LMP-103S green propellant thruster hot-fire testing", "GSFC-E-DAA-TN54891"),
    ("reaction control system blowdown propulsion concept for a transit habitat", "NASA/TP-20240015687"),
]


def main() -> None:
    with psycopg.connect(settings.database_url) as c:
        ids = dict(c.execute("SELECT report_number, ntrs_id FROM documents").fetchall())
    r = Retriever()
    r.retrieve("warm up the models")  # first call loads embedder/reranker onto the GPU

    header = f"{'step':10} " + " ".join(f"q{i + 1:<3}" for i in range(len(PROBES))) + "  hit@5  p50ms  p95ms"
    print(header)
    print("-" * len(header))
    for name, cfg in LADDER.items():
        ranks, lat = [], []
        for q, rn in PROBES:
            res = r.retrieve(q, cfg)
            lat.append(res.timings_ms["total"])
            rank = next((i for i, h in enumerate(res.hits, 1) if h.ntrs_id == ids.get(rn)), None)
            ranks.append(rank)
        hit = sum(x is not None for x in ranks) / len(ranks)
        p95 = sorted(lat)[max(0, int(len(lat) * 0.95) - 1)]
        cells = " ".join(f"{(str(x) if x else '-'):<4}" for x in ranks)
        print(f"{name:10} {cells}  {hit:5.0%}  {statistics.median(lat):5.0f}  {p95:5.0f}")


if __name__ == "__main__":
    main()
