"""Shared eval data types. Gold labels are (ntrs_id, pages), never chunk IDs, so they stay valid
when the corpus is re-chunked -- which is what lets the ablation compare chunkers fairly."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from config import ROOT

QType = Literal["lookup", "conceptual", "synthesis", "unanswerable"]
Status = Literal["unverified", "accepted", "edited", "rejected"]

EVAL_DIR = ROOT / "eval"
CANDIDATES_PATH = EVAL_DIR / "golden_candidates.jsonl"
GOLDEN_PATH = EVAL_DIR / "golden_dataset.jsonl"


class Evidence(BaseModel):
    ntrs_id: int
    report_number: str
    pages: list[int]          # pages where the evidence quote was found (or the source chunk's range)
    quote: str = ""


class GoldItem(BaseModel):
    id: str
    type: QType
    question: str
    reference_answer: str     # "" for unanswerable
    evidence: list[Evidence]  # [] for unanswerable; 2 units for synthesis
    source_chunk_ids: list[int] = []
    auto_checks: dict = {}
    status: Status = "unverified"
    notes: str = ""
    drafted_by: str = ""

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_items(path: Path) -> list[GoldItem]:
    if not path.exists():
        return []
    return [GoldItem.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_items(path: Path, items: list[GoldItem]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(i.model_dump(), ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    tmp.replace(path)


TYPE_ORDER = ("lookup", "conceptual", "synthesis", "unanswerable")


def stratified_sample(items: list[GoldItem], n: int) -> list[GoldItem]:
    """Deterministic n-item sample keeping the set's type mix (largest-remainder quotas, file order within a
    type). verify_golden --sample N and run_ablation --limit N pick the same items, so a human-checked
    sample and the evaluated sample coincide."""
    if n >= len(items):
        return list(items)
    by: dict[str, list[GoldItem]] = {}
    for i in items:
        by.setdefault(i.type, []).append(i)
    exact = {t: n * len(v) / len(items) for t, v in by.items()}
    quota = {t: int(x) for t, x in exact.items()}
    for t in sorted(exact, key=lambda t: exact[t] - quota[t], reverse=True)[: n - sum(quota.values())]:
        quota[t] += 1
    keep = {id(i) for t, v in by.items() for i in v[: quota[t]]}
    return [i for i in items if id(i) in keep]
