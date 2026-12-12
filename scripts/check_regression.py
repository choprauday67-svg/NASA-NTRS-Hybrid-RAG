"""Regression gate: fail if an ablation run is worse than the committed baseline.

    python -m scripts.check_regression eval/runs/<run>/summary.json            # compare
    python -m scripts.check_regression eval/runs/<run>/summary.json --update   # accept as new baseline

A metric fails only if the drop is larger than its tolerance AND the new value falls below the
baseline's lower 95% CI bound, so bootstrap noise alone does not fail the build.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import ROOT

BASELINE = ROOT / "eval" / "baseline.json"
GATED = {"recall": 0.03, "mrr": 0.03, "faithfulness": 0.03, "correctness": 0.05, "abstention_correct": 0.05}


def main(summary_path: Path, update: bool) -> int:
    new = json.loads(summary_path.read_text(encoding="utf-8"))
    if update or not BASELINE.exists():
        BASELINE.write_text(json.dumps(new, indent=1), encoding="utf-8")
        print(f"Baseline set from {summary_path}")
        return 0
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    failures = []
    for step, row in new["steps"].items():
        if step not in base["steps"]:
            continue
        for key, tol in GATED.items():
            b, n = base["steps"][step]["metrics"].get(key), row["metrics"].get(key)
            if not b or not n or b["n"] == 0 or n["n"] == 0:
                continue
            if b["mean"] - n["mean"] > tol and n["mean"] < b["lo"]:
                failures.append(f"{step}.{key}: {b['mean']:.3f} -> {n['mean']:.3f} (baseline CI low {b['lo']:.3f})")
    for f in failures:
        print("REGRESSION", f)
    print("OK: no regressions" if not failures else f"{len(failures)} regression(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", type=Path)
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.summary, a.update))
