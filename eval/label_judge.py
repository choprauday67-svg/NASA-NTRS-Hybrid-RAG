"""Calibrate the LLM judge against your own labels and report Cohen's kappa.

    python -m eval.label_judge --run <run_name>            # label ~40 judged answers (resumable)
    python -m eval.label_judge --run <run_name> --n 24     # compact: spread evenly over the run's steps
    python -m eval.label_judge --run <run_name> --report   # kappa only

Samples answered (non-abstained) records stratified across steps, shows question / reference /
retrieved passages / answer, and asks you for two labels without showing the judge's verdict:
  correct:  0, 0.5 or 1 vs the reference answer
  faithful: y if EVERY claim is supported by the shown passages, else n
Kappa is computed on correctness (3 levels) and on "fully faithful" (judge faithfulness == 1).
The result is appended to the run's report.
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap

import psycopg

from config import settings
from eval.run_ablation import RUNS_DIR
from eval.schema import GOLDEN_PATH, load_items
from eval.stats import cohen_kappa

N_DEFAULT = 40


def _passages(chunk_ids: list[int]) -> str:
    with psycopg.connect(settings.database_url) as c:
        rows = c.execute("SELECT chunk_id, report_number, page_start, page_end, content FROM chunks WHERE chunk_id = ANY(%s)",
                         (chunk_ids,)).fetchall()
    by = {r[0]: r for r in rows}
    return "\n\n".join(f"--- {by[i][1]} pp.{by[i][2]}-{by[i][3]}\n{by[i][4][:1500]}" for i in chunk_ids if i in by)


def main(run: str, n: int, report_only: bool) -> None:
    run_dir = RUNS_DIR / run
    labels_path = run_dir / "human_labels.jsonl"
    items = {i.id: i for i in load_items(GOLDEN_PATH)}
    recs = []
    for f in sorted(run_dir.glob("*.jsonl")):
        if f.name == "human_labels.jsonl":
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("judge") and not r["judge"]["abstained"] and items.get(r["id"], None) and items[r["id"]].answerable:
                recs.append(r)
    labels = {}
    if labels_path.exists():
        labels = {(d["id"], d["step"]): d for d in map(json.loads, labels_path.read_text(encoding="utf-8").splitlines())}

    if not report_only:
        rng = random.Random(7)
        rng.shuffle(recs)
        sample, seen_steps = [], {}
        per_step = -(-n // max(1, len({r["step"] for r in recs})))   # ceil(n / steps): spread over the ladder
        for r in recs:  # stratify: at most ceil(n / steps) per step
            if seen_steps.get(r["step"], 0) < per_step:
                sample.append(r)
                seen_steps[r["step"]] = seen_steps.get(r["step"], 0) + 1
            if len(sample) >= n:
                break
        todo = [r for r in sample if (r["id"], r["step"]) not in labels]
        print(f"{len(todo)} to label ({len(labels)} done). Enter q to stop.")
        w = lambda s: textwrap.fill(s, 100, initial_indent="  ", subsequent_indent="  ")  # noqa: E731
        with labels_path.open("a", encoding="utf-8") as f:
            for k, r in enumerate(todo, 1):
                item = items[r["id"]]
                print("\n" + "=" * 100 + f"\n[{k}/{len(todo)}] {r['id']} / {r['step']}")
                print(f"Q:\n{w(item.question)}\nReference:\n{w(item.reference_answer)}")
                print(f"Passages:\n{_passages([h['chunk_id'] for h in r['hits']])}")
                print(f"ANSWER:\n{w(r['answer'])}")
                c = ""
                while c not in ("0", "0.5", ".5", "1", "q"):
                    c = input("correct (0 / .5 / 1, q quits): ").strip()
                if c == "q":
                    break
                fa = input("faithful (y/n): ").strip().lower()
                d = {"id": r["id"], "step": r["step"], "correct": float(c), "faithful": fa.startswith("y")}
                f.write(json.dumps(d) + "\n")
                f.flush()
                labels[(r["id"], r["step"])] = d

    pairs = [(labels[k], r) for r in recs if (k := (r["id"], r["step"])) in labels]
    if len(pairs) < 5:
        print(f"Only {len(pairs)} labels; need at least 5 for kappa.")
        return
    k_corr = cohen_kappa([h["correct"] for h, _ in pairs], [r["judge"]["correctness"] for _, r in pairs])
    k_faith = cohen_kappa([h["faithful"] for h, _ in pairs], [(r["judge"]["faithfulness"] or 0) >= 0.999 for _, r in pairs])
    agree = sum(h["correct"] == r["judge"]["correctness"] for h, r in pairs) / len(pairs)
    text = (f"\n## Judge calibration (n={len(pairs)} human-labelled answers)\n\n"
            f"- Correctness: Cohen's κ = {k_corr:.2f} (exact agreement {agree:.0%})\n"
            f"- Fully faithful: Cohen's κ = {k_faith:.2f}\n"
            f"- Reading guide: κ > 0.6 substantial, 0.4-0.6 moderate, < 0.4 treat judge scores with caution.\n")
    print(text)
    rep = run_dir / "report.md"
    if rep.exists():
        body = rep.read_text(encoding="utf-8").split("\n## Judge calibration")[0].rstrip() + "\n" + text
        rep.write_text(body, encoding="utf-8")
        (run_dir.parent.parent / "report.md").write_text(body, encoding="utf-8")   # eval/report.md


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    main(a.run, a.n, a.report)
