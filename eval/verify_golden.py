"""Human verification of the golden set: accept / edit / reject each drafted item.

    python -m eval.verify_golden              # walk through unverified items (saves after each one)
    python -m eval.verify_golden --sample 25  # only the stratified 25 that `run_ablation --limit 25` uses
    python -m eval.verify_golden --stats      # counts by type and status

Only accepted + edited items count as the "verified" subset that run_ablation reports first.
What to check (about 30 s per item):
  - Is the question something a real engineer would ask, and self-contained?
  - Is the reference answer correct according to the evidence quote / page?
  - Unanswerable: are you confident the corpus doesn't answer it? (top-10 retrieved pages are shown)
"""
from __future__ import annotations

import argparse
import textwrap
from collections import Counter

from eval.schema import GOLDEN_PATH, load_items, save_items, stratified_sample


def show(item, i: int, n: int) -> None:
    w = lambda s: textwrap.fill(s, 100, initial_indent="    ", subsequent_indent="    ")  # noqa: E731
    print("\n" + "=" * 100)
    print(f"[{i}/{n}] {item.id}  type={item.type}  status={item.status}")
    print(f"  Q: \n{w(item.question)}")
    if item.answerable:
        print(f"  Reference answer:\n{w(item.reference_answer)}")
        for ev in item.evidence:
            print(f"  Evidence: {ev.report_number}  pages {ev.pages}")
            print(w(f'"{ev.quote}"'))
    checks = {k: v for k, v in item.auto_checks.items() if k not in ("top10", "issues", "corpus_check_note")}
    print(f"  auto checks: {checks}")
    if item.auto_checks.get("issues"):
        print(f"  critic notes: {item.auto_checks['issues'][:300]}")
    if item.type == "unanswerable":
        print(f"  corpus check: {item.auto_checks.get('corpus_check_note', '')[:300]}")
        print(f"  top-10 retrieved: {item.auto_checks.get('top10')}")


def main(stats_only: bool, sample: int | None = None) -> None:
    items = load_items(GOLDEN_PATH)
    if not items:
        raise SystemExit("No golden set yet. Run: python -m eval.build_golden_set")
    if stats_only:
        c = Counter((i.type, i.status) for i in items)
        for t in ("lookup", "conceptual", "synthesis", "unanswerable"):
            print(f"{t:13} " + "  ".join(f"{s}={c[(t, s)]}" for s in ("unverified", "accepted", "edited", "rejected")))
        return
    pool = stratified_sample([i for i in items if i.status != "rejected"], sample) if sample else items
    todo = [i for i in pool if i.status == "unverified"]
    print(f"{len(todo)} unverified of {len(items)}. Keys: [a]ccept [e]dit [r]eject [s]kip [q]uit")
    for k, item in enumerate(todo, 1):
        show(item, k, len(todo))
        while True:
            choice = input("  > ").strip().lower()[:1]
            if choice == "a":
                item.status = "accepted"
            elif choice == "r":
                item.status = "rejected"
                item.notes = input("  reason (optional): ").strip()
            elif choice == "e":
                q = input("  new question (enter = keep): ").strip()
                a = input("  new reference answer (enter = keep): ").strip() if item.answerable else ""
                item.question = q or item.question
                item.reference_answer = a or item.reference_answer
                item.status = "edited"
            elif choice == "s":
                pass
            elif choice == "q":
                save_items(GOLDEN_PATH, items)
                print("Saved.")
                return
            else:
                continue
            break
        save_items(GOLDEN_PATH, items)
    print("All items reviewed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--sample", type=int, help="review only the stratified N-item sample")
    a = ap.parse_args()
    main(a.stats, a.sample)
