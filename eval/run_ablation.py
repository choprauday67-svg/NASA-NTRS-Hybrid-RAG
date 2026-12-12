"""Run every ladder step on the same golden questions and write a Markdown report with CIs.

    python -m eval.run_ablation                         # all steps, verified subset (or all items if none verified)
    python -m eval.run_ablation --subset all
    python -m eval.run_ablation --retrieval-only        # no LLM calls: retrieval metrics + latency only
    python -m eval.run_ablation --steps r0_dense,r1_hybrid --limit 20
    python -m eval.run_ablation --run 2026-12-12_full   # resume a run (finished items are skipped)

Outputs eval/runs/<run>/<step>.jsonl (one record per question), summary.json, report.md,
and a copy of the report at eval/report.md.

Fairness rules:
- Every step answers the same questions; adjacent steps are compared with a paired bootstrap.
- The LLM runs in strict mode (pinned model, no fallback), so one run never mixes models. If the
  model runs out of quota the run stops cleanly; re-run with the same --run to continue (the LLM
  cache makes finished work free).
- Retrieval latency is measured live; LLM latency is the original call latency (replayed from the cache).
"""
from __future__ import annotations

import argparse
import json
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from config import settings
from eval.metrics import judge, retrieval_metrics
from eval.schema import stratified_sample, EVAL_DIR, GOLDEN_PATH, GoldItem, load_items
from eval.stats import mean_ci, paired_diff, percentile
from generation.gemini_rag import LADDER, RAGConfig, format_sources, generate, parse_citations
from generation.llm import QuotaExhausted, UsageLog, _chain, get_llm
from retrieval.hybrid_search import Hit
from retrieval.pipeline import Retriever

RUNS_DIR = EVAL_DIR / "runs"
TYPES = ("lookup", "conceptual", "synthesis", "unanswerable")

# (key, label, higher_is_better) in report order
METRICS = [
    ("precision", "P@5", True), ("recall", "R@5", True), ("mrr", "MRR@5", True), ("doc_hit", "DocHit@5", True),
    ("faithfulness", "Faithful", True), ("correctness", "Correct", True),
    ("abstention_correct", "AbstainAcc", True), ("citation_valid", "CiteValid", True),
]


def load_subset(subset: str, limit: int | None) -> tuple[list[GoldItem], str]:
    items = [i for i in load_items(GOLDEN_PATH) if i.status != "rejected"]
    if not items:
        raise SystemExit("No golden set. Run: python -m eval.build_golden_set")
    verified = [i for i in items if i.status in ("accepted", "edited")]
    if subset == "verified":
        if verified:
            items, label = verified, f"human-verified ({len(verified)} items)"
        else:
            label = f"ALL {len(items)} items -- none human-verified yet (run eval.verify_golden)"
    else:
        label = f"all non-rejected items ({len(items)}; {len(verified)} human-verified)"
    if limit and limit < len(items):
        items = stratified_sample(items, limit)
        label += f"; stratified sample of {len(items)}"
    return items, label


# ----------------------------------------------------------------------------- one step
def run_step(cfg: RAGConfig, items: list[GoldItem], retriever: Retriever, out: Path,
             retrieval_only: bool, workers: int, ret_cache: dict) -> None:
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [i for i in items if i.id not in done]
    if not todo:
        return

    # Stage 1: retrieval, sequential (one GPU, one DB connection). Shared configs are reused within a run.
    retrieved: dict[str, tuple[list[Hit], dict, dict | None]] = {}
    for item in tqdm(todo, desc=f"{cfg.name} retrieve", leave=False):
        key = (cfg.retrieval.model_dump_json(), item.id)
        if key not in ret_cache:
            r = retriever.retrieve(item.question, cfg.retrieval)
            ret_cache[key] = (r.hits, r.timings_ms, r.route.model_dump() if r.route else None)
        retrieved[item.id] = ret_cache[key]

    # Stage 2: generation + verification + judging, parallel over questions.
    def work(item: GoldItem) -> dict:
        hits, timings, route = retrieved[item.id]
        hit_dicts = [{"ntrs_id": h.ntrs_id, "page_start": h.page_start, "page_end": h.page_end,
                      "report_number": h.report_number, "chunk_id": h.chunk_id} for h in hits]
        rec = {"id": item.id, "type": item.type, "step": cfg.name, "hits": hit_dicts, "route": route,
               "retrieval_ms": timings["total"], "retrieval": retrieval_metrics(hit_dicts, item)}
        if retrieval_only:
            return rec
        sys_usage, judge_usage = UsageLog(), UsageLog()
        answer, abstained = generate(item.question, hits, cfg.prompt, sys_usage)
        verification = None
        if cfg.verify and not abstained:
            from generation.gemini_rag import ABSTAIN_TEXT
            from generation.verify_citations import verify

            v = verify(answer, hits, sys_usage)
            verification = v.model_dump(exclude={"answer"})
            answer, abstained = (v.answer, False) if v.answer else (ABSTAIN_TEXT, True)
        cites = [] if abstained else parse_citations(answer, hits)
        j = judge(item, answer, format_sources(hits), judge_usage)
        s_use = sys_usage.summary()
        rec.update({
            "answer": answer, "structured_abstain": abstained, "verification": verification,
            "citations": [c.model_dump() for c in cites],
            "citation_valid": (sum(c.valid for c in cites) / len(cites)) if cites else None,
            "judge": j, "system_usage": s_use, "judge_usage": judge_usage.summary(),
            "llm_ms": s_use["latency_ms"], "total_ms": timings["total"] + s_use["latency_ms"],
        })
        return rec

    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=1 if retrieval_only else workers) as pool:
        futs = {pool.submit(work, it): it for it in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{cfg.name} answer+judge", leave=False):
            try:
                rec = fut.result()
            except QuotaExhausted:
                for other in futs:
                    other.cancel()
                raise
            except Exception as e:  # e.g. model overloaded for minutes: leave it for a resume
                tqdm.write(f"  {futs[fut].id}: {e!r}"[:200])
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


# ----------------------------------------------------------------------------- aggregation
def metric_values(recs: list[dict], key: str) -> list[float | None]:
    out = []
    for r in recs:
        if key in ("precision", "recall", "mrr", "hit", "doc_hit"):
            out.append(r["retrieval"][key] if r.get("retrieval") else None)
        elif key == "citation_valid":
            out.append(r.get("citation_valid"))
        else:
            out.append((r.get("judge") or {}).get(key))
    return out


def summarize(run_dir: Path, steps: list[str], items: list[GoldItem], common_only: bool = False) -> dict:
    """common_only: score every step on the questions answered in ALL steps (for runs where a few API
    calls failed for good), so the steps stay comparable on the same questions."""
    ids = [i.id for i in items]
    loaded: dict[str, dict] = {}
    for s in steps:
        path = run_dir / f"{s}.jsonl"
        loaded[s] = {json.loads(l)["id"]: json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()} if path.exists() else {}
    if common_only:
        ids = [i for i in ids if all(i in loaded[s] for s in steps)]
    data: dict[str, list[dict]] = {s: [loaded[s].get(i) for i in ids] for s in steps}
    complete = [s for s in steps if all(data[s])]
    summary: dict = {"steps": {}, "complete_steps": complete, "n_items": len(ids)}
    prev = None
    for s in complete:
        recs = data[s]
        row: dict = {"metrics": {}, "by_type": {}, "vs_prev": {}}
        for key, _, _ in METRICS:
            m, lo, hi, n = mean_ci(metric_values(recs, key))
            row["metrics"][key] = {"mean": m, "lo": lo, "hi": hi, "n": n}
            if prev:
                row["vs_prev"][key] = paired_diff(metric_values(data[prev], key), metric_values(recs, key))
        for t in TYPES:
            sub = [r for r in recs if r["type"] == t]
            row["by_type"][t] = {k: mean_ci(metric_values(sub, k))[0] for k in ("recall", "mrr", "correctness", "faithfulness", "abstention_correct")}
        ret_ms = [r["retrieval_ms"] for r in recs]
        tot_ms = [r.get("total_ms") for r in recs if r.get("total_ms") is not None]
        row["latency"] = {"retrieval_p50": percentile(ret_ms, 50), "retrieval_p95": percentile(ret_ms, 95),
                          "total_p50": percentile(tot_ms, 50), "total_p95": percentile(tot_ms, 95)}
        su = [r["system_usage"] for r in recs if r.get("system_usage")]
        ju = [r["judge_usage"] for r in recs if r.get("judge_usage")]
        row["cost"] = {
            "calls_per_q": sum(u["calls"] for u in su) / len(su) if su else 0,
            "in_tokens_per_q": sum(u["input_tokens"] for u in su) / len(su) if su else 0,
            "out_tokens_per_q": sum(u["output_tokens"] for u in su) / len(su) if su else 0,
            "usd_per_q": sum(u["cost_usd"] for u in su) / len(su) if su else 0,
            "judge_usd_total": sum(u["cost_usd"] for u in ju),
            "models": sorted({m for u in su + ju for m in u["models"]}),
        }
        summary["steps"][s] = row
        prev = s
    return summary


def fmt(m: dict) -> str:
    if m["n"] == 0 or m["mean"] != m["mean"]:
        return "–"
    return f"{m['mean']:.3f} [{m['lo']:.2f}, {m['hi']:.2f}]"


def write_report(run_dir: Path, summary: dict, subset_label: str, retrieval_only: bool) -> Path:
    steps = summary["complete_steps"]
    S = summary["steps"]
    metrics = [m for m in METRICS if not (retrieval_only and m[0] in ("faithfulness", "correctness", "abstention_correct", "citation_valid"))]
    L = [f"# Ablation report: {run_dir.name}", "",
         f"- Questions: {subset_label}",
         f"- Generated: {datetime.now():%Y-%m-%d %H:%M}; corpus and models below",
         f"- Answer model: `{_chain('gen')[0]}`, in-pipeline verifier: `{_chain('fast')[0]}`, "
         f"judge: `{_chain('judge')[0]}` (strict: no fallback models)",
         f"- Embeddings `{settings.embed_model}`, reranker `{settings.rerank_model}`; host {platform.node()}",
         "", "Values are means with 95% bootstrap CIs. Retrieval metrics exclude unanswerable questions.", "",
         "## Main results", "",
         "| step | " + " | ".join(lbl for _, lbl, _ in metrics) + " | ret p95 ms | e2e p95 ms |",
         "|---|" + "---|" * (len(metrics) + 2)]
    for s in steps:
        r = S[s]
        lat = r["latency"]
        e2e = "–" if retrieval_only else f"{lat['total_p95']:.0f}"
        L.append(f"| `{s}` | " + " | ".join(fmt(r["metrics"][k]) for k, _, _ in metrics)
                 + f" | {lat['retrieval_p95']:.0f} | {e2e} |")

    L += ["", "## What each step changed (paired bootstrap vs previous step)", "",
          "Δ = mean(this step − previous) on the same questions; ✱ = 95% CI excludes 0.", "",
          "| step | " + " | ".join(f"Δ {lbl}" for _, lbl, _ in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for s in steps[1:]:
        cells = []
        for k, _, _ in metrics:
            d = S[s]["vs_prev"].get(k)
            if not d or d["n"] == 0 or d["diff"] != d["diff"]:
                cells.append("–")
                continue
            star = " ✱" if (d["lo"] > 0 or d["hi"] < 0) else ""
            cells.append(f"{d['diff']:+.3f}{star} (p={d['p']:.2f})")
        L.append(f"| `{s}` | " + " | ".join(cells) + " |")

    L += ["", "## By question type", "",
          "| step | " + " | ".join(f"{t} R@5" for t in TYPES[:3]) + " | "
          + (" | ".join(f"{t} Correct" for t in TYPES[:3]) + " | unanswerable AbstainAcc |" if not retrieval_only else ""),
          "|---|" + "---|" * (3 if retrieval_only else 7)]
    nan = lambda v: "–" if v != v else f"{v:.2f}"  # noqa: E731
    for s in steps:
        bt = S[s]["by_type"]
        row = [nan(bt[t]["recall"]) for t in TYPES[:3]]
        if not retrieval_only:
            row += [nan(bt[t]["correctness"]) for t in TYPES[:3]] + [nan(bt["unanswerable"]["abstention_correct"])]
        L.append(f"| `{s}` | " + " | ".join(row) + " |")

    if not retrieval_only:
        L += ["", "## Latency and cost per question", "",
              "| step | ret p50 | ret p95 | e2e p50 | e2e p95 | LLM calls | in tok | out tok | USD | models |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in steps:
            lat, c = S[s]["latency"], S[s]["cost"]
            L.append(f"| `{s}` | {lat['retrieval_p50']:.0f} | {lat['retrieval_p95']:.0f} | {lat['total_p50']:.0f} | "
                     f"{lat['total_p95']:.0f} | {c['calls_per_q']:.1f} | {c['in_tokens_per_q']:.0f} | "
                     f"{c['out_tokens_per_q']:.0f} | {c['usd_per_q']:.5f} | {', '.join(c['models'])} |")
        mixed = {s for s in steps if len(S[s]["cost"]["models"]) > len({_chain(r)[0] for r in ("gen", "fast", "judge")})}
        if mixed:
            L += ["", f"⚠️ More than one answer/judge model appears in: {sorted(mixed)}"]
        L += ["", "USD is 0 unless `GEMINI_PRICES` is set in `.env`. Judge cost is not included in the per-question cost."]

    missing = [s for s in summary.get("requested_steps", []) if s not in steps]
    if missing:
        L += ["", f"Incomplete steps (resume this run to finish): {missing}"]
    text = "\n".join(L) + "\n"
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    (EVAL_DIR / "report.md").write_text(text, encoding="utf-8")
    return run_dir / "report.md"


def main(args: argparse.Namespace) -> None:
    items, label = load_subset(args.subset, args.limit)
    steps = args.steps.split(",") if args.steps else list(LADDER)
    unknown = [s for s in steps if s not in LADDER]
    if unknown:
        raise SystemExit(f"Unknown steps {unknown}; choose from {list(LADDER)}")
    run = args.run or f"{datetime.now():%Y-%m-%d_%H%M}{'_retrieval' if args.retrieval_only else ''}"
    run_dir = RUNS_DIR / run
    run_dir.mkdir(parents=True, exist_ok=True)
    get_llm().strict = True
    print(f"Run {run}: {len(items)} questions ({label}), steps {steps}")

    retriever = None if args.report_only else Retriever()
    if retriever:
        retriever.retrieve("warm-up")
    ret_cache: dict = {}
    stopped = None
    for s in ([] if args.report_only else steps):
        try:
            run_step(LADDER[s], items, retriever, run_dir / f"{s}.jsonl", args.retrieval_only, args.workers, ret_cache)
        except QuotaExhausted as e:
            stopped = f"Stopped at {s}: {e}. Re-run with --run {run} when quota resets."
            break
    summary = summarize(run_dir, steps, items, args.common_only)
    if args.common_only:
        label += f"; scored on the {summary['n_items']} questions answered in every step"
    summary.update({"requested_steps": steps, "subset": label, "run": run, "retrieval_only": args.retrieval_only})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    report = write_report(run_dir, summary, label, args.retrieval_only)
    print(report.read_text(encoding="utf-8"))
    if stopped:
        print(stopped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", choices=["verified", "all"], default="verified")
    ap.add_argument("--steps", help="comma-separated ladder steps (default: all)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--run", help="run name; reuse to resume")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--common-only", action="store_true", help="score on questions answered in every step")
    ap.add_argument("--report-only", action="store_true", help="rebuild summary/report from existing records")
    main(ap.parse_args())
