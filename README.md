# NASA NTRS Hybrid RAG

Question answering over **397 NASA propulsion reports** (NASA Technical Reports Server, 2018–2026),
with answers that cite report number and page, a claim-level citation verifier, and an evaluation
that measures **which retrieval and generation choices actually help**, one change at a time, with
bootstrap confidence intervals, a human-verified question sample and an LLM judge compared against human labels.

- **Retrieval:** PostgreSQL + pgvector (HNSW) and weighted full-text search (GIN), fused by reciprocal
  rank fusion in one SQL query; bge-large embeddings; bge-reranker-large cross-encoder; a query
  router for report-ID lookups and year/center filters.
- **Generation:** Gemini API (`google-genai` SDK) with a cite-or-abstain prompt and structured
  output; every cited sentence is checked against the page it cites, and unsupported sentences are removed.
- **Evaluation:** 100-question golden set with page-level gold labels, an 8-step ablation ladder,
  paired bootstrap significance tests, and Cohen's κ between the LLM judge and human labels.
- **Serving:** FastAPI (`/ask`, `/health`) plus a React + TypeScript + Tailwind frontend.

No LangChain or LlamaIndex: every stage is plain Python and SQL.

## Demo

https://github.com/user-attachments/assets/deda4e78-e01b-4e00-a391-95324151a856

An 80-second walkthrough: the airlock intro, choosing a pipeline stage, a question answered with page
citations and claim-by-claim verification, the source passages behind it, and an honest "no answer" for
an off-topic question. Answers in the recording come from the response cache, so they appear faster
than a first-time query on the free model tier (typically 10–40 s).

## Headline results

| | baseline (`r0_dense`) | final (`r5_router` / `g2_verified`) | n |
|---|---|---|---|
| Recall@5 (page level) | 0.69 [0.59, 0.78] | **0.90** [0.84, 0.95] ✱ | 85 answerable of 100 |
| MRR@5 | 0.60 [0.51, 0.69] | **0.86** [0.80, 0.92] ✱ | 85 answerable of 100 |
| Answer correctness | 0.75 [0.53, 0.94] | 0.94 [0.84, 1.00] (p=0.09) | 16 answerable of 19 |
| Abstention accuracy | 0.74 | **1.00** ✱ | 19, only 3 unanswerable |
| Citation validity | – | **1.00** | 19 questions, paired |

✱ = 95% CI of the direct baseline-to-final paired bootstrap difference excludes 0 (R@5 +0.21 [0.12, 0.31],
MRR@5 +0.26 [0.17, 0.36]). The answer-quality sample is small, so treat those rows as indicative; see [Results and evaluation](#results-and-evaluation) for every step and caveat.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R{Query router}
    R -- report ID found --> F[SQL filter: ntrs_id / year / center]
    R -- free text --> H
    F --> H[Hybrid search<br/>pgvector HNSW + tsvector GIN<br/>RRF k=60, 40 candidates]
    H --> X[Cross-encoder rerank<br/>bge-reranker-large -> top 5]
    X --> G[Gemini: cite-or-abstain<br/>structured output]
    G --> V[Claim verifier<br/>each sentence vs its cited page]
    V --> A[Answer + citations<br/>or abstention]
```

Ingestion: NTRS API search → PDF download → per-page Markdown (pymupdf4llm) → two chunkers
(`fixed` 420-token windows, `layout` heading-bounded with tables kept whole) → PostgreSQL with two
embedding columns (content only, and content with a `title > section > page` header).

## The 8-stage pipeline (ablation ladder)

Each stage adds exactly one change to the stage above it, so every difference in the results can be
attributed to that one change.

| # | stage | change vs previous stage |
|---|---|---|
| 1 | `r0_dense` | Baseline: dense vector search only, fixed 420-token chunks, top 5 |
| 2 | `r1_hybrid` | + keyword branch (weighted tsvector: report number A, title B, body C), fused with RRF |
| 3 | `r2_ctx` | + contextual chunk headers in the embedding (`title > section path > page`) |
| 4 | `r3_layout` | + layout-aware chunks (heading-bounded, tables as standalone chunks) |
| 5 | `r4_rerank` | + bge-reranker-large over the 40 fused candidates → top 5 |
| 6 | `r5_router` | + query router: exact report-ID lookup, year and authoring-center filters |
| 7 | `g1_grounded` | + citation-grounded prompt: every sentence cited `[REPORT, p. N]`, structured abstention |
| 8 | `g2_verified` | + claim-level verification: unsupported sentences removed; abstain if nothing survives |

Stages 1–6 use a plain "answer from the context" prompt. The ladder is designed to isolate the prompt change in
stage 7, but the published answer-quality run skipped stage 6, so there it is combined with the router.

## Quickstart

Requirements: Python 3.11, Docker (for PostgreSQL + pgvector), Node 20+ (frontend only), and
optionally an NVIDIA GPU (embeddings and reranker run on CPU too, slower).

**1. Environment**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build; skip for CPU
Copy-Item .env.example .env
```

Set these in `.env` (see `.env.example` for all options):

| variable | purpose |
|---|---|
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/ntrs` for the Docker database |
| `GEMINI_API_KEY` | Google AI Studio key |
| `GEMINI_GEN_MODEL`, `GEMINI_FAST_MODEL`, `GEMINI_JUDGE_MODEL` | answer, verifier and judge models |
| `NTRS_QUERY`, `NTRS_MIN_YEAR` | corpus definition (default: `propulsion`, 2018+) |

**2. PostgreSQL with pgvector**

```powershell
docker compose up -d            # pgvector/pgvector:pg17 on localhost:5432
python -m scripts.init_db       # extensions, tables, HNSW + GIN indexes (idempotent)
```

**3. Build the corpus** (~400 reports; embedding takes ~40 min on an RTX 2050)

```powershell
python -m ingestion.fetch_ntrs --limit 400   # search NTRS, filter to in-domain public PDFs, download
python -m ingestion.parse_chunk              # PDF -> Markdown pages -> fixed + layout chunks
python -m ingestion.load_db                  # documents + chunks into Postgres
python -m ingestion.embed_chunks             # both embedding columns
```

**4. Run the API and the UI**

```powershell
cd frontend; npm install; npm run build; cd ..   # builds the UI into static/
uvicorn api.main:app --port 8000                 # UI at http://localhost:8000, docs at /docs
```

```powershell
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What erosion rate was measured on the AEPS Hall thruster pole covers?", "step": "g2_verified"}'
```

For frontend development, `cd frontend; npm run dev` serves on :5173 and proxies `/ask` and `/health` to :8000.

**5. Tests**

```powershell
python -m pytest -q             # 22 unit tests; no database, GPU or API key needed
```

Command-line entry points: `python -m retrieval.pipeline "question" --step r4_rerank` (retrieval
only) and `python -m generation.gemini_rag "question" --step g2_verified` (full answer).

## Results and evaluation

Corpus: **397 reports, 31,543 chunks** (14,628 fixed + 16,915 layout). Run artifacts:
`eval/runs/2026-12-12_retrieval100/` and `eval/runs/2026-12-12_q25/` (report, summary, human labels).

### Golden set

100 questions drafted by `gemma-4-31b-it` from corpus passages: 30 report-ID lookups, 30 conceptual
(paraphrased, no ID), 25 synthesis (two passages; 9 span two different reports) and 15 near-miss
unanswerable. Gold labels are `(report, page)` pairs. The drafting model must quote its evidence,
and the page where that quote is actually found becomes the gold page, so invented evidence fails
automatically. A critic pass checks that each question is self-contained and its answer supported,
and unanswerable questions must survive a top-10 corpus search. 133 of 151 drafts passed. A
stratified sample of 25 (8 / 7 / 6 / 4 by type) was **human-verified: 25 of 25 accepted**.

### Retrieval: all 100 questions, all 8 stages

Page-level relevance, 95% bootstrap CIs, ✱ = paired-bootstrap difference from the previous stage excludes 0.
Unanswerable questions are excluded from retrieval metrics. Stages 7–8 reuse stage 6 retrieval.

| stage | P@5 | R@5 | MRR@5 | DocHit@5 |
|---|---|---|---|---|
| `r0_dense` | 0.26 | 0.69 [0.59, 0.78] | 0.60 [0.51, 0.69] | 0.86 |
| `r1_hybrid` | 0.25 | 0.69 | 0.54 | 0.86 |
| `r2_ctx` | 0.25 | 0.69 | 0.53 | 0.81 ✱ |
| `r3_layout` | 0.24 | 0.71 | 0.55 | 0.86 ✱ |
| `r4_rerank` | 0.33 ✱ | 0.84 ✱ | 0.79 ✱ | 0.94 ✱ |
| `r5_router` | **0.37** ✱ | **0.90** ✱ [0.84, 0.95] | **0.86** ✱ [0.80, 0.92] | **0.99** ✱ |

R@5 by question type at `r5_router`: lookup 1.00, conceptual 0.90, synthesis 0.78.

- **The reranker is the decisive step:** +0.25 MRR@5 and +0.14 R@5, both significant.
- **The router is a cheap gain, for lookups only:** lookup R@5 rises from 0.83 to 1.00 because report IDs
  such as `GRC-E-DAA-TN56602` are resolved in SQL instead of by embedding similarity. Conceptual and
  synthesis scores did not change. Lookups are 30 of the 85 scored questions and nearly all name the
  report ID, so the overall gain depends on how often real users ask by ID.
- **The intermediate first-stage steps are flat.** Hybrid search, contextual headers and layout-aware
  chunks did not move R@5 or MRR@5 significantly on this question set (hybrid MRR −0.06, p=0.07).
  The questions are long natural-language sentences, where keyword matching mostly adds candidates
  for the reranker to sort rather than better top ranks. Headers and layout chunks shift DocHit@5
  by ±0.05 in opposite directions. Dense search plus the reranker, without these steps, was not tested,
  so their contribution to the final system is unknown.

Latency: first-stage search p50 0.2–0.5 s, with the hybrid SQL itself ~57 ms (HNSW + GIN, verified with
`EXPLAIN ANALYZE`); the reranker adds ~1.4 s on an RTX 2050. The p95 values in the run report (14–18 s)
are inflated because the API server shared the 4 GB GPU during that run.

### Answer quality: 19-question paired subset, 4 end-to-end stages

Answers by `gemma-4-26b-a4b-it`, LLM judge `gemma-4-31b-it` (a different model, to limit
self-preference). The 25 human-verified questions were run through four stages. For **6 questions at
least one stage's LLM call failed permanently** on the free endpoint (overload errors, truncated
JSON), so every stage is scored on the **19 questions answered in all four** (`--common-only`), which
keeps the comparison paired. At n=19 the confidence intervals are wide: read these as direction, not precision.

| stage | R@5 | MRR@5 | Faithful | Correct | Abstention acc. | Citation valid |
|---|---|---|---|---|---|---|
| `r0_dense` (plain prompt) | 0.72 | 0.57 | 0.98 | 0.75 [0.53, 0.94] | 0.74 | – |
| `r4_rerank` (plain prompt) | 0.91 | 0.83 ✱ | 0.96 | **0.94** ✱ [0.81, 1.00] | 0.79 | – |
| `g1_grounded` (stage-6 retrieval) | 0.97 | 0.90 | 0.96 | 0.94 | 0.95 | 0.94 |
| `g2_verified` | 0.97 | 0.90 | 0.98 | 0.94 [0.84, 1.00] | **1.00** | **1.00** |

- **Better retrieval became better answers:** correctness 0.75 → 0.94 (+0.19, p=0.02) from dense-only
  to reranked retrieval, with the same prompt and model.
- **Abstention improved with the grounded prompt and router together:** accuracy 0.79 → 0.95 (p=0.08, not
  significant), and unanswerable questions abstained went from 0/3 to 2/3. `r5_router` was not run
  end to end, so this step changes both retrieval and prompt and can't be credited to the prompt alone.
- **The verifier closes the gap:** citation validity 0.94 → 1.00 and abstention accuracy → 1.00 (3/3, a very small sample),
  because unsupported sentences are dropped and an answer with nothing supported becomes an
  abstention. Cost: one extra verifier call per answer.
- **Faithfulness (0.96–0.98) is the weakest column.** See the calibration below.

Cost and latency: $0 on the free tier; about 2.4k input and 0.2k output tokens per answer, plus about
1.8k for the verifier. End-to-end latency is dominated by the free Gemma endpoint, 3–30 s per call
depending on load. The local retrieval stack takes about 2 s.

### Judge calibration: 24 human-labelled answers

Six answers from each of the four end-to-end stages (14 distinct questions), labelled without seeing the judge's verdict (`eval.label_judge`).

| judge output | Cohen's κ | raw agreement | reading |
|---|---|---|---|
| Correctness (0 / 0.5 / 1) | **0.63** | 92% | substantial agreement; correctness scores are usable |
| Fully faithful (yes / no) | **0.00** | 92% (22/24) | not informative on this sample |

**Why faithfulness κ is 0.00 despite 92% agreement:** the judge marked all 24 answers faithful, and
the human marked 22 of 24. With one class at 92%, chance agreement is already about 92%, so κ
collapses to 0; that is the prevalence effect. It is not the whole story, though: **the judge missed
both answers the human found unfaithful.** Two negatives are too few to measure the judge's
sensitivity, so the faithfulness scores above mean *no unsupported claims detected by the judge*,
not a calibrated faithfulness rate.

The judge must quote the supporting passage for every claim, and code checks that the quote is in
the retrieved text. Before that check it rated every answer 1.000. With it, the judge caught a false claim
planted in one answer (a single manual check; the unit test covers only the quote matching), but it can
still miss subtle overstatements. **Next step:**
calibrate on a sample enriched with deliberately corrupted answers (swapped numbers, wrong report,
unsupported extrapolation) so both classes are well represented.

### Methodology

- **Metrics:** P@5, R@5, MRR@5 and DocHit@5 at page level (a hit is the gold report with an
  overlapping page range); judge correctness (0 / 0.5 / 1 against the reference), faithfulness
  (supported claims / claims, against the context the generator saw), abstention accuracy; citation
  validity (cited report and page are among the retrieved passages); p50/p95 latency; tokens and cost.
- **Statistics:** 95% bootstrap CIs (5,000 resamples, fixed seed) and paired bootstrap tests
  between adjacent stages on the same questions.
- **Reproducibility:** every LLM response is cached in SQLite, keyed by model, prompt and schema,
  so a rerun replays the same answers. Eval runs pin models (no fallback) so a run never mixes models.
- **CI:** GitHub Actions runs the unit tests on every push, plus a regression gate that compares the
  newest committed `eval/runs/*/summary.json` with `eval/baseline.json` once a baseline is set
  (`python -m scripts.check_regression <summary> --update`).

Reproduce:

```powershell
python -m eval.build_golden_set                              # draft + check -> eval/golden_dataset.jsonl
python -m eval.verify_golden --sample 25                     # human review of the stratified sample
python -m eval.run_ablation --subset all --retrieval-only    # retrieval metrics, all stages
python -m eval.run_ablation --subset all --limit 25 --steps r0_dense,r4_rerank,g1_grounded,g2_verified --common-only
python -m eval.label_judge --run <run> --n 24                # human labels -> Cohen's kappa
```

## Models

| role | model | used for |
|---|---|---|
| embeddings | `BAAI/bge-large-en-v1.5` (fp16, local) | both embedding columns |
| reranker | `BAAI/bge-reranker-large` (fp16, local) | stage 5 onward |
| `gen` | `gemma-4-26b-a4b-it` | answers |
| `fast` | `gemma-4-26b-a4b-it` | claim verifier |
| `judge` | `gemma-4-31b-it` | question drafting, critique, LLM-as-judge (eval only) |

All generation models are `.env` settings, called through the `google-genai` SDK. Gemma is the
free-tier choice: on a free key every Gemini model is capped at 20 requests/day/model, while the full
evaluation needs about 2,100 calls. With billing enabled, switching to Gemini models is a `.env` change.
`generation/llm.py` handles roles, fallback chains, per-minute and per-day rate limits (they are handled
differently), malformed-JSON retries and the response cache.

## Design notes

- **Chunk budget comes from the embedder.** bge-large truncates at 512 WordPiece tokens; at 600 cl100k
  tokens, 95% of fixed chunks were silently truncated. The budget is 420 tokens (63 overlap, hard split
  at 460), which brings truncation to 1.4–2.7%.
- **Keyword branch uses OR semantics.** `websearch_to_tsquery` ANDs every term, so natural-language
  questions rarely match; terms are ORed and ranked with `ts_rank_cd`.
- **Filtered vector search.** `hnsw.iterative_scan = relaxed_order` keeps HNSW returning k rows under
  filters; filters are applied inside both RRF branches.
- **Center filter means authorship only.** "Tested at Marshall" is about where a test happened, so only
  wording like "reports from Marshall" sets a hard filter, after a hard filter removed the only relevant report.
- **Report numbers recovered from PDFs** when NTRS metadata only has an internal ID (`NASA/TM-…`).
- **Citation parsing** handles the forms models actually write (`p. 4, p. 16`, `pp. 6-7`, `[A, p. 1; B, p. 2]`,
  `[S1, p. 3]`); a citation is valid only if a retrieved chunk has that report and page.
- **Trust the answer, not the flag.** Gemma sometimes returned `answerable: false` with a correct, cited
  answer; the answer field now comes first in the schema and a cited answer counts as answered.
- **Two embedding columns** (content, and header + content) make contextual headers a measurable stage.

## Frontend

`frontend/`: React 19, TypeScript, Tailwind v4, in the shadcn layout (`components.json`,
`src/components/ui`, `src/lib/utils.ts`). It opens with a scroll-scrubbed airlock video hero; the page is
handed to the ask console when the scrub ends (reduced-motion users and a keyboard "Skip to the search"
control bypass it). The console shows all 8 stages by plain-English name while sending the exact stage
code to `/ask`, and displays highlighted citations, verifier removals and the retrieved passages with
links to NTRS. `npm run build` writes to `static/`, which FastAPI serves at `/`. The hero video and
poster load from jsDelivr (`yuraoak/airlock-hero-assets`).

## Repository layout

```
api/            FastAPI app (/ask, /health, serves static/)
config.py       settings from .env
db/             schema.sql (pgvector, HNSW, GIN, generated tsvector)
ingestion/      fetch_ntrs, parse_chunk, load_db, embed_chunks
retrieval/      embedder, hybrid_search (single-SQL RRF), reranker, router, pipeline (ladder)
generation/     llm (roles, rate limits, cache), gemini_rag (prompts, citations), verify_citations
eval/           golden set build + human review, metrics, stats, run_ablation, label_judge, report.md
frontend/       React UI source;  static/  its build output
scripts/        init_db, smoke_retrieval, check_regression, list_gemini_models
tests/          unit tests (no DB, GPU or API key needed)
```

Data sources: NASA Technical Reports Server, public-distribution documents. This is not an official NASA service.
