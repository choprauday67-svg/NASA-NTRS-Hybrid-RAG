# Ablation report: 2026-12-12_q25

- Questions: all non-rejected items (100; 25 human-verified); stratified sample of 25; scored on the 19 questions answered in every step
- Generated: 2026-12-12 21:05; corpus and models below
- Answer model: `gemma-4-26b-a4b-it`, in-pipeline verifier: `gemma-4-26b-a4b-it`, judge: `gemma-4-31b-it` (strict: no fallback models)
- Embeddings `BAAI/bge-large-en-v1.5`, reranker `BAAI/bge-reranker-large`; host LAPTOP-CD5EVNP3

Values are means with 95% bootstrap CIs. Retrieval metrics exclude unanswerable questions.

## Main results

| step | P@5 | R@5 | MRR@5 | DocHit@5 | Faithful | Correct | AbstainAcc | CiteValid | ret p95 ms | e2e p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `r0_dense` | 0.287 [0.17, 0.41] | 0.719 [0.50, 0.91] | 0.573 [0.36, 0.77] | 0.812 [0.62, 1.00] | 0.977 [0.94, 1.00] | 0.750 [0.53, 0.94] | 0.737 [0.53, 0.89] | – | 3608 | 13748 |
| `r4_rerank` | 0.350 [0.25, 0.45] | 0.906 [0.75, 1.00] | 0.833 [0.67, 0.97] | 0.938 [0.81, 1.00] | 0.963 [0.90, 1.00] | 0.938 [0.81, 1.00] | 0.789 [0.58, 0.95] | – | 22925 | 61542 |
| `g1_grounded` | 0.388 [0.30, 0.48] | 0.969 [0.91, 1.00] | 0.896 [0.77, 1.00] | 1.000 [1.00, 1.00] | 0.956 [0.88, 1.00] | 0.938 [0.84, 1.00] | 0.947 [0.84, 1.00] | 0.944 [0.83, 1.00] | 16165 | 22658 |
| `g2_verified` | 0.388 [0.30, 0.48] | 0.969 [0.91, 1.00] | 0.896 [0.77, 1.00] | 1.000 [1.00, 1.00] | 0.984 [0.95, 1.00] | 0.938 [0.84, 1.00] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 16165 | 28528 |

## What each step changed (paired bootstrap vs previous step)

Δ = mean(this step − previous) on the same questions; ✱ = 95% CI excludes 0.

| step | Δ P@5 | Δ R@5 | Δ MRR@5 | Δ DocHit@5 | Δ Faithful | Δ Correct | Δ AbstainAcc | Δ CiteValid |
|---|---|---|---|---|---|---|---|---|
| `r4_rerank` | +0.062 (p=0.17) | +0.188 (p=0.08) | +0.260 ✱ (p=0.01) | +0.125 (p=0.25) | +0.014 (p=0.70) | +0.188 ✱ (p=0.02) | +0.053 (p=0.72) | – |
| `g1_grounded` | +0.038 (p=0.06) | +0.062 (p=0.70) | +0.062 (p=0.70) | +0.062 (p=0.70) | -0.016 (p=0.70) | +0.000 (p=1.00) | +0.158 (p=0.08) | – |
| `g2_verified` | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.053 (p=0.73) | +0.000 (p=1.00) |

## By question type

| step | lookup R@5 | conceptual R@5 | synthesis R@5 | lookup Correct | conceptual Correct | synthesis Correct | unanswerable AbstainAcc |
|---|---|---|---|---|---|---|---|
| `r0_dense` | 0.67 | 0.67 | 0.88 | 0.67 | 0.75 | 0.88 | 0.00 |
| `r4_rerank` | 0.83 | 1.00 | 0.88 | 0.83 | 1.00 | 1.00 | 0.00 |
| `g1_grounded` | 1.00 | 1.00 | 0.88 | 1.00 | 0.92 | 0.88 | 0.67 |
| `g2_verified` | 1.00 | 1.00 | 0.88 | 1.00 | 0.92 | 0.88 | 1.00 |

## Latency and cost per question

| step | ret p50 | ret p95 | e2e p50 | e2e p95 | LLM calls | in tok | out tok | USD | models |
|---|---|---|---|---|---|---|---|---|---|
| `r0_dense` | 425 | 3608 | 5247 | 13748 | 1.0 | 2369 | 131 | 0.00000 | gemma-4-26b-a4b-it, gemma-4-31b-it |
| `r4_rerank` | 15593 | 22925 | 19687 | 61542 | 1.0 | 2049 | 119 | 0.00000 | gemma-4-26b-a4b-it, gemma-4-31b-it |
| `g1_grounded` | 15562 | 16165 | 18854 | 22658 | 1.0 | 2248 | 110 | 0.00000 | gemma-4-26b-a4b-it, gemma-4-31b-it |
| `g2_verified` | 15562 | 16165 | 21786 | 28528 | 1.9 | 3466 | 231 | 0.00000 | gemma-4-26b-a4b-it, gemma-4-31b-it |

USD is 0 unless `GEMINI_PRICES` is set in `.env`. Judge cost is not included in the per-question cost.

## Judge calibration (n=24 human-labelled answers)

- Correctness: Cohen's κ = 0.63 (exact agreement 92%)
- Fully faithful: Cohen's κ = 0.00
- Reading guide: κ > 0.6 substantial, 0.4-0.6 moderate, < 0.4 treat judge scores with caution.
