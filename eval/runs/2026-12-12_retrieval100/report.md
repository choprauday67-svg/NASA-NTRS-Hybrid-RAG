# Ablation report: 2026-12-12_retrieval100

- Questions: all non-rejected items (100; 0 human-verified)
- Generated: 2026-12-12 19:40; corpus and models below
- Answer model: `gemma-4-26b-a4b-it`, in-pipeline verifier: `gemma-4-26b-a4b-it`, judge: `gemma-4-31b-it` (strict: no fallback models)
- Embeddings `BAAI/bge-large-en-v1.5`, reranker `BAAI/bge-reranker-large`; host LAPTOP-CD5EVNP3

Values are means with 95% bootstrap CIs. Retrieval metrics exclude unanswerable questions.

## Main results

| step | P@5 | R@5 | MRR@5 | DocHit@5 | ret p95 ms | e2e p95 ms |
|---|---|---|---|---|---|---|
| `r0_dense` | 0.261 [0.22, 0.31] | 0.688 [0.59, 0.78] | 0.604 [0.51, 0.69] | 0.859 [0.79, 0.93] | 735 | – |
| `r1_hybrid` | 0.245 [0.20, 0.29] | 0.688 [0.59, 0.78] | 0.542 [0.45, 0.63] | 0.859 [0.78, 0.93] | 1338 | – |
| `r2_ctx` | 0.252 [0.21, 0.29] | 0.688 [0.59, 0.78] | 0.526 [0.44, 0.61] | 0.812 [0.73, 0.89] | 1388 | – |
| `r3_layout` | 0.240 [0.20, 0.28] | 0.706 [0.61, 0.79] | 0.545 [0.46, 0.64] | 0.859 [0.78, 0.93] | 1334 | – |
| `r4_rerank` | 0.327 [0.28, 0.37] | 0.841 [0.77, 0.91] | 0.790 [0.71, 0.86] | 0.941 [0.89, 0.99] | 17552 | – |
| `r5_router` | 0.369 [0.33, 0.41] | 0.900 [0.84, 0.95] | 0.863 [0.80, 0.92] | 0.988 [0.96, 1.00] | 14452 | – |
| `g1_grounded` | 0.369 [0.33, 0.41] | 0.900 [0.84, 0.95] | 0.863 [0.80, 0.92] | 0.988 [0.96, 1.00] | 14452 | – |
| `g2_verified` | 0.369 [0.33, 0.41] | 0.900 [0.84, 0.95] | 0.863 [0.80, 0.92] | 0.988 [0.96, 1.00] | 14452 | – |

## What each step changed (paired bootstrap vs previous step)

Δ = mean(this step − previous) on the same questions; ✱ = 95% CI excludes 0.

| step | Δ P@5 | Δ R@5 | Δ MRR@5 | Δ DocHit@5 |
|---|---|---|---|---|
| `r1_hybrid` | -0.016 (p=0.28) | +0.000 (p=1.00) | -0.062 (p=0.07) | +0.000 (p=1.00) |
| `r2_ctx` | +0.007 (p=0.59) | +0.000 (p=1.00) | -0.015 (p=0.50) | -0.047 ✱ (p=0.03) |
| `r3_layout` | -0.012 (p=0.45) | +0.018 (p=0.70) | +0.019 (p=0.63) | +0.047 ✱ (p=0.03) |
| `r4_rerank` | +0.087 ✱ (p=0.00) | +0.135 ✱ (p=0.00) | +0.245 ✱ (p=0.00) | +0.082 ✱ (p=0.02) |
| `r5_router` | +0.042 ✱ (p=0.00) | +0.059 ✱ (p=0.01) | +0.073 ✱ (p=0.00) | +0.047 ✱ (p=0.04) |
| `g1_grounded` | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) |
| `g2_verified` | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) | +0.000 (p=1.00) |

## By question type

| step | lookup R@5 | conceptual R@5 | synthesis R@5 | 
|---|---|---|---|
| `r0_dense` | 0.67 | 0.77 | 0.62 |
| `r1_hybrid` | 0.73 | 0.73 | 0.58 |
| `r2_ctx` | 0.63 | 0.73 | 0.70 |
| `r3_layout` | 0.70 | 0.70 | 0.72 |
| `r4_rerank` | 0.83 | 0.90 | 0.78 |
| `r5_router` | 1.00 | 0.90 | 0.78 |
| `g1_grounded` | 1.00 | 0.90 | 0.78 |
| `g2_verified` | 1.00 | 0.90 | 0.78 |
