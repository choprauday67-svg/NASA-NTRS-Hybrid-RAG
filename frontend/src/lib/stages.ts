/** The ablation ladder. `code` is the exact backend step name sent to POST /ask; never change it. */
export interface Stage {
  code: string
  label: string
  description: string
}

export const STAGES: Stage[] = [
  { code: "r0_dense", label: "1. Vector Search Only (Baseline)", description: "Embedding similarity over fixed 420-token chunks." },
  { code: "r1_hybrid", label: "2. Hybrid Search (Vector + Keyword)", description: "Adds full-text keyword matching, merged by rank fusion." },
  { code: "r2_ctx", label: "3. Context-Enriched Chunks", description: "Each chunk is embedded with its report title and section." },
  { code: "r3_layout", label: "4. Layout-Aware Chunks", description: "Chunks follow the report's headings and keep tables whole." },
  { code: "r4_rerank", label: "5. Cross-Encoder Reranked", description: "A reranking model re-scores the top 40 candidates." },
  { code: "r5_router", label: "6. Smart Query Router", description: "Looks up report IDs exactly and applies year and center filters." },
  { code: "g1_grounded", label: "7. Citation-Grounded Answer", description: "Answers only from the sources, cites every sentence, or declines." },
  { code: "g2_verified", label: "8. Claim-Verified Answer (Recommended)", description: "Checks each cited claim against its page and drops unsupported ones." },
]

export const DEFAULT_STAGE = "g2_verified"
