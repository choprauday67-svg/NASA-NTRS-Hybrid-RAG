export interface Citation {
  report_number: string
  page: number
  valid: boolean
  chunk_ids: number[]
}

export interface Hit {
  chunk_id: number
  ntrs_id: number
  report_number: string
  title: string
  pub_year: number | null
  center: string | null
  chunk_type: string
  section_path: string | null
  page_start: number
  page_end: number
  content: string
  score: number
  rerank_score?: number | null
}

export interface Verification {
  checked: number
  supported: number
  uncited?: number
  removed: { sentence: string; reason: string }[]
  citation_precision: number | null
}

export interface RAGAnswer {
  question: string
  answer: string
  abstained: boolean
  citations: Citation[]
  hits: Hit[]
  timings_ms: Record<string, number>
  usage: { calls?: number; input_tokens?: number; output_tokens?: number; models?: string[] }
  verification: Verification | null
}

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

export async function ask(question: string, step: string, signal?: AbortSignal): Promise<RAGAnswer> {
  let res: Response
  try {
    res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, step }),
      signal,
    })
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e
    throw new ApiError("The API server isn't reachable. Start it with: uvicorn api.main:app --port 8000", 0)
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* keep statusText */
    }
    throw new ApiError(detail || `Request failed (${res.status})`, res.status)
  }
  return res.json()
}

export async function health(): Promise<{ status: string; steps: string[] } | null> {
  try {
    const res = await fetch("/health")
    return res.ok ? res.json() : null
  } catch {
    return null
  }
}
