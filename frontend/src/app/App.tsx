import { useEffect, useRef, useState } from "react"

import AirlockHero from "@/components/ui/airlock-spaceship-hero"
import { ApiError, ask, health, type RAGAnswer } from "@/lib/api"
import { DEFAULT_STAGE, STAGES } from "@/lib/stages"

import { AnswerPanel } from "./AnswerPanel"
import { StagePicker } from "./StagePicker"

const EXAMPLES = [
  "What erosion rate was measured on the AEPS Hall thruster pole covers during wear testing?",
  "What vacuum levels can the In-Space Propulsion facility at Plum Brook reach for hot-fire tests?",
  "What specific impulse does the Centrifugal Gas Core Reactor (CGCR) promise when using hydrogen as propellant?",
  "Who won the 2022 FIFA World Cup?",
]

type Status = { kind: "idle" } | { kind: "loading" } | { kind: "error"; message: string } | { kind: "done"; result: RAGAnswer }

export default function App() {
  const [question, setQuestion] = useState("")
  const [stage, setStage] = useState(DEFAULT_STAGE)
  const [status, setStatus] = useState<Status>({ kind: "idle" })
  const [server, setServer] = useState<"checking" | "ok" | "loading" | "down">("checking")
  const abortRef = useRef<AbortController | null>(null)
  const answerRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let cancelled = false
    const check = async () => {
      const h = await health()
      if (cancelled) return
      setServer(h ? (h.status === "ok" ? "ok" : "loading") : "down")
      if (!h || h.status !== "ok") setTimeout(check, 4000)
    }
    check()
    return () => {
      cancelled = true
    }
  }, [])

  async function submit(q = question) {
    const text = q.trim()
    if (text.length < 3 || status.kind === "loading") return
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setStatus({ kind: "loading" })
    requestAnimationFrame(() => answerRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }))
    try {
      const result = await ask(text, stage, ctrl.signal)
      setStatus({ kind: "done", result })
    } catch (e) {
      if ((e as Error).name === "AbortError") return
      setStatus({ kind: "error", message: e instanceof ApiError ? e.message : String(e) })
    }
  }

  const stageLabel = STAGES.find((s) => s.code === stage)?.label.replace(/^\d+\.\s*/, "").replace(/\s*\(Recommended\)$/, "") ?? stage
  const loading = status.kind === "loading"

  return (
    <main className="w-full min-h-screen bg-void text-ink">
      <AirlockHero
        title="INTO THE ARCHIVE"
        eyebrow="NASA Technical Reports Server, propulsion collection"
        tagline="397 NASA propulsion reports. Ask them anything; every answer cites its page."
        theme="kapton"
        skipLabel="Skip to the search"
      />

      <div className="bg-deck">
        <header className="mx-auto flex max-w-6xl items-center justify-between gap-4 border-b border-rule px-6 py-5">
          <p className="text-[15px] font-semibold tracking-tight">NTRS Propulsion Archive</p>
          <nav className="flex items-center gap-5 text-sm text-slate">
            <span className="hidden items-center gap-2 sm:inline-flex">
              <span
                aria-hidden
                className={
                  "size-2 rounded-full " +
                  (server === "ok" ? "bg-telemetry" : server === "down" ? "bg-fault" : "bg-kapton")
                }
              />
              {server === "ok"
                ? "Search engine ready"
                : server === "down"
                  ? "API offline"
                  : "Loading search models"}
            </span>
            <a href="/docs" className="hover:text-ink">
              API docs
            </a>
          </nav>
        </header>

        <div className="mx-auto grid max-w-6xl gap-10 px-6 pb-24 pt-12 lg:grid-cols-[330px_minmax(0,1fr)] lg:gap-16 lg:pt-16">
          <aside className="lg:sticky lg:top-8 lg:self-start">
            <StagePicker value={stage} onChange={setStage} disabled={loading} />
          </aside>

          <section aria-labelledby="ask-heading" className="min-w-0">
            <h2 id="ask-heading" className="text-[clamp(28px,4vw,40px)] font-bold leading-[1.1] tracking-[-0.015em]">
              Ask the reports
            </h2>
            <p className="mt-3 max-w-[60ch] text-[16px] leading-relaxed text-slate">
              Questions are answered from 31,543 passages of NASA technical memoranda, contractor reports and conference
              papers published 2018 to 2026. If the reports don't say, the answer says so.
            </p>

            <form
              className="mt-8"
              onSubmit={(e) => {
                e.preventDefault()
                submit()
              }}
            >
              <label htmlFor="question" className="sr-only">
                Your question
              </label>
              <textarea
                id="question"
                rows={3}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                    e.preventDefault()
                    submit()
                  }
                }}
                placeholder="For example: What thrust levels were tested in the RS-25 nozzle extension study?"
                className="block w-full resize-y rounded-md border border-rule bg-panel px-4 py-3.5 text-[17px] leading-relaxed text-ink placeholder:text-slate/60 focus:border-kapton/60 focus:outline-none"
              />
              <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
                <p className="text-[13px] text-slate">Ctrl + Enter to ask</p>
                <button
                  type="submit"
                  disabled={loading || question.trim().length < 3}
                  className="rounded-md bg-kapton px-6 py-2.5 text-[15px] font-semibold text-void transition-colors hover:bg-[#e2b85c] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {loading ? "Searching…" : "Ask"}
                </button>
              </div>
            </form>

            <div className="mt-8">
              <p className="mb-3 text-sm font-semibold text-ink">Try one</p>
              <ul className="space-y-1.5">
                {EXAMPLES.map((ex) => (
                  <li key={ex}>
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => {
                        setQuestion(ex)
                        submit(ex)
                      }}
                      className="text-left text-[15px] leading-snug text-slate underline decoration-rule underline-offset-4 hover:text-ink hover:decoration-kapton disabled:opacity-50"
                    >
                      {ex}
                    </button>
                  </li>
                ))}
              </ul>
            </div>

            <div ref={answerRef} className="mt-14 scroll-mt-8 border-t border-rule pt-10">
              {status.kind === "idle" ? (
                <p className="max-w-[56ch] text-[15px] leading-relaxed text-slate">
                  Your answer appears here with its citations and the passages it was drawn from. Pick a different
                  stage on the left to see how each step of the pipeline changes what comes back.
                </p>
              ) : null}

              {status.kind === "loading" ? (
                <div role="status">
                  <div className="relative h-0.5 w-full overflow-hidden bg-rule">
                    <span className="absolute inset-y-0 left-0 w-1/3 bg-kapton [animation:scan_1.4s_ease-in-out_infinite]" />
                  </div>
                  <p className="mt-4 text-[15px] text-slate">
                    Searching the archive with {stageLabel.toLowerCase()}. On the free model tier this can take 10 to 40
                    seconds.
                  </p>
                </div>
              ) : null}

              {status.kind === "error" ? (
                <div role="alert" className="rounded-md border border-fault/40 bg-fault/5 p-5">
                  <p className="font-semibold text-fault">The question didn't go through</p>
                  <p className="mt-2 text-[15px] text-ink/80">{status.message}</p>
                </div>
              ) : null}

              {status.kind === "done" ? <AnswerPanel result={status.result} stageLabel={stageLabel} /> : null}
            </div>
          </section>
        </div>

        <footer className="border-t border-rule">
          <div className="mx-auto grid max-w-6xl gap-6 px-6 py-10 text-[14px] leading-relaxed text-slate md:grid-cols-2">
            <p className="max-w-[60ch]">
              Retrieval runs locally: PostgreSQL with pgvector and full-text search, bge-large embeddings and a
              cross-encoder reranker. Answers are written by Gemma and checked sentence by sentence against the cited
              pages.
            </p>
            <p className="max-w-[60ch] md:text-right">
              Source documents: NASA Technical Reports Server, public-distribution propulsion reports. Not an official
              NASA service.
            </p>
          </div>
        </footer>
      </div>
    </main>
  )
}
