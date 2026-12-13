import { CircleAlert, CircleCheck, ExternalLink } from "lucide-react"
import { useState } from "react"

import type { Hit, RAGAnswer } from "@/lib/api"
import { cn } from "@/lib/utils"

// [REPORT, p. N] / [REPORT, pp. N-M] groups, so they can be set apart from the prose.
const CITE_RE = /(\[[^\][]*\bpp?\.\s*\d[^\][]*\])/g

function AnswerText({ text }: { text: string }) {
  const parts = text.split(CITE_RE)
  return (
    <p className="font-serif text-[19px] leading-[1.65] text-ink">
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          <span key={i} className="whitespace-nowrap font-sans text-[15px] font-medium text-telemetry">
            {part}
          </span>
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </p>
  )
}

function seconds(ms: number | undefined) {
  return ms === undefined ? "–" : `${(ms / 1000).toFixed(1)} s`
}

function pages(h: Hit) {
  return h.page_start === h.page_end ? `p. ${h.page_start}` : `pp. ${h.page_start}–${h.page_end}`
}

// Parsed PDF text keeps some HTML and Markdown (<mark>, <sup>, **bold**, # headings); show plain text.
function plain(text: string) {
  return text
    .replace(/<[^>]+>/g, "")
    .replace(/\*\*|__|`/g, "")
    .replace(/^#+\s*/gm, "")
    .replace(/\s+/g, " ")
    .trim()
}

function Passage({ hit, rank, cited }: { hit: Hit; rank: number; cited: boolean }) {
  const [open, setOpen] = useState(false)
  const preview = plain(hit.content)
  return (
    <li className="border-t border-rule py-4 first:border-t-0 first:pt-0">
      <div className="flex items-baseline gap-3">
        <span className="w-5 shrink-0 text-right font-mono text-xs text-slate">{rank}</span>
        <div className="min-w-0 flex-1">
          <p className="text-[15px] font-semibold leading-snug text-ink">{plain(hit.title)}</p>
          <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-slate">
            <span className="font-mono text-[12px] text-ink/80">{hit.report_number}</span>
            <span>{pages(hit)}</span>
            {hit.pub_year ? <span>{hit.pub_year}</span> : null}
            {hit.center ? <span>{hit.center}</span> : null}
            {hit.chunk_type === "table" ? <span className="text-kapton">Table</span> : null}
            {cited ? <span className="text-telemetry">Cited in answer</span> : null}
          </p>
          {hit.section_path ? <p className="mt-1 text-[13px] text-slate/80">{plain(hit.section_path)}</p> : null}
          <p className={cn("mt-2 text-[14px] leading-relaxed text-slate", !open && "line-clamp-2")}>{preview}</p>
          <div className="mt-2 flex gap-4 text-[13px]">
            <button type="button" onClick={() => setOpen(!open)} className="font-medium text-ink/80 hover:text-ink">
              {open ? "Show less" : "Show passage"}
            </button>
            <a
              href={`https://ntrs.nasa.gov/citations/${hit.ntrs_id}`}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-ink/80 hover:text-ink"
            >
              Open on NTRS <ExternalLink className="size-3.5" aria-hidden />
            </a>
          </div>
        </div>
      </div>
    </li>
  )
}

export function AnswerPanel({ result, stageLabel }: { result: RAGAnswer; stageLabel: string }) {
  const v = result.verification
  const invalid = result.citations.filter((c) => !c.valid)
  const citedChunks = new Set(result.citations.flatMap((c) => c.chunk_ids))
  const t = result.timings_ms

  return (
    <article aria-live="polite">
      <header className="mb-5 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h3 className="text-lg font-bold text-ink">{result.abstained ? "No answer in the reports" : "Answer"}</h3>
        <p className="text-[13px] text-slate">
          {stageLabel}, {seconds(t.total)}
        </p>
      </header>

      {result.abstained ? (
        <div className="rounded-md border border-rule bg-panel/60 p-5">
          <p className="font-serif text-[18px] leading-relaxed text-ink">{result.answer}</p>
          <p className="mt-3 text-sm text-slate">
            The pipeline found no passage that answers this. Try naming the report, engine or test facility, or
            rephrase with the terms a report would use.
          </p>
        </div>
      ) : (
        <AnswerText text={result.answer} />
      )}

      {v ? (
        <p
          className={cn(
            "mt-5 flex items-start gap-2 text-sm",
            v.removed.length ? "text-kapton" : "text-slate",
          )}
        >
          {v.removed.length ? (
            <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          ) : (
            <CircleCheck className="mt-0.5 size-4 shrink-0 text-telemetry" aria-hidden />
          )}
          <span>
            {v.checked === 0
              ? "Nothing to verify."
              : `${v.supported} of ${v.checked} sentences supported by their cited pages.`}
            {v.removed.length
              ? ` ${v.removed.length} unsupported ${v.removed.length === 1 ? "sentence was" : "sentences were"} removed.`
              : ""}
          </span>
        </p>
      ) : null}

      {v && v.removed.length ? (
        <details className="mt-3 text-sm text-slate">
          <summary className="cursor-pointer font-medium text-ink/80 hover:text-ink">Show removed sentences</summary>
          <ul className="mt-3 space-y-3 border-l-2 border-rule pl-4">
            {v.removed.map((r, i) => (
              <li key={i}>
                <p className="font-serif text-[15px] text-ink/70 line-through decoration-fault/60">{r.sentence}</p>
                <p className="mt-1 text-[13px]">{r.reason}</p>
              </li>
            ))}
          </ul>
        </details>
      ) : null}

      {result.citations.length ? (
        <section className="mt-8">
          <h4 className="mb-3 text-sm font-semibold text-ink">Citations</h4>
          <ul className="flex flex-wrap gap-2">
            {result.citations.map((c, i) => (
              <li
                key={i}
                className={cn(
                  "rounded border px-2.5 py-1 font-mono text-[12px]",
                  c.valid ? "border-telemetry/40 text-telemetry" : "border-fault/50 text-fault",
                )}
                title={c.valid ? "Matches a retrieved page" : "This page was not among the retrieved passages"}
              >
                {c.report_number}, p. {c.page}
              </li>
            ))}
          </ul>
          {invalid.length ? (
            <p className="mt-2 text-[13px] text-fault">
              {invalid.length === 1 ? "1 citation points" : `${invalid.length} citations point`} to a page that was not
              retrieved.
            </p>
          ) : null}
        </section>
      ) : null}

      <section className="mt-10">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <h4 className="text-sm font-semibold text-ink">Retrieved passages</h4>
          <p className="text-[13px] text-slate">
            Search {seconds(t.retrieval_total)}
            {t.generate !== undefined ? `, writing ${seconds(t.generate)}` : ""}
            {t.verify !== undefined ? `, checking ${seconds(t.verify)}` : ""}
          </p>
        </div>
        <ol>
          {result.hits.map((h, i) => (
            <Passage key={h.chunk_id} hit={h} rank={i + 1} cited={citedChunks.has(h.chunk_id)} />
          ))}
        </ol>
      </section>
    </article>
  )
}
