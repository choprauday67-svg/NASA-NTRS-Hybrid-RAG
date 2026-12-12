import { STAGES } from "@/lib/stages"
import { cn } from "@/lib/utils"

interface Props {
  value: string
  onChange: (code: string) => void
  disabled?: boolean
}

function CodePill({ code, active }: { code: string; active?: boolean }) {
  return (
    <span
      className={cn(
        "rounded border px-1.5 py-px font-mono text-[11px] leading-5",
        active ? "border-kapton/50 text-kapton" : "border-rule text-slate",
      )}
    >
      {code}
    </span>
  )
}

/**
 * The 8-step pipeline. Desktop: a vertical ladder of radios, because the steps are cumulative
 * (each adds one change to the one above). Mobile: a native <select>, same values.
 * Option values are always the backend step codes.
 */
export function StagePicker({ value, onChange, disabled }: Props) {
  const current = STAGES.find((s) => s.code === value) ?? STAGES[STAGES.length - 1]

  return (
    <div>
      {/* Mobile */}
      <div className="lg:hidden">
        <label htmlFor="stage-select" className="mb-2 block text-sm font-semibold text-ink">
          Pipeline stage
        </label>
        <select
          id="stage-select"
          value={value}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded-md border border-rule bg-panel px-3 py-2.5 text-[15px] text-ink"
        >
          {STAGES.map((s) => (
            <option key={s.code} value={s.code}>
              {s.label}
            </option>
          ))}
        </select>
        <p className="mt-2 flex flex-wrap items-center gap-2 text-sm text-slate">
          <CodePill code={current.code} active />
          {current.description}
        </p>
      </div>

      {/* Desktop */}
      <fieldset className="hidden lg:block" disabled={disabled}>
        <legend className="mb-1 text-sm font-semibold text-ink">Pipeline stage</legend>
        <p className="mb-4 text-sm leading-snug text-slate">
          Each stage adds one change to the stage above it. Stages 1 to 6 change retrieval; 7 and 8 change how
          the answer is written and checked.
        </p>
        <div className="relative">
          {/* The ladder's rail */}
          <span aria-hidden className="absolute bottom-3 left-[7px] top-3 w-px bg-rule" />
          {STAGES.map((s) => {
            const active = s.code === value
            return (
              <label
                key={s.code}
                className={cn(
                  "group relative flex cursor-pointer gap-3 rounded-md py-2.5 pl-0 pr-2 transition-colors",
                  active ? "text-ink" : "text-slate hover:text-ink",
                )}
              >
                <input
                  type="radio"
                  name="stage"
                  value={s.code}
                  checked={active}
                  onChange={() => onChange(s.code)}
                  className="peer sr-only"
                />
                <span
                  aria-hidden
                  className={cn(
                    "relative z-10 mt-1 size-[15px] shrink-0 rounded-full border-2 bg-deck transition-colors",
                    active ? "border-kapton bg-kapton" : "border-rule group-hover:border-slate",
                    "peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-kapton",
                  )}
                />
                <span className="min-w-0">
                  <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className={cn("text-[15px] leading-tight", active ? "font-semibold" : "font-medium")}>
                      {s.label}
                    </span>
                    <CodePill code={s.code} active={active} />
                  </span>
                  <span className="mt-0.5 block text-[13px] leading-snug text-slate">{s.description}</span>
                </span>
              </label>
            )
          })}
        </div>
      </fieldset>
    </div>
  )
}
