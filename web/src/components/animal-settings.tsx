import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { animalApi, bounds, displayScore, fields, parseScore, reviewedCounts, type Field, type Limits } from "@/lib/animals"

const labels = {
  min_similarity: "Minimum similarity",
  min_margin: "Minimum margin",
  single_min_similarity: "Single-animal similarity",
}
type Draft = Record<Field, string | null>
type Preview = {
  rows: { eventId: string; review: string; original: string; current: string | null; simulated: string }[]
  skipped: number
  legacy: number
}

function Comparison({ preview }: { preview: Preview }) {
  const { rows, skipped, legacy } = preview
  const counts = (field: "original" | "current" | "simulated") =>
    reviewedCounts(rows.map((r) => ({ ...r, identity: r[field] ?? "unknown" })))
  const original = counts("original")
  const simulated = counts("simulated")
  const current = rows.every((r) => r.current !== null) ? counts("current") : null
  return (
    <div className="space-y-2 rounded-lg border p-3 text-sm">
      <strong>Retrospective preview</strong>
      <p>
        {rows.length} reviewed detection{rows.length === 1 ? "" : "s"} across {original[0].events} event
        {original[0].events === 1 ? "" : "s"}. {skipped} excluded.
      </p>
      {rows.length > 0 && (
        <table className="w-full text-right tabular text-xs">
          <thead>
            <tr>
              <th className="text-left">Outcome</th>
              <th>Logged</th>
              <th>Active</th>
              <th>Draft</th>
            </tr>
          </thead>
          <tbody>
            {original.slice(1).map((item, i) => (
              <tr key={item.label} className="border-t">
                <td className="py-1 text-left">{item.label}</td>
                <td>{item.count}</td>
                <td>{current?.[i + 1].count ?? "—"}</td>
                <td>{simulated[i + 1].count}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="text-xs text-muted-foreground">
        Uses stored scores only. Missing winners, changed galleries and uncalibrated drafts are excluded. {legacy}{" "}
        older scores have an unverified gallery version. Unsure and unusable reviews are excluded.
      </p>
      <p className="text-xs text-muted-foreground">
        This is not independent validation or a guarantee of future performance. Few foreign events provide too
        little evidence to assess false acceptance.
      </p>
    </div>
  )
}

type Props = {
  global: Limits
  individual?: Limits
  id?: string
  single: boolean
  save: (data: Record<string, unknown>) => Promise<boolean>
}

export function AnimalSettings({ global, individual, id = "", single, save }: Props) {
  const active = individual ?? global
  const [draft, setDraft] = useState<Draft | null>(null)
  const [error, setError] = useState("")
  const [preview, setPreview] = useState<Preview | null>(null)
  const [waiting, setWaiting] = useState(false)
  const text = (value: number | null) => (value === null ? null : displayScore(value))
  const values = draft ?? {
    min_similarity: text(active.min_similarity),
    min_margin: text(active.min_margin),
    single_min_similarity: text(active.single_min_similarity),
  }
  function edit(field: Field, value: string | null) {
    setDraft({ ...values, [field]: value })
    setPreview(null)
    setError("")
  }
  function reset() {
    setDraft(null)
    setPreview(null)
    setError("")
  }
  async function submit(action: "thresholds" | "preview") {
    setWaiting(true)
    setError("")
    try {
      const limits = { ...active }
      for (const field of fields) {
        const raw = values[field]
        if (raw === null && active[field] !== null && !individual && field !== "single_min_similarity")
          throw Error("Set both multi-animal limits.")
        limits[field] = raw === null ? null : parseScore(field, raw, active[field] ?? global[field])
      }
      const payload = { action, id, limits }
      if (action === "thresholds") {
        if (await save(payload)) reset()
        else throw Error("Settings could not be saved.")
      } else {
        const res = await fetch(animalApi, {
          method: "POST",
          headers: { "X-Keystone-Review": "1", "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        })
        if (!res.ok) throw Error("Preview unavailable. Check your values.")
        setPreview(await res.json())
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to apply settings.")
    } finally {
      setWaiting(false)
    }
  }
  return (
    <details className="rounded-xl border bg-card p-4">
      <summary className="cursor-pointer font-semibold">
        {individual ? "Recognition settings" : "Animal Recognition Settings"}
      </summary>
      <fieldset disabled={waiting} className="mt-4 min-w-0 space-y-4">
        <p className="text-sm text-muted-foreground">
          Higher thresholds make acceptance stricter. Similarity is the minimum match with the best animal. Margin
          is the required lead over the runner-up. Scores use a ×100 scale and are not probabilities.
        </p>
        {single && (
          <p className="text-sm text-warning">
            One eligible animal. Only the single-animal threshold applies. Margin is unavailable.
          </p>
        )}
        <div className={individual ? "space-y-4" : "grid gap-4 md:grid-cols-3"}>
          {fields.map((field) => {
            const raw = values[field]
            const [min, max] = bounds(field)
            const solo = field === "single_min_similarity"
            const effective = active[field] ?? global[field]
            const enabled = raw !== null || (!individual && !solo)
            return (
              <div className="min-w-0 space-y-2" key={field}>
                <p className="text-sm font-medium">{labels[field]}</p>
                <p className="text-xs text-muted-foreground">
                  Active {effective === null ? "· Calibration required" : displayScore(effective)}{" "}
                  {individual && (active[field] === null ? "· Global" : "· Custom")}{" "}
                  {single && field === "min_margin" ? "· Not applicable" : ""}
                </p>
                {(individual || solo) && (
                  <label className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={enabled}
                      onChange={(e) => edit(field, e.target.checked ? (text(effective) ?? "") : null)}
                    />
                    {individual ? "Custom · clear to use global" : "Enable after calibration"}
                  </label>
                )}
                <div className="flex items-center gap-3">
                  <input
                    type="range"
                    className="w-full min-w-0 flex-1 accent-primary"
                    aria-label={labels[field] + " slider"}
                    min={min}
                    max={max}
                    step="0.1"
                    disabled={!enabled}
                    value={raw || text(effective) || min}
                    onChange={(e) => edit(field, Number(e.target.value).toFixed(1))}
                  />
                  <Input
                    aria-label={labels[field]}
                    type="number"
                    className="w-24 tabular"
                    step="0.1"
                    min={min}
                    max={max}
                    disabled={!enabled}
                    value={raw ?? (individual ? (text(global[field]) ?? "") : "")}
                    placeholder="—"
                    onChange={(e) => edit(field, e.target.value)}
                  />
                </div>
                <p className="text-xs text-muted-foreground">
                  {min} to {max}
                  {individual ? " · Global " + displayScore(global[field]) : ""}
                </p>
              </div>
            )
          })}
        </div>
        <div className="flex flex-wrap gap-2">
          <Button type="button" disabled={!draft} onClick={() => void submit("thresholds")}>
            Save settings
          </Button>
          <Button type="button" variant="outline" onClick={() => void submit("preview")}>
            Preview
          </Button>
          <Button type="button" variant="ghost" onClick={reset}>
            Cancel
          </Button>
        </div>
        {error && (
          <p role="alert" className="text-sm text-danger">
            {error}
          </p>
        )}
        {preview && <Comparison preview={preview} />}
      </fieldset>
    </details>
  )
}
