import { useCallback, useEffect, useRef, useState } from "react"
import { Camera, Cat, Dog, ImageOff, PawPrint, Plus, RefreshCw, Trash2 } from "lucide-react"

import { AnimalSettings } from "@/components/animal-settings"
import { SectionHead } from "@/components/services"
import { SoftBadge } from "@/components/status"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  animalApi,
  animalSummary,
  type AnimalSummary,
  displayScore,
  type Limits,
  outcome,
  outcomes,
  reviewedCounts,
  type Animal,
  type Detection,
} from "@/lib/animals"
import { resolveCameraName } from "@/lib/derive"
import type { KeystoneStatus } from "@/lib/types"

const select = "h-8 max-w-full rounded-lg border bg-background px-2 text-sm"
type Change = (data: Record<string, unknown> | File, animal?: string) => Promise<boolean>
type Integration = NonNullable<AnimalSummary["integration"]>
type Snapshot = {
  limits: Limits
  animals: Animal[]
  detections: Detection[]
  integration?: Integration
  protectReady?: boolean
}

function AnimalIntegration({ active, ready, save }: { active: Integration; ready: boolean; save: Change }) {
  const [draft, setDraft] = useState<Integration | null>(null)
  const values = draft ?? active
  const allowed = active.enabled && !active.shadow && active.publish && ready
  const switches = [
    ["enabled", "Enable animal recognition"],
    ["shadow", "Shadow mode"],
    ["publish", "Publish recognized animals to Protect AI Summary"],
  ] as const
  return (
    <section className="space-y-3 rounded-xl border bg-card p-4">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="mr-auto font-semibold">Animal Recognition Integration</h3>
        <SoftBadge tone={active.enabled ? "info" : "neutral"}>
          Local recognition {active.enabled ? "on" : "off"}
        </SoftBadge>
        <SoftBadge tone={allowed ? "warn" : "neutral"}>
          {allowed ? "Publishing allowed on eligible cameras" : "Publishing blocked"}
        </SoftBadge>
      </div>
      <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
        {switches.map(([key, label]) => (
          <label key={key} className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={values[key]}
              onChange={(e) => setDraft({ ...values, [key]: e.target.checked })}
            />
            {label}
          </label>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">
        Shadow mode keeps names local even when publishing is selected. Protect must request AI Summary for
        each permitted camera. Review changes cannot update summaries already sent to Protect.
      </p>
      {active.enabled && active.publish && !active.shadow && !ready && (
        <p className="text-xs text-warning">Waiting for Protect to enable summaries on an eligible camera.</p>
      )}
      {draft && (
        <div className="flex items-center gap-2">
          <Button
            onClick={async () => {
              if (await save({ action: "integration", integration: draft, expected: active })) setDraft(null)
            }}
          >
            Save integration
          </Button>
          <Button variant="outline" onClick={() => setDraft(null)}>Cancel</Button>
        </div>
      )}
    </section>
  )
}

function Profile({ animal, change }: { animal?: Animal; change: Change }) {
  return (
    <form
      className="flex flex-wrap gap-2"
      onSubmit={async (e) => {
        e.preventDefault()
        const form = e.currentTarget
        const ok = await change({
          action: animal ? "rename" : "create",
          id: animal?.id,
          ...Object.fromEntries(new FormData(form)),
        })
        if (ok && !animal) form.reset()
      }}
    >
      <Input
        aria-label="Animal name"
        name="name"
        required
        maxLength={80}
        className="min-w-32 flex-1"
        placeholder="Animal name"
        defaultValue={animal?.name}
      />
      <select aria-label="Species" name="species" className={select} defaultValue={animal?.species || "cat"}>
        <option value="cat">Cat</option>
        <option value="dog">Dog</option>
      </select>
      <Button type="submit">
        {animal ? (
          "Save"
        ) : (
          <>
            <Plus /> Register animal
          </>
        )}
      </Button>
    </form>
  )
}

function Gallery({
  animal: a,
  change,
  global,
  single,
}: {
  animal: Animal
  change: Change
  global: Limits
  single: boolean
}) {
  const cover = a.refs.find((r) => r.photo)
  const Icon = a.species === "cat" ? Cat : a.species === "dog" ? Dog : PawPrint
  return (
    <details className="min-w-0 rounded-xl border bg-card p-4">
      <summary className="flex cursor-pointer items-center gap-3">
        {cover ? (
          <img className="size-16 rounded-lg object-cover" alt="" src={animalApi + "/refs/" + cover.id} />
        ) : (
          <Icon className="size-9" />
        )}
        <div className="min-w-0 flex-1">
          <h3 className="truncate font-semibold">{a.name}</h3>
          <p className="text-sm text-muted-foreground capitalize">
            {a.species || "Unspecified"} · {a.refs.length} reference{a.refs.length === 1 ? "" : "s"}
          </p>
          <p className="truncate font-mono text-xs text-muted-foreground" title={a.id}>
            ID {a.id}
          </p>
        </div>
        <SoftBadge tone={a.refs.length >= 3 ? "info" : "warn"}>
          {a.refs.length >= 3 ? "Manage" : "Needs photos"}
        </SoftBadge>
      </summary>
      <div className="mt-4 space-y-4 border-t pt-4">
        <Profile animal={a} change={change} />
        <AnimalSettings id={a.id} global={global} individual={a.limits} single={single} save={change} />
        <p className="break-all font-mono text-xs">ID {a.id}</p>
        <label className="block text-sm">
          Add a tightly cropped photo · JPEG or PNG under 1 MiB
          <Input
            type="file"
            className="mt-2"
            accept="image/png,image/jpeg"
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) void change(file, a.id)
              e.target.value = ""
            }}
          />
        </label>
        <div className="grid max-h-96 grid-cols-2 gap-3 overflow-auto sm:grid-cols-4">
          {a.refs.map((ref, i) => (
            <div key={ref.id} className="rounded-lg border p-1">
              {ref.photo ? (
                <a href={animalApi + "/refs/" + ref.id} target="_blank" rel="noreferrer">
                  <img
                    loading="lazy"
                    src={animalApi + "/refs/" + ref.id}
                    alt={"Reference " + (i + 1)}
                    className="aspect-square w-full rounded-md bg-muted object-contain"
                  />
                </a>
              ) : (
                <p className="text-xs">No photo</p>
              )}
              <Button
                className="mt-1 w-full"
                size="xs"
                variant="ghost"
                onClick={() => {
                  if (confirm("Remove reference " + (i + 1) + " from " + a.name + "?"))
                    void change({ action: "remove", id: ref.id })
                }}
              >
                <Trash2 /> Remove
              </Button>
            </div>
          ))}
        </div>
        <Button
          variant="destructive"
          onClick={() => {
            if (confirm("Delete " + a.name + " and all its references? Reviews keep the original ID."))
              void change({ action: "delete", id: a.id, confirm: true })
          }}
        >
          Delete animal
        </Button>
      </div>
    </details>
  )
}

const filters = {
  all: "All detections",
  pending: "Not reviewed",
  correct: "Correct",
  wrong: "Incorrect",
  unknown: "Predicted unknown",
  foreign: "Foreign animal",
}

function EventReview({ rows, animals, change }: { rows: Detection[]; animals: Animal[]; change: Change }) {
  const [value, setValue] = useState("")
  async function apply() {
    const replaced = rows.filter((d) => d.review !== null && d.review !== value).length
    const action =
      value === "foreign"
        ? "Foreign animal"
        : value === "unsure"
          ? "Unsure"
          : value === "invalid"
            ? "Unusable"
            : animals.find((a) => a.id === value)?.name
    if (!value || !action) return
    if (
      !confirm(
        `Apply “${action}” to all ${rows.length} detections in this event, including hidden trackers? This will replace ${replaced} existing review${replaced === 1 ? "" : "s"}.`,
      )
    )
      return
    const expected = Object.fromEntries(rows.map((d) => [d.id, d.review]))
    if (
      await change({ action: "reviewEvent", id: rows[0].eventId, review: value, expected, replace: replaced > 0 })
    )
      setValue("")
  }
  return (
    <div className="flex flex-wrap items-center gap-2 p-3">
      <select
        aria-label="Review whole event"
        className={select}
        value={value}
        onChange={(e) => setValue(e.target.value)}
      >
        <option value="">Review whole event…</option>
        {animals.map((a) => (
          <option key={a.id} value={a.id}>
            {a.name}
          </option>
        ))}
        <option value="foreign">Foreign animal</option>
        <option value="unsure">Unsure</option>
        <option value="invalid">No animal / unusable</option>
      </select>
      <Button type="button" disabled={!value} onClick={() => void apply()}>
        Apply to all {rows.length}
      </Button>
    </div>
  )
}

export function Animals({ cameras, refreshAt, onSummary }: {
  cameras: KeystoneStatus["cameras"]
  refreshAt: number | null
  onSummary: (summary: AnimalSummary | null) => void
}) {
  const [snapshot, setSnapshot] = useState<Snapshot>({
    animals: [],
    detections: [],
    limits: { min_similarity: null, min_margin: null, single_min_similarity: null },
  })
  const [filter, setFilter] = useState("all")
  const [animal, setAnimal] = useState("")
  const [limit, setLimit] = useState(10)
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const version = useRef(0)
  const load = useCallback(async (data?: Record<string, unknown> | File, id?: string) => {
    const token = ++version.current
    try {
      const file = data instanceof File
      if (file && data.size >= 1048576) throw Error("Choose a crop under 1 MiB.")
      const response = await fetch(
        id ? animalApi + "/" + encodeURIComponent(id) + "/photo" : animalApi,
        data
          ? {
              method: "POST",
              headers: { "X-Keystone-Review": "1", "Content-Type": file ? data.type : "application/json" },
              body: file ? data : JSON.stringify(data),
            }
          : { cache: "no-store" },
      )
      if (!response.ok) throw Error((await response.json()).error || "Animal review unavailable.")
      const state: Snapshot = await response.json()
      if (version.current === token) {
        setSnapshot(state)
        onSummary({
          ...animalSummary(state.animals, state.detections),
          integration: state.integration,
          protectReady: state.protectReady,
        })
        setAnimal((current) => (state.animals.some((a) => a.id === current) ? current : ""))
        if (data) setError("")
      }
      return true
    } catch (e) {
      if (version.current === token) {
        if (!data) onSummary(null)
        setError(e instanceof Error ? e.message : "Animal review unavailable.")
      }
      return false
    }
  }, [onSummary])
  useEffect(() => {
    if (busy) return
    const first = setTimeout(() => void load(), 0)
    return () => clearTimeout(first)
  }, [refreshAt, busy, load])
  const change: Change = async (data, id) => {
    setBusy(true)
    try {
      return await load(data, id)
    } finally {
      setBusy(false)
    }
  }
  const { animals, detections, limits } = snapshot
  const eligible = animals.filter((a) => a.refs.length >= 3)
  const single = eligible.length === 1
  const allRows = new Map<string, Detection[]>()
  const name = (id: string) => (id === "unknown" ? "Unknown" : (animals.find((a) => a.id === id)?.name ?? id))
  const groups = new Map<string, Detection[]>()
  for (const d of detections) {
    const full = allRows.get(d.eventId) ?? []
    full.push(d)
    allRows.set(d.eventId, full)
    if (animal && d.identity !== animal && d.review !== animal) continue
    const result = outcome(d)
    if (filter === "unknown" && d.identity !== "unknown") continue
    if (filter === "foreign" && d.review !== "foreign") continue
    if (filter === "correct" && !["correct", "rejected"].includes(result)) continue
    if (filter === "wrong" && !["wrong", "accepted", "missed"].includes(result)) continue
    if (filter === "pending" && result !== "pending") continue
    const group = groups.get(d.eventId) ?? []
    group.push(d)
    groups.set(d.eventId, group)
  }

  return (
    <section id="animals" className="scroll-mt-28">
      <SectionHead title="Known Animals" />
      <fieldset disabled={busy} className="min-w-0 space-y-4">
        {error && (
          <p role="alert" className="rounded-lg bg-danger-soft p-3 text-sm text-danger">
            {error}
          </p>
        )}
        {snapshot.integration && (
          <AnimalIntegration
            key={JSON.stringify(snapshot.integration)}
            active={snapshot.integration}
            ready={snapshot.protectReady === true}
            save={change}
          />
        )}
        <div className="max-w-xl">
          <Profile change={change} />
        </div>
        <p className="text-sm text-muted-foreground">
          {eligible.length === 0
            ? "Recognition unavailable. Add at least three confirmed references to one profile."
            : single
              ? (eligible[0].limits.single_min_similarity ?? limits.single_min_similarity) === null
                ? "One eligible animal. Set a calibrated single-animal similarity to enable recognition. Margin does not apply."
                : "One eligible animal. Only the single-animal similarity applies. Margin is unavailable."
              : "Animals with three or more references compete on similarity and margin."}{" "}
          Select a profile to manage references and thresholds.
        </p>
        <AnimalSettings global={limits} single={single} save={change} />
        <div className="grid items-start gap-3 md:grid-cols-2">
          {animals.map((a) => (
            <Gallery key={a.id} animal={a} change={change} global={limits} single={single} />
          ))}
        </div>
        <div className="pt-6">
          <SectionHead title="Animal Detection Review">
            <Button variant="outline" onClick={() => void load()}>
              <RefreshCw /> Refresh
            </Button>
          </SectionHead>
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {reviewedCounts(detections).map((c) => (
            <div key={c.label} className="rounded-xl border bg-card p-3">
              <div className="text-sm text-muted-foreground">{c.label}</div>
              <strong className="block text-lg tabular">
                {c.count} detection{c.count === 1 ? "" : "s"}
              </strong>
              <span className="text-xs text-muted-foreground">
                Across {c.events} event{c.events === 1 ? "" : "s"}
              </span>
            </div>
          ))}
        </div>
        <p className="text-xs text-muted-foreground">
          All reviewed detections / distinct Protect events. Unsure and unusable crops count only toward Reviewed.
          Events can span outcomes.
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <select
            className={select}
            aria-label="Review filter"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value)
              setLimit(10)
            }}
          >
            {Object.entries(filters).map(([v, label]) => (
              <option value={v} key={v}>
                {label}
              </option>
            ))}
          </select>
          <select
            className={select}
            aria-label="Animal filter"
            value={animal}
            onChange={(e) => {
              setAnimal(e.target.value)
              setLimit(10)
            }}
          >
            <option value="">All animals</option>
            {animals.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </select>
          <span className="text-sm text-muted-foreground">
            {groups.size} event{groups.size === 1 ? "" : "s"}
          </span>
        </div>
        {Array.from(groups)
          .slice(0, limit)
          .map(([event, rows]) => (
            <article key={event} className="divide-y rounded-xl border bg-card">
              <header className="flex flex-wrap items-center gap-2 p-3 text-sm">
                <Camera className="size-4" />
                <strong title={rows[0].cameraId}>{resolveCameraName(rows[0].cameraId, "", cameras)}</strong>
                <code className="break-all text-xs text-muted-foreground">Event {event}</code>
                <SoftBadge>
                  {rows.length} detection{rows.length === 1 ? "" : "s"}
                </SoftBadge>
              </header>
              {(allRows.get(event)?.length ?? 0) > 1 && (
                <EventReview rows={allRows.get(event)!} animals={animals} change={change} />
              )}
              {rows.map((d) => {
                const result = outcome(d)
                const confirmed = animals.find((a) => a.id === d.review)
                const url = animalApi + "/detections/" + d.id
                return (
                  <div key={d.id} className="flex flex-wrap items-center gap-4 p-3">
                    {d.photo ? (
                      <a href={url} target="_blank" rel="noreferrer">
                        <img
                          loading="lazy"
                          src={url}
                          className="h-28 w-36 rounded-lg bg-muted object-contain"
                          alt="Inference crop"
                        />
                      </a>
                    ) : (
                      <div className="flex h-24 w-36 flex-col items-center justify-center gap-2 rounded-lg bg-muted text-xs text-muted-foreground">
                        <ImageOff className="size-5" />
                        No saved crop
                      </div>
                    )}
                    <div className="min-w-48 flex-1 space-y-1">
                      <p className="text-xs text-muted-foreground">
                        {new Date(d.keyMomentMs).toLocaleString()} · Tracker {d.trackerID}
                      </p>
                      <p className="break-all font-semibold">Predicted {name(d.identity)}</p>
                      <p className="font-mono text-xs">
                        Similarity {displayScore(d.score)} · Margin {displayScore(d.margin)}
                      </p>
                      {d.recognitionAvailable === false && (
                        <p className="text-xs text-warning">Recognition unavailable</p>
                      )}
                      {d.bestCandidate && (
                        <p className="text-xs text-muted-foreground">
                          Best {name(d.bestCandidate)} · Applied similarity {displayScore(d.minSimilarity)} ·
                          Margin {displayScore(d.minMargin)}
                        </p>
                      )}
                      <SoftBadge
                        tone={
                          ["correct", "rejected"].includes(result)
                            ? "ok"
                            : ["accepted", "missed", "wrong"].includes(result)
                              ? "warn"
                              : "neutral"
                        }
                      >
                        {result === "pending"
                          ? "Not reviewed"
                          : result === "unsure"
                            ? "Unsure"
                            : result === "invalid"
                              ? "Unusable"
                              : outcomes[result]}
                      </SoftBadge>
                    </div>
                    <div className="grid w-full gap-2 sm:w-60">
                      <select
                        aria-label={"Review tracker " + d.trackerID}
                        className={select}
                        value={d.review ?? ""}
                        onChange={(e) =>
                          void change({ action: "review", id: d.id, review: e.target.value || null })
                        }
                      >
                        <option value="">Not reviewed</option>
                        {animals.map((a) => (
                          <option value={a.id} key={a.id}>
                            {d.identity === a.id ? "Correct · " : "Actually · "}
                            {a.name}
                          </option>
                        ))}
                        <option value="foreign">Foreign animal</option>
                        <option value="unsure">Unsure</option>
                        <option value="invalid">No animal / unusable</option>
                        {d.review && !confirmed && !["foreign", "unsure", "invalid"].includes(d.review) && (
                          <option value={d.review}>Removed · {d.review}</option>
                        )}
                      </select>
                      {d.reference ? (
                        <span className="text-xs">Reference for {name(d.reference)}</span>
                      ) : (
                        confirmed &&
                        d.photo && (
                          <Button
                            variant="outline"
                            onClick={() => void change({ action: "promote", id: d.id, animal: confirmed.id })}
                          >
                            Add reference for {confirmed.name}
                          </Button>
                        )
                      )}
                    </div>
                  </div>
                )
              })}
            </article>
          ))}
        {!groups.size && <p className="py-6 text-center text-sm text-muted-foreground">No matching detections.</p>}
        {groups.size > limit && (
          <Button variant="outline" onClick={() => setLimit(limit + 10)}>
            Show more events
          </Button>
        )}
      </fieldset>
    </section>
  )
}
