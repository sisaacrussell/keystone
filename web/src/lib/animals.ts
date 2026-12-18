import type { KeystoneStatus } from "./types"

export const animalApi = "api/animals"

export function animalCameras(
  registry: KeystoneStatus["cameras"],
  paired: { id: string; name: string }[],
  feed: { cameraId?: string; cameraName: string }[],
) {
  const names = { ...registry }
  for (const { id, name } of paired) if (name && name !== id) names[id] = name
  for (const { cameraId, cameraName } of feed)
    if (cameraId && cameraName && cameraName !== cameraId && !names[cameraId]) names[cameraId] = cameraName
  return names
}

export type Animal = {
  limits: Limits
  id: string
  name: string
  species: string
  refs: { id: string; photo: boolean }[]
}

export type Detection = {
  id: string
  eventId: string
  cameraId: string
  trackerID: number
  inferenceMs?: number | null
  keyMomentMs: number
  identity: string
  bestCandidate?: string | null
  minSimilarity?: number | null
  minMargin?: number | null
  recognitionAvailable?: boolean
  score: number | null
  margin: number | null
  review: string | null
  photo: boolean
  reference: string | null
}

export const outcomes = {
  correct: "Correct ID",
  wrong: "Wrong ID",
  missed: "Known missed",
  accepted: "False accept",
  rejected: "Foreign rejected",
}

export function outcome(d: Pick<Detection, "review" | "identity">) {
  if (!d.review) return "pending"
  if (d.review === "unsure" || d.review === "invalid") return d.review
  if (d.review === "foreign") return d.identity === "unknown" ? "rejected" : "accepted"
  if (d.identity === "unknown") return "missed"
  return d.identity === d.review ? "correct" : "wrong"
}

export function reviewedCounts(rows: Pick<Detection, "eventId" | "review" | "identity">[]) {
  const reviewed = rows.filter((d) => d.review)
  return Object.entries({ all: "Reviewed", ...outcomes }).map(([key, label]) => {
    const group = key === "all" ? reviewed : reviewed.filter((d) => outcome(d) === key)
    return { label, count: group.length, events: new Set(group.map((d) => d.eventId)).size }
  })
}

export function animalSummary(
  animals: Pick<Animal, "refs">[],
  detections: Pick<Detection, "identity" | "review" | "inferenceMs">[],
) {
  let total = 0, assigned = 0, confirmed = 0, elapsed = 0, timed = 0
  for (const d of detections) {
    if (!d.identity) continue
    total++
    if (d.identity !== "unknown") assigned++
    if (outcome(d) === "correct") confirmed++
    if (d.inferenceMs != null && Number.isFinite(d.inferenceMs)) {
      elapsed += d.inferenceMs
      timed++
    }
  }
  return {
    registered: animals.length,
    photos: animals.reduce((n, a) => n + a.refs.filter((r) => r.photo).length, 0),
    total, assigned, confirmed, averageMs: timed ? elapsed / timed : null,
  }
}

export type AnimalSummary = ReturnType<typeof animalSummary> & {
  integration?: { enabled: boolean; shadow: boolean; publish: boolean }
  protectReady?: boolean
}

export type Limits = {
  min_similarity: number | null
  min_margin: number | null
  single_min_similarity: number | null
}
export type Field = keyof Limits

export const fields = ["min_similarity", "min_margin", "single_min_similarity"] as const

export function displayScore(value: number | null | undefined) {
  return value == null ? "—" : (value * 100).toFixed(1)
}

export function bounds(field: Field) {
  return field === "min_margin" ? [0, 200] : [-100, 100]
}

export function parseScore(field: Field, text: string, original: number | null) {
  const [min, max] = bounds(field)
  const value = Number(text)
  if (!text.trim() || !Number.isFinite(value) || value < min || value > max || !/^-?\d+(\.\d)?$/.test(text))
    throw new Error("Enter a score within the displayed range with at most one decimal.")
  // Only edits go through the display scale. Preserve the underlying double on a round trip.
  if (original !== null && value === Number(displayScore(original))) return original
  return Math.round(value * 10) / 1000
}
