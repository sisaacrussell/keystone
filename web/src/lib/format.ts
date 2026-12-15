export function num(value: unknown, fallback = 0): number {
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

export function fmtInt(value: unknown): string {
  return Math.trunc(num(value)).toLocaleString("en-US")
}

export function fmtBytes(value: unknown): string {
  const n = Math.max(0, num(value))
  if (!n) return "0 B"
  if (n < 1024) return `${Math.trunc(n)} B`
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`
  if (n < 1024 ** 3) {
    const mb = n / 1024 ** 2
    return `${mb >= 100 ? mb.toFixed(0) : mb.toFixed(1)} MB`
  }
  return `${(n / 1024 ** 3).toFixed(2)} GB`
}

export function fmtLatency(ms: unknown): string {
  const v = Math.trunc(num(ms))
  if (v <= 0) return "—"
  return v < 1000 ? `${v} ms` : `${(v / 1000).toFixed(1)}s`
}

export function fmtPercent(fraction: unknown): string {
  return `${Math.round(num(fraction) * 100)}%`
}

/** Local wall-clock time, e.g. "14:22:05". */
export function fmtClock(ts: unknown): string {
  const v = num(ts)
  if (v <= 0) return "—"
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return "—"
  return d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" })
}

export function fmtDateTime(ts: unknown): string {
  const v = num(ts)
  if (v <= 0) return "—"
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return "—"
  return d.toLocaleString(undefined, {
    weekday: "short",
    year: "numeric",
    timeZoneName: "short",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  })
}

/** "Jun 15, 14:22" */
export function fmtShortDateTime(ts: unknown): string {
  const v = num(ts)
  if (v <= 0) return "—"
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return "—"
  const date = d.toLocaleDateString(undefined, { month: "short", day: "numeric" })
  const time = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })
  return `${date}, ${time}`
}

/** Compact relative time: "now", "42s ago", "5m ago", "3h ago", "2d ago". */
export function fmtRelative(ts: unknown, now: number): string {
  const v = num(ts)
  if (v <= 0) return "—"
  return fmtAge(Math.round((now - v) / 1000))
}

export function fmtAge(s: number): string {
  if (s < 5) return "now"
  if (s < 60) return `${s}s ago`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m}m ago`
  const h = Math.floor(m / 60)
  if (h < 48) return `${h}h ago`
  return `${Math.floor(h / 24)}d ago`
}

/** Day bucket label used to group the activity timeline. */
export function fmtDayLabel(ts: number, now: number): string {
  const d = new Date(ts)
  const today = new Date(now)
  const startOf = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime()
  const diffDays = Math.round((startOf(today) - startOf(d)) / 86_400_000)
  if (diffDays === 0) return "Today"
  if (diffDays === 1) return "Yesterday"
  return d.toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" })
}

export function dayKey(ts: number): string {
  const d = new Date(ts)
  return `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`
}
