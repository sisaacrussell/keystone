import { useLayoutEffect, useRef, useState } from "react"
import type { LucideIcon } from "lucide-react"
import {
  AudioLines,
  Captions,
  ChevronRight,
  Network,
  PawPrint,
  RectangleHorizontal,
  ScanFace,
  ScanSearch,
  Sparkles,
  Wand2,
} from "lucide-react"
import { cn } from "cn"

import { CopyButton, CopyJsonButton, focusSheet, KvTree } from "@/components/kv-tree"
import { ChipList, SoftBadge, StatusBadge, toneText } from "@/components/status"
import { Progress } from "@/components/ui/progress"
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { ServiceId, ServiceView } from "@/lib/derive"

export const SERVICE_META: Record<ServiceId, { icon: LucideIcon; blurb: string }> = {
  control: {
    icon: Network,
    blurb: "Keystone presents itself to UniFi Protect as an AI Key over the UCP4 control channel.",
  },
  aiport: {
    icon: Sparkles,
    blurb: "A virtual AI Port X. Protect relays paired cameras over FLV and Keystone runs smart detections locally.",
  },
  vision: {
    icon: Captions,
    blurb: "A vision-language model writes the event descriptions and tags shown in Protect.",
  },
  search: {
    icon: ScanSearch,
    blurb: "CLIP image and text embeddings back Protect’s Find Anything search.",
  },
  faces: {
    icon: ScanFace,
    blurb: "Detects faces in event frames and matches them against your local gallery.",
  },
  animals: {
    icon: PawPrint,
    blurb: "Auto ID counts assigned identities across stored detections. Confirmed counts matches verified in review.",
  },
  lpr: {
    icon: RectangleHorizontal,
    blurb: "Finds and reads license plates locally, then reports them back to Protect.",
  },
  stt: {
    icon: AudioLines,
    blurb: "Transcribes speech clips locally with Whisper.",
  },
  enhance: {
    icon: Wand2,
    blurb: "Restores low-resolution face crops before recognition and display.",
  },
}

function initials(name: string): string {
  const parts = name.trim().split(/\s+/)
  return ((parts[0]?.[0] ?? "") + (parts.length > 1 ? (parts[parts.length - 1]?.[0] ?? "") : "")).toUpperCase()
}

/** True while the element's text overflows its clamp (re-checked whenever it resizes). */
function useIsClamped<T extends HTMLElement>(enabled: boolean) {
  const ref = useRef<T>(null)
  const [clamped, setClamped] = useState(false)
  useLayoutEffect(() => {
    const el = ref.current
    if (!enabled || !el) return
    const measure = () => setClamped(el.scrollHeight > el.clientHeight + 1)
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [enabled])
  return [ref, enabled && clamped] as const
}

/**
 * The subsystem's most recent error. Keystone keeps the last one until the
 * subsystem is reloaded, so it may predate a recovery; hence "Last error".
 * Cards show three lines (the whole card opens the details sheet) and say so
 * when the text is actually cut off; the sheet shows all of it, line breaks
 * intact, with a copy button.
 */
function ErrorNote({ error, label, expanded }: { error: string; label?: string; expanded: boolean }) {
  const [previewRef, clipped] = useIsClamped<HTMLParagraphElement>(!expanded)
  return (
    <div className="rounded-md bg-danger-soft px-2.5 py-2 text-danger">
      <div className="mb-1 flex items-center justify-between gap-2">
        <p className="min-w-0 truncate text-[11.5px] font-medium" title={label}>
          {label ?? "Last error"}
        </p>
        {expanded && <CopyButton text={error} label="Copy error" size="xs" className="h-6 bg-card text-foreground" />}
      </div>
      {expanded ? (
        <pre className="max-h-80 overflow-auto font-mono text-[11.5px] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]">
          {error}
        </pre>
      ) : (
        <p ref={previewRef} className="line-clamp-3 font-mono text-[11.5px] leading-relaxed [overflow-wrap:anywhere]">
          {error}
        </p>
      )}
      {clipped && <p className="mt-1 text-[11.5px] font-medium underline-offset-2 group-hover:underline">View full error</p>}
    </div>
  )
}

function NoticeNote({ notice, label, expanded }: { notice: string; label?: string; expanded: boolean }) {
  const [previewRef, clipped] = useIsClamped<HTMLParagraphElement>(!expanded)
  return (
    <div className="rounded-md bg-warning-soft px-2.5 py-2 text-warning">
      <p className="mb-1 min-w-0 truncate text-[11.5px] font-medium" title={label}>
        {label ?? "Notice"}
      </p>
      <p
        ref={previewRef}
        className={cn("text-[12px] leading-relaxed [overflow-wrap:anywhere]", !expanded && "line-clamp-3")}
      >
        {notice}
      </p>
      {clipped && <p className="mt-1 text-[11.5px] font-medium underline-offset-2 group-hover:underline">View full note</p>}
    </div>
  )
}

function ServiceBody({ s, expanded = false }: { s: ServiceView; expanded?: boolean }) {
  return (
    <>
      {s.headline && (
        <p className="flex min-w-0 items-baseline gap-2">
          <span
            className={cn(
              "truncate text-lg font-medium tracking-[-0.025em]",
              s.headlineMono && "font-mono text-base tracking-normal",
            )}
          >
            {s.headline}
          </span>
          {s.headlineSub && <span className="shrink-0 truncate text-[13px] text-muted-foreground">{s.headlineSub}</span>}
        </p>
      )}
      <ChipList chips={s.chips} />
      {s.stats && (
        <div
          className={cn(
            "grid gap-px overflow-hidden rounded-md border bg-border",
            s.stats.length === 4 ? "grid-cols-4" : s.stats.length === 2 ? "grid-cols-2" : "grid-cols-3",
          )}
        >
          {s.stats.map((st) => (
            <div key={st.label} className="min-w-0 bg-card px-2 py-2">
              <p className={cn("truncate text-[15px] font-medium tabular", st.tone && toneText[st.tone])}>{st.value}</p>
              <p className="truncate text-[11px] text-muted-foreground">{st.label}</p>
            </div>
          ))}
          {s.stats.length !== 4 &&
            s.stats.length !== 2 &&
            Array.from({ length: (3 - (s.stats.length % 3)) % 3 }, (_, i) => (
              <div key={`pad-${i}`} className="bg-card" />
            ))}
        </div>
      )}
      {s.progress && (
        <div className="space-y-1.5">
          <div className="flex items-baseline justify-between gap-2 text-[13px]">
            <span className="text-muted-foreground">{s.progress.label}</span>
            <span className="font-mono text-xs tabular">{s.progress.pct}%</span>
          </div>
          <Progress value={s.progress.pct} className="h-1" />
          <p className="font-mono text-[11.5px] text-muted-foreground">{s.progress.detail}</p>
        </div>
      )}
      {s.rows.length > 0 && (
        <dl className="text-[13px]">
          {s.rows.map((r) => (
            <div key={r.label} className="flex items-baseline justify-between gap-3 py-0.5" title={r.title}>
              <dt className="shrink-0 text-muted-foreground">{r.label}</dt>
              <dd className="truncate font-mono text-xs tabular">{r.value}</dd>
            </div>
          ))}
        </dl>
      )}
      {s.people && s.people.length > 0 && (
        <div className="flex items-center gap-2">
          <div className="flex -space-x-1.5">
            {s.people.slice(0, 6).map((p) => (
              <Tooltip key={p.name}>
                <TooltipTrigger asChild>
                  <span className="grid size-6 place-items-center rounded-full border-2 border-card bg-muted text-[10px] font-semibold text-muted-foreground">
                    {initials(p.name)}
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  {p.name} · {p.refs} reference{p.refs === 1 ? "" : "s"}
                </TooltipContent>
              </Tooltip>
            ))}
          </div>
          <span className="truncate text-xs text-muted-foreground">
            {s.people.map((p) => p.name).join(", ")}
          </span>
        </div>
      )}
      {s.rejections && s.rejections.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-muted-foreground">Rejected</span>
          <ChipList chips={s.rejections} />
        </div>
      )}
      {s.disabledHint && (
        <p className="text-[13px] text-muted-foreground">
          Disabled. Enable with <code className="rounded bg-muted px-1 py-0.5 font-mono text-[11.5px]">{s.disabledHint}</code>
        </p>
      )}
      {s.notice && <NoticeNote notice={s.notice} label={s.noticeLabel} expanded={expanded} />}
      {s.error && <ErrorNote error={s.error} label={s.errorLabel} expanded={expanded} />}
    </>
  )
}

function ServiceCard({ s, onOpen }: { s: ServiceView; onOpen: () => void }) {
  const Icon = SERVICE_META[s.id].icon
  const card = (
    <button
      type="button"
      onClick={onOpen}
      className={cn(
        "group flex h-full flex-col gap-3 rounded-lg border bg-card p-4 text-left transition-colors hover:border-border-strong focus-visible:ring-3 focus-visible:ring-ring/40 focus-visible:outline-none",
        s.tone === "error" && "border-danger/40 hover:border-danger/60",
        s.tone === "warn" && s.notice && "border-warning/40 hover:border-warning/60",
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2.5">
          <span
            className={cn(
              "grid size-8 shrink-0 place-items-center rounded-md border bg-background text-muted-foreground",
              s.tone === "off" && "opacity-60",
            )}
          >
            <Icon className="size-4" strokeWidth={1.75} />
          </span>
          <p className="min-w-0 truncate text-sm font-medium tracking-[-0.01em]">{s.title}</p>
        </div>
        <StatusBadge tone={s.tone} pulse={s.tone === "info"}>
          {s.state}
        </StatusBadge>
      </div>
      <ServiceBody s={s} />
      <span className="mt-auto flex items-center gap-1 pt-1 text-xs text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
        Details <ChevronRight className="size-3 transition-transform group-hover:translate-x-0.5" />
      </span>
    </button>
  )
  if (!s.manageAnimals) return card
  return (
    <div className="relative grid min-w-0">
      {card}
      <a href="#animals" className="absolute right-4 bottom-4 flex items-center gap-1 text-xs font-medium text-primary hover:underline">
        Manage animals <ChevronRight className="size-3" />
      </a>
    </div>
  )
}

export function Services({
  services,
  onOpen,
}: {
  services: ServiceView[]
  onOpen: (s: ServiceView) => void
}) {
  const active = services.filter((s) => s.tone !== "off").length
  return (
    <section id="services" className="scroll-mt-28">
      <SectionHead title="Services" meta={`${active} of ${services.length} enabled`} />
      <div className="grid gap-3 sm:grid-cols-2 sm:gap-4 xl:grid-cols-4">
        {services.map((s) => (
          <ServiceCard key={s.id} s={s} onOpen={() => onOpen(s)} />
        ))}
      </div>
    </section>
  )
}

export function SectionHead({ title, meta, children }: { title: string; meta?: string; children?: React.ReactNode }) {
  return (
    <div className="mb-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
      <h2 className="text-2xl font-semibold tracking-[-0.035em]">{title}</h2>
      {meta && <p className="text-sm text-muted-foreground tabular">{meta}</p>}
      {children}
    </div>
  )
}

export function ServiceSheet({
  service,
  onOpenChange,
}: {
  service: ServiceView | null
  onOpenChange: (open: boolean) => void
}) {
  const s = service
  const Icon = s ? SERVICE_META[s.id].icon : null
  return (
    <Sheet open={Boolean(s)} onOpenChange={onOpenChange}>
      <SheetContent className="w-full gap-0 outline-none sm:max-w-md" onOpenAutoFocus={focusSheet}>
        {s && Icon && (
          <>
            <SheetHeader className="border-b">
              <div className="flex items-center gap-2.5">
                <span className="grid size-8 place-items-center rounded-md border bg-background text-muted-foreground">
                  <Icon className="size-4" strokeWidth={1.75} />
                </span>
                <SheetTitle className="text-base tracking-[-0.02em]">{s.title}</SheetTitle>
                {s.port && <SoftBadge mono>{s.port}</SoftBadge>}
                <StatusBadge tone={s.tone} className="mr-8 ml-auto">
                  {s.state}
                </StatusBadge>
              </div>
              <SheetDescription>{SERVICE_META[s.id].blurb}</SheetDescription>
            </SheetHeader>
            <div className="flex-1 space-y-6 overflow-y-auto p-4">
              <div className="space-y-3">
                <ServiceBody s={s} expanded />
              </div>
              <div>
                <p className="mb-2 text-[13px] font-medium text-muted-foreground">Raw status</p>
                <div className="rounded-lg border bg-card px-3 py-1.5">
                  <KvTree data={(s.raw ?? {}) as Record<string, unknown>} />
                </div>
              </div>
            </div>
            <SheetFooter className="border-t">
              <CopyJsonButton data={s.raw} />
            </SheetFooter>
          </>
        )}
      </SheetContent>
    </Sheet>
  )
}
