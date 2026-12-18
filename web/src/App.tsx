import { useEffect, useMemo, useState } from "react"

import { Animals } from "@/components/animals"
import { Activity } from "@/components/activity"
import { Cameras } from "@/components/cameras"
import { EventSheet } from "@/components/event-sheet"
import { Overview } from "@/components/overview"
import { ServiceSheet, Services } from "@/components/services"
import { SiteFooter } from "@/components/site-footer"
import { SiteHeader } from "@/components/site-header"
import { TooltipProvider } from "@/components/ui/tooltip"
import { useActivityHistory } from "@/hooks/use-activity-history"
import { useKeystoneData } from "@/hooks/use-keystone-data"
import { useNow, useTheme } from "@/hooks/use-theme"
import { animalCameras, type AnimalSummary } from "@/lib/animals"
import type { FeedItem, ServiceId } from "@/lib/derive"
import { deriveCameras, deriveServices, detectAcceleration, mergeFeed, overallHealth } from "@/lib/derive"

export default function App() {
  const data = useKeystoneData()
  const { preference, setPreference } = useTheme()
  const clock = useNow(1000)
  const { status, events, activity } = data

  // A static snapshot renders relative times against when it was captured, not today.
  const now = data.connection === "snapshot" && data.generatedAt ? data.generatedAt : clock

  const feed = useMemo(() => mergeFeed(events, activity, status.cameras), [events, activity, status.cameras])
  const localHistory = Boolean(data.demo) || data.connection === "snapshot"
  const historyTime = data.connection === "snapshot" ? now : data.lastUpdated ?? now
  const history = useActivityHistory(localHistory, feed, status.cameras, historyTime, data.live, data.refresh)
  const showAnimals = status.animalReview && !localHistory
  const [animals, setAnimals] = useState<AnimalSummary | null>()
  const services = useMemo(
    () => deriveServices(status, events, feed, showAnimals ? animals : undefined),
    [status, events, feed, showAnimals, animals],
  )
  const cameras = useMemo(() => deriveCameras(status), [status])
  const health = useMemo(() => overallHealth(services), [services])
  const accel = useMemo(() => detectAcceleration(status), [status])

  const [openServiceId, setOpenServiceId] = useState<ServiceId | null>(null)
  const [openEvent, setOpenEvent] = useState<FeedItem | null>(null)
  const openService = services.find((s) => s.id === openServiceId) ?? null

  const appName = String(status.app || "Keystone")
  const consoleName = String(status.control?.consoleName ?? "").trim()
  useEffect(() => {
    const prefix = health.tone === "error" ? "● " : ""
    document.title = `${prefix}${appName}${consoleName ? ` · ${consoleName}` : ""}`
  }, [appName, consoleName, health.tone])

  return (
    <TooltipProvider delayDuration={200}>
      <div className="min-h-svh">
        <SiteHeader
          appName={appName}
          version={String(status.version || "—")}
          accel={accel}
          connection={data.connection}
          live={data.live}
          setLive={data.setLive}
          lastUpdated={data.lastUpdated}
          refresh={() => { data.refresh(); history.refresh() }}
          theme={preference}
          setTheme={setPreference}
          sections={[
            { id: "services", label: "Services", tone: health.tone === "ok" ? undefined : health.tone },
            { id: "cameras", label: "Cameras" },
            ...(showAnimals ? [{ id: "animals", label: "Animals" }] : []),
            { id: "activity", label: "Activity", count: history.counts?.all },
          ]}
        />
        <main className="mx-auto max-w-[1200px] space-y-12 px-4 pb-16 sm:px-6">
          <Overview
            status={status}
            health={health}
            cameras={cameras}
            history={data.history}
            lastUpdated={data.lastUpdated}
            generatedAt={data.connection === "snapshot" ? data.generatedAt : null}
            demo={Boolean(data.demo)}
            accel={accel}
            now={now}
            onOpenService={(s) => setOpenServiceId(s.id)}
          />
          <Services services={services} onOpen={(s) => setOpenServiceId(s.id)} />
          <Cameras
            cameras={cameras}
            aiportEnabled={Boolean(status.aiport?.enabled)}
            range={localHistory || history.fallback ? null : history.range}
            cameraCounts={history.cameraCounts}
            incomplete={history.incomplete}
          />
          {showAnimals && <Animals onSummary={setAnimals} cameras={animalCameras(status.cameras, cameras, feed)} refreshAt={data.lastUpdated} />}
          <Activity
            history={history}
            now={now}
            onOpen={setOpenEvent}
          />
        </main>
        <SiteFooter
          appName={appName}
          version={String(status.version || "")}
          snapshot={data.connection === "snapshot"}
          demoLink={data.demo ? (data.demo.link ?? null) : undefined}
        />
      </div>
      <ServiceSheet service={openService} onOpenChange={(open) => !open && setOpenServiceId(null)} />
      <EventSheet item={openEvent} onOpenChange={(open) => !open && setOpenEvent(null)} />
    </TooltipProvider>
  )
}
