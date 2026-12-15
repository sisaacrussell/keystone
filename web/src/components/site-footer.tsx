import { KeystoneMark } from "@/components/site-header"

const ENDPOINTS = ["api/status", "api/events", "api/activity", "healthz"]
const PROJECT_URL = "https://keystone.armstr.ng"
const SUPPORT_URL = `${PROJECT_URL}/support/`
const LINK_CLASS = "underline-offset-4 transition-colors hover:text-foreground hover:underline"

export function SiteFooter({
  appName,
  version,
  snapshot,
  demoLink,
}: {
  appName: string
  version: string
  snapshot: boolean
  /** Set in demo mode; undefined otherwise. */
  demoLink?: string | null
}) {
  const demo = demoLink !== undefined
  const projectHref = demoLink || PROJECT_URL
  const external = !demoLink
  return (
    <footer className="border-t">
      <div className="mx-auto flex max-w-[1200px] flex-col gap-3 px-4 py-6 text-[13px] text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div className="flex items-center gap-2">
          <KeystoneMark className="size-4 opacity-70" />
          <span>
            <a
              href={projectHref}
              target={external ? "_blank" : undefined}
              rel={external ? "noopener noreferrer" : undefined}
              className={LINK_CLASS}
            >
              {appName}
            </a>
            {version ? ` ${version}` : ""} · open-source local AI for UniFi Protect ·{" "}
            <a href={SUPPORT_URL} target="_blank" rel="noopener noreferrer" className={LINK_CLASS}>
              Support Keystone
            </a>
          </span>
        </div>
        {demo && (
          <p>
            Demo with sample data; nothing here is a real home.
            {demoLink && (
              <>
                {" "}
                <a href={demoLink} className="font-medium text-foreground underline-offset-4 hover:underline">
                  Get Keystone →
                </a>
              </>
            )}
          </p>
        )}
        {!snapshot && !demo && (
          <nav aria-label="JSON endpoints" className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
            {ENDPOINTS.map((p) => (
              <a key={p} href={p} className="transition-colors hover:text-foreground">
                /{p}
              </a>
            ))}
          </nav>
        )}
      </div>
    </footer>
  )
}
