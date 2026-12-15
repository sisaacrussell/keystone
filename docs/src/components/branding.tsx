import { ArrowUpRight, Globe, Heart, MonitorPlay, Newspaper } from 'lucide-react';
import { AUTHOR, DOCS_PATH, SITE, SUPPORT_URL } from '@/lib/shared';
import type { ReactNode } from 'react';

const QUICK_LINKS = [
  { label: 'Website', href: `${SITE}/`, icon: Globe },
  { label: 'Demo', href: `${SITE}/demo/`, icon: MonitorPlay },
  { label: 'Articles', href: `${SITE}/articles/`, icon: Newspaper },
] as const;

/** Compact single-row cross-site strip under Search so sidebar nav starts near the top. */
export function SidebarBanner() {
  return (
    <nav
      aria-label="Keystone site"
      className="flex items-center gap-1 rounded-lg border border-fd-border bg-fd-secondary/50 p-1 text-xs"
    >
      {QUICK_LINKS.map(({ label, href, icon: Icon }) => (
        <a
          key={label}
          href={href}
          className="flex flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 font-medium text-fd-muted-foreground transition-colors hover:bg-fd-card hover:text-fd-foreground"
        >
          <Icon aria-hidden="true" className="size-3 shrink-0 opacity-75" />
          <span>{label}</span>
        </a>
      ))}
    </nav>
  );
}

/** Subtle sponsorship card in the sidebar footer (desktop sidebar & mobile drawer). */
export function SidebarSupportCard() {
  return (
    <a
      href={SUPPORT_URL}
      className="group mt-2 flex items-center gap-2.5 rounded-lg border border-fd-border bg-fd-secondary/40 px-2.5 py-2 text-xs transition-colors hover:border-fd-primary/40 hover:bg-fd-accent/60"
    >
      <span className="flex size-6 shrink-0 items-center justify-center rounded-md bg-fd-primary/10 text-fd-primary transition-colors group-hover:bg-fd-primary/15">
        <Heart aria-hidden="true" className="size-3.5" />
      </span>
      <span className="min-w-0 flex-1">
        <span className="block font-medium text-fd-foreground">Support Keystone</span>
        <span className="block truncate text-[11px] text-fd-muted-foreground">
          Free &amp; open source · Sponsor
        </span>
      </span>
      <ArrowUpRight
        aria-hidden="true"
        className="size-3.5 shrink-0 text-fd-muted-foreground transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-fd-foreground"
      />
    </a>
  );
}

/** Bottom bar on every doc page pairing Edit on GitHub with Colin's Protect-style signature & Support link. */
export function PageAuthorFooter({ editLink }: { editLink: ReactNode }) {
  return (
    <div className="not-prose mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-fd-border pt-6 text-xs">
      <div>{editLink}</div>
      <div className="flex flex-wrap items-center gap-2.5 text-fd-muted-foreground">
        <span className="inline-flex items-center gap-2">
          <span>Made by</span>
          <a
            href={AUTHOR.url}
            rel="me noopener"
            className="inline-flex h-8 items-center gap-2 rounded-lg border border-fd-border bg-fd-card ps-1.5 pe-2.5 font-medium text-fd-foreground transition-colors hover:border-fd-muted-foreground/50"
          >
            <span className="relative block size-5 shrink-0">
              <img
                src={`${DOCS_PATH}/images/colin.webp`}
                alt=""
                width={20}
                height={20}
                loading="lazy"
                className="size-5 rounded-full object-cover"
              />
              <span
                aria-hidden="true"
                className="absolute -right-0.5 -bottom-0.5 size-2 rounded-full bg-[#38cc65] ring-2 ring-fd-card"
              />
            </span>
            <span>{AUTHOR.name}</span>
          </a>
        </span>
        <a
          href={SUPPORT_URL}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-fd-border bg-fd-secondary/60 px-2.5 font-medium text-fd-foreground transition-colors hover:border-fd-primary/40 hover:text-fd-primary"
        >
          <Heart aria-hidden="true" className="size-3.5 text-fd-primary" />
          <span>Support Keystone</span>
        </a>
      </div>
    </div>
  );
}
