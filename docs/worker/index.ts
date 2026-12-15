// The docs Worker at keystone.armstr.ng/docs*. It serves the static export in ../out and adds:
// - a Markdown version of each page at <page>.md, and on the page URL itself when the request's
//   Accept header prefers text/markdown;
// - POST /docs/api/chat, the Ask AI drawer (chat.ts);
// - a cron job that keeps the AI Search index in step with the deployed pages (sync.ts).
// Files under /docs/_next/ skip the Worker (run_worker_first in wrangler.jsonc).

import { SITE, markdownUrl } from '../src/lib/shared';
import { handleChat } from './chat';
import { prefersMarkdown } from './negotiate';
import { syncIndex } from './sync';

export interface Env {
  ASSETS: Fetcher;
  AI: Ai;
  DOCS_SEARCH: AiSearchInstance;
  CHAT_LIMITER: RateLimit;
  CHAT_MODEL: string;
}

const NOINDEX_FILES = new Set([
  '/docs/llms.txt',
  '/docs/llms-full.txt',
  '/docs/ai-search.json',
  '/docs/api/search',
]);

// The same headers keystone-web's _headers sets. _headers rules don't apply to Worker responses.
const SECURITY_HEADERS: Record<string, string> = {
  'strict-transport-security': 'max-age=63072000; includeSubDomains; preload',
  'x-content-type-options': 'nosniff',
  'x-frame-options': 'DENY',
  'referrer-policy': 'strict-origin-when-cross-origin',
  'permissions-policy': 'camera=(), microphone=(), geolocation=(), browsing-topics=()',
};

export default {
  async fetch(request, env) {
    return secure(await route(request, env));
  },

  async scheduled(_controller, env, ctx) {
    ctx.waitUntil(syncIndex(env));
  },
} satisfies ExportedHandler<Env>;

async function route(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);
  const { pathname } = url;

  if (pathname === '/docs/api/chat') return handleChat(request, env);
  if (pathname === '/docs') return Response.redirect(`${url.origin}/docs/${url.search}`, 301);

  const reading = request.method === 'GET' || request.method === 'HEAD';
  if (reading && pathname.endsWith('.md')) return markdown(request, env, pathname === '/docs.md' ? '/docs/index.md' : pathname);
  if (reading && isPage(pathname) && prefersMarkdown(request.headers.get('accept'))) {
    const response = await markdown(request, env, markdownUrl(pathname.replace(/\/$/, '')));
    if (response.status !== 404) return response;
  }

  // Next's prefetch files have "$" in their names, and the asset server redirects any spelling
  // but its percent-encoded one, so encode it here and save every prefetch a round trip.
  if (pathname.includes('$')) {
    url.pathname = pathname.replaceAll('$', '%24');
    request = new Request(url, request);
  }
  const response = await env.ASSETS.fetch(request);
  // Utility files for agents and search: keep out of search engine results.
  if (NOINDEX_FILES.has(pathname)) {
    const out = new Response(response.body, response);
    if (pathname === '/docs/api/search') out.headers.set('content-type', 'application/json; charset=utf-8');
    else if (pathname.endsWith('.txt')) out.headers.set('content-type', 'text/plain; charset=utf-8');
    out.headers.set('x-robots-tag', 'noindex');
    return out;
  }
  if (!response.headers.get('content-type')?.startsWith('text/html')) return response;
  const html = new Response(response.body, response);
  html.headers.append('vary', 'Accept');
  return html;
}

/** A page's Markdown, with the canonical link of its HTML page. */
async function markdown(request: Request, env: Env, path: string): Promise<Response> {
  // Forward the request's headers so conditional requests can get a 304.
  const file = await env.ASSETS.fetch(new Request(new URL(path, request.url), request));
  // A missing file comes back as the docs 404 page.
  if (!file.ok && file.status !== 304) return file;
  const page = path === '/docs/index.md' ? '/docs/' : `${path.slice(0, -'.md'.length)}/`;
  const headers = new Headers(file.headers);
  headers.set('content-type', 'text/markdown; charset=utf-8');
  headers.append('vary', 'Accept');
  headers.set('link', `<${SITE}${page}>; rel="canonical"`);
  headers.set('x-robots-tag', 'noindex');
  return new Response(request.method === 'HEAD' ? null : file.body, { status: file.status, headers });
}

/** Whether a path names an HTML page, which has no file extension. */
function isPage(pathname: string): boolean {
  return !pathname.slice(pathname.lastIndexOf('/') + 1).includes('.') && !pathname.startsWith('/docs/_next/');
}

function secure(response: Response): Response {
  const secured = new Response(response.body, response);
  for (const [name, value] of Object.entries(SECURITY_HEADERS)) {
    if (!secured.headers.has(name)) secured.headers.set(name, value);
  }
  return secured;
}
