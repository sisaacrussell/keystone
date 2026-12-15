import type { Env } from './index';

/** A page of the docs, as scripts/postbuild.mjs lists it in /docs/ai-search.json. */
export interface ManifestPage {
  /** the page's path under /docs, '' for the docs home */
  path: string;
  url: string;
  markdown: string;
  title: string;
  /** the first 12 hex digits of the SHA-256 of the page's Markdown */
  hash: string;
}

const ASSET_ORIGIN = 'https://assets.invalid';

let cached: Promise<Map<string, ManifestPage>> | undefined;

/** The pages of the deployed build, by AI Search item key. */
export function loadManifest(env: Env): Promise<Map<string, ManifestPage>> {
  cached ??= (async () => {
    const response = await fetchAsset(env, '/docs/ai-search.json');
    if (!response.ok) throw new Error(`Couldn't read /docs/ai-search.json: ${response.status}`);
    const { pages } = (await response.json()) as { pages: ManifestPage[] };
    return new Map(pages.map((page) => [itemKey(page), page]));
  })().catch((error: unknown) => {
    cached = undefined;
    throw error;
  });
  return cached;
}

/**
 * The AI Search item key of a page's Markdown. The content hash is part of the key, so an
 * edited page becomes a new item and the sync never has to compare contents.
 */
export function itemKey(page: ManifestPage): string {
  return `${page.path || 'index'}.${page.hash}.md`;
}

/** An item key without its content hash, the same for every version of a page. */
export function keyStem(key: string): string {
  return key.replace(/\.[0-9a-f]{12}\.md$/, '');
}

export function fetchAsset(env: Env, path: string): Promise<Response> {
  return env.ASSETS.fetch(new URL(path, ASSET_ORIGIN));
}
