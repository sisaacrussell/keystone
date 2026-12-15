import type { Env } from './index';
import { fetchAsset, keyStem, loadManifest } from './manifest';

// Each upload is two subrequests (read the Markdown, then upload it), so a run stays well
// inside the Workers subrequest limit. A full first index finishes over a few cron runs.
const MAX_CHANGES_PER_RUN = 20;
const PAGE_SIZE = 50;

/**
 * Makes the AI Search instance hold exactly the Markdown of the deployed pages: uploads pages
 * that are new or changed (their key has a new content hash) and deletes items no page has
 * (an edited page's old version only once its new one is searchable).
 * Runs on the cron trigger in wrangler.jsonc.
 */
export async function syncIndex(env: Env): Promise<void> {
  const pages = await loadManifest(env);

  const items: AiSearchItemInfo[] = [];
  for (let page = 1; ; page++) {
    const { result } = await env.DOCS_SEARCH.items.list({ page, per_page: PAGE_SIZE });
    items.push(...result);
    if (result.length < PAGE_SIZE) break;
  }

  // AI Search marks an item for deletion before its delete call returns, and the call often
  // times out after that, so an item already marked is left alone.
  const live = items.filter((item) => item.next_action !== 'DELETE');
  // Uploading a key again replaces its item, so a page that failed to index is uploaded again.
  const indexedKeys = new Set(live.filter((item) => item.status !== 'error').map((item) => item.key));
  const missing = [...pages].filter(([key]) => !indexedKeys.has(key));
  // An edited page's old version stays until the new one is searchable, so Ask AI never
  // loses the page while AI Search indexes it.
  const stems = new Set([...pages.keys()].map(keyStem));
  const ready = new Set(
    live.filter((item) => item.status === 'completed' && pages.has(item.key)).map((item) => keyStem(item.key)),
  );
  const stale = live.filter((item) => {
    if (pages.has(item.key)) return false;
    const stem = keyStem(item.key);
    return ready.has(stem) || !stems.has(stem);
  });

  let uploaded = 0;
  for (const [key, page] of missing.slice(0, MAX_CHANGES_PER_RUN)) {
    const markdown = await fetchAsset(env, page.markdown);
    if (!markdown.ok) throw new Error(`Couldn't read ${page.markdown}: ${markdown.status}`);
    await env.DOCS_SEARCH.items.upload(key, await markdown.text());
    uploaded++;
  }
  // A failed delete doesn't stop the others. The next run retries any item it didn't mark.
  const deletes = await Promise.allSettled(
    stale.slice(0, MAX_CHANGES_PER_RUN - uploaded).map((item) => env.DOCS_SEARCH.items.delete(item.id)),
  );
  const failures = deletes.filter((result): result is PromiseRejectedResult => result.status === 'rejected');

  console.log(
    JSON.stringify({
      message: 'AI Search sync',
      pages: pages.size,
      uploaded,
      deleted: deletes.length - failures.length,
      failedDeletes: failures.length,
      firstError: failures.length ? String(failures[0].reason) : undefined,
      remaining: missing.length - uploaded + stale.length - deletes.length,
    }),
  );
}
