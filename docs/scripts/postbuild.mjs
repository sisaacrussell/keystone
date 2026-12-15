// Arranges the static export in out/ so the Worker can serve all of it under /docs, then lists
// the pages for the AI Search sync in out/docs/ai-search.json.
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const out = fileURLToPath(new URL('../out/', import.meta.url));
const docs = join(out, 'docs');

// Next writes build files to out/_next; assetPrefix makes the pages load them from /docs/_next.
await rm(join(docs, '_next'), { recursive: true, force: true });
await rename(join(out, '_next'), join(docs, '_next'));

// The Markdown of each page is built at /docs/llms.mdx/docs/<page>.md. Serve it next to the
// page at /docs/<page>.md, and the docs home's at /docs/index.md.
const llmsDir = join(docs, 'llms.mdx');
for (const path of await readdir(llmsDir, { recursive: true })) {
  if (!path.endsWith('.md')) continue;
  const target = path === 'docs.md' ? join(docs, 'index.md') : join(out, path);
  await mkdir(dirname(target), { recursive: true });
  await rename(join(llmsDir, path), target);
}
await rm(llmsDir, { recursive: true });

// The Worker only serves /docs*, so the not-found page moves under it, and the root pages
// Next always builds go.
await rename(join(out, '404.html'), join(docs, '404.html'));
for (const name of await readdir(out)) {
  if (name !== 'docs' && name !== '_headers') await rm(join(out, name), { recursive: true });
}

const pages = [];
for (const name of await readdir(docs, { recursive: true })) {
  if (!name.endsWith('.md') || name.startsWith('_next')) continue;
  const markdown = await readFile(join(docs, name), 'utf8');
  const path = name.slice(0, -'.md'.length);
  const page = path === 'index' ? '' : path;
  pages.push({
    path: page,
    url: page ? `/docs/${page}/` : '/docs/',
    markdown: `/docs/${path}.md`,
    title: markdown.match(/^# (.+)$/m)?.[1] ?? page,
    hash: createHash('sha256').update(markdown).digest('hex').slice(0, 12),
  });
}
pages.sort((a, b) => a.path.localeCompare(b.path));
await writeFile(join(docs, 'ai-search.json'), `${JSON.stringify({ pages }, null, 2)}\n`);
console.log(`postbuild: ${pages.length} pages under out/docs`);
