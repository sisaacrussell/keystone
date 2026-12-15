import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { AUTHOR, DOCS_PATH, SITE, gitConfig } from './shared';

const SECTION_LABELS: Record<string, string> = {
  install: 'Install',
  features: 'Features',
  languages: 'Search in other languages',
  hardware: 'Hardware',
  networking: 'Networking',
  reference: 'Reference',
  configuration: 'Configuration',
};

const REPO_ROOT = resolve(process.cwd(), '..');
const lastModifiedCache = new Map<string, string | undefined>();

/** Last git commit date (YYYY-MM-DD) for a content file, cached per build. */
export function getLastModified(pagePath: string): string | undefined {
  if (lastModifiedCache.has(pagePath)) return lastModifiedCache.get(pagePath);
  const relPath = `${gitConfig.contentDir}/${pagePath}`;
  let date: string | undefined;
  try {
    const out = execFileSync('git', ['log', '-1', '--format=%cs', '--', relPath], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (/^\d{4}-\d{2}-\d{2}$/.test(out)) date = out;
  } catch {
    date = undefined;
  }
  lastModifiedCache.set(pagePath, date);
  return date;
}

export interface PageSchemaInput {
  url: string;
  slugs: string[];
  path: string;
  title: string;
  searchTitle?: string;
  description?: string;
  hasPage: (slugs: string[]) => boolean;
}

/** Per-page JSON-LD graph linking each doc page to Keystone, its website and Colin Armstrong. */
export function buildPageSchema(page: PageSchemaInput) {
  const canonicalUrl = `${SITE}${page.url}/`;
  const lastModified = getLastModified(page.path);

  const crumbs: { name: string; item: string }[] = [
    { name: 'Keystone', item: `${SITE}/` },
    { name: 'Docs', item: `${SITE}${DOCS_PATH}/` },
  ];

  for (let i = 0; i < page.slugs.length - 1; i++) {
    const prefix = page.slugs.slice(0, i + 1);
    const segment = page.slugs[i]!;
    const label = SECTION_LABELS[segment] ?? segment;
    if (page.hasPage(prefix)) {
      crumbs.push({ name: label, item: `${SITE}${DOCS_PATH}/${prefix.join('/')}/` });
    }
  }

  if (page.slugs.length > 0) {
    crumbs.push({ name: page.title, item: canonicalUrl });
  }

  return {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'TechArticle',
        '@id': `${canonicalUrl}#article`,
        headline: page.searchTitle ?? page.title,
        name: page.title,
        ...(page.description ? { description: page.description } : {}),
        url: canonicalUrl,
        inLanguage: 'en',
        ...(lastModified ? { dateModified: lastModified } : {}),
        image: `${SITE}/og.png`,
        isPartOf: { '@id': `${SITE}/#website` },
        about: { '@id': `${SITE}/#app` },
        author: { '@id': AUTHOR.id },
        publisher: { '@id': AUTHOR.id },
        mainEntityOfPage: { '@type': 'WebPage', '@id': canonicalUrl },
      },
      {
        '@type': 'Person',
        '@id': AUTHOR.id,
        name: AUTHOR.name,
        alternateName: AUTHOR.alternateName,
        url: AUTHOR.url,
        sameAs: [...AUTHOR.sameAs],
      },
      {
        '@type': 'BreadcrumbList',
        '@id': `${canonicalUrl}#breadcrumbs`,
        itemListElement: crumbs.map((crumb, index) => ({
          '@type': 'ListItem',
          position: index + 1,
          name: crumb.name,
          item: crumb.item,
        })),
      },
    ],
  };
}
