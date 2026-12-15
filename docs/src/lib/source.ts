import { llms, loader } from 'fumadocs-core/source';
import { defineDocs } from 'fumadocs-mdx/macro';
import { metaSchema, pageSchema } from 'fumadocs-core/source/schema';
import { resolveIcon } from './icons';
import { DOCS_PATH, SITE, description, markdownUrl, repoUrl } from './shared';

const docs = defineDocs({
  dir: 'content/docs',
  docs: { schema: pageSchema.extend({ searchTitle: pageSchema.shape.title }) },
  meta: { schema: metaSchema },
});

export const source = loader({
  baseUrl: DOCS_PATH,
  source: docs.toFumadocsSource(),
  icon: resolveIcon,
});

/**
 * Markdown for agents: /docs/llms.txt, /docs/llms-full.txt and a `.md` twin of every page.
 * Links are absolute so the files work when fetched on their own.
 */
export const docsLlms = llms(source, {
  renderPage: async (page) =>
    absoluteLinks(
      `# ${page.data.title}\n\nURL: ${SITE}${page.url}/\n${page.data.description ? `\n${page.data.description}\n` : ''}\n${await page.data.getText('processed')}`,
    ),
  renderUrl: (item) => SITE + (item.url === `${DOCS_PATH}.md` ? markdownUrl(DOCS_PATH) : item.url),
});

export const llmsIntro = `> ${description}

Docs: ${SITE}${DOCS_PATH}/. Each link below is the Markdown version of a page, and ${SITE}${DOCS_PATH}/llms-full.txt has every page in one file. Source code and issues: ${repoUrl}`;

/** Makes the docs' root-relative links and images absolute. */
function absoluteLinks(markdown: string): string {
  return markdown.replace(/(\]\(<?|href=")\/docs\//g, `$1${SITE}${DOCS_PATH}/`);
}
