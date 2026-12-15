/** Where the docs are served. The Worker in worker/ answers every request under this path. */
export const SITE = 'https://keystone.armstr.ng';
export const DOCS_PATH = '/docs';
export const SUPPORT_URL = `${SITE}/support/`;

export const description =
  'Install, configure and run Keystone, the free virtual AI Key and AI Port for UniFi Protect.';

export const AUTHOR = {
  id: 'https://armstr.ng/#person',
  name: 'Colin Armstrong',
  alternateName: 'seeARMS',
  url: 'https://armstr.ng/',
  sameAs: [
    'https://x.com/colinarms',
    'https://github.com/seeARMS',
    'https://linkedin.com/in/colinarms',
  ],
} as const;

export const gitConfig = {
  user: 'seeARMS',
  repo: 'keystone',
  branch: 'main',
  /** Where the pages live in the repository. */
  contentDir: 'docs/content/docs',
};

export const repoUrl = `https://github.com/${gitConfig.user}/${gitConfig.repo}`;

/** The page's Markdown twin, which the Worker serves at `<page>.md`. */
export function markdownUrl(url: string) {
  return url === DOCS_PATH ? `${DOCS_PATH}/index.md` : `${url}.md`;
}
