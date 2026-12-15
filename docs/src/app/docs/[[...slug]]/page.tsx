import { source } from '@/lib/source';
import {
  DocsBody,
  DocsDescription,
  DocsPage,
  DocsTitle,
  EditOnGitHub,
  MarkdownCopyButton,
  ViewOptionsPopover,
} from 'fumadocs-ui/layouts/docs/page';
import { notFound } from 'next/navigation';
import { PageAuthorFooter } from '@/components/branding';
import { getMDXComponents } from '@/components/mdx';
import type { Metadata } from 'next';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import { buildPageSchema } from '@/lib/schema';
import { AUTHOR, SITE, gitConfig, markdownUrl, repoUrl } from '@/lib/shared';

export default async function Page(props: PageProps<'/docs/[[...slug]]'>) {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const { body: MDX, toc } = await page.data.load();
  const md = markdownUrl(page.url);
  const file = `${gitConfig.contentDir}/${page.path}`;
  const schema = buildPageSchema({
    url: page.url,
    slugs: page.slugs,
    path: page.path,
    title: page.data.title,
    searchTitle: page.data.searchTitle,
    description: page.data.description,
    hasPage: (slugs) => Boolean(source.getPage(slugs)),
  });

  return (
    <DocsPage toc={toc} full={page.data.full}>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(schema).replace(/</g, '\\u003c') }}
      />
      <DocsTitle>{page.data.title}</DocsTitle>
      <DocsDescription className="mb-0">{page.data.description}</DocsDescription>
      <div className="flex flex-row flex-wrap items-center gap-2 border-b pb-6">
        <MarkdownCopyButton markdownUrl={md} />
        <ViewOptionsPopover
          markdownUrl={md}
          githubUrl={`${repoUrl}/blob/${gitConfig.branch}/${file}`}
          pageUrl={`${SITE}${page.url}/`}
        />
      </div>
      <DocsBody>
        <MDX components={getMDXComponents({ a: createRelativeLink(source, page) })} />
      </DocsBody>
      <PageAuthorFooter editLink={<EditOnGitHub href={`${repoUrl}/edit/${gitConfig.branch}/${file}`} />} />
    </DocsPage>
  );
}

export async function generateStaticParams() {
  return source.generateParams();
}

export async function generateMetadata(props: PageProps<'/docs/[[...slug]]'>): Promise<Metadata> {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const url = `${SITE}${page.url}/`;
  const { searchTitle, title, description } = page.data;
  return {
    title: searchTitle ? { absolute: searchTitle } : title,
    description,
    authors: [{ name: AUTHOR.name, url: AUTHOR.url }],
    alternates: {
      canonical: url,
      types: { 'text/markdown': `${SITE}${markdownUrl(page.url)}` },
    },
    openGraph: {
      type: 'website',
      siteName: 'Keystone',
      url,
      title: searchTitle ?? title,
      description,
      images: [{ url: `${SITE}/og.png`, width: 1200, height: 630 }],
    },
  };
}
