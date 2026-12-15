import { docsLlms, llmsIntro } from '@/lib/source';

export const revalidate = false;

export async function GET() {
  // fumadocs titles the index after the page tree and lists sidebar separators as bold items.
  // Lead with what Keystone is instead, and make each separator an llms.txt "## " section.
  const index = await (await docsLlms.serve('/llms.txt'))!.text();
  const text = index
    .replace(/^# .*\n/, `# Keystone documentation\n\n${llmsIntro}\n`)
    .replace(/^- \*\*(.+)\*\*$/gm, '## $1\n');
  return new Response(text, {
    headers: { 'content-type': 'text/plain; charset=utf-8' },
  });
}
