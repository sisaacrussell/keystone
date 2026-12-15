// Serve Markdown when Accept lists text/markdown (or text/x-markdown) with
// q > 0 and q >= text/html. Ties go to Markdown (Claude Code sends q=1 for both);
// browsers never advertise text/markdown so they always receive HTML.
// Same rule as keystone-web's src/lib/negotiate.ts, so the whole site answers alike.
export function prefersMarkdown(accept: string | null | undefined): boolean {
  let markdown = 0;
  let html = 0;
  for (const range of (accept ?? '').toLowerCase().split(',')) {
    const [type, ...params] = range.split(';').map((part) => part.trim());
    const q = params.find((param) => param.startsWith('q='));
    const weight = q ? Number.parseFloat(q.slice(2)) : 1;
    if (Number.isNaN(weight)) continue;
    if (type === 'text/markdown' || type === 'text/x-markdown') markdown = Math.max(markdown, weight);
    else if (type === 'text/html') html = Math.max(html, weight);
  }
  return markdown > 0 && markdown >= html;
}
