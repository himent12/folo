// Generates site/.gen from repo Markdown with search.json, llms.txt, llms-full.txt, media, and link/orphan checks.
import { mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, posix, resolve } from 'node:path';
import type { MarkdownIt, Token } from 'markdown-it';
import { BLOB_URL, GEN_DIR, LANDING_SRC, LLMS_SRC, NAV, REPO_DIR, slugFor } from './config.ts';
import { renderLanding } from './landing.ts';
import { ICONS, shell, toc } from './layout.ts';
import { clearListings, encodePath, extractHtmlAnchorHrefs, isExternalUrl, relUrl, resolveHref, rewriteLinks, rewriteMarkdown, type LinkContext, type PageRef } from './links.ts';
import { attr, createMarkdown, escapeHtml, parsePage, sections, withoutTitle, type Heading, type ParsedPage } from './markdown.ts';
import { tokensCss } from './tokens.ts';

export interface Generated { inputs: Record<string, string>; sources: string[] }
export class SiteError extends Error {
  readonly problems: string[];
  constructor(problems: string[]) {
    super(`the docs site has ${problems.length} problem${problems.length === 1 ? '' : 's'}:\n  ${problems.join('\n  ')}`);
    this.problems = problems;
  }
}

interface Page extends PageRef { group: string; label: string; parsed: ParsedPage; markdown: string }

const read = (src: string) => readFileSync(resolve(REPO_DIR, src), 'utf8').replace(/\r\n/g, '\n');
const writeFile = (path: string, data: string | Buffer) => { mkdirSync(dirname(path), { recursive: true }); writeFileSync(path, data); };

function expectedSources(): string[] {
  const docs = readdirSync(resolve(REPO_DIR, 'docs')).filter((f) => f.endsWith('.md')).map((f) => `docs/${f}`);
  const examples = readdirSync(resolve(REPO_DIR, 'examples'), { withFileTypes: true })
    .filter((d) => d.isDirectory() && readdirSync(resolve(REPO_DIR, 'examples', d.name)).includes('README.md'))
    .map((d) => `examples/${d.name}/README.md`);
  return [...docs, ...examples];
}

function eachLinkHref(tokens: Token[], cb: (href: string, where: string) => void): void {
  for (const tok of tokens) {
    const where = tok.map ? `:${tok.map[0] + 1}` : '';
    if (tok.type === 'html_block') for (const href of extractHtmlAnchorHrefs(tok.content)) cb(href, where);
    if (tok.type !== 'inline' || !tok.children) continue;
    for (const child of tok.children) {
      if (child.type === 'link_open') cb(attr(child, 'href'), where);
      else if (child.type === 'html_inline' && !child.meta?.generated) {
        for (const href of extractHtmlAnchorHrefs(child.content)) cb(href, where);
      }
    }
  }
}

export async function generate({ write }: { write: boolean }): Promise<Generated> {
  const md = await createMarkdown(), problems: string[] = [];
  clearListings();

  const navEntries = NAV.flatMap((g) => g.pages.map((p) => ({ group: g.title, label: p.label, src: p.src })));
  const validNav: typeof navEntries = [], seenNav = new Set<string>(), seenSlugs = new Set([slugFor(LANDING_SRC)]), seenKeys = new Set(['index']);
  let badNavSlug = false;
  for (const entry of navEntries) {
    const { src } = entry;
    if (src === LANDING_SRC) { problems.push(`${src} is already the landing page and cannot be listed in site navigation (site/scripts/config.ts, NAV)`); continue; }
    if (seenNav.has(src)) { problems.push(`${src} is listed more than once in site navigation (site/scripts/config.ts, NAV)`); continue; }
    seenNav.add(src);
    let slug: string;
    try { slug = slugFor(src); } catch (e) { problems.push(`${src}: ${(e as Error).message}`); badNavSlug = true; continue; }
    const key = slug === '' ? 'index' : slug.replace(/\/$/, '');
    if (seenSlugs.has(slug) || seenKeys.has(key)) problems.push(`${src} collides on site output "${slug || 'index'}" with another page`);
    seenSlugs.add(slug); seenKeys.add(key); validNav.push(entry);
  }
  for (const src of expectedSources()) if (!seenNav.has(src)) problems.push(`${src} is not in the site navigation (site/scripts/config.ts, NAV)`);

  const pages = new Map<string, Page>();
  const parse = (src: string, group: string, label: string) => {
    let markdown: string;
    try { markdown = read(src); } catch { problems.push(`${src}: listed in the navigation but missing`); return; }
    try {
      const parsed = parsePage(md, markdown);
      pages.set(src, { src, slug: slugFor(src), anchors: new Set(parsed.headings.map((h) => h.id)), group, label, parsed, markdown });
    } catch (e) { problems.push(`${src}: ${(e as Error).message}`); }
  };
  parse(LANDING_SRC, '', 'Home');
  for (const e of validNav) parse(e.src, e.group, e.label);
  const landing = pages.get(LANDING_SRC);
  if (!landing || badNavSlug) throw new SiteError(problems);

  landing.anchors = renderLanding(md, landing.parsed, '').anchors;
  const media = new Map<string, string>();
  for (const page of pages.values()) rewriteLinks(page.parsed.tokens, { src: page.src, slug: page.slug, pages, media, errors: problems });

  const outputs: [string, string | Buffer][] = [], inputs: Record<string, string> = {};
  const html = (slug: string, content: string) => {
    const file = resolve(GEN_DIR, slug, 'index.html');
    outputs.push([file, content]);
    inputs[slug === '' ? 'index' : slug.replace(/\/$/, '')] = file;
  };

  const lp = renderLanding(md, landing.parsed, '');
  html('', shell({ slug: '', title: 'FOLO', description: lp.description, main: lp.main, kind: 'landing' }));

  const order = [...new Set(NAV.flatMap((g) => g.pages.map((p) => pages.get(p.src))).filter((p): p is Page => !!p && p !== landing))];
  order.forEach((page, i) => {
    html(page.slug, shell({ slug: page.slug, title: page.parsed.title, description: page.parsed.description, main: docMain(md, page, order[i - 1], order[i + 1]), kind: 'doc' }));
  });

  const all = [landing, ...order];
  outputs.push([resolve(GEN_DIR, 'public', 'search.json'), JSON.stringify({
    pages: all.map((p) => ({ t: p.parsed.title, l: p.label, u: p.slug, g: p.group })),
    sections: all.flatMap((p, i) => (p === landing ? lp.sections : sections(withoutTitle(p.parsed.tokens), p.parsed.title)).map((s) => [i, s.title, s.id, s.text])),
  })]);

  for (const p of all) outputs.push([resolve(GEN_DIR, 'public', 'md', p.src), rewriteMarkdown(p.markdown, p.parsed.tokens, p.src, `md/${p.src}`, pages, media)]);
  outputs.push([resolve(GEN_DIR, 'public', 'llms.txt'), llmsTxt(md, pages, media, problems)]);
  checkDocsIndex(pages, order, problems);
  outputs.push([resolve(GEN_DIR, 'public', 'llms-full.txt'), all.map((p) =>
    `<!-- source: ${p.src} (${BLOB_URL}/${p.src}) -->\n\n${rewriteMarkdown(p.markdown, p.parsed.tokens, p.src, 'llms-full.txt', pages, media).trim()}\n`).join('\n---\n\n')]);

  for (const [repoPath, out] of media) outputs.push([resolve(GEN_DIR, 'public', out), readFileSync(resolve(REPO_DIR, repoPath))]);
  outputs.push(
    [resolve(GEN_DIR, 'public', 'favicon.svg'), read('design/logo-icon.svg')],
    [resolve(GEN_DIR, 'tokens.css'), tokensCss(GEN_DIR)],
    [resolve(GEN_DIR, 'entry.ts'), "// Generated by site/scripts/generate.ts.\nimport './tokens.css';\nimport '../src/main.ts';\n"],
  );

  if (problems.length) throw new SiteError(problems);
  if (write) { rmSync(GEN_DIR, { recursive: true, force: true }); for (const [path, data] of outputs) writeFile(path, data); }
  return { inputs, sources: [LANDING_SRC, LLMS_SRC, 'design/tokens.json', ...navEntries.map((e) => e.src)] };
}

function docMain(m: MarkdownIt, page: Page, prev?: Page, next?: Page): string {
  const tokens = page.parsed.tokens, h1 = tokens.findIndex((t) => t.type === 'heading_open' && t.tag === 'h1');
  const titleHtml = m.renderer.renderInline(tokens[h1 + 1].children ?? [], m.options, {});
  const body = m.renderer.render(withoutTitle(tokens), m.options, {}), tocItems = toc(page.parsed.headings);
  const pager = (p: Page | undefined, dir: 'prev' | 'next') => p
    ? `<a class="pager-${dir}" href="${relUrl(page.slug, p.slug)}" rel="${dir}"><span class="pager-dir">${dir === 'prev' ? `${ICONS.arrowLeft} Previous` : `Next ${ICONS.arrowRight}`}</span><span class="pager-label">${escapeHtml(p.label)}</span></a>`
    : '<span></span>';
  return `<div class="doc-layout${tocItems ? '' : ' no-toc'}">
<article class="doc">
  <header class="doc-head">
    <p class="eyebrow">${escapeHtml(page.group)}</p>
    <h1 id="${page.parsed.headings[0]?.id ?? ''}">${titleHtml}</h1>
  </header>
  ${tocItems ? `<details class="toc-inline"><summary>On this page</summary><ul>${tocItems}</ul></details>` : ''}
  <div class="prose">
${body}
  </div>
  <footer class="doc-foot">
    <nav class="pager" aria-label="Previous and next page">${pager(prev, 'prev')}${pager(next, 'next')}</nav>
    <div class="doc-source">
      <a href="${BLOB_URL}/${encodePath(page.src)}">View <span class="mono">${escapeHtml(page.src)}</span> on GitHub ${ICONS.external}</a>
      <a class="doc-raw" href="${relUrl(page.slug, `md/${encodePath(page.src)}`)}" type="text/markdown">${ICONS.fileText} View raw Markdown</a>
    </div>
  </footer>
</article>
${tocItems ? `<aside class="toc" aria-labelledby="toc-h"><h2 class="toc-title" id="toc-h">On this page</h2><ul>${tocItems}</ul></aside>` : ''}
</div>`;
}

function checkDocsIndex(pages: Map<string, Page>, order: Page[], problems: string[]): void {
  const docsIndex = pages.get('docs/README.md');
  if (!docsIndex) return;
  const linked = new Set<string>();
  eachLinkHref(docsIndex.parsed.tokens, (href) => { const t = href.split('#')[0].split('?')[0]; if (t) linked.add(t); });
  for (const page of order) {
    if (page.src !== 'docs/README.md' && !linked.has(relUrl(docsIndex.slug, page.slug))) {
      problems.push(`${page.src} is orphaned: not linked from docs/README.md`);
    }
  }
}

function llmsTxt(md: MarkdownIt, pages: Map<string, Page>, media: Map<string, string>, problems: string[]): string {
  let text: string;
  try { text = read(LLMS_SRC); } catch { problems.push(`${LLMS_SRC}: missing file`); return ''; }
  const env: { headings?: Heading[] } = {}, tokens = md.parse(text, env);
  const llmsPages = new Map<string, PageRef>([[LLMS_SRC, { src: LLMS_SRC, slug: '', anchors: new Set((env.headings ?? []).map((h) => h.id)) }]]);
  for (const [src, p] of pages) llmsPages.set(src, { src, slug: p.slug, anchors: new Set(p.parsed.headings.map((h) => h.id)) });
  const ctx: LinkContext = { src: LLMS_SRC, slug: '', pages: llmsPages, media, errors: problems }, linkedPages = new Set<string>();

  eachLinkHref(tokens, (href, where) => {
    if (!href || isExternalUrl(href)) return;
    const rawPath = href.split('#')[0].split('?')[0];
    if (rawPath && !rawPath.startsWith('/')) {
      try {
        const decoded = decodeURIComponent(rawPath), norm = posix.normalize(decoded).replace(/\/$/, '');
        if (!norm.startsWith('..') && pages.has(norm)) {
          linkedPages.add(norm);
          if (decoded.endsWith('/')) { problems.push(`${LLMS_SRC}${where}: broken link "${href}": ${norm} is a file, not a directory`); return; }
        }
      } catch {}
    }
    resolveHref(href, ctx, where);
  });
  for (const src of pages.keys()) if (!linkedPages.has(src)) problems.push(`${src} is orphaned: not linked from ${LLMS_SRC}`);
  return rewriteMarkdown(text, tokens, LLMS_SRC, LLMS_SRC, pages, media);
}
