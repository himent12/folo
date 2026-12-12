// Markdown -> HTML: markdown-it with GitHub-compatible heading ids, Shiki highlighting, copy buttons, tables, tasks.
import markdownIt, { type MarkdownIt, type Token } from 'markdown-it';
import GithubSlugger from 'github-slugger';
import { createCssVariablesTheme, createHighlighter, type Highlighter } from 'shiki';

export interface Heading { level: number; text: string; id: string }
export interface ParsedPage { tokens: Token[]; headings: Heading[]; title: string; description: string }
export interface Section { id: string; title: string; text: string }

const LANGS = ['shellscript', 'powershell', 'json', 'jsonc', 'javascript', 'typescript', 'rust', 'python', 'toml', 'yaml', 'wgsl', 'http', 'diff', 'html', 'css', 'markdown'];
const PLAIN_LANGS = new Set(['text', 'txt', 'plain', 'plaintext']), THEME = 'folo';
const TASKS: Record<string, [string, string]> = { x: ['done', 'Done'], '~': ['doing', 'In progress'], ' ': ['todo', 'To do'] };
const COPY_BTN = '<button class="copy" type="button" aria-label="Copy code">' +
  '<svg class="i-copy" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect x="5.25" y="5.25" width="8" height="8" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.75 3.5V3.25a1.5 1.5 0 0 0-1.5-1.5h-5a1.5 1.5 0 0 0-1.5 1.5v5a1.5 1.5 0 0 0 1.5 1.5h.25" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>' +
  '<svg class="i-check" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m3.5 8.5 3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
  '<span class="copy-label">Copy</span></button>';

let highlighter: Promise<Highlighter> | undefined;
const getHighlighter = () => (highlighter ??= createHighlighter({ themes: [createCssVariablesTheme({ name: THEME, variablePrefix: '--shiki-', fontStyle: true })], langs: LANGS }));

export const escapeHtml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
export const attr = (tok: Token, name: string) => String(tok.attrGet(name) ?? '');
export const copyButton = () => COPY_BTN;
export const inlineText = (tok: Token): string =>
  !tok.children ? tok.content : tok.children.map((c) => (c.type === 'text' || c.type === 'code_inline' ? c.content : c.type === 'softbreak' || c.type === 'hardbreak' ? ' ' : '')).join('');
const genHtml = (Ctor: new (t: string, tag: string, n: 0) => Token, content: string) => { const t = new Ctor('html_inline', '', 0); t.meta = { generated: true }; t.content = content; return t; };
const codeBox = (pre: string, label = '') => `<div class="code"${label ? ` data-lang="${label}"` : ''}><div class="code-tools">${COPY_BTN}${label ? `<span class="code-lang">${label}</span>` : ''}</div>${pre}</div>\n`;

export async function createMarkdown(): Promise<MarkdownIt> {
  const hl = await getHighlighter(), loadedLangs = new Set(hl.getLoadedLanguages());
  const md = new markdownIt({ html: true, linkify: true });
  md.linkify.set({ fuzzyLink: false, fuzzyEmail: false });

  md.core.ruler.push('folo_headings', (state) => {
    const slugger = new GithubSlugger(), headings: Heading[] = [], tokens = state.tokens;
    for (let i = 0; i < tokens.length; i++) {
      const open = tokens[i];
      if (open.type !== 'heading_open') continue;
      const inline = tokens[i + 1], text = inlineText(inline).trim(), id = slugger.slug(text), level = Number(open.tag.slice(1));
      open.attrSet('id', id);
      headings.push({ level, text, id });
      if (level >= 2 && inline.children) inline.children.push(genHtml(state.Token, `<a class="h-anchor" href="#${id}" aria-label="Link to ${escapeHtml(text)}">#</a>`));
    }
    state.env.headings = headings;
  });

  md.core.ruler.push('folo_tasks', (state) => {
    const tokens = state.tokens;
    for (let i = 2; i < tokens.length; i++) {
      const inline = tokens[i];
      if (inline.type !== 'inline' || tokens[i - 1].type !== 'paragraph_open' || tokens[i - 2].type !== 'list_item_open') continue;
      const first = inline.children?.[0], m = first?.type === 'text' ? /^\[([ x~])\]\s+/.exec(first.content) : null;
      if (!first || !m) continue;
      const [cls, label] = TASKS[m[1]];
      first.content = first.content.slice(m[0].length);
      inline.children!.unshift(genHtml(state.Token, `<span class="task task-${cls}" role="img" aria-label="${label}" title="${label}"></span>`));
      tokens[i - 2].attrJoin('class', 'task-item');
    }
  });

  const plainPre = (code: string) => `<pre class="shiki plain"><code>${escapeHtml(code)}</code></pre>`;
  md.renderer.rules.fence = (tokens, idx) => {
    const tok = tokens[idx], lang = tok.info.trim().split(/\s+/)[0]?.toLowerCase() ?? '', code = tok.content.replace(/\n$/, '');
    const isCode = lang && !PLAIN_LANGS.has(lang);
    return codeBox(isCode && loadedLangs.has(lang) ? hl.codeToHtml(code, { lang, theme: THEME }) : plainPre(code), isCode ? escapeHtml(lang) : '');
  };
  md.renderer.rules.code_block = (tokens, idx) => codeBox(plainPre(tokens[idx].content.replace(/\n$/, '')));
  md.renderer.rules.table_open = () => '<div class="table-frame"><div class="table-wrap"><table>\n';
  md.renderer.rules.table_close = () => '</table></div></div>\n';

  const image = md.renderer.rules.image!, linkOpen = md.renderer.rules.link_open ?? ((t, i, o, _e, s) => s.renderToken(t, i, o));
  md.renderer.rules.image = (t, i, o, e, s) => { t[i].attrSet('loading', 'lazy'); t[i].attrSet('decoding', 'async'); return image(t, i, o, e, s); };
  md.renderer.rules.link_open = (t, i, o, e, s) => { if (/^https?:\/\//.test(attr(t[i], 'href'))) t[i].attrJoin('class', 'ext'); return linkOpen(t, i, o, e, s); };
  return md;
}

export function parsePage(md: MarkdownIt, text: string): ParsedPage {
  const env: { headings?: Heading[] } = {}, tokens = md.parse(text, env), headings = env.headings ?? [], h1 = headings.find((h) => h.level === 1);
  if (!h1) throw new Error('no H1 title');
  let description = '';
  for (let i = tokens.findIndex((t) => t.type === 'heading_open' && t.tag === 'h1') + 3; i < tokens.length && tokens[i].type !== 'heading_open'; i++) {
    if (tokens[i].type === 'paragraph_open' && tokens[i].level === 0) { description = inlineText(tokens[i + 1]).replace(/\s+/g, ' ').trim(); break; }
  }
  return { tokens, headings, title: h1.text, description };
}

export function withoutTitle(tokens: Token[]): Token[] {
  const i = tokens.findIndex((t) => t.type === 'heading_open' && t.tag === 'h1');
  return i < 0 ? tokens : [...tokens.slice(0, i), ...tokens.slice(i + 3)];
}

export function sections(tokens: Token[], title: string): Section[] {
  const out: Section[] = [{ id: '', title, text: '' }];
  let cur = out[0];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.type === 'heading_open') {
      const text = inlineText(tokens[i + 1]).trim();
      if (t.tag === 'h2' || t.tag === 'h3') out.push((cur = { id: attr(t, 'id'), title: text, text: '' }));
      else if (t.tag !== 'h1') cur.text += ` ${text}.`;
      i += 2;
    } else if (t.type === 'inline') cur.text += ` ${inlineText(t)}`;
    else if (t.type === 'fence' || t.type === 'code_block') cur.text += ` ${t.content}`;
  }
  for (const s of out) s.text = s.text.replace(/\s+/g, ' ').trim();
  return out.filter((s) => s.id === '' || s.text || s.title);
}
