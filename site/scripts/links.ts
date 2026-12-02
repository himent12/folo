// Link/image resolution, checking, and Markdown/HTML rewriting for the docs site.
import { readdirSync, statSync } from 'node:fs';
import { posix, resolve } from 'node:path';
import type { Token } from 'markdown-it';
import { BLOB_URL, REPO_DIR, TREE_URL } from './config.ts';
import { attr } from './markdown.ts';
import { imageSize } from './media.ts';

export interface PageRef { src: string; slug: string; anchors: Set<string> }
export interface LinkContext { src: string; slug: string; pages: Map<string, PageRef>; media: Map<string, string>; errors: string[] }

export const isExternalUrl = (u: string) => /^[a-z][a-z0-9+.-]*:/i.test(u) || u.startsWith('//');
export const encodePath = (path: string) => path.split('/').map(encodeURIComponent).join('/');
const encodeRelPath = (rel: string) => rel.split('/').map((s) => (s === '.' || s === '..' ? s : encodeURIComponent(s))).join('/');
const relFrom = (src: string, repoPath: string) => posix.relative(posix.dirname(src), repoPath) || posix.basename(repoPath);
const lineOf = (tok: Token | undefined) => (tok?.map ? `:${tok.map[0] + 1}` : '');
const decode = (s: string) => { try { return decodeURIComponent(s); } catch { return null; } };

export function relUrl(from: string, to: string): string {
  const isDir = to === '' || to.endsWith('/');
  let rel = posix.relative(`/${from}`.replace(/\/$/, '') || '/', `/${to}`.replace(/\/$/, '') || '/');
  return isDir ? (rel ? `${rel}/` : './') : rel;
}

const listings = new Map<string, Set<string>>();
export const clearListings = () => { listings.clear(); };

export function repoPathKind(path: string): 'file' | 'dir' | null {
  if (path === '' || path === '.') return 'dir';
  let dir = REPO_DIR;
  for (const part of path.split('/')) {
    let names = listings.get(dir);
    if (!names) {
      try { names = new Set(readdirSync(dir)); } catch { return null; }
      listings.set(dir, names);
    }
    if (!names.has(part)) return null;
    dir = resolve(dir, part);
  }
  try { return statSync(dir).isDirectory() ? 'dir' : 'file'; } catch { return null; }
}

function splitRef(ref: string): { path: string; query: string; hash: string } {
  const hashAt = ref.indexOf('#'), hash = hashAt < 0 ? '' : ref.slice(hashAt + 1);
  const before = hashAt < 0 ? ref : ref.slice(0, hashAt), queryAt = before.indexOf('?');
  return { path: queryAt < 0 ? before : before.slice(0, queryAt), query: queryAt < 0 ? '' : before.slice(queryAt), hash };
}

function resolveRepoPath(src: string, path: string): string | null {
  const decoded = decode(path);
  if (decoded === null) return null;
  const joined = posix.normalize(posix.join(posix.dirname(src), decoded));
  return joined.startsWith('..') || posix.isAbsolute(joined) ? null : joined.replace(/\/$/, '');
}

export function resolveHref(href: string, ctx: LinkContext, where: string): string | null {
  if (isExternalUrl(href)) return href;
  const fail = (why: string) => { ctx.errors.push(`${ctx.src}${where}: broken link "${href}": ${why}`); return null; };
  const { path, query, hash } = splitRef(href);
  const anchor = hash ? decode(hash) : '';
  if (anchor === null) return fail('malformed #fragment');
  const tail = `${query}${hash ? `#${hash}` : ''}`;
  if (path === '') {
    const self = ctx.pages.get(ctx.src);
    if (anchor && self && !self.anchors.has(anchor)) return fail(`no heading #${hash} on this page`);
    return href;
  }
  if (path.startsWith('/')) return fail('absolute paths do not work on GitHub or on the site; use a relative path');
  const repoPath = resolveRepoPath(ctx.src, path);
  if (repoPath === null) return fail('it points outside the repository or is not a valid URL path');
  const page = ctx.pages.get(repoPath);
  if (page) {
    if (anchor && !page.anchors.has(anchor)) return fail(`${repoPath} has no heading #${hash}`);
    const url = page.src === ctx.src ? '' : relUrl(ctx.slug, page.slug);
    return `${url || (tail.startsWith('#') ? '' : './')}${tail}`;
  }
  const kind = repoPathKind(repoPath);
  return kind ? `${kind === 'dir' ? TREE_URL : BLOB_URL}/${encodePath(repoPath)}${tail}` : fail(`${repoPath} does not exist`);
}

function resolveImage(src: string, ctx: LinkContext, where: string): { url: string; repoPath: string } | null {
  if (isExternalUrl(src)) return null;
  const { path, query, hash } = splitRef(src), repoPath = resolveRepoPath(ctx.src, path);
  if (repoPath === null || repoPathKind(repoPath) !== 'file') {
    ctx.errors.push(`${ctx.src}${where}: missing image "${src}"`);
    return null;
  }
  ctx.media.set(repoPath, `media/${repoPath}`);
  return { url: `${relUrl(ctx.slug, `media/${encodePath(repoPath)}`)}${query}${hash ? `#${hash}` : ''}`, repoPath };
}

const HTML_PART = /<!--[\s\S]*?(?:-->|$)|<[a-zA-Z][^\s/>]*(?:\s+[^\s"'>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*\s*\/?>/g;
const HTML_TAG_NAME = /^<[a-zA-Z][^\s/>]*/;
const HTML_ATTR = /(\s+)([^\s"'>\/=]+)(?:(\s*=\s*)(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/y;

function mapHtmlAttrs(tag: string, fn: (lower: string, value: string) => string | null): string {
  const head = HTML_TAG_NAME.exec(tag)![0];
  let out = head, at = head.length;
  for (;;) {
    HTML_ATTR.lastIndex = at;
    const m = HTML_ATTR.exec(tag);
    if (!m) break;
    at = HTML_ATTR.lastIndex;
    const [whole, sp, name, eq, dq, sq, bare] = m;
    if (!eq) { out += whole; continue; }
    const next = fn(name.toLowerCase(), dq ?? sq ?? bare ?? '');
    out += next === null ? whole : `${sp}${name}${eq}${sq !== undefined ? "'" : '"'}${next}${sq !== undefined ? "'" : '"'}`;
  }
  return out + tag.slice(at);
}

export function extractHtmlAnchorHrefs(html: string): string[] {
  const out: string[] = [];
  for (const [tag] of html.matchAll(HTML_PART)) {
    if (tag.startsWith('<!--') || HTML_TAG_NAME.exec(tag)![0].slice(1).toLowerCase() !== 'a') continue;
    mapHtmlAttrs(tag, (lower, value) => { if (lower === 'href') out.push(value); return null; });
  }
  return out;
}

function rewriteHtml(html: string, ctx: LinkContext, where: string): string {
  return html.replace(HTML_PART, (part) => part.startsWith('<!--') ? part : mapHtmlAttrs(part, (lower, value) => {
    if (lower !== 'href' && lower !== 'src' && !(lower === 'srcset' && !/[\s,]/.test(value.trim()))) return null;
    return lower === 'href' ? resolveHref(value, ctx, where) : (resolveImage(value, ctx, where)?.url ?? null);
  }));
}

const THEMED_PICTURE =
  /<picture>\s*<source\s+media="\(prefers-color-scheme:\s*dark\)"\s+srcset="([^"\s]+)"\s*\/?>\s*<img\s+src="([^"]+)"([^>]*?)\s*\/?>\s*<\/picture>/g;
const themedPictures = (html: string) =>
  html.replace(THEMED_PICTURE, (_m, dark: string, light: string, rest: string) => `<img class="theme-light" src="${light}"${rest}><img class="theme-dark" src="${dark}"${rest}>`);

const PAGE_PAT = '((?:docs\\/[A-Z][A-Z0-9_-]*\\.md)|(?:examples\\/[a-z0-9_-]+\\/README\\.md))(#[a-z0-9_-]+)?';
const MENTION = new RegExp(`(?<![\\w/.-])${PAGE_PAT}(?![\\w/-])`, 'g');
const EXACT_MENTION = new RegExp(`^${PAGE_PAT}$`);

type TokenCtor = new (type: string, tag: string, nesting: -1 | 0 | 1) => Token;
function linkTokens(Ctor: TokenCtor, href: string, inner: Token[]): Token[] {
  const open = new Ctor('link_open', 'a', 1);
  open.attrs = [['href', href]];
  return [open, ...inner, new Ctor('link_close', 'a', -1)];
}

export function rewriteLinks(tokens: Token[], ctx: LinkContext): void {
  for (const block of tokens) {
    if (block.type === 'html_block') block.content = rewriteHtml(themedPictures(block.content), ctx, lineOf(block));
    if (block.type !== 'inline' || !block.children) continue;
    const where = lineOf(block), Ctor = block.constructor as TokenCtor, out: Token[] = [];
    let depth = 0;
    for (const t of block.children) {
      if (t.type === 'link_open') {
        depth++;
        const url = resolveHref(attr(t, 'href'), ctx, where);
        if (url !== null) t.attrSet('href', url);
        out.push(t);
        continue;
      }
      if (t.type === 'link_close') depth--;
      if (t.type === 'html_inline' && !t.meta?.generated) t.content = rewriteHtml(t.content, ctx, where);
      if (t.type === 'image') {
        const img = resolveImage(attr(t, 'src'), ctx, where);
        if (img) {
          t.attrSet('src', img.url);
          const size = imageSize(resolve(REPO_DIR, img.repoPath));
          if (size) { t.attrSet('width', String(size.width)); t.attrSet('height', String(size.height)); }
        }
      }
      if (depth === 0 && t.type === 'code_inline') {
        const m = EXACT_MENTION.exec(t.content), page = m && ctx.pages.get(m[1]);
        if (m && page && page.src !== ctx.src) {
          const url = resolveHref(relFrom(ctx.src, m[1]) + (m[2] ?? ''), ctx, where);
          if (url !== null) { out.push(...linkTokens(Ctor, url, [t])); continue; }
        }
      }
      const mentions = depth === 0 && t.type === 'text' ? [...t.content.matchAll(MENTION)] : [];
      if (mentions.length) {
        let last = 0;
        for (const m of mentions) {
          const page = ctx.pages.get(m[1]);
          if (!page || page.src === ctx.src) continue;
          const url = resolveHref(relFrom(ctx.src, m[1]) + (m[2] ?? ''), ctx, where);
          if (url === null) continue;
          const before = new Ctor('text', '', 0), label = new Ctor('text', '', 0);
          before.content = t.content.slice(last, m.index);
          label.content = m[0];
          out.push(before, ...linkTokens(Ctor, url, [label]));
          last = m.index + m[0].length;
        }
        const rest = new Ctor('text', '', 0);
        rest.content = t.content.slice(last);
        out.push(rest);
        continue;
      }
      out.push(t);
    }
    block.children = out;
  }
}

const unescapeMdDest = (s: string) => s.replace(/\\([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g, '$1');

function resolveMdRef(ref: string, src: string, fromFile: string, isImage: boolean, pages: Map<string, PageRef>, media: Map<string, string>): string {
  const clean = unescapeMdDest(ref);
  if (!clean || isExternalUrl(clean)) return ref;
  const { path, query, hash } = splitRef(clean);
  if (path.startsWith('/')) return ref;
  const tail = `${query}${hash ? `#${hash}` : ''}`, fromDir = posix.dirname(fromFile);
  if (path === '') {
    const ownTarget = `md/${src}`;
    if (!isImage && fromFile !== ownTarget && tail && pages.has(src)) {
      return `${encodeRelPath(posix.relative(fromDir, ownTarget) || posix.basename(ownTarget))}${tail}`;
    }
    return ref;
  }
  const repoPath = resolveRepoPath(src, path);
  if (repoPath === null) return ref;
  if (!isImage && pages.has(repoPath)) {
    const target = `md/${repoPath}`;
    if (fromFile === target && tail.startsWith('#')) return tail === clean ? ref : tail;
    const next = `${encodeRelPath(posix.relative(fromDir, target) || posix.basename(target))}${tail}`;
    return next === clean ? ref : next;
  }
  if (isImage || media.has(repoPath)) {
    if (repoPathKind(repoPath) !== 'file') return ref;
    media.set(repoPath, `media/${repoPath}`);
    const next = `${encodeRelPath(posix.relative(fromDir, `media/${repoPath}`))}${tail}`;
    return next === clean ? ref : next;
  }
  const kind = repoPathKind(repoPath);
  return kind ? `${kind === 'dir' ? TREE_URL : BLOB_URL}/${encodePath(repoPath)}${tail}` : ref;
}

const rewriteSrcset = (value: string, src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>) =>
  value.split(',').map((part) => {
    const m = /^(\s*)(\S+)([\s\S]*)$/.exec(part);
    if (!m) return part;
    const next = resolveMdRef(m[2], src, fromFile, true, pages, media);
    return next === m[2] ? part : `${m[1]}${next}${m[3]}`;
  }).join(',');

const rewriteMdHtmlTag = (tag: string, src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>) =>
  mapHtmlAttrs(tag, (lower, value) => {
    if (lower !== 'href' && lower !== 'src' && lower !== 'srcset') return null;
    const next = lower === 'srcset'
      ? rewriteSrcset(value, src, fromFile, pages, media)
      : resolveMdRef(value, src, fromFile, lower !== 'href', pages, media);
    return next === value ? null : next;
  });

const MD_HTML_TAG = /<[a-zA-Z][^\s/>]*(?:\s+[^\s"'>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*\s*\/?>/y;
const MD_REF_DEF =
  /( {0,3}\[[^\]\n]+\]:[ \t]*(?:\n[ \t]*)?)(?:<([^>\n]+)>|([^\s\n]+))([ \t]*(?:\n?[ \t]*(?:"(?:\\.|[^"\n])*"|'(?:\\.|[^'\n])*'|\((?:\\.|[^()\n])*\)))?[ \t]*(?=\n|$))/y;

function skipCodeSpan(s: string, start: number): number {
  let run = 0;
  while (start + run < s.length && s[start + run] === '`') run++;
  for (let i = start + run; i < s.length;) {
    if (s[i] === '\n' && s[i + 1] === '\n') return start + run;
    if (s[i] === '`') {
      let n = 0;
      while (i + n < s.length && s[i + n] === '`') n++;
      if (n === run) return i + n;
      i += n;
    } else i++;
  }
  return start + run;
}

function findLinkLabelEnd(s: string, open: number): number {
  for (let depth = 1, i = open + 1; i < s.length && depth > 0;) {
    const ch = s[i];
    if (ch === '\n' && s[i + 1] === '\n') return -1;
    if (ch === '\\' && i + 1 < s.length) { i += 2; continue; }
    if (ch === '`') { i = skipCodeSpan(s, i); continue; }
    if (ch === '[') depth++;
    else if (ch === ']') { if (--depth === 0) return i; }
    i++;
  }
  return -1;
}

function skipWs(s: string, i: number): number {
  while (i < s.length && (s[i] === ' ' || s[i] === '\t' || s[i] === '\n')) {
    if (s[i] === '\n' && s[i + 1] === '\n') return -1;
    i++;
  }
  return i;
}

function parseInlineDest(s: string, open: number): { destStart: number; destEnd: number; wrapped: boolean; close: number } | null {
  let i = skipWs(s, open + 1);
  if (i < 0 || i >= s.length) return null;
  let destStart: number, destEnd: number, wrapped = false;
  if (s[i] === '<') {
    wrapped = true;
    destStart = ++i;
    while (i < s.length && s[i] !== '>' && s[i] !== '\n') i += s[i] === '\\' && i + 1 < s.length ? 2 : 1;
    if (s[i] !== '>') return null;
    destEnd = i++;
  } else {
    destStart = i;
    for (let parens = 0; i < s.length;) {
      const ch = s[i];
      if (ch === '\\' && i + 1 < s.length) { i += 2; continue; }
      if (ch === ' ' || ch === '\t' || ch === '\n') break;
      if (ch === '(') parens++;
      else if (ch === ')') { if (parens === 0) break; parens--; }
      i++;
    }
    destEnd = i;
    if (destEnd === destStart) return null;
  }
  if ((i = skipWs(s, i)) < 0) return null;
  if (i < s.length && (s[i] === '"' || s[i] === "'" || s[i] === '(')) {
    const endQuote = s[i] === '(' ? ')' : s[i];
    i++;
    while (i < s.length && s[i] !== endQuote) {
      if (s[i] === '\n' && s[i + 1] === '\n') return null;
      i += s[i] === '\\' && i + 1 < s.length ? 2 : 1;
    }
    if (s[i] !== endQuote || (i = skipWs(s, i + 1)) < 0) return null;
  }
  return s[i] === ')' ? { destStart, destEnd, wrapped, close: i } : null;
}

function rewriteProseChunk(s: string, src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>, allowRefDef = true): string {
  let out = '';
  for (let i = 0; i < s.length;) {
    const ch = s[i];
    if (ch === '\\' && i + 1 < s.length) { out += s.slice(i, i + 2); i += 2; continue; }
    if (ch === '`') { const end = skipCodeSpan(s, i); out += s.slice(i, end); i = end; continue; }
    if (allowRefDef && (ch === '[' || ch === ' ') && (i === 0 || s[i - 1] === '\n')) {
      MD_REF_DEF.lastIndex = i;
      const ref = MD_REF_DEF.exec(s);
      if (ref) {
        const raw = ref[2] ?? ref[3], next = resolveMdRef(raw, src, fromFile, false, pages, media);
        const formatted = ref[2] !== undefined || (next !== raw && /[\s()]/.test(next)) ? `<${next}>` : next;
        out += `${ref[1]}${formatted}${ref[4]}`;
        i += ref[0].length;
        continue;
      }
    }
    if (ch === '<') {
      if (s.startsWith('<!--', i)) {
        const end = s.indexOf('-->', i + 4), to = end >= 0 ? end + 3 : s.length;
        out += s.slice(i, to);
        i = to;
        continue;
      }
      MD_HTML_TAG.lastIndex = i;
      const tag = MD_HTML_TAG.exec(s);
      if (tag) { out += rewriteMdHtmlTag(tag[0], src, fromFile, pages, media); i += tag[0].length; continue; }
    }
    if (ch === '[' || (ch === '!' && s[i + 1] === '[')) {
      const isImage = ch === '!', openBracket = isImage ? i + 1 : i, closeBracket = findLinkLabelEnd(s, openBracket);
      const dest = closeBracket >= 0 && s[closeBracket + 1] === '(' ? parseInlineDest(s, closeBracket + 1) : null;
      if (dest) {
        const inner = rewriteProseChunk(s.slice(openBracket + 1, closeBracket), src, fromFile, pages, media, false);
        const rawDest = s.slice(dest.destStart, dest.destEnd), nextDest = resolveMdRef(rawDest, src, fromFile, isImage, pages, media);
        const formatted = !dest.wrapped && nextDest !== rawDest && /[\s()]/.test(nextDest) ? `<${nextDest}>` : nextDest;
        out += `${isImage ? '!' : ''}[${inner}]${s.slice(closeBracket + 1, dest.destStart)}${formatted}${s.slice(dest.destEnd, dest.close + 1)}`;
        i = dest.close + 1;
        continue;
      }
    }
    out += ch;
    i++;
  }
  return out;
}

export function rewriteMarkdown(markdown: string, tokens: Token[], src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>): string {
  const codeLines = new Set<number>();
  for (const t of tokens) {
    if ((t.type === 'fence' || t.type === 'code_block') && t.map) {
      for (let ln = t.map[0]; ln < t.map[1]; ln++) codeLines.add(ln);
    }
  }
  const lines = markdown.split('\n');
  let out = '', chunk: string[] = [];
  const flush = () => { if (chunk.length) { out += rewriteProseChunk(chunk.join(''), src, fromFile, pages, media); chunk = []; } };
  for (let i = 0; i < lines.length; i++) {
    const piece = lines[i] + (i < lines.length - 1 ? '\n' : '');
    if (codeLines.has(i)) { flush(); out += piece; } else chunk.push(piece);
  }
  flush();
  return out;
}
