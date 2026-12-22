// Link/image resolution, checking, and Markdown/HTML rewriting for the docs site.
import { readdirSync, statSync } from 'node:fs';
import { posix, resolve } from 'node:path';
import type { Token } from 'markdown-it';
import { BLOB_URL, REPO_DIR, TREE_URL } from './config.ts';
import { attr, escapeHtml } from './markdown.ts';
import { detectorComparison } from './detectors.ts';
import { imageSize } from './media.ts';

export interface PageRef { src: string; slug: string; anchors: Set<string> }
export interface LinkContext { src: string; slug: string; pages: Map<string, PageRef>; media: Map<string, string>; errors: string[] }

export const isExternalUrl = (u: string) => /^[a-z][a-z0-9+.-]*:/i.test(u) || u.startsWith('//');
export const encodePath = (path: string) => path.split('/').map(encodeURIComponent).join('/');
const relFrom = (src: string, repoPath: string) => posix.relative(posix.dirname(src), repoPath) || posix.basename(repoPath);
const lineOf = (tok: Token | undefined) => (tok?.map ? `:${tok.map[0] + 1}` : '');
const decode = (s: string) => { try { return decodeURIComponent(s); } catch { return null; } };
const ghUrl = (kind: 'file' | 'dir', repoPath: string, tail: string) => `${kind === 'dir' ? TREE_URL : BLOB_URL}/${encodePath(repoPath)}${tail}`;

export function relUrl(from: string, to: string): string {
  const isDir = to === '' || to.endsWith('/');
  const rel = posix.relative(`/${from}`.replace(/\/$/, '') || '/', `/${to}`.replace(/\/$/, '') || '/');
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
      try { listings.set(dir, (names = new Set(readdirSync(dir)))); } catch { return null; }
    }
    if (!names.has(part)) return null;
    dir = resolve(dir, part);
  }
  try { return statSync(dir).isDirectory() ? 'dir' : 'file'; } catch { return null; }
}

function splitRef(ref: string): { path: string; tail: string; hash: string } {
  const hashAt = ref.indexOf('#'), hash = hashAt < 0 ? '' : ref.slice(hashAt + 1);
  const before = hashAt < 0 ? ref : ref.slice(0, hashAt), queryAt = before.indexOf('?');
  const path = queryAt < 0 ? before : before.slice(0, queryAt), query = queryAt < 0 ? '' : before.slice(queryAt);
  return { path, tail: `${query}${hash ? `#${hash}` : ''}`, hash };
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
  const { path, tail, hash } = splitRef(href), anchor = hash ? decode(hash) : '';
  if (anchor === null) return fail('malformed #fragment');
  if (path === '') {
    const self = ctx.pages.get(ctx.src);
    return anchor && self && !self.anchors.has(anchor) ? fail(`no heading #${hash} on this page`) : href;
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
  return kind ? ghUrl(kind, repoPath, tail) : fail(`${repoPath} does not exist`);
}

function resolveImage(src: string, ctx: LinkContext, where: string): { url: string; repoPath: string } | null {
  if (isExternalUrl(src)) return null;
  const { path, tail } = splitRef(src), repoPath = resolveRepoPath(ctx.src, path);
  if (repoPath === null || repoPathKind(repoPath) !== 'file') { ctx.errors.push(`${ctx.src}${where}: missing image "${src}"`); return null; }
  ctx.media.set(repoPath, `media/${repoPath}`);
  return { url: `${relUrl(ctx.slug, `media/${encodePath(repoPath)}`)}${tail}`, repoPath };
}

const TAG_SRC = '<[a-zA-Z][^\\s/>]*(?:\\s+[^\\s"\'>\\/=]+(?:\\s*=\\s*(?:"[^"]*"|\'[^\']*\'|[^\\s"\'=<>`]+))?)*\\s*\\/?>';
const HTML_PART = new RegExp(`<!--[\\s\\S]*?(?:-->|$)|${TAG_SRC}`, 'g');
const MD_HTML_TAG = new RegExp(TAG_SRC, 'y');
const HTML_TAG_NAME = /^<[a-zA-Z][^\s/>]*/;
const HTML_ATTR = /(\s+)([^\s"'>\/=]+)(?:(\s*=\s*)(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/y;

function mapHtmlAttrs(tag: string, fn: (lower: string, value: string) => string | null): string {
  const head = HTML_TAG_NAME.exec(tag)![0];
  let out = head, at = head.length;
  for (let m: RegExpExecArray | null; (HTML_ATTR.lastIndex = at, m = HTML_ATTR.exec(tag)); at = HTML_ATTR.lastIndex) {
    const [whole, sp, name, eq, dq, sq, bare] = m;
    if (!eq) { out += whole; continue; }
    const next = fn(name.toLowerCase(), dq ?? sq ?? bare ?? ''), q = sq !== undefined ? "'" : '"';
    out += next === null ? whole : `${sp}${name}${eq}${q}${next}${q}`;
  }
  return out + tag.slice(at);
}

export function extractHtmlAnchorHrefs(html: string): string[] {
  const out: string[] = [];
  for (const [tag] of html.matchAll(HTML_PART)) {
    if (!tag.startsWith('<!--') && HTML_TAG_NAME.exec(tag)![0].slice(1).toLowerCase() === 'a') {
      mapHtmlAttrs(tag, (lower, value) => { if (lower === 'href') out.push(value); return null; });
    }
  }
  return out;
}

const rewriteHtml = (html: string, ctx: LinkContext, where: string) => html.replace(HTML_PART, (part) => part.startsWith('<!--') ? part : mapHtmlAttrs(part, (lower, value) => {
  if (lower !== 'href' && lower !== 'src' && !(lower === 'srcset' && !/[\s,]/.test(value.trim()))) return null;
  return lower === 'href' ? resolveHref(value, ctx, where) : (resolveImage(value, ctx, where)?.url ?? null);
}));

const THEMED_PICTURE = new RegExp([
  String.raw`<picture>\s*`,
  // README figures may supply both phone sources before the two desktop sources.
  String.raw`(?:<source\s+media="\(prefers-color-scheme:\s*dark\) and \(max-width:\s*639px\)"\s+srcset="([^"\s]+)"\s*\/?>\s*`,
  String.raw`<source\s+media="\(max-width:\s*639px\)"\s+srcset="([^"\s]+)"\s*\/?>\s*)?`,
  String.raw`<source\s+media="\(prefers-color-scheme:\s*dark\)"\s+srcset="([^"\s]+)"\s*\/?>\s*`,
  String.raw`<img\s+src="([^"]+)"([^>]*?)\s*\/?>\s*<\/picture>`,
].join(''), 'g');

function themedPicture(_: string, phoneDark: string | undefined, phoneLight: string | undefined,
                       dark: string, light: string, attrs: string): string {
  const variant = (theme: string, src: string, phone?: string) => {
    const data = /^(?:docs\/)?img\/charts\/models-v2-light\.svg$/.test(src)
      ? ` data-detectors="${escapeHtml(JSON.stringify(detectorComparison()))}"` : '';
    const img = `<img class="theme-${theme}" src="${src}"${attrs}${data}>`;
    return phone ? `<picture><source media="(max-width: 639px)" srcset="${phone}">${img}</picture>` : img;
  };
  return variant('light', light, phoneLight) + variant('dark', dark, phoneDark);
}

const PAGE_PAT = '(docs\\/[A-Z][A-Z0-9_-]*\\.md)(#[a-z0-9_-]+)?';
const MENTION = new RegExp(`(?<![\\w/.-])${PAGE_PAT}(?![\\w/-])`, 'g');
const EXACT_MENTION = new RegExp(`^${PAGE_PAT}$`);

type TokenCtor = new (type: string, tag: string, nesting: -1 | 0 | 1) => Token;
const linkTokens = (Ctor: TokenCtor, href: string, inner: Token[]) => {
  const open = new Ctor('link_open', 'a', 1);
  open.attrs = [['href', href]];
  return [open, ...inner, new Ctor('link_close', 'a', -1)];
};
const textToken = (Ctor: TokenCtor, content: string) => { const t = new Ctor('text', '', 0); t.content = content; return t; };

export function rewriteLinks(tokens: Token[], ctx: LinkContext): void {
  for (const block of tokens) {
    if (block.type === 'html_block') {
      block.content = rewriteHtml(block.content.replace(THEMED_PICTURE, themedPicture), ctx, lineOf(block));
    }
    if (block.type !== 'inline' || !block.children) continue;
    const where = lineOf(block), Ctor = block.constructor as TokenCtor, out: Token[] = [];
    const mentionUrl = (doc: string, hash = '') => {
      const page = ctx.pages.get(doc);
      return page && page.src !== ctx.src ? resolveHref(relFrom(ctx.src, doc) + hash, ctx, where) : null;
    };
    let depth = 0;
    for (const t of block.children) {
      if (t.type === 'link_open') {
        depth++;
        const url = resolveHref(attr(t, 'href'), ctx, where);
        if (url !== null) t.attrSet('href', url);
      } else if (t.type === 'link_close') depth--;
      else if (t.type === 'html_inline' && !t.meta?.generated) t.content = rewriteHtml(t.content, ctx, where);
      else if (t.type === 'image') {
        const img = resolveImage(attr(t, 'src'), ctx, where);
        if (img) {
          t.attrSet('src', img.url);
          const size = imageSize(resolve(REPO_DIR, img.repoPath));
          if (size) { t.attrSet('width', String(size.width)); t.attrSet('height', String(size.height)); }
        }
      } else if (depth === 0 && t.type === 'code_inline') {
        const m = EXACT_MENTION.exec(t.content), url = m && mentionUrl(m[1], m[2]);
        if (url !== null && url) { out.push(...linkTokens(Ctor, url, [t])); continue; }
      } else if (depth === 0 && t.type === 'text') {
        const mentions = [...t.content.matchAll(MENTION)];
        if (mentions.length) {
          let last = 0;
          for (const m of mentions) {
            const url = mentionUrl(m[1], m[2]);
            if (url === null) continue;
            out.push(textToken(Ctor, t.content.slice(last, m.index)), ...linkTokens(Ctor, url, [textToken(Ctor, m[0])]));
            last = m.index + m[0].length;
          }
          out.push(textToken(Ctor, t.content.slice(last)));
          continue;
        }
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
  const { path, tail } = splitRef(clean), fromDir = posix.dirname(fromFile);
  if (path.startsWith('/')) return ref;
  const relEncoded = (target: string) => `${encodePath(posix.relative(fromDir, target) || posix.basename(target))}${tail}`;
  if (path === '') return !isImage && fromFile !== `md/${src}` && tail && pages.has(src) ? relEncoded(`md/${src}`) : ref;
  const repoPath = resolveRepoPath(src, path);
  if (repoPath === null) return ref;
  if (!isImage && pages.has(repoPath)) {
    const target = `md/${repoPath}`;
    const next = fromFile === target && tail.startsWith('#') ? tail : relEncoded(target);
    return next === clean ? ref : next;
  }
  if (isImage || media.has(repoPath)) {
    if (repoPathKind(repoPath) !== 'file') return ref;
    media.set(repoPath, `media/${repoPath}`);
    const next = `${encodePath(posix.relative(fromDir, `media/${repoPath}`))}${tail}`;
    return next === clean ? ref : next;
  }
  const kind = repoPathKind(repoPath);
  return kind ? ghUrl(kind, repoPath, tail) : ref;
}

const rewriteSrcset = (value: string, src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>) =>
  value.split(',').map((part) => {
    const m = /^(\s*)(\S+)([\s\S]*)$/.exec(part), next = m && resolveMdRef(m[2], src, fromFile, true, pages, media);
    return !m || next === m[2] ? part : `${m[1]}${next}${m[3]}`;
  }).join(',');

const rewriteMdHtmlTag = (tag: string, src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>) =>
  mapHtmlAttrs(tag, (lower, value) => {
    if (lower !== 'href' && lower !== 'src' && lower !== 'srcset') return null;
    const next = lower === 'srcset' ? rewriteSrcset(value, src, fromFile, pages, media) : resolveMdRef(value, src, fromFile, lower !== 'href', pages, media);
    return next === value ? null : next;
  });

const MD_REF_DEF = /( {0,3}\[[^\]\n]+\]:[ \t]*(?:\n[ \t]*)?)(?:<([^>\n]+)>|([^\s\n]+))([ \t]*(?:\n?[ \t]*(?:"(?:\\.|[^"\n])*"|'(?:\\.|[^'\n])*'|\((?:\\.|[^()\n])*\)))?[ \t]*(?=\n|$))/y;

function skipCodeSpan(s: string, start: number): number {
  let run = 0;
  while (s[start + run] === '`') run++;
  for (let i = start + run; i < s.length;) {
    if (s[i] === '\n' && s[i + 1] === '\n') break;
    if (s[i] === '`') {
      let n = 0;
      while (s[i + n] === '`') n++;
      if (n === run) return i + n;
      i += n;
    } else i++;
  }
  return start + run;
}

function findLinkLabelEnd(s: string, open: number): number {
  for (let depth = 1, i = open + 1; i < s.length && depth > 0; i++) {
    const ch = s[i];
    if (ch === '\n' && s[i + 1] === '\n') return -1;
    if (ch === '\\' && i + 1 < s.length) i++;
    else if (ch === '`') i = skipCodeSpan(s, i) - 1;
    else if (ch === '[') depth++;
    else if (ch === ']' && --depth === 0) return i;
  }
  return -1;
}

function skipWs(s: string, i: number): number {
  while (s[i] === ' ' || s[i] === '\t' || s[i] === '\n') {
    if (s[i] === '\n' && s[i + 1] === '\n') return -1;
    i++;
  }
  return i;
}

function parseInlineDest(s: string, open: number): { destStart: number; destEnd: number; wrapped: boolean; close: number } | null {
  let i = skipWs(s, open + 1);
  if (i < 0 || i >= s.length) return null;
  let destStart: number, destEnd: number, wrapped = s[i] === '<';
  if (wrapped) {
    destStart = ++i;
    while (i < s.length && s[i] !== '>' && s[i] !== '\n') i += s[i] === '\\' && i + 1 < s.length ? 2 : 1;
    if (s[i] !== '>') return null;
    destEnd = i++;
  } else {
    destStart = i;
    for (let parens = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch === '\\' && i + 1 < s.length) i++;
      else if (ch === ' ' || ch === '\t' || ch === '\n') break;
      else if (ch === '(') parens++;
      else if (ch === ')') { if (parens === 0) break; parens--; }
    }
    if ((destEnd = i) === destStart) return null;
  }
  if ((i = skipWs(s, i)) < 0) return null;
  if (s[i] === '"' || s[i] === "'" || s[i] === '(') {
    const endQuote = s[i] === '(' ? ')' : s[i];
    for (i++; i < s.length && s[i] !== endQuote; i += s[i] === '\\' && i + 1 < s.length ? 2 : 1) {
      if (s[i] === '\n' && s[i + 1] === '\n') return null;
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
        out += `${ref[1]}${ref[2] !== undefined || (next !== raw && /[\s()]/.test(next)) ? `<${next}>` : next}${ref[4]}`;
        i += ref[0].length;
        continue;
      }
    }
    if (ch === '<') {
      if (s.startsWith('<!--', i)) { const end = s.indexOf('-->', i + 4), to = end >= 0 ? end + 3 : s.length; out += s.slice(i, to); i = to; continue; }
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
    out += ch; i++;
  }
  return out;
}

export function rewriteMarkdown(markdown: string, tokens: Token[], src: string, fromFile: string, pages: Map<string, PageRef>, media: Map<string, string>): string {
  const codeLines = new Set<number>();
  for (const t of tokens) if ((t.type === 'fence' || t.type === 'code_block') && t.map) for (let ln = t.map[0]; ln < t.map[1]; ln++) codeLines.add(ln);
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
