// Client-side search over search.json, loaded on first use. Every term must match title, page title/label, or text.
interface Index {
  pages: { t: string; l: string; u: string; g: string }[];
  sections: [page: number, title: string, id: string, text: string][];
}
interface Entry {
  page: Index['pages'][number];
  title: string; id: string; text: string;
  lTitle: string; lPageTitle: string; lPageLabel: string; lText: string;
}
export interface Hit { href: string; path: string; title: string; snippet: string }

let entries: Promise<Entry[]> | undefined, loaded = false;
export const isIndexLoaded = () => loaded;
const norm = (s: string) => s.toLowerCase().replace(/\s+/g, ' ').trim();

export function loadIndex(root: string, reload = false): Promise<Entry[]> {
  return (entries ??= fetch(`${root}search.json`, reload ? { cache: 'reload' } : undefined)
    .then((r) => { if (!r.ok) throw new Error(`search.json: HTTP ${r.status}`); return r.json() as Promise<Index>; })
    .then((ix) => {
      loaded = true;
      return ix.sections.map(([p, title, id, text]) => {
        const page = ix.pages[p];
        return { page, title, id, text, lTitle: norm(title), lPageTitle: norm(page.t), lPageLabel: norm(page.l), lText: text.toLowerCase() };
      });
    })
    .catch((e: unknown) => { loaded = false; entries = undefined; throw e; }));
}

export const escapeHtml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const WORD_CHAR = /[\p{L}\p{N}]/u;
const isWordStart = (hay: string, at: number) => at === 0 || !WORD_CHAR.test(hay[at - 1]);
const isWordEnd = (hay: string, end: number) => end >= hay.length || !WORD_CHAR.test(hay[end]);

/** Match quality: 0 absent, 1 substring, 2 word prefix, 3 whole word. */
function matchQuality(hay: string, needle: string): 0 | 1 | 2 | 3 {
  if (!needle) return 0;
  let best: 0 | 1 | 2 | 3 = 0;
  for (let i = hay.indexOf(needle); i >= 0; i = hay.indexOf(needle, i + 1)) {
    const start = isWordStart(hay, i);
    if (start && isWordEnd(hay, i + needle.length)) return 3;
    if (start && best < 2) best = 2;
    else if (best < 1) best = 1;
  }
  return best;
}

function findBestHit(hay: string, needle: string): number {
  if (!needle) return -1;
  let fallback = -1;
  for (let i = hay.indexOf(needle); i >= 0; i = hay.indexOf(needle, i + 1)) {
    if (isWordStart(hay, i)) return i;
    if (fallback < 0) fallback = i;
  }
  return fallback;
}

function count(hay: string, needle: string, max: number): number {
  let n = 0;
  for (let i = hay.indexOf(needle); i >= 0 && n < max; i = hay.indexOf(needle, i + needle.length)) n++;
  return n;
}

export function highlight(text: string, terms: string[]): string {
  const clean = terms.filter(Boolean);
  if (!clean.length) return escapeHtml(text);
  const re = new RegExp(clean.map(escapeRe).sort((a, b) => b.length - a.length).join('|'), 'gi');
  let out = '', last = 0;
  for (const m of text.matchAll(re)) {
    out += `${escapeHtml(text.slice(last, m.index))}<mark>${escapeHtml(m[0])}</mark>`;
    last = m.index + m[0].length;
  }
  return out + escapeHtml(text.slice(last));
}

function snippet(e: Entry, terms: string[], phrase: string): string {
  let at = terms.length > 1 ? findBestHit(e.lText, phrase) : -1;
  if (at < 0) {
    const hits = terms.map((t) => findBestHit(e.lText, t)).filter((i) => i >= 0);
    at = hits.length ? Math.min(...hits) : 0;
  }
  const start = Math.max(0, at - 50), head = start > 0 ? e.text.slice(start).replace(/^\S*\s/, '') : e.text;
  return `${start > 0 ? '… ' : ''}${highlight(head.slice(0, 200), terms)}${head.length > 200 ? ' …' : ''}`;
}

export function search(all: Entry[], query: string, root: string, limit = 30): Hit[] {
  const phrase = norm(query), terms = [...new Set(phrase.split(' ').filter(Boolean))];
  if (!terms.length) return [];
  const scored: [number, Entry][] = [];
  for (const e of all) {
    let score = 0, ok = true;
    for (const t of terms) {
      const titleQ = matchQuality(e.lTitle, t);
      const pageQ = Math.max(matchQuality(e.lPageTitle, t), matchQuality(e.lPageLabel, t));
      const textCount = count(e.lText, t, 8);
      if (!titleQ && !pageQ && !textCount) { ok = false; break; }
      if (titleQ) score += [0, 6, 12, 18][titleQ];
      if (pageQ) score += [0, 2, 4, 6][pageQ];
      if (textCount) score += textCount + [0, 0, 1.5, 3][matchQuality(e.lText, t)];
    }
    if (!ok) continue;
    if (terms.length > 1) {
      const pt = matchQuality(e.lTitle, phrase), pp = Math.max(matchQuality(e.lPageTitle, phrase), matchQuality(e.lPageLabel, phrase)), px = matchQuality(e.lText, phrase);
      if (pt) score += [0, 12, 20, 28][pt];
      if (pp) score += pp === 3 ? 12 : 8;
      if (px) score += [0, 5, 8, 12][px];
    }
    if (e.lTitle === phrase || (e.id === '' && e.lPageLabel === phrase)) score += 25;
    if (e.id === '') score += 2;
    scored.push([score, e]);
  }
  return scored.sort((a, b) => b[0] - a[0]).slice(0, limit).map(([, e]) => ({
    href: `${root}${e.page.u}${e.id ? `#${e.id}` : ''}`,
    path: e.id ? (e.page.g ? `${e.page.g} › ${e.page.l}` : e.page.l) : e.page.g || e.page.l,
    title: e.id ? e.title : e.page.g ? e.page.l : e.page.t,
    snippet: snippet(e, terms, phrase),
  }));
}
