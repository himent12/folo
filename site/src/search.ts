// Client-side search over search.json, loaded on first use. Every term must match title, page title/label, or text.
interface Index { pages: { t: string; l: string; u: string; g: string }[]; sections: [page: number, title: string, id: string, text: string][] }
interface Entry { page: Index['pages'][number]; title: string; id: string; text: string; lTitle: string; lPageTitle: string; lPageLabel: string; lText: string }
export interface Hit { href: string; path: string; title: string; snippet: string }

let entries: Promise<Entry[]> | undefined, loaded = false;
export const isIndexLoaded = () => loaded;
const norm = (s: string) => s.toLowerCase().replace(/\s+/g, ' ').trim();
export const escapeHtml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const WORD_CHAR = /[\p{L}\p{N}]/u;
const isWordStart = (hay: string, at: number) => at === 0 || !WORD_CHAR.test(hay[at - 1]);
const isWordEnd = (hay: string, end: number) => end >= hay.length || !WORD_CHAR.test(hay[end]);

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

function matchQuality(hay: string, needle: string): 0 | 1 | 2 | 3 {
  if (!needle) return 0;
  let best: 0 | 1 | 2 | 3 = 0;
  for (let i = hay.indexOf(needle); i >= 0; i = hay.indexOf(needle, i + 1)) {
    const start = isWordStart(hay, i);
    if (start && isWordEnd(hay, i + needle.length)) return 3;
    if (start) best = 2; else if (!best) best = 1;
  }
  return best;
}

function findBestHit(hay: string, needle: string): number {
  let fallback = -1;
  for (let i = needle ? hay.indexOf(needle) : -1; i >= 0; i = hay.indexOf(needle, i + 1)) {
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
  const re = new RegExp(clean.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).sort((a, b) => b.length - a.length).join('|'), 'gi');
  let out = '', last = 0;
  for (const m of text.matchAll(re)) { out += `${escapeHtml(text.slice(last, m.index))}<mark>${escapeHtml(m[0])}</mark>`; last = m.index + m[0].length; }
  return out + escapeHtml(text.slice(last));
}

function snippet(e: Entry, terms: string[], phrase: string): string {
  let at = terms.length > 1 ? findBestHit(e.lText, phrase) : -1;
  if (at < 0) { const hits = terms.map((t) => findBestHit(e.lText, t)).filter((i) => i >= 0); at = hits.length ? Math.min(...hits) : 0; }
  const start = Math.max(0, at - 50), head = start > 0 ? e.text.slice(start).replace(/^\S*\s/, '') : e.text;
  return `${start > 0 ? '… ' : ''}${highlight(head.slice(0, 200), terms)}${head.length > 200 ? ' …' : ''}`;
}

export function search(all: Entry[], query: string, root: string, limit = 30): Hit[] {
  const phrase = norm(query), terms = [...new Set(phrase.split(' ').filter(Boolean))];
  if (!terms.length) return [];
  const pageQ = (e: Entry, q: string) => Math.max(matchQuality(e.lPageTitle, q), matchQuality(e.lPageLabel, q));
  const scored: [number, Entry][] = [];
  for (const e of all) {
    let score = 0, ok = true;
    for (const t of terms) {
      const titleQ = matchQuality(e.lTitle, t), pq = pageQ(e, t), textCount = count(e.lText, t, 8);
      if (!titleQ && !pq && !textCount) { ok = false; break; }
      score += [0, 6, 12, 18][titleQ] + [0, 2, 4, 6][pq] + (textCount ? textCount + [0, 0, 1.5, 3][matchQuality(e.lText, t)] : 0);
    }
    if (!ok) continue;
    if (terms.length > 1) {
      const pp = pageQ(e, phrase);
      score += [0, 12, 20, 28][matchQuality(e.lTitle, phrase)] + (pp ? (pp === 3 ? 12 : 8) : 0) + [0, 5, 8, 12][matchQuality(e.lText, phrase)];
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
