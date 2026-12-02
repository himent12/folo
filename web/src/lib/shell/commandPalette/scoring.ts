// Query matching, cached keystroke scoring, highlight slicing, and O(N) grouping for the command palette.
import type { RunStatus } from '$lib/api/types';
import type { IconType } from '$lib/ui/types';

export interface Item {
  id: string;
  group: string;
  label: string;
  hint?: string | (string | { ident: string })[];
  describes?: boolean;
  keys?: string;
  icon: IconType;
  match?: string[];
  entityId?: string;
  scoped?: boolean;
  origin?: string;
  status?: RunStatus;
  run: () => void;
}
export interface PaletteGroup { group: string; items: { item: Item; n: number }[] }
export interface WordToken { at: number; w: string }
export interface PreparedText { lower: string; words: WordToken[] }
export interface PreparedQuery { readonly norm: string; readonly idNorm: string; readonly words: readonly string[]; readonly hasSpace: boolean }
export interface Rankable { group: string; label: string; match?: string[]; scoped?: boolean; entityId?: string }

interface PreparedItem {
  label: string; group: string; entityId: string | undefined; match: readonly string[] | undefined;
  labelText: PreparedText; groupLabelText: PreparedText; matchTexts: PreparedText[]; entityIdLower: string | undefined;
}

const WORD_RE = /[^\s\-_/.()]+/g;
const itemCache = new WeakMap<Rankable, PreparedItem>();
let lastQueryRaw: string | undefined, lastQueryPrepared: PreparedQuery | undefined;

/** Normalizes a query once per keystroke using a single-entry cache. */
export function prepareQuery(query: string): PreparedQuery {
  if (query === lastQueryRaw && lastQueryPrepared) return lastQueryPrepared;
  const idNorm = query.trim().toLowerCase(), norm = idNorm ? idNorm.replace(/\s+/g, ' ') : '', hasSpace = norm.includes(' ');
  return ((lastQueryRaw = query), (lastQueryPrepared = { norm, idNorm, words: norm ? (hasSpace ? norm.split(' ') : [norm]) : [], hasSpace }));
}

/** Lowercases and tokenizes `text` into word spans between whitespace and name separators. */
export function prepareText(text: string): PreparedText {
  const lower = text.toLowerCase(), words: WordToken[] = [];
  WORD_RE.lastIndex = 0;
  for (let m: RegExpExecArray | null; (m = WORD_RE.exec(lower)) !== null; ) words.push({ at: m.index, w: m[0] });
  return { lower, words };
}

const sameMatch = (a?: readonly string[], b?: readonly string[]) =>
  a === b || (!!a && !!b && a.length === b.length && a.every((v, i) => v === b[i]));

function prepareItem(item: Rankable): PreparedItem {
  const cached = itemCache.get(item);
  if (cached && cached.label === item.label && cached.group === item.group && cached.entityId === item.entityId && sameMatch(cached.match, item.match)) return cached;
  const prepared: PreparedItem = {
    label: item.label, group: item.group, entityId: item.entityId, match: item.match ? [...item.match] : undefined,
    labelText: prepareText(item.label), groupLabelText: prepareText(`${item.group} ${item.label}`),
    matchTexts: item.match ? item.match.map(prepareText) : [], entityIdLower: item.entityId?.toLowerCase(),
  };
  itemCache.set(item, prepared);
  return prepared;
}

const wordStartAt = (t: string, q: string, tw: readonly WordToken[]) => {
  for (let i = 0; i < tw.length; i++) if (t.startsWith(q, tw[i]!.at)) return tw[i]!.at;
  return -1;
};

function matchWords(words: readonly string[], tw: readonly WordToken[], spans?: [number, number][]): boolean {
  let j = 0;
  for (let wi = 0; wi < words.length; wi++) {
    const w = words[wi]!;
    while (j < tw.length && !tw[j]!.w.startsWith(w)) j++;
    if (j === tw.length) return false;
    spans?.push([tw[j]!.at, tw[j]!.at + w.length]);
    j++;
  }
  return true;
}

function matchInitials(q: string, tw: readonly WordToken[], spans?: [number, number][]): boolean {
  let j = 0;
  for (const ch of q) {
    while (j < tw.length && tw[j]!.w[0] !== ch) j++;
    if (j === tw.length) return false;
    spans?.push([tw[j]!.at, tw[j]!.at + 1]);
    j++;
  }
  return true;
}

function scorePrepared(pq: PreparedQuery, pt: PreparedText): number {
  const q = pq.norm;
  if (!q) return 0;
  const t = pt.lower, extra = (t.length - q.length) * 0.1, tw = pt.words;
  if (t === q) return 2000;
  const atWord = wordStartAt(t, q, tw);
  if (atWord === 0) return 1600 - extra;
  if (atWord > 0) return 1400 - atWord * 2 - extra;
  if (pq.words.length > 1 && matchWords(pq.words, tw)) return 1100 - extra;
  const mid = t.indexOf(q);
  if (mid >= 0) return 800 - mid * 2 - extra;
  if (!pq.hasSpace && q.length >= 2 && q.length <= tw.length && matchInitials(q, tw)) return 500 - extra;
  return -1;
}

function matchSpans(pq: PreparedQuery, pt: PreparedText): [number, number][] {
  const q = pq.norm;
  if (!q) return [];
  const t = pt.lower, tw = pt.words;
  if (t === q) return [[0, q.length]];
  const atWord = wordStartAt(t, q, tw);
  if (atWord >= 0) return [[atWord, atWord + q.length]];
  if (pq.words.length > 1) {
    const spans: [number, number][] = [];
    if (matchWords(pq.words, tw, spans)) return spans;
  }
  const mid = t.indexOf(q);
  if (mid >= 0) return [[mid, mid + q.length]];
  if (!pq.hasSpace && q.length >= 2 && q.length <= tw.length) {
    const spans: [number, number][] = [];
    if (matchInitials(q, tw, spans)) return spans;
  }
  return [];
}

/** Scores how well `query` matches `text` (higher is better), or -1 for no match. */
export const fuzzy = (query: string, text: string) => scorePrepared(prepareQuery(query), prepareText(text));

function sliceHighlight(text: string, spans: [number, number][]): { s: string; m: boolean }[] {
  if (!spans.length) return [{ s: text, m: false }];
  const out: { s: string; m: boolean }[] = [];
  let pos = 0;
  for (const [a, b] of spans) {
    const start = Math.max(pos, Math.min(a, text.length)), end = Math.min(b, text.length);
    if (end <= start) continue;
    if (start > pos) out.push({ s: text.slice(pos, start), m: false });
    const seg = text.slice(start, end), prev = out.at(-1);
    if (prev?.m) prev.s += seg; else out.push({ s: seg, m: true });
    pos = end;
  }
  if (pos < text.length) out.push({ s: text.slice(pos), m: false });
  return out;
}

const highlightPrepared = (query: string, text: string, pt: () => PreparedText) =>
  !text ? [] : prepareQuery(query).norm ? sliceHighlight(text, matchSpans(prepareQuery(query), pt())) : [{ s: text, m: false }];

/** Splits `text` into plain/matched highlight segments for `query`. */
export const highlight = (query: string, text: string) => highlightPrepared(query, text, () => prepareText(text));
/** Highlights a rankable item's label using its cached `PreparedText`. */
export const highlightItem = (query: string, item: Rankable) => highlightPrepared(query, item.label, () => prepareItem(item).labelText);

const idScorePrepared = (idNorm: string, idLower: string) =>
  idNorm === idLower ? 2100 : idNorm.length >= 4 && (idLower.startsWith(idNorm) || idLower.endsWith(idNorm)) ? 1500 : -1;

/** Scores how well `query` matches entity id `id` (exact, or >=4-char prefix/suffix), else -1. */
export const idScore = (query: string, id: string) => idScorePrepared(prepareQuery(query).idNorm, id.toLowerCase());

/** Orders palette items for `query` (unscoped items when empty; scored matches best-first up to `limit` otherwise). */
export function rank<T extends Rankable>(items: T[], query: string, limit = 40): T[] {
  const pq = prepareQuery(query);
  if (!pq.norm) return items.filter((i) => !i.scoped);
  const scored: { i: T; s: number }[] = [];
  for (const item of items) {
    const p = prepareItem(item);
    let best = scorePrepared(pq, p.labelText);
    const grp = scorePrepared(pq, p.groupLabelText);
    if (grp >= 0 && grp - 20 > best) best = grp - 20;
    const penalty = item.scoped ? 10 : 0;
    for (const mt of p.matchTexts) { const ms = scorePrepared(pq, mt); if (ms >= 0 && ms - penalty > best) best = ms - penalty; }
    if (p.entityIdLower !== undefined) best = Math.max(best, idScorePrepared(pq.idNorm, p.entityIdLower));
    if (best >= 0) scored.push({ i: item, s: best });
  }
  return scored.sort((a, b) => b.s - a.s).slice(0, limit).map((x) => x.i);
}

/** Groups ranked results in O(N), ordering groups by their best non-descriptive item and assigning sequential visual indices. */
export function groupResults(all: readonly Item[]): PaletteGroup[] {
  const byGroup = new Map<string, PaletteGroup>(), out: PaletteGroup[] = [];
  const ensure = (name: string) => byGroup.get(name) ?? (out.push({ group: name, items: [] }), byGroup.set(name, out.at(-1)!), out.at(-1)!);
  for (const item of all) if (!item.describes) ensure(item.group);
  for (const item of all) if (item.describes) ensure(item.group);
  for (let i = 0; i < all.length; i++) byGroup.get(all[i]!.group)!.items.push({ item: all[i]!, n: i });
  let n = 0;
  for (const g of out) for (const entry of g.items) entry.n = n++;
  return out;
}
