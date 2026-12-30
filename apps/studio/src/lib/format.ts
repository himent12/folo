// Number, size, time and duration formatting. Metric values render with tabular numerals at the call site.
import { unitTop } from './charts/domain';

const cache = new Map<number, Intl.NumberFormat>();
const nf = (digits: number) => cache.get(digits) ?? (cache.set(digits, new Intl.NumberFormat('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })), cache.get(digits)!);
const hoursFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 });
const ok = (x: number | null | undefined): x is number => x !== null && x !== undefined && Number.isFinite(x);
const parseDate = (iso: string | null | undefined): Date | null => { if (!iso) return null; const d = new Date(iso); return Number.isNaN(d.getTime()) ? null : d; };
const DATE_STYLES = {
  date: { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false },
  exact: { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false },
  clock: { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false },
  minute: { hour: '2-digit', minute: '2-digit', hour12: false },
} as const satisfies Record<string, Intl.DateTimeFormatOptions>;
const dateFormats = new Map<keyof typeof DATE_STYLES, Intl.DateTimeFormat>(), WINTER = new Date(Date.UTC(2026, 0, 1)), SUMMER = new Date(Date.UTC(2026, 6, 1));
let [winterOffset, summerOffset] = [Number.NaN, Number.NaN];
/** Local en-US date text. `toLocaleString` builds a formatter per call (about 60 µs), so one is kept per style until the system's UTC offsets change (a new time zone). */
function dateText(d: Date, style: keyof typeof DATE_STYLES): string {
  const [w, s] = [WINTER.getTimezoneOffset(), SUMMER.getTimezoneOffset()];
  if (w !== winterOffset || s !== summerOffset) ([winterOffset, summerOffset] = [w, s], dateFormats.clear());
  let f = dateFormats.get(style);
  if (!f) dateFormats.set(style, (f = new Intl.DateTimeFormat('en-US', DATE_STYLES[style])));
  return f.format(d);
}
const trimSig = (x: number) => { const a = Math.abs(x); return String(Number(nf(a >= 100 ? 0 : a >= 10 ? 1 : 2).format(x).replace(/,/g, ''))); };
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
const SIZE_UNITS = { binary: [1024, ['B', 'KiB', 'MiB', 'GiB', 'TiB']], metric: [1000, ['B', 'kB', 'MB', 'GB', 'TB']] } as const;

export const num = (x: number | null | undefined, digits = 0): string => (ok(x) ? nf(digits).format(x) : '—');
export const metric = (x: number | null | undefined): string => num(x, 3);
export const scoreDecimals = (top?: number): number => (top !== undefined && top > 0 ? Math.min(5, Math.max(3, Math.ceil(-Math.log10(top) - 1e-6) + 1)) : 3);
export const axisMetric = (x: number | null | undefined, top?: number): string => num(x, scoreDecimals(top));
export const pct = (x: number | null | undefined, digits = 1): string => (ok(x) ? `${nf(digits).format(x * 100)}%` : '—');
export const ms = (x: number | null | undefined): string => (ok(x) ? `${nf(x < 10 ? 2 : x < 100 ? 1 : 0).format(x)} ms` : '—');
export const date = (iso: string | null | undefined): string => { const d = parseDate(iso); return d ? dateText(d, 'date') : '—'; };
export const clock = (iso: string | null | undefined): string => { const d = parseDate(iso); return d ? dateText(d, 'clock') : '—'; };
/** Exact local time for tooltips (`Nov 11, 2026, 10:00:00`). */
export const exactTime = (iso: string | null | undefined): string | undefined => { const d = parseDate(iso); return d ? dateText(d, 'exact') : undefined; };
export const pow10 = (e: number): string => `10${[...String(e)].map((c) => SUP[c] ?? c).join('')}`;
export const count = (n: number, one: string, many = `${one}${/(s|x|sh|ch)$/.test(one) ? 'es' : 's'}`): string => `${num(n)} ${n === 1 ? one : many}`;
export const conf = (x: number | null | undefined): string => (ok(x) ? num(x, x < 0.1 ? 3 : 2) : '—');
export const atBestF1 = (c: number | null | undefined): string => (ok(c) ? `at conf ${conf(c)} (best F1)` : 'at the best-F1 confidence');
export const pricePerHour = (x: number | null | undefined): string => (ok(x) ? `$${nf(2).format(x)}/h` : '—');
export const hoursText = (h: number | null | undefined): string => (ok(h) ? `${hoursFormat.format(h)} h` : '—');

export function score(x: number | null | undefined): string {
  if (!ok(x) || x === 0 || Math.abs(x) >= 0.0005) return num(x, 3);
  const a = Math.abs(x), d = scoreDecimals(unitTop(a));
  return a >= 0.5 * 10 ** -d ? num(x, d) : `${x < 0 ? '>-' : '<'}${num(10 ** -d, d)}`;
}

export function compact(x: number | null | undefined): string {
  if (!ok(x)) return '—';
  const a = Math.abs(x);
  return a >= 999.5e6 ? `${trimSig(x / 1e9)}B` : a >= 999.5e3 ? `${trimSig(x / 1e6)}M` : a >= 1e4 ? `${trimSig(x / 1e3)}k` : nf(0).format(x);
}

export function bytes(x: number | null | undefined, units: 'binary' | 'metric' = 'binary'): string {
  if (!ok(x)) return '—';
  const [k, names] = SIZE_UNITS[units];
  let i = 0, v = x;
  while (Math.abs(v) >= k - 0.05 && i < names.length - 1) (v /= k, i++);
  return `${nf(i === 0 ? 0 : 1).format(v)} ${names[i]}`;
}

export function sizeParts(x: number | null | undefined, units: 'binary' | 'metric' = 'binary'): [value: string, unit: string] {
  if (!ok(x)) return ['—', ''];
  const [k, [, kb, mb, gb]] = SIZE_UNITS[units];
  return x >= k ** 3 ? [nf(1).format(x / k ** 3), gb] : x >= k ** 2 ? [nf(1).format(x / k ** 2), mb] : x >= k ? [nf(0).format(x / k), kb] : [nf(0).format(x), 'B'];
}

export function duration(s: number | null | undefined): string {
  if (!ok(s)) return '—';
  const t = Math.max(0, Math.round(s)), h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60;
  return h > 0 ? `${h}h ${String(m).padStart(2, '0')}m` : m > 0 ? `${m}m ${String(sec).padStart(2, '0')}s` : `${sec}s`;
}

export function eta(s: number | null | undefined): string {
  if (!ok(s)) return '—';
  const t = Math.max(0, Math.round(s));
  if (t < 120) return duration(t);
  const m = Math.ceil(t / 60);
  return m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
}

export function ago(iso: string | null | undefined, now = Date.now()): string {
  const d = parseDate(iso);
  if (!d) return '—';
  const s = Math.round((now - d.getTime()) / 1000);
  if (s < 45) return 'just now';
  const m = Math.max(1, Math.round(s / 60));
  if (m < 60) return `${m}m ago`;
  const h = Math.round(s / 3600);
  if (h < 24) return `${h}h ago`;
  if (s < 2 * 86400) return 'yesterday';
  const days = Math.round(s / 86400);
  return days < 14 ? `${days}d ago` : date(iso);
}

export function lr(x: number | null | undefined): string {
  if (!ok(x)) return '—';
  if (x === 0) return '0';
  let e = Math.floor(Math.log10(Math.abs(x)));
  if (Math.abs(Number((x / 10 ** e).toFixed(2))) >= 10) e++;
  return `${(x / 10 ** e).toFixed(2)} × ${pow10(e)}`;
}

export function deviceName(label: string): string {
  const cpu = /\s*\(cpu\)$/i.test(label);
  const s = label.trim().replace(/\s*\((?:cpu|vulkan|dx12|metal|gl|cuda|webgpu)\)$/i, '').replace(/^(?:NVIDIA GeForce|NVIDIA|AMD Radeon|AMD|Intel\(R\)|Intel|Apple)\s+/i, '');
  return /^cpu\b/i.test(s) ? 'CPU' : cpu ? `${s} (CPU)` : s || label;
}

export function sentence(s: string, plain = false): string {
  const raw = s.trim(), t = plain ? raw.replace(/`([^`]*)`/g, '$1') : raw;
  if (!t) return t;
  const cap = raw.startsWith('`') ? t : t[0]!.toUpperCase() + t.slice(1);
  return /[.!?]$/.test(cap) ? cap : `${cap}.`;
}

export const usd = (x: number | null | undefined): string => (!ok(x) ? '—' : x > 0 && x < 0.005 ? '<$0.01' : `$${nf(Math.abs(x) >= 100 ? 0 : 2).format(x)}`);
export const usdRange = (lo: number, hi: number): string => { const a = usd(Math.min(lo, hi)), b = usd(Math.max(lo, hi)); return a === b ? a : `${a}–${b}`; };
export function timeOfDay(iso: string | null | undefined, now = Date.now()): string {
  const d = parseDate(iso);
  return !d ? '—' : d.toDateString() === new Date(now).toDateString() ? dateText(d, 'minute') : date(iso);
}
