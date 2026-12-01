// Number, size, time and duration formatting. Metric values render with tabular numerals at the call site.
import { unitTop } from './charts/domain';

const cache = new Map<number, Intl.NumberFormat>();
function nf(digits: number): Intl.NumberFormat {
  let f = cache.get(digits);
  if (!f) cache.set(digits, (f = new Intl.NumberFormat('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })));
  return f;
}

const ok = (x: number | null | undefined): x is number => x !== null && x !== undefined && Number.isFinite(x);
const parseDate = (iso: string | null | undefined): Date | null => {
  if (!iso) return null;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? null : d;
};

/** Formats a finite number with `digits` decimals, or `—`. */
export const num = (x: number | null | undefined, digits = 0): string => (ok(x) ? nf(digits).format(x) : '—');

/** 0.7412 → "0.741" (metrics like mAP stay in 0..1 with three decimals). */
export const metric = (x: number | null | undefined): string => num(x, 3);

/**
 * Formats a score so non-zero values never round to "0.000" (#382): below 0.0005 uses `axisMetric` decimals
 * (up to 5), and below five decimals' reach writes `<0.00001`.
 */
export function score(x: number | null | undefined): string {
  if (!ok(x) || x === 0 || Math.abs(x) >= 0.0005) return num(x, 3);
  const a = Math.abs(x);
  const d = scoreDecimals(unitTop(a));
  return a >= 0.5 * 10 ** -d ? num(x, d) : `${x < 0 ? '>-' : '<'}${num(10 ** -d, d)}`;
}

/** 0–1 score formatted to match a chart y-axis fitted to `top` (Desktop `fmt_score_on`, #338). */
export const axisMetric = (x: number | null | undefined, top?: number): string => num(x, scoreDecimals(top));

/** `clamp(ceil(-log10(top) - 1e-6) + 1, 3, 5)`; no top: 3. */
export const scoreDecimals = (top?: number): number =>
  top !== undefined && top > 0 ? Math.min(5, Math.max(3, Math.ceil(-Math.log10(top) - 1e-6) + 1)) : 3;

/** 0.7412 → "74.1%". */
export const pct = (x: number | null | undefined, digits = 1): string => (ok(x) ? `${nf(digits).format(x * 100)}%` : '—');

/** 3 significant digits without trailing zeros: 2.63, 12.4, 20, 940. */
const trim = (x: number): string => {
  const a = Math.abs(x);
  return String(Number(nf(a >= 100 ? 0 : a >= 10 ? 1 : 2).format(x).replace(/,/g, '')));
};

/** 2_630_000 → "2.63M"; 12_400 → "12.4k"; 940 → "940". */
export function compact(x: number | null | undefined): string {
  if (!ok(x)) return '—';
  const a = Math.abs(x);
  if (a >= 999.5e6) return `${trim(x / 1e9)}B`;
  if (a >= 999.5e3) return `${trim(x / 1e6)}M`;
  if (a >= 1e4) return `${trim(x / 1e3)}k`;
  return nf(0).format(x);
}

/** Bytes with binary (GiB) or metric (GB) units. */
export function bytes(x: number | null | undefined, units: 'binary' | 'metric' = 'binary'): string {
  if (!ok(x)) return '—';
  const k = units === 'binary' ? 1024 : 1000;
  const names = units === 'binary' ? ['B', 'KiB', 'MiB', 'GiB', 'TiB'] : ['B', 'kB', 'MB', 'GB', 'TB'];
  let i = 0;
  let v = x;
  while (Math.abs(v) >= k - 0.05 && i < names.length - 1) {
    v /= k;
    i++;
  }
  return `${nf(i === 0 ? 0 : 1).format(v)} ${names[i]}`;
}

/** Size split into `[value, unit]` matching Desktop's `format::bytes` steps (e.g. `["37.0", "MiB"]`). */
export function sizeParts(x: number | null | undefined, units: 'binary' | 'metric' = 'binary'): [value: string, unit: string] {
  if (!ok(x)) return ['—', ''];
  const k = units === 'binary' ? 1024 : 1000;
  const [kb, mb, gb] = units === 'binary' ? ['KiB', 'MiB', 'GiB'] : ['kB', 'MB', 'GB'];
  if (x >= k ** 3) return [nf(1).format(x / k ** 3), gb];
  if (x >= k ** 2) return [nf(1).format(x / k ** 2), mb];
  if (x >= k) return [nf(0).format(x / k), kb];
  return [nf(0).format(x), 'B'];
}

/** Seconds → "1h 04m", "12m 30s", "42s". */
export function duration(s: number | null | undefined): string {
  if (!ok(s)) return '—';
  const t = Math.max(0, Math.round(s));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const sec = t % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  if (m > 0) return `${m}m ${String(sec).padStart(2, '0')}s`;
  return `${sec}s`;
}

/** Time left estimate: to the second under 2 minutes, then whole minutes rounded up. */
export function eta(s: number | null | undefined): string {
  if (!ok(s)) return '—';
  const t = Math.max(0, Math.round(s));
  if (t < 120) return duration(t);
  const m = Math.ceil(t / 60);
  return m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
}

/** Milliseconds with sensible precision: 3.14159 → "3.14 ms", 12.34 → "12.3 ms". */
export const ms = (x: number | null | undefined): string => (ok(x) ? `${nf(x < 10 ? 2 : x < 100 ? 1 : 0).format(x)} ms` : '—');

/** Relative time: "just now", "3m ago", "2h ago", "yesterday", "5d ago", then a date. */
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

/** "Nov 8, 14:30" in local time. */
export const date = (iso: string | null | undefined): string =>
  parseDate(iso)?.toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false }) ?? '—';

/** "14:30:05" in local time. */
export const clock = (iso: string | null | undefined): string =>
  parseDate(iso)?.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }) ?? '—';

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };

/** 10 to the power `e` with a superscript exponent: "10⁻³". */
export const pow10 = (e: number): string => `10${[...String(e)].map((c) => SUP[c] ?? c).join('')}`;

/** Learning rates in scientific notation: 0.0098 → "9.80 × 10⁻³". */
export function lr(x: number | null | undefined): string {
  if (!ok(x)) return '—';
  if (x === 0) return '0';
  let e = Math.floor(Math.log10(Math.abs(x)));
  if (Math.abs(Number((x / 10 ** e).toFixed(2))) >= 10) e++;
  return `${(x / 10 ** e).toFixed(2)} × ${pow10(e)}`;
}

/** Display device name stripped of vendor brand prefixes and backend suffixes ("NVIDIA GeForce RTX 4080 SUPER (vulkan)" → "RTX 4080 SUPER"). */
export function deviceName(label: string): string {
  const cpu = /\s*\(cpu\)$/i.test(label);
  const s = label
    .trim()
    .replace(/\s*\((?:cpu|vulkan|dx12|metal|gl|cuda|webgpu)\)$/i, '')
    .replace(/^(?:NVIDIA GeForce|NVIDIA|AMD Radeon|AMD|Intel\(R\)|Intel|Apple)\s+/i, '');
  if (/^cpu\b/i.test(s)) return 'CPU';
  return cpu ? `${s} (CPU)` : s || label;
}

/** A count with its singular/plural noun: "1 class", "2 classes", "2,400 images". */
export const count = (n: number, one: string, many = `${one}${/(s|x|sh|ch)$/.test(one) ? 'es' : 's'}`): string =>
  `${num(n)} ${n === 1 ? one : many}`;

/** Formats a server message/hint as a sentence; preserves leading backtick identifier case, optionally stripping backticks (`plain`). */
export function sentence(s: string, plain = false): string {
  const raw = s.trim();
  const t = plain ? raw.replace(/`([^`]*)`/g, '$1') : raw;
  if (!t) return t;
  const cap = raw.startsWith('`') ? t : t[0]!.toUpperCase() + t.slice(1);
  return /[.!?]$/.test(cap) ? cap : `${cap}.`;
}

/** Confidence threshold: 0.312 → "0.31" (three decimals below 0.1: "0.045"). */
export const conf = (x: number | null | undefined): string => (ok(x) ? num(x, x < 0.1 ? 3 : 2) : '—');

/** Operating point phrase ("at conf 0.31 (best F1)" or fallback "at the best-F1 confidence"). */
export const atBestF1 = (c: number | null | undefined): string => (ok(c) ? `at conf ${conf(c)} (best F1)` : 'at the best-F1 confidence');

/** Hourly price in US dollars: 0.69 → "$0.69/h"; "—" when unbilled. */
export const pricePerHour = (x: number | null | undefined): string => (ok(x) ? `$${nf(2).format(x)}/h` : '—');

/** US dollar amount: "$0.42", "<$0.01" under half a cent, whole dollars from $100 ("$1,240"), "—" when unknown. */
export function usd(x: number | null | undefined): string {
  if (!ok(x)) return '—';
  if (x > 0 && x < 0.005) return '<$0.01';
  return `$${nf(Math.abs(x) >= 100 ? 0 : 2).format(x)}`;
}

/** Range of US dollar amounts ("$0.12–$0.93", or one amount when both ends read the same). */
export function usdRange(lo: number, hi: number): string {
  const a = usd(Math.min(lo, hi));
  const b = usd(Math.max(lo, hi));
  return a === b ? a : `${a}–${b}`;
}

/** Hours limit text: 12 → "12 h", 0.5 → "0.5 h", 0.25 → "0.25 h". */
export const hoursText = (h: number | null | undefined): string =>
  ok(h) ? `${new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 }).format(h)} h` : '—';

/** Clock time "14:32" if today in local time, else "Nov 9, 14:32". */
export function timeOfDay(iso: string | null | undefined, now = Date.now()): string {
  const d = parseDate(iso);
  if (!d) return '—';
  return d.toDateString() === new Date(now).toDateString()
    ? d.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: false })
    : date(iso);
}
