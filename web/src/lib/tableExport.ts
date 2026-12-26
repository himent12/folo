// Client-side CSV and JSON table export helpers: RFC-4180 CSV quoting, OWASP formula neutralization, safe filenames, and Blob downloads.
import { toast } from '$lib/ui/toast';

export type CsvCell = string | number | boolean | null | undefined;
const FORMULA_LEAD = /^[\t\r\n ]*[=+\-@\uFF1D\uFF0B\uFF0D\uFF20]|^[\t\r\n]/, NEEDS_QUOTES = /[",\r\n]/;

export function escapeCsvCell(value: CsvCell): string {
  if (value == null) return '';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '';
  if (typeof value === 'boolean') return String(value);
  const safe = FORMULA_LEAD.test(value) ? `'${value}` : value;
  return NEEDS_QUOTES.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
}

export const toCsv = (headers: readonly string[], rows: readonly (readonly CsvCell[])[]): string =>
  `${[headers, ...rows].map((r) => r.map(escapeCsvCell).join(',')).join('\r\n')}\r\n`;

export function toJson(data: unknown): string {
  const text = JSON.stringify(data, null, 2);
  if (text === undefined) throw new TypeError('Export payload is not JSON-serializable.');
  return `${text}\n`;
}

export const safeFilename = (base: string, ext: 'csv' | 'json' | 'md' | 'svg'): string =>
  `${base.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 80).replace(/-+$/g, '') || 'export'}.${ext}`;

const pendingRevokes = new Set<{ timer: ReturnType<typeof setTimeout>; url: string }>();
if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') window.addEventListener('pagehide', () => revokePendingBlobUrls());

export function scheduleBlobRevoke(url: string, delayMs = 1000): void {
  const entry = { url, timer: setTimeout(() => (pendingRevokes.delete(entry), URL.revokeObjectURL(url)), delayMs) };
  pendingRevokes.add(entry);
}

export function revokePendingBlobUrls(): void {
  for (const entry of pendingRevokes) (clearTimeout(entry.timer), URL.revokeObjectURL(entry.url));
  pendingRevokes.clear();
}

export const pendingBlobRevokeCount = (): number => pendingRevokes.size;

const reportError = (err: unknown, fallback: string, title: string, toastKey?: string) =>
  toast.error(err instanceof Error ? err : new Error(fallback), title, toastKey ? { key: toastKey } : undefined);

export function downloadBlob(blob: Blob, filename: string, toastKey?: string, errorTitle = 'Download failed'): boolean {
  let url: string | undefined, a: HTMLAnchorElement | undefined;
  try {
    url = URL.createObjectURL(blob);
    a = Object.assign(document.createElement('a'), { href: url, download: filename });
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    scheduleBlobRevoke(url);
    return true;
  } catch (err) {
    if (url) URL.revokeObjectURL(url);
    reportError(err, 'Your browser blocked the file download.', errorTitle, toastKey);
    return false;
  } finally { a?.remove(); }
}

export const downloadText = (content: string, filename: string, mimeType: string, toastKey?: string): boolean =>
  downloadBlob(new Blob([content], { type: mimeType }), filename, toastKey, 'Download failed');
export const exportTableCsv = (filenameBase: string, headers: readonly string[], rows: readonly (readonly CsvCell[])[], toastKey?: string): boolean =>
  downloadText(toCsv(headers, rows), safeFilename(filenameBase, 'csv'), 'text/csv;charset=utf-8', toastKey);
export function exportTableJson(filenameBase: string, data: unknown, toastKey?: string): boolean {
  try { return downloadText(toJson(data), safeFilename(filenameBase, 'json'), 'application/json;charset=utf-8', toastKey); }
  catch (err) { reportError(err, 'Could not serialize export data.', 'Download failed', toastKey); return false; }
}
/** Dispatches a structured `{ filenameBase, headers, rows, json }` table export payload as CSV or JSON. */
export const exportTable = (
  format: 'csv' | 'json',
  payload: { filenameBase: string; headers: readonly string[]; rows: readonly (readonly CsvCell[])[]; json: unknown },
  toastKey?: string,
): boolean => (format === 'csv' ? exportTableCsv(payload.filenameBase, payload.headers, payload.rows, toastKey) : exportTableJson(payload.filenameBase, payload.json, toastKey));
