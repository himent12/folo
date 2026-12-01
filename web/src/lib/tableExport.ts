// Client-side CSV and JSON table export helpers: RFC-4180 CSV quoting, OWASP spreadsheet formula neutralization,
// safe slug filenames, and Blob downloads with tracked `URL.revokeObjectURL` cleanup and error toast fallback.
import { toast } from '$lib/ui/toast';

export type CsvCell = string | number | boolean | null | undefined;

const FORMULA_LEAD = /^[\t\r\n ]*[=+\-@\uFF1D\uFF0B\uFF0D\uFF20]|^[\t\r\n]/;
const NEEDS_QUOTES = /[",\r\n]/;

/** RFC-4180 cell formatter with OWASP formula neutralization on strings while keeping finite numbers numeric. */
export function escapeCsvCell(value: CsvCell): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  const safe = FORMULA_LEAD.test(value) ? `'${value}` : value;
  return NEEDS_QUOTES.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
}

/** Builds an RFC-4180 CSV string with CRLF line endings. */
export const toCsv = (headers: readonly string[], rows: readonly (readonly CsvCell[])[]): string =>
  `${[headers, ...rows].map((r) => r.map(escapeCsvCell).join(',')).join('\r\n')}\r\n`;

/** Formats an export payload as pretty-printed JSON with a trailing newline. Throws if not JSON-serializable. */
export function toJson(data: unknown): string {
  const text = JSON.stringify(data, null, 2);
  if (text === undefined) throw new TypeError('Export payload is not JSON-serializable.');
  return `${text}\n`;
}

/** Normalises an arbitrary title into a clean, cross-platform lowercase filename. */
export function safeFilename(base: string, ext: 'csv' | 'json'): string {
  const slug = base.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 80).replace(/-+$/g, '');
  return `${slug || 'export'}.${ext}`;
}

const pendingRevokes = new Set<{ timer: ReturnType<typeof setTimeout>; url: string }>();

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('pagehide', () => revokePendingBlobUrls());
}

/** Schedules `URL.revokeObjectURL(url)` after `delayMs` and tracks the timer for clean teardown. */
export function scheduleBlobRevoke(url: string, delayMs = 1000): void {
  const entry = {
    url,
    timer: setTimeout(() => {
      pendingRevokes.delete(entry);
      URL.revokeObjectURL(url);
    }, delayMs),
  };
  pendingRevokes.add(entry);
}

/** Immediately revokes all pending download object URLs and clears their timers. */
export function revokePendingBlobUrls(): void {
  for (const entry of pendingRevokes) {
    clearTimeout(entry.timer);
    URL.revokeObjectURL(entry.url);
  }
  pendingRevokes.clear();
}

/** Count of currently pending blob-URL revoke timers (used by tests to assert zero timer leaks). */
export const pendingBlobRevokeCount = (): number => pendingRevokes.size;

const reportError = (err: unknown, fallback: string, title: string, toastKey?: string) => {
  toast.error(err instanceof Error ? err : new Error(fallback), title, toastKey ? { key: toastKey } : undefined);
};

/** Triggers a browser download for a Blob and schedules safe object-URL revocation. */
export function downloadBlob(blob: Blob, filename: string, toastKey?: string, errorTitle = 'Download failed'): boolean {
  let url: string | undefined;
  let a: HTMLAnchorElement | undefined;
  try {
    url = URL.createObjectURL(blob);
    a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    scheduleBlobRevoke(url);
    return true;
  } catch (err) {
    if (url) URL.revokeObjectURL(url);
    reportError(err, 'Your browser blocked the file download.', errorTitle, toastKey);
    return false;
  } finally {
    a?.remove();
  }
}

/** Triggers a browser download for a text payload and revokes its object URL cleanly. */
export const downloadText = (content: string, filename: string, mimeType: string, toastKey?: string): boolean =>
  downloadBlob(new Blob([content], { type: mimeType }), filename, toastKey, 'Download failed');

/** Exports tabular data as a downloaded RFC-4180 CSV file. */
export const exportTableCsv = (filenameBase: string, headers: readonly string[], rows: readonly (readonly CsvCell[])[], toastKey?: string): boolean =>
  downloadText(toCsv(headers, rows), safeFilename(filenameBase, 'csv'), 'text/csv;charset=utf-8', toastKey);

/** Exports serializable data as a downloaded pretty-printed JSON file. */
export function exportTableJson(filenameBase: string, data: unknown, toastKey?: string): boolean {
  let content: string;
  try {
    content = toJson(data);
  } catch (err) {
    reportError(err, 'Could not serialize export data.', 'Download failed', toastKey);
    return false;
  }
  return downloadText(content, safeFilename(filenameBase, 'json'), 'application/json;charset=utf-8', toastKey);
}
