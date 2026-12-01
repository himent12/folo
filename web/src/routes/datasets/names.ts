// Dataset name and path helpers matching POST /api/datasets (docs/API.md).

export const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/** Nearest valid dataset name to `raw`, or null when nothing usable remains. */
export function suggestName(raw: string): string | null {
  const n = raw.trim().replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[^A-Za-z0-9]+/, '').slice(0, 64).replace(/[-._]+$/, '');
  return NAME_RE.test(n) ? n : null;
}

/** Trims surrounding whitespace and one matching pair of quotes (Windows "Copy as path"). */
export function cleanPath(raw: string): string {
  const t = raw.trim();
  const m = /^(["'])(.*)\1$/s.exec(t);
  return (m ? m[2]! : t).trim();
}

/** True for drive (`D:\`, `D:/`), UNC share (`\\host`), or absolute POSIX (`/`) paths. */
export function isFullPath(path: string): boolean {
  return /^([A-Za-z]:[\\/]|[\\/])/.test(path);
}

/** Derives a valid default dataset name from a folder, `data.yaml`, or COCO `annotations/*.json` path. */
export function nameFromPath(path: string): string {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  let last = parts.at(-1) ?? '';
  if (/\.(json|ya?ml)$/i.test(last)) {
    const dir = parts.at(-2);
    if (/\.ya?ml$/i.test(last) && dir) last = dir;
    else if (dir?.toLowerCase() === 'annotations' && parts.length > 2) last = parts.at(-3)!;
    else last = last.replace(/\.json$/i, '');
  }
  return suggestName(last.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/-{2,}/g, '-')) ?? '';
}

/** Returns `base`, or `base-2`, `base-3`, ... (case-insensitive, <= 64 chars) if already taken. */
export function uniqueName(base: string, taken: ReadonlySet<string>): string {
  if (!base || !taken.has(base.toLowerCase())) return base;
  for (let n = 2; ; n++) {
    const name = `${base.slice(0, 64 - String(n).length - 1)}-${n}`;
    if (!taken.has(name.toLowerCase())) return name;
  }
}
