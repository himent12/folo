// Dataset list change signal and in-flight generation/registration tracking across reloads.
import { signal } from 'fw';

/** Bumped by dataset actions that alter the list (register, generate, remove). */
export const datasetChanges = signal(0);

/** Signals that the registered dataset list changed. */
export function datasetsChanged() {
  datasetChanges.set(datasetChanges.peek() + 1);
}

/** An in-flight dataset generation or folder registration persisted in sessionStorage across reloads. */
export interface Generation {
  server: string;
  name: string;
  since: number;
  ids: string[];
  path?: string;
  what?: string;
}

const KEY = 'folo.datasets.generating';
const GIVE_UP_MS = 30 * 60_000;

let leaving = false;
let held: (() => void)[] = [];
let listening = false;
const stayed = () => {
  leaving = false;
  const run = held;
  held = [];
  for (const f of run) f();
};

function listenForLeave(): void {
  if (listening || typeof window === 'undefined') return;
  listening = true;
  let stay: ReturnType<typeof setTimeout> | undefined;
  window.addEventListener('beforeunload', () => {
    leaving = true;
    clearTimeout(stay);
    stay = setTimeout(stayed, 3000);
  });
  window.addEventListener('pagehide', () => {
    clearTimeout(stay);
    leaving = true;
  });
  window.addEventListener('pageshow', stayed);
}

export const pageLeaving = () => leaving;

/** Runs `f` if a page that looked like unloading stays after all. */
export function whenStaying(f: () => void): void {
  held.push(f);
}

export function generationStarted(g: Generation): void {
  listenForLeave();
  try {
    sessionStorage.setItem(KEY, JSON.stringify(g));
  } catch {}
}

/** Clears `g` from sessionStorage unless superseded by a newer generation. */
export function generationEnded(g: Generation): void {
  try {
    const kept = JSON.parse(sessionStorage.getItem(KEY) ?? 'null') as Partial<Generation> | null;
    if (kept && (kept.server !== g.server || kept.name !== g.name || kept.since !== g.since)) return;
    sessionStorage.removeItem(KEY);
  } catch {}
}

/** Returns the active non-overdue generation for `server`, if any. */
export function pendingGeneration(server: string, now = Date.now()): Generation | null {
  try {
    const g = JSON.parse(sessionStorage.getItem(KEY) ?? 'null') as Generation | null;
    const valid =
      g &&
      g.server === server &&
      typeof g.name === 'string' &&
      typeof g.since === 'number' &&
      Array.isArray(g.ids) &&
      (g.path === undefined || typeof g.path === 'string') &&
      (g.what === undefined || typeof g.what === 'string');
    if (valid && now - g.since < GIVE_UP_MS) return g;
  } catch {}
  return null;
}

function normPath(p: string): string {
  const s = p.replace(/\\/g, '/').replace(/^\/\/\?\/UNC\//i, '//').replace(/^\/\/\?\//, '');
  const parts: string[] = [];
  for (const x of s.split('/')) {
    if (x === '..' && parts.length > 1) parts.pop();
    else if (x !== '.' && (x !== '' || parts.length === 0)) parts.push(x);
  }
  const out = parts.join('/');
  return /^([A-Za-z]:|\/\/)/.test(s) ? out.toLowerCase() : out;
}

/** True when `list` contains the dataset produced by `g` (matched by path for folders, or new/numbered name for synthetic). */
export function landed(g: Generation, list: readonly { id: string; name: string; path?: string }[]): boolean {
  if (g.path !== undefined) return list.some((d) => d.path !== undefined && normPath(d.path) === normPath(g.path!));
  const numbered = (n: string) => n.startsWith(`${g.name}-`) && /^\d+$/.test(n.slice(g.name.length + 1));
  return list.some((d) => !g.ids.includes(d.id) && (d.name === g.name || numbered(d.name)));
}
