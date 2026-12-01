// Server handshake checks: validates FOLO's `/api/health`, probes auth via `HEAD /api/runs`, and formats refusals.
import { ApiError } from './client';
import type { Health } from './types';

/** Validates a FOLO `/api/health` payload. */
export function isHealth(h: unknown): h is Health {
  if (typeof h !== 'object' || h === null) return false;
  const o = h as Record<string, unknown>;
  return o.status === 'ok' && typeof o.version === 'string' && typeof o.mock === 'boolean' && (o.api === undefined || typeof o.api === 'string');
}

/** Optional feature list from a health payload, or null for older servers. */
export const featuresOf = (h: Health): readonly string[] | null => (Array.isArray(h.features) ? h.features : null);

/** Message shown when an address answers but not as a FOLO server. */
export const NOT_FOLO = 'This address answered, but not as a FOLO server.';
/** Message shown for `folo serve --token` (Studio has no token to send). */
export const TOKEN_WALL = "This server needs a token (folo serve --token), which Studio can't send.";
/** HTTP status returned by `HEAD /api/runs` when no token is required. */
export const NO_WALL = 200;
/** Message shown when a server or proxy answers 403. */
export const REFUSES_ACCESS = 'This server refuses access (403).';

/** Result of `accessCheck`: `'in'` (2xx), `401` / `403` (refused), or `null` (inconclusive). */
export type AccessAnswer = 'in' | 401 | 403 | null;

/** Probes `HEAD /api/runs` (`no-store`), falling back to body-cancelled `GET` if a proxy rejects HEAD (405/501). */
async function probeRuns(base: string, signal: AbortSignal): Promise<number> {
  const res = await fetch(`${base}/api/runs`, { method: 'HEAD', cache: 'no-store', signal });
  if (res.status !== 405 && res.status !== 501) return res.status;
  const get = await fetch(`${base}/api/runs`, { method: 'GET', cache: 'no-store', headers: { accept: 'application/json' }, signal });
  void get.body?.cancel?.().catch(() => {});
  return get.status;
}

/** Returns 401/403 if `/api/runs` refuses Studio, or null otherwise (rethrows on abort). */
export async function tokenWall(base: string, signal: AbortSignal): Promise<401 | 403 | null> {
  try {
    const status = await probeRuns(base, signal);
    return status === 401 || status === 403 ? status : null;
  } catch (e) {
    if (signal.aborted) throw e;
    return null;
  }
}

/** Checks whether the server lets Studio in (`'in'`, `401`, `403`, or `null` when inconclusive). */
export async function accessCheck(base: string, signal: AbortSignal): Promise<AccessAnswer> {
  try {
    const status = await probeRuns(base, signal);
    return status >= 200 && status < 300 ? 'in' : status === 401 || status === 403 ? status : null;
  } catch {
    return null;
  }
}

/** User-facing refusal text for a 401 or 403 from `accessCheck`. */
export const refusedWords = (status: 401 | 403): string => (status === 401 ? TOKEN_WALL : REFUSES_ACCESS);

/** Speculative `HEAD /api/runs` sent alongside `/api/health`; `cancel()` aborts only while still in flight. */
export function earlyTokenWall(base: string, signal: AbortSignal): { answer: Promise<boolean | null>; cancel: () => void } {
  const mine = new AbortController();
  let out = true;
  const answer = fetch(`${base}/api/runs`, { method: 'HEAD', cache: 'no-store', signal: AbortSignal.any([signal, mine.signal]) }).then(
    (r) => ((out = false), r.status === 401 ? true : r.status === NO_WALL ? false : null),
    () => ((out = false), null),
  );
  return { answer, cancel: () => { if (out) mine.abort(); } };
}

/** User-facing refusal text for a failed health check, or null when nothing usable answered (network/proxy 5xx). */
export function refusal(e: unknown): string | null {
  if (!(e instanceof ApiError) || e.status === 0) return null;
  if ((e.status === 500 && e.code === 'http_500') || (e.status >= 502 && e.status <= 504)) return null;
  if (e.status === 401) return e.code === 'token_wall' ? TOKEN_WALL : 'This server asks for sign-in (401).';
  if (e.status === 403) return REFUSES_ACCESS;
  return NOT_FOLO;
}
