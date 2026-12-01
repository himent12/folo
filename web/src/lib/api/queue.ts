// Training queue ordering rules, feature checks, and ordinal wording shared by screens and the mock.
import type { QueueRequest, Run, SystemInfo } from './types';

/** True if `system.features` advertises optional feature `name`. */
export const hasFeature = (system: SystemInfo | undefined | null, name: string): boolean => !!system?.features?.includes(name);

/** Applies a `QueueRequest` to a waiting run order (front first), or returns null if `id` is not queued. */
export function applyQueueMove(order: readonly string[], id: string, req: QueueRequest): string[] | null {
  const from = order.indexOf(id);
  if (from < 0) return null;
  const rest = order.filter((x) => x !== id);
  const to = 'position' in req
    ? Math.max(0, Math.min(rest.length, Math.floor(req.position) - 1))
    : req.action === 'top' || req.action === 'start' ? 0
    : req.action === 'bottom' ? rest.length
    : req.action === 'up' ? Math.max(0, from - 1)
    : Math.min(rest.length, from + 1);
  rest.splice(to, 0, id);
  return rest;
}

/** Returns `runs` with waiting runs optimistically renumbered after applying `req` to `id`. */
export function withQueueMove(runs: readonly Run[], id: string, req: QueueRequest): Run[] {
  const waiting = runs.filter((r) => r.queue_position != null).sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0));
  const order = applyQueueMove(waiting.map((r) => r.id), id, req);
  if (!order) return [...runs];
  return runs.map((r) => (r.queue_position != null ? { ...r, queue_position: order.indexOf(r.id) + 1 } : r));
}

/** Formats 1-based ordinal numbers (`1 -> "1st"`, `11 -> "11th"`, `23 -> "23rd"`). */
export function ordinal(n: number): string {
  const tens = n % 100;
  return `${n}${tens >= 11 && tens <= 13 ? 'th' : (['th', 'st', 'nd', 'rd'][n % 10] ?? 'th')}`;
}

/** Human-readable queue placement (`"2nd in queue"`). */
export const queuePlace = (position: number) => `${ordinal(position)} in queue`;
