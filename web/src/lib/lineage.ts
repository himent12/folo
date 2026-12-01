// Resolves a run's starting weights (`config.weights`) to scratch, a known/unknown model, or a `.folo` file.

import type { Model } from '$lib/api/types';

/** Shared scratch wording (sentence case for values, lowercase for meta lines). */
export const FROM_SCRATCH = 'From scratch';
export const FROM_SCRATCH_META = 'from scratch';

export type Origin =
  | { kind: 'scratch'; label: 'scratch' }
  | { kind: 'model'; id: string; label: string }
  | { kind: 'file'; path: string; label: string };

/** Resolves `weights` via `models` (by name), file basename, or raw id. */
export function origin(weights: string | null | undefined, models: Map<string, Model> | readonly Pick<Model, 'id' | 'name'>[] = []): Origin {
  const w = weights?.trim();
  if (!w) return { kind: 'scratch', label: 'scratch' };
  const byId: Map<string, Pick<Model, 'id' | 'name'>> = models instanceof Map ? models : new Map(models.map((m) => [m.id, m]));
  const m = byId.get(w);
  if (m) return { kind: 'model', id: m.id, label: m.name };
  if (/[/\\]/.test(w) || /\.folo$/i.test(w)) return { kind: 'file', path: w, label: w.split(/[/\\]/).filter(Boolean).pop() ?? w };
  return { kind: 'model', id: w, label: w };
}

/** Tooltip text for an origin (model id when distinct from label, or full file path). */
export const originTip = (o: Origin): string | undefined =>
  o.kind === 'model' ? (o.label === o.id ? undefined : `Model ${o.id}`) : o.kind === 'file' ? o.path : undefined;
