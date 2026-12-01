// Evaluation context, grouping, ranking, and picker labels for model scores across Overview, Models, Playground, New run, and palette.

import type { Dataset, Model, Run, Split } from '$lib/api/types';
import { metric } from '$lib/format';
import { splitWord } from '$lib/evaluated';

export interface ScoreContext {
  /** `run`: trained here; `published` or `imported`: no server dataset provenance. */
  kind: 'run' | 'published' | 'imported';
  datasetId: string | null;
  datasetName: string | null;
  /** Evaluated split, or null when unknown (never assumed to be `val`). */
  split: Split | null;
}

/** Resolves a model's evaluation context from its run and dataset without inferring unknown splits. */
export function scoreContext(
  m: Pick<Model, 'run_id' | 'source'>,
  runs: ReadonlyMap<string, Pick<Run, 'config' | 'dataset'>>,
  datasets: ReadonlyMap<string, Pick<Dataset, 'id' | 'name' | 'splits'>>,
): ScoreContext {
  if (m.source === 'published') return { kind: 'published', datasetId: null, datasetName: null, split: null };
  if (!m.run_id) return { kind: 'imported', datasetId: null, datasetName: null, split: null };
  const run = runs.get(m.run_id);
  const dsId = run?.config.dataset_id ?? null;
  const ds = dsId ? datasets.get(dsId) : undefined;
  if (!ds) return { kind: 'run', datasetId: dsId, datasetName: run?.dataset?.name ?? null, split: null };
  return { kind: 'run', datasetId: ds.id, datasetName: ds.name, split: ds.splits.val === 0 ? 'train' : 'val' };
}

/** Comparable group key (`<datasetId>:<split>`), or null when unrankable. */
export const rankKey = (c: ScoreContext): string | null =>
  c.kind === 'run' && c.datasetId && c.split ? `${c.datasetId}:${c.split}` : null;

/** Capitalized split label ("Validation split", "Training split", "Test split"). */
export function splitLabel(s: Split): string {
  const w = splitWord(s);
  return `${w.charAt(0).toUpperCase()}${w.slice(1)} split`;
}

/** Tag beside non-validation scores ("Training split", "Split unknown"); null on validation. */
export const scoreTag = (c: ScoreContext): string | null => (c.split === 'val' ? null : c.split ? splitLabel(c.split) : 'Split unknown');

/** Comparable group heading ("Validation split of fasteners", "Imported · split unknown", etc.). */
export function groupLabel(c: ScoreContext): string {
  if (c.kind === 'published') return 'Published weights · split unknown';
  if (c.kind === 'imported') return 'Imported · split unknown';
  return c.split ? `${splitLabel(c.split)} of ${c.datasetName}` : `${c.datasetName ?? 'Unknown dataset'} · split unknown`;
}

/** Short filter label ("fasteners", "fasteners-mini · training split", "Imported", "Published weights"). */
export function filterLabel(c: ScoreContext): string {
  if (c.kind === 'published') return 'Published weights';
  if (c.kind === 'imported') return 'Imported';
  if (!c.split) return `${c.datasetName ?? 'Unknown dataset'} · split unknown`;
  return c.split === 'val' ? (c.datasetName ?? '') : `${c.datasetName} · ${splitWord(c.split)} split`;
}

/** Key for every group (ranked or unranked). */
export const groupKey = (c: ScoreContext): string =>
  rankKey(c) ?? (c.kind === 'run' ? `~unknown:${c.datasetId ?? ''}` : `~${c.kind}`);

/** Inline score + context text for plain-text places ("mAP50-95 0.604 on fasteners"). */
export function scoreText(score: number | null | undefined, c: ScoreContext): string {
  const s = `mAP50-95 ${metric(score)}`;
  const tag = scoreTag(c)?.toLowerCase();
  if (c.kind === 'run' && c.datasetName && c.split) return `${s} on ${c.datasetName}${tag ? ` · ${tag}` : ''}`;
  return `${s} · ${tag ?? 'split unknown'}`;
}

/** Meta line under a closed picker ("mAP50-95 0.606 · shapes-hard, validation split"), or null without a score. */
export function scoreMeta(score: number | null | undefined, c: ScoreContext): string | null {
  if (score == null) return null;
  const on =
    c.kind === 'published'
      ? 'published weights, split unknown'
      : c.kind === 'imported'
        ? 'imported, split unknown'
        : `${c.datasetName ?? 'unknown dataset'}, ${c.split ? `${splitWord(c.split)} split` : 'split unknown'}`;
  return `mAP50-95 ${metric(score)} · ${on}`;
}

export interface ScoreGroup<T> {
  key: string;
  ctx: ScoreContext;
  items: T[];
}

/** Tie-break order for a run's checkpoints: `-best` first, `-last` last. */
export const checkpointOrder = (name: string) => (name.endsWith('-best') ? 0 : name.endsWith('-last') ? 2 : 1);

/** Comparator matching Desktop's `better_model`: higher mAP50-95, then `-best` over `-last`, then earlier `created`. */
export const betterModel = (
  a: Pick<Model, 'name' | 'created' | 'metrics'>,
  b: Pick<Model, 'name' | 'created' | 'metrics'>,
): number =>
  (b.metrics?.map50_95 ?? -1) - (a.metrics?.map50_95 ?? -1) || checkpointOrder(a.name) - checkpointOrder(b.name) || a.created.localeCompare(b.created);

const splitOrder = (s: Split | null) => (s === 'val' ? 0 : s === 'test' ? 1 : 2);

/** Groups and ranks items only within identical dataset+split contexts; unrankable items stay separate. */
export function rankByContext<T>(
  items: readonly T[],
  ctxOf: (t: T) => ScoreContext,
  scoreOf: (t: T) => number | null | undefined,
  createdOf: (t: T) => string = () => '',
  nameOf: (t: T) => string = () => '',
): { groups: ScoreGroup<T>[]; unranked: T[] } {
  const by = new Map<string, ScoreGroup<T>>();
  const unranked: T[] = [];
  for (const t of items) {
    const ctx = ctxOf(t);
    const key = rankKey(ctx);
    if (!key) { unranked.push(t); continue; }
    let g = by.get(key);
    if (!g) by.set(key, (g = { key, ctx, items: [] }));
    g.items.push(t);
  }
  const groups = [...by.values()];
  for (const g of groups)
    g.items.sort((a, b) => (scoreOf(b) ?? -1) - (scoreOf(a) ?? -1) || checkpointOrder(nameOf(a)) - checkpointOrder(nameOf(b)) || createdOf(a).localeCompare(createdOf(b)));
  groups.sort((a, b) => (a.ctx.datasetName ?? '').localeCompare(b.ctx.datasetName ?? '') || splitOrder(a.ctx.split) - splitOrder(b.ctx.split));
  return { groups, unranked };
}

export interface ModelChoice<M> {
  model: M;
  ctx: ScoreContext;
  group: string;
  label: string;
  short: string;
  meta: string | null;
}

/** Ordered picker choices: ranked comparable groups first, then published/imported/unknown-split groups. */
export function modelChoices<M extends Pick<Model, 'id' | 'name' | 'created' | 'metrics'>>(
  models: readonly M[],
  ctxOf: (m: M) => ScoreContext,
): ModelChoice<M>[] {
  const { groups, unranked } = rankByContext(models, ctxOf, (m) => m.metrics?.map50_95, (m) => m.created, (m) => m.name);
  const choice = (model: M, ctx: ScoreContext): ModelChoice<M> => ({
    model,
    ctx,
    group: groupLabel(ctx),
    label: model.metrics ? `${model.name} · ${scoreText(model.metrics.map50_95, ctx)}` : model.name,
    short: model.name,
    meta: scoreMeta(model.metrics?.map50_95, ctx),
  });
  const order = (c: ScoreContext) => (c.kind === 'published' ? 0 : c.kind === 'imported' ? 1 : 2);
  const rest = unranked
    .map((m) => ({ m, c: ctxOf(m) }))
    .sort((a, b) => order(a.c) - order(b.c) || groupKey(a.c).localeCompare(groupKey(b.c)) || a.m.name.localeCompare(b.m.name));
  return [...groups.flatMap((g) => g.items.map((m) => choice(m, g.ctx))), ...rest.map(({ m, c }) => choice(m, c))];
}
