// Evaluation context, grouping, ranking, and picker labels for model scores across screens and palette.
import type { Dataset, Model, Run, Split } from '$lib/api/types';
import { metric } from '$lib/format';
import { splitWord } from '$lib/evaluated';

export interface ScoreContext { kind: 'run' | 'published' | 'imported'; datasetId: string | null; datasetName: string | null; split: Split | null; }
export interface ScoreGroup<T> { key: string; ctx: ScoreContext; items: T[]; }
export interface ModelChoice<M> { model: M; ctx: ScoreContext; group: string; label: string; short: string; meta: string | null; }

export function scoreContext(
  m: Pick<Model, 'run_id' | 'source'>,
  runs: ReadonlyMap<string, Pick<Run, 'config' | 'dataset'>>,
  datasets: ReadonlyMap<string, Pick<Dataset, 'id' | 'name' | 'splits'>>,
): ScoreContext {
  if (m.source === 'published' || !m.run_id) return { kind: m.source === 'published' ? 'published' : 'imported', datasetId: null, datasetName: null, split: null };
  const run = runs.get(m.run_id), dsId = run?.config.dataset_id ?? null, ds = dsId ? datasets.get(dsId) : undefined;
  return ds ? { kind: 'run', datasetId: ds.id, datasetName: ds.name, split: ds.splits.val === 0 ? 'train' : 'val' }
    : { kind: 'run', datasetId: dsId, datasetName: run?.dataset?.name ?? null, split: null };
}

export const rankKey = (c: ScoreContext): string | null => (c.kind === 'run' && c.datasetId && c.split ? `${c.datasetId}:${c.split}` : null);
export const splitLabel = (s: Split): string => { const w = splitWord(s); return `${w.charAt(0).toUpperCase()}${w.slice(1)} split`; };
export const scoreTag = (c: ScoreContext): string | null => (c.split === 'val' ? null : c.split ? splitLabel(c.split) : 'Split unknown');

export const groupLabel = (c: ScoreContext): string =>
  c.kind === 'published' ? 'Published weights · split unknown'
    : c.kind === 'imported' ? 'Imported · split unknown'
      : c.split ? `${splitLabel(c.split)} of ${c.datasetName}` : `${c.datasetName ?? 'Unknown dataset'} · split unknown`;

export const filterLabel = (c: ScoreContext): string =>
  c.kind === 'published' ? 'Published weights'
    : c.kind === 'imported' ? 'Imported'
      : !c.split ? `${c.datasetName ?? 'Unknown dataset'} · split unknown`
        : c.split === 'val' ? (c.datasetName ?? '') : `${c.datasetName} · ${splitWord(c.split)} split`;

export const groupKey = (c: ScoreContext): string => rankKey(c) ?? (c.kind === 'run' ? `~unknown:${c.datasetId ?? ''}` : `~${c.kind}`);

export function scoreText(score: number | null | undefined, c: ScoreContext): string {
  const s = `mAP50-95 ${metric(score)}`, tag = scoreTag(c)?.toLowerCase();
  return c.kind === 'run' && c.datasetName && c.split ? `${s} on ${c.datasetName}${tag ? ` · ${tag}` : ''}` : `${s} · ${tag ?? 'split unknown'}`;
}

export function scoreMeta(score: number | null | undefined, c: ScoreContext): string | null {
  if (score == null) return null;
  const on = c.kind === 'published' ? 'published weights, split unknown'
    : c.kind === 'imported' ? 'imported, split unknown'
      : `${c.datasetName ?? 'unknown dataset'}, ${c.split ? `${splitWord(c.split)} split` : 'split unknown'}`;
  return `mAP50-95 ${metric(score)} · ${on}`;
}

export const checkpointOrder = (name: string) => (name.endsWith('-best') ? 0 : name.endsWith('-last') ? 2 : 1);
const cmpScore = (sa: number | null | undefined, sb: number | null | undefined, na: string, nb: string, ca: string, cb: string) =>
  (sb ?? -1) - (sa ?? -1) || checkpointOrder(na) - checkpointOrder(nb) || ca.localeCompare(cb);
export const betterModel = (a: Pick<Model, 'name' | 'created' | 'metrics'>, b: Pick<Model, 'name' | 'created' | 'metrics'>): number =>
  cmpScore(a.metrics?.map50_95, b.metrics?.map50_95, a.name, b.name, a.created, b.created);

const splitOrder = (s: Split | null) => (s === 'val' ? 0 : s === 'test' ? 1 : 2);

export function rankByContext<T>(
  items: readonly T[], ctxOf: (t: T) => ScoreContext, scoreOf: (t: T) => number | null | undefined,
  createdOf: (t: T) => string = () => '', nameOf: (t: T) => string = () => '',
): { groups: ScoreGroup<T>[]; unranked: T[] } {
  const by = new Map<string, ScoreGroup<T>>(), unranked: T[] = [];
  for (const t of items) {
    const ctx = ctxOf(t), key = rankKey(ctx);
    if (!key) { unranked.push(t); continue; }
    let g = by.get(key);
    if (!g) by.set(key, (g = { key, ctx, items: [] }));
    g.items.push(t);
  }
  const groups = [...by.values()].sort((a, b) => (a.ctx.datasetName ?? '').localeCompare(b.ctx.datasetName ?? '') || splitOrder(a.ctx.split) - splitOrder(b.ctx.split));
  for (const g of groups) g.items.sort((a, b) => cmpScore(scoreOf(a), scoreOf(b), nameOf(a), nameOf(b), createdOf(a), createdOf(b)));
  return { groups, unranked };
}

export function modelChoices<M extends Pick<Model, 'id' | 'name' | 'created' | 'metrics'>>(models: readonly M[], ctxOf: (m: M) => ScoreContext): ModelChoice<M>[] {
  const { groups, unranked } = rankByContext(models, ctxOf, (m) => m.metrics?.map50_95, (m) => m.created, (m) => m.name);
  const choice = (model: M, ctx: ScoreContext): ModelChoice<M> => ({
    model, ctx, group: groupLabel(ctx), short: model.name, meta: scoreMeta(model.metrics?.map50_95, ctx),
    label: model.metrics ? `${model.name} · ${scoreText(model.metrics.map50_95, ctx)}` : model.name,
  });
  const order = (c: ScoreContext) => (c.kind === 'published' ? 0 : c.kind === 'imported' ? 1 : 2);
  const rest = unranked.map((m) => ({ m, c: ctxOf(m) })).sort((a, b) => order(a.c) - order(b.c) || groupKey(a.c).localeCompare(groupKey(b.c)) || a.m.name.localeCompare(b.m.name));
  return [...groups.flatMap((g) => g.items.map((m) => choice(m, g.ctx))), ...rest.map(({ m, c }) => choice(m, c))];
}

/** Identifies best / joint-best values in comparable groups and expands decimals to distinguish runners-up. */
export interface BestMark { best: Set<number>; joint: boolean; decimals: number }
export function bestMark(values: readonly (number | null | undefined)[], decimals = 3, max = 6): BestMark {
  const finite = values.flatMap((v, i) => (v != null && Number.isFinite(v) ? [{ v, i }] : []));
  const top = finite.length >= 2 ? Math.max(...finite.map((f) => f.v)) : 0;
  if (!(top > 0)) return { best: new Set(), joint: false, decimals };
  const best = new Set(finite.filter((f) => f.v === top).map((f) => f.i)), rest = finite.filter((f) => f.v !== top).map((f) => f.v);
  let d = decimals;
  while (d < max && rest.some((v) => v.toFixed(d) === top.toFixed(d))) d++;
  return { best, joint: best.size > 1, decimals: d };
}
export const bestWord = (m: Pick<BestMark, 'joint'>) => (m.joint ? 'joint best' : 'best');
