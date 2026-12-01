import { describe, expect, it } from 'vitest';
import type { Model } from '$lib/api/types';
import { groupKey, modelChoices, rankByContext, rankKey, scoreContext, scoreTag, type ScoreContext } from './scoreSummary';

const ds = (id: string, val: number) => ({ id, name: id.replace('ds_', '').replace('_', '-'), splits: { train: 100, val, test: 0 } });
const datasets = new Map([ds('ds_fasteners', 360), ds('ds_fasteners_mini', 0), ds('ds_shapes', 200)].map((d) => [d.id, d]));
const runs = new Map(
  [['r_fast', 'ds_fasteners'], ['r_fast2', 'ds_fasteners'], ['r_mini', 'ds_fasteners_mini'], ['r_shapes', 'ds_shapes'], ['r_gone', 'ds_deleted']]
    .map(([id, dataset_id]) => [id!, { config: { dataset_id } } as never]),
);
runs.set('r_removed', { config: { dataset_id: 'ds_removed' }, dataset: { name: 'bolts', classes: [] } } as never);

const model = (id: string, run_id: string | null, map: number | null, extra: Partial<Model> = {}): Model => ({
  id, name: id, arch: 'folo-n', imgsz: 640, classes: [], params: 0, flops_g: 0, bytes: 0,
  created: `2026-11-0${id.length % 9}T00:00:00Z`, run_id,
  metrics: map === null ? null : { map50: map, map50_95: map, precision: 0, recall: 0 },
  source: run_id ? 'run' : 'file', ...extra,
});
const ctx = (m: Model) => scoreContext(m, runs, datasets);

describe('scoreSummary', () => {
  const val = ctx(model('a', 'r_fast', 0.6));
  const train = ctx(model('b', 'r_mini', 0.7));
  const imported = ctx(model('c', null, 0.7));
  const published = ctx(model('d', null, 0.3, { source: 'published' }));

  it('resolves scoreContext without inferring unknown splits and preserves removed dataset names', () => {
    expect(val).toEqual({ kind: 'run', datasetId: 'ds_fasteners', datasetName: 'fasteners', split: 'val' });
    expect(train).toEqual({ kind: 'run', datasetId: 'ds_fasteners_mini', datasetName: 'fasteners-mini', split: 'train' });
    expect([imported.split, imported.kind, published.kind]).toEqual([null, 'imported', 'published']);
    expect(ctx(model('e', 'r_gone', 0.5))).toEqual({ kind: 'run', datasetId: 'ds_deleted', datasetName: null, split: null });
    expect(ctx(model('f', 'r_unknown', 0.5))).toEqual({ kind: 'run', datasetId: null, datasetName: null, split: null });
    expect(ctx(model('g', 'r_removed', 0.5))).toEqual({ kind: 'run', datasetId: 'ds_removed', datasetName: 'bolts', split: null });
  });

  it('tags non-validation scores and keys comparable vs unranked groups', () => {
    expect(scoreTag(val)).toBeNull();
    for (const c of [train, imported, published, { kind: 'run', datasetId: 'ds_x', datasetName: 'x', split: null } as ScoreContext]) expect(scoreTag(c)).not.toBeNull();
    expect([rankKey(val), rankKey(train)]).toEqual(['ds_fasteners:val', 'ds_fasteners_mini:train']);
    expect([imported, published, ctx(model('e', 'r_gone', 0.5))].map(rankKey)).toEqual([null, null, null]);
    expect([groupKey(imported), groupKey(published)]).toEqual(['~imported', '~published']);
  });

  it('ranks within dataset+split, separates unranked weights, breaks ties by created, and orders modelChoices', () => {
    const list = [
      model('mini-n', null, 0.701), model('fast-a', 'r_fast', 0.6), model('mini-run', 'r_mini', 0.74),
      model('shapes-s', 'r_shapes', 0.854), model('fast-b', 'r_fast2', 0.604), model('coco', null, 0.314, { source: 'published' }),
    ];
    const r = rankByContext(list, ctx, (m) => m.metrics?.map50_95, (m) => m.created);
    expect(r.groups.map((g) => [g.key, g.items.map((m) => m.id)])).toEqual([
      ['ds_fasteners:val', ['fast-b', 'fast-a']],
      ['ds_fasteners_mini:train', ['mini-run']],
      ['ds_shapes:val', ['shapes-s']],
    ]);
    expect(r.unranked.map((m) => m.id)).toEqual(['mini-n', 'coco']);

    const tie = rankByContext([model('fast-zz', 'r_fast', 0.6), model('fast-a', 'r_fast', 0.6)], ctx, (m) => m.metrics?.map50_95, (m) => m.created);
    expect(tie.groups[0]!.items.map((m) => m.id)).toEqual(['fast-a', 'fast-zz']);

    const choices = modelChoices([model('mini-n', null, 0.701), model('fast-a', 'r_fast', 0.6), model('mini-run', 'r_mini', 0.74)], ctx);
    expect(choices.map((x) => x.short)).toEqual(['fast-a', 'mini-run', 'mini-n']);
  });
});
