// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ListedDataset } from '../../routes/datasets/problem';
import { followedDatasets } from './datasetReads';
import { hub } from './index';
import type { Resource } from './resource';
import { root, saveHub, teardownApi, tick } from './testHelpers.testing';

function server() {
  const s = {
    ids: ['a', 'b'],
    fail: false,
    lists: 0,
    stats: 0,
    datasets: () => {
      s.lists++;
      const [ids, fail] = [[...s.ids], s.fail];
      return new Promise((ok, no) => setTimeout(() => (fail ? no(new Error('offline')) : ok(ids.map((id) => ({ id, name: id })))), 10));
    },
    dataset: (id: string) => (s.stats++, new Promise((ok) => setTimeout(() => ok({ id, name: id, splits: { train: 1, val: 0, test: 0 } }), 10))),
  };
  return s;
}

const ids = (r: Resource<ListedDataset[]>) => r.data?.map((d) => d.id);

describe('followedDatasets', () => {
  let s: ReturnType<typeof server>;

  beforeEach(() => {
    saveHub();
    vi.useFakeTimers();
    hub.mode = 'mock';
    s = server();
    hub.api = s as never;
  });
  afterEach(teardownApi);

  async function follow(): Promise<Resource<ListedDataset[]>> {
    let r!: Resource<ListedDataset[]>;
    root(() => (r = followedDatasets(1000)));
    flushSync();
    await tick(50);
    expect(ids(r)).toEqual(['a', 'b']);
    return r;
  }

  it('tries a failed re-read again at the next list answer, not in a loop', async () => {
    const r = await follow();
    s.ids = ['a'];
    await tick(955);
    s.fail = true;
    const before = s.lists;
    await tick(3000);
    expect(s.lists - before).toBeLessThanOrEqual(4);
    expect(ids(r)).toEqual(['a', 'b']);
    s.fail = false;
    await tick(1100);
    expect(ids(r)).toEqual(['a']);
  });

  it('does not re-read when the stats are newer than the list (a refresh before the poll)', async () => {
    const r = await follow();
    s.ids = ['a'];
    const done = r.refresh();
    await tick(30);
    await done;
    flushSync();
    expect(ids(r)).toEqual(['a']);
    const stats = s.stats;
    await tick(900);
    expect(s.stats).toBe(stats);
    await tick(1100);
    expect(s.stats).toBe(stats);
  });

  it('re-reads the stats once when a dataset is added', async () => {
    const r = await follow();
    const stats = s.stats;
    s.ids = ['a', 'b', 'c'];
    await tick(1100);
    expect([ids(r), s.stats - stats]).toEqual([['a', 'b', 'c'], 3]);
    await tick(3000);
    expect(s.stats - stats).toBe(3);
  });
});
