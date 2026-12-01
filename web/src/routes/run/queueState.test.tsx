// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import type { Run, SystemInfo } from '$lib/api/types';
import { queueState } from './queueState';
import { createDomEnv, makeConfig, until } from './testHelpers';

const env = createDomEnv();
afterEach(() => env.teardown());

const queued = (id: string, place: number, seed: number) =>
  ({ id, name: id, status: 'queued', queue_position: place, config: makeConfig({ name: 'a', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 30, device: 'auto', seed }) }) as unknown as Run;

describe('queueState', () => {
  it('omits inexact seeds when estimating runs ahead in the queue', async () => {
    const api = new MockApi('normal', 0);
    const estimate = vi.spyOn(api, 'estimateRun');
    hub.api = api;
    hub.mode = 'mock';
    const runs = [queued('run_front', 1, 18446744073709551615), queued('run_exact', 2, 9007199254740991), queued('run_me', 3, 0)];
    env.mount(() => {
      const others = new Resource(async () => runs);
      const system = new Resource(async () => ({ features: ['queue_control', 'run_estimate'] }) as unknown as SystemInfo);
      queueState({ run: () => runs[2], live: new LiveRun(() => null), others, system });
      return <span />;
    });
    await until(() => estimate.mock.calls.length === 2, '2 estimates');
    const sent = estimate.mock.calls.map((c) => c[0]);
    expect(sent.map((b) => b.name)).toEqual(['run_front', 'run_exact']);
    expect('seed' in sent[0]!).toBe(false);
    expect(sent[1]!.seed).toBe(9007199254740991);
  });
});
