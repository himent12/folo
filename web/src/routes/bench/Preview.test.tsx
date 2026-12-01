// @vitest-environment happy-dom
// Distance truth and initial image load failure recovery in Preview.
import { signal } from 'fw';
import { expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { BenchImagesQuery } from '$lib/api/types';
import Preview from './Preview';
import { button, settle, text, useBenchDom } from './testHelpers';

vi.mock('$lib/detect/DetectionView', async () => {
  const { effect } = await import('fw');
  return {
    default: (p: { truth?: unknown[] }) => {
      const el = document.createElement('div');
      el.className = 'dv';
      effect(() => { el.dataset.truth = JSON.stringify(p.truth ?? []); });
      return el;
    },
  };
});

const env = useBenchDom();
const truth = (side: 'plain' | 'changed') => document.querySelector<HTMLElement>(`.stage .side.${side} .dv`)?.dataset.truth;

async function setupPreview(shouldFail: (q?: BenchImagesQuery) => boolean) {
  const [bench, catalog] = await Promise.all([hub.api.bench('bn_9f03'), hub.api.benchCatalog()]);
  vi.spyOn(hub.api, 'benchImageUrl').mockImplementation(async (_b, im, o) => `blob:${im}/${o?.condition ?? ''}`);
  const real = hub.api.benchImages.bind(hub.api);
  const list = vi.spyOn(hub.api, 'benchImages').mockImplementation(async (id, q) => {
    if (shouldFail(q)) throw new ApiError(200, 'bad_response', 'The server sent an answer of an unexpected shape (no page of images).');
    return real(id, q);
  });
  return { bench, catalog, real, list };
}

it('recovers from distance truth failure and initial image list failure without stale boxes', async () => {
  let failTruth = false;
  const { bench, catalog, real, list } = await setupPreview((q) => failTruth && q?.condition === 'distance');
  const cond = signal('haze');
  env.mount(() => <Preview bench={bench} catalog={catalog} bind:condition={cond} />);
  await settle();
  const plain = truth('plain');
  expect(JSON.parse(plain!).length).toBeGreaterThan(0);
  expect(truth('changed')).toBe(plain);

  failTruth = true; cond.set('distance'); await settle();
  expect(truth('changed')).toBe('[]');
  expect(text(env.target)).toMatch(/Could not load the boxes under/);
  const retry = button(/Retry|Try again/, env.target)!;
  expect(retry).toBeDefined();

  failTruth = false;
  const calls = list.mock.calls.length;
  retry.click(); await settle();
  expect(list.mock.calls.length).toBe(calls + 1);
  expect(text(env.target)).not.toMatch(/Could not load the boxes under/);
  const far = (await real(bench.id, { offset: 0, limit: 1, condition: 'distance', severity: 3 })).images[0]!.boxes;
  expect(truth('changed')).toBe(JSON.stringify(far));
  expect(truth('changed')).not.toBe(plain);

  env.resetSubcase();
  let failInit = true;
  const init = await setupPreview(() => failInit);
  env.mount(() => <Preview bench={init.bench} catalog={init.catalog} condition="haze" />);
  await settle();
  expect(text(env.target)).toMatch(/Could not load the images/);
  const retryInit = button(/Retry|Try again/, env.target)!;
  expect(retryInit).toBeDefined();
  failInit = false;
  const initCalls = init.list.mock.calls.length;
  retryInit.click(); await settle();
  expect(init.list.mock.calls.length).toBeGreaterThan(initCalls);
  expect(text(env.target)).not.toMatch(/Could not load the images/);
  expect(JSON.parse(truth('plain')!).length).toBeGreaterThan(0);
});
