// @vitest-environment happy-dom
// A short run watched from queued to completed (issue #327): never claims it ended before validation while its
// final history and samples are on their way; still says so when it truly ended before its first validation.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { RunEventHandlers } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Epoch, Run as RunT, RunMetrics, Step } from '$lib/api/types';
import Run from './Run';
import {
  deferred,
  openRoute,
  q,
  qa,
  stubAnimationFrames,
  teardownRoute,
  until,
} from './routeTestHarness.testing';

const NEVER = /ended before its first|not validated/;
let af: ReturnType<typeof stubAnimationFrames>;

beforeEach(() => { af = stubAnimationFrames(); });
afterEach(teardownRoute);

async function watch() {
  const api = new MockApi('normal', 0);
  const done = (await api.runs()).find((r) => r.status === 'completed')!;
  const mh = await api.runMetrics(done.id);
  const steps: Step[] = [1, 2, 3, 4].map((n) => ({ ...mh.steps[n - 1]!, epoch: 1, step: n, steps_per_epoch: 4, epochs: 1 }));
  const epoch: Epoch = { ...mh.epochs[0]!, epoch: 1 };
  let server: RunT = { ...done, status: 'queued', epochs: 1, epoch: 0, step: 0, steps_per_epoch: 0, best: null, model_id: null, started: null, finished: null, queue_position: 1, eta_s: null };
  let metrics: () => Promise<RunMetrics> = () => Promise.resolve({ steps: [], epochs: [] });
  let handlers: RunEventHandlers = {};
  api.run = async () => server;
  api.runMetrics = () => metrics();
  api.runLogs = async () => ({ lines: [] });
  api.runEvents = (_id, h) => ((handlers = h), () => {});

  const { target } = openRoute(`/runs/${done.id}`, () => <Run />, { api, syncHistory: false, flush: false });
  const wait = (cond: () => boolean) => until(() => (af.runFrames(), flushSync(), cond()), 'run state');
  await wait(() => !!q('.waiting', target));

  const end = (status: 'completed' | 'failed', validated: boolean) => {
    server = { ...server, status: 'running', queue_position: null, started: '2026-11-19T07:53:25Z', steps_per_epoch: 4 };
    handlers.status?.({ status: 'running', error: null, steps_per_epoch: 4, epochs: 1 });
    for (const s of steps) handlers.step?.(s);
    af.runFrames();
    flushSync();
    if (validated) handlers.epoch?.(epoch);
    const finished = '2026-11-19T07:53:26Z';
    server = status === 'completed'
      ? { ...server, status, step: 4, epoch: 1, best: { epoch: 1, map50_95: epoch.val.map50_95 }, model_id: done.model_id, finished, eta_s: null }
      : { ...server, status, step: 4, epoch: 1, error: 'boom', finished, eta_s: null };
    handlers.status?.({ status, error: status === 'failed' ? 'boom' : null });
    flushSync();
  };

  return {
    target,
    steps,
    epoch,
    end,
    wait,
    text: () => target.textContent ?? '',
    answer: (m: () => Promise<RunMetrics>) => (metrics = m),
    stream: () => handlers,
    serve: (r: Partial<RunT>) => (server = { ...server, ...r }),
  };
}

describe('a run watched to its end while its results arrive (issue #327)', () => {
  it('shows the epoch the stream delivered with the end, never "it ended before its first epoch finished"', async () => {
    const w = await watch();
    const final = deferred<RunMetrics>();
    w.answer(() => final.promise);
    w.end('completed', true);
    expect(w.text()).toContain('Completed');
    expect(w.text()).not.toMatch(NEVER);
    expect(q('#chart-map', w.target)?.textContent).toContain('Latest · ep 1');
    expect(q('#per-class', w.target)?.textContent).toContain('epoch 1');
    final.resolve({ steps: w.steps, epochs: [w.epoch] });
    await w.wait(() => w.text().includes('Latest (epoch 1)'));
    expect(w.text()).not.toMatch(NEVER);
  });

  it('holds the per-epoch panels as loading when the stream missed the epoch, until the final history brings it', async () => {
    const w = await watch();
    const final = deferred<RunMetrics>();
    w.answer(() => final.promise);
    w.end('completed', false);
    expect(w.text()).not.toMatch(NEVER);
    expect(w.text()).not.toContain('Waiting for the first validation');
    expect(w.text()).not.toContain('appear after the first validation');
    expect([q('#chart-map .cs', w.target), q('#per-class .sk', w.target), q('#samples .cell-sk', w.target)].every(Boolean)).toBe(true);
    final.resolve({ steps: w.steps, epochs: [w.epoch] });
    await w.wait(() => (q('#chart-map', w.target)?.textContent ?? '').includes('Latest · ep 1'));
    expect(w.text()).not.toMatch(NEVER);
    expect([q('#per-class .sk', w.target), q('#chart-map .cs', w.target)]).toEqual([null, null]);
  });

  it('holds them as loading on reconnect when history lags behind the completed epoch, then retries to final', async () => {
    const w = await watch();
    const h = w.stream();
    w.serve({ status: 'running', queue_position: null, started: '2026-11-19T07:53:25Z', steps_per_epoch: 4 });
    h.status?.({ status: 'running', error: null, steps_per_epoch: 4, epochs: 1 });
    for (const s of w.steps) h.step?.(s);
    w.serve({ status: 'completed', step: 4, epoch: 1, best: { epoch: 1, map50_95: w.epoch.val.map50_95 }, finished: '2026-11-19T07:53:26Z', eta_s: null });
    let asked = 0;
    w.answer(() => Promise.resolve({ steps: w.steps, epochs: asked++ ? [w.epoch] : [] }));
    h.reconnect?.();
    await w.wait(() => w.text().includes('Completed'));
    expect(w.text()).not.toMatch(NEVER);
    expect(q('#per-class .sk', w.target)).not.toBeNull();
    await w.wait(() => (q('#chart-map', w.target)?.textContent ?? '').includes('Latest · ep 1'));
    expect(w.text()).not.toMatch(NEVER);

    // Multi-epoch lagging history (epoch 1 returned while run completed at epoch 3) never calls epoch 1 final.
    const w2 = await watch();
    const h2 = w2.stream();
    const at = (ep: number, map50_95: number): Epoch => ({ ...w2.epoch, epoch: ep, val: { ...w2.epoch.val, map50_95 } });
    const all = [at(1, 0.12), at(2, 0.4), at(3, 0.72)];
    w2.serve({ status: 'running', queue_position: null, started: '2026-11-19T07:53:25Z', steps_per_epoch: 4, epochs: 3 });
    h2.status?.({ status: 'running', error: null, steps_per_epoch: 4, epochs: 3 });
    w2.serve({ status: 'completed', step: 12, epoch: 3, best: { epoch: 3, map50_95: 0.72 }, finished: '2026-11-19T07:53:26Z', eta_s: null });
    const rest = deferred<RunMetrics>();
    let asked2 = 0;
    w2.answer(() => (asked2++ ? rest.promise : Promise.resolve({ steps: w2.steps, epochs: all.slice(0, 1) })));
    h2.reconnect?.();
    await w2.wait(() => w2.text().includes('Completed') && asked2 === 1);
    const kpis = () => q('.kpis', w2.target)?.textContent ?? '';
    expect(kpis()).not.toContain('· final');
    expect(kpis()).not.toContain('0.120');
    expect([q('#chart-map .cs', w2.target), q('#per-class .sk', w2.target), q('#samples .cell-sk', w2.target)].every(Boolean)).toBe(true);
    await w2.wait(() => asked2 === 2);
    rest.resolve({ steps: w2.steps, epochs: all });
    await w2.wait(() => kpis().includes('mAP50-95 · final'));
    expect(kpis()).toContain('0.720');
    expect(q('#chart-map', w2.target)?.textContent).toContain('Latest · ep 3');
    expect(q('#per-class .sk', w2.target)).toBeNull();
  });

  it('shows Retry when final history fails, and still reports unvalidated on a run that truly failed in epoch 1', async () => {
    const w = await watch();
    w.answer(() => Promise.reject(new Error('Boom.')));
    w.end('completed', false);
    await w.wait(() => w.text().includes("Could not load this run's metrics"));
    expect(w.text()).not.toMatch(NEVER);
    expect(qa('button', w.target).filter((b) => b.textContent?.trim() === 'Retry')).toHaveLength(1);

    const w2 = await watch();
    w2.answer(() => Promise.resolve({ steps: w2.steps, epochs: [] }));
    w2.end('failed', false);
    await w2.wait(() => (q('#samples', w2.target)?.textContent ?? '').includes('No samples: it ended before its first validation.'));
    expect(q('.kpis', w2.target)?.textContent).toContain('not validated');
    expect(q('#per-class', w2.target)?.textContent).toContain('No per-class results: it ended before its first validation.');
  });
});
