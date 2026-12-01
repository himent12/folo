// @vitest-environment happy-dom
// AddEntryDialog Web Worker offloading: parsing, benchImages coordination, stale reply guards, navigation guards, and worker termination.
import { flush as flushSync } from 'fw';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { BenchImagePage } from '$lib/api/types';
import { createExternalWorkerHandler, dispatchExternalWorkerMessage, type ExternalWorkerRequest, type ExternalWorkerResponse } from '$lib/bench/externalWorker';
import { router } from '$lib/router';
import { clickBtn, deferred, dlg, mountAddEntry, q, selectFile, submitForm, until, useBenchDom } from './testHelpers';

interface RecordedWorker {
  posted: ExternalWorkerRequest[];
  terminated: boolean;
  deliver: (res: ExternalWorkerResponse) => void;
  runAndDeliver: () => Promise<void>;
  enableAutoAnswer: () => void;
}

const env = useBenchDom();
let spawned: RecordedWorker[];

beforeEach(() => {
  spawned = [];
  class StubWorker {
    readonly listeners = new Map<string, Set<(ev: unknown) => void>>();
    readonly handler = createExternalWorkerHandler();
    readonly rec: RecordedWorker;
    autoAnswer = false;
    constructor() {
      const rec: RecordedWorker = {
        posted: [], terminated: false,
        deliver: (res) => { for (const fn of [...(this.listeners.get('message') ?? [])]) fn({ data: res }); },
        runAndDeliver: async () => {
          const req = rec.posted.at(-1);
          if (req) await dispatchExternalWorkerMessage({ postMessage: (res) => rec.deliver(res) }, this.handler, req);
        },
        enableAutoAnswer: () => { this.autoAnswer = true; },
      };
      spawned.push((this.rec = rec));
    }
    postMessage(req: ExternalWorkerRequest) {
      this.rec.posted.push(req);
      if (this.autoAnswer) void dispatchExternalWorkerMessage({ postMessage: (res) => this.rec.deliver(res) }, this.handler, req);
    }
    terminate() { this.rec.terminated = true; }
    addEventListener(type: string, fn: (ev: unknown) => void) { (this.listeners.get(type) ?? this.listeners.set(type, new Set()).get(type)!).add(fn); }
    removeEventListener(type: string, fn: (ev: unknown) => void) { this.listeners.get(type)?.delete(fn); }
  }
  vi.stubGlobal('Worker', StubWorker);
});

const mountDialog = (interceptBenchImages?: (id: string) => Promise<BenchImagePage>) =>
  mountAddEntry(env, { kind: 'external', benchId: 'bn_9f03', interceptBenchImages, settleAfter: false });

async function validateFile(json: string, name: string) {
  const prev = spawned.length;
  selectFile(new File([json], name, { type: 'application/json' }));
  const worker = await until(() => spawned[prev], 'worker spawned');
  await worker.runAndDeliver();
  await until(() => q('.f-state.ok'), 'validated state');
  return worker;
}

describe('AddEntryDialog worker offloading', () => {
  it('parses in a Worker, submits through the worker session, and terminates on close, re-upload, and unmount', async () => {
    const { validJson, onstarted } = await mountDialog();
    selectFile(new File([validJson], 'worker-model-predictions.json', { type: 'application/json' }));
    const worker = await until(() => spawned[0], 'first worker spawned');
    expect([worker.terminated, Boolean(q('.f-state.busy'))]).toEqual([false, true]);

    await worker.runAndDeliver();
    await until(() => q('.f-state.ok'), 'validation summary shown');
    expect([q<HTMLInputElement>('input[id$="-name"]').value, worker.terminated]).toEqual(['worker-model', false]);
    worker.enableAutoAnswer();
    submitForm();
    await until(() => onstarted.mock.calls.length > 0, 'entry submitted');
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'worker-model' }));
    expect(worker.terminated).toBe(true);

    spawned = [];
    const { isOpen } = await mountDialog();
    selectFile(new File([validJson], 'first-predictions.json', { type: 'application/json' }));
    const w1 = await until(() => spawned[0], 'worker #1');
    selectFile(new File([JSON.stringify({ predictions: [{ image: '1', boxes: [{ class: 99, x1: 0, y1: 0, x2: 4, y2: 4 }] }] })], 'second-predictions.json', { type: 'application/json' }));
    const w2 = await until(() => spawned[1], 'worker #2');
    expect([w1.terminated, w2.terminated]).toEqual([true, false]);

    w1.deliver({ type: 'parsed', id: 1, ok: true, summary: { images: 2, conditions: [], missing: [], boxes: 1, scores: true }, totalRecords: 2, partsCount: 0 });
    flushSync();
    expect([q('.f-state.ok'), Boolean(q('.f-state.busy'))]).toEqual([null, true]);
    isOpen.set(false);
    flushSync();
    expect(w2.terminated).toBe(true);

    spawned = [];
    await mountDialog();
    const w3 = await validateFile(validJson, 'unmount.json');
    expect(w3.terminated).toBe(false);
    env.unmount();
    expect(w3.terminated).toBe(true);
  });

  it('waits for an in-flight benchImages request before validating, and still validates if benchImages fails', async () => {
    const gate = deferred<BenchImagePage>();
    const { imagesPage } = await mountDialog(() => gate.promise);
    selectFile(new File([JSON.stringify([{ image: 'unknown-img-id', boxes: [] }])], 'early.json', { type: 'application/json' }));
    await until(() => q('.f-state.busy'), 'reading state');
    expect(spawned).toHaveLength(0);

    gate.resolve(imagesPage);
    const worker = await until(() => spawned[0], 'worker after benchImages');
    expect(worker.posted[0]?.type === 'parse' && worker.posted[0].ctx.imageIds).toEqual(imagesPage.images.map((i) => i.id));
    await worker.runAndDeliver();
    expect((await until(() => q('.f-state.bad'), 'unknown image rejected')).textContent).toMatch(/has no image "unknown-img-id"/);

    spawned = [];
    const { validJson } = await mountDialog(() => Promise.reject(new Error('offline')));
    selectFile(new File([validJson], 'partial.json', { type: 'application/json' }));
    const wPartial = await until(() => spawned[0], 'worker with null imageIds');
    expect(wPartial.posted[0]?.type === 'parse' && wPartial.posted[0].ctx.imageIds).toBeNull();
    await wPartial.runAndDeliver();
    await until(() => q('.f-state.ok'), 'partial validation succeeded');
  });

  it('guards navigation while pending or starting, cleans up on Stop and discard, and clears guard before onstarted', async () => {
    router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d1 = await mountDialog();
    const w1 = await validateFile(d1.validJson, 'guarded.json');
    submitForm();
    router.go('/benchmarks/bn_9f03/entries/be_1');
    flushSync();
    expect([router.route.path, d1.isOpen.get()]).toEqual(['/benchmarks/bn_9f03', true]);
    expect(dlg()?.textContent).toContain('Stop sending?');
    clickBtn('Stop and discard', dlg());
    await until(() => !d1.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_1', 'held navigation proceeded');
    expect(w1.terminated).toBe(true);

    router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d2 = await mountDialog();
    const w2 = await validateFile(d2.validJson, 'inflight-start.json');
    const realStart = hub.api.startBenchEntry.bind(hub.api);
    let startCalled = false;
    const gate = deferred();
    vi.spyOn(hub.api, 'startBenchEntry').mockImplementationOnce(async (id, req) => ((startCalled = true), await gate.promise, realStart(id, req)));
    const delSpy = vi.spyOn(hub.api, 'deleteBenchEntry');
    w2.enableAutoAnswer();
    submitForm();
    await until(() => startCalled, 'startBenchEntry in flight');
    router.go('/benchmarks/bn_9f03/entries/be_2');
    flushSync();
    expect(router.route.path).toBe('/benchmarks/bn_9f03');
    expect(dlg()?.textContent).toContain('Stop sending?');
    clickBtn('Stop and discard', dlg());
    gate.resolve();
    await until(() => !d2.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_2', 'deleted entry and resumed navigation');
    expect([delSpy.mock.calls.length, d2.onstarted.mock.calls.length]).toEqual([1, 0]);

    router.go('/benchmarks/bn_9f03?tab=conditions&add=external', { replace: true });
    const d3 = await mountDialog();
    d3.onstarted.mockImplementation(() => router.go('/benchmarks/bn_9f03', { replace: true }));
    const w3 = await validateFile(d3.validJson, 'conditions-tab.json');
    w3.enableAutoAnswer();
    submitForm();
    await until(() => !d3.isOpen.get() && d3.onstarted.mock.calls.length === 1, 'upload completed');
    flushSync();
    expect([router.route.path, router.route.query.get('tab'), dlg()]).toEqual(['/benchmarks/bn_9f03', null, null]);
  });
});
