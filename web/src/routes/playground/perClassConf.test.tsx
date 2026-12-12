// @vitest-environment happy-dom
// Unit & integration tests for Playground per-class confidence thresholds (JSON import/export, client-side
// filtering, candidate floor refreshes, batch QA, compare summary, ByteTrack tracking, session restore,
// ResultsPanel empty state) and browser INT8 precision / fallback / local-weights handling.
import { createRoot, effect, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Prediction } from '$lib/api/types';
import { filterDetections } from '$lib/detect/nms';
import { BrowserEngine } from '$lib/inference/browser';
import Playground from '../Playground';
import { useInferenceOptions } from './InferenceOptions';
import { exportThresholdsJson, mapPerClassConfToClasses, parseThresholdsJson, type PerClassConfMap } from './perClassConf';
import { areDefaultThresholds } from './playgroundState';
import {
  ask,
  askAllWhenCut,
  askWithFloors,
  browserWeightsFormat,
  FETCH,
  loosePerClassFloor,
  needsCandidateRefresh,
  needsPerClassFloorRefresh,
  recordFetchedFloors,
  serverFetchConf,
  useSinglePredict,
} from './predict';
import ResultsPanel from './ResultsPanel';
import { session } from './session';
import {
  btn,
  cleanupPlayground,
  click,
  clickTab,
  makeBatchItem,
  makeBatchSessionInput,
  makeBox,
  makeDeferred,
  makeDetectorInfo,
  makeFakeWasm,
  makeFileSource,
  makePred,
  makeSinglePredictInput,
  makeTrackingInput,
  mountPlaygroundView,
  mountView,
  openPlaygroundSample,
  q,
  qa,
  setInput,
  until,
} from './testHelpers';
import { PlaygroundTiming } from './TimingBar';
import { batchQaCounts, buildBatchCsvRows, buildBatchJson, filterBatchBoxes, useBatchSession } from './useBatchSession';
import { comparePredictionJson, summarizeComparison } from './useCompare';
import { useTracking } from './useTracking';

const pg = () => <Playground />;

afterEach(cleanupPlayground);

describe('perClassConf JSON import/export, Batch QA, Compare, and BrowserEngine wiring', () => {
  const classes = ['person', 'bicycle', 'car'];
  const pred = makePred([makeBox(0, 'circle', 0.55), makeBox(1, 'square', 0.35, 80, 80, 120, 120)]);

  it('imports #802 ThresholdCalibration, wrapped folo val, numeric/name maps, round-trips export, and rejects invalid inputs', () => {
    const cal = JSON.stringify({
      global: { best_conf: 0.4, best_f1: 0.78, precision: 0.82, recall: 0.74 },
      per_class: [
        { class: 0, best_conf: 0.25, best_f1: 0.85, precision: 0.86, recall: 0.84, truths: 20, preds: 19 },
        { class: 2, best_conf: 0.65, best_f1: 0.91, precision: 0.92, recall: 0.9, truths: 15, preds: 15 },
      ],
      macro_f1: 0.88,
    });
    expect(parseThresholdsJson(cal, classes)).toEqual({ ok: true, globalConf: 0.4, perClassConf: { 0: 0.25, 2: 0.65 }, confInclusive: true, appliedCount: 2, warnings: [] });
    const mixed = JSON.parse(cal);
    mixed.per_class[1].best_f1 = 0;
    expect(parseThresholdsJson(JSON.stringify(mixed), classes)).toMatchObject({ ok: true, globalConf: 0.4, appliedCount: 1, perClassConf: { 0: 0.25 } });
    const wrapped = parseThresholdsJson(JSON.stringify({ map50: 0.82, thresholds: JSON.parse(cal) }), classes);
    expect(wrapped.ok && wrapped.perClassConf).toEqual({ 0: 0.25, 2: 0.65 });

    const exported = exportThresholdsJson(0.4, { 0: 0.25, 2: 0.65 }, classes);
    expect(exported).toEqual({ schema: 'folo.thresholds.v1', global: { best_conf: 0.4 }, per_class: [{ class: 0, name: 'person', best_conf: 0.25 }, { class: 2, name: 'car', best_conf: 0.65 }] });
    const reimported = parseThresholdsJson(JSON.stringify(exported), classes);
    expect(reimported.ok && [reimported.globalConf, reimported.perClassConf]).toEqual([0.4, { 0: 0.25, 2: 0.65 }]);

    const extreme = parseThresholdsJson(JSON.stringify({ global: { best_conf: 0.005 }, per_class: [{ class: 0, best_conf: 0.985 }] }), classes);
    expect(extreme.ok && [extreme.globalConf, extreme.perClassConf]).toEqual([0.005, { 0: 0.985 }]);

    const valMetricsOnly = parseThresholdsJson(JSON.stringify({ best_f1_conf: 0.37, per_class: [{ class: 0, name: 'person', ap50: 0.88, ap50_95: 0.61 }] }), classes);
    expect(valMetricsOnly).toMatchObject({ ok: true, globalConf: 0.37, perClassConf: {} });
    if (valMetricsOnly.ok) expect(valMetricsOnly.warnings[0]).toContain('best_f1_conf');

    expect(parseThresholdsJson('{"0": 0.4, "2": 0.72}', classes)).toEqual({ ok: true, globalConf: null, perClassConf: { 0: 0.4, 2: 0.72 }, confInclusive: true, appliedCount: 2, warnings: [] });
    expect(parseThresholdsJson('{"person": 0.35, "Car": 0.8}', classes)).toEqual({ ok: true, globalConf: null, perClassConf: { 0: 0.35, 2: 0.8 }, confInclusive: true, appliedCount: 2, warnings: [] });
    expect(parseThresholdsJson('{"person": 0.3, "4294967296": 0.5}', classes)).toEqual({
      ok: true, globalConf: null, perClassConf: { 0: 0.3 }, confInclusive: true, appliedCount: 1, warnings: ['Skipped unknown class: 4294967296.'],
    });
    for (const bad of ['{"0": 1.2}', '{"-1": 0.5}', '{"unknown_cls": 0.5}', '{"0": 0.4, "person": 0.6}', '{"per_class":[{"class":0,"best_conf":0.4},{"class":0,"best_conf":0.5}]}']) {
      expect(parseThresholdsJson(bad, classes).ok).toBe(false);
    }
    expect(mapPerClassConfToClasses({ 0: 0.4, 2: 0.8 }, ['circle', 'square', 'triangle'], ['triangle', 'circle', 'star'])).toEqual({ 0: 0.8, 1: 0.4 });
    expect([areDefaultThresholds(0.25, 0.7, 300, false, { 0: 0.4 }), areDefaultThresholds(0.25, 0.7, 300, false, {})]).toEqual([false, true]);
  });

  it('reflects per-class thresholds in batch QA/CSV/JSON, compare JSON, and BrowserEngine ask() wiring', async () => {
    const item = makeBatchItem({ id: 'b1', name: 'frame1.jpg', pred, predKey: 'm1|server', status: 'done' });
    const filter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, perClassConf: { 0: 0.7, 1: 0.3 } };
    expect(filterBatchBoxes(pred, filter, new Set()).map((b) => b.name)).toEqual(['square']);
    const qaRes = batchQaCounts([item], filter, new Set(), ['circle', 'square']);
    expect([qaRes.withDetections, qaRes.byClass.map((c) => [c.name, c.boxCount]), buildBatchCsvRows({ items: [item], filter, hidden: new Set() }).length]).toEqual([1, [['square', 1]], 1]);

    const json = buildBatchJson({ items: [item], modelId: 'm1', modelName: 'shapes-n', runOn: 'server', filter, hidden: new Set(), classes: ['circle', 'square'] });
    expect(json.filter).toMatchObject({ conf: 0.25, per_class_conf: { '0': 0.7, '1': 0.3 } });
    expect(json.images[0]!.boxes.map((b) => b.name)).toEqual(['square']);

    const boxesA = filterBatchBoxes(pred, filter, new Set());
    const cmpJson = comparePredictionJson({
      view: 'side-by-side', predA: pred, predB: pred, hasResultA: true, hasResultB: true, boxesA, boxesB: pred.boxes,
      modelAName: 'A', modelBName: 'B', runOnA: 'server', runOnB: 'server', o2oA: false, o2oB: false,
      filter: { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.7, 1: 0.3 } },
      summary: summarizeComparison({ boxesA, boxesB: pred.boxes, predA: pred, predB: pred }),
    });
    expect(cmpJson?.filter).toMatchObject({ per_class_conf: { '0': 0.7, '1': 0.3 } });
    expect(cmpJson?.comparison.class_diff?.only_b).toEqual(['circle']);

    expect([
      browserWeightsFormat('cpu', 'auto'), browserWeightsFormat('cpu', 'int8'), browserWeightsFormat('cpu', 'f32'),
      browserWeightsFormat('cpu', 'f16'), browserWeightsFormat('webgpu', 'auto'), browserWeightsFormat('webgpu', 'int8'),
    ]).toEqual(['stored', 'stored', 'f16', 'f16', 'f16', 'f16']);

    const api = new MockApi('normal', 0);
    Object.defineProperty(api, 'mock', { value: false });
    const tagFormats: (string | undefined)[] = [], weightFormats: (string | undefined)[] = [];
    api.modelWeightsTag = async (_id, _sig, fmt) => (tagFormats.push(fmt), `"etag-${fmt}"`);
    api.modelWeights = async (_id, _sig, fmt) => (weightFormats.push(fmt), new ArrayBuffer(16));

    const wasm = makeFakeWasm({ detect: ({ backend, modelId }) => ({ ...pred, model_id: modelId, backend }) });
    const engine = wasm.makeEngine(), src = makeFileSource('a.png', { width: 1, height: 1 });
    await ask({ api, engine, model: 'm1', source: src, on: 'cpu', file: null, options: FETCH, perClassConf: { 0: 0.6 }, confInclusive: true, precision: 'int8', signal: new AbortController().signal });
    expect([wasm.detectOpts, engine.info?.precision]).toEqual([[{ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.6 }, confInclusive: true }], 'int8']);
    await ask({ api, engine, model: 'm1', source: src, on: 'webgpu', file: null, options: FETCH, precision: 'auto', signal: new AbortController().signal });
    expect([tagFormats, weightFormats]).toEqual([['stored', undefined], ['stored', undefined]]);
  });
});

describe('Playground candidate floors, batch refresh, ByteTrack thresholds & browser INT8 precision', () => {
  it('refreshes sub-0.01 candidate floors for single & batch sessions without aborting or replaying failed completions', async () => {
    expect([loosePerClassFloor({ 0: 0.8, 1: 0.005, 2: 0.01 }), loosePerClassFloor({ 0: 0.8 }), serverFetchConf(0.25), serverFetchConf(0)]).toEqual([{ 1: 0.005 }, undefined, 0.01, 0]);
    expect(serverFetchConf(0.005)).toBeLessThan(0.005);

    const serverPred = makePred([makeBox(0, 'circle', 0.5, 0, 0, 10, 10)], { image: { width: 100, height: 100 } });
    recordFetchedFloors(serverPred, 0.01, undefined, false);
    expect([needsPerClassFloorRefresh(serverPred, 0.25, { 0: 0.5 }), needsPerClassFloorRefresh(serverPred, 0.25, { 0: 0.005 })]).toEqual([false, true]);
    expect(needsCandidateRefresh(serverPred, 0.25, { 0: 0.005 }, 'server')?.fetchConf).toBeLessThan(0.005);

    const refreshed = { ...serverPred, boxes: [...serverPred.boxes, makeBox(0, 'circle', 0.005, 20, 20, 30, 30)] };
    recordFetchedFloors(refreshed, serverFetchConf(0.005), undefined, false);
    expect([needsPerClassFloorRefresh(refreshed, 0.25, { 0: 0.005 }), needsPerClassFloorRefresh(refreshed, 0.25, { 0: 0.001 })]).toEqual([false, true]);

    const api = new MockApi('normal', 0), gate = makeDeferred();
    let calls = 0, failNext = false;
    api.predict = async (_input, opts) => {
      calls++;
      if (failNext) throw new Error('server down');
      await gate.promise;
      return { ...refreshed, model_id: opts.model_id };
    };
    hub.api = api; hub.mode = 'live';
    const engine = new BrowserEngine(async () => { throw new Error('unused'); });
    const predSig = signal<Prediction | null>(serverPred), confSig = signal(0.25), pccSig = signal<PerClassConfMap>({ 0: 0.005 }), src = makeFileSource();
    const dispose = createRoot((d) => (askAllWhenCut({
      pred: predSig, conf: () => confSig.get(), perClassConf: () => pccSig.get(), model: () => 'm1',
      source: () => src, runOn: () => 'server', file: () => null, busy: () => false, engine, weightsMissing: () => {},
    }), d));
    flushSync();
    expect(calls).toBe(1);
    confSig.set(0.35); flushSync();
    expect(calls).toBe(1);
    gate.resolve();
    await vi.waitFor(() => expect(predSig.peek()?.boxes).toHaveLength(2));

    failNext = true; pccSig.set({ 0: 0.001 }); flushSync();
    await vi.waitFor(() => expect(calls).toBe(2));
    confSig.set(0.4); flushSync();
    expect(calls).toBe(2);
    dispose();

    const predictConfs: number[] = [];
    api.predict = async (_input, opts) => {
      predictConfs.push(opts.conf ?? 0.01);
      return makePred((opts.conf ?? 0.01) < 0.005 ? [makeBox(0, 'circle', 0.005, 10, 10, 40, 40)] : [], { model_id: opts.model_id, image: { width: 100, height: 100 } });
    };
    const perClassConf = signal<PerClassConfMap>({});
    let batch!: ReturnType<typeof useBatchSession>;
    const disposeB = createRoot((d) => ((batch = useBatchSession(makeBatchSessionInput({ engine, perClassConf }))), d));
    batch.items.set([
      makeBatchItem({ id: '1', name: 'img1.png', url: 'blob:1', width: 100, height: 100 }),
      makeBatchItem({ id: '2', name: 'img2.png', url: 'blob:2', width: 100, height: 100 }),
    ]);
    await batch.runAll();
    expect([predictConfs, batch.canRunAll.get()]).toEqual([[0.01, 0.01], false]);
    batch.setQaFilter({ kind: 'with-detections' }); flushSync();
    expect([batch.canExport.get(), batch.canExportSummary.get()]).toEqual([false, false]);
    perClassConf.set({ 0: 0.005 }); flushSync();
    expect([batch.canRunAll.get(), batch.canExport.get(), batch.canExportSummary.get()]).toEqual([true, true, true]);
    await batch.runAll();
    expect([predictConfs.length, predictConfs[2]! < 0.005, batch.canRunAll.get(), batch.items.peek().every((i) => i.pred?.boxes.length === 1)]).toEqual([4, true, false, true]);
    disposeB(); engine.dispose();
  });

  it('passes only lowMap per-class floors to browser WASM so detections above global conf reappear when a high override is lowered', async () => {
    const api = new MockApi('normal', 0);
    Object.defineProperty(api, 'mock', { value: false });
    api.modelWeightsTag = async () => '"etag-v1"';
    api.modelWeights = async () => new ArrayBuffer(16);
    hub.api = api; hub.mode = 'live';

    const rawBoxes = [
      makeBox(0, 'circle', 0.9, 10, 10, 40, 40),
      makeBox(0, 'circle', 0.5, 60, 10, 90, 40),
      makeBox(1, 'square', 0.005, 10, 60, 40, 90),
    ];
    const wasm = makeFakeWasm({
      detect: ({ backend, modelId, opts }) => makePred(
        filterDetections(rawBoxes, { conf: opts?.conf ?? 0.01, iou: opts?.iou ?? 1, maxDet: opts?.maxDet ?? 1000, perClassConf: opts?.perClassConf }),
        { model_id: modelId, backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu' },
      ),
    });
    const engine = wasm.makeEngine();
    const predSig = signal<Prediction | null>(null);
    const confSig = signal(0.25);
    const pccSig = signal<PerClassConfMap>({ 0: 0.8 });
    const dispose = createRoot((d) => (useSinglePredict(makeSinglePredictInput({
      engine, pred: predSig, conf: confSig, perClassConf: pccSig,
    })), d));
    flushSync();

    await vi.waitFor(() => expect(predSig.peek()).not.toBeNull());
    // High override (0.80 >= FETCH.conf) must NOT be sent to WASM; 0.50 candidate is retained.
    expect(wasm.detectOpts).toEqual([{ conf: 0.01, iou: 1, maxDet: 1000 }]);
    expect(predSig.peek()!.boxes.map((b) => b.score)).toEqual([0.9, 0.5]);

    const visible = () => filterDetections(predSig.peek()!.boxes, { conf: confSig.peek(), iou: 0.7, maxDet: 300, perClassConf: pccSig.peek() }).map((b) => b.score);
    expect(visible()).toEqual([0.9]);

    // Lowering/clearing the high override immediately restores the 0.50 detection with zero extra WASM calls.
    pccSig.set({}); flushSync();
    expect(visible()).toEqual([0.9, 0.5]);
    expect(wasm.detectOpts).toHaveLength(1);
    dispose();

    // Mixed overrides: only sub-0.01 entries (lowMap) go to WASM, keeping the 0.50 candidate for class 0 too.
    const mixed = await askWithFloors({
      engine, model: 'm1', source: makeFileSource('b.png', { width: 10, height: 10 }), on: 'cpu', file: null,
      conf: 0.25, perClassConf: { 0: 0.8, 1: 0.005 }, signal: new AbortController().signal,
    });
    expect(wasm.detectOpts[1]).toEqual({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 1: 0.005 }, confInclusive: true });
    expect(mixed.boxes.map((b) => [b.class, b.score])).toEqual([[0, 0.9], [0, 0.5], [1, 0.005]]);
  });

  it('applies per-class thresholds in ByteTrack tracking (sub-0.01, maxDet gating, and global conf updates on paused frames)', async () => {
    const wasm = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' });
    const predSig = signal<Prediction | null>(null), frameSeq = signal(1), confSig = signal(0.25), maxDetSig = signal(300), pccSig = signal<PerClassConfMap>({ 0: 0.7 });
    let tracking!: ReturnType<typeof useTracking>;
    const dispose = createRoot((d) => ((tracking = useTracking(makeTrackingInput({
      engine: wasm.makeEngine(), mediaMode: () => 'webcam', mediaKey: () => 'webcam:1', frameKey: () => `webcam:1:${frameSeq.get()}`,
      classes: () => ['person', 'car'], pred: () => predSig.get(), conf: () => confSig.get(), perClassConf: () => pccSig.get(), iou: () => 0.7, maxDet: () => maxDetSig.get(),
    }))), d));

    tracking.setEnabled(true); flushSync();
    await vi.waitFor(() => expect(wasm.spy.created).toHaveLength(1));
    expect(wasm.spy.created[0]?.highThresh).toBe(0.25);

    const scores = (i: number) => wasm.spy.updates[i]?.map((b) => Math.round(b.score * 1000));
    predSig.set(makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(0, 'person', 0.85, 100, 0, 150, 50), makeBox(1, 'car', 0.4, 200, 0, 260, 50)]));
    flushSync();
    expect(scores(0)).toEqual([850, 400]);

    frameSeq.set(2); predSig.set(makePred([makeBox(0, 'person', 0.15, 102, 0, 152, 50)])); flushSync();
    expect(scores(1)).toEqual([150]);

    maxDetSig.set(1); pccSig.set({ 0: 0.7, 1: 0.15 }); flushSync();
    await vi.waitFor(() => expect(wasm.spy.created).toHaveLength(2));
    expect(wasm.spy.created[1]?.highThresh).toBe(0.15);
    frameSeq.set(3); predSig.set(makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(1, 'car', 0.2, 200, 0, 260, 50)])); flushSync();
    expect(scores(wasm.spy.updates.length - 1)).toEqual([200]);

    maxDetSig.set(300); pccSig.set({ 1: 0.15 }); flushSync();
    const f4 = makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(1, 'car', 0.2, 200, 0, 260, 50)]);
    frameSeq.set(4); predSig.set(f4); flushSync();
    expect(tracking.boxesFor(f4)?.map((b) => b.class)).toEqual([0, 1]);
    confSig.set(0.8); flushSync();
    expect(tracking.boxesFor(f4)?.map((b) => b.class)).toEqual([1]);

    pccSig.set({ 1: 0.005 }); flushSync();
    await vi.waitFor(() => expect(wasm.spy.created.at(-1)?.highThresh).toBe(0.005));
    expect(wasm.spy.created.at(-1)).toMatchObject({ lowThresh: 0.005, newTrackThresh: 0.005 });
    dispose();
  });

  it('retains valid local .folo on INT8 failure, keeps abort wired across header inspection, and scopes activePrecisionFallback', async () => {
    const api = new MockApi('normal', 0);
    Object.defineProperty(api, 'mock', { value: false });
    hub.api = api; hub.mode = 'live';
    const validBytes = new Uint8Array([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d]);
    const failEngine = makeFakeWasm({ loadError: new Error('checkpoint has no int8 quantization metadata') }).makeEngine();

    const dropLocal = vi.fn(), error = signal<unknown>(null);
    const d1 = createRoot((d) => (useSinglePredict(makeSinglePredictInput({
      engine: failEngine, localWeights: signal(new Map([['m1', new File([validBytes], 'quant.folo')]])), error, dropLocal, precision: () => 'int8',
    })), d));
    flushSync();
    await vi.waitFor(() => expect(error.peek()).toBeTruthy());
    expect(dropLocal).not.toHaveBeenCalled();
    expect(String(error.peek())).toContain('int8');
    d1();

    const headerGate = makeDeferred();
    let headerStarted = false, cancelSingle = () => {};
    const slowFolo = new File([validBytes], 'slow.folo');
    slowFolo.slice = (() => ((headerStarted = true), { arrayBuffer: () => headerGate.promise.then(() => validBytes.buffer) } as Blob)) as File['slice'];
    const abortErr = signal<unknown>(null), abortPred = signal(false), abortDrop = vi.fn();
    const dAbort = createRoot((d) => (useSinglePredict(makeSinglePredictInput({
      engine: failEngine, localWeights: signal(new Map([['m1', slowFolo]])), predicting: abortPred, error: abortErr, dropLocal: abortDrop,
      precision: () => 'int8', onRegisterAbort: (fn) => (cancelSingle = fn),
    })), d));
    flushSync();
    await vi.waitFor(() => expect(headerStarted).toBe(true));
    cancelSingle();
    expect(abortPred.peek()).toBe(false);
    headerGate.resolve(); await Promise.resolve(); await Promise.resolve();
    expect([abortErr.peek(), abortDrop.mock.calls.length]).toEqual([null, 0]);
    dAbort();

    const badReadFolo = new File([validBytes], 'unreadable.folo');
    badReadFolo.slice = (() => ({ arrayBuffer: () => Promise.reject(new Error('not readable')) } as Blob)) as File['slice'];
    const badPred = signal(false), badDrop = vi.fn();
    const dBad = createRoot((d) => (useSinglePredict(makeSinglePredictInput({
      engine: failEngine, localWeights: signal(new Map([['m1', badReadFolo]])), predicting: badPred, dropLocal: badDrop, precision: () => 'int8',
    })), d));
    flushSync();
    await vi.waitFor(() => expect(badDrop).toHaveBeenCalledTimes(1));
    expect(badPred.peek()).toBe(false);
    dBad();

    const engine = makeFakeWasm({
      info: ({ backend, modelId, precision }) => makeDetectorInfo({
        backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu',
        precision: backend === 'webgpu' && precision === 'int8' ? 'f32' : ((precision ?? 'int8') as 'int8' | 'f32'),
        precisionFallback: backend === 'webgpu' && precision === 'int8' ? 'int8 runs on CPU; using f32 on WebGPU' : null,
        modelId,
      }),
    }).makeEngine();
    const pWebgpuFallback = await engine.predict({ modelId: 'mA', file: null, download: async () => new Uint8Array([1]).buffer, tag: '"v1"', backend: 'webgpu', precision: 'int8', image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 } });
    const pCpuInt8 = await engine.predict({ modelId: 'mB', file: null, download: async () => new Uint8Array([2]).buffer, tag: '"v2"', backend: 'cpu', precision: 'auto', image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 } });

    const { container } = mountView(() => <PlaygroundTiming compare={true} narrow={false} modelA={null} modelB={null} predA={pWebgpuFallback} predB={pCpuInt8} predictingA={false} predictingB={false} resultMsA={0.1} engine={engine} />);
    expect(container.querySelector('[data-precision-fallback]')?.textContent).toContain('runs on CPU');
    expect(container.querySelector('[data-browser-precision="int8"]')?.textContent).toBe('INT8');

    const runOn = signal<'server' | 'webgpu' | 'cpu'>('server');
    let serverEffectRuns = 0, inf!: ReturnType<typeof useInferenceOptions>;
    const d2 = createRoot((d) => {
      inf = useInferenceOptions({ runOn, compareRunOn: () => 'webgpu', activePredictions: () => [pWebgpuFallback], engine, browserOff: () => null, serverPredictOptions: () => true });
      effect(() => { void inf.effectiveFor('server'); serverEffectRuns++; });
      return d;
    });
    flushSync();
    inf.precision.set('int8'); flushSync();
    expect([serverEffectRuns, inf.activePrecisionFallback.get()]).toEqual([1, expect.stringContaining('runs on CPU')]);
    inf.precision.set('f32'); flushSync();
    expect([serverEffectRuns, inf.activePrecisionFallback.get()]).toEqual([1, null]);
    d2();
  });
});

describe('Playground UI: per-class thresholds, session restore, ResultsPanel & PlaygroundTiming', () => {
  it('filters detections live with zero extra requests, clears incompatible restored overrides, and renders INT8 badges & empty-state Reset', async () => {
    let predictCalls = 0;
    const { target, view } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s',
      predict: async (_input, opts) => (predictCalls++, makePred([makeBox(0, 'circle', 0.85, 10, 10, 80, 80), makeBox(0, 'circle', 0.4, 100, 10, 160, 80), makeBox(1, 'square', 0.5, 200, 100, 280, 180)], { model_id: opts.model_id })),
    });
    await until(() => qa(target, '#pg-panel tbody tr').length === 3, '3 detections');
    expect(predictCalls).toBe(1);

    click(q<HTMLButtonElement>(target, '[data-per-class-thresholds] button.pc-toggle'));
    setInput(q<HTMLInputElement>(target, '[data-class-threshold-row="0"] input[type="number"]'), '0.7', 'change');
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([2, '1 override', 1]);

    click(q<HTMLButtonElement>(target, '[data-per-class-import-btn]'));
    setInput(q<HTMLTextAreaElement>(target, '[data-per-class-import] textarea'), JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.9 }, { class: 1, best_conf: 0.45 }] }));
    click(q<HTMLButtonElement>(target, '[data-per-class-apply]'));
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([1, '2 overrides', 1]);
    expect(target.querySelector('#pg-panel tbody tr')?.textContent).toContain('square');

    clickTab(target, 'Classes');
    expect(target.querySelector('[data-class-conf-override="1"]')?.textContent?.trim()).toBe('≥0.45');
    clickTab(target, 'JSON');
    const parsed = JSON.parse((await until(() => target.querySelector('#pg-panel pre'), 'JSON view')).textContent!.replace(/\u00a0/g, ' ')) as { filter: { per_class_conf?: Record<string, number> }; boxes: unknown[] };
    expect([parsed.filter.per_class_conf, parsed.boxes.length]).toEqual([{ '0': 0.9, '1': 0.45 }, 1]);

    click(q<HTMLButtonElement>(target, '[data-per-class-reset-all]'));
    clickTab(target, 'Detections');
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([3, 'Default', 1]);
    view.unmount();

    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    hub.api = api; hub.mode = 'mock';
    session.set({
      source: null, pred: null, runOn: 'server', conf: 0.25, iou: 0.7, maxDet: 300,
      perClassConf: { 0: 0.85 }, perClassModelId: 'm_shapes_s', perClassClasses: ['circle', 'square', 'triangle'],
      labels: true, scores: true, truth: false, hidden: [],
    });
    const other = (await api.models()).find((m) => m.id !== 'm_shapes_s' && m.classes[0] !== 'circle')!;
    const s2 = mountPlaygroundView(pg, { api, path: `#/playground?model=${other.id}` });
    await until(() => s2.target.querySelector('[data-per-class-badge]')?.textContent === 'Default', 'cleared override');
    expect(session.get()?.perClassConf).toEqual({});

    const emptyPred = makePred([], { model_id: 'm_q8', image: { width: 640, height: 640 }, device: 'cpu', backend: 'cpu' });
    const int8Info = makeDetectorInfo({ precision: 'int8', family: 'folo2', headMode: 'o2o', hasIouHead: true, modelId: 'm_q8' });
    const v1 = mountView(() => <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={emptyPred} predB={null} predictingA={false} predictingB={false} resultMsA={0.12} engineInfo={int8Info} />);
    expect([v1.container.querySelector('[data-browser-precision="int8"]')?.textContent, v1.container.querySelector('[data-precision-fallback]')]).toEqual(['INT8', null]);
    expect(v1.container.querySelector('[data-browser-engine-info]')?.textContent).toContain('folo2-n · FOLO v2 · o2o · IoU head');
    expect(v1.container.querySelector('[data-browser-engine-info]')?.textContent).not.toContain('· INT8');

    const v2 = mountView(() => <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={{ ...emptyPred, backend: 'webgpu', device: 'gpu:0' }} predB={null} predictingA={false} predictingB={false} resultMsA={0.08} engineInfo={{ ...int8Info, backend: 'webgpu', device: 'gpu:0', precision: 'f32', precisionFallback: 'int8 inference runs on the CPU; running in f32 on WebGPU' }} />);
    expect([v2.container.querySelector('[data-browser-precision="int8"]'), v2.container.querySelector('[data-precision-fallback]')?.textContent]).toEqual([null, 'int8 inference runs on the CPU; running in f32 on WebGPU']);
    expect(v2.container.querySelector('[data-browser-engine-info]')?.textContent).not.toContain('· INT8');

    const onReset = vi.fn();
    const v3 = mountView(() => (
      <ResultsPanel
        result={{ boxes: [], ms: 0.1 }} rows={[]} predicting={false} notice={null} json={null}
        pred={makePred([makeBox(0, 'circle', 0.5, 0, 0, 10, 10)], { image: { width: 100, height: 100 } })}
        conf={0.25} hasPerClassOverrides={true} onResetPerClass={onReset}
        hidden={new Set()} tabRow={null} activeIdx={null} selectedIdx={null} onrowkey={() => {}}
      />
    ));
    expect(v3.container.textContent).toContain('per-class threshold');
    btn(v3.container, 'Reset per-class thresholds').click();
    expect(onReset).toHaveBeenCalledTimes(1);
  });
});
