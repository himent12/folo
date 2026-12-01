// @vitest-environment happy-dom
// Regression tests for Live Studio Playtest Rounds 26, 27, and 28:
// - R26: DatasetCurateCli phone width, PerClassThresholds Tab order & status clearing, sub-0.01 precision, mock Track IDs probe
// - R27: 3-4 decimal calibrated global confidence across sliders & Model->Playground handoff, hub.epoch reset, compareMarkdown NaN guard
// - R28: BenchCompare export readiness & hub.epoch refetch, webcam startup FPS guard, paused/encoding video Track ID guards
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRoot, flush as flushSync, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Bench, BenchCatalog, BenchEntry, BenchResult, Dataset, DatasetStats, Prediction } from '$lib/api/types';
import { resetWasmProbe } from '$lib/inference/browser';
import { parse, router } from '$lib/router';
import { compareMarkdown } from '../bench/export';
import BenchCompare from '../BenchCompare';
import DatasetCurateCli from '../dataset/DatasetCurateCli';
import ModelPage from '../Model';
import Playground from '../Playground';
import { ClassList } from './ResultsPanel';
import PerClassThresholds from './PerClassThresholds';
import { formatConfThreshold, type PerClassConfMap } from './perClassConf';
import type { RunOn } from './predict';
import { session } from './session';
import { SidePanels } from './Rail';
import {
  btn,
  cleanupPlayground,
  click,
  findBtn,
  firstDatasetImages,
  makeBox,
  makeDeferred,
  makeFakeWasm,
  makePred,
  makeTrackingInput,
  mockDownloads,
  mockVideoMedia,
  mockWebcam,
  mountPlaygroundView,
  mountView,
  setInput,
  setupVideoElement,
  sleep,
  until,
} from './testHelpers';
import { MoreBody, RailThresholds } from './Thresholds';
import { useMediaSession } from './useMediaSession';
import { useTracking } from './useTracking';
import { useWasmAvailability } from './useWasmProbe';

afterEach(cleanupPlayground);

function mountVideoTrackHarness(opts: { onToBlob?: (cb: BlobCallback) => void } = {}) {
  mockVideoMedia({ onToBlob: opts.onToBlob });
  const engine = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' }).makeEngine();
  const pred = signal<Prediction | null>(null);
  const sourceKey = signal<string | null>(null);
  const predSourceKey = signal<string | null>(null);
  let frameSeqCounter = 0;
  let media!: ReturnType<typeof useMediaSession>;
  let tracking!: ReturnType<typeof useTracking>;
  const fakeVideo = document.createElement('video');
  const vid = setupVideoElement(fakeVideo, { width: 320, height: 180, duration: 5 });

  mountView(() => {
    media = useMediaSession({
      onFrame: (f) => {
        const key = `frame:${++frameSeqCounter}:${f.name}`;
        sourceKey.set(key);
        predSourceKey.set(key);
        pred.set(makePred([makeBox(0, 'circle', 0.9)], { image: { width: f.width, height: f.height }, device: 'cpu' }));
      },
      isPredicting: () => false,
      isInferenceBlocked: () => false,
      hasValidResult: () => !!pred.peek(),
      lastLatencyMs: () => 5,
      onTrackReset: () => tracking?.reset(),
    });
    media.videoEl.set(fakeVideo);
    const isUnsynced = () => media.mode.get() === 'video' && !media.frameSynced.get();
    tracking = useTracking(makeTrackingInput({
      engine,
      mediaMode: () => media.mode.get(),
      mediaKey: () => `${media.mode.get()}:${media.sessionSeq.get()}`,
      frameKey: () => (media.mode.get() === 'none' ? null : `${media.mode.get()}:${media.sessionSeq.get()}:${media.frameSeq.get()}`),
      frameMeta: () => media.lastFrameMeta.get(),
      predMatchesFrame: () => {
        const s = sourceKey.get();
        return !!s && !isUnsynced() && !media.seeking.get() && !media.awaitingCapture.get() && !!media.lastFrameMeta.get() && predSourceKey.get() === s;
      },
      pred: () => pred.get(),
    }));
    return <div />;
  });

  const videoEv = { currentTarget: fakeVideo } as unknown as Event & { currentTarget: HTMLVideoElement };
  return { media, tracking, pred, fakeVideo, vid, videoEv, getFrames: () => frameSeqCounter };
}

describe('Playtest R26 regressions', () => {
  it('P2-1 & P2-3: constrains DatasetCurateCli width on phones and formats sub-0.01 thresholds accurately in ClassList', () => {
    const ds: Dataset = {
      id: 'ds_1', name: 'shapes-playtest', path: 'D:/folo-build/test-tmp/playtest-r26/datasets/shapes-playtest',
      format: 'yolo', classes: ['circle', 'square'], created: '2026-11-27T00:00:00Z', splits: { train: 12, val: 6, test: 0 },
    };
    const stats: DatasetStats = {
      boxes: 40, empty_images: 0, broken_labels: 0, class_counts: [20, 20],
      box_size_hist: { edges: [0, 1], counts: [40] }, boxes_per_image_hist: { edges: [0, 2, 4], counts: [0, 18] },
    };
    const { container } = mountView(() => <DatasetCurateCli dataset={ds} stats={stats} activeSplit="val" />);
    click(btn(container, /^Export COCO$/, '[role="radio"]'));
    const src = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../dataset/DatasetCurateCli.tsx'), 'utf8');
    expect(src).toContain('grid-template-columns: minmax(0, 1fr)');
    expect(src).toContain('max-width: 100%');
    expect(container.querySelector('[data-coco-export-options]')).not.toBeNull();
    expect(container.querySelector('button[aria-label="Copy command"]')).not.toBeNull();

    expect([0.4, 0.25, 0, 0.005, 0.375, 0.0025].map(formatConfThreshold)).toEqual(['0.40', '0.25', '0.00', '0.005', '0.375', '0.0025']);
    const { container: c2 } = mountView(() => (
      <ClassList result={{ boxes: [makeBox(0, 'circle', 0.0075, 0, 0, 10, 10)], ms: 0.1 }} counts={[[0, 1]]} pred={null} hidden={new Set()} classes={['circle']} maxCount={1} perClassConf={{ 0: 0.005 }} toggleClass={() => {}} />
    ));
    const badge = c2.querySelector<HTMLElement>('[data-class-conf-override="0"]')!;
    expect([badge.textContent?.trim(), badge.getAttribute('title')]).toEqual(['≥0.005', 'Custom confidence threshold 0.005']);
  });

  it('P2-2 & P3-1: excludes hidden upload input from Tab order and clears import feedback on modelId switch, global conf change, or manual edits', () => {
    const modelId = signal('m_shapes_a');
    const globalConf = signal(0.25);
    const pcc = signal<PerClassConfMap>({});
    const { container } = mountView(() => (
      <PerClassThresholds
        modelId={modelId.get()} modelName="best.folo" classes={['circle', 'square', 'triangle']}
        globalConf={globalConf.get()} perClassConf={pcc.get()}
        onSetClassConf={(id, v) => pcc.set({ ...pcc.peek(), [id]: v })}
        onClearClassConf={(id) => {
          const next = { ...pcc.peek() };
          delete next[id];
          pcc.set(next);
        }}
        onResetAll={() => pcc.set({})}
        onImport={(res) => {
          if (res.globalConf !== null) globalConf.set(res.globalConf);
          pcc.set(res.perClassConf);
        }}
      />
    ));

    const hiddenFile = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    expect([hiddenFile.getAttribute('tabindex'), hiddenFile.getAttribute('aria-hidden')]).toEqual(['-1', 'true']);

    click(container.querySelector<HTMLButtonElement>('button.pc-toggle')!);
    click(container.querySelector<HTMLButtonElement>('[data-per-class-import-btn]')!);
    const apply = (val: string) => {
      setInput(container.querySelector<HTMLTextAreaElement>('[data-per-class-import] textarea')!, val);
      click(container.querySelector<HTMLButtonElement>('[data-per-class-apply]')!);
    };

    apply('{not valid json');
    expect(container.querySelector('[data-per-class-error]')).not.toBeNull();
    setInput(container.querySelector<HTMLInputElement>('[data-class-threshold-row="0"] input[type="range"]')!, '0.5');
    expect(container.querySelector('[data-per-class-error]')).toBeNull();

    apply(JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.8 }, { class: 1, best_conf: 0.4 }] }));
    expect(container.querySelector('[data-per-class-status]')?.textContent).toBe('Applied global 0.30, 2 class overrides.');
    globalConf.set(0.45);
    flushSync();
    expect(container.querySelector('[data-per-class-status]')).toBeNull();

    click(container.querySelector<HTMLButtonElement>('[data-per-class-import-btn]')!);
    apply(JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.8 }] }));
    expect(container.querySelector('[data-per-class-status]')).not.toBeNull();
    modelId.set('m_shapes_b');
    flushSync();
    expect(container.querySelector('[data-per-class-status]')).toBeNull();
  });

  it('P2-4: disables Track IDs upfront in mock mode when folo-wasm assets are absent while keeping demo browser inference on', async () => {
    hub.api = new MockApi('normal', 0);
    hub.mode = 'mock';
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html></html>', { status: 200, headers: { 'content-type': 'text/html' } })));

    const runOn = signal<RunOn>('server');
    const inMedia = signal(false);
    let avail!: ReturnType<typeof useWasmAvailability>;
    const dispose = createRoot((d) => ((avail = useWasmAvailability(runOn, () => inMedia.get())), d));
    flushSync();
    expect(globalThis.fetch).not.toHaveBeenCalled();

    inMedia.set(true);
    flushSync();
    expect(avail.trackerBrowserOff.get()).toBeTruthy();
    await vi.waitFor(() => expect(globalThis.fetch).toHaveBeenCalled());
    flushSync();
    expect(avail.trackerBrowserOff.get()).toBeTruthy();
    expect(avail.browserOff.get()).toBeNull();
    dispose();

    resetWasmProbe();
    vi.stubGlobal('fetch', vi.fn(async (url: string) =>
      new Response(null, { status: 200, headers: { 'content-type': String(url).endsWith('.wasm') ? 'application/wasm' : 'text/javascript' } }),
    ));
    let avail2!: ReturnType<typeof useWasmAvailability>;
    const dispose2 = createRoot((d) => ((avail2 = useWasmAvailability(runOn, () => true)), d));
    await vi.waitFor(() => (flushSync(), expect(avail2.trackerBrowserOff.get()).toBeNull()));
    dispose2();
  });
});

describe('Playtest R27 regressions', () => {
  it('displays exact calibrated 3-decimal global confidence across sliders and Model -> Playground handoff', async () => {
    const conf = signal(0.453);
    const iou = signal(0.7);
    const maxDet = signal(300);
    const check = (c: HTMLElement, expected: string) => {
      expect([c.querySelector('output.val')?.textContent?.trim(), c.querySelector('input[type="range"]')?.getAttribute('aria-valuetext')]).toEqual([expected, expected]);
    };

    const v1 = mountView(() => <RailThresholds bind:conf={conf} bind:iou={iou} bind:maxDet={maxDet} o2o={false} />);
    check(v1.container, '0.453');
    conf.set(0.4);
    flushSync();
    expect(v1.container.querySelector('output.val')?.textContent?.trim()).toBe('0.40');
    v1.unmount();

    conf.set(0.384);
    const v2 = mountView(() => <MoreBody tablet={false} bind:conf={conf} bind:iou={iou} bind:maxDet={maxDet} toggles={() => <span />} />);
    check(v2.container, '0.384');
    v2.unmount();

    conf.set(0.005);
    const v3 = mountView(() => (
      <SidePanels source={null} result={null} counts={[]} pred={null} where="server" bind:conf={conf}
        resetButton={() => <span />} secondarySliders={() => <span />} displayToggles={() => <span />}
        showAllButton={() => <span />} classList={() => <span />} timingBody={() => <span />} />
    ));
    check(v3.container, '0.005');
    v3.unmount();

    // End-to-end handoff from Model Detail to Playground preserves 0.453 in both rail and pinned qconf bar.
    vi.spyOn(router, 'go').mockImplementation((path) => (router.route = parse(`#${path}`)));
    const api = new MockApi('normal', 0);
    const origVal = api.valModel!.bind(api);
    vi.spyOn(api, 'valModel').mockImplementation(async (body) => {
      const res = await origVal(body);
      return { ...res, thresholds: { ...res.thresholds!, global: { ...res.thresholds!.global, best_conf: 0.453 } } };
    });

    const { target, view } = mountPlaygroundView(() => <ModelPage />, { api, path: '#/models/m_fast_n' });
    (await until(() => target.querySelector<HTMLButtonElement>('[data-calibrate-thresholds]'), 'calibrate')).click();
    await until(() => target.querySelector('[data-model-thresholds="calibrated"]'), 'calibrated');
    click(target.querySelector<HTMLButtonElement>('[data-apply-playground]')!);
    view.unmount();

    const { ds, images: [img] } = await firstDatasetImages(api, 1);
    session.set({
      source: { kind: 'dataset', ds, img: img!, at: 0 }, pred: null, runOn: 'server',
      conf: 0.25, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [],
    });

    const { container: pgHost } = mountView(() => <Playground />);
    const qconfOut = await until(() => pgHost.querySelector('.qconf output.val'), 'pinned qconf');
    expect([qconfOut.textContent?.trim(), pgHost.querySelector('.qconf input[type="range"]')?.getAttribute('aria-valuetext')]).toEqual(['0.453', '0.453']);
    expect([...pgHost.querySelectorAll('output.val')].filter((el) => el.textContent?.trim() === '0.453').length).toBeGreaterThanOrEqual(2);
  });

  it('clears cached server calibration on in-place hub.epoch switch and guards non-finite condition cells in compareMarkdown', async () => {
    const { target, api } = mountPlaygroundView(() => <ModelPage />, { path: '#/models/m_fast_n' });
    (await until(() => target.querySelector<HTMLButtonElement>('[data-calibrate-thresholds]'), 'calibrate')).click();
    await until(() => target.querySelector('[data-model-thresholds="calibrated"]'), 'calibrated');
    hub.epoch += 1;
    await until(() => target.querySelector('[data-model-thresholds="operating-point"]'), 'reset to operating-point');

    const bench = (await api.bench('bn_3c90')) as Bench;
    const done = (await api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    const md = compareMarkdown(
      bench, [done[0] as BenchEntry, done[1] as BenchEntry],
      [{ key: 'score', label: 'Score', values: [70, 75], fmt: (v) => v.toFixed(1), d: 1 }],
      [false, false], () => new Set(), [], [{ key: 'blur', name: 'Motion blur', values: [0.8, Number.NaN] }],
    );
    expect(md).toContain('| Motion blur | 80% | — | — |');
  });
});

describe('Playtest R28 regressions', () => {
  it('disables BenchCompare exports while entry results or catalog are loading, on result error, and when adding a new entry', async () => {
    vi.spyOn(router, 'go').mockImplementation((path) => (router.route = parse(`#${path}`)));
    const api = new MockApi('normal', 0);
    const origResult = api.benchResult.bind(api);
    const origCatalog = api.benchCatalog.bind(api);
    const pendingResults = new Map<string, ReturnType<typeof makeDeferred<BenchResult>>>();
    let failOnceId: string | null = null;
    vi.spyOn(api, 'benchResult').mockImplementation((_benchId, entryId) => {
      if (failOnceId === entryId) return ((failOnceId = null), Promise.reject(new Error('transient result error')));
      const d = makeDeferred<BenchResult>();
      pendingResults.set(entryId, d);
      return d.promise;
    });
    const catalogGate = makeDeferred<BenchCatalog>();
    vi.spyOn(api, 'benchCatalog').mockImplementation(() => catalogGate.promise);
    const dl = mockDownloads('blob:r28-cmp/');

    const { target } = mountPlaygroundView(() => <BenchCompare />, { api, path: '#/benchmarks/bn_5e12/compare?entries=be_5a21,be_5a20', syncHistory: true });
    const getMenu = () => target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"][aria-label="Export comparison"]');
    const getCopy = () => target.querySelector<HTMLButtonElement>('[data-compare-copy-md]');
    const getCsv = () => target.querySelector<HTMLButtonElement>('[data-compare-download-csv]');
    const allDisabled = (v: boolean) => [getMenu()?.disabled, getCopy()?.disabled, getCsv()?.disabled].every((d) => d === v);

    await until(() => !!getMenu() && !!getCopy() && !!getCsv(), 'Export controls mounted');
    expect(allDisabled(true)).toBe(true);

    await until(() => pendingResults.has('be_5a21') && pendingResults.has('be_5a20'), 'both benchResult requests');
    pendingResults.get('be_5a21')!.resolve(await origResult('bn_5e12', 'be_5a21'));
    pendingResults.get('be_5a20')!.resolve(await origResult('bn_5e12', 'be_5a20'));
    pendingResults.clear();
    await tick();
    flushSync();
    expect(allDisabled(true)).toBe(true);

    catalogGate.resolve(await origCatalog());
    await until(() => allDisabled(false), 'export controls enabled');

    click(getMenu()!);
    await tick();
    btn(target, /^Export CSV$/, '[role="menuitem"]').click();
    await until(() => dl.downloads.length === 1, 'CSV download');
    const csvText = await dl.downloads[0]!.blob.text();
    expect(dl.downloads[0]!.filename).toBe('benchmark-shapes-val-compare.csv');
    expect(csvText).toContain('Score,');
    expect(csvText).toContain('Condition · ');
    expect(csvText.trim().split(/\r?\n/).length).toBeGreaterThan(10);

    const adder = target.querySelector<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]')!;
    const thirdId = adder.options[1]!.value;
    failOnceId = thirdId;
    setInput(adder, thirdId, 'change');
    await until(() => allDisabled(true), 'disabled on 3rd entry error');
    click(await until(() => findBtn(target, /Try again|Retry/), 'Retry button'));
    await until(() => pendingResults.has(thirdId), 'retried 3rd entry');
    pendingResults.get(thirdId)!.resolve(await origResult('bn_5e12', thirdId));
    await until(() => allDisabled(false), 're-enabled after 3rd entry loads');
  });

  it('clears BenchResults cache and refetches on in-place hub.epoch reconnect so exports never stay stuck', async () => {
    const stubResults = (api: MockApi) => {
      const orig = api.benchResult.bind(api);
      const pending = new Map<string, ReturnType<typeof makeDeferred<BenchResult>>>();
      const spy = vi.spyOn(api, 'benchResult').mockImplementation((_b, id) => {
        const d = makeDeferred<BenchResult>();
        pending.set(id, d);
        return d.promise;
      });
      return { orig, pending, spy };
    };
    const api1 = new MockApi('normal', 0);
    const r1 = stubResults(api1);
    const { target } = mountPlaygroundView(() => <BenchCompare />, { api: api1, path: '#/benchmarks/bn_5e12/compare?entries=be_5a21,be_5a20', syncHistory: true });
    const getMenu = () => target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"][aria-label="Export comparison"]');
    await until(() => r1.pending.has('be_5a21') && r1.pending.has('be_5a20'), 'conn 1 requests');
    expect(getMenu()!.disabled).toBe(true);

    const api2 = new MockApi('normal', 0);
    const r2 = stubResults(api2);
    hub.api = api2;
    hub.epoch += 1;
    flushSync();

    await until(() => r2.pending.has('be_5a21') && r2.pending.has('be_5a20'), 'conn 2 requests');
    expect([r2.spy.mock.calls.length, getMenu()!.disabled]).toEqual([2, true]);

    for (const id of ['be_5a21', 'be_5a20']) r1.pending.get(id)!.resolve(await r1.orig('bn_5e12', id));
    await tick();
    flushSync();
    expect(getMenu()!.disabled).toBe(true);

    for (const id of ['be_5a21', 'be_5a20']) r2.pending.get(id)!.resolve(await r2.orig('bn_5e12', id));
    await until(() => getMenu()?.disabled === false, 'exports enabled on conn 2');
  });

  it('does not flash an inflated startup FPS on [data-webcam-fps] after the first fast webcam frame', async () => {
    mockWebcam({ withCanvas: true });
    const secondGate = makeDeferred();
    let calls = 0;
    const fastPred = makePred([makeBox(0, 'circle', 0.9)], { model_id: 'm_hard_s', image: { width: 320, height: 240 } });

    const { target } = mountPlaygroundView(() => <Playground />, {
      path: '#/playground?model=m_hard_s', syncHistory: true,
      predict: async () => (++calls === 2 ? (await secondGate.promise, fastPred) : fastPred),
    });
    click(await until(() => findBtn(target, 'Live camera'), 'Live camera'));
    setupVideoElement(await until(() => target.querySelector<HTMLVideoElement>('video.media-decoder'), 'decoder'), { width: 320, height: 240 });

    await until(() => calls >= 2, 'second frame started');
    expect(target.querySelector('[data-webcam-fps]')).toBeNull();

    await sleep(40);
    secondGate.resolve();
    const fpsEl = await until(() => target.querySelector<HTMLElement>('[data-webcam-fps]'), 'measured FPS');
    const m = fpsEl.textContent?.match(/([\d.]+)\s*FPS\s*·\s*(\d+)\s*ms/);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBeGreaterThan(0);
    expect(Number(m![1])).toBeLessThan(60);
    expect(Number(m![2])).toBe(6);
  });

  it('does not re-record pre-seek or mid-encode video frames across paused seek, +1f step, onended rewind, and Auto OFF', async () => {
    const h1 = mountVideoTrackHarness();
    h1.media.autoDetect.set(false);
    h1.media.loadVideo(new File(['v'], 'clip.mp4', { type: 'video/mp4' }));
    h1.media.videoEvents.onloadedmetadata(h1.videoEv);
    h1.media.videoEvents.onloadeddata(h1.videoEv);
    h1.tracking.setEnabled(true);
    await until(() => h1.tracking.getObservations().length === 1, 'frame 1 tracked');

    h1.media.stepFrame(1);
    h1.media.videoEvents.onseeked(h1.videoEv);
    await h1.media.detectCurrentFrame();
    await until(() => h1.tracking.getObservations().length === 2, 'frame 2 tracked');
    expect(h1.tracking.getObservations().map((o) => o.frame)).toEqual([1, 2]);

    h1.media.seekTo(2.0, false);
    h1.media.videoEvents.onseeked(h1.videoEv);
    flushSync();
    expect([h1.media.lastFrameMeta.get(), h1.media.frameSynced.get(), h1.tracking.getObservations().length]).toEqual([null, false, 0]);

    h1.tracking.setEnabled(false);
    flushSync();
    h1.tracking.setEnabled(true);
    await tick();
    flushSync();
    expect(h1.tracking.getObservations()).toHaveLength(0);

    await h1.media.detectCurrentFrame();
    await until(() => h1.tracking.getObservations().length === 1, 'post-seek frame 1');
    expect(h1.tracking.getObservations()[0]).toMatchObject({ frame: 1, timestamp_ms: 2000 });
    cleanupPlayground();

    let holdNextBlob = false;
    let releaseBlob: (() => void) | null = null;
    const h2 = mountVideoTrackHarness({
      onToBlob: (cb) => {
        if (holdNextBlob) {
          holdNextBlob = false;
          releaseBlob = () => cb(new Blob(['stepped-jpg'], { type: 'image/jpeg' }));
        } else {
          cb(new Blob(['jpg'], { type: 'image/jpeg' }));
        }
      },
    });
    h2.media.autoDetect.set(true);
    h2.media.loadVideo(new File(['v'], 'step.mp4', { type: 'video/mp4' }));
    h2.media.videoEvents.onloadedmetadata(h2.videoEv);
    h2.media.videoEvents.onloadeddata(h2.videoEv);
    await until(() => !!h2.pred.get(), 'initial frame 0');
    expect(h2.media.awaitingCapture.get()).toBe(false);

    holdNextBlob = true;
    h2.media.stepFrame(1);
    expect(h2.media.awaitingCapture.get()).toBe(true);
    h2.media.videoEvents.onseeked(h2.videoEv);
    await until(() => releaseBlob !== null, 'stepped frame encoding');
    expect([h2.media.seeking.get(), h2.media.awaitingCapture.get()]).toEqual([false, true]);

    h2.tracking.setEnabled(true);
    await tick();
    flushSync();
    expect(h2.tracking.getObservations()).toHaveLength(0);

    releaseBlob!();
    releaseBlob = null;
    await until(() => h2.tracking.getObservations().length === 1, 'stepped frame tracked');
    expect(h2.tracking.getObservations()[0]!.timestamp_ms).toBeGreaterThan(0);

    // Rewind from clip end while onended encode is in flight drops old 5000 ms encode.
    h2.vid.setTime(5);
    holdNextBlob = true;
    h2.media.videoEvents.onended();
    await until(() => releaseBlob !== null, 'end-of-clip encode');
    const endBlob = releaseBlob!;
    releaseBlob = null;
    const framesBeforeRewind = h2.getFrames();
    Object.defineProperty(h2.fakeVideo, 'paused', { configurable: true, value: true });
    vi.spyOn(h2.fakeVideo, 'play').mockResolvedValue(undefined);
    h2.media.togglePlay();
    expect(h2.media.awaitingCapture.get()).toBe(true);
    endBlob();
    await tick();
    flushSync();
    expect([h2.getFrames(), h2.media.awaitingCapture.get()]).toEqual([framesBeforeRewind, true]);

    // Turning Auto OFF during playback drops in-flight encode and keeps frameSynced false.
    h2.vid.setTime(2.0);
    h2.media.playing.set(true);
    holdNextBlob = true;
    void h2.media.detectCurrentFrame();
    await until(() => releaseBlob !== null, 'in-flight playback encode');
    const midBlob = releaseBlob!;
    releaseBlob = null;
    const framesBeforeAutoOff = h2.getFrames();
    h2.media.autoDetect.set(false);
    flushSync();
    expect(h2.media.frameSynced.get()).toBe(false);
    midBlob();
    await tick();
    flushSync();
    expect([h2.getFrames(), h2.media.frameSynced.get()]).toEqual([framesBeforeAutoOff, false]);
  });
});
