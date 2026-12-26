// @vitest-environment happy-dom
// Run component tests: RunCharts KPIs/charts/crosshair, Samples & SampleInspector, CloudPanel & spot recovery, ConfigPanel, PerClass, Outcome callouts, DeleteRun, and queueState.
import { flush as flushSync, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import type { RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import { resolveTrain } from '$lib/api/mock/runs';
import { ETA_PENDING } from '$lib/api/progress';
import { Resource } from '$lib/api/resource';
import type { CloudInstance, Epoch, LogLine, Model, ResolvedTrain, Run, Step, SystemInfo, TrainConfig } from '$lib/api/types';
import { cloudGpu } from '$lib/cloud';
import type { EvalSource } from '$lib/evaluated';
import { prefs } from '$lib/prefs';
import { toast } from '$lib/ui/toast';
import { fromHTML } from '../../../framework/testing';
import RunPage from '../Run';
import { Outcome, type OutcomeProps } from './Callout';
import CloudPanel, { parseSpotRecovery, SpotRecoveryTracker, type SpotRecoveryRun } from './CloudPanel';
import ConfigPanel, { PerClass, type ConfigPanelProps } from './ConfigPanel';
import { queueState } from './queueState';
import RunCharts from './RunCharts';
import { RunModel } from './runModel';
import Samples, { imageFileName, SampleInspector } from './Samples';
import { DeleteRun, deleteWords } from './StopRun';
import {
  findControl, makeCloud, makeConfig, makeEpoch, makeLog, makeRun, makeStep, mountRunView, openRoute, qa, resetSubcase,
  setupHub, SHORT_WARN, stubClipboard, teardownRoute, textOf, until, WARMUP_WARN, withClientWidth,
} from './testHelpers';

afterEach(teardownRoute);

describe('RunCharts, KPI strip, Samples & SampleInspector', () => {
  function showCharts(run: Run, o: { steps?: Step[]; epochs?: Epoch[]; error?: unknown; retry?: () => void; evalOn?: EvalSource } = {}) {
    const steps = new AppendLog<Step>(), epochs = new AppendLog<Epoch>();
    steps.push(...(o.steps ?? [])); epochs.push(...(o.epochs ?? []));
    let model!: RunModel;
    const { target } = mountRunView(() => {
      model = new RunModel({ run, steps, epochs, version: 1 });
      return <RunCharts model={model} loading={false} evalOn={o.evalOn ?? null} error={o.error} retry={o.retry ?? (() => {})} never={false} phone={false} />;
    }, { matchMedia: true });
    return { model, target };
  }
  const tile = (root: ParentNode, label: string) => {
    const t = qa('.kpis .tile', root).find((x) => x.querySelector('.label')?.textContent?.startsWith(label));
    return t ? { value: textOf(t.querySelector('.value')), sub: t.querySelector('.sub')?.textContent?.trim() } : undefined;
  };
  const CHART_IDS = ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr'] as const;

  it('renders live/completed KPIs, mosaic-off captions, history errors, zero detections, and immediate unit-fit on late first non-zero validation', async () => {
    const base = await new MockApi('normal', 0).run('run_7d1e');
    const run = { ...base, status: 'running' as const, epoch: 1, epochs: 5, step: 3, steps_per_epoch: 50, eta_s: 240, best: null };
    let { target } = showCharts(run, { steps: [makeStep(3)] });
    expect([tile(target, 'Epoch'), tile(target, 'Time left')]).toEqual([{ value: '1/ 5', sub: '1%' }, { value: '—', sub: ETA_PENDING }]);
    ({ target } = showCharts({ ...run, step: 50 }, { steps: [makeStep(50)] }));
    expect(tile(target, 'Time left')?.value).toBe('4m');
    ({ target } = showCharts({ ...run, epoch: 0, step: 0, eta_s: null }));
    expect(tile(target, 'Epoch')?.sub).toBe('Starting the first epoch…');

    const run2 = { ...base, status: 'running' as const, epoch: 2, epochs: 5, step: 100, steps_per_epoch: 50, eta_s: 240, best: { epoch: 1, map50_95: 0.312 } };
    ({ target } = showCharts(run2, { steps: [makeStep(100)], epochs: [makeEpoch(1, 0.312), makeEpoch(2, 0.3)] }));
    expect([tile(target, 'mAP50-95 · latest'), tile(target, 'Precision / Recall')?.value]).toEqual([{ value: '0.300', sub: '▼ 0.012 vs last · best 0.312' }, '0.500 / 0.400']);
    ({ target } = showCharts({ ...run2, status: 'completed', epoch: 5 }, { steps: [makeStep(250)], epochs: [1, 2, 3, 4, 5].map((n) => makeEpoch(n, n === 1 ? 0.312 : 0.3)) }));
    expect([tile(target, 'mAP50-95 · final')?.sub, !!tile(target, 'Duration'), tile(target, 'Time left'), !!tile(target, 'Final throughput')]).toEqual(['best 0.312 · ep 1', true, undefined, true]);

    for (const [over, epochs, cap, full] of [
      [{ status: 'running', epoch: 2, step: 60 }, [], 'Mosaic off after epoch 2', undefined],
      [{ status: 'failed', epoch: 2, step: 60 }, [], 'Failed before mosaic off', undefined],
      [{ status: 'stopped', epoch: 2, step: 80 }, [], 'Stopped before mosaic off', undefined],
      [{ status: 'running', epoch: 3, step: 90 }, [], 'Mosaic off · final epoch', undefined],
      [{ status: 'stopped', epoch: 2, step: 90 }, [], 'Mosaic off from epoch 3', 'Mosaic off from epoch 3 until the run stopped part-way through epoch 3'],
      [{ status: 'failed', epoch: 3, step: 90 }, [], 'Mosaic off from epoch 3', undefined],
      [{ status: 'failed', epoch: 2, step: 80 }, [makeEpoch(1), makeEpoch(2)], 'Failed before mosaic off', 'Failed after 2 finished epochs: mosaic was to be off after epoch 2'],
    ] as const) {
      const rM = { ...base, config: { ...base.config, epochs: 3, augment: { ...base.config.augment, close_mosaic: 1 } }, resolved: null, epochs: 3, steps_per_epoch: 40, best: null, ...over };
      const { model } = showCharts(rM, { steps: [makeStep(rM.step, 40)], epochs: [...epochs] });
      expect(model.closeText.get().cap).toBe(cap);
      if (full) expect(model.closeText.get().full).toBe(full);
    }

    let retried = 0;
    ({ target } = showCharts(base, { error: new Error('HTTP 500'), retry: () => retried++ }));
    expect([target.textContent?.includes("Could not load this run's metrics"), /Waiting for the first|after the first epoch/.test(target.textContent ?? '')]).toEqual([true, false]);
    findControl(target, 'Retry').click(); expect(retried).toBe(1);

    const zeroVal = { map50: 0, map50_95: 0, precision: 0, recall: 0, best_f1_conf: 1, per_class: [] };
    ({ target } = showCharts({ ...base, status: 'running', best: { epoch: 1, map50_95: 0 } }, { epochs: [makeEpoch(1, 0, { val: zeroVal })] }));
    expect([tile(target, 'mAP50-95')?.sub, tile(target, 'Precision / Recall')?.sub, /best 0\.000|conf 1\.00/.test(target.textContent ?? '')]).toEqual(['no detections yet', 'no detections yet', false]);

    const steps = new AppendLog<Step>(), epochs = new AppendLog<Epoch>(), version = signal(1);
    steps.push(makeStep(115)); epochs.push(makeEpoch(1, 0));
    const mFit = new RunModel({ run: { ...base, status: 'running', epoch: 3, epochs: 5, step: 115, steps_per_epoch: 50, best: null }, steps, epochs, get version() { return version.get(); } });
    const fit = mFit.unitFit(() => mFit.mapSeries.get(), () => 240);
    expect(fit.get()?.domain).toEqual([0, 1]);
    epochs.push(makeEpoch(2, 0.0015, { val: { map50: 0.0015, map50_95: 0.0015, precision: 0.0015, recall: 0.0015, best_f1_conf: 0.3, per_class: [] } }));
    version.set(2); expect(fit.get()?.domain).toEqual([0, 0.0016]);
  });

  it('renders four charts, toggles LR/Throughput, applies end marks, syncs crosshairs, and handles loss log fallback', async () => {
    const base = await new MockApi('normal', 0).run('run_7d1e');
    const evalOn: EvalSource = { datasetId: base.config.dataset_id, datasetName: 'shapes', split: 'val', fallback: null };
    const { target } = showCharts({ ...base, status: 'completed', epoch: 2, best: { epoch: 1, map50_95: 0.3 } }, { steps: [makeStep(50), makeStep(100)], epochs: [makeEpoch(1), makeEpoch(2)], evalOn });
    const title = (t: Element) => t.textContent!.replace(t.querySelector('.meta')?.textContent ?? '', '').trim();
    const legend = (id: string) => qa(`#${id} .legend li .name`, target).map(textOf);
    expect([qa('.run-chart .title', target).map(title), target.querySelector('[role=tablist], select[aria-label="Metric to chart"]'), legend('chart-map'), legend('chart-pr')]).toEqual([['Validation mAP', 'Training loss', 'Precision / Recall', 'Learning rate'], null, ['mAP50-95', 'mAP50', 'best'], ['precision', 'recall']]);

    const steps300 = Array.from({ length: 300 }, (_, i) => makeStep(i + 1, 50, { imgs_per_s: i < 100 ? 20 : 40 }));
    const rIps = showCharts({ ...base, status: 'completed', epochs: 6, epoch: 6, step: 300 }, { steps: steps300, epochs: [makeEpoch(1), makeEpoch(2)] }), chartLr = () => rIps.target.querySelector('#chart-lr')!;
    expect(chartLr().querySelector('.title')!.firstChild?.textContent?.trim()).toBe('Learning rate');
    findControl(chartLr(), 'Throughput').click(); flushSync();
    expect([rIps.model.lrView.get(), chartLr().querySelector('.title')!.firstChild?.textContent?.trim(), qa('.legend li .name', chartLr()).map(textOf), rIps.model.ipsSeries.get()[0]!.points[0]!.y, rIps.model.ipsSeries.get()[0]!.points.length, rIps.model.ips.get().n]).toEqual(['ips', 'Throughput', ['img/s'], 20, 300, 120]);

    const steps130 = Array.from({ length: 130 }, (_, i) => makeStep(i + 1));
    for (const [status, expected] of [['failed', { x: 2.6, label: 'failed during epoch 3' }], ['completed', undefined], ['stopped', undefined], ['running', undefined]] as const) {
      expect(showCharts({ ...base, status, epochs: 5, epoch: 2, step: 130, steps_per_epoch: 50 }, { steps: steps130, epochs: [makeEpoch(1), makeEpoch(2)] }).model.failEvent.get()).toEqual(expected);
    }
    for (const n of [1201, 1202, 1999]) {
      const steps = Array.from({ length: n }, (_, i) => makeStep(i + 1, 100, { lr: 1e-3 * (1 - i / n), imgs_per_s: 30 + (i % 7) }));
      const { model } = showCharts({ ...base, status: 'completed', epochs: 20, epoch: 20, step: n, steps_per_epoch: 100 }, { steps, epochs: [makeEpoch(1), makeEpoch(2)] });
      const last = steps.at(-1)!, lr = model.lrSeries.get()[0]!.points;
      expect([lr.at(-1), lr.length <= 1201, model.ipsSeries.get()[0]!.points.at(-1)!.x, model.ipsSeries.get()[0]!.points.length]).toEqual([{ x: last.step / 100, y: last.lr }, true, last.step / 100, n]);
    }

    const first = (m: RunModel) => [m.mapSeries.get()[0]!, m.prSeries.get()[0]!, m.lossSeries.get().find((s) => s.id === 'total')!, m.lrSeries.get()[0]!, m.ipsSeries.get()[0]!];
    const rest = (m: RunModel) => [m.mapSeries.get()[1]!, m.prSeries.get()[1]!, ...m.lossSeries.get().filter((s) => s.id !== 'total' && !s.ghost)];
    const data = { steps: [makeStep(50), makeStep(100)], epochs: [makeEpoch(1), makeEpoch(2)] };
    for (const [over, fEnd, rEnd, checkGhost] of [[{ status: 'running' as const }, 'live', undefined, false], [{ status: 'stopped' as const }, 'stopped', 'stopped', true], [{ status: 'failed' as const }, 'failed', 'failed', true], [{ status: 'completed' as const, epoch: 2, best: { epoch: 1, map50_95: 0.3 } }, undefined, undefined, false]] as const) {
      const m = showCharts({ ...base, ...over }, data).model;
      expect([first(m).map((s) => s.end), rest(m).map((s) => s.end)]).toEqual([Array(5).fill(fEnd), Array(5).fill(rEnd)]);
      if (checkGhost) expect(m.lossSeries.get().find((s) => s.ghost)!.end).toBeUndefined();
    }

    await withClientWidth(600, async () => {
      const { target: tX } = showCharts({ ...base, status: 'completed', epoch: 3, epochs: 3, step: 150, steps_per_epoch: 50, best: { epoch: 3, map50_95: 0.3 } }, { steps: [makeStep(50), makeStep(100), makeStep(150)], epochs: [makeEpoch(1, 0.1), makeEpoch(2, 0.2), makeEpoch(3, 0.3)] });
      const svg = tX.querySelector<SVGSVGElement>('#chart-map svg[aria-roledescription=chart]')!;
      svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true })); flushSync(); await tick();
      for (const id of CHART_IDS) expect([Boolean(tX.querySelector(`#${id} line.cursor`)), tX.querySelector(`#${id} .legend`)?.textContent?.includes('Epoch 1')], id).toEqual([true, true]);
      svg.dispatchEvent(new FocusEvent('blur')); flushSync(); await tick();
      for (const id of CHART_IDS) expect(tX.querySelector(`#${id} line.cursor`), id).toBeNull();

      const doneRun = { ...base, status: 'completed' as const, epoch: 2, epochs: 2, step: 100, steps_per_epoch: 50 }, epochs = [makeEpoch(1), makeEpoch(2)];
      const f1 = showCharts(doneRun, { steps: [makeStep(50), makeStep(100)], epochs });
      f1.model.smoothing.set('0'); f1.model.scale.set('lin'); flushSync();
      const f2 = showCharts(doneRun, { steps: [makeStep(50), makeStep(100)], epochs });
      expect([prefs.lossSmoothing, prefs.lossScale, f2.model.smoothing.get(), f2.model.scale.get()]).toEqual(['0', 'lin', '0', 'lin']);

      for (const [sm, steps, check] of [
        ['0', [makeStep(50, 50, { loss: { box: 0, cls: 0, dfl: 0, total: 0 } }), makeStep(100, 50, { loss: { box: -0.2, cls: 0, dfl: 0, total: -0.2 } })], (r: ReturnType<typeof showCharts>) => expect([r.model.lossLogStatus.get().fallbackLinear, r.model.lossFit(() => 266).get()?.log, r.target.querySelector('#chart-loss .trigger')?.textContent?.includes('Raw · Linear'), r.target.querySelector('#chart-loss .meta')?.textContent?.includes('values ≤ 0')]).toEqual([true, false, true, true])],
        ['0', [makeStep(50, 50, { loss: { box: 0.5, cls: 1, dfl: 1, total: 2.5 } }), makeStep(100, 50, { loss: { box: 0, cls: 0.8, dfl: 0.7, total: 1.5 } })], (r: ReturnType<typeof showCharts>) => {
          const lossSvg = r.target.querySelector('#chart-loss svg[aria-roledescription=chart]')!;
          expect([r.model.lossLogStatus.get().skippedNonPositive, r.model.lossFit(() => 266).get()?.log, r.target.querySelector('#chart-loss .meta')?.textContent?.includes('≤ 0 omitted'), lossSvg.innerHTML.includes('NaN'), qa('.end-label', lossSvg).map(textOf).sort()]).toEqual([true, true, true, false, ['cls', 'dfl', 'total']]);
        }],
        ['0.98', [makeStep(50, 50, { loss: { box: -10, cls: 0, dfl: 0, total: -10 } }), makeStep(100, 50, { loss: { box: 0, cls: 0, dfl: 0, total: 1 } })], (r: ReturnType<typeof showCharts>) => expect([r.model.lossLogStatus.get().fallbackLinear, r.model.lossFit(() => 266).get()?.log, r.target.querySelector('#chart-loss .trigger')?.textContent?.includes('EMA 0.98 · Linear')]).toEqual([true, false, true])],
      ] as const) { prefs.lossSmoothing = sm; prefs.lossScale = 'log'; check(showCharts(doneRun, { steps: [...steps], epochs })); }
    });
  });

  it('keeps sample filtering, error sorting, box visibility and inspector navigation in sync', async () => {
    const api = setupHub('normal'), done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const original = (await api.runSamples(done.id)).samples[0]!;
    const box = { x1: 1, y1: 1, x2: 8, y2: 8, class: 0 }, det = { ...box, name: 'circle', score: 0.6 };
    const samples = [
      { ...original, image_id: 'same', truth: [box], pred: [det] },
      { ...original, image_id: 'miss', truth: [box], pred: [] },
      { ...original, image_id: 'extra', truth: [], pred: [det] },
      { ...original, image_id: 'two', truth: [box, box], pred: [] },
    ];
    const fetch = vi.spyOn(api, 'runSamples').mockResolvedValue({ epoch: 1, samples });
    vi.spyOn(api, 'imageUrl').mockResolvedValue('data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7');
    const { target } = mountRunView(() => <Samples runId={done.id} classes={['circle']} epochsDone={1} />);
    const cells = () => qa<HTMLButtonElement>('.cell', target);
    const labels = () => cells().map((b) => b.getAttribute('aria-label')!.split('.')[0]);
    await until(() => cells().length === 4, 'initial samples');
    const choose = (group: string, label: string) => {
      const buttons = qa<HTMLButtonElement>(`[aria-label="${group}"] button`, target);
      buttons.find((b) => textOf(b).startsWith(label))!.click(); flushSync();
    };
    choose('Filter samples', 'FN');
    expect(labels()).toEqual(['Open sample miss', 'Open sample two']);
    const order = target.querySelector<HTMLSelectElement>('select[aria-label="Sort samples"]')!;
    order.value = 'worst'; order.dispatchEvent(new Event('change', { bubbles: true })); flushSync();
    expect(labels()).toEqual(['Open sample two', 'Open sample miss']);
    cells()[0]!.click();
    await until(() => document.querySelector('dialog[open]'), 'filtered inspector');
    expect(textOf(document.querySelector('dialog[open]'))).toContain('2 missed');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' })); flushSync();
    expect(textOf(document.querySelector('dialog[open]'))).toContain('1 missed');
    expect(findControl(document, 'Next', 'dialog footer button').disabled).toBe(true);
    document.querySelector<HTMLDialogElement>('dialog[open]')!.close(); flushSync();
    choose('Filter samples', 'FP');
    choose('Show boxes', 'Truth');
    expect(labels()).toEqual(['Open sample extra']);
    const slider = target.querySelector<HTMLInputElement>('input[type="range"]')!;
    expect(slider.min).toBe('0.25');
    slider.value = '0.75'; slider.dispatchEvent(new Event('input', { bubbles: true })); flushSync();
    expect(cells()).toHaveLength(0);
    findControl(target, 'Show all', 'button').click(); flushSync();
    expect(cells()).toHaveLength(4);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('steps SampleInspector via buttons/arrows, suppresses arrows under top modal, caches file names, and rewinds picked epochs', async () => {
    const api = setupHub('normal'), done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const { samples, epoch } = await api.runSamples(done.id);
    const files = await Promise.all(samples.slice(0, 2).map(async (s) => (await api.datasetImages('ds_shapes', { offset: Number(s.image_id.replace(/^\D+/, '')), limit: 1 })).images[0]!.file.split('/').pop()));
    const index = signal<number | null>(0);
    mountRunView(() => <SampleInspector samples={samples} index={index.get()} onindex={(i) => index.set(i)} epoch={epoch} classes={['circle', 'square', 'triangle']} preds={(s) => s.pred} truth={(s) => s.truth} describe={() => ''} />);
    const title = () => document.querySelector('dialog h2')?.textContent, key = (k: string) => (window.dispatchEvent(new KeyboardEvent('keydown', { key: k })), flushSync());
    await until(() => title() === `${files[0]} · epoch ${epoch}`, 'first file title');
    expect(findControl(document, 'Previous', 'dialog footer button').disabled).toBe(true);
    findControl(document, 'Next', 'dialog footer button').click(); flushSync(); expect(index.get()).toBe(1);
    await until(() => title() === `${files[1]} · epoch ${epoch}`, 'second file title');
    key('ArrowLeft'); expect(index.get()).toBe(0); key('ArrowLeft'); expect([index.get(), document.querySelector('dialog footer .pos')!.getAttribute('aria-live')]).toEqual([0, 'polite']);

    const topDialog = Object.assign(document.createElement('dialog'), { open: true }); document.body.appendChild(topDialog);
    try { key('ArrowRight'); expect(index.get()).toBe(0); } finally { topDialog.remove(); }

    resetSubcase();
    const [a, b, c] = [0, 0, 0].map(() => new MockApi('normal', 0)) as [MockApi, MockApi, MockApi];
    const ask = (m: MockApi, file: string) => vi.spyOn(m, 'datasetImages').mockResolvedValue({ total: 1, images: [{ id: 'img_3', file, split: 'val', width: 64, height: 64, boxes: [] }] });
    const fromA = ask(a, 'D:/a/one.jpg'), fromB = ask(b, 'E:/b/other.jpg'), spyC = vi.spyOn(c, 'datasetImages');
    hub.api = a; expect([await imageFileName('ds_x', 'img_3'), await imageFileName('ds_x', 'img_3')]).toEqual(['one.jpg', 'one.jpg']);
    hub.api = b; expect([await imageFileName('ds_x', 'img_3'), fromA.mock.calls.length, fromB.mock.calls.length]).toEqual(['other.jpg', 1, 1]);
    hub.api = c; expect([await imageFileName('ds_x', 'no_digits'), spyC.mock.calls.length]).toEqual([null, 0]);

    resetSubcase();
    const api2 = setupHub('normal'), done2 = (await api2.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!, full = await api2.runSamples(done2.id, 10);
    const spy = vi.spyOn(api2, 'runSamples').mockImplementation(async (_id, ep) => ({ epoch: ep ?? 1, samples: ep === 5 ? full.samples.slice(0, 1) : full.samples.slice(0, 4) }));
    vi.spyOn(api2, 'imageUrl').mockResolvedValue('data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7');
    const epochsDone = signal(10), { target } = mountRunView(() => <Samples runId={done2.id} classes={['circle', 'square', 'triangle']} epochsDone={epochsDone.get()} />);
    await until(() => target.querySelectorAll('.cell').length === 4, '4 samples');
    const sel = target.querySelector<HTMLSelectElement>('select[aria-label="Epoch"]')!;
    sel.value = '10'; sel.dispatchEvent(new Event('change', { bubbles: true }));
    await until(() => spy.mock.calls.some((call) => call[1] === 10) && target.querySelectorAll('.cell').length === 4, 'epoch 10');
    qa<HTMLButtonElement>('.cell', target)[2]!.click(); await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector open');
    spy.mockClear(); epochsDone.set(5);
    await until(() => sel.value === 'latest' && target.querySelectorAll('.cell').length === 1 && !document.querySelector('dialog[open]'), 'rewind to 5');
    expect(spy.mock.calls.map((call) => call[1])).toEqual([5]);
    qa<HTMLButtonElement>('.cell', target)[0]!.click(); await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector reopen');
    epochsDone.set(0); await until(() => !document.querySelector('dialog[open]'), 'inspector closed on 0 epochs');
  });

  it('resets local controls, closes inspector, and drops stale fetches when runId or hub.epoch changes', async () => {
    const api = setupHub('normal'), done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const original = (await api.runSamples(done.id)).samples[0]!;
    const box = { x1: 1, y1: 1, x2: 8, y2: 8, class: 0 };
    const makeBatch = (prefix: string) => Array.from({ length: 10 }, (_, i) => ({
      ...original, image_id: `${prefix}_${i}`, truth: i === 0 ? [box, box] : [box], pred: [],
    }));
    const runASamples = makeBatch('img'), runBSamples = makeBatch('img');
    let resolveB!: (v: { epoch: number; samples: typeof runBSamples }) => void;
    let resolveStaleA!: (v: { epoch: number; samples: typeof runASamples }) => void;
    const calls: Array<{ id: string; ep: number | undefined; signal: AbortSignal | undefined }> = [];
    vi.spyOn(api, 'runSamples').mockImplementation(((id: string, ep?: number, signal?: AbortSignal) => {
      calls.push({ id, ep, signal });
      if (id === 'run_a' && ep === 5) return new Promise((res) => { resolveStaleA = res; });
      if (id === 'run_a') return Promise.resolve({ epoch: ep ?? 10, samples: runASamples });
      if (id === 'run_b') return new Promise((res) => { resolveB = res; });
      if (id === 'run_err') return Promise.reject(new Error('samples unavailable'));
      return Promise.resolve({ epoch: ep ?? 1, samples: runBSamples });
    }) as typeof api.runSamples);
    vi.spyOn(api, 'imageUrl').mockResolvedValue('data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7');

    const runId = signal('run_a'), epochsDone = signal(10);
    const { target } = mountRunView(() => <Samples runId={runId.get()} classes={['circle']} epochsDone={epochsDone.get()} />);
    const cells = () => qa<HTMLButtonElement>('.cell', target);
    await until(() => cells().length === 8, 'initial 8 samples');

    // Dirty every per-run control and open the sample inspector.
    const choose = (group: string, label: string) => {
      qa<HTMLButtonElement>(`[aria-label="${group}"] button`, target).find((b) => textOf(b).startsWith(label))!.click();
      flushSync();
    };
    const checkedLabel = (group: string) => textOf(target.querySelector(`[aria-label="${group}"] button[aria-checked="true"]`));
    choose('Filter samples', 'FN');
    choose('Show boxes', 'Truth');
    const orderSel = () => target.querySelector<HTMLSelectElement>('select[aria-label="Sort samples"]')!;
    orderSel().value = 'worst'; orderSel().dispatchEvent(new Event('change', { bubbles: true })); flushSync();
    const slider = () => target.querySelector<HTMLInputElement>('input[type="range"]')!;
    slider().value = '0.75'; slider().dispatchEvent(new Event('input', { bubbles: true })); flushSync();
    target.querySelector<HTMLButtonElement>('button.more')!.click(); flushSync();
    expect(cells()).toHaveLength(10);
    cells()[0]!.click();
    await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector open');
    const epochSel = () => target.querySelector<HTMLSelectElement>('select[aria-label="Epoch"]')!;
    epochSel().value = '5'; epochSel().dispatchEvent(new Event('change', { bubbles: true })); flushSync();
    const staleCall = calls.at(-1)!;
    expect([staleCall.id, staleCall.ep]).toEqual(['run_a', 5]);

    // Navigate directly to run_b while run_a's epoch-5 fetch is still in flight.
    calls.length = 0;
    runId.set('run_b'); epochsDone.set(20); flushSync();

    // Inspector closes immediately, stale run_a fetch is aborted, run_a cells do not linger, and run_b requests latest (20).
    expect(document.querySelector('dialog[open]')).toBeNull();
    expect(staleCall.signal?.aborted).toBe(true);
    expect(cells()).toHaveLength(0);
    expect(calls.map((c) => [c.id, c.ep])).toEqual([['run_b', 20]]);

    // Even if stale run_a promise settles late, it does not overwrite run_b.
    resolveStaleA({ epoch: 5, samples: runASamples });
    await Promise.resolve(); flushSync();
    expect(cells()).toHaveLength(0);

    // Resolve run_b (which shares the same image_ids!) and verify all controls reset cleanly.
    resolveB({ epoch: 20, samples: runBSamples });
    await until(() => cells().length === 8, 'run_b first 8 samples');
    expect([
      epochSel().value, orderSel().value, checkedLabel('Filter samples').startsWith('All'),
      checkedLabel('Show boxes'), slider().value, target.querySelector<HTMLButtonElement>('button.more')?.getAttribute('aria-expanded'),
      document.querySelector('dialog[open]'),
    ]).toEqual(['latest', 'order', true, 'Both', '0.25', 'false', null]);

    // Switching to a run whose samples fail must show the error state, not linger on run_b's samples.
    runId.set('run_err'); epochsDone.set(5); flushSync();
    await until(() => target.querySelector('.err'), 'run_err error state');
    expect(cells()).toHaveLength(0);

    // Return to a healthy run, dirty state, then bump hub.epoch -> resets all per-run controls and closes inspector.
    runId.set('run_c'); epochsDone.set(10); flushSync();
    await until(() => cells().length === 8, 'run_c samples');
    choose('Filter samples', 'FN');
    choose('Show boxes', 'Predicted');
    orderSel().value = 'fn'; orderSel().dispatchEvent(new Event('change', { bubbles: true })); flushSync();
    slider().value = '0.6'; slider().dispatchEvent(new Event('input', { bubbles: true })); flushSync();
    target.querySelector<HTMLButtonElement>('button.more')!.click(); flushSync();
    cells()[0]!.click();
    await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'run_c inspector');

    hub.epoch++; flushSync();
    await until(() => cells().length === 8, 'reloaded after hub.epoch');
    expect([
      epochSel().value, orderSel().value, checkedLabel('Filter samples').startsWith('All'),
      checkedLabel('Show boxes'), slider().value, target.querySelector<HTMLButtonElement>('button.more')?.getAttribute('aria-expanded'),
      document.querySelector('dialog[open]'),
    ]).toEqual(['latest', 'order', true, 'Both', '0.25', 'false', null]);
  });
});

describe('CloudPanel, spot preemption recovery & Run cloud SSE integration', () => {
  const phases = (root: ParentNode) => qa('#cloud .phases li', root).map((li) => `${li.getAttribute('data-state')} ${textOf(li.querySelector('.name'))}`);
  const fact = (root: ParentNode, label: string) => textOf(qa('#cloud .facts > div', root).find((d) => textOf(d.querySelector('dt')) === label)?.querySelector('dd'));
  const warn = (m: string, level: LogLine['level'] = 'warn') => makeLog(m, level, '2026-11-27T10:00:00Z');
  const autoLine = (ep: number, att: number, max: number, extra = '') => warn(`worker preempted or lost (gone); auto-resuming from synced checkpoint weights/last.folo (epoch ${ep}, attempt ${att}/${max}${extra})`);
  const tookLine = (id = 'r_worker_2') => warn(`the worker took the run as ${id}`, 'info');
  const spotCloud = (extra = {}) => makeCloud({ instance_id: null, phase: 'provisioning', progress: null, synced: new Date(Date.now() - 60_000).toISOString(), ...extra });
  async function openCloudRun(api: MockApi, id: string) {
    const { target } = openRoute(`/runs/${id}`, () => <RunPage />, { api, syncHistory: false });
    await until(() => target.querySelector('#cloud .phases'), 'Cloud panel');
    return target;
  }

  it('shows CloudPanel phases, Colab swarm, ledger cost polling, silent worker warning, and unconfirmed polls', async () => {
    vi.useFakeTimers({ toFake: ['Date'] }); vi.setSystemTime(new Date(2026, 10, 9, 12, 0)); setupHub('normal');
    let { target } = mountRunView(() => <CloudPanel cloud={makeCloud()} provider="RunPod" />);
    expect([phases(target), textOf(target.querySelector('#cloud .xfer')), target.querySelector('#cloud [role="progressbar"]')?.getAttribute('aria-valuenow'), fact(target, 'Instance'), target.querySelector('#cloud .facts a')?.getAttribute('href'), fact(target, 'Cost'), fact(target, 'Limit'), fact(target, 'Last checkpoint copy')]).toEqual([
      ['done Provisioning', 'done Booting', 'now Uploading data', 'next Training', 'next Collecting weights', 'next Releasing', 'next Released'], '1.2 of 4.8 GiB', '25', 'RTX 4090 · 24.0 GiB · Secure Cloud', '#/settings?section=cloud', '$0.42 so far', '12 h · stop request at 13:00', 'none yet',
    ]);
    for (const [props, check] of [
      [{ cloud: makeCloud({ phase: 'released', progress: null, cost_usd: 1.84 }), provider: 'RunPod' }, (t: HTMLElement) => expect([phases(t).every((p) => p.startsWith('done')), fact(t, 'Cost'), fact(t, 'Limit')]).toEqual([true, '$1.84', '12 h'])],
      [{ cloud: makeCloud({ phase: 'migrating', progress: null, cost_usd: null, instance_id: null }), provider: 'Lab' }, (t: HTMLElement) => expect([phases(t).at(-1), fact(t, 'Cost'), t.querySelector('#cloud .facts a')]).toEqual(['now migrating', 'not billed', null])],
      [{ cloud: makeCloud({ phase: 'released', progress: null, ended_in: 'syncing' }), provider: 'RunPod', run: { status: 'failed' as const } }, (t: HTMLElement) => expect([phases(t), fact(t, 'Last checkpoint copy')]).toEqual([['done Provisioning', 'done Booting', 'failed Uploading data', 'skipped Training', 'skipped Collecting weights', 'done Releasing', 'done Released'], 'none'])],
      [{ cloud: makeCloud({ provider: 'remote', instance_id: null, phase: 'training', progress: null, cost_usd: null }), provider: 'Remote FOLO server', provisions: false }, (t: HTMLElement) => expect([phases(t), fact(t, 'GPU'), fact(t, 'Instance')]).toEqual([['done Connecting', 'done Uploading data', 'now Training', 'next Collecting weights', 'next Done'], 'RTX 4090 · 24.0 GiB · Secure Cloud', ''])],
    ] as const) check(mountRunView(() => <CloudPanel {...props} />).target);

    resetSubcase();
    const apiColab = setupHub('normal'), colabCloud = makeCloud({ provider: 'colab', phase: 'released', instance_id: 'leader', cost_usd: null, progress: null });
    const worker = (id: string, status: CloudInstance['status']) => ({ id, run_id: 'group', status, provider: 'colab', cost_usd: null }) as CloudInstance;
    vi.spyOn(apiColab, 'cloudInstances').mockResolvedValue([worker('leader', 'terminated'), worker('peer', 'terminating')]);
    const config = { compute: { connection_id: 'cc', offer_id: 'L4', swarm_size: 2 } };
    ({ target } = mountRunView(() => <CloudPanel cloud={colabCloud} provider="Google Colab" run={{ id: 'group', status: 'completed', config }} />));
    await until(() => target.querySelector('#cloud .warn-line'), 'follower awaiting termination');
    expect([fact(target, 'Cost'), /^2 × /.test(fact(target, 'GPU swarm')), cloudGpu({ config, cloud: colabCloud, device: '2 Colab GPUs (leader: RTX 4090)' }), phases(target).slice(-2)]).toEqual(['Colab compute units', true, '2 × RTX 4090', ['now Releasing', 'next Released']]);

    resetSubcase();
    const api = setupHub('normal');
    const inst = (id: string, status: CloudInstance['status'], cost: number, error: string | null = null): CloudInstance => ({ id, status, cost_usd: cost, offer: makeCloud().offer, error }) as CloudInstance;
    const answer = vi.spyOn(api, 'cloudInstances').mockResolvedValue([inst('ci_2', 'terminating', 9.99), inst('ci_1', 'terminated', 1.91)]);
    const cloud = signal(makeCloud({ phase: 'released', progress: null, cost_usd: 1.84, ended_in: 'collecting' }));
    ({ target } = mountRunView(() => <CloudPanel cloud={cloud.get()} provider="RunPod" run={{ status: 'completed' }} />));
    await until(() => fact(target, 'Cost') === '$1.91', 'ledger cost'); expect(target.querySelector('#cloud .warn-line')).toBeNull();

    let answerLater: (v: CloudInstance[]) => void = () => {};
    answer.mockReturnValueOnce(new Promise((r) => (answerLater = r)));
    cloud.set(makeCloud({ phase: 'released', progress: null, cost_usd: 0.5, instance_id: 'ci_3', ended_in: 'collecting' })); flushSync();
    expect([fact(target, 'Cost'), target.querySelector('#cloud .warn-line')]).toEqual(['$0.50', null]);
    answerLater([inst('ci_2', 'terminating', 9.99)]); await until(() => answer.mock.calls.length >= 2, 'second lookup'); flushSync();
    expect([fact(target, 'Cost'), target.querySelector('#cloud .warn-line')]).toEqual(['$0.50', null]);

    resetSubcase(); setupHub('normal'); vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] }); vi.setSystemTime(new Date(2026, 10, 9, 12, 0));
    const synced = new Date(2026, 10, 9, 11, 59, 50).toISOString(), silent = new Date(2026, 10, 9, 11, 59, 55).toISOString();
    ({ target } = mountRunView(() => <CloudPanel cloud={makeCloud({ phase: 'training', progress: null, synced, unanswered_since: silent })} provider="RunPod" />));
    expect([textOf(target.querySelector('#cloud .warn-line')), fact(target, 'Last checkpoint copy')]).toEqual(['The worker has not answered since 11:59. FOLO keeps asking; the run may still be training or waiting there.', 'just now']);
    vi.advanceTimersByTime(90_000); flushSync(); expect(fact(target, 'Last checkpoint copy')).toBe('2m ago');

    resetSubcase();
    const api2 = setupHub('normal'); vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const spy = vi.spyOn(api2, 'cloudInstances').mockRejectedValue(new Error('down')), releasedCloud = makeCloud({ phase: 'released', progress: null, ended_in: 'collecting' });
    ({ target } = mountRunView(() => <CloudPanel cloud={releasedCloud} provider="RunPod" run={{ status: 'completed' }} />));
    expect(textOf(await until(() => target.querySelector('#cloud .warn-line'), 'ledger error note'))).toBe('Could not check that the instance is terminated. Settings › Cloud');
    spy.mockResolvedValue([inst('ci_1', 'terminated', 1.2)]); vi.advanceTimersByTime(30_000);
    await until(() => !target.querySelector('#cloud .warn-line') && fact(target, 'Cost') === '$1.20', 'ledger recovery');

    let calls = 0, releaseSecond!: () => void;
    spy.mockReset().mockImplementation(async () => { if (++calls === 2) await new Promise<void>((r) => (releaseSecond = r)); return [inst('ci_1', 'terminating', 1.2, 'timeout')]; });
    ({ target } = mountRunView(() => <CloudPanel cloud={releasedCloud} provider="RunPod" run={{ status: 'completed' }} />));
    await until(() => target.querySelector('#cloud .warn-line'), 'unconfirmed warning'); expect(spy).toHaveBeenCalledTimes(1);
    hub.mode = 'connecting'; flushSync(); vi.advanceTimersByTime(30_000); expect(spy).toHaveBeenCalledTimes(1);
    hub.mode = 'mock'; flushSync(); vi.advanceTimersByTime(30_000); expect(spy).toHaveBeenCalledTimes(2);
    vi.advanceTimersByTime(30_000); expect(spy).toHaveBeenCalledTimes(2);
    releaseSecond(); await Promise.resolve();
  });

  it('parses spot recovery states, tracks incrementally, renders badges/policies, and drives cloud SSE states on Run', async () => {
    const rel = [warn('releasing the preempted instance before resuming on a new worker', 'info')], lines = [...rel, autoLine(12, 1, 3, ' after 5.0s backoff')];
    const manualLogs = [autoLine(4, 1, 1), warn('the worker stopped answering; automatic checkpoint resume exhausted all 1 attempt(s)'), warn('resuming from weights/last.folo', 'info'), warn('launching RTX 4090 at RunPod (30 GB disk)', 'info')];
    for (const [cloudOver, run, logLines, expected, snippets = []] of [
      [{ phase: 'training' }, { status: 'running', error: null }, [warn('launching RTX 4090 at RunPod (30 GB disk)', 'info'), warn('the worker answers: FOLO 0.9.0 training on gpu:0', 'info')], null],
      [{ phase: 'training', instance_id: 'ci_old' }, { status: 'running', error: null }, rel, { kind: 'recovering' }, ['releasing the preempted worker']],
      [{ phase: 'provisioning' }, { status: 'running', error: null }, lines, { kind: 'recovering', attempts: 1, maxAttempts: 3, resumeEpoch: 12, backoffSeconds: 5, badge: 'Spot auto-resume 1/3' }, ['not a permanent failure', 'epoch 12']],
      [{ phase: 'training', instance_id: 'ci_2' }, { status: 'running', error: null }, [...lines, tookLine()], { kind: 'resumed', badge: 'Auto-resumed (1×)' }, ['1 spot preemption']],
      [{ phase: 'training', instance_id: 'ci_3' }, { status: 'running', error: null }, [...lines, autoLine(12, 2, 3), tookLine('r_worker_3')], { kind: 'resumed', attempts: 1, badge: 'Auto-resumed (1×)' }],
      [{ phase: 'released', ended_in: 'booting' }, { status: 'failed', error_code: 'cloud_boot_failed', error: 'boot timeout' }, [autoLine(4, 1, 3)], { kind: 'failed', attempts: 1, badge: 'Spot recovery failed' }, ['attempt 1 of 3 failed', 'Permanent failure']],
      [{ phase: 'released', ended_in: 'syncing' }, { status: 'failed', error_code: 'cloud_sync_failed', error: 'syncing dataset failed' }, [autoLine(4, 1, 3), tookLine(), autoLine(9, 2, 3)], { kind: 'failed', attempts: 2, badge: 'Spot recovery failed' }, ['after 1 earlier recovery']],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'gone; automatic checkpoint resume exhausted all 3 attempt(s)' }, [], { kind: 'exhausted', attempts: 3, maxAttempts: 3, badge: 'Auto-resume exhausted' }, ['Permanent failure']],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'no synced checkpoint (weights/last.folo) is available to auto-resume from' }, [], { kind: 'no_checkpoint', badge: 'Preempted · no checkpoint' }, ['no resumable synced checkpoint']],
      [{ phase: 'released', ended_in: 'provisioning' }, { status: 'stopped', error: null }, [autoLine(4, 2, 3), warn('the time limit of 12 h ended the run during preemption recovery', 'info')], { kind: 'stopped', badge: 'Stopped during spot recovery' }, ['attempt 2 of 3']],
      [{ phase: 'provisioning' }, { status: 'running', error: null }, manualLogs, null],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'oom', error: 'CUDA out of memory' }, manualLogs, null],
      [{ phase: 'provisioning' }, { status: 'running', error: null, cloud_preemption: { retries: 2, max_retries: 5, recovering: true } }, [], { kind: 'recovering', badge: 'Spot auto-resume 2/5', attempts: 2, maxAttempts: 5 }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 2, max_retries: 5, recovering: false, preempted_instances: ['ci_1', 'ci_2'] } }, [], { kind: 'resumed', badge: 'Auto-resumed (2×)' }],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'worker gone; automatic checkpoint resume exhausted all 5 attempt(s)', cloud_preemption: { retries: 5, max_retries: 5, recovering: false } }, [], { kind: 'exhausted', badge: 'Auto-resume exhausted', maxAttempts: 5 }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 1, max_retries: 1, recovering: true } }, [autoLine(4, 1, 3)], { kind: 'resumed', badge: 'Auto-resumed (1×)' }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 2, max_retries: 3, recovering: false } }, [autoLine(9, 2, 3), tookLine('r_w3')], { kind: 'resumed', attempts: 2, badge: 'Auto-resumed (2×)' }],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'the worker was ended before the run finished', cloud_preemption: { retries: 1, max_retries: 1, recovering: false } }, [autoLine(4, 1, 1), tookLine('r_w2')], { kind: 'resumed', badge: 'Auto-resumed (1×)' }],
      [{ phase: 'released', ended_in: 'booting' }, { status: 'failed', error_code: 'cloud_boot_failed', error: 'timeout', cloud_preemption: { retries: 1, max_retries: 3, recovering: false } }, [], { kind: 'failed', badge: 'Spot recovery failed' }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 0, max_retries: 0, recovering: false } }, [], null],
    ] as [Record<string, unknown>, SpotRecoveryRun, readonly LogLine[], Record<string, unknown> | null, (readonly string[])?][]) {
      const res = parseSpotRecovery(spotCloud(cloudOver), run, logLines);
      if (expected === null) expect(res).toBeNull();
      else { expect(res).toMatchObject(expected); for (const s of snippets) expect(res!.summary).toContain(s); }
    }

    const appendLog = new AppendLog<LogLine>(), tracker = new SpotRecoveryTracker(), cloud = spotCloud({ phase: 'provisioning' }), run = { id: 'r_spot_1', status: 'running' as const, error: null };
    expect(tracker.sync(appendLog, cloud, run)).toBeNull();
    appendLog.push(autoLine(7, 1, 3)); const first = tracker.sync(appendLog, cloud, run)!; expect(first.attempts).toBe(1);
    appendLog.push(warn('step 100 loss 0.42', 'info')); expect(tracker.sync(appendLog, cloud, run)).toBe(first);
    appendLog.push(tookLine('r_w2')); const trResumed = tracker.sync(appendLog, spotCloud({ phase: 'training', instance_id: 'ci_2' }), run)!; expect(trResumed.kind).toBe('resumed');
    appendLog.replace([warn('step 5000 loss 0.12', 'info')]); expect(tracker.sync(appendLog, spotCloud({ phase: 'training', instance_id: 'ci_2' }), run)).toBe(trResumed);
    appendLog.replace([warn('launching RTX 4090 at RunPod (30 GB disk)', 'info')]); expect(tracker.sync(appendLog, cloud, { id: 'r_spot_2', status: 'running', error: null })).toBeNull();

    setupHub('normal');
    for (const [cloudOver, r, logs, kind, badge, snippet, factVal, role] of [
      [{ phase: 'booting' }, { status: 'running', error: null }, [autoLine(12, 1, 3, ' after 5.0s backoff')], 'recovering', 'Spot auto-resume 1/3', 'not a permanent failure', '1 of 3 · epoch 12', null],
      [{ phase: 'released', ended_in: 'booting' }, { status: 'failed', error_code: 'cloud_boot_failed', error: 'boot failed' }, [autoLine(5, 1, 3)], 'failed', 'Spot recovery failed', 'Permanent failure', '1 of 3 · failed', 'alert'],
    ] as const) {
      const rec = parseSpotRecovery(spotCloud(cloudOver), r as SpotRecoveryRun, logs)!, { target } = mountRunView(() => <CloudPanel cloud={spotCloud(cloudOver)} provider="RunPod" run={r as SpotRecoveryRun} recovery={rec} />);
      const lineEl = target.querySelector(`[data-spot-recovery="${kind}"]`)!;
      expect([textOf(target.querySelector(`[data-spot-recovery-badge="${kind}"]`)), textOf(lineEl).includes(snippet), fact(target, 'Spot recoveries')]).toEqual([badge, true, factVal]);
      if (role) expect(lineEl.getAttribute('role')).toBe(role);
    }
    for (const [maxRetries, expected] of [[0, 'Disabled'], [5, 'Up to 5 retries']] as const) {
      const { target } = mountRunView(() => <CloudPanel cloud={spotCloud({ phase: 'training' })} provider="RunPod" run={{ status: 'running' }} preemption={{ retries: 0, max_retries: maxRetries, recovering: false }} />);
      expect(fact(target, 'Spot auto-resume')).toBe(expected);
    }

    resetSubcase();
    const uploadApi = new MockApi('cloud-upload', 0); let handlers: RunEventHandlers = {};
    vi.spyOn(uploadApi, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    let target = await openCloudRun(uploadApi, 'run_c9e4');
    const callout = await until(() => target.querySelector('.callout'), 'waiting state');
    expect(textOf(callout.querySelector('.c-title'))).toMatch(/^Uploading data · \d+%$/);
    expect([textOf(callout.querySelector('.c-msg')).includes('Loss and throughput appear after the first step'), textOf(target.querySelector('#cloud')).includes('460.0 MiB'), target.querySelector('#queue'), textOf(callout).includes('queue'), textOf(target.querySelector('.dev.cloud')), phases(target).find((p) => p.startsWith('now'))]).toEqual([true, true, null, false, 'RunPod · RTX 4090', 'now Uploading data']);
    const uploadRun = await uploadApi.run('run_c9e4');
    handlers.cloud?.({ ...uploadRun.cloud!, phase: 'provisioning', progress: null, instance_id: null });
    await until(() => textOf(target.querySelector('.callout .c-title')) === 'Provisioning an RTX 4090 at RunPod', 'provisioning title');
    expect(phases(target).find((p) => p.startsWith('now'))).toBe('now Provisioning');
    handlers.cloud?.({ ...uploadRun.cloud!, phase: 'booting', progress: null });
    await until(() => textOf(target.querySelector('.callout .c-title')) === 'Booting the instance', 'booting title');

    resetSubcase();
    const trainApi = new MockApi('cloud-training', 0); handlers = {};
    vi.spyOn(trainApi, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const liveRun = (await trainApi.runs()).find((r) => r.cloud && r.status === 'running')!;
    target = await openCloudRun(trainApi, liveRun.id);
    const badges = () => qa('.badge', target).map(textOf), summary = () => textOf(target.querySelector('[aria-label="Run summary"]'));
    expect(badges()).not.toContain('Worker not answering');
    handlers.cloud?.({ ...liveRun.cloud!, unanswered_since: new Date().toISOString() });
    await until(() => badges().includes('Worker not answering'), 'badge shown');
    expect([summary().includes('Last throughput'), summary().includes('Awaiting worker'), target.querySelector('.status-row .badge.running.held') !== null]).toEqual([true, true, true]);
    handlers.cloud?.({ ...liveRun.cloud!, unanswered_since: null });
    await until(() => !badges().includes('Worker not answering'), 'badge gone');
    expect([summary().includes('Last throughput'), summary().includes('Awaiting worker'), target.querySelector('.status-row .badge.running.held')]).toEqual([false, false, null]);
    handlers.cloud?.({ ...liveRun.cloud!, phase: 'provisioning', instance_id: null, progress: null });
    handlers.log?.(autoLine(5, 1, 3, ' after 5.0s backoff'));
    await until(() => target.querySelector('[data-spot-recovery="recovering"]'), 'spot recovery UI');
    expect([qa('.status-row .badge', target).map(textOf).includes('Spot auto-resume 1/3'), fact(target, 'Spot recoveries')]).toEqual([true, '1 of 3 · epoch 5']);
    handlers.log?.(tookLine('r_worker_replacement'));
    handlers.cloud?.({ ...liveRun.cloud!, phase: 'training', instance_id: 'ci_replacement' });
    await until(() => target.querySelector('[data-spot-recovery="resumed"]'), 'resumed UI');
    expect([qa('.status-row .badge', target).map(textOf).includes('Spot auto-resume 1/3'), textOf(target.querySelector('[data-spot-recovery-badge="resumed"]'))]).toEqual([false, 'Auto-resumed (1×)']);

    resetSubcase(); target = await openCloudRun(new MockApi('normal', 0), 'run_c3d5');
    expect([phases(target).every((p) => p.startsWith('done')), /^\$\d+\.\d\d$/.test(fact(target, 'Cost')), target.querySelector('#cloud .warn-line')]).toEqual([true, true, null]);

    resetSubcase(); target = await openCloudRun(new MockApi('cloud-trouble', 0), 'run_c3d5');
    expect([textOf(await until(() => target.querySelector('#cloud .warn-line'), 'unconfirmed termination')), phases(target).slice(-2), /^\$\d+\.\d\d so far$/.test(fact(target, 'Cost'))]).toEqual(['Termination not confirmed: the instance may still be billed. Settings › Cloud', ['now Releasing', 'next Released'], true]);
  });
});

describe('ConfigPanel, PerClass, Outcome callouts, DeleteRun & queueState', () => {
  const config = makeConfig();
  const mountCfg = (props: Partial<ConfigPanelProps> = {}) => mountRunView(() => <ConfigPanel config={config} {...props} />).target;
  const cfgRows = (resolved: ResolvedTrain | null, cfg: TrainConfig = config) => {
    const t = mountCfg({ config: cfg, resolved, compact: true });
    return { t, rows: Object.fromEntries(qa('dt', t).map((dt) => [dt.firstChild?.textContent?.trim(), dt.nextElementSibling as HTMLElement])) };
  };

  it('renders ConfigPanel seeds/resolved settings/CLI/phone folds and PerClass empty/long/tiny AP rows', async () => {
    expect([cfgRows(null, { ...config, seed: 4294967296 }).rows['Seed']?.textContent, cfgRows(null, { ...config, seed: 2 ** 53 }).rows['Seed']?.textContent]).toEqual(['4294967296', 'Over 9,007,199,254,740,991']);
    const { t: tSeed } = cfgRows(null, { ...config, seed: 18446744073709551615 }), write = stubClipboard(), show = vi.spyOn(toast, 'success');
    findControl(tSeed, 'Copy JSON').click(); await vi.waitFor(() => expect(show).toHaveBeenCalled());
    const copied = JSON.parse(write.mock.calls[0]![0]!) as Record<string, unknown>;
    expect(['seed' in copied, copied.epochs, show.mock.calls[0]![1]?.includes('Its seed is left out: it is over 9,007,199,254,740,991, more than Studio can copy exactly.')]).toEqual([false, 100, true]);

    resetSubcase();
    const full = resolveTrain(config, 1920, 8, 120), r = cfgRows(full).rows;
    const expectedFull: [string, string][] = [['Optimizer', 'MuSGD (auto)'], ['Initial LR', '0.01'], ['Batch', '16'], ['Effective batch', '64 (4 × 16)'], ['Warmup', '360 optimizer steps (3 epochs)'], ['LR decay', 'Linear to 1%'], ['Momentum', '0.937'], ['Weight decay', '0.0005'], ['EMA', 'window 10000 steps']];
    expect(expectedFull.map(([k]) => r[k]?.textContent)).toEqual(expectedFull.map(([, v]) => v));
    const { ema_decay: _, ema_tau: __, ...older } = full;
    expect([cfgRows(older).rows['EMA'], cfgRows(null).rows['EMA']]).toEqual([undefined, undefined]);
    const sans = cfgRows(null, { ...config, weights: 'D:/runs/shapes/best.folo' }).rows, unres = cfgRows(null).rows;
    expect([sans['Model']?.textContent, sans['Device']?.textContent, ...['Model', 'Device', 'Dataset'].map((k) => !!sans[k]?.querySelector('.mono')), unres['Optimizer']?.textContent, !!unres['Optimizer']?.previousElementSibling?.querySelector('.sub'), unres['Initial LR']?.textContent, unres['Batch']?.textContent, unres['Warmup']]).toEqual(['folo-s', 'gpu:0', false, false, false, 'Auto', true, '0.01', '16', undefined]);
    const short = { ...config, epochs: 15, amp: true, head: 'o2o' as const }, rShort = cfgRows(resolveTrain(short, 1920, 8, 120), short).rows;
    expect([rShort['Close mosaic']?.textContent, rShort['Close mosaic']?.querySelector('.ui-note')?.textContent, rShort['Precision']?.textContent, rShort['Head']?.textContent, unres['Close mosaic']?.textContent, unres['Precision']?.textContent, unres['Head']?.textContent]).toEqual(['last 7 epochs (requested 10)', '(requested 10)', 'Mixed precision (f16)', 'End-to-end (no NMS)', 'last 10 epochs', 'f32', 'NMS (one-to-many)']);

    resetSubcase();
    const line = "folo train --data D:/data/fasteners --model folo-s --name 'Bob''s run'";
    for (const layout of [{}, { compact: true }, { essential: true }]) {
      const t = mountCfg({ cli: line, ...layout });
      expect([t.querySelector('.cli pre.line')?.textContent, t.querySelector('.cli pre.line')?.getAttribute('aria-label')]).toEqual([line, 'PowerShell command']);
    }
    const writeCli = stubClipboard(), tCli = mountCfg({ cli: line, runId: 'run_7d1e' });
    findControl(tCli.querySelector('.cli')!, 'Copy command').click(); await Promise.resolve(); expect(writeCli).toHaveBeenCalledWith(line);
    const header = tCli.querySelector('#config header')!, buttons = qa<HTMLButtonElement>('button', header), svgs = buttons.map((b) => b.querySelector('svg')?.innerHTML ?? '');
    expect([header.querySelector('.run-id')?.textContent, buttons.length, Boolean(svgs[0]), Boolean(svgs[1]), svgs[0] !== svgs[1], tCli.querySelector('.cli .shell')?.textContent]).toEqual(['run_7d1e', 2, true, true, true, "In PowerShell (for the server's machine):"]);
    const ok = vi.spyOn(toast, 'success'); findControl(header, 'Copy command').click();
    await vi.waitFor(() => expect(ok).toHaveBeenCalledWith('PowerShell command copied', "The run's folo train command, for the server's machine.")); expect(writeCli).toHaveBeenCalledWith(line);
    const tNoCli = mountCfg({ cli: null, runId: 'run_7d1e' });
    expect([tNoCli.querySelector('.cli'), qa('#config header button', tNoCli).map((b) => b.getAttribute('aria-label') ?? b.textContent?.trim())]).toEqual([null, ['Copy JSON']]);
    const tPhone = mountCfg({ essential: true, resolved: null }), lists = qa('dl', tPhone).map((dl) => ({ fold: dl.closest('details')?.querySelector('summary')?.textContent ?? null, group: dl.querySelector('.group')?.textContent ?? null, keys: qa('dt', dl).map((dt) => dt.firstChild?.textContent?.trim()) }));
    expect([lists[0], lists.slice(1).map((l) => l.fold), tPhone.querySelectorAll('details[open]').length]).toEqual([{ fold: null, group: null, keys: ['Dataset', 'Model', 'Epochs', 'Batch', 'Image size', 'Device'] }, ['More training settings', 'Augmentation'], 0]);

    const emptyEpoch: Epoch = makeEpoch(1, 0, { val: { map50: 0, map50_95: 0, precision: 0, recall: 0, per_class: [] }, duration_s: 1 });
    for (const [epochs, ended, expected] of [[[], true, 'No per-class results: it ended before its first validation.'], [[], false, 'Per-class metrics appear after the first validation pass.'], [[emptyEpoch], true, 'No per-class results: no class has a box in the validation images.']] as const) {
      expect(textOf(mountRunView(() => <PerClass classes={['circle']} epochs={[...epochs]} version={0} loading={false} ended={ended} />).target.querySelector('.none'))).toBe(expected);
    }
    const withRow = (cls: string, row: Epoch['val']['per_class'][number]) => mountRunView(() => <PerClass classes={[cls]} epochs={[{ ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [row] } }]} version={0} loading={false} />).target;
    const long = 'platelet_cluster_with_overlapping_red_blood_cells_partially', nameEl = withRow(long, { class: 0, map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5 }).querySelector<HTMLElement>('td.c-name .truncate')!;
    expect([textOf(nameEl), nameEl.getAttribute('title'), qa('td.num', withRow('cell', { class: 0, map50: 0.0009, map50_95: 0.00042, precision: 0.0002, recall: 0.4 })).map(textOf)]).toEqual([long, long, ['0.00042', '·', '0.001', '0.00020', '0.400']]);
    const nearZero = withRow('circle', { class: 0, map50: 0.0001, map50_95: 0.00004, precision: 0.0001, recall: 0.01 });
    expect([textOf(nearZero.querySelector('#per-class .meta')), textOf(nearZero.querySelector('th.bar-col .sr-only'))]).toEqual(['epoch 1 · bars 0–0.000042', 'AP50-95 bar, scaled to 0–0.000042']);
  });

  const OOM = 'the GPU ran out of memory (wgpu backend: Out of Memory)';
  const SYSTEM = { cpu: { name: 'cpu', threads: 8, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [{ ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 16 * 2 ** 30, util: 0 }], features: [] } as unknown as SystemInfo;
  const failed = (error: string, c: Partial<TrainConfig> = {}): Run => makeRun({ error, config: c });
  const shortRun = (status: Run['status']): Run => makeRun({ status, error: status === 'failed' ? 'dataset folder is gone' : null, epochs: 5, config: { epochs: 5 }, model_id: 'm_1', best: { epoch: 5, map50_95: 0.012 } });
  function showOutcome(run: Run, extra: Partial<OutcomeProps> = {}) {
    const { target } = mountRunView(() => <Outcome run={run} elapsed={960} onresume={vi.fn()} warnings={[]} system={null} {...extra} />);
    const inside = (sel: string) => qa<HTMLElement>('a, button', target).filter((b) => b.closest(sel)), buttons = inside('.c-acts');
    return { target, buttons, labels: buttons.map(textOf), acts: () => inside('.c-acts'), more: () => inside('.c-detail').map(textOf), title: () => target.querySelector('.c-title')?.textContent, msg: () => textOf(target.querySelector('.c-msg')), raw: () => target.querySelector('.c-detail code')?.textContent };
  }

  it('handles Outcome OOM forecasts, failure/warning/stopped/queued states, DeleteRun guards, and queueState seed hygiene', async () => {
    const rF = showOutcome(failed(OOM), { system: SYSTEM });
    expect(textOf(rF.acts()[0])).toBe('Review with smaller settings');
    await until(() => !rF.acts()[0]?.getAttribute('aria-busy'), 'forecast');
    expect([textOf(rF.acts()[0]), rF.acts()[0]?.getAttribute('href'), rF.more()]).toEqual([expect.stringMatching(/^Review with batch 8 · ~13\.6 GiB$/), '#/runs/new?from=run_a2f0&batch=8', [expect.stringMatching(/^Review at 640 px, batch 19 · ~\d+\.\d GiB$/), expect.stringMatching(/^Review with folo-s, batch 16 · ~\d+\.\d GiB$/)]]);

    resetSubcase();
    const r = showOutcome(failed(OOM)), detail = r.target.querySelector<HTMLElement>('.c-detail')!;
    expect([r.title(), r.msg().includes('Batch 32 at 960 px'), r.msg().includes('did not fit, at epoch 23.'), r.msg().includes('wgpu'), r.labels, r.buttons[0]?.getAttribute('href'), r.more(), detail.hidden, r.raw()]).toEqual(['Ran out of GPU memory', true, true, false, ['Review with batch 16', 'More fixes'], '#/runs/new?from=run_a2f0&batch=16', ['Review at 640 px', 'Review with folo-s'], true, 'wgpu backend: Out of Memory']);
    r.buttons[1]!.click(); flushSync();
    expect([detail.hidden, r.buttons[1]!.getAttribute('aria-expanded'), detail.querySelector('a')?.getAttribute('href'), r.labels.includes('Resume'), r.msg().includes('wgpu')]).toEqual([false, 'true', '#/runs/new?from=run_a2f0&imgsz=640', false, false]);
    expect(showOutcome({ ...failed(OOM), step: 2900 }).msg()).toContain('did not fit, at epoch 24.');
    const small = showOutcome(failed(OOM, { batch: 2 }));
    expect([small.labels, small.more(), small.buttons[0]?.getAttribute('href')]).toEqual([['Review at 640 px', 'More fixes'], ['Review with folo-s', 'Review with batch 1'], '#/runs/new?from=run_a2f0&imgsz=640']);
    const oldOom = showOutcome(failed('gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use)'));
    expect([oldOom.title(), oldOom.raw()?.includes('tried to allocate 2.25 GiB')]).toEqual(['Ran out of GPU memory', true]);

    const onresume = vi.fn(), rNon = showOutcome(failed('dataset folder D:/data/shapes-hard is gone'), { onresume });
    expect([rNon.title(), rNon.msg(), rNon.labels, rNon.more()]).toEqual(['Failed in epoch 23', 'dataset folder D:/data/shapes-hard is gone', ['Resume', 'Details'], ['New run like this']]);
    rNon.buttons[0]?.click(); expect(onresume).toHaveBeenCalledOnce();
    for (const [mock, mode, labels] of [[true, 'live', ['Details']], [false, 'live', ['Resume', 'Details']], [null, 'live', ['Resume', 'Details']], [null, 'mock', ['Details']]] as const) { hub.serverMock = mock; hub.mode = mode; hub.features = ['queue_control', 'run_cursors']; expect(showOutcome(failed('gone')).labels).toEqual([...labels]); }
    teardownRoute();

    const err = 'io error at D:/data/bccd copy/images/train/BloodImage_00307.jpg: The system cannot find the path specified. (os error 3)', dataErr = { ...failed(err), error_code: 'data_error', epoch: 1, step: 25, steps_per_epoch: 13, best: null };
    const d1 = showOutcome(dataErr, { elapsed: 30, datasetName: 'bccd-copy' });
    expect([d1.title(), d1.msg(), d1.labels, d1.buttons[0]!.getAttribute('href'), d1.raw()]).toEqual(['Failed in epoch 2', 'Files of dataset bccd-copy went missing or changed during training.', ['Check dataset', 'Start again', 'Details'], '#/datasets/ds_shapes_hard', err]);
    const d2 = showOutcome(dataErr, { elapsed: 30, datasetName: 'bccd-copy', datasetRemoved: true });
    expect([d2.labels, d2.target.querySelector('a[href^="#/datasets/"]')]).toEqual([['Start again', 'Details'], null]);

    const rw = showOutcome(shortRun('completed'), { warnings: [SHORT_WARN, WARMUP_WARN] });
    expect([rw.target.querySelectorAll('.callout').length, qa('.c-title', rw.target).map((t) => t.textContent), textOf(rw.target.querySelector('.c-also .c-msg')), rw.labels, rw.buttons[0]?.getAttribute('href'), /lr0|warmup_epochs/.test(rw.target.querySelector('.c-detail')?.textContent ?? '')]).toEqual([1, ['Completed in 16m 00s', 'Too short to learn:'], '125 optimizer steps', ['Train 10 epochs', 'Why?'], '#/runs/new?from=run_a2f0&epochs=10', false]);
    const fifteen = SHORT_WARN.replace('125 optimizer steps (5 epochs × 25', '195 optimizer steps (15 epochs × 13').replace('at least 8 epochs', 'at least 16 epochs');
    const learned = showOutcome({ ...shortRun('completed'), epochs: 15, config: { ...shortRun('completed').config, epochs: 15 }, best: { epoch: 15, map50_95: 0.545 } }, { warnings: [fifteen] });
    expect([learned.target.querySelector('.c-also .c-title')?.textContent, learned.labels[0], /mAP near 0|learn anything/.test(learned.target.querySelector('.c-detail')?.textContent ?? '')]).toEqual(['More epochs would likely improve this:', 'Train 30 epochs', false]);
    for (const [status, labels] of [['stopped', ['Train 10 epochs', 'Resume', 'Open model', 'Try in Playground', 'Why?']], ['failed', ['Resume', 'Details']]] as const) {
      const s = showOutcome(shortRun(status), { warnings: [SHORT_WARN] });
      expect([s.target.querySelectorAll('.callout').length, s.target.querySelector('.c-also .c-title')?.textContent, s.labels]).toEqual([1, 'Too short to learn:', [...labels]]);
    }
    const detailW = showOutcome({ ...shortRun('failed'), error_code: 'data_error', error: 'io error at D:/x.jpg: not found' }, { warnings: [SHORT_WARN] }).target.querySelector('.c-detail')!;
    expect([qa('.d-head', detailW).map((h) => h.textContent), detailW.querySelector('.d-head + code.raw')?.textContent, detailW.querySelector('.d-head + code.raw + .alts + .d-head + .why') !== null]).toEqual([['Error message', 'Too short to learn'], 'io error at D:/x.jpg: not found', true]);
    for (const map50_95 of [0.073, 0]) expect(showOutcome({ ...shortRun('completed'), best: { epoch: 5, map50_95 } }).target.querySelector('.callout')).toBeNull();
    const early = { ...shortRun('completed'), epoch: 4, epochs: 5, best: { epoch: 2, map50_95: 0.01 } };
    expect([showOutcome(early, { warnings: [SHORT_WARN] }).target.querySelector('.c-text')?.textContent?.includes('stopped early at epoch 4 of 5: no better score after epoch 2'), showOutcome({ ...early, epoch: 5 }, { warnings: [SHORT_WARN] }).target.querySelector('.c-text')?.textContent?.includes('stopped early')]).toEqual([true, false]);
    const liveWarn = showOutcome(shortRun('running'), { warnings: [SHORT_WARN, WARMUP_WARN] }), note = liveWarn.target.querySelector<HTMLElement>('[aria-label="Schedule warning"]')!;
    expect([liveWarn.target.querySelectorAll('.callout').length, note.querySelector('.c-title')?.textContent, textOf(note.querySelector('.c-msg')), liveWarn.labels]).toEqual([1, 'Too short to learn:', '125 optimizer steps', ['Train 10 epochs', 'Why?']]);
    for (const [over, title, msg, labels] of [
      [{ status: 'stopped', error: null, started: '2026-11-07T06:00:03Z', epoch: 0, best: null, model_id: null }, 'Stopped during its first epoch', 'No epoch had finished, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, started: null, epoch: 0, best: null, model_id: null }, 'Stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, epoch: 3, best: null, model_id: 'm_1' }, 'Stopped at epoch 3', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1' }, 'Interrupted: the server stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', started: null, epoch: 0, best: null, model_id: null }, 'Interrupted: the server stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1', cloud: { provider: 'remote', phase: 'released' } as Run['cloud'] }, 'Interrupted: the worker stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
    ] as const) { const s = showOutcome(makeRun(over)); expect([s.title(), s.msg(), s.labels]).toEqual([title, msg, [...labels]]); }
    const queuedRun = makeRun({ status: 'queued', started: null, finished: null, epoch: 0, step: 0, best: null, error: null, queue_position: 2 }), snippet = (html: string) => () => fromHTML(html);
    for (const [extra, title, acts] of [[{ waitingTitle: '2nd in queue', waitingActions: snippet('<button>Start next</button>') }, '2nd in queue', ['Start next']], [{}, 'Waiting to start', []]] as const) {
      const qr = showOutcome(queuedRun, { elapsed: null, waiting: snippet('<span>Starts after shapes-hard-l.</span>'), ...extra });
      expect([qr.title(), qa('.c-acts button', qr.target).map(textOf)]).toEqual([title, [...acts]]);
    }

    const model = (id: string, name: string, run_id: string | null, bytes = 2 ** 20, source: Model['source'] = 'run') => ({ id, name, run_id, bytes, source }) as Model;
    for (const [list, unit, expected] of [
      [[model('m_f6f1', 'shapes-n-best', 'run_f6f1', 6 * 2 ** 20), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1', 6 * 2 ** 20), model('m_other', 'other-best', 'run_0000', 2 ** 20)], undefined, { description: "Deletes the run, its metric history and its weights on disk: 2 models (shapes-n-best, shapes-n-last), 12.0 MiB. This can't be undone.", button: 'Delete run and 2 models' }],
      [[model('copy', 'copy', 'run_f6f1', 10, 'file')], undefined, { description: "Deletes the run and its metric history. It has no saved weights. This can't be undone.", button: 'Delete run' }],
      [[model('m_f6f1', 'n-best', 'run_f6f1', 1000)], 'metric' as const, { button: 'Delete run and 1 model' }],
      [undefined, undefined, { description: "Deletes the run and its metric history. Its weights and models are deleted too. This can't be undone.", button: 'Delete run' }],
    ] as const) expect(deleteWords({ id: 'run_f6f1' }, list ? [...list] : undefined, unit)).toMatchObject(expected);

    const api = setupHub('normal'); let answer!: (m: Model[]) => void;
    const models = vi.spyOn(api, 'models').mockImplementation(() => new Promise((r) => (answer = r))), runSig = signal<{ id: string; name: string } | null>(null);
    mountRunView(() => <DeleteRun run={runSig.get()} onclose={() => runSig.set(null)} />); expect(models).not.toHaveBeenCalled();
    runSig.set({ id: 'run_f6f1', name: 'shapes-n' }); flushSync();
    const dlgText = () => document.querySelector('dialog')!.textContent!;
    expect([models.mock.calls.length, dlgText().includes('Its weights and models are deleted too.'), dlgText().includes('no saved weights')]).toEqual([1, true, false]);
    answer([model('m_f6f1', 'shapes-n-best', 'run_f6f1'), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1')]);
    await until(() => dlgText().includes('2 models (shapes-n-best, shapes-n-last)'), 'models loaded'); expect(dlgText()).toContain('Delete run and 2 models');
    runSig.set(null); flushSync(); runSig.set({ id: 'run_f6f1', name: 'shapes-n' }); flushSync();
    expect([models.mock.calls.length, dlgText().includes('Its weights and models are deleted too.')]).toEqual([2, true]);
    answer([]); await until(() => dlgText().includes('It has no saved weights.'), 'empty models');
    models.mockRejectedValue(new Error('offline')); mountRunView(() => <DeleteRun run={{ id: 'run_f6f1', name: 'shapes-n' }} onclose={() => {}} />);
    await Promise.resolve(); await Promise.resolve(); flushSync(); expect(dlgText()).toContain('Its weights and models are deleted too.');

    resetSubcase();
    const api2 = setupHub('normal'); let finishDelete!: () => void;
    const del = vi.spyOn(api2, 'deleteRun').mockImplementation(() => new Promise<void>((r) => (finishDelete = r))); vi.spyOn(api2, 'models').mockResolvedValue([]);
    const run2 = signal<{ id: string; name: string } | null>({ id: 'run_f6f1', name: 'shapes-n' }), onclose = vi.fn(() => run2.set(null)), ondeleted = vi.fn();
    mountRunView(() => <DeleteRun run={run2.get()} onclose={onclose} ondeleted={ondeleted} />);
    const dialog = document.querySelector<HTMLDialogElement>('dialog')!, cancelBtn = findControl(dialog, 'Cancel', 'footer button'), confirmBtn = findControl(dialog, /Delete/, 'footer button');
    confirmBtn.click(); flushSync(); const cancelEvent = new Event('cancel', { cancelable: true }); dialog.dispatchEvent(cancelEvent); cancelBtn.click(); flushSync();
    expect([del.mock.calls.length, cancelBtn.disabled, confirmBtn.disabled, cancelEvent.defaultPrevented, onclose.mock.calls.length]).toEqual([1, true, true, true, 0]);
    finishDelete(); await until(() => run2.get() === null && !dialog.open && ondeleted.mock.calls.length === 1, 'delete done'); expect(onclose).toHaveBeenCalled();

    resetSubcase();
    const api3 = new MockApi('normal', 0), estimate = vi.spyOn(api3, 'estimateRun'); setupHub(api3);
    const queued = (id: string, place: number, seed: number) => ({ id, name: id, status: 'queued', queue_position: place, config: makeConfig({ name: 'a', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 30, device: 'auto', seed }) }) as unknown as Run;
    const qRuns = [queued('run_front', 1, 18446744073709551615), queued('run_exact', 2, 9007199254740991), queued('run_me', 3, 0)];
    mountRunView(() => { queueState({ run: () => qRuns[2], live: new LiveRun(() => null), others: new Resource(async () => qRuns), system: new Resource(async () => ({ features: ['queue_control', 'run_estimate'] }) as unknown as SystemInfo) }); return <span />; });
    await until(() => estimate.mock.calls.length === 2, '2 estimates');
    const sent = estimate.mock.calls.map((c) => c[0]);
    expect([sent.map((b) => b.name), 'seed' in sent[0]!, sent[1]!.seed]).toEqual([['run_front', 'run_exact'], false, 9007199254740991]);
  });
});
