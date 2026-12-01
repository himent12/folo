// @vitest-environment happy-dom
// RunCharts KPI strip, four metric charts, synchronized crosshair, loss scale fallback, Samples, and SampleInspector.
import { flush as flushSync, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { ETA_PENDING } from '$lib/api/progress';
import type { Epoch, Run, Step } from '$lib/api/types';
import type { EvalSource } from '$lib/evaluated';
import { prefs } from '$lib/prefs';
import RunCharts from './RunCharts';
import { RunModel } from './runModel';
import Samples, { imageFileName, SampleInspector } from './Samples';
import { findControl, makeEpoch, makeStep, mountRunView, qa, resetSubcase, setupHub, teardownRoute, textOf, until, withClientWidth } from './testHelpers';

afterEach(teardownRoute);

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

describe('RunCharts & KPI strip', () => {
  it('renders live/completed KPIs, mosaic-off captions, history errors, zero detections, and immediate unit-fit on late first non-zero validation', async () => {
    const base = await new MockApi('normal', 0).run('run_7d1e');
    const run = { ...base, status: 'running' as const, epoch: 1, epochs: 5, step: 3, steps_per_epoch: 50, eta_s: 240, best: null };
    let { target } = showCharts(run, { steps: [makeStep(3)] });
    expect(tile(target, 'Epoch')).toEqual({ value: '1/ 5', sub: '1%' });
    expect(tile(target, 'Time left')).toEqual({ value: '—', sub: ETA_PENDING });

    ({ target } = showCharts({ ...run, step: 50 }, { steps: [makeStep(50)] }));
    expect(tile(target, 'Time left')?.value).toBe('4m');
    ({ target } = showCharts({ ...run, epoch: 0, step: 0, eta_s: null }));
    expect(tile(target, 'Epoch')?.sub).toBe('Starting the first epoch…');

    const run2 = { ...base, status: 'running' as const, epoch: 2, epochs: 5, step: 100, steps_per_epoch: 50, eta_s: 240, best: { epoch: 1, map50_95: 0.312 } };
    ({ target } = showCharts(run2, { steps: [makeStep(100)], epochs: [makeEpoch(1, 0.312), makeEpoch(2, 0.3)] }));
    expect(tile(target, 'mAP50-95 · latest')).toEqual({ value: '0.300', sub: '▼ 0.012 vs last · best 0.312' });
    expect(tile(target, 'Precision / Recall')?.value).toBe('0.500 / 0.400');

    ({ target } = showCharts({ ...run2, status: 'completed', epoch: 5 }, { steps: [makeStep(250)], epochs: [1, 2, 3, 4, 5].map((n) => makeEpoch(n, n === 1 ? 0.312 : 0.3)) }));
    expect(tile(target, 'mAP50-95 · final')?.sub).toBe('best 0.312 · ep 1');
    expect([!!tile(target, 'Duration'), tile(target, 'Time left'), !!tile(target, 'Final throughput')]).toEqual([true, undefined, true]);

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
    expect(target.textContent).toContain("Could not load this run's metrics");
    expect(target.textContent).not.toMatch(/Waiting for the first|after the first epoch/);
    findControl(target, 'Retry').click();
    expect(retried).toBe(1);

    const zeroVal = { map50: 0, map50_95: 0, precision: 0, recall: 0, best_f1_conf: 1, per_class: [] };
    ({ target } = showCharts({ ...base, status: 'running', best: { epoch: 1, map50_95: 0 } }, { epochs: [makeEpoch(1, 0, { val: zeroVal })] }));
    expect([tile(target, 'mAP50-95')?.sub, tile(target, 'Precision / Recall')?.sub]).toEqual(['no detections yet', 'no detections yet']);
    expect(target.textContent).not.toMatch(/best 0\.000|conf 1\.00/);

    const steps = new AppendLog<Step>(), epochs = new AppendLog<Epoch>();
    steps.push(makeStep(115)); epochs.push(makeEpoch(1, 0));
    const version = signal(1);
    const mFit = new RunModel({ run: { ...base, status: 'running', epoch: 3, epochs: 5, step: 115, steps_per_epoch: 50, best: null }, steps, epochs, get version() { return version.get(); } });
    const fit = mFit.unitFit(() => mFit.mapSeries.get(), () => 240);
    expect(fit.get()?.domain).toEqual([0, 1]);
    epochs.push(makeEpoch(2, 0.0015, { val: { map50: 0.0015, map50_95: 0.0015, precision: 0.0015, recall: 0.0015, best_f1_conf: 0.3, per_class: [] } }));
    version.set(2);
    expect(fit.get()?.domain).toEqual([0, 0.0016]);
  });

  it('renders four charts, toggles LR/Throughput, applies end marks, syncs crosshairs, and handles loss log fallback', async () => {
    const base = await new MockApi('normal', 0).run('run_7d1e');
    const evalOn: EvalSource = { datasetId: base.config.dataset_id, datasetName: 'shapes', split: 'val', fallback: null };
    let { target } = showCharts({ ...base, status: 'completed', epoch: 2, best: { epoch: 1, map50_95: 0.3 } }, { steps: [makeStep(50), makeStep(100)], epochs: [makeEpoch(1), makeEpoch(2)], evalOn });
    const title = (t: Element) => t.textContent!.replace(t.querySelector('.meta')?.textContent ?? '', '').trim();
    expect(qa('.run-chart .title', target).map(title)).toEqual(['Validation mAP', 'Training loss', 'Precision / Recall', 'Learning rate']);
    expect(target.querySelector('[role=tablist], select[aria-label="Metric to chart"]')).toBeNull();
    const legend = (id: string) => qa(`#${id} .legend li .name`, target).map(textOf);
    expect(legend('chart-map')).toEqual(['mAP50-95', 'mAP50', 'best']);
    expect(legend('chart-pr')).toEqual(['precision', 'recall']);

    const steps300 = Array.from({ length: 300 }, (_, i) => makeStep(i + 1, 50, { imgs_per_s: i < 100 ? 20 : 40 }));
    const rIps = showCharts({ ...base, status: 'completed', epochs: 6, epoch: 6, step: 300 }, { steps: steps300, epochs: [makeEpoch(1), makeEpoch(2)] });
    const chartLr = () => rIps.target.querySelector('#chart-lr')!;
    expect(chartLr().querySelector('.title')!.firstChild?.textContent?.trim()).toBe('Learning rate');
    findControl(chartLr(), 'Throughput').click(); flushSync();
    expect([rIps.model.lrView.get(), chartLr().querySelector('.title')!.firstChild?.textContent?.trim(), qa('.legend li .name', chartLr()).map(textOf)]).toEqual(['ips', 'Throughput', ['img/s']]);
    expect([rIps.model.ipsSeries.get()[0]!.points[0]!.y, rIps.model.ipsSeries.get()[0]!.points.length, rIps.model.ips.get().n]).toEqual([20, 300, 120]);

    const steps130 = Array.from({ length: 130 }, (_, i) => makeStep(i + 1));
    expect(showCharts({ ...base, status: 'failed', epochs: 5, epoch: 2, step: 130, steps_per_epoch: 50 }, { steps: steps130, epochs: [makeEpoch(1), makeEpoch(2)] }).model.failEvent.get()).toEqual({ x: 2.6, label: 'failed during epoch 3' });
    for (const status of ['completed', 'stopped', 'running'] as const) {
      expect(showCharts({ ...base, status, epochs: 5, epoch: 2, step: 130, steps_per_epoch: 50 }, { steps: steps130, epochs: [makeEpoch(1), makeEpoch(2)] }).model.failEvent.get()).toBeUndefined();
    }

    for (const n of [1201, 1202, 1999]) {
      const steps = Array.from({ length: n }, (_, i) => makeStep(i + 1, 100, { lr: 1e-3 * (1 - i / n), imgs_per_s: 30 + (i % 7) }));
      const { model } = showCharts({ ...base, status: 'completed', epochs: 20, epoch: 20, step: n, steps_per_epoch: 100 }, { steps, epochs: [makeEpoch(1), makeEpoch(2)] });
      const last = steps.at(-1)!, lr = model.lrSeries.get()[0]!.points;
      expect(lr.at(-1)).toEqual({ x: last.step / 100, y: last.lr });
      expect(lr.length).toBeLessThanOrEqual(1201);
      expect([model.ipsSeries.get()[0]!.points.at(-1)!.x, model.ipsSeries.get()[0]!.points.length]).toEqual([last.step / 100, n]);
    }

    const first = (m: RunModel) => [m.mapSeries.get()[0]!, m.prSeries.get()[0]!, m.lossSeries.get().find((s) => s.id === 'total')!, m.lrSeries.get()[0]!, m.ipsSeries.get()[0]!];
    const rest = (m: RunModel) => [m.mapSeries.get()[1]!, m.prSeries.get()[1]!, ...m.lossSeries.get().filter((s) => s.id !== 'total' && !s.ghost)];
    const data = { steps: [makeStep(50), makeStep(100)], epochs: [makeEpoch(1), makeEpoch(2)] };
    const liveM = showCharts({ ...base, status: 'running' }, data).model;
    expect(first(liveM).map((s) => s.end)).toEqual(['live', 'live', 'live', 'live', 'live']);
    expect(rest(liveM).map((s) => s.end)).toEqual([undefined, undefined, undefined, undefined, undefined]);
    for (const status of ['stopped', 'failed'] as const) {
      const ended = showCharts({ ...base, status }, data).model;
      expect(first(ended).map((s) => s.end)).toEqual([status, status, status, status, status]);
      expect(rest(ended).map((s) => s.end)).toEqual([status, status, status, status, status]);
      expect(ended.lossSeries.get().find((s) => s.ghost)!.end).toBeUndefined();
    }
    const doneM = showCharts({ ...base, status: 'completed', epoch: 2, best: { epoch: 1, map50_95: 0.3 } }, data).model;
    expect(first(doneM).map((s) => s.end)).toEqual([undefined, undefined, undefined, undefined, undefined]);
    expect(rest(doneM).map((s) => s.end)).toEqual([undefined, undefined, undefined, undefined, undefined]);

    await withClientWidth(600, async () => {
      const { target: tX } = showCharts(
        { ...base, status: 'completed', epoch: 3, epochs: 3, step: 150, steps_per_epoch: 50, best: { epoch: 3, map50_95: 0.3 } },
        { steps: [makeStep(50), makeStep(100), makeStep(150)], epochs: [makeEpoch(1, 0.1), makeEpoch(2, 0.2), makeEpoch(3, 0.3)] },
      );
      const svg = tX.querySelector<SVGSVGElement>('#chart-map svg[aria-roledescription=chart]')!;
      svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true })); flushSync(); await tick();
      for (const id of ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']) {
        expect(tX.querySelector(`#${id} line.cursor`), id).not.toBeNull();
        expect(tX.querySelector(`#${id} .legend`)?.textContent, id).toContain('Epoch 1');
      }
      svg.dispatchEvent(new FocusEvent('blur')); flushSync(); await tick();
      for (const id of ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']) expect(tX.querySelector(`#${id} line.cursor`), id).toBeNull();

      const doneRun = { ...base, status: 'completed' as const, epoch: 2, epochs: 2, step: 100, steps_per_epoch: 50 };
      const epochs = [makeEpoch(1), makeEpoch(2)];
      const f1 = showCharts(doneRun, { steps: [makeStep(50), makeStep(100)], epochs });
      f1.model.smoothing.set('0'); f1.model.scale.set('lin'); flushSync();
      expect([prefs.lossSmoothing, prefs.lossScale]).toEqual(['0', 'lin']);
      const f2 = showCharts(doneRun, { steps: [makeStep(50), makeStep(100)], epochs });
      expect([f2.model.smoothing.get(), f2.model.scale.get()]).toEqual(['0', 'lin']);

      prefs.lossScale = 'log';
      const zero = showCharts(doneRun, { steps: [makeStep(50, 50, { loss: { box: 0, cls: 0, dfl: 0, total: 0 } }), makeStep(100, 50, { loss: { box: -0.2, cls: 0, dfl: 0, total: -0.2 } })], epochs });
      expect([zero.model.lossLogStatus.get().fallbackLinear, zero.model.lossFit(() => 266).get()?.log]).toEqual([true, false]);
      expect(zero.target.querySelector('#chart-loss .trigger')?.textContent).toContain('Raw · Linear');
      expect(zero.target.querySelector('#chart-loss .meta')?.textContent).toContain('values ≤ 0');

      const mixed = showCharts(doneRun, { steps: [makeStep(50, 50, { loss: { box: 0.5, cls: 1, dfl: 1, total: 2.5 } }), makeStep(100, 50, { loss: { box: 0, cls: 0.8, dfl: 0.7, total: 1.5 } })], epochs });
      expect([mixed.model.lossLogStatus.get().skippedNonPositive, mixed.model.lossFit(() => 266).get()?.log]).toEqual([true, true]);
      expect(mixed.target.querySelector('#chart-loss .meta')?.textContent).toContain('≤ 0 omitted');
      const lossSvg = mixed.target.querySelector('#chart-loss svg[aria-roledescription=chart]')!;
      expect(lossSvg.innerHTML).not.toContain('NaN');
      expect(qa('.end-label', lossSvg).map(textOf).sort()).toEqual(['cls', 'dfl', 'total']);

      prefs.lossSmoothing = '0.98'; prefs.lossScale = 'log';
      const ghostOnly = showCharts(doneRun, { steps: [makeStep(50, 50, { loss: { box: -10, cls: 0, dfl: 0, total: -10 } }), makeStep(100, 50, { loss: { box: 0, cls: 0, dfl: 0, total: 1 } })], epochs });
      expect([ghostOnly.model.lossLogStatus.get().fallbackLinear, ghostOnly.model.lossFit(() => 266).get()?.log]).toEqual([true, false]);
      expect(ghostOnly.target.querySelector('#chart-loss .trigger')?.textContent).toContain('EMA 0.98 · Linear');
    });
  });
});

describe('SampleInspector, imageFileName & Samples rewind', () => {
  it('steps via buttons/arrows, suppresses arrows under top modal, caches file names per API, and rewinds picked epochs safely', async () => {
    const api = setupHub('normal');
    const done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const { samples, epoch } = await api.runSamples(done.id);
    const files = await Promise.all(
      samples.slice(0, 2).map(async (s) => (await api.datasetImages('ds_shapes', { offset: Number(s.image_id.replace(/^\D+/, '')), limit: 1 })).images[0]!.file.split('/').pop()),
    );
    const index = signal<number | null>(0);
    mountRunView(() => <SampleInspector samples={samples} index={index.get()} onindex={(i) => index.set(i)} epoch={epoch} classes={['circle', 'square', 'triangle']} preds={(s) => s.pred} truth={(s) => s.truth} describe={() => ''} />);
    const title = () => document.querySelector('dialog h2')?.textContent;
    await until(() => title() === `${files[0]} · epoch ${epoch}`, 'first file title');
    expect(findControl(document, 'Previous', 'dialog footer button').disabled).toBe(true);
    findControl(document, 'Next', 'dialog footer button').click(); flushSync();
    expect(index.get()).toBe(1);
    await until(() => title() === `${files[1]} · epoch ${epoch}`, 'second file title');

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' })); flushSync();
    expect(index.get()).toBe(0);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    expect(index.get()).toBe(0);
    expect(document.querySelector('dialog footer .pos')!.getAttribute('aria-live')).toBe('polite');

    const topDialog = document.createElement('dialog');
    topDialog.open = true;
    document.body.appendChild(topDialog);
    try {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' })); flushSync();
      expect(index.get()).toBe(0);
    } finally { topDialog.remove(); }

    resetSubcase();
    const a = new MockApi('normal', 0), b = new MockApi('normal', 0), c = new MockApi('normal', 0);
    const ask = (m: MockApi, file: string) => vi.spyOn(m, 'datasetImages').mockResolvedValue({ total: 1, images: [{ id: 'img_3', file, split: 'val', width: 64, height: 64, boxes: [] }] });
    const fromA = ask(a, 'D:/a/one.jpg'), fromB = ask(b, 'E:/b/other.jpg'), spyC = vi.spyOn(c, 'datasetImages');
    hub.api = a;
    expect(await imageFileName('ds_x', 'img_3')).toBe('one.jpg');
    expect(await imageFileName('ds_x', 'img_3')).toBe('one.jpg');
    hub.api = b;
    expect(await imageFileName('ds_x', 'img_3')).toBe('other.jpg');
    expect([fromA.mock.calls.length, fromB.mock.calls.length]).toEqual([1, 1]);
    hub.api = c;
    expect(await imageFileName('ds_x', 'no_digits')).toBeNull();
    expect(spyC).not.toHaveBeenCalled();

    resetSubcase();
    const api2 = setupHub('normal');
    const done2 = (await api2.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const full = await api2.runSamples(done2.id, 10);
    const spy = vi.spyOn(api2, 'runSamples').mockImplementation(async (_id, ep) => ({ epoch: ep ?? 1, samples: ep === 5 ? full.samples.slice(0, 1) : full.samples.slice(0, 4) }));
    vi.spyOn(api2, 'imageUrl').mockResolvedValue('data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7');
    const epochsDone = signal(10);
    const { target } = mountRunView(() => <Samples runId={done2.id} classes={['circle', 'square', 'triangle']} epochsDone={epochsDone.get()} />);
    await until(() => target.querySelectorAll('.cell').length === 4, '4 samples');

    const sel = target.querySelector<HTMLSelectElement>('select[aria-label="Epoch"]')!;
    sel.value = '10'; sel.dispatchEvent(new Event('change', { bubbles: true }));
    await until(() => spy.mock.calls.some((call) => call[1] === 10) && target.querySelectorAll('.cell').length === 4, 'epoch 10');
    qa<HTMLButtonElement>('.cell', target)[2]!.click();
    await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector open');

    spy.mockClear(); epochsDone.set(5);
    await until(() => sel.value === 'latest' && target.querySelectorAll('.cell').length === 1 && !document.querySelector('dialog[open]'), 'rewind to 5');
    expect(spy.mock.calls.map((call) => call[1])).toEqual([5]);

    qa<HTMLButtonElement>('.cell', target)[0]!.click();
    await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector reopen');
    epochsDone.set(0);
    await until(() => !document.querySelector('dialog[open]'), 'inspector closed on 0 epochs');
  });
});
