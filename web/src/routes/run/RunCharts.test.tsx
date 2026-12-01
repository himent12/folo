// @vitest-environment happy-dom
// KPI strip, four run charts, synchronized crosshair, loss smoothing/log fallback, and live unit-fit axis.
import { flush as flushSync, signal, tick } from 'fw';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { MockApi } from '$lib/api/mock';
import { ETA_PENDING } from '$lib/api/progress';
import type { Epoch, Run, Step } from '$lib/api/types';
import { DEFAULT_SMOOTHING } from '$lib/charts/LossOptions';
import type { EvalSource } from '$lib/evaluated';
import { prefs } from '$lib/prefs';
import RunCharts from './RunCharts';
import { RunModel } from './runModel';
import { createDomEnv, findControl, makeEpoch, makeStep, normText, withClientWidth } from './testHelpers';

const env = createDomEnv();
let base: Run;

beforeEach(async () => {
  env.setup({ matchMedia: true });
  base = await new MockApi('normal', 0).run('run_7d1e');
});
afterEach(() => {
  env.teardown();
  prefs.lossSmoothing = DEFAULT_SMOOTHING;
  prefs.lossScale = 'log';
  localStorage.clear();
});

function show(run: Run, o: { steps?: Step[]; epochs?: Epoch[]; error?: unknown; retry?: () => void; evalOn?: EvalSource } = {}) {
  const steps = new AppendLog<Step>();
  const epochs = new AppendLog<Epoch>();
  steps.push(...(o.steps ?? []));
  epochs.push(...(o.epochs ?? []));
  let model!: RunModel;
  env.mount(() => {
    model = new RunModel({ run, steps, epochs, version: 1 });
    return <RunCharts model={model} loading={false} evalOn={o.evalOn ?? null} error={o.error} retry={o.retry ?? (() => {})} never={false} phone={false} />;
  });
  return { model };
}

const tile = (label: string) => {
  const t = [...env.target.querySelectorAll('.kpis .tile')].find((x) => x.querySelector('.label')?.textContent?.startsWith(label));
  return t ? { value: normText(t.querySelector('.value')), sub: t.querySelector('.sub')?.textContent?.trim() } : undefined;
};

describe('the live KPI strip', () => {
  it('shows epoch progress, settles Time left after epoch 1, and names start before step 1', () => {
    const run = { ...base, status: 'running' as const, epoch: 1, epochs: 5, step: 3, steps_per_epoch: 50, eta_s: 240, best: null };
    show(run, { steps: [makeStep(3)] });
    expect(tile('Epoch')).toEqual({ value: '1/ 5', sub: '1%' });
    expect(tile('Time left')).toEqual({ value: '—', sub: ETA_PENDING });

    show({ ...run, step: 50 }, { steps: [makeStep(50)] });
    expect(tile('Time left')?.value).toBe('4m');

    show({ ...run, epoch: 0, step: 0, eta_s: null });
    expect(tile('Epoch')?.sub).toBe('Starting the first epoch…');
  });

  it('shows delta vs last while training and switches to final/Duration/Final throughput on completion', () => {
    const run = { ...base, status: 'running' as const, epoch: 2, epochs: 5, step: 100, steps_per_epoch: 50, eta_s: 240, best: { epoch: 1, map50_95: 0.312 } };
    show(run, { steps: [makeStep(100)], epochs: [makeEpoch(1, 0.312), makeEpoch(2, 0.3)] });
    expect(tile('mAP50-95 · latest')).toEqual({ value: '0.300', sub: '▼ 0.012 vs last · best 0.312' });
    expect(tile('Precision / Recall')?.value).toBe('0.500 / 0.400');

    show({ ...run, status: 'completed', epoch: 5 }, { steps: [makeStep(250)], epochs: [1, 2, 3, 4, 5].map((n) => makeEpoch(n, n === 1 ? 0.312 : 0.3)) });
    expect(tile('mAP50-95 · final')?.sub).toBe('best 0.312 · ep 1');
    expect(tile('Duration')).toBeDefined();
    expect(tile('Time left')).toBeUndefined();
    expect(tile('Final throughput')).toBeDefined();
  });

  it.each([
    ['running ep 2', { status: 'running' as const, epoch: 2, step: 60 }, [], 'Mosaic off after epoch 2', undefined],
    ['failed ep 2', { status: 'failed' as const, epoch: 2, step: 60 }, [], 'Failed before mosaic off', undefined],
    ['stopped ep 2', { status: 'stopped' as const, epoch: 2, step: 80 }, [], 'Stopped before mosaic off', undefined],
    ['running ep 3', { status: 'running' as const, epoch: 3, step: 90 }, [], 'Mosaic off · final epoch', undefined],
    ['stopped mid ep 3', { status: 'stopped' as const, epoch: 2, step: 90 }, [], 'Mosaic off from epoch 3', 'Mosaic off from epoch 3 until the run stopped part-way through epoch 3'],
    ['failed ep 3', { status: 'failed' as const, epoch: 3, step: 90 }, [], 'Mosaic off from epoch 3', undefined],
    ['failed after 2 finished', { status: 'failed' as const, epoch: 2, step: 80 }, [makeEpoch(1), makeEpoch(2)], 'Failed before mosaic off', 'Failed after 2 finished epochs: mosaic was to be off after epoch 2'],
  ])('mosaic-off caption (%s)', (_label, over, epochs, cap, full) => {
    const run = {
      ...base,
      config: { ...base.config, epochs: 3, augment: { ...base.config.augment, close_mosaic: 1 } },
      resolved: null,
      epochs: 3,
      steps_per_epoch: 40,
      best: null,
      ...over,
    };
    const { model } = show(run, { steps: [makeStep(run.step, 40)], epochs });
    expect(model.closeText.get().cap).toBe(cap);
    if (full) expect(model.closeText.get().full).toBe(full);
  });
});

describe('history errors, zero detections, and unit-fit axis', () => {
  it('shows Retry on history load error instead of Waiting for the first validation', () => {
    let retried = 0;
    show(base, { error: new Error('HTTP 500'), retry: () => retried++ });
    expect(env.target.textContent).toContain("Could not load this run's metrics");
    expect(env.target.textContent).not.toMatch(/Waiting for the first|after the first epoch/);
    findControl(env.target, 'Retry').click();
    expect(retried).toBe(1);
  });

  it('says "no detections yet" when all validation metrics are 0', () => {
    const zeroVal = { map50: 0, map50_95: 0, precision: 0, recall: 0, best_f1_conf: 1, per_class: [] };
    show({ ...base, status: 'running', best: { epoch: 1, map50_95: 0 } }, { epochs: [makeEpoch(1, 0, { val: zeroVal })] });
    expect(tile('mAP50-95')?.sub).toBe('no detections yet');
    expect(tile('Precision / Recall')?.sub).toBe('no detections yet');
    expect(env.target.textContent).not.toMatch(/best 0\.000|conf 1\.00/);
  });

  it('fits a late first non-zero validation at once instead of holding the all-zero 0–1 axis', () => {
    const steps = new AppendLog<Step>();
    const epochs = new AppendLog<Epoch>();
    steps.push(makeStep(115));
    epochs.push(makeEpoch(1, 0));
    const version = signal(1);
    const model = new RunModel({
      run: { ...base, status: 'running', epoch: 3, epochs: 5, step: 115, steps_per_epoch: 50, best: null },
      steps,
      epochs,
      get version() { return version.get(); },
    });
    const fit = model.unitFit(() => model.mapSeries.get(), () => 240);
    expect(fit.get()?.domain).toEqual([0, 1]);
    epochs.push(makeEpoch(2, 0.0015, { val: { map50: 0.0015, map50_95: 0.0015, precision: 0.0015, recall: 0.0015, best_f1_conf: 0.3, per_class: [] } }));
    version.set(2);
    expect(fit.get()?.domain).toEqual([0, 0.0016]);
  });
});

describe('the four run charts', () => {
  it('renders the four panels, toggles LR/Throughput, marks failed epoch, and preserves last step', () => {
    const evalOn: EvalSource = { datasetId: base.config.dataset_id, datasetName: 'shapes', split: 'val', fallback: null };
    show({ ...base, status: 'completed', epoch: 2, best: { epoch: 1, map50_95: 0.3 } }, { steps: [makeStep(50), makeStep(100)], epochs: [makeEpoch(1), makeEpoch(2)], evalOn });
    const title = (t: Element) => t.textContent!.replace(t.querySelector('.meta')?.textContent ?? '', '').trim();
    expect([...env.target.querySelectorAll('.run-chart .title')].map(title)).toEqual(['Validation mAP', 'Training loss', 'Precision / Recall', 'Learning rate']);
    expect(env.target.querySelector('[role=tablist], select[aria-label="Metric to chart"]')).toBeNull();
    const legend = (id: string) => [...env.target.querySelectorAll(`#${id} .legend li .name`)].map(normText);
    expect(legend('chart-map')).toEqual(['mAP50-95', 'mAP50', 'best']);
    expect(legend('chart-pr')).toEqual(['precision', 'recall']);

    // Throughput toggle in fourth chart header.
    const steps300 = Array.from({ length: 300 }, (_, i) => makeStep(i + 1, 50, { imgs_per_s: i < 100 ? 20 : 40 }));
    const { model: mIps } = show({ ...base, status: 'completed', epochs: 6, epoch: 6, step: 300 }, { steps: steps300, epochs: [makeEpoch(1), makeEpoch(2)] });
    const chartLr = () => env.target.querySelector('#chart-lr')!;
    expect(chartLr().querySelector('.title')!.firstChild?.textContent?.trim()).toBe('Learning rate');
    findControl(chartLr(), 'Throughput').click();
    flushSync();
    expect(mIps.lrView.get()).toBe('ips');
    expect(chartLr().querySelector('.title')!.firstChild?.textContent?.trim()).toBe('Throughput');
    expect([...chartLr().querySelectorAll('.legend li .name')].map(normText)).toEqual(['img/s']);
    expect(mIps.ipsSeries.get()[0]!.points[0]!.y).toBe(20);
    expect(mIps.ipsSeries.get()[0]!.points.length).toBe(300);
    expect(mIps.ips.get().n).toBe(120);

    // Failed event marker only on failed runs.
    const steps130 = Array.from({ length: 130 }, (_, i) => makeStep(i + 1));
    expect(show({ ...base, status: 'failed', epochs: 5, epoch: 2, step: 130, steps_per_epoch: 50 }, { steps: steps130, epochs: [makeEpoch(1), makeEpoch(2)] }).model.failEvent.get()).toEqual({ x: 2.6, label: 'failed during epoch 3' });
    for (const status of ['completed', 'stopped', 'running'] as const) {
      expect(show({ ...base, status, epochs: 5, epoch: 2, step: 130, steps_per_epoch: 50 }, { steps: steps130, epochs: [makeEpoch(1), makeEpoch(2)] }).model.failEvent.get()).toBeUndefined();
    }

    // Long run LR/throughput always end on the last step.
    for (const n of [1201, 1202, 1999]) {
      const steps = Array.from({ length: n }, (_, i) => makeStep(i + 1, 100, { lr: 1e-3 * (1 - i / n), imgs_per_s: 30 + (i % 7) }));
      const { model } = show({ ...base, status: 'completed', epochs: 20, epoch: 20, step: n, steps_per_epoch: 100 }, { steps, epochs: [makeEpoch(1), makeEpoch(2)] });
      const last = steps.at(-1)!;
      const lr = model.lrSeries.get()[0]!.points;
      expect(lr.at(-1)).toEqual({ x: last.step / 100, y: last.lr });
      expect(lr.length).toBeLessThanOrEqual(1201);
      expect(model.ipsSeries.get()[0]!.points.at(-1)!.x).toBe(last.step / 100);
      expect(model.ipsSeries.get()[0]!.points.length).toBe(n);
    }
  });

  it("applies status end marks to each chart's first and trailing lines", () => {
    const first = (m: RunModel) => [m.mapSeries.get()[0]!, m.prSeries.get()[0]!, m.lossSeries.get().find((s) => s.id === 'total')!, m.lrSeries.get()[0]!, m.ipsSeries.get()[0]!];
    const rest = (m: RunModel) => [m.mapSeries.get()[1]!, m.prSeries.get()[1]!, ...m.lossSeries.get().filter((s) => s.id !== 'total' && !s.ghost)];
    const data = { steps: [makeStep(50), makeStep(100)], epochs: [makeEpoch(1), makeEpoch(2)] };

    const live = show({ ...base, status: 'running' }, data).model;
    expect(first(live).map((s) => s.end)).toEqual(['live', 'live', 'live', 'live', 'live']);
    expect(rest(live).map((s) => s.end)).toEqual([undefined, undefined, undefined, undefined, undefined]);

    for (const status of ['stopped', 'failed'] as const) {
      const ended = show({ ...base, status }, data).model;
      expect(first(ended).map((s) => s.end)).toEqual([status, status, status, status, status]);
      expect(rest(ended).map((s) => s.end)).toEqual([status, status, status, status, status]);
      expect(ended.lossSeries.get().find((s) => s.ghost)!.end).toBeUndefined();
    }

    const done = show({ ...base, status: 'completed', epoch: 2, best: { epoch: 1, map50_95: 0.3 } }, data).model;
    expect(first(done).map((s) => s.end)).toEqual([undefined, undefined, undefined, undefined, undefined]);
    expect(rest(done).map((s) => s.end)).toEqual([undefined, undefined, undefined, undefined, undefined]);
  });

  it('synchronizes the crosshair cursor and legend readout across all four charts', async () => {
    await withClientWidth(600, async () => {
      show(
        { ...base, status: 'completed', epoch: 3, epochs: 3, step: 150, steps_per_epoch: 50, best: { epoch: 3, map50_95: 0.3 } },
        { steps: [makeStep(50), makeStep(100), makeStep(150)], epochs: [makeEpoch(1, 0.1), makeEpoch(2, 0.2), makeEpoch(3, 0.3)] },
      );
      const svg = env.target.querySelector<SVGSVGElement>('#chart-map svg[aria-roledescription=chart]')!;
      svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true }));
      flushSync();
      await tick();
      for (const id of ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']) {
        expect(env.target.querySelector(`#${id} line.cursor`), id).not.toBeNull();
        expect(env.target.querySelector(`#${id} .legend`)?.textContent, id).toContain('Epoch 1');
      }
      svg.dispatchEvent(new FocusEvent('blur'));
      flushSync();
      await tick();
      for (const id of ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']) {
        expect(env.target.querySelector(`#${id} line.cursor`), id).toBeNull();
      }
    });
  });

  it('persists loss smoothing/scale and safely falls back or omits <= 0 values on Log scale', async () => {
    const doneRun = { ...base, status: 'completed' as const, epoch: 2, epochs: 2, step: 100, steps_per_epoch: 50 };
    const epochs = [makeEpoch(1), makeEpoch(2)];
    const first = show(doneRun, { steps: [makeStep(50), makeStep(100)], epochs });
    first.model.smoothing.set('0');
    first.model.scale.set('lin');
    flushSync();
    expect([prefs.lossSmoothing, prefs.lossScale]).toEqual(['0', 'lin']);

    const second = show(doneRun, { steps: [makeStep(50), makeStep(100)], epochs });
    expect([second.model.smoothing.get(), second.model.scale.get()]).toEqual(['0', 'lin']);

    prefs.lossScale = 'log';
    const zero = show(doneRun, {
      steps: [makeStep(50, 50, { loss: { box: 0, cls: 0, dfl: 0, total: 0 } }), makeStep(100, 50, { loss: { box: -0.2, cls: 0, dfl: 0, total: -0.2 } })],
      epochs,
    });
    expect(zero.model.lossLogStatus.get().fallbackLinear).toBe(true);
    expect(zero.model.lossFit(() => 266).get()?.log).toBe(false);
    expect(env.target.querySelector('#chart-loss .trigger')?.textContent).toContain('Raw · Linear');
    expect(env.target.querySelector('#chart-loss .meta')?.textContent).toContain('values ≤ 0');

    await withClientWidth(600, () => {
      const mixed = show(doneRun, {
        steps: [makeStep(50, 50, { loss: { box: 0.5, cls: 1, dfl: 1, total: 2.5 } }), makeStep(100, 50, { loss: { box: 0, cls: 0.8, dfl: 0.7, total: 1.5 } })],
        epochs,
      });
      expect(mixed.model.lossLogStatus.get().skippedNonPositive).toBe(true);
      expect(mixed.model.lossFit(() => 266).get()?.log).toBe(true);
      expect(env.target.querySelector('#chart-loss .meta')?.textContent).toContain('≤ 0 omitted');
      const lossSvg = env.target.querySelector('#chart-loss svg[aria-roledescription=chart]')!;
      expect(lossSvg.innerHTML).not.toContain('NaN');
      expect([...lossSvg.querySelectorAll('.end-label')].map(normText).sort()).toEqual(['cls', 'dfl', 'total']);

      prefs.lossSmoothing = '0.98';
      prefs.lossScale = 'log';
      const ghostOnly = show(doneRun, {
        steps: [makeStep(50, 50, { loss: { box: -10, cls: 0, dfl: 0, total: -10 } }), makeStep(100, 50, { loss: { box: 0, cls: 0, dfl: 0, total: 1 } })],
        epochs,
      });
      expect(ghostOnly.model.lossLogStatus.get().fallbackLinear).toBe(true);
      expect(ghostOnly.model.lossFit(() => 266).get()?.log).toBe(false);
      expect(env.target.querySelector('#chart-loss .trigger')?.textContent).toContain('EMA 0.98 · Linear');
    });
  });
});
