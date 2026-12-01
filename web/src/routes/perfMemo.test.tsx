// @vitest-environment happy-dom
// Memoization and render-work invariants for high-frequency chart transforms and large table pipelines.
import { effect, flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { hub } from '$lib/api/index';
import type { Epoch, Run, Step } from '$lib/api/types';
import XYChart from '$lib/charts/XYChart';
import type { XYSeries } from '$lib/charts/xy';
import { router } from '$lib/router';
import { compareState } from './compare/state';
import { click, mountRoot, mountView, qa, setupHub, stubMatchMedia, teardownRoute, until } from './routeTestHarness.testing';
import { IPS_WINDOW, RunModel } from './run/runModel';
import Runs from './Runs';
import { sortRuns } from './runs/listState';

vi.mock('./runs/listState', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./runs/listState')>();
  return { ...actual, sortRuns: vi.fn(actual.sortRuns) };
});

beforeEach(() => { setupHub('normal', { bumpEpoch: true }); stubMatchMedia(false); });
afterEach(teardownRoute);

const makeStep = (step: number, epoch: number, lr: number, ips: number, total = 1.5): Step => ({
  step, epoch, loss: { total, box: total * 0.4, cls: total * 0.3, dfl: total * 0.3 }, lr, imgs_per_s: ips, eta_s: 120,
});

describe('Memoization invariants: RunModel, compareState, XYChart, and Runs sort pipeline', () => {
  it('memoizes RunModel lossLogStatus & computes lrFit/ipsFit/ips accurately across SSE steps', async () => {
    const [stepsLog, epochsLog, version] = [new AppendLog<Step>(), new AppendLog<Epoch>(), signal(0)];
    const run = signal<Run>({
      ...(await hub.api.runs())[0]!, id: 'run_perf', name: 'perf-run', status: 'running', finished: null,
      epoch: 1, epochs: 50, step: 1, steps_per_epoch: 100, best: null, eta_s: 120,
    });
    for (let i = 1; i <= 150; i++) stepsLog.push(makeStep(i, i <= 100 ? 1 : 2, 0.001 + i * 0.00001, 100 + (i % 20), 2.0 - i * 0.005));
    version.set(1);

    let logStatusRuns = 0;
    let model!: RunModel;
    mountRoot(() => {
      model = new RunModel({ get run() { return run.get(); }, steps: stepsLog, epochs: epochsLog, get version() { return version.get(); } });
      effect(() => { void model.lossLogStatus.get(); logStatusRuns++; });
    });
    flush();
    expect(logStatusRuns).toBe(1);

    const [lrDom, ipsDom, ips] = [model.lrFit(() => 200).get(), model.ipsFit(() => 200).get(), model.ips.get()];
    expect([Boolean(lrDom), lrDom!.domain[0] <= 0.00101, lrDom!.domain[1] >= 0.0025, Boolean(ipsDom), ipsDom!.domain[0], ipsDom!.domain[1] >= 100, ips.n, ips.trend.length]).toEqual([
      true, true, true, true, 0, true, IPS_WINDOW, IPS_WINDOW,
    ]);
    expect(ips.avg).toBeCloseTo(stepsLog.items.slice(-IPS_WINDOW).reduce((s, x) => s + x.imgs_per_s, 0) / IPS_WINDOW, 10);

    for (let i = 151; i <= 175; i++) { stepsLog.push(makeStep(i, 2, 0.0025, 110, 1.1)); version.set(i); flush(); }
    expect(logStatusRuns).toBe(1);
    stepsLog.push(makeStep(176, 2, 0.0025, 110, 0)); version.set(176); flush();
    expect([logStatusRuns, model.lossLogStatus.get().nonPositive > 0]).toEqual([2, true]);
  });

  it('reuses unchanged compareState series points/rev and XYChart paths across equivalent updates', async () => {
    const pair = (await hub.api.runs()).filter((r) => r.status === 'completed').slice(0, 2);
    expect(pair).toHaveLength(2);
    const [rA, rB] = pair as [Run, Run];
    const [mA0, mB0] = await Promise.all([hub.api.runMetrics(rA.id), hub.api.runMetrics(rB.id)]);
    let bumpB = false;
    vi.spyOn(hub.api, 'runMetrics').mockImplementation(async (id) => {
      if (id === rA.id) return structuredClone(mA0);
      const b = structuredClone(mB0);
      if (bumpB && b.epochs.length > 0) {
        const last = b.epochs.at(-1)!;
        b.epochs.push({ ...last, epoch: last.epoch + 1, val: { ...last.val, map50_95: last.val.map50_95 + 0.01 } });
      }
      return b;
    });

    router.go(`/runs/compare?ids=${rA.id},${rB.id}`, { replace: true });
    let st!: ReturnType<typeof compareState>;
    mountRoot(() => { st = compareState(); });
    await until(() => st.series.get().length === 2 && st.series.get()[0]!.points.length > 0 && st.series.get()[1]!.points.length > 0, 'series loaded');
    const [firstA, firstB] = [st.series.get()[0]!, st.series.get()[1]!];
    bumpB = true; await st.metrics.refresh(); flush();
    const [secondA, secondB] = [st.series.get()[0]!, st.series.get()[1]!];
    expect(secondA.points).toBe(firstA.points);
    expect(secondA.rev).toBe(firstA.rev);
    expect(secondB.points).not.toBe(firstB.points);
    expect(secondB.rev).not.toBe(firstB.rev);
    expect(st.valueOf(rA.id)).toBe(firstA.points.at(-1)?.y ?? null);
    st.metricId.set('m50'); flush();
    expect(st.series.get()[0]!.points).not.toBe(firstA.points);

    // XYChart path memoization.
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(480);
    const ptsA = [{ x: 0, y: 0.2 }, { x: 1, y: 0.8 }];
    const [ptsB, xDom, yDom, hl] = [signal([{ x: 0, y: 0.3 }, { x: 1, y: 0.6 }]), signal<[number, number]>([0, 1]), signal<[number, number]>([0, 1]), signal<string | null>(null)];
    const { target } = mountView(() => (
      <XYChart
        label="test xy" xDomain={xDom.get()} yDomain={yDom.get()} xTicks={[0, 0.5, 1]} yTicks={[0, 0.5, 1]} highlight={hl.get()}
        series={[{ id: 'a', label: 'A', color: 'var(--chart-1)', points: ptsA } as XYSeries, { id: 'b', label: 'B', color: 'var(--chart-2)', points: ptsB.get() } as XYSeries]}
        readout={() => <span>legend</span>} table={{ caption: 't', head: ['x', 'y'], rows: [] }}
      />
    ));
    const paths = () => qa<SVGPathElement>('path.line', target).map((p) => p.getAttribute('d'));
    const before = paths();
    expect([before.length, Boolean(before[0])]).toEqual([2, true]);
    xDom.set([0, 1]); yDom.set([0, 1]); flush();
    expect(paths()).toEqual(before);
    ptsB.set([{ x: 0, y: 0.1 }, { x: 1, y: 0.9 }]); flush();
    const after = paths();
    expect(after[0]).toBe(before[0]);
    expect(after[1]).not.toBe(before[1]);
    hl.set('a'); flush();
    expect(qa('path.line.context', target)).toHaveLength(1);
  });

  it('skips Runs re-sorting on clock ticks unless sorting by duration with a live run', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'Date'] });
    const seed = await hub.api.runs();
    const completed = seed.filter((r) => r.status === 'completed' && r.started && r.finished);
    const liveRun = seed.find((r) => r.status === 'running' && r.started && !r.finished);
    expect([completed.length > 0, Boolean(liveRun)]).toEqual([true, true]);
    vi.spyOn(hub.api, 'runs').mockResolvedValue([liveRun!, ...Array.from({ length: 10 }, (_, i) => ({ ...completed[i % completed.length]!, id: `run_done_${i}`, name: `done-${i}` }))]);
    router.go('/runs', { replace: true });
    const sortSpy = vi.mocked(sortRuns);
    const { target } = mountView(() => <Runs />);
    await until(() => qa('tbody tr', target).length === 11, '11 rows');

    sortSpy.mockClear();
    vi.advanceTimersByTime(65_000); flush();
    expect(sortSpy).not.toHaveBeenCalled();
    const durBtn = qa<HTMLButtonElement>('th button', target).find((b) => b.textContent?.includes('Duration'))!;
    expect(durBtn).toBeDefined();
    click(durBtn);
    expect(sortSpy).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(30_000); flush();
    expect(sortSpy).toHaveBeenCalledTimes(2);
  });
});
