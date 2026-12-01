// @vitest-environment happy-dom
// Sprint 13 Studio regressions: router navigation/guard edge cases, chart/ZoomStage NaN/Inf guards,
// and queueState optimistic rollback & SSE sequencing safety.
import { effect, flush, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { LiveRun } from '$lib/api/live';
import { Resource } from '$lib/api/resource';
import type { Run, SystemInfo } from '$lib/api/types';
import Histogram from '$lib/charts/Histogram.tsx';
import LineChart from '$lib/charts/LineChart';
import { logDomain, niceDomain } from '$lib/charts/domain';
import { downsample } from '$lib/charts/downsample';
import { yExtentOf } from '$lib/charts/lineAxes';
import { pickNearest } from '$lib/charts/lineHover';
import { parse, router } from '$lib/router';
import { clampPan, zoomToward } from './playground/ZoomStage';
import { queueState } from './run/queueState';
import { deferred, fireKey, mountRoot, mountView, onTeardown, q, qa, resetSubcase, saveRouteState, setupHub, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

describe('Sprint 13 router, charts/ZoomStage non-finite guards, and queueState rollback safety', () => {
  it('handles go("/")/no-op replace without guard churn or subscription leaks, and completes sync-proceed hashchange', () => {
    saveRouteState();
    history.replaceState(null, '', '/');
    router.route = parse('');
    const seen: string[] = [];
    const unguard = router.guard((to) => (seen.push(to.path), true));
    onTeardown(unguard);
    const [pushSpy, replaceSpy] = [vi.spyOn(history, 'pushState'), vi.spyOn(history, 'replaceState')];

    router.go('/');
    expect([seen, pushSpy.mock.calls.length]).toEqual([[], 0]);
    router.go('/runs', { replace: true });
    expect(seen).toEqual(['/runs']);
    seen.length = 0; replaceSpy.mockClear();

    let effectRuns = 0;
    const trigger = signal(0);
    mountRoot(() => effect(() => { trigger.get(); effectRuns++; router.go('/runs', { replace: true }); }));
    flush();
    expect([effectRuns, seen, replaceSpy.mock.calls.length]).toEqual([1, [], 0]);
    router.go('/datasets', { replace: true }); flush();
    expect(effectRuns).toBe(1);
    unguard();

    router.go('/runs', { replace: true });
    const goSpy = vi.spyOn(history, 'go').mockImplementation(() => {});
    onTeardown(router.guard((_to, proceed) => (proceed(), false)));
    history.replaceState(null, '', '#/datasets');
    window.dispatchEvent(new HashChangeEvent('hashchange'));
    expect([router.route.name, goSpy.mock.calls.length]).toEqual(['datasets', 0]);
  });

  it('sanitizes NaN/Inf/negative inputs in chart domains, pickNearest, downsample, ZoomStage, LineChart, and Histogram', async () => {
    const ext = niceDomain(-1e308, 1e308);
    expect([Number.isFinite(ext.domain[0]), Number.isFinite(ext.domain[1]), ext.ticks.every(Number.isFinite)]).toEqual([true, true, true]);
    expect([logDomain(0.1, Number.POSITIVE_INFINITY), logDomain(Number.NaN, 10)]).toEqual([[0.1, 1], [0.1, 1]]);
    const rev = logDomain(100, 1);
    expect(rev[0]).toBeLessThan(rev[1]);

    const [xScale, yScale] = [(v: number) => v * 10, (v: number) => 100 - v * 100];
    expect([
      pickNearest(() => true, () => true, [{ id: 'solo', label: 'solo', color: '#f00', points: [{ x: 3, y: 0.7 }] }], xScale, yScale, 30, 30, 12),
      pickNearest(() => true, () => true, [{ id: 's', label: 's', color: '#0f0', points: [{ x: Number.NaN, y: 1 }, { x: 2, y: Number.POSITIVE_INFINITY }, { x: 5, y: 0.4 }] }], xScale, yScale, 50, 60, 12),
    ]).toEqual(['solo', 's']);

    const pts = Array.from({ length: 96 }, (_, i) => ({ x: i, y: i === 2 ? 5 : 1 }));
    pts[1] = { x: Number.NaN, y: 100 };
    const sampled = downsample(pts, 10);
    expect([sampled.some((p) => p.x === 2 && p.y === 5), sampled.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)), yExtentOf(undefined, [{ id: 's', label: 's', color: '#f00', points: pts }], false)[1] < 10]).toEqual([
      true, true, true,
    ]);

    const z1 = zoomToward({ z: 2, tx: 10, ty: -5 }, Number.NaN, 100, 100, 400, 300);
    expect([
      clampPan(Number.NaN, 400, 2), clampPan(10, Number.POSITIVE_INFINITY, 2), clampPan(10, 400, Number.NaN),
      Number.isFinite(z1.z) && Number.isFinite(z1.tx) && Number.isFinite(z1.ty),
      zoomToward({ z: Number.NaN, tx: Number.NaN, ty: Number.NaN }, 2, Number.NaN, 50, 400, 300),
    ]).toEqual([0, 0, 0, true, { z: 2, tx: 0, ty: 0 }]);

    const { target } = mountView(() => (
      <div>
        <LineChart
          label="Loss" yLog xDomain={[1, 2]} markers={[{ x: 1, y: 0, label: 'invalid-log-y' }]}
          series={[
            { id: 'a', label: 'train', color: 'var(--chart-1)', points: [{ x: Number.NaN, y: 1 }, { x: 1, y: 0.5 }, { x: 2, y: 0.25 }] },
            { id: 'band', label: 'band', color: 'var(--chart-2)', points: [{ x: 1, y: 0.5 }, { x: 2, y: 0.25 }], lower: [{ x: 1, y: 0 }, { x: 2, y: 0.1 }] },
          ]}
        />
        <Histogram label="Empty hist" edges={[]} counts={[]} marker={{ x: 0.5, label: 'median' }} />
        <div class="dirty-hist"><Histogram label="Dirty hist" edges={[0, 0.5, 1, 1.5]} counts={[Number.NaN, -3, 4]} marker={{ x: Number.NaN, label: 'bad' }} /></div>
      </div>
    ), { flush: false });
    for (const el of qa('.plot, .hist', target)) { Object.defineProperty(el, 'clientWidth', { value: 400, configurable: true }); el.dispatchEvent(new Event('resize')); }
    flush();
    expect([qa('svg[aria-roledescription=chart]', target).length, target.innerHTML.includes('NaN'), target.innerHTML.includes('Infinity')]).toEqual([3, false, false]);

    const [lineSvg, lineSpoken] = [q<SVGSVGElement>('.chart svg[aria-roledescription=chart]', target)!, q('.chart [aria-live]', target)!];
    for (const [key, want] of [['Home', '0.5'], ['End', '0.25']] as const) {
      fireKey(lineSvg, key); await tick(); await Promise.resolve(); flush();
      expect([lineSpoken.textContent?.includes(want), lineSpoken.textContent?.includes('NaN')]).toEqual([true, false]);
    }
    expect(lineSvg.innerHTML).not.toContain('NaN');

    const [dirtySvg, readout] = [q<SVGSVGElement>('.dirty-hist svg', target)!, q('.dirty-hist .readout', target)!];
    dirtySvg.dispatchEvent(new FocusEvent('focus'));
    fireKey(dirtySvg, 'Home'); flush();
    expect([readout.textContent?.includes('0 boxes'), readout.textContent?.includes('NaN')]).toEqual([true, false]);
    fireKey(dirtySvg, 'ArrowRight'); flush();
    expect([readout.textContent?.includes('0 boxes'), readout.textContent?.includes('-3')]).toEqual([true, false]);
  });

  async function setupQueueHarness(opts: { runsPoll: (mk: (id: string, pos: number) => Run) => Run[]; onSecondRun: (id: string, mk: (id: string, pos: number) => Run) => Promise<Run> }) {
    const api = setupHub('normal');
    const sample = (await api.runs())[0]!;
    const mk = (id: string, pos: number): Run => ({ ...sample, id, name: id, status: 'queued', queue_position: pos });
    const [initial, poll, moveGate] = [[mk('r1', 1), mk('r2', 2)], opts.runsPoll(mk), deferred<never>()];
    vi.spyOn(api, 'moveRun').mockReturnValue(moveGate.promise);
    let emitQueue!: (ev: { position: number; waiting: number }) => void;
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => ((emitQueue = (ev) => h.queue?.(ev)), () => {}));
    vi.spyOn(api, 'runMetrics').mockResolvedValue({ steps: [], epochs: [] });
    vi.spyOn(api, 'runLogs').mockResolvedValue({ lines: [], total: 0 });
    vi.spyOn(api, 'runs').mockResolvedValue(poll);
    vi.spyOn(api, 'system').mockResolvedValue({ features: ['queue_control'] } as unknown as SystemInfo);
    let runCall = 0;
    const runSpy = vi.spyOn(api, 'run').mockImplementation((id) => (++runCall === 1 ? Promise.resolve(mk(id, 2)) : opts.onSecondRun(id, mk)));

    let live!: LiveRun; let state!: ReturnType<typeof queueState>; let others!: Resource<Run[]>;
    mountRoot(() => {
      live = new LiveRun(() => 'r2');
      others = new Resource(() => api.runs()); others.set(initial);
      const sys = new Resource(() => Promise.resolve({ features: ['queue_control'] } as unknown as SystemInfo));
      sys.set({ features: ['queue_control'] } as unknown as SystemInfo);
      state = queueState({ run: () => live.run, live, others, system: sys });
    });
    await until(() => live.run?.id === 'r2' && live.run?.queue_position === 2, 'r2 at pos 2');
    return { mk, initial, poll, moveGate, emitQueue: (ev: { position: number; waiting: number }) => emitQueue(ev), runSpy, live, state, others };
  }

  it('guards queueState rollback against late detail refresh and SSE-confirmed optimistic position', async () => {
    const refreshGate = deferred<Run>();
    let refreshAsked = false;
    const h = await setupQueueHarness({ runsPoll: (mk) => [mk('r1', 1), mk('r2', 2), mk('r3', 3)], onSecondRun: () => ((refreshAsked = true), refreshGate.promise) });
    const pending = h.state.move({ action: 'up' });
    expect([h.live.run?.queue_position, h.others.data?.find((r) => r.id === 'r2')?.queue_position]).toEqual([1, 1]);
    h.others.set(h.poll);
    h.emitQueue({ position: 3, waiting: 3 });
    expect(h.live.run?.queue_position).toBe(3);
    h.moveGate.reject(new ApiError(500, 'err', 'server failed'));
    await pending; await until(() => refreshAsked, 'detail refresh requested');
    h.emitQueue({ position: 4, waiting: 4 });
    expect(h.live.run?.queue_position).toBe(4);
    refreshGate.resolve(h.mk('r2', 3));
    await Promise.resolve(); await Promise.resolve();
    expect(h.others.data).not.toBe(h.initial);
    expect([h.others.data?.length, h.live.run?.queue_position]).toEqual([3, 4]);

    resetSubcase();
    const h2 = await setupQueueHarness({ runsPoll: (mk) => [mk('r2', 1), mk('r1', 2)], onSecondRun: (id, mk) => Promise.resolve(mk(id, 1)) });
    const pending2 = h2.state.move({ action: 'up' });
    expect(h2.live.run?.queue_position).toBe(1);
    h2.emitQueue({ position: 1, waiting: 2 });
    h2.moveGate.reject(new ApiError(503, 'network', 'connection dropped'));
    await pending2; await Promise.resolve(); await Promise.resolve();
    expect([h2.live.run?.queue_position, h2.runSpy.mock.calls.length]).toEqual([1, 2]);
  });
});
