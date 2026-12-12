// @vitest-environment happy-dom
// SSE-to-run-list reconciliation across Overview, SidebarLive, RunWatch, and Run detail (playtest R15 + R1/R2 review).
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { STREAM_GRACE_MS, streamedStatus } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import { runsChanged } from '$lib/api/runs';
import type { Run } from '$lib/api/types';
import { parse, router } from '$lib/router';
import RunWatch from '$lib/shell/RunWatch.tsx';
import SidebarLive from '$lib/shell/SidebarLive';
import { activeRuns, effectiveRuns, noteRunEnded, watched } from '$lib/shell/runList';
import Overview from './Overview';
import { makeCloud } from './run/testHelpers';
import { idleRuns, onTeardown, openRoute, q, resetSubcase, stubDescriptor, teardownRoute, tickFake, unmountViews, until } from './routeTestHarness.testing';
import RunPage from './Run';

afterEach(teardownRoute);

const txt = (sel: string, t: HTMLElement) => q(sel, t)?.textContent ?? '';
const isIdle = (t: HTMLElement) => [txt('.facts', t).includes('nothing training'), txt('.live', t).includes('Nothing is training')];

async function setupLiveCase(opts: {
  runsImpl?: (call: number, list: Run[], signal?: AbortSignal) => Promise<Run[]>;
  withShell?: boolean;
  path?: string;
  page?: () => JSX.Element;
  seedWatched?: boolean;
  prep?: (ctx: { api: MockApi; liveRun: Run; runs: Run[]; initialList: Run[] }) => void;
} = {}) {
  const api = new MockApi('normal', 0);
  const liveRun = (await api.runs()).find((r) => r.status === 'running')!;
  const runs = await idleRuns();
  const initialList = runs.map((r) => (r.id === liveRun.id ? liveRun : r));
  const byId = new Map<string, RunEventHandlers>();
  let [eventOpens, runsCalls] = [0, 0];
  api.runEvents = (id, h) => (eventOpens++, byId.set(id, h), () => {});
  api.run = async () => liveRun;
  if (opts.runsImpl) api.runs = (sig?: AbortSignal) => opts.runsImpl!(++runsCalls, initialList, sig);
  if (opts.seedWatched) watched.runs = initialList;
  opts.prep?.({ api, liveRun, runs, initialList });

  const renderPage = opts.page ?? (() => <Overview />);
  const code = opts.withShell === false ? renderPage : () => (<><SidebarLive collapsed={false} />{renderPage()}<RunWatch /></>);
  const { target } = openRoute(opts.path ?? '/', code, { api });
  return {
    api, target, liveRun, runs, initialList, byId,
    handlers: () => byId.get(liveRun.id) ?? {},
    emitStatus: (status: 'completed' | 'stopped') => { byId.get(liveRun.id)?.status?.({ status, error: null }); flush(); },
    waitLive: () => until(() => txt('.facts', target).includes('1 run training') && streamedStatus(liveRun.id) === 'running', 'live'),
    get eventOpens() { return eventOpens; },
    get runsCalls() { return runsCalls; },
  };
}

describe('Overview & shell live reconciliation', () => {
  it('withholds the planned chart ETA from stream loss until a fresh measurement arrives', async () => {
    vi.useFakeTimers();
    stubDescriptor(HTMLElement.prototype, 'clientWidth', { get: () => 800 });
    const ctx = await setupLiveCase({ runsImpl: async (_, list) => list });
    await tickFake(20);
    const labels = () => txt('.live .chart-body .plot svg', ctx.target);
    const all = q<HTMLElement>('[aria-label="Chart range"] button:last-child', ctx.target)!;
    all.click();
    await tickFake(20);
    expect(labels()).toContain('ETA ');
    ctx.handlers().connection?.('reconnecting');
    await tickFake(STREAM_GRACE_MS + 1);
    expect(labels()).toContain('last known');
    expect(labels()).not.toContain('ETA ');
    ctx.handlers().connection?.('open');
    flush();
    expect(labels()).toContain('last known');
    ctx.handlers().status?.({ status: 'running', error: null });
    await tickFake(20);
    expect(labels()).toContain('ETA ');
  });

  it('keeps the last measurements without claiming a live ETA while the worker is unreachable', async () => {
    const ctx = await setupLiveCase({ runsImpl: async (_, list) => list });
    await ctx.waitLive();
    const cloud = makeCloud({ phase: 'training', unanswered_since: new Date().toISOString() });
    ctx.handlers().cloud?.(cloud);
    const card = () => txt('.live .card', ctx.target);
    const sidebar = () => q('a.live-run', ctx.target)?.getAttribute('aria-label');
    await until(() => card().includes('Awaiting worker'), 'worker offline');
    expect(card()).toContain('Last throughput');
    expect(card()).toContain('Worker not answering');
    expect(sidebar()).toContain('Worker not answering');
    expect(sidebar()).not.toContain(' left');
    expect(activeRuns()).toMatchObject({ training: 1, live: false, held: true });

    ctx.handlers().cloud?.({ ...cloud, unanswered_since: null });
    await until(() => !card().includes('Awaiting worker'), 'worker online');
    expect(card()).not.toContain('Last throughput');
    expect(sidebar()).not.toContain('Worker not answering');
    expect(activeRuns()).toMatchObject({ training: 1, live: true, held: false });
  });

  it('reconciles SSE completion without oscillation, advances queued runs on stop, and preserves terminal state on refresh failure/epoch switch', async () => {
    let resolveNext: ((v: Run[]) => void) | null = null;
    const ctx = await setupLiveCase({ runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : new Promise<Run[]>((res) => (resolveNext = res))) });
    await until(
      () => txt('.facts', ctx.target).includes('1 run training') && txt('.live .card h2', ctx.target) === ctx.liveRun.name && q('a.live-run', ctx.target) && activeRuns().training === 1 && streamedStatus(ctx.liveRun.id) === 'running',
      'live state',
    );
    expect(ctx.eventOpens).toBe(1);
    const seqBefore = watched.source!.committedSeq;

    const liveRegion = q('[aria-live="polite"]', ctx.target)!;
    const announcements: string[] = [];
    const obs = new MutationObserver(() => { const s = liveRegion.textContent?.trim(); if (s) announcements.push(s); });
    obs.observe(liveRegion, { childList: true, characterData: true, subtree: true });
    onTeardown(() => obs.disconnect());

    ctx.emitStatus('completed');
    expect([...isIdle(ctx.target), txt('#recent-runs tbody', ctx.target).includes(ctx.liveRun.name), txt('#recent-runs tbody', ctx.target).includes('Completed'), q('a.live-run', ctx.target), ctx.eventOpens, ctx.runsCalls, Boolean(resolveNext)]).toEqual([
      true, true, true, true, null, 1, 2, true,
    ]);
    expect(activeRuns()).toMatchObject({ training: 0, live: false });

    resolveNext!(ctx.initialList.map((r) => (r.id === ctx.liveRun.id ? { ...r, status: 'completed' } : r)));
    await until(() => watched.source!.committedSeq > seqBefore, 'committed list');
    flush();
    expect([txt('.facts', ctx.target).includes('nothing training'), txt('#recent-runs tbody', ctx.target).includes('Completed'), q('a.live-run', ctx.target), ctx.eventOpens, announcements.some((a) => a.includes('started training'))]).toEqual([
      true, true, null, 1, false,
    ]);

    // Advances live slot to queued run on SSE stop.
    let nextRun!: Run;
    const qCtx = await setupLiveCase({
      withShell: false,
      prep: ({ api, liveRun, runs }) => {
        const nextBase = runs.find((r) => r.id !== liveRun.id)!;
        nextRun = { ...nextBase, status: 'queued' as const, queue_position: 1, epoch: 0, step: 0, best: null, cloud: undefined };
        const list = runs.map((r) => (r.id === liveRun.id ? liveRun : r.id === nextRun.id ? nextRun : r));
        api.run = async (id) => list.find((r) => r.id === id)!;
        api.runs = () => new Promise<Run[]>(() => {});
        watched.runs = list;
      },
    });
    await qCtx.waitLive();
    qCtx.emitStatus('stopped');
    expect([
      txt('.facts', qCtx.target).includes('nothing training'),
      txt('.live .card h2', qCtx.target),
      txt('.live .card', qCtx.target).includes('Starting'),
      txt('#recent-runs tbody', qCtx.target).includes(qCtx.liveRun.name),
      txt('#recent-runs tbody', qCtx.target).includes('Stopped'),
    ]).toEqual([true, nextRun.name, true, true, true]);
    expect(activeRuns()).toMatchObject({ training: 0, queued: 1, live: false });

    // Keeps streamed terminal state across failed refresh, clears on server epoch switch.
    const fCtx = await setupLiveCase({ runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : Promise.reject(new ApiError(0, 'offline', 'down'))) });
    await fCtx.waitLive();
    fCtx.emitStatus('completed');
    await until(() => fCtx.runsCalls >= 2, 'refresh attempt');
    await Promise.resolve(); flush();
    expect(isIdle(fCtx.target)).toEqual([true, true]);
    hub.epoch++; flush();
    watched.runs = fCtx.initialList; flush();
    expect(activeRuns().training).toBe(1);
  });

  it('retires stale overrides on healthy resume, holds across aborted invalidate(), and prevents stale SSE overriding terminal poll (R1/R2)', async () => {
    const rCtx = await setupLiveCase({ runsImpl: (call, list) => (call === 2 ? Promise.reject(new ApiError(0, 'offline', 'down')) : Promise.resolve(list)) });
    await rCtx.waitLive();
    rCtx.emitStatus('stopped');
    await until(() => rCtx.runsCalls === 2, 'failed refresh');
    await Promise.resolve(); flush();
    expect([txt('.facts', rCtx.target).includes('nothing training'), q('a.live-run', rCtx.target)]).toEqual([true, null]);

    await watched.source!.refresh(); flush();
    await until(() => txt('.facts', rCtx.target).includes('1 run training') && txt('.live .card h2', rCtx.target) === rCtx.liveRun.name && q('a.live-run', rCtx.target) && streamedStatus(rCtx.liveRun.id) === 'running', 'resumed live run');
    rCtx.api.runs = () => Promise.reject(new ApiError(0, 'offline', 'down'));
    noteRunEnded({ ...rCtx.liveRun, status: 'stopped' }); flush();
    expect(effectiveRuns(rCtx.initialList)?.find((r) => r.id === rCtx.liveRun.id)?.status).toBe('running');

    // Keeps terminal override across aborted invalidate() until replacement refresh commits.
    let resolveThird: ((v: Run[]) => void) | null = null;
    const aCtx = await setupLiveCase({
      runsImpl: (call, list, sig) =>
        call === 1 ? Promise.resolve(list) : call === 2 ? new Promise<Run[]>((_, rej) => sig?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')), { once: true })) : new Promise<Run[]>((res) => (resolveThird = res)),
    });
    await aCtx.waitLive();
    expect(aCtx.eventOpens).toBe(1);
    aCtx.emitStatus('completed');
    expect(aCtx.runsCalls).toBe(2);
    await Promise.resolve();
    runsChanged();
    const thirdSeq = watched.source!.requestSeq;
    expect(aCtx.runsCalls).toBe(3);
    await Promise.resolve(); await Promise.resolve(); flush();
    expect([...isIdle(aCtx.target), q('a.live-run', aCtx.target), aCtx.eventOpens]).toEqual([true, true, null, 1]);
    resolveThird!(aCtx.initialList.map((r) => (r.id === aCtx.liveRun.id ? { ...r, status: 'completed' } : r)));
    await until(() => watched.source!.committedSeq >= thirdSeq, 'third commit');
    flush();
    expect([txt('.facts', aCtx.target).includes('nothing training'), aCtx.eventOpens]).toEqual([true, 1]);

    // Terminal SSE during initial load reconciles; older running SSE cannot beat fresh terminal poll.
    const iCtx = await setupLiveCase({
      withShell: false, seedWatched: true,
      prep: ({ api }) => { api.runMetrics = () => new Promise(() => {}); api.runs = () => new Promise<Run[]>(() => {}); },
    });
    await until(() => txt('.facts', iCtx.target).includes('1 run training') && txt('.live .card h2', iCtx.target) === iCtx.liveRun.name, 'initial live');
    iCtx.emitStatus('completed');
    expect([...isIdle(iCtx.target), txt('#recent-runs tbody', iCtx.target).includes('Completed')]).toEqual([true, true, true]);

    unmountViews(); watched.runs = undefined;
    const pCtx = await setupLiveCase({ withShell: false, seedWatched: true });
    await pCtx.waitLive();
    watched.runs = pCtx.initialList.map((r) => (r.id === pCtx.liveRun.id ? { ...r, status: 'completed' } : r)); flush();
    expect(isIdle(pCtx.target)).toEqual([true, true]);
  });

  it('reconciles Run detail SSE during initial load (ignoring historical runs) and retires stale override via Overview fallback poll (R2 Sol P2)', async () => {
    let doneRun!: Run;
    const liveRunId = (await new MockApi('normal', 0).runs()).find((r) => r.status === 'running')!.id;
    const ctx = await setupLiveCase({
      path: `/runs/${liveRunId}`,
      page: () => <RunPage />,
      runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : new Promise<Run[]>(() => {})),
      prep: ({ api, liveRun, runs }) => {
        doneRun = runs.find((r) => r.id !== liveRun.id)!;
        api.run = (id) => (id === liveRun.id ? new Promise<Run>(() => {}) : Promise.resolve(doneRun));
        api.runMetrics = (id) => (id === liveRun.id ? new Promise(() => {}) : Promise.resolve({ steps: [], epochs: [] }));
      },
    });
    await until(() => activeRuns().training === 1 && q('a.live-run', ctx.target) && ctx.byId.has(ctx.liveRun.id), 'live run page');
    expect(ctx.runsCalls).toBe(1);
    ctx.emitStatus('completed');
    expect(activeRuns()).toMatchObject({ training: 0, live: false });
    expect([q('a.live-run', ctx.target), ctx.runsCalls]).toEqual([null, 2]);
    router.route = parse(`#/runs/${doneRun.id}`); flush();
    await until(() => streamedStatus(doneRun.id) === 'completed', 'historical run');
    expect(ctx.runsCalls).toBe(2);

    // Overview fallback Resource retires stale terminal override when shell stays stale.
    resetSubcase();
    vi.useFakeTimers();
    let failShell = false;
    const fb = await setupLiveCase({
      runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : call === 2 ? Promise.reject(new ApiError(0, 'offline', 'down')) : failShell ? new Promise<Run[]>(() => {}) : Promise.resolve(list)),
    });
    await tickFake(10);
    expect([txt('.facts', fb.target).includes('1 run training'), streamedStatus(fb.liveRun.id)]).toEqual([true, 'running']);
    fb.emitStatus('stopped');
    await tickFake(10);
    expect([fb.runsCalls, watched.since !== null, ...isIdle(fb.target)]).toEqual([2, true, true, true]);
    failShell = true;
    await tickFake(2000);
    expect(txt('.facts', fb.target)).toContain('nothing training');
    failShell = false;
    await tickFake(3000);
    await tickFake(10);
    expect([watched.since !== null, txt('.facts', fb.target).includes('1 run training'), txt('.live .card h2', fb.target)]).toEqual([true, true, fb.liveRun.name]);
  });
});
