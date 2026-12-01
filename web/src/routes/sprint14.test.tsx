// @vitest-environment happy-dom
// Sprint 14 Studio regressions: Live* null-id reset & viewSeq/heard hygiene, Benchmarks & LabelJobs URL state sync,
// ZoomStage blur/Escape/wheel drag cancellation & HUD focus recovery, CommandPalette same-tick reopen, and rowNav guards.
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Api, BenchEventHandlers } from '$lib/api/client';
import { LiveRun } from '$lib/api/live';
import { LiveBench } from '$lib/api/liveBench';
import { LiveLabelJob } from '$lib/api/liveLabel';
import { MockApi } from '$lib/api/mock';
import type { Bench, BenchEntry } from '$lib/api/types';
import { parse, router } from '$lib/router';
import CommandPalette from '$lib/shell/CommandPalette';
import { rowNav } from '$lib/ui/rowNav';
import Benchmarks from './Benchmarks';
import LabelJobs from './LabelJobs';
import * as benchListState from './bench/listState';
import * as labelListState from './label/listState';
import ZoomStage from './playground/ZoomStage';
import {
  btn, click, deferred, fireKey, hostEl, mountRoot, mountView, onTeardown, openRoute,
  paletteItems, q, qa, setupHub, stubDialogEnv, stubMatchMedia, teardownRoute, typeIn, unmountViews, until,
} from './routeTestHarness.testing';

beforeEach(() => { setupHub('normal', { bumpEpoch: true }); stubDialogEnv(); stubMatchMedia(false); });
afterEach(teardownRoute);

describe('Sprint 14: Live* hygiene, Benchmarks/LabelJobs URL sync, ZoomStage, CommandPalette, and rowNav', () => {
  it('resets Live* stores on null id and clears LiveBench #heard while rejecting stale act()/putEntry() across switches', async () => {
    const api = setupHub(new MockApi('normal', 0));
    const [runs, benches, jobs] = await Promise.all([api.runs(), api.benches(), api.labelJobs()]);
    const [runId, benchId, jobId] = [signal<string | null>(runs[0]!.id), signal<string | null>(benches[0]!.id), signal<string | null>(jobs[0]!.id)];
    let liveRun!: LiveRun; let liveBench!: LiveBench; let liveJob!: LiveLabelJob;
    mountRoot(() => {
      liveRun = new LiveRun(() => runId.get());
      liveBench = new LiveBench(() => benchId.get());
      liveJob = new LiveLabelJob(() => jobId.get());
    });
    flush();
    await until(() => liveRun.run?.id === runs[0]!.id && liveBench.bench?.id === benches[0]!.id && liveJob.job?.id === jobs[0]!.id, 'loaded');
    runId.set(null); benchId.set(null); jobId.set(null); flush();
    expect([
      [liveRun.run, liveRun.steps, liveRun.connection, liveRun.loading],
      [liveBench.bench, liveBench.entries, liveBench.connection, liveBench.loading],
      [liveJob.job, liveJob.images, liveJob.connection, liveJob.loading],
    ]).toEqual([[undefined, [], 'idle', false], [undefined, [], 'idle', false], [undefined, [], 'idle', false]]);

    // LiveBench clears #heard on switch and rejects stale act() answers.
    unmountViews();
    let handlers: BenchEventHandlers = {};
    const mkBench = (id: string, name: string) => ({ id, name, entries: 0 }) as unknown as Bench;
    const mkEntry = (id: string, status: BenchEntry['status']) =>
      ({ id, bench_id: 'bn_1', name: id, status, created: '2026-11-09T10:00:00Z', score: null, progress: { done: 0, total: 10, condition: null, severity: null } }) as unknown as BenchEntry;
    setupHub({
      mock: false,
      bench: (id: string) => Promise.resolve(mkBench(id, `name-${id}`)),
      benchEntries: () => Promise.resolve([]),
      benchLoops: () => Promise.resolve([]),
      benchEvents: (_id: string, h: BenchEventHandlers) => ((handlers = h), () => {}),
    } as unknown as Api, { mode: 'live' });
    const id = signal<string | null>('bn_1');
    let live!: LiveBench;
    mountRoot(() => { live = new LiveBench(() => id.get()); });
    flush();
    await until(() => live.bench?.id === 'bn_1', 'bn_1');

    const stale = deferred<Bench>();
    const staleAct = live.act(() => stale.promise);
    const staleMark = live.mark();
    handlers.entry?.(mkEntry('shared_e', 'stopped'));
    id.set(null); flush();
    live.putEntry(mkEntry('stale_after_null', 'queued'), staleMark);
    expect(live.entries).toEqual([]);

    id.set('bn_2'); flush(); await until(() => live.bench?.id === 'bn_2', 'bn_2');
    id.set('bn_1'); flush(); await until(() => live.bench?.id === 'bn_1', 'bn_1 again');
    stale.resolve(mkBench('bn_1', 'stale-overwrite'));
    await staleAct;
    live.putEntry(mkEntry('stale_after_switch', 'queued'), staleMark);
    expect([live.bench?.name, live.entries]).toEqual(['name-bn_1', []]);
    live.putEntry(mkEntry('shared_e', 'queued'), live.mark());
    expect(live.entries.map((e) => e.id)).toEqual(['shared_e']);
  });

  it('syncs Benchmarks & LabelJobs listState/URL/palette actions and restores filters on Back after holdWhile edits', async () => {
    expect([
      benchListState.readState(new URLSearchParams('')),
      benchListState.readState(new URLSearchParams('source=bogus&sort=nope&dir=sideways')),
      benchListState.readState(new URLSearchParams('source=active&sort=name')),
      benchListState.writeState({ filter: 'dataset', sort: 'leader', dir: 'desc', q: 'fast' }, new URLSearchParams('new=1&source=all')),
      benchListState.writeState(benchListState.DEFAULT_STATE),
      benchListState.emptyFilterSummary({ filter: 'active', q: 'haze' }),
      labelListState.emptyFilterSummary({ filter: 'failed', q: 'bolt' }),
    ]).toEqual([
      benchListState.DEFAULT_STATE,
      benchListState.DEFAULT_STATE,
      { filter: 'active', sort: 'name', dir: 'asc', q: '' },
      'new=1&source=dataset&q=fast&sort=leader&dir=desc',
      '',
      'No running benchmarks match "haze".',
      'No failed labeling jobs match "bolt".',
    ]);

    const { target: tB } = openRoute('/benchmarks?source=dataset&q=no-match-xyz', () => <Benchmarks />);
    await until(() => tB.textContent?.includes('No dataset benchmarks match "no-match-xyz".'), 'bench empty');
    click(btn(tB, 'Clear filters'));
    expect([router.location.path, router.location.query.toString()]).toEqual(['/benchmarks', '']);
    click(btn(tB, 'Leader', 'thead th button'));
    expect([router.location.query.get('sort'), router.location.query.get('dir')]).toEqual(['leader', 'desc']);

    const { target: tL } = openRoute('/datasets/label?new=1&status=idle&q=no-match-xyz', () => <LabelJobs />);
    await until(() => tL.textContent?.includes('No idle labeling jobs match "no-match-xyz".'), 'label empty');
    expect([router.location.query.get('new'), router.location.query.get('status'), router.location.query.get('q')]).toEqual([null, 'idle', 'no-match-xyz']);

    unmountViews();
    const items = paletteItems();
    router.route = parse('#/benchmarks?source=dataset&q=coco&sort=leader&dir=desc');
    history.replaceState(history.state, '', '#/benchmarks?source=dataset&q=coco&sort=leader&dir=desc');
    items.find((i) => i.id === 'bench-new')!.run();
    expect([router.location.name, router.location.query.get('new'), router.location.query.get('source'), router.location.query.get('q'), router.location.query.get('sort')]).toEqual([
      'benchmarks', '1', 'dataset', 'coco', 'leader',
    ]);
    router.route = parse('#/datasets/label?status=active&q=bus');
    history.replaceState(history.state, '', '#/datasets/label?status=active&q=bus');
    items.find((i) => i.id === 'label-new')!.run();
    expect([router.location.name, router.location.query.get('new'), router.location.query.get('status'), router.location.query.get('q')]).toEqual([
      'label-jobs', '1', 'active', 'bus',
    ]);

    // Back restores filters after editing during slow detail holdWhile.
    onTeardown(router.holdWhile((to) => to.name === 'benchmark' || to.name === 'label-job'));
    for (const [renderPage, listPath, detailPath] of [
      [() => <Benchmarks />, '/benchmarks?q=before', '/benchmarks/bn_slow'],
      [() => <LabelJobs />, '/datasets/label?q=before', '/datasets/label/lj_slow'],
    ] as [() => JSX.Element, string, string][]) {
      const { target } = openRoute(listPath, renderPage);
      const input = q<HTMLInputElement>('input[type="search"]', target)!;
      expect(input.value).toBe('before');
      router.route = parse(`#${detailPath}`); flush();
      typeIn(input, 'after');
      expect(input.value).toBe('after');
      router.route = parse(`#${listPath}`); flush();
      expect(input.value).toBe('before');
    }
  });

  it('cancels ZoomStage drags cleanly with HUD focus recovery, handles CommandPalette same-tick reopen, and guards rowNav overlays', async () => {
    const onBoxClick = vi.fn();
    const { target, unmount: unmountZoom } = mountView(() => (
      <ZoomStage resetKey="img_1"><div class="det-box" style="width: 200px; height: 200px" onclick={onBoxClick}>canvas</div></ZoomStage>
    ));
    const [stage, box] = [q<HTMLDivElement>('.zoom-stage', target)!, q<HTMLDivElement>('.det-box', target)!];
    stage.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON() {} });
    const [zoomIn, zoomOut] = [q<HTMLButtonElement>('button[aria-label="Zoom in"]', target), q<HTMLButtonElement>('button[aria-label="Zoom out"]', target)];
    expect(zoomIn).not.toBeNull();
    expect(zoomOut).not.toBeNull();
    const startDrag = (id: number, dx = 30) => {
      box.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0, pointerId: id, clientX: 100, clientY: 100 }));
      stage.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 1, pointerId: id, clientX: 100 + dx, clientY: 120 }));
      flush();
    };
    const releaseClick = (id: number, x = 140, y = 120) => {
      box.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0, pointerId: id, clientX: x, clientY: y }));
      box.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
    };

    click(zoomIn!);
    expect(stage.classList.contains('zoomed')).toBe(true);
    startDrag(1); expect(stage.classList.contains('panning')).toBe(true);
    window.dispatchEvent(new Event('blur')); flush();
    expect(stage.classList.contains('panning')).toBe(false);

    startDrag(2, 40); expect(stage.classList.contains('panning')).toBe(true);
    const bubbled = vi.fn();
    window.addEventListener('keydown', bubbled);
    fireKey(window, 'Escape');
    window.removeEventListener('keydown', bubbled); flush();
    expect([stage.classList.contains('panning'), bubbled.mock.calls.length]).toEqual([false, 0]);
    releaseClick(2); expect(onBoxClick).not.toHaveBeenCalled();

    startDrag(3, 40);
    stage.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -100, clientX: 140, clientY: 120 }));
    flush();
    expect(stage.classList.contains('panning')).toBe(false);
    releaseClick(3); expect(onBoxClick).not.toHaveBeenCalled();

    box.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0, pointerId: 4, clientX: 100, clientY: 100 }));
    releaseClick(4, 100, 100);
    expect(onBoxClick).toHaveBeenCalledTimes(1);

    zoomOut!.focus(); expect(document.activeElement).toBe(zoomOut);
    while (!zoomOut!.disabled) click(zoomOut!);
    await Promise.resolve(); flush();
    expect(zoomOut!.disabled).toBe(true);
    expect(document.activeElement).toBe(zoomIn);
    unmountZoom();

    // CommandPalette same-tick reopen + rowNav overlay guards.
    const open = signal(true);
    const { target: tPal, unmount: unmountPal } = mountView(() => <CommandPalette bind:open={open} onshortcuts={() => {}} />);
    const dialog = q<HTMLDialogElement>('dialog.palette', tPal)!;
    expect(dialog.open).toBe(true);
    dialog.dispatchEvent(new Event('cancel', { cancelable: true }));
    expect([dialog.open, open.peek()]).toEqual([false, false]);
    open.set(true); flush();
    expect(dialog.open).toBe(true);
    dialog.dispatchEvent(new Event('close')); flush();
    expect([dialog.open, open.peek()]).toEqual([true, true]);
    unmountPal();

    const t = hostEl('table');
    t.innerHTML = '<tbody><tr data-row data-id="r0"><td>r0</td></tr><tr data-row data-id="r1"><td>r1</td></tr></tbody>';
    const rows = qa<HTMLTableRowElement>('tr', t);
    const nav = rowNav(t);
    onTeardown(() => nav.destroy());
    for (const [attr, val] of [['role', 'menu'], ['class', 'info-pop open'], ['class', 'g-chord']] as [string, string][]) {
      const ov = hostEl('div'); ov.setAttribute(attr, val);
      (document.activeElement as HTMLElement | null)?.blur();
      fireKey(window, 'j');
      expect(document.activeElement).not.toBe(rows[0]);
      ov.remove();
    }
    fireKey(window, 'j');
    expect(document.activeElement).toBe(rows[0]);
  });
});
