// @vitest-environment happy-dom
// Sprint 12 Studio route regressions: RunCompare `?ids=` reconciliation during `router.holdWhile`,
// LabelJob `start()` navigation guard, Benchmark `removeEntry()` cross-benchmark isolation, and Runs `announce()` unmount hygiene.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import Benchmark from './Benchmark';
import LabelJob from './LabelJob';
import RunCompare from './RunCompare';
import Runs from './Runs';
import { click, deferred, flushMicro, mountView, onTeardown, q, qa, setupHub, stubDialogEnv, teardownRoute, typeIn, until } from './routeTestHarness.testing';

beforeEach(() => { stubDialogEnv(); setupHub('normal'); });
afterEach(teardownRoute);

describe('Studio Sprint 12 route hardening', () => {
  it('guards outgoing router.location in RunCompare and LabelJob start() during router.holdWhile', async () => {
    const api = setupHub('normal');
    const realRuns = api.runs.bind(api);
    const [holdRuns, runsSettled] = [deferred(), deferred()];
    vi.spyOn(api, 'runs').mockImplementation(async () => (await holdRuns.promise, realRuns().finally(() => runsSettled.resolve())));
    router.go('/runs/compare?ids=missing_run_id', { replace: true }); flushSync();
    const { unmount } = mountView(() => <RunCompare />);

    const hold1 = signal(true);
    const unhold1 = router.holdWhile((to) => hold1.get() && to.path === '/datasets');
    onTeardown(unhold1);
    router.go('/datasets'); flushSync();
    expect([router.location.path, router.route.path]).toEqual(['/datasets', '/runs/compare']);
    holdRuns.resolve(); await runsSettled.promise; await flushMicro(6);
    expect(router.location.path).toBe('/datasets');
    hold1.set(false); flushSync();
    expect(router.route.path).toBe('/datasets');
    unhold1(); unmount();

    // LabelJob start() skips startLabeling if user navigated away while held.
    const api2 = setupHub('normal');
    const jobs = await api2.labelJobs();
    const idleJob = jobs.find((j) => j.status === 'idle' && j.counts.pending + j.counts.failed > 0) ?? jobs.find((j) => j.status === 'idle')!;
    expect(idleJob).toBeTruthy();
    const realLabelJob = api2.labelJob.bind(api2);
    vi.spyOn(api2, 'labelJob').mockImplementation(async (id) => {
      const j = await realLabelJob(id);
      return id === idleJob.id && j.counts.pending + j.counts.failed === 0 ? { ...j, counts: { ...j.counts, pending: 2, images: Math.max(j.counts.images, 2) } } : j;
    });
    const [holdSave, saveSettled] = [deferred(), deferred()];
    const realUpdate = api2.updateLabelJob.bind(api2);
    const updateSpy = vi.spyOn(api2, 'updateLabelJob').mockImplementation(async (id, patch) => (await holdSave.promise, realUpdate(id, patch).finally(() => saveSettled.resolve())));
    const startSpy = vi.spyOn(api2, 'startLabeling');

    router.go(`/datasets/label/${idleJob.id}`, { replace: true }); flushSync();
    const { target } = mountView(() => <LabelJob />);
    const textarea = await until(() => q<HTMLTextAreaElement>('textarea', target), 'instructions textarea');
    const startBtn = await until(() => qa<HTMLButtonElement>('button', target).find((b) => /^Label \d+ image/i.test(b.textContent?.trim() ?? '') && !b.disabled), 'Label N images button');
    typeIn(textarea, `${textarea.value} extra`);
    click(startBtn);
    await until(() => updateSpy.mock.calls.length === 1, 'instructions update call');

    const hold2 = signal(true);
    onTeardown(router.holdWhile((to) => hold2.get() && to.path === '/models'));
    router.go('/models'); flushSync();
    expect([router.location.path, router.route.path]).toEqual(['/models', `/datasets/label/${idleJob.id}`]);
    holdSave.resolve(); await saveSettled.promise; await flushMicro(6);
    expect(startSpy).not.toHaveBeenCalled();
    hold2.set(false); flushSync();
  });

  it('isolates Benchmark removeEntry() across benchmark switches and ignores Runs announce() after unmount', async () => {
    const api = setupHub('normal');
    const withEntries: { bench: Awaited<ReturnType<MockApi['benches']>>[number]; entries: Awaited<ReturnType<MockApi['benchEntries']>> }[] = [];
    for (const b of await api.benches()) {
      const entries = await api.benchEntries(b.id);
      if (entries.length > 0) withEntries.push({ bench: b, entries });
    }
    expect(withEntries.length).toBeGreaterThanOrEqual(2);
    const [[b1, b2], [victim, b2Target]] = [[withEntries[0]!.bench, withEntries[1]!.bench], [withEntries[0]!.entries[0]!, withEntries[1]!.entries[0]!]];
    const realEntries = api.benchEntries.bind(api);
    vi.spyOn(api, 'benchEntries').mockImplementation(async (bid) => {
      const list = await realEntries(bid);
      return bid === b2.id ? list.map((e, i) => (i === 0 ? { ...e, id: victim.id } : e)) : list;
    });
    const [holdDelete, deleteSettled] = [deferred(), deferred()];
    const realDelete = api.deleteBenchEntry.bind(api);
    vi.spyOn(api, 'deleteBenchEntry').mockImplementation(async (bid, eid) => (await holdDelete.promise, realDelete(bid, eid).finally(() => deleteSettled.resolve())));

    router.go(`/benchmarks/${b1.id}`, { replace: true }); flushSync();
    const { target, unmount } = mountView(() => <Benchmark />);
    const openDeleteDialog = async (entryName: string) => {
      click(await until(() => q<HTMLButtonElement>(`button[aria-haspopup="menu"][aria-label*="${entryName}"]`, target), `menu for ${entryName}`));
      click(await until(() => qa<HTMLElement>('[role="menuitem"]', target).find((el) => /Delete/i.test(el.textContent ?? '')), 'delete menuitem'));
      return until(() => qa<HTMLButtonElement>('dialog[open] button').find((b) => /Delete/i.test(b.textContent ?? '')), 'confirm delete');
    };
    click(await openDeleteDialog(victim.name));
    router.go(`/benchmarks/${b2.id}`, { replace: true }); flushSync();
    await until(() => q('h1', target)?.textContent?.includes(b2.name) && target.textContent?.includes(b2Target.name), 'b2 leaderboard');
    await openDeleteDialog(b2Target.name);
    expect(q('dialog[open]')).not.toBeNull();
    holdDelete.resolve(); await deleteSettled.promise; await flushMicro(6);
    expect([Boolean(q('dialog[open]')), target.textContent?.includes(b2Target.name)]).toEqual([true, true]);
    unmount();

    // Runs ignores queued duplicate announce() microtasks after unmount.
    router.go('/runs?q=no_such_run_xyz', { replace: true }); flushSync();
    const { target: tRuns, unmount: unmountRuns } = mountView(() => <Runs />);
    const clearBtn = () => qa<HTMLButtonElement>('button', tRuns).find((b) => /Clear filters|Show all runs/i.test(b.textContent ?? ''));
    click(await until(clearBtn, 'first clear'));
    router.go('/runs?q=still_no_such_run_xyz', { replace: true }); flushSync();
    click(await until(clearBtn, 'second clear'));
    unmountRuns();
    await flushMicro(6);
    expect(tRuns.innerHTML).toBe('');
  });
});
