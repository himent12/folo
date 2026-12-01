// @vitest-environment happy-dom
// BenchCompare Escape coordination, URL slot pruning, hover cleanup, pending SSE entries, and omission notices.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { BenchEntry } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';
import BenchCompare from './BenchCompare';
import {
  chooseOpt,
  click,
  hostEl,
  openRoute,
  pressKey,
  q,
  qa,
  setupHub,
  stubDialogEnv,
  teardownRoute,
  until,
} from './routeTestHarness.testing';

let api: MockApi;

beforeEach(() => {
  stubDialogEnv();
  api = setupHub('normal');
});
afterEach(teardownRoute);

const chips = (t: HTMLElement) => qa('.chips .chip', t);
const openCompare = (benchId: string, ids: string[]) => openRoute(`/benchmarks/${benchId}/compare?entries=${ids.join(',')}`, () => <BenchCompare />);
const goRoute = (path: string) => { router.route = parse(`#${path}`); flushSync(); };

async function findBench(minDone: number, needRunning = false) {
  for (const b of await api.benches()) {
    const entries = await api.benchEntries(b.id);
    const done = entries.filter((e) => e.status === 'done');
    const running = entries.find((e) => e.status === 'running' || e.status === 'queued');
    if (done.length >= minDone && (!needRunning || running)) return { benchId: b.id, done, running };
  }
  throw new Error('no matching benchmark');
}

describe('BenchCompare coordination & URL sync', () => {
  it('coordinates Escape with G-chord/repeat/popover, prunes invalid slots on add, and clears stale hover on remove', async () => {
    const { benchId, done } = await findBench(3);
    const { target } = openCompare(benchId, [done[0]!.id, done[1]!.id]);
    const firstChip = await until(() => q<HTMLButtonElement>('button.ck', target), 'chips');
    click(firstChip);
    expect(firstChip.getAttribute('aria-pressed')).toBe('true');

    gChord.set(true);
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    gChord.set(false);
    pressKey(document, 'Escape', { repeat: true });
    expect(firstChip.getAttribute('aria-pressed')).toBe('true');

    const pop = hostEl('div');
    pop.className = 'info-pop open';
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    pop.remove();
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([true, 'false']);

    const go = vi.spyOn(router, 'go').mockImplementation((p) => goRoute(p));
    const { target: t2 } = openCompare(benchId, [done[0]!.id, 'missing1', 'missing2', 'missing3']);
    const adder = await until(() => (chips(t2).length === 1 ? q<HTMLSelectElement>('.add select', t2) : null), 'Add entry picker');
    chooseOpt(adder, done[1]!.id);
    expect(go).toHaveBeenCalledWith(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[1]!.id}`, { replace: true });
    expect([chips(t2).length, Boolean(q('.add select', t2))]).toEqual([2, true]);

    goRoute(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[1]!.id},missing1,missing2`);
    expect([chips(t2).length, Boolean(q('.add select', t2))]).toEqual([2, true]);

    const { target: t3 } = openCompare(benchId, [done[0]!.id, done[1]!.id, done[2]!.id]);
    await until(() => chips(t3).length === 3, '3 chips');
    const c0 = q('.chips .chip', t3)!;
    c0.dispatchEvent(new PointerEvent('pointerenter', { bubbles: true }));
    flushSync();
    click(q<HTMLButtonElement>('button.rm', c0)!);
    expect(chips(t3)).toHaveLength(2);
    chooseOpt(q<HTMLSelectElement>('.add select', t3)!, done[0]!.id);
    expect([chips(t3).length, qa('.iv li.dim', t3).length]).toEqual([3, 0]);
  });

  it('prunes unavailable IDs with dismissible/navigation-cleared notices and handles Back history traversal', async () => {
    const { benchId, done } = await findBench(3);
    const go = vi.spyOn(router, 'go').mockImplementation((p) => goRoute(p));
    const { target } = openCompare(benchId, [done[0]!.id, done[1]!.id, 'be_gone']);
    const notice = await until(() => (chips(target).length === 2 ? q('[data-missing-entries]', target) : null), 'missing-entries notice');
    expect(notice.textContent).toContain('be_gone');
    expect(notice.textContent).toContain('Omitted unavailable entry');
    expect(go).toHaveBeenCalledWith(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[1]!.id}`, { replace: true });

    const dismiss = q<HTMLButtonElement>('button', notice)!;
    dismiss.focus();
    click(dismiss);
    await Promise.resolve();
    expect([q('[data-missing-entries]', target), q('.chips', target)?.contains(document.activeElement)]).toEqual([null, true]);

    const { target: t2 } = openCompare(benchId, [done[0]!.id, done[1]!.id, 'be_gone', 'be_also_gone']);
    const plural = await until(() => q('[data-missing-entries]', t2), 'plural notice');
    expect(plural.textContent).toContain('Omitted 2 unavailable entries');
    expect(plural.textContent).toContain('be_gone');
    expect(plural.textContent).toContain('be_also_gone');
    expect(q('[role="status"]', t2)?.textContent).toContain('Omitted 2 unavailable entries');

    goRoute(`/benchmarks/${benchId}/compare?entries=${done[1]!.id},${done[2]!.id}`);
    expect([q('[data-missing-entries]', t2), chips(t2).length]).toEqual([null, 2]);

    let entryCb: ((e: { from: number; to: number; traverse: boolean }) => void) | undefined;
    const realOnEntry = router.onEntry.bind(router);
    vi.spyOn(router, 'onEntry').mockImplementation((fn) => ((entryCb = fn), realOnEntry(fn)));
    const { target: t3 } = openCompare(benchId, [done[0]!.id, done[1]!.id, 'be_gone']);
    await until(() => q('[data-missing-entries]', t3)?.textContent?.includes('be_gone'), 'omission notice');
    entryCb?.({ from: 1, to: 0, traverse: true });
    flushSync();
    expect(q('[data-missing-entries]', t3)).toBeNull();
  });

  it('keeps running entries across edits until SSE finishes and reports combined missing count in EmptyState', async () => {
    const { benchId, done, running } = await findBench(4, true);
    let emitEntry: ((e: BenchEntry) => void) | undefined;
    const realEvents = api.benchEvents.bind(api);
    vi.spyOn(api, 'benchEvents').mockImplementation((id, h) => ((emitEntry = h.entry), realEvents(id, h)));
    const go = vi.spyOn(router, 'go').mockImplementation((p) => goRoute(p));

    const { target } = openCompare(benchId, [done[0]!.id, done[1]!.id, running!.id]);
    expect(q('[role="status"]', target)).not.toBeNull();
    const pendingNote = await until(() => (chips(target).length === 2 ? q('[data-pending-entries]', target) : null), 'pending entry note');
    expect(pendingNote.textContent).toContain(running!.name);
    expect([go.mock.calls.length, q('[data-missing-entries]', target)]).toEqual([0, null]);

    pressKey(window, 'b');
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${benchId}/compare?entries=${done[1]!.id},${done[0]!.id},${running!.id}`, { replace: true });
    expect(q('[data-pending-entries]', target)).not.toBeNull();

    chooseOpt(q<HTMLSelectElement>('.add select', target)!, done[2]!.id);
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${benchId}/compare?entries=${done[1]!.id},${done[0]!.id},${done[2]!.id},${running!.id}`, { replace: true });
    expect(q('.add select', target)).toBeNull();

    click(q<HTMLButtonElement>('.chips .chip button.rm', target)!);
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[2]!.id},${running!.id}`, { replace: true });

    emitEntry?.({ ...done[0]!, id: running!.id, name: running!.name });
    await until(() => chips(target).length === 3 && !q('[data-pending-entries]', target), 'pending entry joined');

    const { target: tEmpty } = openCompare(benchId, [done[0]!.id, running!.id, 'be_gone']);
    await until(() => tEmpty.textContent?.includes('2 entries in this link are') && q('[data-pending-entries]', tEmpty)?.textContent?.includes(running!.name), 'combined missing');
  });
});
