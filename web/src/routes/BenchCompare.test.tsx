// @vitest-environment happy-dom
// BenchCompare Escape coordination, URL slot pruning, hover cleanup, pending SSE entries, and omission notices.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { BenchEntry } from '$lib/api/types';
import { router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';
import BenchCompare from './BenchCompare';
import { click, findBenchWithEntries, goRoute, pickOption, pressKey, q, qa, stubRouterGo, useBenchDom, waitUntil } from './bench/testHelpers';

const env = useBenchDom();
const chips = () => qa('.chips .chip', env.target);
const mountCompare = (benchId: string, ids: string[]) => env.route(BenchCompare, `/benchmarks/${benchId}/compare?entries=${ids.join(',')}`);

describe('BenchCompare coordination & URL sync', () => {
  it('coordinates Escape with G-chord/repeat/popover, prunes invalid slots on add, and clears stale hover on remove', async () => {
    const { benchId, done } = await findBenchWithEntries({ minDone: 3 });
    mountCompare(benchId, [done[0]!.id, done[1]!.id]);
    const firstChip = await waitUntil(() => q<HTMLButtonElement>('button.ck', env.target), 'chips');
    click(firstChip);
    expect(firstChip.getAttribute('aria-pressed')).toBe('true');

    gChord.set(true);
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    gChord.set(false);
    pressKey(document, 'Escape', { repeat: true });
    expect(firstChip.getAttribute('aria-pressed')).toBe('true');

    const pop = document.createElement('div');
    pop.className = 'info-pop open';
    document.body.appendChild(pop);
    env.onCleanup(() => pop.remove());
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    pop.remove();
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([true, 'false']);

    const go = stubRouterGo();
    mountCompare(benchId, [done[0]!.id, 'missing1', 'missing2', 'missing3']);
    const adder = await waitUntil(() => (chips().length === 1 ? q<HTMLSelectElement>('.add select', env.target) : null), 'Add entry picker');
    pickOption(adder, done[1]!.id);
    expect(go).toHaveBeenCalledWith(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[1]!.id}`, { replace: true });
    expect([chips().length, Boolean(q('.add select', env.target))]).toEqual([2, true]);

    goRoute(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[1]!.id},missing1,missing2`);
    expect([chips().length, Boolean(q('.add select', env.target))]).toEqual([2, true]);

    mountCompare(benchId, [done[0]!.id, done[1]!.id, done[2]!.id]);
    await waitUntil(() => chips().length === 3, '3 chips');
    const c0 = q('.chips .chip', env.target);
    c0.dispatchEvent(new PointerEvent('pointerenter', { bubbles: true }));
    flushSync();
    click(q<HTMLButtonElement>('button.rm', c0));
    expect(chips()).toHaveLength(2);
    pickOption(q<HTMLSelectElement>('.add select', env.target), done[0]!.id);
    expect([chips().length, qa('.iv li.dim', env.target).length]).toEqual([3, 0]);
  });

  it('prunes unavailable IDs with dismissible/navigation-cleared notices and handles Back history traversal', async () => {
    const { benchId, done } = await findBenchWithEntries({ minDone: 3 });
    const go = stubRouterGo();
    mountCompare(benchId, [done[0]!.id, done[1]!.id, 'be_gone']);
    const notice = await waitUntil(() => (chips().length === 2 ? q('[data-missing-entries]', env.target) : null), 'missing-entries notice');
    expect(notice.textContent).toContain('be_gone');
    expect(notice.textContent).toContain('Omitted unavailable entry');
    expect(go).toHaveBeenCalledWith(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[1]!.id}`, { replace: true });

    const dismiss = q<HTMLButtonElement>('button', notice);
    dismiss.focus();
    click(dismiss);
    await Promise.resolve();
    expect([q('[data-missing-entries]', env.target), q('.chips', env.target)?.contains(document.activeElement)]).toEqual([null, true]);

    mountCompare(benchId, [done[0]!.id, done[1]!.id, 'be_gone', 'be_also_gone']);
    const plural = await waitUntil(() => q('[data-missing-entries]', env.target), 'plural notice');
    expect(plural.textContent).toContain('Omitted 2 unavailable entries');
    expect(plural.textContent).toContain('be_gone');
    expect(plural.textContent).toContain('be_also_gone');
    expect(q('[role="status"]', env.target)?.textContent).toContain('Omitted 2 unavailable entries');

    goRoute(`/benchmarks/${benchId}/compare?entries=${done[1]!.id},${done[2]!.id}`);
    expect([q('[data-missing-entries]', env.target), chips().length]).toEqual([null, 2]);

    let entryCb: ((e: { from: number; to: number; traverse: boolean }) => void) | undefined;
    const realOnEntry = router.onEntry.bind(router);
    vi.spyOn(router, 'onEntry').mockImplementation((fn) => ((entryCb = fn), realOnEntry(fn)));
    mountCompare(benchId, [done[0]!.id, done[1]!.id, 'be_gone']);
    await waitUntil(() => q('[data-missing-entries]', env.target)?.textContent?.includes('be_gone'), 'omission notice');
    entryCb?.({ from: 1, to: 0, traverse: true });
    flushSync();
    expect(q('[data-missing-entries]', env.target)).toBeNull();
  });

  it('keeps running entries across edits until SSE finishes and reports combined missing count in EmptyState', async () => {
    const { benchId, done, running } = await findBenchWithEntries({ minDone: 4, needRunning: true });
    let emitEntry: ((e: BenchEntry) => void) | undefined;
    const realEvents = hub.api.benchEvents.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, handlers) => ((emitEntry = handlers.entry), realEvents(id, handlers)));
    const go = stubRouterGo();

    mountCompare(benchId, [done[0]!.id, done[1]!.id, running!.id]);
    expect(q('[role="status"]', env.target)).not.toBeNull();
    const pendingNote = await waitUntil(() => (chips().length === 2 ? q('[data-pending-entries]', env.target) : null), 'pending entry note');
    expect(pendingNote.textContent).toContain(running!.name);
    expect([go.mock.calls.length, q('[data-missing-entries]', env.target)]).toEqual([0, null]);

    pressKey(window, 'b');
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${benchId}/compare?entries=${done[1]!.id},${done[0]!.id},${running!.id}`, { replace: true });
    expect(q('[data-pending-entries]', env.target)).not.toBeNull();

    pickOption(q<HTMLSelectElement>('.add select', env.target), done[2]!.id);
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${benchId}/compare?entries=${done[1]!.id},${done[0]!.id},${done[2]!.id},${running!.id}`, { replace: true });
    expect(q('.add select', env.target)).toBeNull();

    click(q<HTMLButtonElement>('.chips .chip button.rm', env.target));
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${benchId}/compare?entries=${done[0]!.id},${done[2]!.id},${running!.id}`, { replace: true });

    emitEntry?.({ ...done[0]!, id: running!.id, name: running!.name });
    await waitUntil(() => chips().length === 3 && !q('[data-pending-entries]', env.target), 'pending entry joined');

    mountCompare(benchId, [done[0]!.id, running!.id, 'be_gone']);
    await vi.waitFor(() => {
      flushSync();
      expect(env.target.textContent).toContain('2 entries in this link are');
      expect(q('[data-pending-entries]', env.target)?.textContent).toContain(running!.name);
    });
  });
});
