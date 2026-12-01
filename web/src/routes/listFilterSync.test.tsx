// @vitest-environment happy-dom
// URL query filter/sort sync through the real router (without history pollution), pending-navigation safety,
// Escape-return restoration, and one-click empty-state filter recovery + focus restoration across Datasets, Models, and Runs.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import Datasets from './Datasets';
import Models from './Models';
import Runs from './Runs';
import { btn, click, deferred, mountView, onTeardown, openRoute, q, qa, settle, setupHub, setViewportWidth, stubDialogEnv, teardownRoute, typeIn } from './routeTestHarness.testing';

beforeEach(() => { stubDialogEnv(); setupHub('normal'); });
afterEach(teardownRoute);

function expectPoliteStatus(target: HTMLElement) {
  const [filterStatus, liveNote] = [q<HTMLElement>('[data-filter-status]', target)!, q<HTMLElement>('[data-live-note]', target)!];
  for (const el of [filterStatus, liveNote]) expect([el.getAttribute('role'), el.getAttribute('aria-live')]).toEqual(['status', 'polite']);
  return { filterStatus, liveNote };
}

describe('URL filter/sort sync and empty-state recovery', () => {
  it('syncs Datasets filter/sort/search/?add= without pushState, restores on Escape return, and guards held detail navigation', async () => {
    const [push, go] = [vi.spyOn(history, 'pushState'), vi.spyOn(router, 'go')];
    const { target, unmount } = openRoute('/datasets?format=yolo&sort=images&q=fast', () => <Datasets />);
    await settle(14);
    const search = q<HTMLInputElement>('input[aria-label="Filter datasets"]', target);
    expect(search).not.toBeNull();
    expect([search!.value, q<HTMLSelectElement>('#datasets-sort', target)!.value, q('[role="radio"][aria-checked="true"]', target)?.textContent?.includes('YOLO')]).toEqual(['fast', 'images', true]);

    typeIn(search!, 'zebra');
    expect([go.mock.calls.at(-1), location.hash, push.mock.calls.length, q('.empty', target)?.textContent?.includes('No YOLO datasets match "zebra".')]).toEqual([
      ['/datasets?format=yolo&sort=images&q=zebra', { replace: true }], '#/datasets?format=yolo&sort=images&q=zebra', 0, true,
    ]);
    const { filterStatus, liveNote } = expectPoliteStatus(target);
    const clear = btn(target, 'Clear filters');
    clear.focus(); click(clear); await Promise.resolve();
    expect([search!.value, location.hash, liveNote.textContent]).toEqual(['', '#/datasets?sort=images', 'Cleared dataset filters.']);
    expect(document.activeElement).toBe(search);
    expect(filterStatus.textContent).toMatch(/^Showing all \d+ datasets\.$/);

    router.go('/datasets/ds_fasteners'); unmount(); router.go('/datasets');
    const ret = mountView(() => <Datasets />);
    await settle(14);
    expect([location.hash, q<HTMLSelectElement>('#datasets-sort', ret.target)!.value]).toEqual(['#/datasets?sort=images', 'images']);
    router.go('/datasets?format=coco&q=shapes', { replace: true }); flushSync();
    expect([q<HTMLInputElement>('input[aria-label="Filter datasets"]', ret.target)!.value, q('[role="radio"][aria-checked="true"]', ret.target)?.textContent?.includes('COCO')]).toEqual(['shapes', true]);

    // ?add=folder preserved while filtering, closes on Back/Close, and held detail nav is not overwritten.
    const { target: tAdd } = openRoute('/datasets?add=folder', () => <Datasets />);
    await settle(14);
    const dlg = () => q<HTMLDialogElement>('dialog', tAdd)!;
    const s2 = q<HTMLInputElement>('input[aria-label="Filter datasets"]', tAdd)!;
    expect(dlg().open).toBe(true);
    typeIn(s2, 'fast');
    expect(location.hash).toBe('#/datasets?add=folder&q=fast');
    router.go('/datasets?q=fast', { replace: true }); flushSync();
    expect([dlg().open, s2.value]).toEqual([false, 'fast']);
    router.go('/datasets?add=folder&q=fast', { replace: true }); flushSync();
    expect(dlg().open).toBe(true);
    click(q<HTMLButtonElement>('dialog button[aria-label="Close"]', tAdd)!);
    expect([dlg().open, location.hash]).toEqual([false, '#/datasets?q=fast']);

    onTeardown(router.holdWhile((to) => to.name === 'dataset'));
    router.go('/datasets/ds_fasteners');
    expect([router.location.name, router.route.name]).toEqual(['dataset', 'datasets']);
    typeIn(s2, 'fast2');
    expect([router.location.name, location.hash]).toEqual(['dataset', '#/datasets/ds_fasteners']);
  });

  it('syncs Models group/sort/search without pushState (desktop/phone unknown groups, deferred empty) and Runs empty recovery', async () => {
    const push = vi.spyOn(history, 'pushState');
    const baseApi = new MockApi('normal', 0);
    const realRuns = await baseApi.runs();
    const runsGate = deferred<typeof realRuns>();
    vi.spyOn(baseApi, 'runs').mockReturnValue(runsGate.promise);
    const { target: tHold } = openRoute('/models?group=ds_fasteners:val', () => <Models />, { api: baseApi });
    await settle(6);
    expect([q('.empty', tHold), q('[data-filter-status]', tHold)?.textContent]).toEqual([null, '']);
    runsGate.resolve(realRuns); await settle(10);
    expect(qa('table.models tbody tr[data-row]', tHold).length).toBeGreaterThan(0);

    const { target, unmount } = openRoute('/models?group=~published&sort=bytes&dir=asc&q=coco', () => <Models />, { api: 'normal' });
    await settle(18); push.mockClear();
    const search = q<HTMLInputElement>('input[aria-label="Filter models"]', target);
    expect(search).not.toBeNull();
    const sizeHead = qa('table.models thead th', target).find((th) => th.textContent?.trim() === 'Size')!;
    expect([search!.value, sizeHead.getAttribute('aria-sort'), qa('table.models tbody tr[data-row]', target).length]).toEqual(['coco', 'ascending', 1]);
    typeIn(search!, 'no-match-xyz');
    expect([location.hash, push.mock.calls.length, q('.empty', target)?.textContent?.includes('No models in Published weights match "no-match-xyz".')]).toEqual([
      '#/models?group=%7Epublished&q=no-match-xyz&sort=bytes&dir=asc', 0, true,
    ]);
    const clear = btn(target, 'Clear filters');
    clear.focus(); click(clear); await Promise.resolve();
    expect([search!.value, location.hash]).toEqual(['', '#/models?sort=bytes&dir=asc']);
    expect(document.activeElement).toBe(search);

    router.go('/models?group=ds_deleted:val', { replace: true }); flushSync();
    expect([q('.empty', target)?.textContent?.includes('No models match the selected group filter.'), q<HTMLButtonElement>('[role="radiogroup"] button[role="radio"][tabindex="0"]', target)?.textContent?.includes('Unknown group')]).toEqual([
      true, true,
    ]);
    router.go('/models/m_fast_n'); unmount(); router.go('/models');
    const ret = mountView(() => <Models />);
    await settle(10);
    expect(location.hash).toBe('#/models?group=ds_deleted%3Aval');
    setViewportWidth(390); flushSync(); await Promise.resolve();
    const select = q<HTMLSelectElement>('#models-ds', ret.target)!;
    expect([select.value, select.selectedOptions[0]?.textContent?.includes('Unknown group')]).toEqual(['ds_deleted:val', true]);

    // Runs empty-workspace suppression & filtered empty recovery.
    setViewportWidth(1280);
    const { target: tEmpty } = openRoute('/runs?status=failed', () => <Runs />, { api: 'empty' });
    await settle(12);
    expect(q('[data-filter-status]', tEmpty)?.textContent).toBe('');

    const { target: tRuns } = openRoute('/runs?status=failed&q=no-such-run', () => <Runs />, { api: 'normal' });
    await settle(16); push.mockClear();
    const rSearch = q<HTMLInputElement>('input[aria-label="Filter runs"]', tRuns);
    expect(rSearch).not.toBeNull();
    const { filterStatus, liveNote } = expectPoliteStatus(tRuns);
    expect([rSearch!.value, q('.empty', tRuns)?.textContent?.includes('No failed runs match "no-such-run".')]).toEqual(['no-such-run', true]);
    const rClear = btn(tRuns, 'Clear filters');
    rClear.focus(); click(rClear); await Promise.resolve();
    expect([rSearch!.value, location.hash, push.mock.calls.length, liveNote.textContent]).toEqual(['', '#/runs', 0, 'Cleared run filters.']);
    expect(document.activeElement).toBe(rSearch);
    expect(filterStatus.textContent).toMatch(/^Showing all \d+ runs\.$/);
  });
});
