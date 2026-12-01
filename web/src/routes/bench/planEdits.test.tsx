// @vitest-environment happy-dom
// Regression tests for benchmark plan editing: concurrent save edits, empty-weight leave guard, ?add= query sync, and SSE resync outage gating.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type BenchEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { RESYNC_MS } from '$lib/api/liveBench';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import BenchmarkPage from '../Benchmark';
import { useAddQuery } from './addQuery';
import {
  button, click, clickBtn, dlg, goRoute, holdNextUpdateBench, q, qa, radio, remoteUpdateWeight, settle, submitBtn, submitForm, text, typeInput, useBenchDom,
} from './testHelpers';

const env = useBenchDom();
const openPlan = () => env.page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions', 12);
const weight = (name: string) => q<HTMLInputElement>(`input[aria-label="Weight of ${name}"]`);
const planBtn = (label: string, root: ParentNode = q('.plan')) => button(label, root);

function expectLeaveBlocked(condName: string) {
  router.go('/runs');
  flushSync();
  expect(dlg()).not.toBeNull();
  expect(dlg().textContent).toMatch(new RegExp(`${condName}: the weight is empty`));
  expect(planBtn('Save plan', dlg())!.disabled).toBe(true);
}

describe('Benchmark plan concurrent save and empty-weight leave guard', () => {
  it('preserves edits made while Save plan is in flight, clears stale conflict on our save, and blocks leaving on mid-save cleared weight', async () => {
    await openPlan();
    const { release } = holdNextUpdateBench();
    const [success, info] = [vi.spyOn(toast, 'success'), vi.spyOn(toast, 'info')];

    typeInput(weight('Low light'), '2');
    click(planBtn('Save plan')!);
    expect(planBtn('Discard')!.disabled).toBe(true);
    typeInput(weight('Overexposure'), '3');
    release();
    await settle();

    expect([weight('Low light').value, weight('Overexposure').value, Boolean(planBtn('Save plan')), planBtn('Discard')!.disabled]).toEqual(['2', '3', true, false]);
    expect(text()).toContain('Unsaved changes');
    expect(text()).not.toContain('Changed elsewhere');
    expect(success).not.toHaveBeenCalled();
    expect(info).toHaveBeenCalledWith('Earlier plan saved', expect.stringMatching(/still unsaved/));

    click(planBtn('Save plan')!);
    await settle();
    expect([success.mock.calls.length > 0, planBtn('Save plan')]).toEqual([true, undefined]);
    const saved = await hub.api.bench('bn_9f03');
    expect([saved.plan.conditions.find((x) => x.condition === 'low_light')?.weight, saved.plan.conditions.find((x) => x.condition === 'overexposure')?.weight]).toEqual([2, 3]);

    const hold2 = holdNextUpdateBench();
    typeInput(weight('Low light'), '4');
    click(planBtn('Save plan')!);
    typeInput(weight('Overexposure'), '');
    hold2.release();
    await settle();
    expect([weight('Overexposure').value, weight('Overexposure').getAttribute('aria-invalid')]).toEqual(['', 'true']);
    expectLeaveBlocked('Overexposure');
    clickBtn('Discard changes', dlg());
    await settle();

    await openPlan();
    typeInput(weight('Low light'), '5');
    await remoteUpdateWeight('bn_9f03', (c) => c === 'haze', 4);
    await settle();
    expect(text()).toContain('Changed elsewhere while you edited');
    const hold3 = holdNextUpdateBench();
    click(planBtn('Save plan')!);
    typeInput(weight('Overexposure'), '6');
    hold3.release();
    await settle();
    expect(weight('Overexposure').value).toBe('6');
    expect(text()).toContain('Unsaved changes');
    expect(text()).not.toContain('Changed elsewhere');
  });

  it('engages leave guard on empty-only edit, adopts clean external edits, and gates Add entry on unreadable weights', async () => {
    await openPlan();
    typeInput(weight('Low light'), '');
    expect([weight('Low light').getAttribute('aria-invalid'), Boolean(planBtn('Discard')), planBtn('Save plan'), Boolean(planBtn('Design with an agent'))]).toEqual(['true', true, undefined, true]);

    click(planBtn('Discard')!);
    expect([weight('Low light').value, weight('Low light').getAttribute('aria-invalid'), planBtn('Discard')]).toEqual(['1', null, undefined]);

    typeInput(weight('Low light'), '');
    expectLeaveBlocked('Low light');
    expect(router.route.path).toBe('/benchmarks/bn_9f03');
    clickBtn('Discard changes', dlg());
    await settle();
    expect([dlg(), router.route.path]).toEqual([null, '/runs']);

    await openPlan();
    await remoteUpdateWeight('bn_9f03', (c) => c === 'haze', 4);
    await settle();
    expect([weight('Haze').value, planBtn('Save plan')]).toEqual(['4', undefined]);
    expect(text()).not.toContain('Changed elsewhere');

    typeInput(weight('Low light'), '2');
    typeInput(weight('Overexposure'), '');
    await remoteUpdateWeight('bn_9f03', (c) => c === 'low_light', 2);
    await settle();
    expect([weight('Overexposure').value, Boolean(planBtn('Discard')), button('Add entry')!.disabled]).toEqual(['', true, true]);
    expect(text()).not.toContain('Changed elsewhere');

    const startSpy = vi.spyOn(hub.api, 'startBenchEntry');
    click(qa<HTMLButtonElement>('[role="tab"]').find((b) => b.textContent?.includes('Leaderboard'))!);
    await settle();
    const addButtons = qa<HTMLButtonElement>('button').filter((b) => !b.closest('dialog') && b.textContent?.trim() === 'Add entry');
    expect(addButtons).toHaveLength(2);
    for (const b of addButtons) {
      expect(b.disabled).toBe(true);
      click(b);
    }
    expect(dlg()).toBeNull();

    goRoute('/benchmarks/bn_9f03?add=model');
    await settle();
    expect(dlg().textContent).toContain('Save or discard the plan');
    expect(submitBtn().disabled).toBe(true);
    submitForm(dlg());
    await settle();
    expect(startSpy).not.toHaveBeenCalled();
  });

  it('syncs ?add= reactively, respects canClose on Back, and gates Add entry on post-load resync outage', async () => {
    await env.page(BenchmarkPage, '/benchmarks/bn_9f03', 12);
    expect(dlg()).toBeNull();

    router.go('/benchmarks/bn_9f03?add=agent', { replace: true });
    await settle();
    expect(radio(/^Agent$/, dlg())?.getAttribute('aria-checked')).toBe('true');

    clickBtn('Cancel', dlg());
    await settle();
    expect([dlg(), router.route.query.get('add')]).toEqual([null, null]);

    router.go('/benchmarks/bn_9f03?add=model', { replace: true });
    await settle();
    expect(dlg()).not.toBeNull();
    router.go('/benchmarks/bn_9f03', { replace: true });
    await settle();
    expect(dlg()).toBeNull();

    goRoute('/benchmarks/bn_9f03?add=external');
    let [allowClose, closeCalls] = [false, 0];
    let state!: ReturnType<typeof useAddQuery>;
    env.mount(() => ((state = useAddQuery(() => router.go('/benchmarks/bn_9f03', { replace: true }), () => (closeCalls++, allowClose))), <div />));
    expect(state.addOpen.get()).toBe(true);
    goRoute('/benchmarks/bn_9f03');
    expect([closeCalls, state.addOpen.get()]).toEqual([1, true]);
    goRoute('/benchmarks/bn_9f03?add=external');
    allowClose = true;
    goRoute('/benchmarks/bn_9f03');
    expect(state.addOpen.get()).toBe(false);

    let sseHandlers: BenchEventHandlers = {};
    const realEvents = hub.api.benchEvents.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((sseHandlers = h), realEvents(id, h)));
    await env.page(BenchmarkPage, '/benchmarks/bn_9f03?add=model', 12);
    expect(submitBtn().disabled).toBe(false);

    const realEntries = hub.api.benchEntries.bind(hub.api);
    const entriesSpy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(new ApiError(0, 'network', 'Failed to fetch'));
    sseHandlers.connection?.('reconnecting');
    await new Promise((r) => setTimeout(r, RESYNC_MS + 40));
    await settle(4);
    expect(submitBtn().disabled).toBe(true);
    for (const b of qa<HTMLButtonElement>('button').filter((x) => !x.closest('dialog') && x.textContent?.trim() === 'Add entry')) expect(b.disabled).toBe(true);

    entriesSpy.mockImplementation(realEntries);
    sseHandlers.connection?.('open');
    sseHandlers.reconnect?.();
    await settle(6);
    expect(submitBtn().disabled).toBe(false);
  });
});
