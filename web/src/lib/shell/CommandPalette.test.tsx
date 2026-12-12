// @vitest-environment happy-dom
import { flush as flushSync, signal, type Signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import { LABEL_FEATURE } from '$lib/label';
import { router } from '$lib/router';
import CommandPalette from './CommandPalette';
import { hostEl, mountShell, pressKey, stubDescriptor, stubDialogEnv, stubHubMock, stubMatchMedia, teardownShell, typeInput } from './testHelpers.testing';

const combobox = () => document.querySelector<HTMLInputElement>('input[role="combobox"]')!;
const options = () => [...document.querySelectorAll<HTMLElement>('[role="option"]')].map((o) => o.querySelector('.label')?.textContent?.trim());
const offered = (id: string) => document.getElementById(`pi-${id}`) !== null;
const mountPalette = (openSig?: Signal<boolean>, onshortcuts = () => {}) =>
  mountShell(() => (openSig ? <CommandPalette bind:open={openSig} onshortcuts={onshortcuts} /> : <CommandPalette open onshortcuts={onshortcuts} />));

async function openWith(query: string, ready = '[role="option"][id^="pi-act-"]') {
  const handle = mountPalette(), input = combobox();
  await vi.waitFor(() => { typeInput(input, query); if (!document.querySelector(ready)) throw new Error('waiting'); });
  return { input, ...handle };
}
function arrowTo(input: HTMLInputElement, id: string) {
  for (let i = 0; i < 40 && input.getAttribute('aria-activedescendant') !== `pi-${id}`; i++) pressKey(input, 'ArrowDown');
  expect(input.getAttribute('aria-activedescendant')).toBe(`pi-${id}`);
}

beforeEach(() => { stubHubMock('normal'); stubDialogEnv(); });
afterEach(teardownShell);

describe('CommandPalette entities, groups, capabilities, and settings', () => {
  it('offers dataset/model/run/job/loop/cloud actions, idle groups, status announcements, and touch-only layout', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const m1 = await openWith('fasteners');
    expect(options().indexOf('fasteners')).toBeLessThan(options().indexOf('New run on fasteners'));
    arrowTo(m1.input, 'act-train-ds_fasteners'); pressKey(m1.input, 'Enter');
    expect(go).toHaveBeenCalledWith('/runs/new?dataset=ds_fasteners'); m1.unmount();

    const m2 = await openWith('run_q4n2', '#pi-run-run_q4n2');
    document.getElementById('pi-run-run_q4n2')!.click();
    expect(go).toHaveBeenCalledWith('/runs/run_q4n2'); m2.unmount();

    const m3 = await openWith('warehouse-bins', '#pi-label-lb_7c21');
    document.getElementById('pi-label-lb_7c21')!.click();
    expect(go).toHaveBeenCalledWith('/datasets/label/lb_7c21'); m3.unmount();

    const loop = (await Promise.all((await hub.api.benches()).map((b) => hub.api.benchLoops(b.id)))).flat()[0]!;
    const m4 = await openWith(loop.name, `#pi-loop-${loop.id}`);
    document.getElementById(`pi-loop-${loop.id}`)!.click();
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${loop.bench_id}/loops/${loop.id}`); m4.unmount();

    hub.api = new MockApi('cloud-upload', 0);
    const m5 = await openWith('shapes-hard-x', '#pi-run-run_c9e4');
    expect(document.querySelector('#pi-run-run_c9e4 .hint')?.textContent?.trim()).toMatch(/^Uploading data/); m5.unmount();

    stubHubMock('normal');
    localStorage.setItem('folo.palette.recent', JSON.stringify(['nav-models']));
    const { pageCommandList } = await import('./pageCommands'), stop = vi.fn();
    pageCommandList.items = [{ id: 'stop', label: 'Stop run', icon: (await import('$icons/square')).default, run: stop }];
    const m6 = mountPalette();
    expect([...document.querySelectorAll('.group')].map((g) => g.textContent?.trim()).slice(0, 3)).toEqual(['This page', 'Recent', 'Go to']);
    pressKey(combobox(), 'Enter'); expect(stop).toHaveBeenCalledOnce(); m6.unmount();

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const m7 = await openWith('fasteners');
    vi.advanceTimersByTime(600); flushSync();
    expect(document.querySelector('[role="status"]')!.textContent).toBe(`${options().length} results`);
    typeInput(m7.input, 'zzzzqqq'); vi.advanceTimersByTime(600); flushSync();
    expect(document.querySelector('[role="status"]')!.textContent).toBe('No results');
    m7.unmount(); vi.useRealTimers();

    hub.api = new MockApi('cloud-off', 0);
    const m8 = await openWith('settings', '[id="pi-settings-connection"]');
    await vi.waitFor(async () => expect((await hub.api.system()).features).not.toContain('cloud')); flushSync();
    expect(document.querySelector('[id="pi-settings-cloud"]')).toBeNull(); m8.unmount();

    stubMatchMedia((q) => q.includes('hover: none'));
    await openWith('o', '[role="option"]');
    expect([options().includes('Collapse sidebar'), document.querySelector('.palette footer'), document.querySelector('.palette kbd')]).toEqual([false, null, null]);
  });

  it('gates LABEL_FEATURE reactively and preserves selection across late list arrivals', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    hub.features = null;
    const m1 = await openWith('new', '[id^="pi-act-train-"]');
    arrowTo(m1.input, 'label-new');
    hub.features = ['queue_control']; flushSync();
    expect([offered('label-new'), m1.input.getAttribute('aria-activedescendant')]).toEqual([false, document.querySelector('[role="option"]')!.id]);
    hub.features = ['queue_control', LABEL_FEATURE]; flushSync(); expect(offered('label-new')).toBe(true);
    m1.unmount();

    hub.features = null;
    let lateBench!: () => void;
    const api = hub.api as MockApi, origBenches = api.benches.bind(api);
    vi.spyOn(api, 'benches').mockImplementation(() => new Promise((r) => (lateBench = () => r(origBenches()))));
    const m2 = await openWith('new', '[id="pi-new-run"]');
    lateBench();
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('[role="option"]')!.id).toBe('pi-bench-new')));
    expect(m2.input.getAttribute('aria-activedescendant')).toBe('pi-new-run');
    pressKey(m2.input, 'Enter'); expect(go).toHaveBeenCalledWith('/runs/new');
  });
});

describe('CommandPalette async isolation, concurrency, pointer/keyboard, and dialog lifecycle', () => {
  it('aborts stale fetches on close/server switch, caps loop fetches at 6, and handles clear/pointer/focus/cancel', async () => {
    const allRuns = await (hub.api as MockApi).runs();
    const staleRun: Run = { ...allRuns[0]!, id: 'run_stale_1', name: 'stale-run' };
    const freshRun: Run = { ...allRuns[0]!, id: 'run_fresh_2', name: 'fresh-run' };
    let resolveFirst!: (r: Run[]) => void, firstSignal: AbortSignal | undefined, call = 0;
    vi.spyOn(hub.api, 'runs').mockImplementation((sig?: AbortSignal) => (++call === 1 ? ((firstSignal = sig), new Promise<Run[]>((r) => (resolveFirst = r))) : Promise.resolve([freshRun])));
    const open = signal(true), m1 = mountPalette(open);
    open.set(false); flushSync(); expect(firstSignal?.aborted).toBe(true);
    open.set(true); flushSync();
    await vi.waitFor(() => (typeInput(combobox(), 'fresh-run'), expect(document.getElementById('pi-run-run_fresh_2')).not.toBeNull()));
    resolveFirst([staleRun]); await Promise.resolve(); flushSync();
    typeInput(combobox(), 'stale-run'); expect(document.getElementById('pi-run-run_stale_1')).toBeNull(); m1.unmount();

    const hung = new MockApi('normal', 0); let hungSignal: AbortSignal | undefined;
    hung.runs = (s?: AbortSignal) => ((hungSignal = s), new Promise(() => {}));
    hub.api = hung; hub.epoch++;
    const m2 = mountPalette(signal(true)); typeInput(combobox(), 'zzzz-none');
    expect(document.querySelector('.none')?.textContent).toContain('Searching');
    hub.api = new MockApi('normal', 0); hub.epoch++; flushSync();
    expect(hungSignal?.aborted).toBe(true);
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('No matches'))); m2.unmount();

    hub.features = ['queue_control'];
    const api = hub.api as MockApi, baseBench = (await api.benches())[0]!;
    let inFlight = 0, maxInFlight = 0; const resolvers: (() => void)[] = [];
    const jobsSpy = vi.spyOn(api, 'labelJobs');
    vi.spyOn(api, 'benches').mockResolvedValue(Array.from({ length: 10 }, (_, i) => ({ ...baseBench, id: `bn_c${i}`, name: `Bench ${i}` })));
    vi.spyOn(api, 'benchLoops').mockImplementation(() => new Promise((r) => { maxInFlight = Math.max(maxInFlight, ++inFlight); resolvers.push(() => { inFlight--; r([]); }); }));
    const m3 = mountPalette();
    await vi.waitFor(() => (flushSync(), expect(document.getElementById('pi-bench-new')).not.toBeNull()));
    expect([jobsSpy.mock.calls.length, maxInFlight]).toEqual([0, 0]);
    typeInput(combobox(), 'x'); await vi.waitFor(() => expect(resolvers.length).toBe(6));
    while (resolvers.length) { resolvers.shift()!(); await Promise.resolve(); }
    expect(maxInFlight).toBe(6); m3.unmount();

    hub.api = new MockApi('normal', 0); hub.epoch++;
    vi.spyOn(hub.api, 'runs').mockRejectedValue(new ApiError(500, 'internal', 'db down'));
    const m4 = mountPalette(); typeInput(combobox(), 'zzzz-none');
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('could not load runs'))); m4.unmount();

    stubHubMock('normal');
    const opener = hostEl('button'); opener.focus();
    const open5 = signal(true), m5 = mountPalette(open5), input = combobox();
    typeInput(input, 'models');
    document.querySelector<HTMLButtonElement>('.search button.clear')!.click(); flushSync();
    expect([input.value, document.activeElement === input]).toEqual(['', true]);
    const items = [...document.querySelectorAll<HTMLElement>('[role="option"]')];
    const move = (el: HTMLElement, x: number, y: number) => (el.dispatchEvent(new PointerEvent('pointermove', { clientX: x, clientY: y, bubbles: true })), flushSync());
    move(items[0]!, 120, 200); pressKey(input, 'ArrowDown'); move(items[2]!, 120, 200);
    expect(input.getAttribute('aria-activedescendant')).toBe(items[1]!.id);
    move(items[2]!, 124, 240); expect(input.getAttribute('aria-activedescendant')).toBe(items[2]!.id);
    pressKey(input, 'End', { ctrlKey: true }); expect(input.getAttribute('aria-activedescendant')).toBe(items.at(-1)!.id);
    document.getElementById('pi-theme')!.click(); flushSync();
    expect(document.activeElement).toBe(opener); m5.unmount();

    const queued: HTMLDialogElement[] = [];
    stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; queued.push(this); }, writable: true });
    const open6 = signal(true); mountPalette(open6);
    const dlg = document.querySelector<HTMLDialogElement>('dialog.palette')!, cancelEv = new Event('cancel', { cancelable: true });
    dlg.dispatchEvent(cancelEv); open6.set(true); flushSync();
    for (const d of queued.splice(0)) d.dispatchEvent(new Event('close')); flushSync();
    expect([cancelEv.defaultPrevented, dlg.open, open6.get()]).toEqual([true, true, true]);
  });
});
