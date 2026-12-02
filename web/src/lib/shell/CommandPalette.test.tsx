// @vitest-environment happy-dom
// CommandPalette: entity actions, id search, keyboard/pointer nav, server-epoch/async isolation, and focus restoration.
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
const selectedLabel = () => document.querySelector('[role="option"][aria-selected="true"] .label')?.textContent?.trim();
const offered = (id: string) => document.getElementById(`pi-${id}`) !== null;
const mountPalette = (openSig?: Signal<boolean>, onshortcuts = () => {}) =>
  mountShell(() => (openSig ? <CommandPalette bind:open={openSig} onshortcuts={onshortcuts} /> : <CommandPalette open onshortcuts={onshortcuts} />));

async function openWith(query: string, ready = '[role="option"][id^="pi-act-"]') {
  const handle = mountPalette(), input = combobox();
  await vi.waitFor(() => { typeInput(input, query); if (!document.querySelector(ready)) throw new Error('waiting for lists'); });
  return { input, ...handle };
}
function arrowTo(input: HTMLInputElement, id: string) {
  for (let i = 0; i < 40 && input.getAttribute('aria-activedescendant') !== `pi-${id}`; i++) pressKey(input, 'ArrowDown');
  expect(input.getAttribute('aria-activedescendant')).toBe(`pi-${id}`);
}

beforeEach(() => { stubHubMock('normal'); stubDialogEnv(); });
afterEach(teardownShell);

describe('CommandPalette entities, jobs, loops, and idle state', () => {
  it('offers dataset/model actions, id lookup, cloud handover phase, labeling jobs, and loops', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { input, unmount } = await openWith('fasteners');
    const labels = options();
    expect(labels).toContain('New run on fasteners');
    expect(labels.indexOf('fasteners')).toBeLessThan(labels.indexOf('New run on fasteners'));
    const opt = document.getElementById('pi-act-train-ds_fasteners')!;
    expect([opt.getAttribute('role'), opt.textContent?.includes('Train a detector on this dataset')]).toEqual(['option', true]);
    for (let i = 0; i < labels.indexOf('New run on fasteners'); i++) pressKey(input, 'ArrowDown');
    expect(input.getAttribute('aria-activedescendant')).toBe('pi-act-train-ds_fasteners');
    pressKey(input, 'Enter');
    expect(go).toHaveBeenCalledWith('/runs/new?dataset=ds_fasteners');
    unmount();

    const m2 = await openWith('playground shapes-s-best');
    const firstModel = document.querySelector<HTMLElement>('[role="option"]')!;
    expect([firstModel.querySelector('.label')?.textContent?.trim(), firstModel.getAttribute('aria-selected')]).toEqual(['Open shapes-s-best in Playground', 'true']);
    firstModel.click();
    expect(go).toHaveBeenCalledWith(expect.stringMatching(/^\/playground\?model=/));
    m2.unmount();

    const m3 = await openWith('run_q4n2', '#pi-run-run_q4n2');
    const firstRun = document.querySelector<HTMLElement>('[role="option"]')!;
    expect(firstRun.id).toBe('pi-run-run_q4n2');
    firstRun.click();
    expect(go).toHaveBeenCalledWith('/runs/run_q4n2');
    m3.unmount();

    const m4 = await openWith('warehouse-bins', '#pi-label-lb_7c21');
    const job = document.getElementById('pi-label-lb_7c21')!;
    expect([job.querySelector('.label')?.textContent?.trim(), /0 of 40 images labeled/.test(job.textContent ?? '')]).toEqual(['warehouse-bins', true]);
    job.click();
    expect(go).toHaveBeenCalledWith('/datasets/label/lb_7c21');
    m4.unmount();

    const loop = (await Promise.all((await hub.api.benches()).map((b) => hub.api.benchLoops(b.id)))).flat()[0]!;
    const m5 = await openWith(loop.name, `#pi-loop-${loop.id}`);
    document.getElementById(`pi-loop-${loop.id}`)!.click();
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${loop.bench_id}/loops/${loop.id}`);
    m5.unmount();

    hub.api = new MockApi('cloud-upload', 0);
    await openWith('shapes-hard-x', '#pi-run-run_c9e4');
    expect(document.querySelector('#pi-run-run_c9e4 .hint')?.textContent?.trim()).toMatch(/^Uploading data/);
  });

  it('omits entity actions when empty, wraps selection, lists active runs by status, and orders This page -> Recent -> Go to', async () => {
    const m1 = mountPalette();
    expect(document.querySelector('[id^="pi-act-"]')).toBeNull();
    const input = combobox(), first = selectedLabel();
    pressKey(input, 'ArrowUp'); expect(selectedLabel()).toBe(options().at(-1));
    pressKey(input, 'ArrowDown'); expect(selectedLabel()).toBe(first);
    m1.unmount();

    const active = (await (hub.api as MockApi).runs()).filter((r) => ['running', 'stopping', 'queued'].includes(r.status));
    expect(active.length).toBeGreaterThan(0);
    const m2 = await openWith('', '[id^="pi-run-"]');
    expect([...document.querySelectorAll<HTMLElement>('[id^="pi-run-"]')].map((o) => o.id.replace('pi-run-', '')).sort()).toEqual(active.map((r) => r.id).sort());
    m2.unmount();

    localStorage.setItem('folo.palette.recent', JSON.stringify(['nav-models']));
    const { pageCommandList } = await import('./pageCommands');
    const stop = vi.fn();
    pageCommandList.items = [{ id: 'stop', label: 'Stop fasteners-s', icon: (await import('$icons/square')).default, run: stop }];
    mountPalette();
    expect([...document.querySelectorAll('.group')].map((g) => g.textContent?.trim()).slice(0, 3)).toEqual(['This page', 'Recent', 'Go to']);
    expect(options().slice(0, 2)).toEqual(['Stop fasteners-s', 'Models']);
    pressKey(combobox(), 'Enter');
    expect(stop).toHaveBeenCalledOnce();
  });

  it('announces result count after pause while keeping focus in combobox', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const { input } = await openWith('fasteners');
    input.focus();
    const status = document.querySelector<HTMLElement>('[role="status"]')!;
    expect([status.getAttribute('aria-live'), status.textContent]).toEqual(['polite', '']);
    vi.advanceTimersByTime(600); flushSync();
    expect(status.textContent).toBe(`${options().length} results`);
    typeInput(input, 'zzzzqqq');
    vi.advanceTimersByTime(600); flushSync();
    expect(status.textContent).toBe('No results');
    expect(document.activeElement).toBe(input);
  });

  it('indexes Settings sections (respecting cloud) and omits key hints/footer/sidebar on touch-only devices', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const m1 = await openWith('cloud', '[id="pi-settings-cloud"]');
    expect(options()).toEqual(['Cloud']);
    pressKey(m1.input, 'Enter');
    expect(go).toHaveBeenCalledWith('/settings?section=cloud');
    m1.unmount();

    hub.api = new MockApi('cloud-off', 0);
    const m2 = await openWith('settings', '[id="pi-settings-connection"]');
    await vi.waitFor(async () => expect((await hub.api.system()).features).not.toContain('cloud'));
    flushSync();
    expect(document.querySelector('[id="pi-settings-cloud"]')).toBeNull();
    m2.unmount();

    stubMatchMedia((q) => q.includes('hover: none'));
    await openWith('o', '[role="option"]');
    expect(options()).toContain('Overview');
    expect(options()).not.toContain('Collapse sidebar');
    expect([document.querySelector('.palette footer'), document.querySelector('.palette kbd')]).toEqual([null, null]);
  });
});

describe('CommandPalette server capabilities and selection stability', () => {
  it('gates New labeling job on LABEL_FEATURE (reactively while open) and preserves highlight across list updates', async () => {
    for (const [features, shown] of [[[LABEL_FEATURE], true], [['queue_control'], false], [null, true]] as const) {
      hub.features = features;
      const m = await openWith('new', '[id="pi-new-run"]');
      expect(offered('label-new')).toBe(shown);
      typeInput(m.input, 'label images');
      expect(offered('label')).toBe(true);
      m.unmount();
    }

    hub.features = null;
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const mLive = await openWith('new', '[id^="pi-act-train-"]');
    expect(offered('label-new')).toBe(true);
    arrowTo(mLive.input, 'label-new');
    hub.features = ['queue_control']; flushSync();
    expect(offered('label-new')).toBe(false);
    const first = document.querySelector<HTMLElement>('[role="option"]')!;
    expect([mLive.input.getAttribute('aria-activedescendant'), first.getAttribute('aria-selected')]).toEqual([first.id, 'true']);
    hub.features = ['queue_control', LABEL_FEATURE]; flushSync();
    expect(offered('label-new')).toBe(true);
    hub.features = ['queue_control']; flushSync();
    pressKey(mLive.input, 'Enter');
    expect(go).toHaveBeenCalledTimes(1);
    expect(first.id).not.toMatch(/^pi-act-train-/);
    expect(go.mock.calls[0]![0]).not.toMatch(/dataset=/);
    mLive.unmount();

    // Late benches prepend above pi-new-run without stealing highlight; late datasets preserve pi-label-new.
    hub.features = null; go.mockClear();
    let lateBench!: () => void, lateDs!: () => void;
    const api = hub.api as MockApi, origBenches = api.benches.bind(api), origDs = api.datasets.bind(api);
    vi.spyOn(api, 'benches').mockImplementation(() => new Promise((r) => (lateBench = () => r(origBenches()))));
    const mB = await openWith('new', '[id="pi-new-run"]');
    expect([document.querySelector('[role="option"]')!.id, mB.input.getAttribute('aria-activedescendant')]).toEqual(['pi-new-run', 'pi-new-run']);
    lateBench();
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('[role="option"]')!.id).toBe('pi-bench-new')));
    expect(mB.input.getAttribute('aria-activedescendant')).toBe('pi-new-run');
    pressKey(mB.input, 'Enter');
    expect(go).toHaveBeenCalledWith('/runs/new');
    mB.unmount();

    vi.restoreAllMocks();
    const go2 = vi.spyOn(router, 'go').mockImplementation(() => {});
    vi.spyOn(api, 'datasets').mockImplementation(() => new Promise((r) => (lateDs = () => r(origDs()))));
    const mD = await openWith('new', '[id="pi-label-new"]');
    arrowTo(mD.input, 'label-new');
    lateDs();
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('[id^="pi-act-train-"]')).not.toBeNull()));
    expect(mD.input.getAttribute('aria-activedescendant')).toBe('pi-label-new');
    pressKey(mD.input, 'Enter');
    expect(go2).toHaveBeenCalledWith('/datasets/label?new=1');
  });
});

describe('CommandPalette async isolation, deferred loops, clear, pointer guard, and dialog lifecycle', () => {
  it('isolates server switches, aborts stale fetches on close, and restarts cleanly on mid-open server switch', async () => {
    const open = signal(true);
    const m1 = mountPalette(open);
    const runsCount = () => document.querySelectorAll('[id^="pi-run-"]').length;
    await vi.waitFor(() => (flushSync(), expect(runsCount()).toBeGreaterThan(0)));
    open.set(false); flushSync();

    let late!: (r: Run[]) => void;
    const a = new MockApi('normal', 0), aRuns = await a.runs();
    a.runs = () => new Promise((r) => (late = r));
    hub.api = a; open.set(true); flushSync(); open.set(false); flushSync();

    const b = new MockApi('normal', 0);
    b.runs = () => Promise.reject(new ApiError(500, 'internal', 'the run index could not be read'));
    hub.api = b; hub.epoch++; open.set(true); flushSync();
    late(aRuns);
    await vi.waitFor(() => (typeInput(combobox(), 'fasteners'), expect(document.querySelector('[id^="pi-ds-"]')).not.toBeNull()));
    expect([aRuns.some((r) => r.name.includes('fasteners')), runsCount()]).toEqual([true, 0]);
    m1.unmount();

    // Same-server open/close abort + discard stale response.
    hub.api = new MockApi('normal', 0); hub.epoch++;
    const allRuns = await (hub.api as MockApi).runs();
    const staleRun: Run = { ...allRuns[0]!, id: 'run_stale_1', name: 'stale-run-from-open-1' };
    const freshRun: Run = { ...allRuns[0]!, id: 'run_fresh_2', name: 'fresh-run-from-open-2' };
    let resolveFirst!: (r: Run[]) => void, firstSignal: AbortSignal | undefined, call = 0;
    vi.spyOn(hub.api, 'runs').mockImplementation((sig?: AbortSignal) => (++call === 1 ? ((firstSignal = sig), new Promise<Run[]>((r) => (resolveFirst = r))) : Promise.resolve([freshRun])));
    const open2 = signal(true), m2 = mountPalette(open2);
    expect([call, firstSignal?.aborted]).toEqual([1, false]);
    open2.set(false); flushSync(); expect(firstSignal?.aborted).toBe(true);
    open2.set(true); flushSync();
    await vi.waitFor(() => (typeInput(combobox(), 'fresh-run'), expect(document.getElementById('pi-run-run_fresh_2')).not.toBeNull()));
    resolveFirst([staleRun]); await Promise.resolve(); flushSync();
    typeInput(combobox(), 'stale-run');
    expect(document.getElementById('pi-run-run_stale_1')).toBeNull();
    m2.unmount();

    // Server switch while already open aborts hung fetch without wedging Searching….
    const hung = new MockApi('normal', 0);
    let hungSignal: AbortSignal | undefined;
    hung.runs = (s?: AbortSignal) => ((hungSignal = s), new Promise(() => {}));
    hub.api = hung; hub.epoch++;
    mountPalette(signal(true));
    typeInput(combobox(), 'zzzz-unmatched-query');
    expect(document.querySelector('.none')?.textContent).toContain('Searching');
    hub.api = new MockApi('normal', 0); hub.epoch++; flushSync();
    expect(hungSignal?.aborted).toBe(true);
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('No matches for “zzzz-unmatched-query”')));
  });

  it('defers loop fetches (concurrency cap 6), skips labelJobs without feature, and distinguishes loading/error/empty', async () => {
    hub.features = ['queue_control'];
    const api = hub.api as MockApi, baseBench = (await api.benches())[0]!;
    let inFlight = 0, maxInFlight = 0;
    const resolvers: (() => void)[] = [];
    const jobsSpy = vi.spyOn(api, 'labelJobs');
    vi.spyOn(api, 'benches').mockResolvedValue(Array.from({ length: 10 }, (_, i) => ({ ...baseBench, id: `bn_c${i}`, name: `Bench ${i}` })));
    const loopsSpy = vi.spyOn(api, 'benchLoops').mockImplementation(
      () => new Promise((resolve) => { maxInFlight = Math.max(maxInFlight, ++inFlight); resolvers.push(() => { inFlight--; resolve([]); }); }),
    );
    const m1 = mountPalette();
    await vi.waitFor(() => (flushSync(), expect(document.getElementById('pi-bench-new')).not.toBeNull()));
    expect([loopsSpy.mock.calls.length, jobsSpy.mock.calls.length, maxInFlight]).toEqual([0, 0, 0]);
    typeInput(combobox(), 'x');
    await vi.waitFor(() => expect(resolvers.length).toBe(6));
    expect(maxInFlight).toBe(6);
    while (resolvers.length) { resolvers.shift()!(); await Promise.resolve(); }
    await vi.waitFor(() => expect(inFlight).toBe(0));
    expect(maxInFlight).toBe(6);
    m1.unmount();

    hub.api = new MockApi('normal', 0); hub.epoch++;
    let resolveRuns!: (r: Run[]) => void;
    vi.spyOn(hub.api, 'runs').mockImplementation(() => new Promise<Run[]>((r) => (resolveRuns = r)));
    const m2 = mountPalette();
    typeInput(combobox(), 'zzzz-unmatched-query');
    expect(document.querySelector('.none')?.textContent).toContain('Searching');
    expect(document.querySelector('.none')?.textContent).not.toContain('No matches');
    resolveRuns([]);
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('No matches for “zzzz-unmatched-query”')));
    m2.unmount();

    hub.api = new MockApi('normal', 0); hub.epoch++;
    vi.spyOn(hub.api, 'runs').mockRejectedValue(new ApiError(500, 'internal', 'db down'));
    mountPalette();
    typeInput(combobox(), 'zzzz-unmatched-query');
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('could not load runs')));
  });

  it('supports inline clear button, stationary pointermove guard, focus restore, Ctrl+Home/End, and native cancel/close races', () => {
    const m1 = mountPalette(), input = combobox();
    expect(document.querySelector('.search button.clear')).toBeNull();
    typeInput(input, 'models');
    const clear = document.querySelector<HTMLButtonElement>('.search button.clear')!;
    expect(clear.getAttribute('aria-label')).toBe('Clear search');
    clear.click(); flushSync();
    expect([input.value, document.querySelector('.search button.clear'), document.activeElement === input]).toEqual(['', null, true]);

    const items = [...document.querySelectorAll<HTMLElement>('[role="option"]')];
    const move = (el: HTMLElement, x: number, y: number) => (el.dispatchEvent(new PointerEvent('pointermove', { clientX: x, clientY: y, bubbles: true })), flushSync());
    move(items[0]!, 120, 200); expect(input.getAttribute('aria-activedescendant')).toBe(items[0]!.id);
    pressKey(input, 'ArrowDown'); expect(input.getAttribute('aria-activedescendant')).toBe(items[1]!.id);
    move(items[2]!, 120, 200); expect(input.getAttribute('aria-activedescendant')).toBe(items[1]!.id);
    move(items[2]!, 124, 240); expect(input.getAttribute('aria-activedescendant')).toBe(items[2]!.id);
    expect(pressKey(input, 'End', { ctrlKey: true }).defaultPrevented).toBe(true);
    expect(input.getAttribute('aria-activedescendant')).toBe(items.at(-1)!.id);
    expect(pressKey(input, 'Home', { ctrlKey: true }).defaultPrevented).toBe(true);
    expect(input.getAttribute('aria-activedescendant')).toBe(items[0]!.id);
    m1.unmount();

    const opener = hostEl('button'); opener.textContent = 'Trigger'; opener.focus();
    const otherDialog = hostEl('dialog'), otherBtn = hostEl('button', otherDialog);
    const open = signal(true);
    const m2 = mountPalette(open, () => { otherDialog.open = true; otherBtn.focus(); });
    document.getElementById('pi-theme')!.click(); flushSync();
    expect(document.activeElement).toBe(opener);
    open.set(true); flushSync();
    document.getElementById('pi-shortcuts')!.click(); flushSync();
    expect(document.activeElement).toBe(otherBtn);
    m2.unmount(); otherDialog.remove(); opener.remove();

    // Stale queued close + synchronous native cancel reopen.
    const queuedCloses: HTMLDialogElement[] = [];
    stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; queuedCloses.push(this); }, writable: true });
    let sig: AbortSignal | undefined;
    vi.spyOn(hub.api, 'runs').mockImplementation((s?: AbortSignal) => ((sig = s), new Promise(() => {})));
    const open3 = signal(true);
    mountPalette(open3);
    const dlg = document.querySelector<HTMLDialogElement>('dialog.palette')!;
    const cancelEv = new Event('cancel', { cancelable: true });
    dlg.dispatchEvent(cancelEv);
    expect([cancelEv.defaultPrevented, dlg.open, open3.get()]).toEqual([true, false, false]);
    open3.set(true); flushSync();
    expect([dlg.open, open3.get(), sig?.aborted]).toEqual([true, true, false]);
    for (const d of queuedCloses.splice(0)) d.dispatchEvent(new Event('close'));
    flushSync();
    expect([dlg.open, open3.get(), sig?.aborted]).toEqual([true, true, false]);
  });
});
