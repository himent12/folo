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

function mountPalette(openSig?: Signal<boolean>, onshortcuts = () => {}) {
  return mountShell(() => (openSig ? <CommandPalette bind:open={openSig} onshortcuts={onshortcuts} /> : <CommandPalette open onshortcuts={onshortcuts} />));
}

async function openWith(query: string, ready = '[role="option"][id^="pi-act-"]') {
  const handle = mountPalette();
  const input = combobox();
  await vi.waitFor(() => {
    typeInput(input, query);
    if (!document.querySelector(ready)) throw new Error('waiting for the lists');
  });
  return { input, ...handle };
}

function arrowTo(input: HTMLInputElement, id: string) {
  for (let i = 0; i < 40 && input.getAttribute('aria-activedescendant') !== `pi-${id}`; i++) pressKey(input, 'ArrowDown');
  expect(input.getAttribute('aria-activedescendant')).toBe(`pi-${id}`);
}

beforeEach(() => { stubHubMock('normal'); stubDialogEnv(); });
afterEach(teardownShell);

describe('CommandPalette actions on entities', () => {
  it('a dataset name offers a run on it, below the dataset, and Enter starts it', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { input } = await openWith('fasteners');
    const labels = options();
    expect(labels).toContain('New run on fasteners');
    expect(labels.indexOf('fasteners')).toBeLessThan(labels.indexOf('New run on fasteners'));
    const opt = document.getElementById('pi-act-train-ds_fasteners')!;
    expect(opt.getAttribute('role')).toBe('option');
    expect(opt.textContent).toContain('Train a detector on this dataset');
    for (let i = 0; i < labels.indexOf('New run on fasteners'); i++) pressKey(input, 'ArrowDown');
    expect(input.getAttribute('aria-activedescendant')).toBe('pi-act-train-ds_fasteners');
    pressKey(input, 'Enter');
    expect(go).toHaveBeenCalledWith('/runs/new?dataset=ds_fasteners');
  });

  it('a model name offers it in the Playground', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await openWith('playground shapes-s-best');
    const first = document.querySelector<HTMLElement>('[role="option"]')!;
    expect(first.querySelector('.label')?.textContent?.trim()).toBe('Open shapes-s-best in Playground');
    expect(first.getAttribute('aria-selected')).toBe('true');
    first.click();
    expect(go).toHaveBeenCalledWith(expect.stringMatching(/^\/playground\?model=/));
  });

  it('finds a run by the id its page shows, and opens it (shell F3)', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await openWith('run_q4n2', '#pi-run-run_q4n2');
    const first = document.querySelector<HTMLElement>('[role="option"]')!;
    expect(first.id).toBe('pi-run-run_q4n2');
    first.click();
    expect(go).toHaveBeenCalledWith('/runs/run_q4n2');
  });

  it('writes a cloud run in its hand-over by its phase, not as Queued', async () => {
    hub.api = new MockApi('cloud-upload', 0);
    await openWith('shapes-hard-x', '#pi-run-run_c9e4');
    expect(document.querySelector('#pi-run-run_c9e4 .hint')?.textContent?.trim()).toMatch(/^Uploading data/);
  });
});

describe('CommandPalette: labeling jobs and loops', () => {
  it('finds a labeling job and a loop by name, like a benchmark, and opens them', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { unmount } = await openWith('warehouse-bins', '#pi-label-lb_7c21');
    const job = document.getElementById('pi-label-lb_7c21')!;
    expect(job.querySelector('.label')?.textContent?.trim()).toBe('warehouse-bins');
    expect(job.textContent).toMatch(/0 of 40 images labeled/);
    job.click();
    expect(go).toHaveBeenCalledWith('/datasets/label/lb_7c21');
    unmount();
    const loop = (await Promise.all((await hub.api.benches()).map((b) => hub.api.benchLoops(b.id)))).flat()[0]!;
    await openWith(loop.name, `#pi-loop-${loop.id}`);
    document.getElementById(`pi-loop-${loop.id}`)!.click();
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${loop.bench_id}/loops/${loop.id}`);
  });
});

describe('CommandPalette with no query', () => {
  it('offers no action on an entity before a query names one, and wraps the selection at both ends', () => {
    mountPalette();
    expect(document.querySelector('[id^="pi-act-"]')).toBeNull();
    const input = combobox(), first = selectedLabel();
    pressKey(input, 'ArrowUp');
    expect(selectedLabel()).toBe(options().at(-1));
    pressKey(input, 'ArrowDown');
    expect(selectedLabel()).toBe(first);
  });

  it('lists the runs in flight, by their status, not their display word', async () => {
    const active = (await (hub.api as MockApi).runs()).filter((r) => ['running', 'stopping', 'queued'].includes(r.status));
    expect(active.length).toBeGreaterThan(0);
    await openWith('', '[id^="pi-run-"]');
    const listed = [...document.querySelectorAll<HTMLElement>('[id^="pi-run-"]')].map((o) => o.id.replace('pi-run-', ''));
    expect(listed.sort()).toEqual(active.map((r) => r.id).sort());
  });

  it('announces the result count once typing pauses, and keeps focus in the field', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const { input } = await openWith('fasteners');
    input.focus();
    const status = document.querySelector<HTMLElement>('[role="status"]')!;
    expect(status.getAttribute('aria-live')).toBe('polite');
    expect(status.textContent).toBe('');
    vi.advanceTimersByTime(600); flushSync();
    expect(status.textContent).toBe(`${options().length} results`);
    typeInput(input, 'zzzzqqq');
    vi.advanceTimersByTime(600); flushSync();
    expect(status.textContent).toBe('No results');
    expect(document.activeElement).toBe(input);
  });

  it('lists the page commands first, then the items chosen last', async () => {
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
});

describe('CommandPalette: Settings and touch (shell F14, F17)', () => {
  it("finds Settings' sections by what they hold, and opens the section", async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { input } = await openWith('cloud', '[id="pi-settings-cloud"]');
    expect(options()).toEqual(['Cloud']);
    pressKey(input, 'Enter');
    expect(go).toHaveBeenCalledWith('/settings?section=cloud');
  });

  it('offers no Cloud section on a server without cloud compute', async () => {
    hub.api = new MockApi('cloud-off', 0);
    await openWith('settings', '[id="pi-settings-connection"]');
    await vi.waitFor(async () => expect((await hub.api.system()).features).not.toContain('cloud'));
    flushSync();
    expect(document.querySelector('[id="pi-settings-cloud"]')).toBeNull();
  });

  it('shows no key hints, footer or sidebar action on a touch-only device', async () => {
    stubMatchMedia((q) => q.includes('hover: none'));
    await openWith('o', '[role="option"]');
    expect(options()).toContain('Overview');
    expect(options()).not.toContain('Collapse sidebar');
    expect(document.querySelector('.palette footer')).toBeNull();
    expect(document.querySelector('.palette kbd')).toBeNull();
  });
});

describe('CommandPalette: what the server can do', () => {
  for (const [what, features, shown] of [
    ['lists labeling', [LABEL_FEATURE], true],
    ['lists features without labeling', ['queue_control'], false],
    ['lists no features (an older server, the demo)', null, true],
  ] as const) {
    it(`${shown ? 'offers' : 'does not offer'} New labeling job when the server's health ${what}; Label images always`, async () => {
      hub.features = features;
      const { input } = await openWith('new', '[id="pi-new-run"]');
      expect(offered('label-new')).toBe(shown);
      typeInput(input, 'label images');
      expect(offered('label')).toBe(true);
    });
  }

  it('follows a later health answer while open (a server restarted with other features)', async () => {
    await openWith('new', '[id="pi-new-run"]');
    expect(offered('label-new')).toBe(true);
    hub.features = ['queue_control']; flushSync();
    expect(offered('label-new')).toBe(false);
    hub.features = ['queue_control', LABEL_FEATURE]; flushSync();
    expect(offered('label-new')).toBe(true);
  });

  it('keeps the highlight on its command, and gives it to the first when that command goes', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { input } = await openWith('new', '[id^="pi-act-train-"]');
    arrowTo(input, 'label-new');
    hub.features = ['queue_control']; flushSync();
    const first = document.querySelector<HTMLElement>('[role="option"]')!;
    expect(input.getAttribute('aria-activedescendant')).toBe(first.id);
    expect(first.getAttribute('aria-selected')).toBe('true');
    pressKey(input, 'Enter');
    expect(go).toHaveBeenCalledTimes(1);
    expect(first.id).not.toMatch(/^pi-act-train-/);
    expect(go.mock.calls[0]![0]).not.toMatch(/dataset=/);
  });

  it('keeps the first item highlighted when a row loads above it', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    let late!: () => void;
    const api = hub.api as MockApi, benches = api.benches.bind(api);
    vi.spyOn(api, 'benches').mockImplementation(() => new Promise((r) => (late = () => r(benches()))));
    const { input } = await openWith('new', '[id="pi-new-run"]');
    expect(document.querySelector('[role="option"]')!.id).toBe('pi-new-run');
    expect(input.getAttribute('aria-activedescendant')).toBe('pi-new-run');
    late();
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('[role="option"]')!.id).toBe('pi-bench-new')));
    expect(input.getAttribute('aria-activedescendant')).toBe('pi-new-run');
    pressKey(input, 'Enter');
    expect(go).toHaveBeenCalledWith('/runs/new');
  });

  it('keeps the highlight on its command when a list loads late', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    let late!: () => void;
    const api = hub.api as MockApi, datasets = api.datasets.bind(api);
    vi.spyOn(api, 'datasets').mockImplementation(() => new Promise((r) => (late = () => r(datasets()))));
    const { input } = await openWith('new', '[id="pi-label-new"]');
    arrowTo(input, 'label-new');
    late();
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('[id^="pi-act-train-"]')).not.toBeNull()));
    expect(input.getAttribute('aria-activedescendant')).toBe('pi-label-new');
    pressKey(input, 'Enter');
    expect(go).toHaveBeenCalledWith('/datasets/label?new=1');
  });
});

describe('CommandPalette after a switch to another server', () => {
  it('lists nothing of the server before: neither what it listed nor an answer that comes late (review R4)', async () => {
    const open = signal(true);
    mountPalette(open);
    const runs = () => document.querySelectorAll('[id^="pi-run-"]').length;
    await vi.waitFor(() => (flushSync(), expect(runs()).toBeGreaterThan(0)));
    open.set(false); flushSync();

    let late!: (r: Run[]) => void;
    const a = new MockApi('normal', 0), aRuns = await a.runs();
    a.runs = () => new Promise((r) => (late = r));
    hub.api = a;
    open.set(true); flushSync(); open.set(false); flushSync();

    const b = new MockApi('normal', 0);
    b.runs = () => Promise.reject(new ApiError(500, 'internal', 'the run index could not be read'));
    hub.api = b; hub.epoch++;
    open.set(true); flushSync();
    late(aRuns);
    const input = combobox();
    await vi.waitFor(() => (typeInput(input, 'fasteners'), expect(document.querySelector('[id^="pi-ds-"]')).not.toBeNull()));
    expect(aRuns.some((r) => r.name.includes('fasteners'))).toBe(true);
    expect(runs()).toBe(0);
  });
});

describe('CommandPalette: async hardening, deferred loops, clear button, and pointer guard', () => {
  it('aborts and discards stale fetches across open/close cycles on the same server', async () => {
    const allRuns = await (hub.api as MockApi).runs();
    const staleRun: Run = { ...allRuns[0]!, id: 'run_stale_1', name: 'stale-run-from-open-1' };
    const freshRun: Run = { ...allRuns[0]!, id: 'run_fresh_2', name: 'fresh-run-from-open-2' };
    let resolveFirst!: (r: Run[]) => void, firstSignal: AbortSignal | undefined, call = 0;
    vi.spyOn(hub.api, 'runs').mockImplementation((sig?: AbortSignal) => (++call === 1 ? ((firstSignal = sig), new Promise<Run[]>((r) => (resolveFirst = r))) : Promise.resolve([freshRun])));

    const open = signal(true);
    mountPalette(open);
    expect([call, firstSignal?.aborted]).toEqual([1, false]);
    open.set(false); flushSync();
    expect(firstSignal?.aborted).toBe(true);

    open.set(true); flushSync();
    const input = combobox();
    await vi.waitFor(() => (typeInput(input, 'fresh-run'), expect(document.getElementById('pi-run-run_fresh_2')).not.toBeNull()));
    resolveFirst([staleRun]);
    await Promise.resolve(); flushSync();
    typeInput(input, 'stale-run');
    expect(document.getElementById('pi-run-run_stale_1')).toBeNull();
  });

  it('defers per-benchmark loop fetches until a relevant query and skips labelJobs when lacking LABEL_FEATURE', async () => {
    hub.features = ['queue_control'];
    const api = hub.api as MockApi;
    const loopsSpy = vi.spyOn(api, 'benchLoops'), jobsSpy = vi.spyOn(api, 'labelJobs');
    mountPalette();
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('[id="pi-bench-new"]')).not.toBeNull()));
    expect(loopsSpy).not.toHaveBeenCalled();
    expect(jobsSpy).not.toHaveBeenCalled();
    typeInput(combobox(), 'lo');
    await vi.waitFor(() => expect(loopsSpy).toHaveBeenCalled());
  });

  it('distinguishes loading and unavailable entity lookups from "No matches"', async () => {
    let resolveRuns!: (r: Run[]) => void;
    vi.spyOn(hub.api, 'runs').mockImplementation(() => new Promise<Run[]>((r) => (resolveRuns = r)));
    const first = mountPalette();
    typeInput(combobox(), 'zzzz-unmatched-query');
    expect(document.querySelector('.none')?.textContent).toContain('Searching');
    expect(document.querySelector('.none')?.textContent).not.toContain('No matches');
    resolveRuns([]);
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('No matches for “zzzz-unmatched-query”')));

    first.unmount();
    hub.api = new MockApi('normal', 0);
    vi.spyOn(hub.api, 'runs').mockRejectedValue(new ApiError(500, 'internal', 'db down'));
    mountPalette();
    typeInput(combobox(), 'zzzz-unmatched-query');
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('could not load runs')));
  });

  it('provides an inline clear button in .search that resets query and refocuses input', () => {
    mountPalette();
    const input = combobox();
    expect(document.querySelector('.search button.clear')).toBeNull();
    typeInput(input, 'models');
    const clear = document.querySelector<HTMLButtonElement>('.search button.clear')!;
    expect(clear).not.toBeNull();
    expect(clear.getAttribute('aria-label')).toBe('Clear search');
    clear.click(); flushSync();
    expect(input.value).toBe('');
    expect(document.querySelector('.search button.clear')).toBeNull();
    expect(document.activeElement).toBe(input);
  });

  it('ignores stationary pointermove coordinates during keyboard navigation', () => {
    mountPalette();
    const input = combobox(), items = [...document.querySelectorAll<HTMLElement>('[role="option"]')];
    expect(items.length).toBeGreaterThanOrEqual(3);
    const move = (el: HTMLElement, x: number, y: number) => (el.dispatchEvent(new PointerEvent('pointermove', { clientX: x, clientY: y, bubbles: true })), flushSync());
    move(items[0]!, 120, 200);
    expect(input.getAttribute('aria-activedescendant')).toBe(items[0]!.id);
    pressKey(input, 'ArrowDown');
    expect(input.getAttribute('aria-activedescendant')).toBe(items[1]!.id);
    move(items[2]!, 120, 200);
    expect(input.getAttribute('aria-activedescendant')).toBe(items[1]!.id);
    move(items[2]!, 124, 240);
    expect(input.getAttribute('aria-activedescendant')).toBe(items[2]!.id);
  });

  it('restarts fetches cleanly on a server switch while already open without wedging Searching…', async () => {
    const a = new MockApi('normal', 0);
    let aSignal: AbortSignal | undefined;
    a.runs = (s?: AbortSignal) => ((aSignal = s), new Promise(() => {}));
    hub.api = a;
    mountPalette(signal(true));
    typeInput(combobox(), 'zzzz-unmatched-query');
    expect(document.querySelector('.none')?.textContent).toContain('Searching');
    hub.api = new MockApi('normal', 0); hub.epoch++; flushSync();
    expect(aSignal?.aborted).toBe(true);
    await vi.waitFor(() => (flushSync(), expect(document.querySelector('.none')?.textContent).toContain('No matches for “zzzz-unmatched-query”')));
  });

  it('gates deferred loop fetches on the current opening benchmarks and caps concurrency at 6', async () => {
    const api = hub.api as MockApi, baseBench = (await api.benches())[0]!;
    let inFlight = 0, maxInFlight = 0;
    const resolvers: (() => void)[] = [];
    vi.spyOn(api, 'benches').mockResolvedValue(Array.from({ length: 10 }, (_, i) => ({ ...baseBench, id: `bn_c${i}`, name: `Bench ${i}` })));
    vi.spyOn(api, 'benchLoops').mockImplementation(
      () => new Promise((resolve) => { maxInFlight = Math.max(maxInFlight, ++inFlight); resolvers.push(() => { inFlight--; resolve([]); }); }),
    );
    mountPalette();
    await vi.waitFor(() => (flushSync(), expect(document.getElementById('pi-bench-new')).not.toBeNull()));
    expect(maxInFlight).toBe(0);
    typeInput(combobox(), 'x');
    await vi.waitFor(() => expect(resolvers.length).toBe(6));
    expect(maxInFlight).toBe(6);
    while (resolvers.length) { resolvers.shift()!(); await Promise.resolve(); }
    await vi.waitFor(() => expect(inFlight).toBe(0));
    expect(maxInFlight).toBe(6);
  });

  it('restores opener focus on close and in-place commands, but does not steal focus from a dialog opened by a command', () => {
    const opener = hostEl('button'); opener.textContent = 'Trigger'; opener.focus();
    const otherDialog = hostEl('dialog'), otherBtn = hostEl('button', otherDialog);
    const open = signal(true);
    mountPalette(open, () => { otherDialog.open = true; otherBtn.focus(); });
    document.getElementById('pi-theme')!.click(); flushSync();
    expect(document.activeElement).toBe(opener);
    open.set(true); flushSync();
    document.getElementById('pi-shortcuts')!.click(); flushSync();
    expect(document.activeElement).toBe(otherBtn);
  });

  it('ignores a stale queued native close event delivered after the palette has reopened, and supports Ctrl+Home/End', () => {
    const open = signal(true);
    let secondSignal: AbortSignal | undefined;
    vi.spyOn(hub.api, 'runs').mockImplementation((s?: AbortSignal) => ((secondSignal = s), new Promise(() => {})));
    mountPalette(open);
    const dlg = document.querySelector<HTMLDialogElement>('dialog.palette')!, input = combobox();
    const opts = () => [...document.querySelectorAll<HTMLElement>('[role="option"]')];
    expect(pressKey(input, 'End', { ctrlKey: true }).defaultPrevented).toBe(true);
    expect(input.getAttribute('aria-activedescendant')).toBe(opts().at(-1)!.id);
    expect(pressKey(input, 'Home', { ctrlKey: true }).defaultPrevented).toBe(true);
    expect(input.getAttribute('aria-activedescendant')).toBe(opts()[0]!.id);

    open.set(false); flushSync(); open.set(true); flushSync();
    expect([dlg.open, secondSignal?.aborted]).toEqual([true, false]);
    dlg.dispatchEvent(new Event('close')); flushSync();
    expect([open.get(), secondSignal?.aborted]).toEqual([true, false]);
  });

  it('closes synchronously on native cancel (Escape) so reopening before queued close fires works', () => {
    const queuedCloses: HTMLDialogElement[] = [];
    stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; queuedCloses.push(this); }, writable: true });
    const open = signal(true);
    mountPalette(open);
    const dlg = document.querySelector<HTMLDialogElement>('dialog.palette')!;
    expect(dlg.open).toBe(true);
    const cancelEv = new Event('cancel', { cancelable: true });
    dlg.dispatchEvent(cancelEv);
    expect([cancelEv.defaultPrevented, dlg.open, open.get()]).toEqual([true, false, false]);
    open.set(true); flushSync();
    expect([dlg.open, open.get()]).toEqual([true, true]);
    for (const d of queuedCloses.splice(0)) d.dispatchEvent(new Event('close'));
    flushSync();
    expect([dlg.open, open.get()]).toEqual([true, true]);
  });
});
