// @vitest-environment happy-dom
// The Runs list and Run detail on a server with queue control, cloud hand-over phases, and queue wait estimates.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type RunEventHandlers } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Run as RunT } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import {
  btn,
  click,
  deferred,
  openRoute,
  q,
  qa,
  resetSubcase,
  settle,
  stubMatchMedia,
  teardownRoute,
  textOf,
  until,
} from './routeTestHarness.testing';
import Run from './Run';
import Runs from './Runs';

afterEach(teardownRoute);

const row = (t: HTMLElement, id: string) => q<HTMLTableRowElement>(`table.runs tr[data-id="${id}"]`, t)!;
const place = (t: HTMLElement, id: string) => q('.place', row(t, id))?.textContent?.trim();
const openMenu = (t: HTMLElement, id: string) => {
  click(q<HTMLButtonElement>('td.act button', row(t, id))!);
  return qa<HTMLButtonElement>('[role="menuitem"]', row(t, id));
};

async function openRuns(api = new MockApi('normal', 0), waitBtn = true) {
  const res = openRoute('/runs', () => <Runs />, { api });
  await until(() => q(waitBtn ? 'tr[data-id="run_q7c5"] td.act button' : 'tr[data-id="run_q7c5"]', res.target), 'runs loaded');
  return res;
}

async function openWaitLine(api: MockApi) {
  const { target } = openRoute('/runs/run_q7c5', () => <Run />, { api });
  const text = await until(
    () => qa('p, div', target).map((e) => e.textContent ?? '').find((t) => /Starts (in|after)/.test(t) && /\(.*\)\./.test(t)),
    'queue line',
  );
  return { target, text: text.replace(/\s+/g, ' ') };
}

describe('Runs: the training queue', () => {
  it('shows each waiting run its place and applicable moves, moves optimistically, and rolls back on 409', async () => {
    const api = new MockApi('normal', 0);
    const { target } = await openRuns(api);
    expect([place(target, 'run_q4n2'), place(target, 'run_q7c5')]).toEqual(['1st in queue', '2nd in queue']);
    expect(openMenu(target, 'run_7d1e').map(textOf)).toEqual(['Open run', 'Stop']);
    click(document.body);
    expect(openMenu(target, 'run_q4n2').map(textOf)).toEqual(['Move down', 'Remove from queue']);
    const q7Menu = openMenu(target, 'run_q7c5');
    expect(q7Menu.map(textOf)).toEqual(['Start next', 'Move up', 'Remove from queue']);

    const move = vi.spyOn(api, 'moveRun');
    const ok = vi.spyOn(toast, 'success');
    click(q7Menu.find((b) => textOf(b) === 'Start next')!);
    expect([place(target, 'run_q7c5'), place(target, 'run_q4n2')]).toEqual(['1st in queue', '2nd in queue']);
    await until(() => ok.mock.calls.length > 0, 'success toast');
    expect(ok).toHaveBeenCalledWith('fasteners-m starts next', 'When fasteners-s finishes.');
    expect(move).toHaveBeenCalledWith('run_q7c5', { action: 'start' });
    expect(Object.fromEntries((await api.runs()).filter((r) => r.queue_position).map((r) => [r.id, r.queue_position]))).toEqual({ run_q7c5: 1, run_q4n2: 2 });

    // Refusal (409 run_not_queued) rolls order back and informs plainly.
    const api2 = new MockApi('normal', 0);
    const { target: t2 } = await openRuns(api2);
    const gate = deferred<never>();
    vi.spyOn(api2, 'moveRun').mockReturnValue(gate.promise);
    const info = vi.spyOn(toast, 'info');
    click(openMenu(t2, 'run_q7c5').find((b) => textOf(b) === 'Move up')!);
    expect(place(t2, 'run_q7c5')).toBe('1st in queue');
    gate.reject(new ApiError(409, 'run_not_queued', "run 'run_q7c5' is running, not waiting in the queue"));
    await until(() => place(t2, 'run_q7c5') === '2nd in queue', 'rolled back');
    expect(info).toHaveBeenCalledWith('It already started', 'fasteners-m left the queue before the move.');
  });

  it('hides queue move controls from servers without queue control', async () => {
    const api = new MockApi('normal', 0);
    vi.spyOn(api, 'system').mockResolvedValue({ cpu: { name: 'cpu', threads: 1, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [], features: [] });
    const { target } = await openRuns(api, false);
    await new Promise((r) => setTimeout(r, 20));
    flushSync();
    expect(qa('td.act button[aria-label^="Queue actions"]', target)).toHaveLength(0);
    expect(openMenu(target, 'run_q7c5').map(textOf)).toEqual(['Open run', 'Remove from queue']);
    expect(place(target, 'run_q7c5')).toBeUndefined();
  });
});

describe('a cloud run in its hand-over', () => {
  it('lists phase without queue place on desktop/phone and titles its own page with the phase', async () => {
    const api = new MockApi('cloud-upload', 0);
    const list = api.runs.bind(api);
    vi.spyOn(api, 'runs').mockImplementation(async () => (await list()).map((r) => (r.id === 'run_c9e4' ? { ...r, queue_position: 3 } : r)));
    const { target } = await openRuns(api);
    const badge = q('.badge', row(target, 'run_c9e4'))!;
    expect([badge.textContent?.trim(), badge.classList.contains('queued'), place(target, 'run_c9e4')]).toEqual(['Uploading data', true, undefined]);
    expect(openMenu(target, 'run_c9e4').map(textOf)).toEqual(['Open run', 'Stop']);
    click(document.body);

    stubMatchMedia(true);
    const { target: tPhone } = openRoute('/runs', () => <Runs />, { api });
    const phone = await until(() => q('ul.rows a[href$="/runs/run_c9e4"] .r-meta', tPhone), 'phone row');
    expect(phone.textContent).toMatch(/^Uploading data/);

    resetSubcase();
    const { target: tPage } = openRoute('/runs/run_c9e4', () => <Run />, { api: 'cloud-upload' });
    expect((await until(() => q('.badge', tPage), 'page badge')).textContent?.trim()).toBe('Uploading data');
  });
});

describe('Run: waiting estimates and Start next race with SSE running', () => {
  it('says runs in front have no known length without estimates, and withholds first-epoch eta_s', async () => {
    const { text: noEst } = await openWaitLine(new MockApi('no-throughput', 0));
    expect(noEst).not.toMatch(/Starts in about/);
    expect(noEst).toMatch(/Starts in more than|Starts after/);
    expect(noEst).toMatch(/not known yet/);

    const api = new MockApi('normal', 0);
    const runs = api.runs.bind(api);
    const fresh = (r: RunT): RunT => (r.status === 'running' ? { ...r, epoch: 1, step: 3, steps_per_epoch: 50, eta_s: 23 } : r);
    vi.spyOn(api, 'runs').mockImplementation(async (...a) => (await runs(...a)).map(fresh));
    const { target, text } = await openWaitLine(api);
    expect(text).not.toContain('23s left');
    expect(text).toContain('time left not known yet');
    expect(text).not.toMatch(/about (under|~)/);
    expect(text).not.toMatch(/more than \d+s/);
    expect(q('#queue', target)?.textContent).not.toContain('23s left');
  });

  it('keeps the status the stream reported after a 409 refresh was asked for (never back to Queued)', async () => {
    const api = new MockApi('normal', 0);
    let handlers: RunEventHandlers = {};
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const { target } = openRoute('/runs/run_q7c5', () => <Run />, { api });
    const start = await until(() => btn(target, /Start next/, '.callout button'), 'Start next button');
    const queued = await api.run('run_q7c5');
    const held = deferred<typeof queued>();
    const real = api.run.bind(api);
    let first = true;
    vi.spyOn(api, 'run').mockImplementation((id: string) => (first ? ((first = false), held.promise) : real(id)));
    vi.spyOn(api, 'moveRun').mockRejectedValue(new ApiError(409, 'run_not_queued', "run 'run_q7c5' is starting, not waiting in the queue"));
    start.click();
    await until(() => !first, 'refresh requested');
    handlers.status?.({ status: 'running', error: null, steps_per_epoch: 50, epochs: queued.epochs });
    flushSync();
    const badge = () => q('.badge', target)?.textContent?.trim();
    expect(badge()).toBe('Running');
    held.resolve({ ...queued, status: 'queued', queue_position: null });
    await settle(2);
    expect(badge()).toBe('Running');
  });
});
