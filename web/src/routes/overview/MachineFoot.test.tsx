// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import MachineFoot from './MachineFoot';

let target: HTMLElement;
let view: Rendered | undefined;
let prevHub: [typeof hub.api, typeof hub.mode, number];

beforeEach(() => {
  prevHub = [hub.api, hub.mode, hub.epoch];
  target = document.body.appendChild(document.createElement('div'));
});

afterEach(() => {
  const prev = view;
  view = undefined;
  try { prev?.unmount(); } finally {
    target.remove();
    [hub.api, hub.mode, hub.epoch] = prevHub;
    vi.useRealTimers();
    vi.restoreAllMocks();
  }
});

async function mountFoot(edit: (r: Run) => Run = (r) => r, fakeTimers = false) {
  if (fakeTimers) vi.useFakeTimers();
  const api = new MockApi('normal', 0);
  hub.api = api;
  hub.mode = 'mock';
  const base = (await api.runs()).find((r) => r.status === 'running')!;
  const run = signal<Run>(edit(base));
  const sysSpy = vi.spyOn(api, 'system');
  view = render(() => <MachineFoot run={run.get()} />, target);
  flush();
  return { base, run, sysSpy };
}

const foot = () =>
  vi.waitFor(() => {
    flush();
    const el = target.querySelector('.foot');
    if (!el) throw new Error('still waiting for the foot');
    return el;
  });

describe('MachineFoot', () => {
  it('shows GPU load for the run adapter, omits GPU on CPU or unknown adapters, and skips polling for cloud runs', async () => {
    await mountFoot((r) => ({ ...r, config: { ...r.config, device: 'gpu:0' } }));
    const el = await foot();
    expect(el.querySelectorAll('.meter').length).toBe(3);
    expect(el.querySelector('.meter .m-label')?.textContent).toMatch(/^GPU · /);
    expect(el.querySelector('.meter .m-bar')).not.toBeNull();
  });

  it('shows no GPU for a run that auto resolved to the CPU', async () => {
    await mountFoot((r) => ({ ...r, device: 'cpu', config: { ...r.config, device: 'auto' } }));
    const el = await foot();
    expect(el.querySelectorAll('.meter').length).toBe(2);
    expect(el.querySelector('.meter .m-label')?.textContent).toMatch(/^CPU · \d+ threads$/);
  });

  it('shows no other adapter load when the run GPU cannot be matched', async () => {
    await mountFoot((r) => ({ ...r, device: 'Some Other GPU (vulkan)', config: { ...r.config, device: 'gpu:99' } }));
    const el = await foot();
    expect(el.querySelectorAll('.meter').length).toBe(2);
    expect(el.textContent).not.toMatch(/GPU/);
  });

  it('has no foot for a cloud run and does not poll /api/system (issue #309)', async () => {
    const { sysSpy } = await mountFoot((r) => ({ ...r, cloud: { provider: 'runpod' } as unknown as Run['cloud'] }), true);
    await vi.advanceTimersByTimeAsync(6500);
    flush();
    expect(target.querySelector('.foot')).toBeNull();
    expect(sysSpy).not.toHaveBeenCalled();
  });

  it('stops polling /api/system when the active run switches from local to cloud', async () => {
    const { base, run, sysSpy } = await mountFoot((r) => r, true);
    await vi.advanceTimersByTimeAsync(2100);
    flush();
    expect(target.querySelector('.foot')).not.toBeNull();
    const callsBeforeSwitch = sysSpy.mock.calls.length;
    expect(callsBeforeSwitch).toBeGreaterThanOrEqual(2);

    run.set({ ...base, cloud: { provider: 'runpod' } as unknown as Run['cloud'] });
    flush();
    expect(target.querySelector('.foot')).toBeNull();
    await vi.advanceTimersByTimeAsync(6500);
    flush();
    expect(sysSpy.mock.calls.length).toBe(callsBeforeSwitch);
  });
});
