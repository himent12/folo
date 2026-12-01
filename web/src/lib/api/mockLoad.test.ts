// @vitest-environment happy-dom
// `?mock=1` dynamic chunk loading: retries fetch failures, surfaces eval errors without retrying, and reports `demoSlow`.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PROBE_DELAYS } from './reach';
import { deferred, tick } from './testHelpers.testing';

describe('the mock module that cannot be loaded', () => {
  let loads = 0;
  let fail: boolean | Error | { raw: unknown } = true;
  let gate: Promise<void> | null = null;
  let actual: unknown;

  beforeEach(async () => {
    actual ??= await vi.importActual('./mock');
    vi.useFakeTimers();
    vi.resetModules();
    window.history.replaceState(null, '', '/?mock=1');
    loads = 0;
    fail = true;
    gate = null;
    vi.doMock('./mock', async () => {
      loads++;
      if (gate) await gate;
      if (fail instanceof Error) throw fail;
      if (typeof fail === 'object' && fail !== null && 'raw' in fail) throw fail.raw;
      if (fail) throw new TypeError('Failed to fetch dynamically imported module');
      return actual as object;
    });
  });
  afterEach(() => {
    vi.doUnmock('./mock');
    vi.useRealTimers();
    window.history.replaceState(null, '', '/');
  });

  it('says offline, tries again, and a newer connect cancels the wait of the one it replaces', async () => {
    const { hub } = await import('./index');
    await hub.connect();
    expect([hub.mode, hub.offline, hub.demoError]).toEqual(['connecting', true, null]);
    const one = vi.getTimerCount();
    await hub.connect();
    expect(vi.getTimerCount()).toBe(one);
    fail = false;
    const before = loads;
    await tick(PROBE_DELAYS[0]!);
    expect([loads - before, hub.mode, hub.offline, hub.reason, hub.demoError]).toEqual([1, 'mock', false, 'forced', null]);
  });

  it('stops retrying and surfaces demoError (not Server offline) when the mock chunk throws while evaluating', async () => {
    const boom = new SyntaxError('Unexpected token <');
    fail = boom;
    const { hub } = await import('./index');
    await hub.connect();
    expect([hub.mode, hub.offline, hub.demoSlow]).toEqual(['connecting', false, false]);
    const err = hub.demoError as (Error & { cause?: unknown }) | null;
    expect(err === boom || err?.cause === boom).toBe(true);
    const before = loads;
    expect(vi.getTimerCount()).toBe(0);
    await tick(PROBE_DELAYS[0]! * 3);
    expect(loads).toBe(before);
  });

  it('marks demoSlow when the mock chunk hangs past SLOW_CONNECT, then recovers once it finishes', async () => {
    const d = deferred<void>();
    gate = d.promise;
    fail = false;
    const { hub, SLOW_CONNECT } = await import('./index');
    const connecting = hub.connect();
    expect(hub.demoSlow).toBe(false);
    await tick(SLOW_CONNECT);
    await connecting;
    expect([hub.mode, hub.offline, hub.demoSlow, hub.demoError]).toEqual(['connecting', false, true, null]);
    d.resolve();
    await vi.waitFor(() => expect(hub.mode).toBe('mock'));
    expect([hub.offline, hub.demoSlow, hub.demoError, hub.reason]).toEqual([false, false, null, 'forced']);
  });

  it('surfaces demoSlow when a retry after a failed fetch stalls, and clears it on recovery', async () => {
    const { hub, SLOW_CONNECT } = await import('./index');
    await hub.connect();
    expect([hub.mode, hub.offline, hub.demoSlow]).toEqual(['connecting', true, false]);
    const d = deferred<void>();
    gate = d.promise;
    fail = false;
    await tick(PROBE_DELAYS[0]!);
    await tick(SLOW_CONNECT);
    expect([hub.mode, hub.offline, hub.demoSlow, hub.demoError]).toEqual(['connecting', true, true, null]);
    d.resolve();
    await vi.waitFor(() => expect(hub.mode).toBe('mock'));
    expect([hub.offline, hub.demoSlow, hub.demoError]).toEqual([false, false, null]);
  });

  it('normalizes a null/undefined evaluation rejection so demoError is never swallowed', async () => {
    fail = { raw: null };
    const { hub } = await import('./index');
    await hub.connect();
    expect([hub.mode, hub.offline, hub.demoError !== null, vi.getTimerCount()]).toEqual(['connecting', false, true, 0]);
  });

  it('settles a superseded connect() immediately when loadMock() is hanging', async () => {
    const d = deferred<void>();
    gate = d.promise;
    fail = false;
    const { hub } = await import('./index');
    let firstSettled = false;
    const first = hub.connect().then(() => { firstSettled = true; });
    const second = hub.connect();
    await first;
    expect(firstSettled).toBe(true);
    d.resolve();
    await second;
    await vi.waitFor(() => expect(hub.mode).toBe('mock'));
  });
});
