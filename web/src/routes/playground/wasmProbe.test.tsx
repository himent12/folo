// @vitest-environment happy-dom
// Playground same-origin folo-wasm detection (#309): zero redundant HEAD /folo-wasm/* probes when settled via health/system.
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/inference/browser', async (importOriginal) => ({ ...(await importOriginal<typeof import('$lib/inference/browser')>()), servedBy: () => true }));

import { hub } from '$lib/api/index';
import { probeWasm } from '$lib/inference/browser';
import Playground from '../Playground';
import { openRoute, resetSubcase, teardownRoute } from '../routeTestHarness.testing';
import { cleanupPlayground, makeDeferred, makeLiveApi, mountPlaygroundView, until } from './testHelpers';

const pg = () => <Playground />;
const saved = { api: hub.api, mode: hub.mode, features: hub.features };

afterEach(() => { cleanupPlayground(); hub.api = saved.api; hub.mode = saved.mode; hub.features = saved.features; });

describe('Playground same-origin wasm feature detection (#309)', () => {
  it.each(['/world', '/datasets/label/video'])('scopes the optional probe to %s and releases it at teardown', async (path) => {
    const original = globalThis.fetch;
    openRoute(path, () => <div />);
    expect(globalThis.fetch).not.toBe(original);
    expect(await probeWasm()).toBeNull();
    teardownRoute();
    expect(globalThis.fetch).toBe(original);
    openRoute('/datasets', () => <div />);
    expect(globalThis.fetch).toBe(original);
  });

  it('releases the harness fallback when replacing a covered route with an unrelated route', () => {
    const original = globalThis.fetch;
    openRoute('/world', () => <div />);
    expect(globalThis.fetch).not.toBe(original);
    openRoute('/datasets', () => <div />);
    expect(globalThis.fetch).toBe(original);
    const custom: typeof fetch = async () => new Response(null, { status: 404 });
    openRoute('/world', () => <div />);
    vi.stubGlobal('fetch', custom);
    openRoute('/datasets', () => <div />);
    expect(globalThis.fetch).toBe(custom);
  });

  it.each([
    ['teardownRoute', teardownRoute],
    ['resetSubcase', resetSubcase],
  ])('clears a cached definitive wasm probe result during %s', async (_name, cleanup) => {
    vi.stubGlobal('fetch', async () => new Response(null, { status: 404 }));
    openRoute('/world', () => <div />);
    expect(await probeWasm()).toBe(false);
    cleanup();
    openRoute('/world', () => <div />);
    expect(await probeWasm()).toBeNull();
  });

  it('keeps optional checks offline and restores fetch after a later test stub', async () => {
    const original = globalThis.fetch;
    mountPlaygroundView(pg);
    expect(await probeWasm()).toBeNull();
    expect(await (await fetch('data:text/plain,available')).text()).toBe('available');
    vi.stubGlobal('fetch', async () => new Response(null, { status: 404 }));
    cleanupPlayground();
    expect(globalThis.fetch).toBe(original);
  });

  it('preserves a plain fetch installed before mounting the route', async () => {
    const forwarded: string[] = [];
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      forwarded.push(`${init?.method ?? 'GET'} ${url}`);
      return new Response(null, { status: 404 });
    });
    mountPlaygroundView(pg);
    expect(await probeWasm()).toBe(false);
    expect(forwarded).toEqual(['HEAD /folo-wasm/folo_wasm.js', 'HEAD /folo-wasm/folo_wasm_bg.wasm']);
  });

  it('skips HEAD /folo-wasm/* probes when same-origin hub.features already settles web_wasm', async () => {
    const { target } = mountPlaygroundView(pg, { api: makeLiveApi(['run_cli']), mode: 'live', features: ['run_cli'], path: '#/playground?model=m_shapes_s' });
    await until(() => target.querySelector('.model-pick'), 'model picker');
    await until(() => !target.querySelector('.runon'), 'Run on hidden');
    expect(fetch).not.toHaveBeenCalled();
  });

  it('waits for /api/system before probing on a same-origin server whose /api/health lacked features', async () => {
    const api = makeLiveApi(), fetchSpy = vi.mocked(fetch);
    const realSys = await api.system(), sysGate = makeDeferred<typeof realSys>();
    api.system = () => sysGate.promise;

    const { target } = mountPlaygroundView(pg, { api, mode: 'live', features: null, path: '#/playground?model=m_shapes_s' });
    await until(() => target.querySelector('.model-pick'), 'model picker');
    expect(fetchSpy).not.toHaveBeenCalled();

    sysGate.resolve({ ...realSys, features: ['queue_control'] });
    await until(() => fetchSpy.mock.calls.length >= 2, 'fallback wasm HEAD probes');
    expect(fetchSpy).toHaveBeenCalledWith(expect.stringContaining('folo-wasm/folo_wasm.js'), { method: 'HEAD' });
    expect(fetchSpy).toHaveBeenCalledWith(expect.stringContaining('folo-wasm/folo_wasm_bg.wasm'), { method: 'HEAD' });
  });
});
