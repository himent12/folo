// @vitest-environment happy-dom
// Playground same-origin folo-wasm detection (#309): verifies zero redundant HEAD /folo-wasm/* probes when
// same-origin `/api/health` (`hub.features`) or `/api/system` already settles `web_wasm`, and fallback probing for legacy servers.
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/inference/browser', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/inference/browser')>();
  return { ...actual, servedBy: () => true };
});

import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import Playground from '../Playground';
import { cleanupPlayground, makeDeferred, makeLiveApi, mountPlaygroundView, until } from './testHelpers';

const pg = () => <Playground />;
const saved = { api: hub.api, mode: hub.mode, features: hub.features };

afterEach(() => {
  cleanupPlayground();
  hub.api = saved.api;
  hub.mode = saved.mode;
  hub.features = saved.features;
});

describe('Playground same-origin wasm feature detection (#309)', () => {
  it('skips HEAD /folo-wasm/* probes when same-origin hub.features already settles web_wasm', async () => {
    const fetchSpy = vi.fn(async () => new Response(null, { status: 404 }));
    vi.stubGlobal('fetch', fetchSpy);
    const api = makeLiveApi(['run_cli'], false);
    const { target } = mountPlaygroundView(pg, { api, mode: 'live', features: ['run_cli'], path: '#/playground?model=m_shapes_s' });

    await until(() => target.querySelector('.model-pick'), 'model picker');
    await until(() => !target.querySelector('.runon'), 'Run on hidden');
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('waits for /api/system before probing on a same-origin server whose /api/health lacked features', async () => {
    const fetchSpy = vi.fn(async () => new Response(null, { status: 404 }));
    vi.stubGlobal('fetch', fetchSpy);
    const api = new MockApi('normal', 0);
    Object.defineProperty(api, 'mock', { value: false });
    const realSys = await api.system();
    const sysGate = makeDeferred<typeof realSys>();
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
