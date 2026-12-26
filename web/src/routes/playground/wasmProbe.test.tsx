// @vitest-environment happy-dom
// Playground same-origin folo-wasm detection (#309): zero redundant HEAD /folo-wasm/* probes when settled via health/system.
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/inference/browser', async (importOriginal) => ({ ...(await importOriginal<typeof import('$lib/inference/browser')>()), servedBy: () => true }));

import { hub } from '$lib/api/index';
import Playground from '../Playground';
import { cleanupPlayground, makeDeferred, makeLiveApi, mountPlaygroundView, until } from './testHelpers';

const pg = () => <Playground />;
const saved = { api: hub.api, mode: hub.mode, features: hub.features };

afterEach(() => { cleanupPlayground(); hub.api = saved.api; hub.mode = saved.mode; hub.features = saved.features; });

describe('Playground same-origin wasm feature detection (#309)', () => {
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
