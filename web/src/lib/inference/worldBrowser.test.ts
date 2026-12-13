import { describe, expect, it, vi } from 'vitest';
import { BrowserWorldEngine, hasBrowserWorld, WorldBrowserEngine, type FoloWorldHandle, type WorldInfo, type WorldWasmModule } from './worldBrowser';

const deferred = <T>() => { let resolve!: (v: T) => void, reject!: (e: unknown) => void; return { promise: new Promise<T>((res, rej) => { resolve = res; reject = rej; }), resolve, reject }; };
const makeInfo = (arch = 'folo-world-n', overrides: Partial<WorldInfo> = {}): WorldInfo => ({
  arch, width: 4, height: 4, contextFrames: 4, latentSpace: false, memoryChannels: 0, defaultSolver: 'euler', defaultDenoiseSteps: 2,
  actionSpace: { kind: 'discrete', names: ['noop', 'up', 'down'] }, predictReward: true, predictDone: false, params: 1_000_000,
  backend: 'cpu', precision: 'f32', device: 'cpu', adapter: null, fallback: null, precisionFallback: null, simd128: true, threads: 1, shadowEnv: 'arena', ...overrides,
});

function makeHandle(
  label: string, calls: string[],
  stepImpl?: (action: number | number[], curStep: number) => Promise<{ step: number; width: number; height: number; rgba: Uint8Array; reward: number | null; done: boolean | null; latencyMs: number; realRgba: Uint8Array | null; realReward: number | null; realDone: boolean | null }>,
  infoOverrides: Partial<WorldInfo> = {},
): FoloWorldHandle {
  let step = 0, nextSnap = 1; const snaps = new Map<number, number>(), info = makeInfo(label, infoOverrides);
  return {
    backend: () => 'cpu', info: () => info,
    resetEnv: (envId, seed) => (calls.push(`${label}:resetEnv:${envId}:${seed}`), step = 0, new Uint8Array(64)),
    resetRgba: () => { calls.push(`${label}:resetRgba`); step = 0; },
    step: async (action) => {
      step++; calls.push(`${label}:step:${JSON.stringify(action)}:${step}`);
      return stepImpl ? stepImpl(action, step) : { step, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.5, done: false, latencyMs: 5, realRgba: new Uint8Array(64), realReward: 0.5, realDone: false };
    },
    fork: () => { const id = nextSnap++; snaps.set(id, step); calls.push(`${label}:fork:${id}@${step}`); return id; },
    restore: (id) => { step = snaps.get(id) ?? 0; calls.push(`${label}:restore:${id}@${step}`); },
    dropSnapshot: (id) => { snaps.delete(id); calls.push(`${label}:drop:${id}`); },
    setSampleConfig: (o) => { calls.push(`${label}:cfg:${o.solver}:${o.denoiseSteps}`); },
    free: () => { calls.push(`${label}:free`); },
  };
}

describe('BrowserWorldEngine lifecycle, rollout safety, and latent VAE loading', () => {
  it('invalidates superseded downloads on cache hit, resets on error, and frees previous handle on failed switch', async () => {
    const calls: string[] = [], hA = makeHandle('A', calls), hB = makeHandle('B', calls);
    let n = 0; const mod: WorldWasmModule = { default: vi.fn(async () => {}), FoloWorld: { load: vi.fn(async () => (++n === 1 ? hA : hB)) } };
    const engine = new BrowserWorldEngine(async () => mod);
    await engine.load({ modelId: 'model_a', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    const dlB = deferred<ArrayBuffer>(); let sigB: AbortSignal | undefined;
    const loadB = engine.load({ modelId: 'model_b', download: (s) => ((sigB = s), dlB.promise), backend: 'cpu' });
    await Promise.resolve(); await Promise.resolve();
    expect([engine.phase, sigB?.aborted]).toEqual(['weights', false]);
    expect(await engine.load({ modelId: 'model_a', download: async () => new ArrayBuffer(8), backend: 'cpu', solver: 'heun', denoiseSteps: 4 })).toBe(hA);
    expect([sigB?.aborted, engine.phase]).toEqual([true, 'ready']);
    dlB.resolve(new ArrayBuffer(8)); await expect(loadB).rejects.toMatchObject({ name: 'AbortError' });
    expect([engine.active === hA, calls.includes('A:free')]).toEqual([true, false]);

    await expect(engine.load({ modelId: 'wm_bad', download: async () => { throw new Error('404'); }, backend: 'cpu' })).rejects.toThrow('404');
    expect([engine.phase, engine.active, engine.info, calls.includes('A:free')]).toEqual(['idle', null, null, true]);
    await expect(engine.step(0)).rejects.toThrow('No browser world model loaded.');
  });

  it('defers handle.free() during active rollout and restores/drops snapshots on rollout errors', async () => {
    const calls: string[] = [], gate = deferred<void>();
    expect([
      await hasBrowserWorld(async () => ({ default: vi.fn(async () => {}), FoloWorld: { load: vi.fn() } })),
      await hasBrowserWorld(async () => ({ default: vi.fn(async () => {}) } as unknown as WorldWasmModule)),
    ]).toEqual([true, false]);

    const okCalls: string[] = [], hOk = makeHandle('OK', okCalls);
    const eOk = new BrowserWorldEngine(async () => ({ default: vi.fn(async () => {}), FoloWorld: { load: vi.fn(async () => hOk) } }));
    await eOk.load({ modelId: 'wm_ok', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    expect(eOk.resetEnv('arena', 7)).toHaveLength(64);
    await eOk.step(1); await eOk.step(2);
    const res = await eOk.rollout([[1, 1], [2, 2]]);
    expect([res.branches.length, res.branches.map((b) => b.frames.length)]).toEqual([2, [2, 2]]);
    expect((await eOk.step(0)).step).toBe(3);
    expect([okCalls.includes('OK:resetEnv:arena:7'), okCalls.includes('OK:restore:1@2'), okCalls.includes('OK:drop:1')]).toEqual([true, true, true]);

    const hR = makeHandle('R', calls, async (_a, s) => (await gate.promise, { step: s, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.25, done: false, latencyMs: 4, realRgba: null, realReward: null, realDone: null }));
    const e1 = new BrowserWorldEngine(async () => ({ default: vi.fn(async () => {}), FoloWorld: { load: vi.fn(async () => hR) } }));
    await e1.load({ modelId: 'wm_r', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    const rp = e1.rollout([[1, 1]]);
    await expect(e1.step(2)).rejects.toThrow(/already in progress/i);
    e1.dispose(); expect([e1.active, calls.includes('R:free')]).toEqual([null, false]);
    gate.resolve(); await expect(rp).rejects.toMatchObject({ name: 'AbortError' });
    const dropIdx = calls.indexOf('R:drop:1'), freeIdx = calls.indexOf('R:free');
    expect([dropIdx >= 0, freeIdx >= 0, dropIdx < freeIdx]).toEqual([true, true, true]);

    const c2: string[] = []; let count = 0;
    const hE = makeHandle('E', c2, async (_a, s) => { if (++count === 2) throw new Error('step failed'); return { step: s, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.1, done: false, latencyMs: 3, realRgba: null, realReward: null, realDone: null }; });
    const e2 = new BrowserWorldEngine(async () => ({ default: vi.fn(async () => {}), FoloWorld: { load: vi.fn(async () => hE) } }));
    await e2.load({ modelId: 'wm_e', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    await e2.step(1); await expect(e2.rollout([[2, 2]])).rejects.toThrow('step failed');
    expect([c2.includes('E:fork:1@1'), c2.filter((x) => x === 'E:restore:1@1').length, c2.includes('E:drop:1'), c2.includes('E:free')]).toEqual([true, 2, true, false]);
  });

  it('loads latent models via loadWithVae with cache invalidation and falls back to options.vaeBytes', async () => {
    const calls: string[] = [], latent = makeHandle('latent', calls, undefined, { width: 128, height: 72, latentSpace: true, memoryChannels: 32 });
    const loadSpy = vi.fn(async () => makeHandle('pixel', calls)), vaeSpy = vi.fn(async () => latent);
    const e = new WorldBrowserEngine(async () => ({ default: vi.fn(async () => {}), FoloWorld: { load: loadSpy, loadWithVae: vaeSpy } }));
    const vae = new Uint8Array([9, 8, 7, 6]);
    await e.load({ modelId: 'wm_1', vaeId: 'vae_f8', download: async () => new Uint8Array([1, 2]), downloadVae: async () => vae, backend: 'webgpu', solver: 'midpoint', denoiseSteps: 4 });
    expect([vaeSpy.mock.calls.length, e.width, e.height, e.latentSpace, e.memoryChannels]).toEqual([1, 128, 72, true, 32]);
    await e.load({ modelId: 'wm_1', vaeId: 'vae_f8', download: async () => new Uint8Array([1, 2]), downloadVae: async () => vae, backend: 'webgpu', solver: 'heun', denoiseSteps: 2 });
    expect([vaeSpy.mock.calls.length, calls.includes('latent:cfg:heun:2')]).toEqual([1, true]);
    await e.load({ modelId: 'wm_1', vaeId: 'vae_v2', download: async () => new Uint8Array([1, 2]), vaeBytes: new Uint8Array([5]), backend: 'webgpu' });
    await e.load({ modelId: 'wm_1', vaeId: 'vae_v2', download: async () => new Uint8Array([1, 2]), backend: 'webgpu' });
    expect([vaeSpy.mock.calls.length, loadSpy.mock.calls.length]).toEqual([2, 1]);

    const fbSpy = vi.fn(async () => makeHandle('fb', [], undefined, { width: 256, height: 144, latentSpace: true, memoryChannels: 16 }));
    const e2 = new WorldBrowserEngine(async () => ({ default: vi.fn(async () => {}), FoloWorld: { load: fbSpy } }));
    await e2.load({ modelId: 'wm_fb', download: async () => new Uint8Array([1]), vaeBytes: vae, backend: 'cpu' });
    expect([(fbSpy.mock.calls[0] as unknown as [Uint8Array, { vaeBytes?: Uint8Array }])[1].vaeBytes, e2.width, e2.height, e2.memoryChannels]).toEqual([vae, 256, 144, 16]);
  });
});
