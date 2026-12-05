// Unit tests for BrowserWorldEngine: cache-hit load invalidation, AbortSignal cancellation, error phase reset, and deferred free during rollout/step.
import { describe, expect, it, vi } from 'vitest';
import { BrowserWorldEngine, WorldBrowserEngine, type FoloWorldHandle, type WorldInfo, type WorldWasmModule } from './worldBrowser';

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function makeInfo(arch = 'folo-world-n', overrides: Partial<WorldInfo> = {}): WorldInfo {
  return {
    arch, width: 4, height: 4, contextFrames: 4, latentSpace: false, memoryChannels: 0,
    defaultSolver: 'euler', defaultDenoiseSteps: 2,
    actionSpace: { kind: 'discrete', names: ['noop', 'up', 'down'] }, predictReward: true, predictDone: false,
    params: 1_000_000, backend: 'cpu', precision: 'f32', device: 'cpu', adapter: null, fallback: null,
    precisionFallback: null, simd128: true, threads: 1, shadowEnv: 'arena',
    ...overrides,
  };
}

function makeHandle(
  label: string,
  calls: string[],
  stepImpl?: (action: number | number[], curStep: number) => Promise<{ step: number; width: number; height: number; rgba: Uint8Array; reward: number | null; done: boolean | null; latencyMs: number; realRgba: Uint8Array | null; realReward: number | null; realDone: boolean | null }>,
  infoOverrides: Partial<WorldInfo> = {},
): FoloWorldHandle {
  let step = 0;
  const snaps = new Map<number, number>();
  let nextSnap = 1;
  const info = makeInfo(label, infoOverrides);
  return {
    backend: () => 'cpu',
    info: () => info,
    resetEnv: (envId, seed) => { calls.push(`${label}:resetEnv:${envId}:${seed}`); step = 0; return new Uint8Array(64); },
    resetRgba: () => { calls.push(`${label}:resetRgba`); step = 0; },
    step: async (action) => {
      step++;
      calls.push(`${label}:step:${JSON.stringify(action)}:${step}`);
      if (stepImpl) return stepImpl(action, step);
      return {
        step, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.5, done: false, latencyMs: 5,
        realRgba: new Uint8Array(64), realReward: 0.5, realDone: false,
      };
    },
    fork: () => { const id = nextSnap++; snaps.set(id, step); calls.push(`${label}:fork:${id}@${step}`); return id; },
    restore: (id) => { step = snaps.get(id) ?? 0; calls.push(`${label}:restore:${id}@${step}`); },
    dropSnapshot: (id) => { snaps.delete(id); calls.push(`${label}:drop:${id}`); },
    setSampleConfig: (o) => { calls.push(`${label}:cfg:${o.solver}:${o.denoiseSteps}`); },
    free: () => { calls.push(`${label}:free`); },
  };
}

describe('BrowserWorldEngine lifecycle and concurrency', () => {
  it('invalidates in-flight load B and aborts its download when switching A -> B -> A (cache hit)', async () => {
    const calls: string[] = [];
    const handleA = makeHandle('A', calls);
    const handleB = makeHandle('B', calls);
    let loadCount = 0;
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: {
        load: vi.fn(async () => (++loadCount === 1 ? handleA : handleB)),
      },
    };
    const engine = new BrowserWorldEngine(async () => mod);

    // Load A first
    await engine.load({ modelId: 'model_a', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    expect(engine.active).toBe(handleA);
    expect(engine.phase).toBe('ready');

    // Start loading B (slow download)
    const dlB = deferred<ArrayBuffer>();
    let signalB: AbortSignal | undefined;
    const loadB = engine.load({
      modelId: 'model_b',
      download: (sig) => { signalB = sig; return dlB.promise; },
      backend: 'cpu',
    });
    await Promise.resolve();
    await Promise.resolve();
    expect(engine.phase).toBe('weights');
    expect(signalB?.aborted).toBe(false);

    // Switch back to A before B finishes — cache hit MUST invalidate load B and abort its download signal
    const gotA = await engine.load({ modelId: 'model_a', download: async () => new ArrayBuffer(8), backend: 'cpu', solver: 'heun', denoiseSteps: 4 });
    expect(gotA).toBe(handleA);
    expect(signalB?.aborted).toBe(true);
    expect(engine.phase).toBe('ready');

    // Even if B's download later resolves anyway, load B must reject as Superseded and NOT clobber A
    dlB.resolve(new ArrayBuffer(8));
    await expect(loadB).rejects.toMatchObject({ name: 'AbortError' });
    expect(engine.active).toBe(handleA);
    expect(engine.phase).toBe('ready');
    expect(calls).not.toContain('A:free');
  });

  it('resets phase to idle when load fails during download or compile', async () => {
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: vi.fn(async () => makeHandle('X', [])) },
    };
    const engine = new BrowserWorldEngine(async () => mod);

    await expect(engine.load({
      modelId: 'bad_model',
      download: async () => { throw new Error('network boom'); },
      backend: 'cpu',
    })).rejects.toThrow('network boom');

    expect(engine.phase).toBe('idle');
    expect(engine.active).toBeNull();
  });

  it('defers handle.free() when dispose() is called during an active rollout and frees once step settles', async () => {
    const calls: string[] = [];
    const gate = deferred<void>();
    const handle = makeHandle('R', calls, async (_act, curStep) => {
      await gate.promise;
      return {
        step: curStep, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.25, done: false, latencyMs: 4,
        realRgba: null, realReward: null, realDone: null,
      };
    });
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: vi.fn(async () => handle) },
    };
    const engine = new BrowserWorldEngine(async () => mod);
    await engine.load({ modelId: 'wm_r', download: async () => new ArrayBuffer(8), backend: 'cpu' });

    const rolloutPromise = engine.rollout([[1, 1]]);
    // Concurrent step while rollout is active must be rejected
    await expect(engine.step(2)).rejects.toThrow(/already in progress/i);

    // Disposing while step is awaiting MUST NOT free the WASM handle yet
    engine.dispose();
    expect(engine.active).toBeNull();
    expect(calls).not.toContain('R:free');

    // Once the awaited WASM step settles, rollout aborts and frees handle cleanly
    gate.resolve();
    await expect(rolloutPromise).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toContain('R:drop:1');
    expect(calls).toContain('R:free');
    expect(calls.indexOf('R:drop:1')).toBeLessThan(calls.indexOf('R:free'));
  });

  it('always restores and drops the snapshot in finally when a rollout step throws while handle is live', async () => {
    const calls: string[] = [];
    let count = 0;
    const handle = makeHandle('E', calls, async (_act, curStep) => {
      count++;
      if (count === 2) throw new Error('step failed');
      return {
        step: curStep, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.1, done: false, latencyMs: 3,
        realRgba: null, realReward: null, realDone: null,
      };
    });
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: vi.fn(async () => handle) },
    };
    const engine = new BrowserWorldEngine(async () => mod);
    await engine.load({ modelId: 'wm_e', download: async () => new ArrayBuffer(8), backend: 'cpu' });

    await engine.step(1);
    await expect(engine.rollout([[2, 2]])).rejects.toThrow('step failed');

    // Snapshot 1 forked at step 1 must be restored back to step 1 and dropped even on error
    expect(calls).toContain('E:fork:1@1');
    expect(calls.filter((c) => c === 'E:restore:1@1').length).toBe(2);
    expect(calls).toContain('E:drop:1');
    expect(calls).not.toContain('E:free');
  });

  it('clears the previous model handle when switching to a model whose download fails', async () => {
    const calls: string[] = [];
    const handleA = makeHandle('A', calls);
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: vi.fn(async () => handleA) },
    };
    const engine = new BrowserWorldEngine(async () => mod);
    await engine.load({ modelId: 'wm_a', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    expect(engine.active).toBe(handleA);

    await expect(
      engine.load({ modelId: 'wm_b', download: async () => { throw new Error('404 not found'); }, backend: 'cpu' }),
    ).rejects.toThrow('404 not found');

    expect(engine.active).toBeNull();
    expect(engine.info).toBeNull();
    expect(calls).toContain('A:free');
    await expect(engine.step(0)).rejects.toThrow('No browser world model loaded.');
  });

  it('loads latent models via FoloWorld.loadWithVae and exposes width, height, latentSpace, and memoryChannels', async () => {
    const calls: string[] = [];
    const latentHandle = makeHandle('latent', calls, undefined, {
      width: 128, height: 72, latentSpace: true, memoryChannels: 32,
    });
    const loadSpy = vi.fn(async () => makeHandle('pixel', calls));
    const loadWithVaeSpy = vi.fn(async () => latentHandle);
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: loadSpy, loadWithVae: loadWithVaeSpy },
    };

    const engine = new WorldBrowserEngine(async () => mod);
    expect(engine.width).toBeNull();
    expect(engine.height).toBeNull();
    expect(engine.latentSpace).toBe(false);
    expect(engine.memoryChannels).toBe(0);

    const vaeBytes = new Uint8Array([9, 8, 7, 6]);
    await engine.load({
      modelId: 'wm_latent_1',
      vaeId: 'vae_f8',
      download: async () => new Uint8Array([1, 2, 3, 4]),
      downloadVae: async () => vaeBytes,
      backend: 'webgpu',
      solver: 'midpoint',
      denoiseSteps: 4,
    });

    expect(loadWithVaeSpy).toHaveBeenCalledTimes(1);
    expect(loadSpy).not.toHaveBeenCalled();
    expect(engine.width).toBe(128);
    expect(engine.height).toBe(72);
    expect(engine.latentSpace).toBe(true);
    expect(engine.memoryChannels).toBe(32);

    // Cache hit with identical modelId + vaeId reuses handle without calling loadWithVae again
    await engine.load({
      modelId: 'wm_latent_1',
      vaeId: 'vae_f8',
      download: async () => new Uint8Array([1, 2, 3, 4]),
      downloadVae: async () => vaeBytes,
      backend: 'webgpu',
      solver: 'heun',
      denoiseSteps: 2,
    });
    expect(loadWithVaeSpy).toHaveBeenCalledTimes(1);
    expect(calls).toContain('latent:cfg:heun:2');

    // Switching vaeId invalidates cache and reloads with the new VAE
    await engine.load({
      modelId: 'wm_latent_1',
      vaeId: 'vae_f8_v2',
      download: async () => new Uint8Array([1, 2, 3, 4]),
      vaeBytes: new Uint8Array([5, 5, 5, 5]),
      backend: 'webgpu',
    });
    expect(loadWithVaeSpy).toHaveBeenCalledTimes(2);

    // Dropping downloadVae/vaeBytes with the same modelId + vaeId MUST NOT hit the VAE-loaded cache entry
    await engine.load({
      modelId: 'wm_latent_1',
      vaeId: 'vae_f8_v2',
      download: async () => new Uint8Array([1, 2, 3, 4]),
      backend: 'webgpu',
    });
    expect(loadSpy).toHaveBeenCalledTimes(1);
  });

  it('falls back to FoloWorld.load with options.vaeBytes when loadWithVae is not exported', async () => {
    const calls: string[] = [];
    const latentHandle = makeHandle('fallback', calls, undefined, {
      width: 256, height: 144, latentSpace: true, memoryChannels: 16,
    });
    const loadSpy = vi.fn(async () => latentHandle);
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: loadSpy },
    };

    const engine = new WorldBrowserEngine(async () => mod);
    const vae = new Uint8Array([10, 20, 30]);
    await engine.load({
      modelId: 'wm_latent_fb',
      download: async () => new Uint8Array([1, 2]),
      vaeBytes: vae,
      backend: 'cpu',
    });

    expect(loadSpy).toHaveBeenCalledTimes(1);
    const [, passedOpts] = loadSpy.mock.calls[0] as unknown as [Uint8Array, { vaeBytes?: Uint8Array }];
    expect(passedOpts.vaeBytes).toEqual(vae);
    expect(engine.width).toBe(256);
    expect(engine.height).toBe(144);
    expect(engine.latentSpace).toBe(true);
    expect(engine.memoryChannels).toBe(16);
  });
});
