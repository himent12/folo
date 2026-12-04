// In-browser `FoloWorld` bridge over `folo-wasm` (WebGPU or WASM SIMD128 CPU) matching `docs/WASM.md`.
import { signal } from 'fw';
import { ApiError } from '$lib/api/client';
import type { WorldAction, WorldActionSpace, WorldOdeSolver } from '$lib/api/worldTypes';
import { hasWebGpu, NO_WASM, probeWasm, type Backend, type Phase } from './browser';

export type WorldPrecisionChoice = 'auto' | 'f32' | 'f16';
export type WorldPrecision = 'f32' | 'f16';

export interface WorldLoadOptions {
  backend?: 'auto' | Backend;
  precision?: WorldPrecisionChoice;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  seed?: number;
}

export interface WorldStepOptions {
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  cfgScale?: number;
}

export interface WorldStepJsResult {
  step: number;
  width: number;
  height: number;
  rgba: Uint8Array;
  reward: number | null;
  done: boolean | null;
  latencyMs: number;
  realRgba: Uint8Array | null;
  realReward: number | null;
  realDone: boolean | null;
}

export interface WorldInfo {
  arch: string;
  width: number;
  height: number;
  contextFrames: number;
  defaultSolver: WorldOdeSolver;
  defaultDenoiseSteps: number;
  actionSpace: WorldActionSpace;
  predictReward: boolean;
  predictDone: boolean;
  params: number;
  backend: Backend;
  precision: WorldPrecision;
  device: string;
  adapter: string | null;
  fallback: string | null;
  precisionFallback: string | null;
  simd128: boolean;
  threads: number;
  shadowEnv: string | null;
}

export interface FoloWorldHandle {
  backend(): Backend;
  info(): WorldInfo;
  resetEnv(envId: string, seed?: number): Uint8Array;
  resetRgba(
    rgba: Uint8Array | Uint8ClampedArray | (Uint8Array | Uint8ClampedArray)[],
    width: number,
    height: number,
    seed?: number,
  ): void;
  step(action: WorldAction, options?: WorldStepOptions): Promise<WorldStepJsResult>;
  fork(): number;
  restore(handle: number): void;
  dropSnapshot(handle: number): void;
  setSampleConfig(options: WorldStepOptions): void;
  free(): void;
}

export interface WorldWasmModule {
  default(): Promise<unknown>;
  FoloWorld?: {
    load(bytes: Uint8Array | ArrayBuffer, options?: WorldLoadOptions): Promise<FoloWorldHandle>;
  };
}

export interface BrowserRolloutBranch {
  index: number;
  frames: { width: number; height: number; rgba: Uint8Array }[];
  rewards: (number | null)[];
  dones: (boolean | null)[];
}

const BUILD_WASM_HINT = 'scripts/build-wasm.sh (or scripts\\build-wasm.ps1)';
export const NO_WORLD_WASM = 'This browser runtime build does not include FoloWorld.';

let wasmMod: Promise<WorldWasmModule> | null = null;
let cachedHasWorld: boolean | null = null;

async function loadWorldWasm(): Promise<WorldWasmModule> {
  if (!wasmMod) {
    const p = (async () => {
      let m: WorldWasmModule;
      try {
        m = (await import(/* @vite-ignore */ `${import.meta.env.BASE_URL}folo-wasm/folo_wasm.js`)) as WorldWasmModule;
      } catch {
        throw new ApiError(0, 'wasm_not_built', NO_WASM, `Run ${BUILD_WASM_HINT} before building or serving Studio.`);
      }
      await m.default();
      cachedHasWorld = typeof m.FoloWorld?.load === 'function';
      return m;
    })();
    wasmMod = p;
    p.catch(() => { if (wasmMod === p) wasmMod = null; });
  }
  return wasmMod;
}

/** Checks whether `folo-wasm` is present and exports `FoloWorld`. Safe when `public/folo-wasm/` is absent. */
export async function hasBrowserWorld(loader: () => Promise<WorldWasmModule> = loadWorldWasm): Promise<boolean> {
  if (cachedHasWorld !== null && loader === loadWorldWasm) return cachedHasWorld;
  if (loader === loadWorldWasm) {
    const present = await probeWasm();
    if (present === false) return false;
  }
  try {
    const m = await loader();
    const ok = typeof m.FoloWorld?.load === 'function';
    if (loader === loadWorldWasm) cachedHasWorld = ok;
    return ok;
  } catch {
    return false;
  }
}

export function resetBrowserWorldCache(): void {
  wasmMod = null;
  cachedHasWorld = null;
}

export { hasWebGpu };

export interface LoadWorldRequest {
  modelId: string;
  download: () => Promise<ArrayBuffer>;
  backend: Backend;
  precision?: WorldPrecisionChoice;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  seed?: number;
}

/** Manages one active in-browser `FoloWorld` instance, lifecycle phase, stepping, and O(1) fork/restore rollouts. */
export class BrowserWorldEngine {
  #phase = signal<Phase>('idle');
  #info = signal<WorldInfo | null>(null);
  #handle: FoloWorldHandle | null = null;
  #key: string | null = null;
  #loadSeq = 0;

  constructor(private readonly loadModule: () => Promise<WorldWasmModule> = loadWorldWasm) {}

  get phase(): Phase { return this.#phase.get(); }
  get info(): WorldInfo | null { return this.#info.get(); }
  get active(): FoloWorldHandle | null { return this.#handle; }

  async load(req: LoadWorldRequest): Promise<FoloWorldHandle> {
    const precision = req.precision ?? 'auto';
    const key = `${req.modelId}|${req.backend}|${precision}`;
    if (this.#handle && this.#key === key) {
      if (req.solver || req.denoiseSteps !== undefined) {
        this.#handle.setSampleConfig({ solver: req.solver, denoiseSteps: req.denoiseSteps });
        this.#info.set(this.#handle.info());
      }
      this.#phase.set('ready');
      return this.#handle;
    }
    const seq = ++this.#loadSeq;
    this.#phase.set('runtime');
    const mod = await this.loadModule();
    if (seq !== this.#loadSeq) throw new DOMException('Superseded', 'AbortError');
    if (typeof mod.FoloWorld?.load !== 'function') {
      this.#phase.set('idle');
      throw new ApiError(501, 'world_wasm_unsupported', NO_WORLD_WASM, `Rebuild folo-wasm with ${BUILD_WASM_HINT}.`);
    }
    this.#phase.set('weights');
    const buf = await req.download();
    if (seq !== this.#loadSeq) throw new DOMException('Superseded', 'AbortError');
    this.#phase.set('compile');
    const world = await mod.FoloWorld.load(new Uint8Array(buf), {
      backend: req.backend,
      precision,
      solver: req.solver,
      denoiseSteps: req.denoiseSteps,
      seed: req.seed ?? 0,
    });
    if (seq !== this.#loadSeq) {
      world.free();
      throw new DOMException('Superseded', 'AbortError');
    }
    this.#freeCurrent();
    this.#handle = world;
    this.#key = key;
    this.#info.set(world.info());
    this.#phase.set('ready');
    return world;
  }

  resetEnv(envId: string, seed = 0): Uint8Array {
    if (!this.#handle) throw new Error('No browser world model loaded.');
    const rgba = this.#handle.resetEnv(envId, seed);
    this.#info.set(this.#handle.info());
    return rgba;
  }

  resetRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number, seed = 0): void {
    if (!this.#handle) throw new Error('No browser world model loaded.');
    this.#handle.resetRgba(rgba, width, height, seed);
    this.#info.set(this.#handle.info());
  }

  async step(action: WorldAction, options?: WorldStepOptions): Promise<WorldStepJsResult> {
    if (!this.#handle) throw new Error('No browser world model loaded.');
    return this.#handle.step(action, options);
  }

  setSampleConfig(options: WorldStepOptions): void {
    if (!this.#handle) return;
    this.#handle.setSampleConfig(options);
    this.#info.set(this.#handle.info());
  }

  fork(): number {
    if (!this.#handle) throw new Error('No browser world model loaded.');
    return this.#handle.fork();
  }

  restore(handle: number): void {
    if (!this.#handle) throw new Error('No browser world model loaded.');
    this.#handle.restore(handle);
  }

  dropSnapshot(handle: number): void {
    this.#handle?.dropSnapshot(handle);
  }

  /** Runs counterfactual branches using O(1) `fork()`/`restore()` without mutating the live session state. */
  async rollout(branches: WorldAction[][], options?: WorldStepOptions): Promise<{ branches: BrowserRolloutBranch[]; latencyMs: number }> {
    if (!this.#handle) throw new Error('No browser world model loaded.');
    const snap = this.#handle.fork();
    const t0 = performance.now();
    const out: BrowserRolloutBranch[] = [];
    try {
      for (let i = 0; i < branches.length; i++) {
        this.#handle.restore(snap);
        const frames: { width: number; height: number; rgba: Uint8Array }[] = [];
        const rewards: (number | null)[] = [];
        const dones: (boolean | null)[] = [];
        for (const action of branches[i]!) {
          const res = await this.#handle.step(action, options);
          frames.push({ width: res.width, height: res.height, rgba: res.rgba });
          rewards.push(res.reward);
          dones.push(res.done);
        }
        out.push({ index: i, frames, rewards, dones });
      }
      this.#handle.restore(snap);
    } finally {
      this.#handle.dropSnapshot(snap);
    }
    return { branches: out, latencyMs: performance.now() - t0 };
  }

  #freeCurrent(): void {
    if (this.#handle) {
      try { this.#handle.free(); } catch { /* ignore */ }
      this.#handle = null;
      this.#key = null;
    }
  }

  dispose(): void {
    this.#loadSeq++;
    this.#freeCurrent();
    this.#info.set(null);
    this.#phase.set('idle');
  }
}
