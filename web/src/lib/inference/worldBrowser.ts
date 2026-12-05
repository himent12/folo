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
  /** Optional paired `world-vae` `.folo` bytes for latent-space models. */
  vaeBytes?: Uint8Array | ArrayBuffer;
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
  latentSpace?: boolean;
  memoryChannels?: number;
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
    loadWithVae?(
      modelBytes: Uint8Array | ArrayBuffer,
      vaeBytes: Uint8Array | ArrayBuffer,
      options?: WorldLoadOptions,
    ): Promise<FoloWorldHandle>;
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
  download: (signal?: AbortSignal) => Promise<ArrayBuffer | Uint8Array>;
  vaeId?: string | null;
  vaeBytes?: Uint8Array | ArrayBuffer | null;
  downloadVae?: (signal?: AbortSignal) => Promise<ArrayBuffer | Uint8Array>;
  backend: Backend;
  precision?: WorldPrecisionChoice;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  seed?: number;
}

function toUint8(data: ArrayBuffer | Uint8Array): Uint8Array {
  return data instanceof Uint8Array ? data : new Uint8Array(data);
}

/** Manages one active in-browser `FoloWorld` instance, lifecycle phase, stepping, and O(1) fork/restore rollouts. */
export class BrowserWorldEngine {
  #phase = signal<Phase>('idle');
  #info = signal<WorldInfo | null>(null);
  #handle: FoloWorldHandle | null = null;
  #key: string | null = null;
  #vaeBytesRef: Uint8Array | ArrayBuffer | null = null;
  #loadSeq = 0;
  #loadCtrl: AbortController | null = null;
  #activeOps = new Set<FoloWorldHandle>();
  #pendingFree = new Set<FoloWorldHandle>();

  constructor(private readonly loadModule: () => Promise<WorldWasmModule> = loadWorldWasm) {}

  get phase(): Phase { return this.#phase.get(); }
  get info(): WorldInfo | null { return this.#info.get(); }
  get active(): FoloWorldHandle | null { return this.#handle; }
  get width(): number | null { return this.#info.get()?.width ?? null; }
  get height(): number | null { return this.#info.get()?.height ?? null; }
  get latentSpace(): boolean { return this.#info.get()?.latentSpace ?? false; }
  get memoryChannels(): number { return this.#info.get()?.memoryChannels ?? 0; }

  #isHandleLive(handle: FoloWorldHandle): boolean {
    return this.#handle === handle && !this.#pendingFree.has(handle);
  }

  #beginOp(handle: FoloWorldHandle): void {
    if (this.#activeOps.has(handle) || this.#pendingFree.has(handle)) {
      throw new Error('Browser world model operation already in progress.');
    }
    this.#activeOps.add(handle);
  }

  #endOp(handle: FoloWorldHandle): void {
    this.#activeOps.delete(handle);
    if (this.#pendingFree.delete(handle)) {
      try { handle.free(); } catch { /* ignore */ }
    }
  }

  #releaseHandle(handle: FoloWorldHandle): void {
    if (this.#activeOps.has(handle)) {
      this.#pendingFree.add(handle);
      return;
    }
    try { handle.free(); } catch { /* ignore */ }
  }

  async load(req: LoadWorldRequest): Promise<FoloWorldHandle> {
    const seq = ++this.#loadSeq;
    this.#loadCtrl?.abort();
    this.#loadCtrl = null;
    const precision = req.precision ?? 'auto';
    const hasVae = Boolean(req.vaeBytes || req.downloadVae);
    const vaeCacheable = !hasVae || Boolean(req.vaeId) || Boolean(req.vaeBytes);
    const key = `${req.modelId}|${hasVae ? 1 : 0}|${req.vaeId ?? ''}|${req.backend}|${precision}`;
    const vaeRef = req.vaeBytes ?? null;
    if (
      this.#handle
      && vaeCacheable
      && this.#key === key
      && this.#vaeBytesRef === vaeRef
      && !this.#activeOps.has(this.#handle)
    ) {
      if (req.solver || req.denoiseSteps !== undefined) {
        this.#handle.setSampleConfig({ solver: req.solver, denoiseSteps: req.denoiseSteps });
        this.#info.set(this.#handle.info());
      }
      this.#phase.set('ready');
      return this.#handle;
    }
    const ctrl = new AbortController();
    this.#loadCtrl = ctrl;
    try {
      this.#phase.set('runtime');
      const mod = await this.loadModule();
      if (seq !== this.#loadSeq) throw new DOMException('Superseded', 'AbortError');
      if (typeof mod.FoloWorld?.load !== 'function') {
        throw new ApiError(501, 'world_wasm_unsupported', NO_WORLD_WASM, `Rebuild folo-wasm with ${BUILD_WASM_HINT}.`);
      }
      this.#phase.set('weights');
      const [buf, vaeBuf] = await Promise.all([
        req.download(ctrl.signal),
        req.vaeBytes ? Promise.resolve(req.vaeBytes) : req.downloadVae ? req.downloadVae(ctrl.signal) : Promise.resolve(null),
      ]);
      if (seq !== this.#loadSeq) throw new DOMException('Superseded', 'AbortError');
      this.#phase.set('compile');
      const loadOpts: WorldLoadOptions = {
        backend: req.backend,
        precision,
        solver: req.solver,
        denoiseSteps: req.denoiseSteps,
        seed: req.seed ?? 0,
      };
      const modelBytes = toUint8(buf);
      const vaeBytes = vaeBuf ? toUint8(vaeBuf) : null;
      const world = vaeBytes
        ? (typeof mod.FoloWorld.loadWithVae === 'function'
          ? await mod.FoloWorld.loadWithVae(modelBytes, vaeBytes, loadOpts)
          : await mod.FoloWorld.load(modelBytes, { ...loadOpts, vaeBytes }))
        : await mod.FoloWorld.load(modelBytes, loadOpts);
      if (seq !== this.#loadSeq) {
        world.free();
        throw new DOMException('Superseded', 'AbortError');
      }
      this.#freeCurrent();
      this.#handle = world;
      this.#key = vaeCacheable ? key : null;
      this.#vaeBytesRef = vaeCacheable ? vaeRef : null;
      this.#info.set(world.info());
      this.#phase.set('ready');
      return world;
    } catch (err) {
      if (seq === this.#loadSeq) {
        this.#freeCurrent();
        this.#info.set(null);
        this.#phase.set('idle');
      }
      throw err;
    } finally {
      if (this.#loadCtrl === ctrl) this.#loadCtrl = null;
    }
  }

  resetEnv(envId: string, seed = 0): Uint8Array {
    const handle = this.#handle;
    if (!handle) throw new Error('No browser world model loaded.');
    if (this.#activeOps.has(handle)) throw new Error('Browser world model operation already in progress.');
    const rgba = handle.resetEnv(envId, seed);
    this.#info.set(handle.info());
    return rgba;
  }

  resetRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number, seed = 0): void {
    const handle = this.#handle;
    if (!handle) throw new Error('No browser world model loaded.');
    if (this.#activeOps.has(handle)) throw new Error('Browser world model operation already in progress.');
    handle.resetRgba(rgba, width, height, seed);
    this.#info.set(handle.info());
  }

  async step(action: WorldAction, options?: WorldStepOptions): Promise<WorldStepJsResult> {
    const handle = this.#handle;
    if (!handle) throw new Error('No browser world model loaded.');
    this.#beginOp(handle);
    try {
      const res = await handle.step(action, options);
      if (!this.#isHandleLive(handle)) throw new DOMException('Disposed', 'AbortError');
      return res;
    } finally {
      this.#endOp(handle);
    }
  }

  setSampleConfig(options: WorldStepOptions): void {
    const handle = this.#handle;
    if (!handle || this.#activeOps.has(handle)) return;
    handle.setSampleConfig(options);
    this.#info.set(handle.info());
  }

  fork(): number {
    const handle = this.#handle;
    if (!handle) throw new Error('No browser world model loaded.');
    if (this.#activeOps.has(handle)) throw new Error('Browser world model operation already in progress.');
    return handle.fork();
  }

  restore(snap: number): void {
    const handle = this.#handle;
    if (!handle) throw new Error('No browser world model loaded.');
    if (this.#activeOps.has(handle)) throw new Error('Browser world model operation already in progress.');
    handle.restore(snap);
  }

  dropSnapshot(snap: number): void {
    this.#handle?.dropSnapshot(snap);
  }

  /** Runs counterfactual branches using O(1) `fork()`/`restore()` without mutating the live session state. */
  async rollout(branches: WorldAction[][], options?: WorldStepOptions): Promise<{ branches: BrowserRolloutBranch[]; latencyMs: number }> {
    const handle = this.#handle;
    if (!handle) throw new Error('No browser world model loaded.');
    this.#beginOp(handle);
    let snap: number | null = null;
    const t0 = performance.now();
    const out: BrowserRolloutBranch[] = [];
    try {
      snap = handle.fork();
      for (let i = 0; i < branches.length; i++) {
        if (!this.#isHandleLive(handle)) throw new DOMException('Disposed', 'AbortError');
        handle.restore(snap);
        const frames: { width: number; height: number; rgba: Uint8Array }[] = [];
        const rewards: (number | null)[] = [];
        const dones: (boolean | null)[] = [];
        for (const action of branches[i]!) {
          if (!this.#isHandleLive(handle)) throw new DOMException('Disposed', 'AbortError');
          const res = await handle.step(action, options);
          if (!this.#isHandleLive(handle)) throw new DOMException('Disposed', 'AbortError');
          frames.push({ width: res.width, height: res.height, rgba: res.rgba });
          rewards.push(res.reward);
          dones.push(res.done);
        }
        out.push({ index: i, frames, rewards, dones });
      }
      return { branches: out, latencyMs: performance.now() - t0 };
    } finally {
      try {
        if (snap !== null && this.#isHandleLive(handle)) {
          try { handle.restore(snap); } catch { /* ignore */ }
        }
      } finally {
        if (snap !== null) {
          try { handle.dropSnapshot(snap); } catch { /* ignore */ }
        }
        this.#endOp(handle);
      }
    }
  }

  #freeCurrent(): void {
    const handle = this.#handle;
    if (handle) {
      this.#handle = null;
      this.#key = null;
      this.#vaeBytesRef = null;
      this.#releaseHandle(handle);
    }
  }

  dispose(): void {
    this.#loadSeq++;
    this.#loadCtrl?.abort();
    this.#loadCtrl = null;
    this.#freeCurrent();
    this.#info.set(null);
    this.#phase.set('idle');
  }
}

export { BrowserWorldEngine as WorldBrowserEngine };
