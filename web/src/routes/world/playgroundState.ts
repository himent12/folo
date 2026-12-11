// Reactive state controller for the interactive World Playground (Server, Browser WebGPU, and Browser CPU modes).
import { computed, effect, onCleanup, signal, untrack } from 'fw';
import { hub, type Api } from '$lib/api/index';
import type {
  WorldAction, WorldActionSpace, WorldArch, WorldCheckpointKind, WorldDataset, WorldEnvInfo, WorldEpisodeSummary,
  WorldModel, WorldOdeSolver, WorldRun, WorldSession, WorldSessionInit,
} from '$lib/api/types';
import { BrowserWorldEngine, hasBrowserWorld, hasWebGpu, type WorldInfo } from '$lib/inference/worldBrowser';
import { defaultCounterfactualActions, formatAction, resolveWorldSize, rgbaToDataUrl } from './worldCanvas';

export type WorldRunOn = 'server' | 'webgpu' | 'cpu';
export type InitSourceMode = 'env' | 'dataset';

export interface RunCheckpointTarget {
  runId: string;
  checkpoint: WorldCheckpointKind;
}

export interface CounterfactualBranchView {
  index: number;
  label: string;
  action: WorldAction;
  frames: string[];
  cumulativeReward: number | null;
  anyDone: boolean;
}

export interface PlaygroundFrameState {
  url: string | null;
  rgba: Uint8Array | null;
  realRgba: Uint8Array | null;
  width: number;
  height: number;
}

export interface PlaygroundStateSources {
  models: () => WorldModel[];
  runs: () => WorldRun[];
  envs: () => WorldEnvInfo[];
  datasets: () => WorldDataset[];
  runsReady?: () => boolean;
  envsReady?: () => boolean;
  datasetsReady?: () => boolean;
  initialModelId: () => string | null;
  initialRunTarget: () => RunCheckpointTarget | null;
}

const HISTORY_LIMIT = 30;

function actionSpaceKey(space: WorldActionSpace | null): string | null {
  if (!space) return null;
  if (space.kind === 'discrete') {
    return `discrete:${JSON.stringify(space.names)}`;
  }
  if (space.kind === 'continuous') {
    return `continuous:${space.dim}:${JSON.stringify(space.names ?? [])}:${JSON.stringify(space.low)}:${JSON.stringify(space.high)}`;
  }
  return 'unknown';
}

function actionSpacesCompatible(a: WorldActionSpace, b: WorldActionSpace): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === 'discrete' && b.kind === 'discrete') return a.names.length === b.names.length;
  if (a.kind === 'continuous' && b.kind === 'continuous') return a.dim === b.dim;
  return true;
}

function fallbackEnvForSpace(space: WorldActionSpace): string {
  if (space.kind === 'continuous') return 'drive';
  if (space.kind === 'discrete' && space.names.length === 3) return 'breakout';
  return 'arena';
}

function pickCompatibleEnvForSpace(
  space: WorldActionSpace,
  datasetId: string | null | undefined,
  envList: readonly WorldEnvInfo[],
  dsList: readonly WorldDataset[],
): string | null {
  if (!envList.length) return null;
  const matchedDs = datasetId ? dsList.find((d) => d.id === datasetId) : undefined;
  if (matchedDs?.env) {
    const dsEnv = envList.find((e) => e.id === matchedDs.env && actionSpacesCompatible(e.action_space, space));
    if (dsEnv) return dsEnv.id;
  }
  const preferredId = fallbackEnvForSpace(space);
  const preferred = envList.find((e) => e.id === preferredId && actionSpacesCompatible(e.action_space, space));
  if (preferred) return preferred.id;
  const anyCompat = envList.find((e) => actionSpacesCompatible(e.action_space, space));
  return anyCompat?.id ?? envList[0]!.id;
}

export function createPlaygroundState(src: PlaygroundStateSources) {
  const browser = new BrowserWorldEngine();
  const modelId = signal<string>('');
  const runTarget = signal<RunCheckpointTarget | null>(untrack(() => src.initialRunTarget()));
  const runOn = signal<WorldRunOn>('server');
  const initMode = signal<InitSourceMode>('env');
  const envId = signal<string>('arena');
  const seed = signal<number>(42);
  const datasetId = signal<string>('');
  const episodeId = signal<string>('');
  const episodeFrame = signal<number>(0);
  const episodes = signal<WorldEpisodeSummary[]>([]);
  const episodesDatasetId = signal<string | null>(null);
  const episodesLoading = signal<boolean>(false);
  const solver = signal<WorldOdeSolver>('euler');
  const denoiseSteps = signal<number>(4);
  const keyboardActive = signal<boolean>(true);

  const session = signal<WorldSession | null>(null);
  const browserInfo = signal<WorldInfo | null>(null);
  const frame = signal<PlaygroundFrameState>({ url: null, rgba: null, realRgba: null, width: 64, height: 64 });
  const stepCount = signal<number>(0);
  const lastReward = signal<number | null>(null);
  const lastDone = signal<boolean | null>(null);
  const lastLatencyMs = signal<number | null>(null);
  const latencyHistory = signal<number[]>([]);
  const rewardHistory = signal<number[]>([]);
  const continuousValues = signal<number[]>([0, 0]);
  const busy = signal<boolean>(false);
  const error = signal<unknown>(null);

  // Counterfactual branching
  const cfSelected = signal<string[]>([]);
  const cfHorizon = signal<number>(4);
  const cfRunning = signal<boolean>(false);
  const cfBranches = signal<CounterfactualBranchView[]>([]);
  const cfOrigin = signal(0);
  const cfLatencyMs = signal<number | null>(null);
  const cfError = signal<unknown>(null);

  // Browser WASM availability
  const wasmWorldReady = signal<boolean | null>(null);
  const webgpuAvailable = hasWebGpu();
  let alive = true;
  let sessionSeq = 0;
  let sessionApi: Api | null = null;
  let appliedInitialModelId: string | null = null;
  let appliedInitialRunKey: string | null = null;
  let syncedTargetKey: string | null = null;
  let syncedTargetHydrated = false;
  let syncedSpaceKey: string | null = null;
  let lastEnvTargetKey: string | null = null;
  let envUserPicked = false;
  let epLoadSeq = 0;

  if (hub.mode !== 'mock') {
    void hasBrowserWorld().then((ok) => { if (alive) wasmWorldReady.set(ok); });
  } else {
    wasmWorldReady.set(false);
  }

  const model = computed(() => src.models().find((m) => m.id === modelId.get()) ?? src.models()[0] ?? null);
  const activeRun = computed(() => {
    const rt = runTarget.get();
    return rt ? src.runs().find((r) => r.id === rt.runId) ?? null : null;
  });
  const activeRunDataset = computed(() => {
    const r = activeRun.get();
    return r ? src.datasets().find((d) => d.id === r.config.dataset_id) ?? null : null;
  });
  const actionSpace = computed<WorldActionSpace | null>(() => {
    if (runTarget.get()) {
      return session.get()?.action_space ?? activeRunDataset.get()?.action_space ?? null;
    }
    return model.get()?.action_space ?? null;
  });
  const activeArch = computed<WorldArch | null>(() => {
    if (runTarget.get()) return session.get()?.arch ?? activeRun.get()?.config.arch ?? null;
    return model.get()?.arch ?? null;
  });
  const activeSize = computed<[number, number] | null>(() => {
    const bi = browserInfo.get();
    if (bi) return [bi.width, bi.height];
    const s = session.get();
    if (s) return resolveWorldSize(s.width, s.height, s.resolution);
    const r = activeRun.get();
    if (runTarget.get() && r) return resolveWorldSize(r.config.width, r.config.height, r.config.imgsz);
    const m = model.get();
    return m ? resolveWorldSize(m.width, m.height, m.imgsz) : null;
  });
  const activeMemoryChannels = computed<number>(() => {
    const bi = browserInfo.get();
    if (bi && typeof bi.memoryChannels === 'number') return bi.memoryChannels;
    const s = session.get();
    if (s && typeof s.memory_channels === 'number') return s.memory_channels;
    const r = activeRun.get();
    if (runTarget.get() && r) return r.config.memory_channels ?? 0;
    return model.get()?.memory_channels ?? 0;
  });
  const activeLatentSpace = computed<boolean>(() => {
    const bi = browserInfo.get();
    if (bi && typeof bi.latentSpace === 'boolean') return bi.latentSpace;
    const s = session.get();
    if (s && typeof s.latent_space === 'boolean') return s.latent_space;
    const r = activeRun.get();
    if (runTarget.get() && r) return Boolean(r.config.vae_id);
    return Boolean(model.get()?.latent_space);
  });

  const browserDisabledReason = computed<string | null>(() => {
    if (runTarget.get()) return 'Mid-run checkpoint sessions run on the server.';
    if (model.get()?.latent_space) return 'Latent-space models run on the server.';
    if (hub.mode === 'mock') return 'In-browser FoloWorld needs a live server with .folo weights.';
    if (wasmWorldReady.get() === false) return 'folo-wasm is not built in public/folo-wasm/. Run scripts/build-wasm.sh (or build-wasm.ps1).';
    return null;
  });
  const webgpuDisabledReason = computed<string | null>(() => browserDisabledReason.get() ?? (!webgpuAvailable ? 'WebGPU is not available in this browser.' : null));
  const cpuDisabledReason = computed<string | null>(() => browserDisabledReason.get());

  const fps = computed<number | null>(() => {
    const ms = lastLatencyMs.get();
    return ms && ms > 0 ? 1000 / ms : null;
  });

  const counterfactualChoices = computed(() => {
    const space = actionSpace.get();
    return space ? defaultCounterfactualActions(space) : [];
  });

  const canSeedDataset = computed(() => {
    const dsId = datasetId.get();
    const ep = episodeId.get();
    return !!dsId && !!ep && episodesDatasetId.get() === dsId && episodes.get().some((e) => e.id === ep);
  });

  function selectEnv(id: string) {
    envUserPicked = true;
    envId.set(id);
  }

  function selectModel(id: string) {
    runTarget.set(null);
    modelId.set(id);
  }

  function selectRunCheckpoint(checkpoint: WorldCheckpointKind) {
    const cur = runTarget.peek();
    if (!cur || cur.checkpoint === checkpoint) return;
    runTarget.set({ runId: cur.runId, checkpoint });
  }

  // Apply URL `?run=&checkpoint=` once per distinct requested value
  effect(() => {
    const req = src.initialRunTarget();
    const key = req ? `${req.runId}:${req.checkpoint}` : null;
    if (key === appliedInitialRunKey) return;
    appliedInitialRunKey = key;
    untrack(() => {
      runTarget.set(req ? { ...req } : null);
      if (req && runOn.peek() !== 'server') runOn.set('server');
    });
  });

  // Latent-space models currently execute on the server; revert browser backend when switching to one
  effect(() => {
    if (model.get()?.latent_space && untrack(() => runOn.get()) !== 'server') {
      runOn.set('server');
    }
  });

  // Apply URL `?model=` once per distinct requested value, and fall back to first model if current disappears
  effect(() => {
    const list = src.models();
    if (!list.length) return;
    const requested = src.initialModelId();
    const cur = untrack(() => modelId.get());
    if (requested && requested !== appliedInitialModelId && list.some((m) => m.id === requested)) {
      appliedInitialModelId = requested;
      if (!src.initialRunTarget()) runTarget.set(null);
      if (cur !== requested) modelId.set(requested);
    } else if (!cur || !list.some((m) => m.id === cur)) {
      modelId.set(list[0]!.id);
    }
  });

  // Keep solver, denoiseSteps, continuous sliders, and counterfactual choices synced to selected model or run
  effect(() => {
    const rt = runTarget.get();
    const r = activeRun.get();
    const m = model.get();
    const space = actionSpace.get();
    const tKey = rt ? `run:${rt.runId}:${rt.checkpoint}` : m?.id ?? null;
    const sKey = actionSpaceKey(space);
    untrack(() => {
      if (tKey !== syncedTargetKey) {
        syncedTargetKey = tKey;
        syncedTargetHydrated = false;
        envUserPicked = false;
        if (rt) {
          if (r) {
            solver.set(r.config.solver);
            denoiseSteps.set(r.config.denoise_steps);
            syncedTargetHydrated = true;
          }
        } else if (m) {
          solver.set(m.solver);
          denoiseSteps.set(m.denoise_steps);
          syncedTargetHydrated = true;
        }
      } else if (rt && r && !syncedTargetHydrated) {
        solver.set(r.config.solver);
        denoiseSteps.set(r.config.denoise_steps);
        syncedTargetHydrated = true;
      }

      if (space && sKey !== syncedSpaceKey) {
        syncedSpaceKey = sKey;
        if (!src.envs().length && !envUserPicked) envId.set(fallbackEnvForSpace(space));
        if (space.kind === 'continuous') {
          continuousValues.set(space.low.map((lo, i) => (lo + (space.high[i] ?? 1)) / 2));
        }
        const choices = defaultCounterfactualActions(space);
        cfSelected.set(choices.slice(0, 3).map((c) => c.id));
        cfBranches.set([]);
      }
    });
  });

  // Reactively keep envId compatible with the active action_space as envs/datasets load or target changes
  effect(() => {
    const rt = runTarget.get();
    const r = activeRun.get();
    const m = model.get();
    const space = actionSpace.get();
    const envList = src.envs();
    const dsList = src.datasets();
    const tKey = rt ? `run:${rt.runId}` : m?.id ?? null;
    if (!tKey || !space || !envList.length) return;
    untrack(() => {
      const curEnv = envId.get();
      const curEnvObj = envList.find((e) => e.id === curEnv);
      if (tKey !== lastEnvTargetKey || !curEnvObj || !envUserPicked) {
        const dsId = rt ? r?.config.dataset_id : m?.dataset_id;
        const nextEnv = pickCompatibleEnvForSpace(space, dsId, envList, dsList);
        if (nextEnv && nextEnv !== curEnv) envId.set(nextEnv);
        lastEnvTargetKey = tKey;
      }
    });
  });

  // Dispose browser engine when returning to server mode; auto-switch dataset initMode to env in browser modes
  effect(() => {
    const mode = runOn.get();
    untrack(() => {
      if (mode === 'server') {
        browser.dispose();
        browserInfo.set(null);
      } else if (initMode.peek() === 'dataset') {
        initMode.set('env');
      }
    });
  });

  // Keep dataset/episode dropdowns populated when datasets load
  effect(() => {
    const dsList = src.datasets();
    if (!dsList.length) {
      untrack(() => {
        if (datasetId.get()) datasetId.set('');
        episodes.set([]);
        episodesDatasetId.set(null);
        episodeId.set('');
      });
      return;
    }
    const cur = untrack(() => datasetId.get());
    if (!cur || !dsList.some((d) => d.id === cur)) datasetId.set(dsList[0]!.id);
  });

  effect(() => {
    const dsId = datasetId.get();
    const mode = initMode.get();
    if (!dsId || mode !== 'dataset') {
      epLoadSeq++;
      episodesLoading.set(false);
      if (!dsId) {
        episodes.set([]);
        episodesDatasetId.set(null);
        episodeId.set('');
        episodeFrame.set(0);
      }
      return;
    }
    const seq = ++epLoadSeq;
    const api = hub.api;
    let cancelled = false;
    untrack(() => {
      episodes.set([]);
      episodesDatasetId.set(null);
      episodeId.set('');
      episodeFrame.set(0);
      episodesLoading.set(true);
    });
    void api.worldDatasetEpisodes(dsId, { limit: 30 }).then(
      (page) => {
        if (cancelled || !alive || seq !== epLoadSeq) return;
        episodes.set(page.episodes);
        episodesDatasetId.set(dsId);
        episodeId.set(page.episodes[0]?.id ?? '');
        episodeFrame.set(0);
        episodesLoading.set(false);
      },
      () => {
        if (!cancelled && alive && seq === epLoadSeq) episodesLoading.set(false);
      },
    );
    return () => { cancelled = true; };
  });

  async function closeServerSession() {
    const cur = session.peek();
    if (!cur) return;
    const api = sessionApi ?? hub.api;
    session.set(null);
    sessionApi = null;
    try { await api.deleteWorldSession(cur.id); } catch { /* ignore */ }
  }

  function currentInit(allowEnvFallback = false): WorldSessionInit | null {
    if (initMode.peek() === 'dataset') {
      if (canSeedDataset.peek()) {
        return { kind: 'dataset_frame', dataset_id: datasetId.peek(), episode_id: episodeId.peek(), frame: episodeFrame.peek() };
      }
      if (!allowEnvFallback) return null;
    }
    return { kind: 'env_seed', env: envId.peek() || 'arena', seed: seed.peek() };
  }

  async function startSession(): Promise<void> {
    const rt = runTarget.peek();
    const m = model.peek();
    if (!rt && !m) return;
    const init = currentInit(true);
    if (!init) return;
    const seq = ++sessionSeq;
    const api = hub.api;
    busy.set(true);
    error.set(null);
    cfRunning.set(false);
    cfBranches.set([]);
    cfError.set(null);
    try {
      const mode = rt ? 'server' : runOn.peek();
      if (mode === 'server') {
        browser.dispose();
        browserInfo.set(null);
        await closeServerSession();
        if (!alive || seq !== sessionSeq) return;
        const created = await api.createWorldSession(
          rt
            ? {
              run_id: rt.runId,
              checkpoint: rt.checkpoint,
              init,
              denoise_steps: denoiseSteps.peek(),
              solver: solver.peek(),
              seed: seed.peek(),
              format: 'url',
            }
            : {
              model_id: m!.id,
              init,
              denoise_steps: denoiseSteps.peek(),
              solver: solver.peek(),
              seed: seed.peek(),
              format: 'url',
            },
        );
        if (!alive || seq !== sessionSeq) {
          void api.deleteWorldSession(created.id).catch(() => {});
          return;
        }
        let url: string | null;
        try {
          url = created.frame.url ? await api.worldFrameUrl(created.frame.url) : null;
        } catch (e) {
          void api.deleteWorldSession(created.id).catch(() => {});
          throw e;
        }
        if (!alive || seq !== sessionSeq) {
          void api.deleteWorldSession(created.id).catch(() => {});
          return;
        }
        session.set(created);
        sessionApi = api;
        browserInfo.set(null);
        frame.set({ url, rgba: null, realRgba: null, width: created.frame.width, height: created.frame.height });
        stepCount.set(created.step);
        lastReward.set(null);
        lastDone.set(null);
        lastLatencyMs.set(null);
        latencyHistory.set([]);
        rewardHistory.set([]);
      } else {
        await closeServerSession();
        if (!alive || seq !== sessionSeq) return;
        browserInfo.set(null);
        await browser.load({
          modelId: m!.id,
          download: (sig) => api.worldModelWeights(m!.id, sig),
          backend: mode,
          solver: solver.peek(),
          denoiseSteps: denoiseSteps.peek(),
          seed: seed.peek(),
        });
        if (!alive || seq !== sessionSeq) return;
        const env = init.kind === 'env_seed' ? init.env : (envId.peek() || 'arena');
        const rgba = browser.resetEnv(env, seed.peek());
        const info = browser.info;
        browserInfo.set(info);
        const [fallbackW, fallbackH] = resolveWorldSize(m!.width, m!.height, m!.imgsz);
        frame.set({
          url: null,
          rgba,
          realRgba: rgba,
          width: browser.width ?? fallbackW,
          height: browser.height ?? fallbackH,
        });
        stepCount.set(0);
        lastReward.set(null);
        lastDone.set(null);
        lastLatencyMs.set(null);
        latencyHistory.set([]);
        rewardHistory.set([]);
      }
    } catch (e) {
      if (alive && seq === sessionSeq) error.set(e);
    } finally {
      if (alive && seq === sessionSeq) busy.set(false);
    }
  }

  // Auto-start session whenever the active target (model or run+checkpoint) or execution backend changes
  let startedKey: string | null = null;
  effect(() => {
    const rt = runTarget.get();
    const id = rt ? `run:${rt.runId}:${rt.checkpoint}` : (model.get()?.id ? `model:${model.get()!.id}` : null);
    const mode = rt ? 'server' : runOn.get();
    if (!id) {
      startedKey = null;
      untrack(() => {
        sessionSeq++;
        busy.set(false);
        cfRunning.set(false);
        browser.dispose();
        browserInfo.set(null);
        frame.set({ url: null, rgba: null, realRgba: null, width: 64, height: 64 });
        void closeServerSession();
      });
      return;
    }
    const envsReady = src.envsReady ? src.envsReady() : true;
    const datasetsReady = src.datasetsReady ? src.datasetsReady() : true;
    const runsReady = src.runsReady ? src.runsReady() : true;
    if (!envsReady || !datasetsReady || (rt && !runsReady)) return;
    const nextKey = `${id}::${mode}`;
    if (nextKey === startedKey) return;
    startedKey = nextKey;
    untrack(() => void startSession());
  });

  async function reset(): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const init = currentInit(false);
    if (!init) return;
    const mode = runOn.peek();
    const s = session.peek();
    if (mode === 'server' && s) {
      const seq = sessionSeq;
      const api = sessionApi ?? hub.api;
      busy.set(true);
      error.set(null);
      cfBranches.set([]);
      cfError.set(null);
      try {
        const next = await api.resetWorldSession(s.id, { init, seed: seed.peek(), format: 'url' });
        if (!alive || seq !== sessionSeq) return;
        const url = next.frame.url ? await api.worldFrameUrl(next.frame.url) : null;
        if (!alive || seq !== sessionSeq) return;
        session.set(next);
        frame.set({ url, rgba: null, realRgba: null, width: next.frame.width, height: next.frame.height });
        stepCount.set(next.step);
        lastReward.set(null);
        lastDone.set(null);
        lastLatencyMs.set(null);
        latencyHistory.set([]);
        rewardHistory.set([]);
      } catch (e) {
        if (alive && seq === sessionSeq) error.set(e);
      } finally {
        if (alive && seq === sessionSeq) busy.set(false);
      }
      return;
    }
    await startSession();
  }

  async function step(action: WorldAction): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const mode = runOn.peek();
    if (mode === 'server' && !session.peek()) {
      await startSession();
      return;
    }
    const seq = sessionSeq;
    const api = sessionApi ?? hub.api;
    busy.set(true);
    error.set(null);
    try {
      if (mode === 'server') {
        const s = session.peek();
        if (!s) return;
        const res = await api.stepWorldSession(s.id, {
          action,
          steps: 1,
          solver: solver.peek(),
          denoise_steps: denoiseSteps.peek(),
          format: 'url',
        });
        if (!alive || seq !== sessionSeq) return;
        const url = res.frame.url ? await api.worldFrameUrl(res.frame.url) : null;
        if (!alive || seq !== sessionSeq) return;
        frame.set({ url, rgba: null, realRgba: null, width: res.frame.width, height: res.frame.height });
        stepCount.set(res.step);
        lastReward.set(res.reward);
        lastDone.set(res.done);
        lastLatencyMs.set(res.latency_ms);
        latencyHistory.set((h) => [...h, res.latency_ms].slice(-HISTORY_LIMIT));
        if (res.reward !== null) rewardHistory.set((h) => [...h, res.reward!].slice(-HISTORY_LIMIT));
      } else {
        const res = await browser.step(action, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive || seq !== sessionSeq) return;
        frame.set({ url: null, rgba: res.rgba, realRgba: res.realRgba, width: res.width, height: res.height });
        stepCount.set(res.step);
        lastReward.set(res.reward);
        lastDone.set(res.done);
        lastLatencyMs.set(res.latencyMs);
        latencyHistory.set((h) => [...h, res.latencyMs].slice(-HISTORY_LIMIT));
        if (res.reward !== null) rewardHistory.set((h) => [...h, res.reward!].slice(-HISTORY_LIMIT));
      }
    } catch (e) {
      if (alive && seq === sessionSeq) error.set(e);
    } finally {
      if (alive && seq === sessionSeq) busy.set(false);
    }
  }

  function toggleCounterfactual(id: string) {
    cfSelected.set((prev) => {
      if (prev.includes(id)) return prev.length > 1 ? prev.filter((x) => x !== id) : prev;
      return [...prev, id].slice(-3);
    });
  }

  async function runCounterfactuals(): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const space = actionSpace.peek();
    if (!space) return;
    const choices = counterfactualChoices.peek();
    const picked = choices.filter((c) => cfSelected.peek().includes(c.id));
    const active = picked.length ? picked : choices.slice(0, 2);
    if (!active.length) return;
    const horizon = Math.max(1, Math.min(8, cfHorizon.peek()));
    const branches = active.map((c) => Array.from({ length: horizon }, () => c.action));
    const seq = sessionSeq;
    const api = sessionApi ?? hub.api;

    const origin = stepCount.peek();
    cfRunning.set(true);
    cfError.set(null);
    try {
      if (runOn.peek() === 'server') {
        const s = session.peek();
        if (!s) return;
        const res = await api.rolloutWorldSession(s.id, {
          branches,
          solver: solver.peek(),
          denoise_steps: denoiseSteps.peek(),
          seed: seed.peek(),
          format: 'url',
        });
        if (!alive || seq !== sessionSeq) return;
        const views: CounterfactualBranchView[] = [];
        for (let i = 0; i < res.branches.length; i++) {
          const b = res.branches[i]!;
          const c = active[i]!;
          const urls = await Promise.all(b.frames.map((f) => (f.url ? api.worldFrameUrl(f.url) : Promise.resolve(''))));
          if (!alive || seq !== sessionSeq) return;
          const cumReward = b.rewards && b.rewards.length ? b.rewards.reduce((acc, v) => acc + v, 0) : null;
          views.push({
            index: b.index,
            label: c.label || formatAction(space, c.action),
            action: c.action,
            frames: urls,
            cumulativeReward: cumReward,
            anyDone: !!b.dones?.some(Boolean),
          });
        }
        if (!alive || seq !== sessionSeq) return;
        cfBranches.set(views);
        cfOrigin.set(origin);
        cfLatencyMs.set(res.latency_ms);
      } else {
        const res = await browser.rollout(branches, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive || seq !== sessionSeq) return;
        cfBranches.set(res.branches.map((b, i) => {
          const c = active[i]!;
          const nums = b.rewards.filter((v): v is number => v !== null);
          return {
            index: b.index,
            label: c.label || formatAction(space, c.action),
            action: c.action,
            frames: b.frames.map((f) => rgbaToDataUrl(f.rgba, f.width, f.height)),
            cumulativeReward: nums.length ? nums.reduce((acc, v) => acc + v, 0) : null,
            anyDone: b.dones.some((d) => d === true),
          };
        }));
        cfOrigin.set(origin);
        cfLatencyMs.set(res.latencyMs);
      }
    } catch (e) {
      if (alive && seq === sessionSeq) cfError.set(e);
    } finally {
      if (alive && seq === sessionSeq) cfRunning.set(false);
    }
  }

  onCleanup(() => {
    alive = false;
    sessionSeq++;
    epLoadSeq++;
    void closeServerSession();
    browser.dispose();
  });

  return {
    modelId, model, selectModel, runTarget, activeRun, selectRunCheckpoint, activeArch, activeSize,
    activeMemoryChannels, activeLatentSpace, actionSpace, runOn, initMode, envId, selectEnv, seed, datasetId,
    episodeId, episodeFrame, episodes, episodesLoading, canSeedDataset,
    solver, denoiseSteps, keyboardActive, session, browserInfo, browserPhase: () => browser.phase,
    frame, stepCount, lastReward, lastDone, lastLatencyMs, fps, latencyHistory, rewardHistory,
    continuousValues, busy, error,
    browserDisabledReason, webgpuDisabledReason, cpuDisabledReason,
    counterfactualChoices, cfSelected, cfHorizon, cfRunning, cfBranches, cfOrigin, cfLatencyMs, cfError,
    startSession, reset, step, toggleCounterfactual, runCounterfactuals,
  };
}
