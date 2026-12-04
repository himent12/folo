// Reactive state controller for the interactive World Playground (Server, Browser WebGPU, and Browser CPU modes).
import { computed, effect, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type {
  WorldAction, WorldDataset, WorldEnvInfo, WorldEpisodeSummary, WorldModel, WorldOdeSolver, WorldSession,
  WorldSessionInit,
} from '$lib/api/types';
import { BrowserWorldEngine, hasBrowserWorld, hasWebGpu, type WorldInfo } from '$lib/inference/worldBrowser';
import { defaultCounterfactualActions, formatAction, rgbaToDataUrl } from './worldCanvas';

export type WorldRunOn = 'server' | 'webgpu' | 'cpu';
export type InitSourceMode = 'env' | 'dataset';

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
  envs: () => WorldEnvInfo[];
  datasets: () => WorldDataset[];
  initialModelId: () => string | null;
}

const HISTORY_LIMIT = 30;

export function createPlaygroundState(src: PlaygroundStateSources) {
  const browser = new BrowserWorldEngine();
  const modelId = signal<string>('');
  const runOn = signal<WorldRunOn>('server');
  const initMode = signal<InitSourceMode>('env');
  const envId = signal<string>('arena');
  const seed = signal<number>(42);
  const datasetId = signal<string>('');
  const episodeId = signal<string>('');
  const episodeFrame = signal<number>(0);
  const episodes = signal<WorldEpisodeSummary[]>([]);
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
  const cfLatencyMs = signal<number | null>(null);
  const cfError = signal<unknown>(null);

  // Browser WASM availability
  const wasmWorldReady = signal<boolean | null>(null);
  const webgpuAvailable = hasWebGpu();
  let alive = true;
  let sessionSeq = 0;

  if (hub.mode !== 'mock') {
    void hasBrowserWorld().then((ok) => { if (alive) wasmWorldReady.set(ok); });
  } else {
    wasmWorldReady.set(false);
  }

  const model = computed(() => src.models().find((m) => m.id === modelId.get()) ?? src.models()[0] ?? null);
  const actionSpace = computed(() => model.get()?.action_space ?? null);

  const browserDisabledReason = computed<string | null>(() => {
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

  // Sync default model & defaults when models/envs arrive
  effect(() => {
    const list = src.models();
    if (!list.length) return;
    const requested = src.initialModelId();
    const cur = untrack(() => modelId.get());
    if (requested && list.some((m) => m.id === requested) && cur !== requested) {
      modelId.set(requested);
    } else if (!cur || !list.some((m) => m.id === cur)) {
      modelId.set(list[0]!.id);
    }
  });

  // Keep solver, denoiseSteps, envId, continuous sliders, and counterfactual choices synced to selected model
  effect(() => {
    const m = model.get();
    if (!m) return;
    untrack(() => {
      solver.set(m.solver);
      denoiseSteps.set(m.denoise_steps);
      const envList = src.envs();
      const matchedDs = src.datasets().find((d) => d.id === m.dataset_id);
      if (matchedDs?.env && envList.some((e) => e.id === matchedDs.env)) {
        envId.set(matchedDs.env);
      } else if (m.action_space.kind === 'continuous' && envList.some((e) => e.id === 'drive')) {
        envId.set('drive');
      } else if (m.action_space.kind === 'discrete' && m.action_space.names.length === 3 && envList.some((e) => e.id === 'breakout')) {
        envId.set('breakout');
      } else if (envList.length && !envList.some((e) => e.id === envId.get())) {
        envId.set(envList[0]!.id);
      }
      if (m.action_space.kind === 'continuous') {
        continuousValues.set(m.action_space.low.map((lo, i) => (lo + (m.action_space.kind === 'continuous' ? m.action_space.high[i]! : 1)) / 2));
      }
      const choices = defaultCounterfactualActions(m.action_space);
      cfSelected.set(choices.slice(0, 3).map((c) => c.id));
      cfBranches.set([]);
    });
  });

  // Keep dataset/episode dropdowns populated when datasets load
  effect(() => {
    const dsList = src.datasets();
    if (!dsList.length) return;
    const cur = untrack(() => datasetId.get());
    if (!cur || !dsList.some((d) => d.id === cur)) datasetId.set(dsList[0]!.id);
  });

  effect(() => {
    const dsId = datasetId.get();
    if (!dsId || initMode.get() !== 'dataset') return;
    let cancelled = false;
    void hub.api.worldDatasetEpisodes(dsId, { limit: 30 }).then((page) => {
      if (cancelled || !alive) return;
      episodes.set(page.episodes);
      if (page.episodes.length && !page.episodes.some((e) => e.id === episodeId.peek())) {
        episodeId.set(page.episodes[0]!.id);
        episodeFrame.set(0);
      }
    }, () => {});
    return () => { cancelled = true; };
  });

  async function closeServerSession() {
    const cur = session.peek();
    if (!cur) return;
    session.set(null);
    try { await hub.api.deleteWorldSession(cur.id); } catch { /* ignore */ }
  }

  function currentInit(): WorldSessionInit {
    if (initMode.peek() === 'dataset' && datasetId.peek() && episodeId.peek()) {
      return { kind: 'dataset_frame', dataset_id: datasetId.peek(), episode_id: episodeId.peek(), frame: episodeFrame.peek() };
    }
    return { kind: 'env_seed', env: envId.peek() || 'arena', seed: seed.peek() };
  }

  async function startSession(): Promise<void> {
    const m = model.peek();
    if (!m) return;
    const seq = ++sessionSeq;
    busy.set(true);
    error.set(null);
    cfBranches.set([]);
    cfError.set(null);
    try {
      const mode = runOn.peek();
      if (mode === 'server') {
        await closeServerSession();
        const created = await hub.api.createWorldSession({
          model_id: m.id,
          init: currentInit(),
          denoise_steps: denoiseSteps.peek(),
          solver: solver.peek(),
          seed: seed.peek(),
          format: 'url',
        });
        if (!alive || seq !== sessionSeq) {
          void hub.api.deleteWorldSession(created.id).catch(() => {});
          return;
        }
        const url = created.frame.url ? await hub.api.worldFrameUrl(created.frame.url) : null;
        if (!alive || seq !== sessionSeq) return;
        session.set(created);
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
        await browser.load({
          modelId: m.id,
          download: () => hub.api.worldModelWeights(m.id),
          backend: mode,
          solver: solver.peek(),
          denoiseSteps: denoiseSteps.peek(),
          seed: seed.peek(),
        });
        if (!alive || seq !== sessionSeq) return;
        const init = currentInit();
        const env = init.kind === 'env_seed' ? init.env : (envId.peek() || 'arena');
        const rgba = browser.resetEnv(env, seed.peek());
        const info = browser.info;
        browserInfo.set(info);
        frame.set({
          url: null,
          rgba,
          realRgba: rgba,
          width: info?.width ?? m.imgsz,
          height: info?.height ?? m.imgsz,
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

  // Auto-start session whenever model or runOn changes and models are ready
  effect(() => {
    const m = model.get();
    void runOn.get();
    if (!m) return;
    untrack(() => void startSession());
  });

  async function reset(): Promise<void> {
    const mode = runOn.peek();
    const s = session.peek();
    if (mode === 'server' && s) {
      busy.set(true);
      error.set(null);
      cfBranches.set([]);
      try {
        const next = await hub.api.resetWorldSession(s.id, { init: currentInit(), seed: seed.peek(), format: 'url' });
        if (!alive) return;
        const url = next.frame.url ? await hub.api.worldFrameUrl(next.frame.url) : null;
        if (!alive) return;
        session.set(next);
        frame.set({ url, rgba: null, realRgba: null, width: next.frame.width, height: next.frame.height });
        stepCount.set(next.step);
        lastReward.set(null);
        lastDone.set(null);
        lastLatencyMs.set(null);
        latencyHistory.set([]);
        rewardHistory.set([]);
      } catch (e) {
        if (alive) error.set(e);
      } finally {
        if (alive) busy.set(false);
      }
      return;
    }
    await startSession();
  }

  async function step(action: WorldAction): Promise<void> {
    if (busy.peek()) return;
    const mode = runOn.peek();
    busy.set(true);
    error.set(null);
    try {
      if (mode === 'server') {
        const s = session.peek();
        if (!s) { busy.set(false); await startSession(); return; }
        const res = await hub.api.stepWorldSession(s.id, {
          action,
          steps: 1,
          solver: solver.peek(),
          denoise_steps: denoiseSteps.peek(),
          format: 'url',
        });
        if (!alive) return;
        const url = res.frame.url ? await hub.api.worldFrameUrl(res.frame.url) : null;
        if (!alive) return;
        frame.set({ url, rgba: null, realRgba: null, width: res.frame.width, height: res.frame.height });
        stepCount.set(res.step);
        lastReward.set(res.reward);
        lastDone.set(res.done);
        lastLatencyMs.set(res.latency_ms);
        latencyHistory.set((h) => [...h, res.latency_ms].slice(-HISTORY_LIMIT));
        if (res.reward !== null) rewardHistory.set((h) => [...h, res.reward!].slice(-HISTORY_LIMIT));
      } else {
        const res = await browser.step(action, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive) return;
        frame.set({ url: null, rgba: res.rgba, realRgba: res.realRgba, width: res.width, height: res.height });
        stepCount.set(res.step);
        lastReward.set(res.reward);
        lastDone.set(res.done);
        lastLatencyMs.set(res.latencyMs);
        latencyHistory.set((h) => [...h, res.latencyMs].slice(-HISTORY_LIMIT));
        if (res.reward !== null) rewardHistory.set((h) => [...h, res.reward!].slice(-HISTORY_LIMIT));
      }
    } catch (e) {
      if (alive) error.set(e);
    } finally {
      if (alive) busy.set(false);
    }
  }

  function toggleCounterfactual(id: string) {
    cfSelected.set((prev) => {
      if (prev.includes(id)) return prev.length > 1 ? prev.filter((x) => x !== id) : prev;
      return [...prev, id].slice(-3);
    });
  }

  async function runCounterfactuals(): Promise<void> {
    if (cfRunning.peek()) return;
    const space = actionSpace.peek();
    if (!space) return;
    const choices = counterfactualChoices.peek();
    const picked = choices.filter((c) => cfSelected.peek().includes(c.id));
    const active = picked.length ? picked : choices.slice(0, 2);
    if (!active.length) return;
    const horizon = Math.max(1, Math.min(8, cfHorizon.peek()));
    const branches = active.map((c) => Array.from({ length: horizon }, () => c.action));

    cfRunning.set(true);
    cfError.set(null);
    try {
      if (runOn.peek() === 'server') {
        const s = session.peek();
        if (!s) return;
        const res = await hub.api.rolloutWorldSession(s.id, {
          branches,
          solver: solver.peek(),
          denoise_steps: denoiseSteps.peek(),
          seed: seed.peek(),
          format: 'url',
        });
        if (!alive) return;
        const views: CounterfactualBranchView[] = [];
        for (let i = 0; i < res.branches.length; i++) {
          const b = res.branches[i]!;
          const c = active[i]!;
          const urls = await Promise.all(b.frames.map((f) => (f.url ? hub.api.worldFrameUrl(f.url) : Promise.resolve(''))));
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
        if (!alive) return;
        cfBranches.set(views);
        cfLatencyMs.set(res.latency_ms);
      } else {
        const res = await browser.rollout(branches, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive) return;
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
        cfLatencyMs.set(res.latencyMs);
      }
    } catch (e) {
      if (alive) cfError.set(e);
    } finally {
      if (alive) cfRunning.set(false);
    }
  }

  onCleanup(() => {
    alive = false;
    sessionSeq++;
    void closeServerSession();
    browser.dispose();
  });

  return {
    modelId, model, actionSpace, runOn, initMode, envId, seed, datasetId, episodeId, episodeFrame, episodes,
    solver, denoiseSteps, keyboardActive, session, browserInfo, browserPhase: () => browser.phase,
    frame, stepCount, lastReward, lastDone, lastLatencyMs, fps, latencyHistory, rewardHistory,
    continuousValues, busy, error,
    browserDisabledReason, webgpuDisabledReason, cpuDisabledReason,
    counterfactualChoices, cfSelected, cfHorizon, cfRunning, cfBranches, cfLatencyMs, cfError,
    startSession, reset, step, toggleCounterfactual, runCounterfactuals,
  };
}
