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
export interface RunCheckpointTarget { runId: string; checkpoint: WorldCheckpointKind; }
interface CounterfactualBranchView { index: number; label: string; action: WorldAction; frames: string[]; cumulativeReward: number | null; anyDone: boolean; }
interface PlaygroundFrameState { url: string | null; rgba: Uint8Array | null; realRgba: Uint8Array | null; width: number; height: number; }
interface PlaygroundStateSources {
  models: () => WorldModel[]; runs: () => WorldRun[]; envs: () => WorldEnvInfo[]; datasets: () => WorldDataset[];
  runsReady?: () => boolean; envsReady?: () => boolean; datasetsReady?: () => boolean;
  initialModelId: () => string | null; initialRunTarget: () => RunCheckpointTarget | null;
}

const HISTORY_LIMIT = 30;
const EMPTY_FRAME: PlaygroundFrameState = { url: null, rgba: null, realRgba: null, width: 64, height: 64 };

const actionSpaceKey = (s: WorldActionSpace | null) =>
  !s ? null : s.kind === 'discrete' ? `d:${JSON.stringify(s.names)}`
    : s.kind === 'continuous' ? `c:${s.dim}:${JSON.stringify(s.names ?? [])}:${JSON.stringify(s.low)}:${JSON.stringify(s.high)}` : 'u';

const actionSpacesCompatible = (a: WorldActionSpace, b: WorldActionSpace) =>
  a.kind === b.kind && (a.kind === 'discrete' && b.kind === 'discrete' ? a.names.length === b.names.length
    : a.kind === 'continuous' && b.kind === 'continuous' ? a.dim === b.dim : true);

const fallbackEnvForSpace = (s: WorldActionSpace) =>
  (s.kind === 'continuous' ? 'drive' : s.kind === 'discrete' && s.names.length === 3 ? 'breakout' : 'arena');

function pickCompatibleEnvForSpace(space: WorldActionSpace, datasetId: string | null | undefined, envList: readonly WorldEnvInfo[], dsList: readonly WorldDataset[]): string | null {
  if (!envList.length) return null;
  const dsEnv = datasetId ? dsList.find((d) => d.id === datasetId)?.env?.trim() : undefined;
  const compat = (e: WorldEnvInfo) => actionSpacesCompatible(e.action_space, space);
  return (dsEnv ? envList.find((e) => e.id === dsEnv && compat(e))?.id : undefined)
    ?? envList.find((e) => e.id === fallbackEnvForSpace(space) && compat(e))?.id
    ?? envList.find(compat)?.id ?? envList[0]!.id;
}

export function createPlaygroundState(src: PlaygroundStateSources) {
  const browser = new BrowserWorldEngine();
  const modelId = signal(''), runTarget = signal<RunCheckpointTarget | null>(untrack(() => src.initialRunTarget()));
  const runOn = signal<WorldRunOn>('server'), initMode = signal<InitSourceMode>('env');
  const envId = signal('arena'), seed = signal(42), datasetId = signal(''), episodeId = signal(''), episodeFrame = signal(0);
  const episodes = signal<WorldEpisodeSummary[]>([]), episodesDatasetId = signal<string | null>(null), episodesLoading = signal(false);
  const solver = signal<WorldOdeSolver>('euler'), denoiseSteps = signal(4), keyboardActive = signal(true);
  const session = signal<WorldSession | null>(null), browserInfo = signal<WorldInfo | null>(null);
  const frame = signal<PlaygroundFrameState>(EMPTY_FRAME), stepCount = signal(0);
  const lastReward = signal<number | null>(null), lastDone = signal<boolean | null>(null), lastLatencyMs = signal<number | null>(null);
  const latencyHistory = signal<number[]>([]), rewardHistory = signal<number[]>([]), continuousValues = signal<number[]>([0, 0]);
  const busy = signal(false), error = signal<unknown>(null);
  const cfSelected = signal<string[]>([]), cfHorizon = signal(4), cfRunning = signal(false);
  const cfBranches = signal<CounterfactualBranchView[]>([]), cfOrigin = signal(0), cfLatencyMs = signal<number | null>(null), cfError = signal<unknown>(null);
  const wasmWorldReady = signal<boolean | null>(hub.mode === 'mock' ? false : null);
  const webgpuAvailable = hasWebGpu();

  let alive = true, sessionSeq = 0, sessionApi: Api | null = null, epLoadSeq = 0;
  let appliedInitialModelId: string | null = null, appliedInitialRunKey: string | null = null;
  let syncedTargetKey: string | null = null, syncedTargetHydrated = false, syncedSpaceKey: string | null = null;
  let lastEnvTargetKey: string | null = null, envUserPicked = false, startedKey: string | null = null;

  if (hub.mode !== 'mock') void hasBrowserWorld().then((ok) => { if (alive) wasmWorldReady.set(ok); });

  const clearRollout = () => {
    frame.set(EMPTY_FRAME); stepCount.set(0); lastReward.set(null); lastDone.set(null);
    lastLatencyMs.set(null); latencyHistory.set([]); rewardHistory.set([]);
  };
  const clearEpisodes = () => { episodes.set([]); episodesDatasetId.set(null); episodeId.set(''); episodeFrame.set(0); };

  const model = computed(() => src.models().find((m) => m.id === modelId.get()) ?? src.models()[0] ?? null);
  const activeRun = computed(() => { const rt = runTarget.get(); return rt ? src.runs().find((r) => r.id === rt.runId) ?? null : null; });
  const activeRunDataset = computed(() => { const r = activeRun.get(); return r ? src.datasets().find((d) => d.id === r.config.dataset_id) ?? null : null; });
  const actionSpace = computed<WorldActionSpace | null>(() =>
    (runTarget.get() ? (session.get()?.action_space ?? activeRunDataset.get()?.action_space) : model.get()?.action_space) ?? null);
  const activeArch = computed<WorldArch | null>(() =>
    (runTarget.get() ? (session.get()?.arch ?? activeRun.get()?.config.arch) : model.get()?.arch) ?? null);
  const activeSize = computed<[number, number] | null>(() => {
    const bi = browserInfo.get(), s = session.get(), r = activeRun.get(), m = model.get();
    if (bi) return [bi.width, bi.height];
    if (s) return resolveWorldSize(s.width, s.height, s.resolution);
    if (runTarget.get() && r) return resolveWorldSize(r.config.width, r.config.height, r.config.imgsz);
    return m ? resolveWorldSize(m.width, m.height, m.imgsz) : null;
  });
  const activeMemoryChannels = computed<number>(() => {
    const bi = browserInfo.get(), s = session.get(), r = activeRun.get();
    if (typeof bi?.memoryChannels === 'number') return bi.memoryChannels;
    if (typeof s?.memory_channels === 'number') return s.memory_channels;
    return (runTarget.get() && r ? r.config.memory_channels : model.get()?.memory_channels) ?? 0;
  });
  const activeLatentSpace = computed<boolean>(() => {
    const bi = browserInfo.get(), s = session.get(), r = activeRun.get();
    if (typeof bi?.latentSpace === 'boolean') return bi.latentSpace;
    if (typeof s?.latent_space === 'boolean') return s.latent_space;
    return runTarget.get() && r ? Boolean(r.config.vae_id) : Boolean(model.get()?.latent_space);
  });

  const browserDisabledReason = computed<string | null>(() =>
    runTarget.get() ? 'Mid-run checkpoint sessions run on the server.'
      : model.get()?.latent_space ? 'Latent-space models run on the server.'
        : hub.mode === 'mock' ? 'Browser inference requires model weights from a live server.'
          : wasmWorldReady.get() === false ? 'folo-wasm is not built in public/folo-wasm/. Run scripts/build-wasm.sh (or build-wasm.ps1).' : null);
  const webgpuDisabledReason = computed(() => browserDisabledReason.get() ?? (!webgpuAvailable ? 'WebGPU is not available in this browser.' : null));
  const cpuDisabledReason = computed(() => browserDisabledReason.get());
  const fps = computed(() => { const ms = lastLatencyMs.get(); return ms && ms > 0 ? 1000 / ms : null; });
  const counterfactualChoices = computed(() => { const s = actionSpace.get(); return s ? defaultCounterfactualActions(s) : []; });
  const canSeedDataset = computed(() => {
    const dsId = datasetId.get(), ep = episodeId.get();
    return !!dsId && !!ep && episodesDatasetId.get() === dsId && episodes.get().some((e) => e.id === ep);
  });

  const selectEnv = (id: string) => { envUserPicked = true; envId.set(id); };
  const selectModel = (id: string) => { runTarget.set(null); modelId.set(id); };
  const selectRunCheckpoint = (checkpoint: WorldCheckpointKind) => {
    const cur = runTarget.peek();
    if (cur && cur.checkpoint !== checkpoint) runTarget.set({ runId: cur.runId, checkpoint });
  };

  effect(() => {
    const req = src.initialRunTarget(), key = req ? `${req.runId}:${req.checkpoint}` : null;
    if (key === appliedInitialRunKey) return;
    appliedInitialRunKey = key;
    untrack(() => { runTarget.set(req ? { ...req } : null); if (req && runOn.peek() !== 'server') runOn.set('server'); });
  });

  effect(() => { if (model.get()?.latent_space && untrack(() => runOn.get()) !== 'server') runOn.set('server'); });

  effect(() => {
    const list = src.models();
    if (!list.length) return;
    const req = src.initialModelId(), cur = untrack(() => modelId.get());
    if (req && req !== appliedInitialModelId && list.some((m) => m.id === req)) {
      appliedInitialModelId = req;
      if (!src.initialRunTarget()) runTarget.set(null);
      if (cur !== req) modelId.set(req);
    } else if (!cur || !list.some((m) => m.id === cur)) modelId.set(list[0]!.id);
  });

  effect(() => {
    const rt = runTarget.get(), r = activeRun.get(), m = model.get(), space = actionSpace.get();
    const tKey = rt ? `run:${rt.runId}:${rt.checkpoint}` : m?.id ?? null, sKey = actionSpaceKey(space);
    untrack(() => {
      if (tKey !== syncedTargetKey) { syncedTargetKey = tKey; syncedTargetHydrated = false; envUserPicked = false; }
      if (!syncedTargetHydrated) {
        const cfg = rt ? r?.config : m;
        if (cfg) { solver.set(cfg.solver); denoiseSteps.set(cfg.denoise_steps); syncedTargetHydrated = true; }
      }
      if (space && sKey !== syncedSpaceKey) {
        syncedSpaceKey = sKey;
        if (!src.envs().length && !envUserPicked) envId.set(fallbackEnvForSpace(space));
        if (space.kind === 'continuous') continuousValues.set(space.low.map((lo, i) => (lo + (space.high[i] ?? 1)) / 2));
        cfSelected.set(defaultCounterfactualActions(space).slice(0, 3).map((c) => c.id));
        cfBranches.set([]);
      }
    });
  });

  effect(() => {
    const rt = runTarget.get(), r = activeRun.get(), m = model.get(), space = actionSpace.get();
    const envList = src.envs(), dsList = src.datasets(), tKey = rt ? `run:${rt.runId}` : m?.id ?? null;
    if (!tKey || !space || !envList.length) return;
    untrack(() => {
      const curEnv = envId.get();
      if (tKey !== lastEnvTargetKey || !envList.some((e) => e.id === curEnv) || !envUserPicked) {
        const nextEnv = pickCompatibleEnvForSpace(space, rt ? r?.config.dataset_id : m?.dataset_id, envList, dsList);
        if (nextEnv && nextEnv !== curEnv) envId.set(nextEnv);
        lastEnvTargetKey = tKey;
      }
    });
  });

  effect(() => {
    const mode = runOn.get();
    untrack(() => {
      if (mode === 'server') { browser.dispose(); browserInfo.set(null); }
      else if (initMode.peek() === 'dataset') initMode.set('env');
    });
  });

  effect(() => {
    const dsList = src.datasets();
    if (!dsList.length) return untrack(() => { if (datasetId.get()) datasetId.set(''); clearEpisodes(); });
    const cur = untrack(() => datasetId.get());
    if (!cur || !dsList.some((d) => d.id === cur)) datasetId.set(dsList[0]!.id);
  });

  effect(() => {
    const dsId = datasetId.get(), mode = initMode.get();
    if (!dsId || mode !== 'dataset') {
      epLoadSeq++; episodesLoading.set(false);
      if (!dsId) clearEpisodes();
      return;
    }
    const seq = ++epLoadSeq, api = hub.api;
    let cancelled = false;
    untrack(() => { clearEpisodes(); episodesLoading.set(true); });
    void api.worldDatasetEpisodes(dsId, { limit: 30 }).then(
      (page) => {
        if (cancelled || !alive || seq !== epLoadSeq) return;
        episodes.set(page.episodes); episodesDatasetId.set(dsId); episodeId.set(page.episodes[0]?.id ?? '');
        episodeFrame.set(0); episodesLoading.set(false);
      },
      () => { if (!cancelled && alive && seq === epLoadSeq) episodesLoading.set(false); },
    );
    return () => { cancelled = true; };
  });

  async function closeServerSession() {
    const cur = session.peek();
    if (!cur) return;
    const api = sessionApi ?? hub.api;
    session.set(null); sessionApi = null;
    try { await api.deleteWorldSession(cur.id); } catch { /* ignore */ }
  }

  function currentInit(allowEnvFallback = false): WorldSessionInit | null {
    if (initMode.peek() === 'dataset') {
      if (canSeedDataset.peek()) return { kind: 'dataset_frame', dataset_id: datasetId.peek(), episode_id: episodeId.peek(), frame: episodeFrame.peek() };
      if (!allowEnvFallback) return null;
    }
    return { kind: 'env_seed', env: envId.peek() || 'arena', seed: seed.peek() };
  }

  async function startSession(): Promise<void> {
    const rt = runTarget.peek(), m = model.peek();
    const init = (rt || m) ? currentInit(true) : null;
    if (!init) return;
    const seq = ++sessionSeq, api = hub.api;
    const stale = () => !alive || seq !== sessionSeq;
    clearRollout(); busy.set(true); error.set(null); cfRunning.set(false); cfBranches.set([]); cfError.set(null);
    try {
      const mode = rt ? 'server' : runOn.peek();
      if (mode === 'server') {
        browser.dispose(); browserInfo.set(null);
        await closeServerSession();
        if (stale()) return;
        const common = { init, denoise_steps: denoiseSteps.peek(), solver: solver.peek(), seed: seed.peek(), format: 'url' as const };
        const created = await api.createWorldSession(rt ? { run_id: rt.runId, checkpoint: rt.checkpoint, ...common } : { model_id: m!.id, ...common });
        const drop = () => void api.deleteWorldSession(created.id).catch(() => {});
        if (stale()) return drop();
        let url: string | null;
        try { url = created.frame.url ? await api.worldFrameUrl(created.frame.url) : null; } catch (e) { drop(); throw e; }
        if (stale()) return drop();
        session.set(created); sessionApi = api; browserInfo.set(null);
        frame.set({ url, rgba: null, realRgba: null, width: created.frame.width, height: created.frame.height });
        stepCount.set(created.step);
      } else {
        await closeServerSession();
        if (stale()) return;
        browserInfo.set(null);
        await browser.load({
          modelId: m!.id, download: (sig) => api.worldModelWeights(m!.id, sig),
          backend: mode, solver: solver.peek(), denoiseSteps: denoiseSteps.peek(), seed: seed.peek(),
        });
        if (stale()) return;
        const rgba = browser.resetEnv(init.kind === 'env_seed' ? init.env : (envId.peek() || 'arena'), seed.peek());
        browserInfo.set(browser.info);
        const [fw, fh] = resolveWorldSize(m!.width, m!.height, m!.imgsz);
        frame.set({ url: null, rgba, realRgba: rgba, width: browser.width ?? fw, height: browser.height ?? fh });
      }
    } catch (e) { if (!stale()) error.set(e); } finally { if (!stale()) busy.set(false); }
  }

  effect(() => {
    const rt = runTarget.get();
    const id = rt ? `run:${rt.runId}:${rt.checkpoint}` : (model.get()?.id ? `model:${model.get()!.id}` : null);
    const mode = rt ? 'server' : runOn.get();
    if (!id) {
      startedKey = null;
      return untrack(() => {
        sessionSeq++; busy.set(false); cfRunning.set(false);
        browser.dispose(); browserInfo.set(null); clearRollout(); void closeServerSession();
      });
    }
    if (!(src.envsReady ? src.envsReady() : true) || !(src.datasetsReady ? src.datasetsReady() : true) || (rt && !(src.runsReady ? src.runsReady() : true))) return;
    const nextKey = `${id}::${mode}`;
    if (nextKey === startedKey) return;
    startedKey = nextKey;
    untrack(() => void startSession());
  });

  async function reset(): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const init = currentInit(false);
    if (!init) return;
    const s = session.peek();
    if (runOn.peek() !== 'server' || !s) return startSession();
    const seq = sessionSeq, api = sessionApi ?? hub.api;
    busy.set(true); error.set(null); cfBranches.set([]); cfError.set(null);
    try {
      const next = await api.resetWorldSession(s.id, { init, seed: seed.peek(), format: 'url' });
      if (!alive || seq !== sessionSeq) return;
      clearRollout(); session.set(next); stepCount.set(next.step);
      const url = next.frame.url ? await api.worldFrameUrl(next.frame.url) : null;
      if (!alive || seq !== sessionSeq) return;
      frame.set({ url, rgba: null, realRgba: null, width: next.frame.width, height: next.frame.height });
    } catch (e) { if (alive && seq === sessionSeq) error.set(e); } finally { if (alive && seq === sessionSeq) busy.set(false); }
  }

  const recordStep = (nextFrame: PlaygroundFrameState, stepNum: number, reward: number | null, done: boolean | null, latencyMs: number) => {
    frame.set(nextFrame); stepCount.set(stepNum); lastReward.set(reward); lastDone.set(done); lastLatencyMs.set(latencyMs);
    latencyHistory.set((h) => [...h, latencyMs].slice(-HISTORY_LIMIT));
    if (reward !== null) rewardHistory.set((h) => [...h, reward].slice(-HISTORY_LIMIT));
  };

  async function step(action: WorldAction): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const mode = runOn.peek();
    if (mode === 'server' && !session.peek()) return startSession();
    const seq = sessionSeq, api = sessionApi ?? hub.api;
    busy.set(true); error.set(null);
    try {
      if (mode === 'server') {
        const s = session.peek();
        if (!s) return;
        const res = await api.stepWorldSession(s.id, { action, steps: 1, solver: solver.peek(), denoise_steps: denoiseSteps.peek(), format: 'url' });
        if (!alive || seq !== sessionSeq) return;
        const url = res.frame.url ? await api.worldFrameUrl(res.frame.url) : null;
        if (!alive || seq !== sessionSeq) return;
        recordStep({ url, rgba: null, realRgba: null, width: res.frame.width, height: res.frame.height }, res.step, res.reward, res.done, res.latency_ms);
      } else {
        const res = await browser.step(action, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive || seq !== sessionSeq) return;
        recordStep({ url: null, rgba: res.rgba, realRgba: res.realRgba, width: res.width, height: res.height }, res.step, res.reward, res.done, res.latencyMs);
      }
    } catch (e) { if (alive && seq === sessionSeq) error.set(e); } finally { if (alive && seq === sessionSeq) busy.set(false); }
  }

  const toggleCounterfactual = (id: string) => cfSelected.set((prev) =>
    (prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id].slice(-3)));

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
    const seq = sessionSeq, api = sessionApi ?? hub.api, origin = stepCount.peek();
    cfRunning.set(true); cfError.set(null);
    try {
      if (runOn.peek() === 'server') {
        const s = session.peek();
        if (!s) return;
        const res = await api.rolloutWorldSession(s.id, { branches, solver: solver.peek(), denoise_steps: denoiseSteps.peek(), seed: seed.peek(), format: 'url' });
        if (!alive || seq !== sessionSeq) return;
        const views: CounterfactualBranchView[] = [];
        for (let i = 0; i < res.branches.length; i++) {
          const b = res.branches[i]!, c = active[i]!;
          const urls = await Promise.all(b.frames.map((f) => (f.url ? api.worldFrameUrl(f.url) : Promise.resolve(''))));
          if (!alive || seq !== sessionSeq) return;
          views.push({
            index: b.index, label: c.label || formatAction(space, c.action), action: c.action, frames: urls,
            cumulativeReward: b.rewards?.length ? b.rewards.reduce((a, v) => a + v, 0) : null, anyDone: !!b.dones?.some(Boolean),
          });
        }
        if (!alive || seq !== sessionSeq) return;
        cfBranches.set(views); cfOrigin.set(res.start_step); cfLatencyMs.set(res.latency_ms);
      } else {
        const res = await browser.rollout(branches, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive || seq !== sessionSeq) return;
        cfBranches.set(res.branches.map((b, i) => {
          const c = active[i]!, nums = b.rewards.filter((v): v is number => v !== null);
          return {
            index: b.index, label: c.label || formatAction(space, c.action), action: c.action,
            frames: b.frames.map((f) => rgbaToDataUrl(f.rgba, f.width, f.height)),
            cumulativeReward: nums.length ? nums.reduce((a, v) => a + v, 0) : null, anyDone: b.dones.some((d) => d === true),
          };
        }));
        cfOrigin.set(origin); cfLatencyMs.set(res.latencyMs);
      }
    } catch (e) { if (alive && seq === sessionSeq) cfError.set(e); } finally { if (alive && seq === sessionSeq) cfRunning.set(false); }
  }

  onCleanup(() => { alive = false; sessionSeq++; epLoadSeq++; void closeServerSession(); browser.dispose(); });

  return {
    modelId, model, selectModel, runTarget, activeRun, selectRunCheckpoint, activeArch, activeSize,
    activeMemoryChannels, activeLatentSpace, actionSpace, runOn, initMode, envId, selectEnv, seed, datasetId,
    episodeId, episodeFrame, episodes, episodesLoading, canSeedDataset,
    solver, denoiseSteps, keyboardActive, session, browserInfo, browserPhase: () => browser.phase,
    frame, stepCount, lastReward, lastDone, lastLatencyMs, fps, latencyHistory, rewardHistory,
    continuousValues, busy, error, browserDisabledReason, webgpuDisabledReason, cpuDisabledReason,
    counterfactualChoices, cfSelected, cfHorizon, cfRunning, cfBranches, cfOrigin, cfLatencyMs, cfError,
    startSession, reset, step, toggleCounterfactual, runCounterfactuals,
  };
}
