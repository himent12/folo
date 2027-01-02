// Interactive World Playground tab: server & browser WebGPU/CPU sessions, action controls, ODE sampler, counterfactual branching, and telemetry.
import ArrowUp from '$icons/arrow-up';
import Check from '$icons/check';
import GitBranch from '$icons/git-branch';
import Play from '$icons/play';
import RotateCcw from '$icons/rotate-ccw';
import SlidersHorizontal from '$icons/sliders-horizontal';
import Sparkles from '$icons/sparkles';
import { computed, css, effect, For, Index, onCleanup, signal, untrack } from 'fw';
import { hub, type Api } from '$lib/api/index';
import type {
  WorldAction, WorldActionSpace, WorldArch, WorldCheckpointKind, WorldDataset, WorldEnvInfo, WorldEpisodeSummary,
  WorldModel, WorldOdeSolver, WorldRun, WorldSession, WorldSessionInit,
} from '$lib/api/types';
import Sparkline from '$lib/charts/Sparkline';
import { ms, num } from '$lib/format';
import { PHASE_TEXT } from '$lib/inference/browser';
import { BrowserWorldEngine, hasBrowserWorld, hasWebGpu, type WorldInfo } from '$lib/inference/worldBrowser';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Slider from '$lib/ui/Slider';
import Stat from '$lib/ui/Stat';
import Switch from '$lib/ui/Switch';
import { WorldCaps } from './HorizonTable';
import {
  actionKeys, actionLabel, CHECKPOINT_OPTIONS, defaultCounterfactualActions, drawRgbaToCanvas, drawUrlToCanvas,
  formatAction, formatActionSpace, formatSteps, keyToDiscreteAction, resolveWorldSize, rgbaToDataUrl,
  SOLVER_OPTIONS, solverLabel, type RunCheckpointTarget,
} from './worldCanvas';

type WorldRunOn = 'server' | 'webgpu' | 'cpu';
type InitSourceMode = 'env' | 'dataset';
interface CounterfactualBranchView { index: number; label: string; action: WorldAction; frames: string[]; cumulativeReward: number | null; anyDone: boolean; }
interface PlaygroundFrameState { url: string | null; rgba: Uint8Array | null; realRgba: Uint8Array | null; width: number; height: number; }
interface PlaygroundTabProps {
  models: WorldModel[]; runs: WorldRun[]; envs: WorldEnvInfo[]; datasets: WorldDataset[];
  runsReady?: boolean; envsReady?: boolean; datasetsReady?: boolean;
  loading: boolean; error: unknown; initialModelId: string | null; initialRunTarget: RunCheckpointTarget | null;
  onRefresh: () => void; onSelectModel?: (id: string) => void; onSelectRunCheckpoint?: (checkpoint: WorldCheckpointKind) => void;
  setupAction?: JSX.Element;
}

const HISTORY_LIMIT = 30;
const EMPTY_FRAME: PlaygroundFrameState = { url: null, rgba: null, realRgba: null, width: 64, height: 64 };
const DENOISE_OPTIONS = ['1', '2', '3', '4', '8'].map((v) => ({ value: v, label: v }));
const HORIZON_OPTIONS = ['3', '4', '6'].map((v) => ({ value: v, label: `${v} steps` }));

const actionSpaceKey = (s: WorldActionSpace | null) =>
  !s ? null : s.kind === 'discrete' ? `d:${JSON.stringify(s.names)}`
    : s.kind === 'continuous' ? `c:${s.dim}:${JSON.stringify(s.names ?? [])}:${JSON.stringify(s.low)}:${JSON.stringify(s.high)}` : 'u';
const actionSpacesCompatible = (a: WorldActionSpace, b: WorldActionSpace) =>
  a.kind === b.kind && (a.kind === 'discrete' && b.kind === 'discrete' ? a.names.length === b.names.length
    : a.kind === 'continuous' && b.kind === 'continuous' ? a.dim === b.dim : true);
const fallbackEnvForSpace = (s: WorldActionSpace) =>
  (s.kind === 'continuous' ? 'drive' : s.kind === 'discrete' && s.names.length === 3 ? 'breakout' : 'arena');

function pickCompatibleEnv(space: WorldActionSpace, datasetId: string | null | undefined, envList: readonly WorldEnvInfo[], dsList: readonly WorldDataset[]): string | null {
  if (!envList.length) return null;
  const dsEnv = datasetId ? dsList.find((d) => d.id === datasetId)?.env?.trim() : undefined;
  const compat = (e: WorldEnvInfo) => actionSpacesCompatible(e.action_space, space);
  return (dsEnv ? envList.find((e) => e.id === dsEnv && compat(e))?.id : undefined)
    ?? envList.find((e) => e.id === fallbackEnvForSpace(space) && compat(e))?.id
    ?? envList.find(compat)?.id ?? envList[0]!.id;
}

export default function PlaygroundTab(props: PlaygroundTabProps) {
  const browser = new BrowserWorldEngine(), webgpuAvailable = hasWebGpu();
  const modelId = signal(''), runTarget = signal<RunCheckpointTarget | null>(untrack(() => props.initialRunTarget));
  const runOn = signal<WorldRunOn>('server'), initMode = signal<InitSourceMode>('env');
  const envId = signal('arena'), seed = signal(42), datasetId = signal(''), episodeId = signal(''), episodeFrame = signal(0);
  const episodes = signal<WorldEpisodeSummary[]>([]), episodesDatasetId = signal<string | null>(null), episodesLoading = signal(false);
  const solver = signal<WorldOdeSolver>('euler'), denoiseSteps = signal(4), keyboardActive = signal(true);
  const session = signal<WorldSession | null>(null), browserInfo = signal<WorldInfo | null>(null);
  const frameState = signal<PlaygroundFrameState>(EMPTY_FRAME), stepCount = signal(0);
  const lastReward = signal<number | null>(null), lastDone = signal<boolean | null>(null), lastLatencyMs = signal<number | null>(null);
  const latencyHistory = signal<number[]>([]), rewardHistory = signal<number[]>([]), continuousValues = signal<number[]>([0, 0]);
  const busy = signal(false), error = signal<unknown>(null);
  const cfSelected = signal<string[]>([]), cfHorizon = signal(4), cfRunning = signal(false);
  const cfBranches = signal<CounterfactualBranchView[]>([]), cfOrigin = signal(0), cfLatencyMs = signal<number | null>(null), cfError = signal<unknown>(null);
  const wasmWorldReady = signal<boolean | null>(hub.mode === 'mock' ? false : null);
  const predCanvas = signal<HTMLCanvasElement | undefined>(undefined), realCanvas = signal<HTMLCanvasElement | undefined>(undefined);
  const displayed = signal<number | null>(null), frameStatus = signal<'loading' | 'ready' | 'failed'>('loading'), retryDraw = signal(0);
  const pressing = signal<number | null>(null), frameFocused = signal(false), seedDraft = signal(String(seed.peek()));

  let alive = true, sessionSeq = 0, sessionApi: Api | null = null, epLoadSeq = 0, frameEl: HTMLDivElement | undefined;
  let appliedInitialModelId: string | null = null, appliedInitialRunKey: string | null = null;
  let syncedTargetKey: string | null = null, syncedTargetHydrated = false, syncedSpaceKey: string | null = null;
  let lastEnvTargetKey: string | null = null, envUserPicked = false, startedKey: string | null = null;

  if (hub.mode !== 'mock') void hasBrowserWorld().then((ok) => { if (alive) wasmWorldReady.set(ok); });
  const clearRollout = () => { frameState.set(EMPTY_FRAME); stepCount.set(0); lastReward.set(null); lastDone.set(null); lastLatencyMs.set(null); latencyHistory.set([]); rewardHistory.set([]); };
  const clearEpisodes = () => { episodes.set([]); episodesDatasetId.set(null); episodeId.set(''); episodeFrame.set(0); };

  const model = computed(() => props.models.find((m) => m.id === modelId.get()) ?? props.models[0] ?? null);
  const activeRun = computed(() => { const rt = runTarget.get(); return rt ? props.runs.find((r) => r.id === rt.runId) ?? null : null; });
  const activeRunDataset = computed(() => { const r = activeRun.get(); return r ? props.datasets.find((d) => d.id === r.config.dataset_id) ?? null : null; });
  const actionSpace = computed<WorldActionSpace | null>(() => (runTarget.get() ? (session.get()?.action_space ?? activeRunDataset.get()?.action_space) : model.get()?.action_space) ?? null);
  const activeArch = computed<WorldArch | null>(() => (runTarget.get() ? (session.get()?.arch ?? activeRun.get()?.config.arch) : model.get()?.arch) ?? null);
  const activeSize = computed<[number, number] | null>(() => {
    const bi = browserInfo.get(), s = session.get(), r = activeRun.get(), m = model.get();
    return bi ? [bi.width, bi.height] : s ? resolveWorldSize(s.width, s.height, s.resolution)
      : runTarget.get() && r ? resolveWorldSize(r.config.width, r.config.height, r.config.imgsz) : m ? resolveWorldSize(m.width, m.height, m.imgsz) : null;
  });
  const activeMemoryChannels = computed<number>(() => {
    const bi = browserInfo.get(), s = session.get(), r = activeRun.get();
    return (typeof bi?.memoryChannels === 'number' ? bi.memoryChannels : typeof s?.memory_channels === 'number' ? s.memory_channels : runTarget.get() && r ? r.config.memory_channels : model.get()?.memory_channels) ?? 0;
  });
  const activeLatentSpace = computed<boolean>(() => {
    const bi = browserInfo.get(), s = session.get(), r = activeRun.get();
    return typeof bi?.latentSpace === 'boolean' ? bi.latentSpace : typeof s?.latent_space === 'boolean' ? s.latent_space : runTarget.get() && r ? Boolean(r.config.vae_id) : Boolean(model.get()?.latent_space);
  });
  const browserDisabledReason = computed<string | null>(() =>
    runTarget.get() ? 'Mid-run checkpoint sessions run on the server.'
      : model.get()?.latent_space ? 'Latent-space models run on the server.'
        : hub.mode === 'mock' ? 'Browser inference requires model weights from a live server.'
          : wasmWorldReady.get() === false ? 'folo-wasm is not built in public/folo-wasm/. Run scripts/build-wasm.sh (or build-wasm.ps1).' : null);
  const webgpuDisabledReason = computed(() => browserDisabledReason.get() ?? (!webgpuAvailable ? 'WebGPU is not available in this browser.' : null));
  const fps = computed(() => { const v = lastLatencyMs.get(); return v && v > 0 ? 1000 / v : null; });
  const counterfactualChoices = computed(() => { const s = actionSpace.get(); return s ? defaultCounterfactualActions(s) : []; });
  const canSeedDataset = computed(() => { const dsId = datasetId.get(), ep = episodeId.get(); return !!dsId && !!ep && episodesDatasetId.get() === dsId && episodes.get().some((e) => e.id === ep); });

  effect(() => {
    const req = props.initialRunTarget, key = req ? `${req.runId}:${req.checkpoint}` : null;
    if (key === appliedInitialRunKey) return;
    appliedInitialRunKey = key;
    untrack(() => { runTarget.set(req ? { ...req } : null); if (req && runOn.peek() !== 'server') runOn.set('server'); });
  });
  effect(() => { if (model.get()?.latent_space && untrack(() => runOn.get()) !== 'server') runOn.set('server'); });
  effect(() => {
    const list = props.models; if (!list.length) return;
    const req = props.initialModelId, cur = untrack(() => modelId.get());
    if (req && req !== appliedInitialModelId && list.some((m) => m.id === req)) {
      appliedInitialModelId = req; if (!props.initialRunTarget) runTarget.set(null); if (cur !== req) modelId.set(req);
    } else if (!cur || !list.some((m) => m.id === cur)) modelId.set(list[0]!.id);
  });
  effect(() => {
    const rt = runTarget.get(), r = activeRun.get(), m = model.get(), space = actionSpace.get();
    const tKey = rt ? `run:${rt.runId}:${rt.checkpoint}` : m?.id ?? null, sKey = actionSpaceKey(space);
    untrack(() => {
      if (tKey !== syncedTargetKey) { syncedTargetKey = tKey; syncedTargetHydrated = false; envUserPicked = false; }
      if (!syncedTargetHydrated) { const cfg = rt ? r?.config : m; if (cfg) { solver.set(cfg.solver); denoiseSteps.set(cfg.denoise_steps); syncedTargetHydrated = true; } }
      if (space && sKey !== syncedSpaceKey) {
        syncedSpaceKey = sKey;
        if (!props.envs.length && !envUserPicked) envId.set(fallbackEnvForSpace(space));
        if (space.kind === 'continuous') continuousValues.set(space.low.map((lo, i) => (lo + (space.high[i] ?? 1)) / 2));
        cfSelected.set(defaultCounterfactualActions(space).slice(0, 3).map((c) => c.id)); cfBranches.set([]);
      }
    });
  });
  effect(() => {
    const rt = runTarget.get(), r = activeRun.get(), m = model.get(), space = actionSpace.get(), envList = props.envs, dsList = props.datasets;
    const tKey = rt ? `run:${rt.runId}` : m?.id ?? null;
    if (!tKey || !space || !envList.length) return;
    untrack(() => {
      const curEnv = envId.get();
      if (tKey !== lastEnvTargetKey || !envList.some((e) => e.id === curEnv) || !envUserPicked) {
        const nextEnv = pickCompatibleEnv(space, rt ? r?.config.dataset_id : m?.dataset_id, envList, dsList);
        if (nextEnv && nextEnv !== curEnv) envId.set(nextEnv);
        lastEnvTargetKey = tKey;
      }
    });
  });
  effect(() => { const mode = runOn.get(); untrack(() => { if (mode === 'server') { browser.dispose(); browserInfo.set(null); } else if (initMode.peek() === 'dataset') initMode.set('env'); }); });
  effect(() => {
    const dsList = props.datasets;
    if (!dsList.length) return untrack(() => { if (datasetId.get()) datasetId.set(''); clearEpisodes(); });
    const cur = untrack(() => datasetId.get());
    if (!cur || !dsList.some((d) => d.id === cur)) datasetId.set(dsList[0]!.id);
  });
  effect(() => {
    const dsId = datasetId.get(), mode = initMode.get();
    if (!dsId || mode !== 'dataset') { epLoadSeq++; episodesLoading.set(false); if (!dsId) clearEpisodes(); return; }
    const seq = ++epLoadSeq, api = hub.api; let cancelled = false;
    untrack(() => { clearEpisodes(); episodesLoading.set(true); });
    void api.worldDatasetEpisodes(dsId, { limit: 30 }).then(
      (page) => { if (!cancelled && alive && seq === epLoadSeq) { episodes.set(page.episodes); episodesDatasetId.set(dsId); episodeId.set(page.episodes[0]?.id ?? ''); episodeFrame.set(0); episodesLoading.set(false); } },
      () => { if (!cancelled && alive && seq === epLoadSeq) episodesLoading.set(false); },
    );
    return () => { cancelled = true; };
  });

  async function closeServerSession() {
    const cur = session.peek(); if (!cur) return;
    const api = sessionApi ?? hub.api; session.set(null); sessionApi = null;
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
    const rt = runTarget.peek(), m = model.peek(), init = (rt || m) ? currentInit(true) : null;
    if (!init) return;
    const seq = ++sessionSeq, api = hub.api, stale = () => !alive || seq !== sessionSeq;
    clearRollout(); busy.set(true); error.set(null); cfRunning.set(false); cfBranches.set([]); cfError.set(null);
    try {
      const mode = rt ? 'server' : runOn.peek();
      if (mode === 'server') {
        browser.dispose(); browserInfo.set(null); await closeServerSession(); if (stale()) return;
        const common = { init, denoise_steps: denoiseSteps.peek(), solver: solver.peek(), seed: seed.peek(), format: 'url' as const };
        const created = await api.createWorldSession(rt ? { run_id: rt.runId, checkpoint: rt.checkpoint, ...common } : { model_id: m!.id, ...common });
        const drop = () => void api.deleteWorldSession(created.id).catch(() => {});
        if (stale()) return drop();
        let url: string | null;
        try { url = created.frame.url ? await api.worldFrameUrl(created.frame.url) : null; } catch (e) { drop(); throw e; }
        if (stale()) return drop();
        session.set(created); sessionApi = api; browserInfo.set(null);
        frameState.set({ url, rgba: null, realRgba: null, width: created.frame.width, height: created.frame.height }); stepCount.set(created.step);
      } else {
        await closeServerSession(); if (stale()) return;
        browserInfo.set(null);
        await browser.load({ modelId: m!.id, download: (sig) => api.worldModelWeights(m!.id, sig), backend: mode, solver: solver.peek(), denoiseSteps: denoiseSteps.peek(), seed: seed.peek() });
        if (stale()) return;
        const rgba = browser.resetEnv(init.kind === 'env_seed' ? init.env : (envId.peek() || 'arena'), seed.peek()), [fw, fh] = resolveWorldSize(m!.width, m!.height, m!.imgsz);
        browserInfo.set(browser.info); frameState.set({ url: null, rgba, realRgba: rgba, width: browser.width ?? fw, height: browser.height ?? fh });
      }
    } catch (e) { if (!stale()) error.set(e); } finally { if (!stale()) busy.set(false); }
  }
  effect(() => {
    const rt = runTarget.get(), id = rt ? `run:${rt.runId}:${rt.checkpoint}` : (model.get()?.id ? `model:${model.get()!.id}` : null), mode = rt ? 'server' : runOn.get();
    if (!id) { startedKey = null; return untrack(() => { sessionSeq++; busy.set(false); cfRunning.set(false); browser.dispose(); browserInfo.set(null); clearRollout(); void closeServerSession(); }); }
    if ((props.envsReady === false) || (props.datasetsReady === false) || (rt && props.runsReady === false)) return;
    const nextKey = `${id}::${mode}`;
    if (nextKey === startedKey) return;
    startedKey = nextKey; untrack(() => void startSession());
  });
  async function reset(): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const init = currentInit(false); if (!init) return;
    const s = session.peek();
    if (runOn.peek() !== 'server' || !s) return startSession();
    const seq = sessionSeq, api = sessionApi ?? hub.api;
    busy.set(true); error.set(null); cfBranches.set([]); cfError.set(null);
    try {
      const next = await api.resetWorldSession(s.id, { init, seed: seed.peek(), format: 'url' });
      if (!alive || seq !== sessionSeq) return;
      clearRollout(); session.set(next); stepCount.set(next.step);
      const url = next.frame.url ? await api.worldFrameUrl(next.frame.url) : null;
      if (alive && seq === sessionSeq) frameState.set({ url, rgba: null, realRgba: null, width: next.frame.width, height: next.frame.height });
    } catch (e) { if (alive && seq === sessionSeq) error.set(e); } finally { if (alive && seq === sessionSeq) busy.set(false); }
  }
  const recordStep = (nextFrame: PlaygroundFrameState, stepNum: number, reward: number | null, done: boolean | null, latencyMs: number) => {
    frameState.set(nextFrame); stepCount.set(stepNum); lastReward.set(reward); lastDone.set(done); lastLatencyMs.set(latencyMs);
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
        const s = session.peek(); if (!s) return;
        const res = await api.stepWorldSession(s.id, { action, steps: 1, solver: solver.peek(), denoise_steps: denoiseSteps.peek(), format: 'url' });
        if (!alive || seq !== sessionSeq) return;
        const url = res.frame.url ? await api.worldFrameUrl(res.frame.url) : null;
        if (alive && seq === sessionSeq) recordStep({ url, rgba: null, realRgba: null, width: res.frame.width, height: res.frame.height }, res.step, res.reward, res.done, res.latency_ms);
      } else {
        const res = await browser.step(action, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (alive && seq === sessionSeq) recordStep({ url: null, rgba: res.rgba, realRgba: res.realRgba, width: res.width, height: res.height }, res.step, res.reward, res.done, res.latencyMs);
      }
    } catch (e) { if (alive && seq === sessionSeq) error.set(e); } finally { if (alive && seq === sessionSeq) busy.set(false); }
  }
  const toggleCounterfactual = (id: string) => cfSelected.set((prev) => (prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id].slice(-3)));
  async function runCounterfactuals(): Promise<void> {
    if (busy.peek() || cfRunning.peek()) return;
    const space = actionSpace.peek(); if (!space) return;
    const choices = counterfactualChoices.peek(), picked = choices.filter((c) => cfSelected.peek().includes(c.id)), active = picked.length ? picked : choices.slice(0, 2);
    if (!active.length) return;
    const horizon = Math.max(1, Math.min(8, cfHorizon.peek())), branches = active.map((c) => Array.from({ length: horizon }, () => c.action));
    const seq = sessionSeq, api = sessionApi ?? hub.api, origin = stepCount.peek();
    cfRunning.set(true); cfError.set(null);
    try {
      if (runOn.peek() === 'server') {
        const s = session.peek(); if (!s) return;
        const res = await api.rolloutWorldSession(s.id, { branches, solver: solver.peek(), denoise_steps: denoiseSteps.peek(), seed: seed.peek(), format: 'url' });
        if (!alive || seq !== sessionSeq) return;
        const views: CounterfactualBranchView[] = [];
        for (let i = 0; i < res.branches.length; i++) {
          const b = res.branches[i]!, c = active[i]!;
          const urls = await Promise.all(b.frames.map((f) => (f.url ? api.worldFrameUrl(f.url) : Promise.resolve(''))));
          if (!alive || seq !== sessionSeq) return;
          views.push({ index: b.index, label: c.label || formatAction(space, c.action), action: c.action, frames: urls, cumulativeReward: b.rewards?.length ? b.rewards.reduce((a, v) => a + v, 0) : null, anyDone: !!b.dones?.some(Boolean) });
        }
        if (alive && seq === sessionSeq) { cfBranches.set(views); cfOrigin.set(res.start_step); cfLatencyMs.set(res.latency_ms); }
      } else {
        const res = await browser.rollout(branches, { solver: solver.peek(), denoiseSteps: denoiseSteps.peek() });
        if (!alive || seq !== sessionSeq) return;
        cfBranches.set(res.branches.map((b, i) => {
          const c = active[i]!, nums = b.rewards.filter((v): v is number => v !== null);
          return { index: b.index, label: c.label || formatAction(space, c.action), action: c.action, frames: b.frames.map((f) => rgbaToDataUrl(f.rgba, f.width, f.height)), cumulativeReward: nums.length ? nums.reduce((a, v) => a + v, 0) : null, anyDone: b.dones.some((d) => d === true) };
        }));
        cfOrigin.set(origin); cfLatencyMs.set(res.latencyMs);
      }
    } catch (e) { if (alive && seq === sessionSeq) cfError.set(e); } finally { if (alive && seq === sessionSeq) cfRunning.set(false); }
  }
  onCleanup(() => { alive = false; sessionSeq++; epLoadSeq++; void closeServerSession(); browser.dispose(); });

  effect(() => {
    retryDraw.get();
    const canvas = predCanvas.get(); if (!canvas) return;
    const f = frameState.get(), stp = stepCount.get(), real = f.realRgba ? realCanvas.get() : undefined;
    if (stp === 0 || (!f.url && !f.rgba)) { displayed.set(null); canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height); }
    const finish = (ok: boolean) => { if (ok) displayed.set(stp); frameStatus.set(ok ? 'ready' : 'failed'); };
    if (f.rgba) {
      if (f.realRgba && !real) return;
      finish(drawRgbaToCanvas(canvas, f.rgba, f.width, f.height) && (!f.realRgba || drawRgbaToCanvas(real!, f.realRgba, f.width, f.height)));
    } else if (f.url) {
      frameStatus.set('loading');
      const request = new AbortController(); onCleanup(() => request.abort());
      void drawUrlToCanvas(canvas, f.url, f.width, f.height, request.signal).then((ok) => { if (!request.signal.aborted) finish(ok); });
    } else frameStatus.set(busy.get() ? 'loading' : 'failed');
  });

  const frameTitle = computed(() => frameStatus.get() === 'ready' ? 'Live frame' : displayed.get() != null ? 'Previous frame' : frameStatus.get() === 'loading' ? 'Loading frame' : 'Frame unavailable');
  const frameLabel = computed(() => (displayed.get() === null ? frameTitle.get() : `World frame at step ${displayed.get()}`));
  const keys = computed(() => { const s = actionSpace.get(); return s?.kind === 'discrete' ? actionKeys(s.names) : []; });
  const directional = computed(() => keys.get().length > 1 && keys.get().every((k) => k.slot));
  async function stepDiscrete(index: number) { if (busy.peek() || cfRunning.peek()) return; pressing.set(index); try { await step(index); } finally { pressing.set(null); } }

  const keyboardEnabled = computed(() => keyboardActive.get() && actionSpace.get()?.kind === 'discrete');
  const retryFrame = () => { frameEl?.focus({ preventScroll: true }); retryDraw.set((n) => n + 1); };
  function frameKey(e: KeyboardEvent) {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.isComposing || !keyboardEnabled.peek() || document.activeElement !== frameEl || e.target !== frameEl) return;
    if (e.key === 'Escape') { e.preventDefault(); document.getElementById('world-keyboard-controls')?.focus(); return; }
    const sp = actionSpace.peek(), idx = sp?.kind === 'discrete' ? keyToDiscreteAction(e.key, sp.names) : null;
    if (idx !== null) { e.preventDefault(); void stepDiscrete(idx); }
  }
  function showSettings() {
    const h = document.getElementById('world-session-title');
    if (h) { h.tabIndex = -1; h.focus({ preventScroll: true }); document.getElementById('world-session')?.scrollIntoView({ block: 'start' }); }
  }

  const targetName = computed(() => (runTarget.get() ? (activeRun.get()?.name ?? runTarget.get()!.runId) : model.get()?.name));
  const locked = computed(() => busy.get() || cfRunning.get());
  const validSeed = computed(() => /^\d+$/.test(seedDraft.get()) && Number.isSafeInteger(Number(seedDraft.get())));
  const canReset = computed(() => !locked.get() && (initMode.get() === 'dataset' ? canSeedDataset.get() : validSeed.get()));
  const editSeed = (raw: string) => { seedDraft.set(raw); if (validSeed.peek()) seed.set(Number(raw)); };
  const modelOptions = computed(() => props.models.map((m) => ({ value: m.id, label: m.name })));
  const envOptions = computed(() => props.envs.map((e) => ({ value: e.id, label: e.name })));
  const datasetOptions = computed(() => props.datasets.map((d) => ({ value: d.id, label: d.name })));
  const episodeOptions = computed(() => episodes.get().map((ep) => ({ value: ep.id, label: `${ep.id} (${ep.split} · ${ep.frames}f)` })));
  const hasRealSplit = computed(() => frameState.get().realRgba !== null);
  const phaseNote = computed(() => { const ph = browser.phase; return runOn.get() !== 'server' && ph !== 'idle' && ph !== 'ready' ? PHASE_TEXT[ph] : null; });
  const stageMeta = computed(() => { const sz = activeSize.get(); return sz ? `${sz[0]}×${sz[1]}` : undefined; });
  const frameAspect = computed(() => `${frameState.get().width} / ${frameState.get().height}`);
  const hasTarget = computed(() => props.models.length > 0 || runTarget.get() !== null);
  const runHasBothCkpts = computed(() => Boolean(activeRun.get()?.has_best && activeRun.get()?.has_checkpoint));

  return (
    <div class="world-pg" data-world-tab="playground">
      {props.error && !hasTarget.get() ? <Panel pad="none"><ErrorState error={props.error} title="Could not load world models" retry={props.onRefresh} /></Panel>
        : props.loading && !hasTarget.get() ? <Panel><p class="muted-note">Loading world models…</p></Panel>
          : !hasTarget.get() ? <Panel pad="none"><EmptyState icon={Sparkles} title="No world models available" description={props.datasets.length ? 'Train a world model on one of your episode datasets, then try it here.' : 'Generate a dataset of episodes, then train a world model to try here.'} actions={props.setupAction} /></Panel> : (
            <>
              <div class="pg-grid">
                <Panel id="world-stage" title={frameTitle.get()} meta={stageMeta.get()} pad="none" actions={() => <Button size="sm" icon={RotateCcw} disabled={!canReset.get()} onclick={() => void reset()}>Reset</Button>}>
                  <div class="stage-content">
                    {error.get() ? <ErrorState compact error={error.get()} title="World session failed" retry={() => void startSession()} /> : null}
                    {phaseNote.get() ? <p class="phase-note">{phaseNote.get()}</p> : null}
                    {frameStatus.get() === 'failed' && !error.get() ? (
                      <div class="frame-warning">
                        <span role="status">Could not display step {stepCount.get()}.{displayed.get() != null ? ` Showing step ${displayed.get()}.` : ''}</span>
                        {frameState.get().url || frameState.get().rgba ? <Button size="sm" icon={RotateCcw} disabled={locked.get()} onclick={retryFrame}>Retry frame</Button> : <span>Reset the session to load a new frame.</span>}
                      </div>
                    ) : null}
                    <button type="button" class="settings-jump" aria-controls="world-session" onclick={showSettings}><span class="current-model">{targetName.get()}</span><SlidersHorizontal aria-hidden="true" size={16} />Session settings</button>
                    <div class="stage">
                      <div class="canvas-well" class:split={hasRealSplit.get()} role="group" aria-label="Simulation frame" aria-describedby={keyboardEnabled.get() ? 'world-key-hint' : undefined} tabindex={keyboardEnabled.get() ? 0 : -1} ref={(el) => (frameEl = el)} onfocus={() => frameFocused.set(true)} onblur={() => frameFocused.set(false)} onkeydown={frameKey}>
                        {hasRealSplit.get() ? (
                          <>
                            <figure class="frame-box"><canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={realCanvas} role="img" aria-label={`Real environment · ${frameLabel.get()}`} /><figcaption>Real environment</figcaption></figure>
                            <figure class="frame-box"><canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={predCanvas} role="img" aria-label={`Prediction · ${frameLabel.get()}`} /><figcaption>World model</figcaption></figure>
                          </>
                        ) : <figure class="frame-box"><canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={predCanvas} role="img" aria-label={frameLabel.get()} /></figure>}
                      </div>
                      <div class="controller">
                        <div class="control-title"><h3>Actions</h3>{actionSpace.get() ? <span>{formatActionSpace(actionSpace.get()!)}</span> : null}</div>
                        {actionSpace.get()?.kind === 'discrete' ? (
                          <>
                            <div class="action-grid" class:directional={directional.get()} role="group" aria-label="Discrete actions">
                              <For each={keys.get()} key={(k) => k.index}>{(k) => (
                                <button type="button" class="act-btn" class:pressed={pressing.get() === k().index} data-slot={k().slot} style:grid-row={directional.get() ? String(k().row) : undefined} disabled={locked.get() && pressing.get() === null} aria-disabled={locked.get()} onclick={() => void stepDiscrete(k().index)}>
                                  {k().slot && k().slot !== 'center' ? <ArrowUp size={18} aria-hidden="true" /> : null}<span class="act-name">{k().name}</span>{k().hint && keyboardActive.get() ? <kbd>{k().hint}</kbd> : null}
                                </button>
                              )}</For>
                            </div>
                            <div class="kbd-toggle">
                              <Switch id="world-keyboard-controls" label="Keyboard controls" checked={keyboardActive.get()} onchange={(enabled) => { keyboardActive.set(enabled); if (enabled) queueMicrotask(() => frameEl?.focus()); }} />
                              {keyboardEnabled.get() ? <span id="world-key-hint" class:active={frameFocused.get()}>{frameFocused.get() ? 'Keys active · Esc to release' : 'Focus the frame to use keys'}</span> : null}
                            </div>
                          </>
                        ) : actionSpace.get()?.kind === 'continuous' ? (
                          <div class="cont-controls">
                            <Index each={Array.from({ length: (actionSpace.get() as { kind: 'continuous'; dim: number }).dim }, (_, i) => i)}>{(axisIdx) => {
                              const sp = () => actionSpace.get() as { kind: 'continuous'; dim: number; names?: string[]; low: number[]; high: number[] }, i = axisIdx();
                              return <Slider label={sp().names?.[i] ?? `Axis ${i}`} min={sp().low[i] ?? -1} max={sp().high[i] ?? 1} step={0.05} value={continuousValues.get()[i] ?? 0} oninput={(v) => { const next = [...continuousValues.peek()]; next[i] = v; continuousValues.set(next); }} />;
                            }}</Index>
                            <Button variant="primary" icon={Play} disabled={locked.get()} onclick={() => void step([...continuousValues.peek()])}>Step action</Button>
                          </div>
                        ) : <p class="muted-note">Unknown action space.</p>}
                      </div>
                    </div>
                  </div>
                  <div class="telemetry">
                    <KpiStrip flush label="Live rollout telemetry">
                      <Stat size="sm" label="Step" value={num(stepCount.get())} sub={lastDone.get() === null ? 'Done —' : lastDone.get() ? 'Done · Yes' : 'Done · No'} />
                      <Stat size="sm" label="Est. steps/s" value={fps.get() !== null ? num(fps.get(), 1) : '—'} />
                      <Stat size="sm" label="Latency" value={lastLatencyMs.get() !== null ? num(lastLatencyMs.get(), 1) : '—'} unit={lastLatencyMs.get() !== null ? 'ms' : undefined} sub={() => <Sparkline values={latencyHistory.get()} width={88} height={16} color="var(--chart-1)" />} />
                      <Stat size="sm" label="Reward" value={lastReward.get() !== null ? num(lastReward.get(), 3) : '—'} sub={() => <Sparkline values={rewardHistory.get()} width={88} height={16} color="var(--chart-2)" />} />
                    </KpiStrip>
                  </div>
                </Panel>
                <Panel title="Session settings" id="world-session" actions={() => <button type="button" class="frame-jump" aria-controls="world-stage" onclick={() => { frameEl?.focus({ preventScroll: true }); document.getElementById('world-stage')?.scrollIntoView({ block: 'start' }); }}><ArrowUp size={16} aria-hidden="true" />Back to frame</button>}>
                  <div class="rail-stack">
                    {runTarget.get() ? (
                      <div class="run-ckpt-banner" data-playground-run-target>
                        <div class="run-ckpt-head"><Badge tone="accent">{`${runTarget.get()!.checkpoint} checkpoint`}</Badge><span class="run-ckpt-name">{activeRun.get()?.name ?? runTarget.get()!.runId}</span></div>
                        {runHasBothCkpts.get() ? <Segmented<WorldCheckpointKind> wrap label="Active run checkpoint" size="sm" value={runTarget.get()!.checkpoint} onchange={(v) => { const cur = runTarget.peek(); if (cur && cur.checkpoint !== v) runTarget.set({ runId: cur.runId, checkpoint: v }); props.onSelectRunCheckpoint?.(v); }} options={CHECKPOINT_OPTIONS} /> : null}
                      </div>
                    ) : null}
                    {props.models.length > 0 ? (
                      <Field label="World model" for="world-model-select">
                        <Select id="world-model-select" label="World model" value={runTarget.get() ? '' : modelId.get()} options={runTarget.get() ? [{ value: '', label: `Run: ${activeRun.get()?.name ?? runTarget.get()!.runId} (${runTarget.get()!.checkpoint})` }, ...modelOptions.get()] : modelOptions.get()} onchange={(v) => { if (!v) return; runTarget.set(null); modelId.set(v); props.onSelectModel?.(v); }} />
                      </Field>
                    ) : null}
                    <div class="model-facts">{activeArch.get() ? <Ident value={activeArch.get()!} /> : null}<span>{`${solverLabel(solver.get())} · ${formatSteps(denoiseSteps.get())}`}</span><WorldCaps mem={activeMemoryChannels.get()} latent={activeLatentSpace.get()} /></div>
                    <Field label="Run on" hint={webgpuDisabledReason.get() ?? undefined}>
                      <Segmented<WorldRunOn> wrap label="Where to run world model inference" value={runOn.get()} onchange={(v) => runOn.set(v)} options={[{ value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU', disabled: !!webgpuDisabledReason.get(), tip: webgpuDisabledReason.get() ?? undefined }, { value: 'cpu', label: 'CPU', disabled: !!browserDisabledReason.get(), tip: browserDisabledReason.get() ?? undefined }]} />
                    </Field>
                    <Field label="Start from">
                      <div class="init-stack">
                        <Segmented<InitSourceMode> wrap label="Session initial state source" size="sm" value={initMode.get()} onchange={(v) => initMode.set(v)} options={[{ value: 'env', label: 'Environment' }, { value: 'dataset', label: 'Dataset frame', disabled: props.datasets.length === 0 || runOn.get() !== 'server', tip: runOn.get() !== 'server' ? 'Dataset frame seeding runs on the server.' : props.datasets.length === 0 ? 'No world datasets registered.' : undefined }]} />
                        {initMode.get() === 'env' ? (
                          <div class="init-row">
                            <Select id="world-env-select" size="sm" label="Environment" value={envId.get()} options={envOptions.get()} onchange={(v) => { envUserPicked = true; envId.set(v); }} />
                            <Input suffix="seed" size="sm" type="number" aria-label="Seed" min={0} max={Number.MAX_SAFE_INTEGER} step={1} value={seedDraft.get()} invalid={!validSeed.get()} aria-describedby={validSeed.get() ? undefined : 'world-seed-error'} oninput={(e) => editSeed((e.currentTarget as HTMLInputElement).value)} />
                            <Button size="sm" disabled={!canReset.get()} onclick={() => void reset()}>Apply</Button>
                            {!validSeed.get() ? <p id="world-seed-error" class="seed-error" role="alert">Use a whole number from 0 to {num(Number.MAX_SAFE_INTEGER)}.</p> : null}
                          </div>
                        ) : (
                          <div class="init-ds">
                            <Select id="world-init-ds" size="sm" label="World dataset" value={datasetId.get()} options={datasetOptions.get()} onchange={(v) => datasetId.set(v)} />
                            <div class="init-row"><Select id="world-init-ep" size="sm" label="Episode" value={episodeId.get()} options={episodeOptions.get()} disabled={episodesLoading.get() || !episodeOptions.get().length} onchange={(v) => episodeId.set(v)} /><Button size="sm" disabled={locked.get() || !canSeedDataset.get()} onclick={() => void reset()}>Seed</Button></div>
                          </div>
                        )}
                      </div>
                    </Field>
                    <div class="sampler">
                      <Field label="ODE solver"><Segmented<WorldOdeSolver> wrap label="ODE integrator" size="sm" value={solver.get()} onchange={(v) => solver.set(v)} options={SOLVER_OPTIONS} /></Field>
                      <Field label="Denoise steps"><Segmented<string> wrap label="Denoising steps per frame" size="sm" value={String(denoiseSteps.get())} onchange={(v) => denoiseSteps.set(Number(v))} options={DENOISE_OPTIONS} /></Field>
                    </div>
                  </div>
                </Panel>
              </div>
              <Panel title="Counterfactual branches" meta={cfBranches.get().length && cfLatencyMs.get() !== null ? `From step ${num(cfOrigin.get())} · ${ms(cfLatencyMs.get())}` : undefined}>
                <div class="cf-body">
                  <div class="cf-tools">
                    <div class="cf-picker" role="group" aria-label="Candidate counterfactual actions">
                      <span class="cf-label">Actions</span>
                      <For each={counterfactualChoices.get()} key={(c) => c.id}>{(c) => {
                        const active = () => cfSelected.get().includes(c().id);
                        return <button type="button" class="cf-chip" class:on={active()} aria-pressed={active()} onclick={() => toggleCounterfactual(c().id)}><Check size={14} aria-hidden="true" /><span>{actionLabel(c().label)}</span></button>;
                      }}</For>
                    </div>
                    <div class="cf-head-acts">
                      <Segmented<string> wrap label="Counterfactual rollout horizon" value={String(cfHorizon.get())} onchange={(v) => cfHorizon.set(Number(v))} options={HORIZON_OPTIONS} />
                      <Button variant={actionSpace.get()?.kind === 'continuous' ? 'secondary' : 'primary'} icon={GitBranch} loading={cfRunning.get()} disabled={locked.get() || !counterfactualChoices.get().length} onclick={() => void runCounterfactuals()}>Compare branches</Button>
                    </div>
                  </div>
                  <p class="cf-hint">Pick up to three actions. Each branch repeats one action and leaves the live session unchanged.</p>
                  {cfError.get() ? <ErrorState compact error={cfError.get()} title="Counterfactual rollout failed" retry={() => void runCounterfactuals()} /> : null}
                  {cfBranches.get().length ? (
                    <div class="cf-branches" data-counterfactual-branches style={{ '--frames': Math.max(1, ...cfBranches.get().map((b) => b.frames.length)) }}>
                      <For each={cfBranches.get()} key={(b) => b.index}>{(b) => (
                        <div class="cf-branch">
                          <div class="cf-branch-head"><span class="cf-branch-name">{actionLabel(b().label)}</span><span class="branch-stats num">{`${formatSteps(b().frames.length)} · ${b().cumulativeReward !== null ? `Total reward ${num(b().cumulativeReward, 2)}` : 'No reward head'}`}</span>{b().anyDone ? <Badge tone="warning">Terminal</Badge> : null}</div>
                          <div class="cf-strip">
                            <Index each={b().frames}>{(url, idx) => <figure class="cf-frame">{url() ? <img style:aspect-ratio={frameAspect.get()} src={url()} alt={`${b().label} step ${idx + 1}`} /> : <div class="cf-blank" style:aspect-ratio={frameAspect.get()} />}<figcaption class="num">{`t+${idx + 1}`}</figcaption></figure>}</Index>
                          </div>
                        </div>
                      )}</For>
                    </div>
                  ) : null}
                </div>
              </Panel>
            </>
          )}
    </div>
  );
}

css`
  .world-pg, .rail-stack, .sampler, .cf-body { display: flex; flex-direction: column; gap: var(--space-3); min-width: 0; }
  .world-pg { gap: var(--space-4); overflow-wrap: anywhere; }
  .pg-grid { display: grid; grid-template-columns: minmax(0, 2fr) minmax(308px, 1fr); gap: var(--space-4); }
  .settings-jump, .frame-jump { display: none; }
  .stage-content { flex: 1; display: flex; flex-direction: column; container-type: inline-size; }
  .stage { flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) clamp(232px, 36%, 300px); }
  .canvas-well { display: grid; place-items: center; padding: var(--space-4); background: var(--bg-inset); }
  .canvas-well[tabindex='0'] { cursor: pointer; }
  .canvas-well:focus { outline: 2px solid var(--accent-line); outline-offset: -2px; }
  .canvas-well.split { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2); }
  .frame-box { display: grid; justify-items: center; gap: var(--space-2); width: 100%; min-width: 0; }
  .pixel-canvas { width: 100%; max-height: 420px; object-fit: contain; image-rendering: pixelated; }
  .phase-note { padding: var(--space-3) var(--space-4); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .frame-warning { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-2); padding: var(--space-2) var(--space-4); background: var(--bg-inset); color: var(--text-primary); font-size: var(--type-sm-size); }
  figcaption, .muted-note, .cf-hint, .branch-stats { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .controller { display: flex; flex-direction: column; justify-content: center; padding: var(--space-4); gap: var(--space-4); border-left: 1px solid var(--line-subtle); }
  .control-title, .model-facts, .run-ckpt-head { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .control-title h3 { font-size: var(--type-md-size); font-weight: var(--weight-semibold); color: var(--text-primary); }
  .action-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 80px), 1fr)); gap: var(--space-2); margin: auto 0; }
  .action-grid.directional { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .directional .act-btn { grid-column: 2; }
  .directional [data-slot$="left"] { grid-column: 1; }
  .directional [data-slot$="right"] { grid-column: 3; }
  .act-btn { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: var(--space-1); padding: var(--space-2) var(--space-1); min-height: 64px; background: var(--bg-raised); border: 1px solid var(--line-default); border-radius: var(--radius-md); box-shadow: inset 0 -2px var(--line-subtle), var(--shadow-sm); touch-action: manipulation; user-select: none; }
  .act-btn :global(svg) { flex-shrink: 0; }
  [data-slot="left"] :global(svg) { rotate: -90deg; }
  [data-slot="right"] :global(svg) { rotate: 90deg; }
  [data-slot="down"] :global(svg) { rotate: 180deg; }
  [data-slot="up_left"] :global(svg) { rotate: -45deg; }
  [data-slot="up_right"] :global(svg) { rotate: 45deg; }
  [data-slot="down_left"] :global(svg) { rotate: -135deg; }
  [data-slot="down_right"] :global(svg) { rotate: 135deg; }
  .act-name { order: 1; width: 100%; font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .act-name::first-letter, .cf-chip span::first-letter, .cf-branch-name::first-letter { text-transform: uppercase; }
  .act-btn kbd { font: inherit; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .act-btn[data-slot="center"] .act-name { order: -1; }
  .act-btn:disabled { color: var(--text-disabled); }
  .act-btn:active, .act-btn.pressed { background: var(--accent-muted); border-color: var(--accent-line); box-shadow: none; }
  #world-key-hint { display: block; font-size: var(--type-sm-size); color: var(--text-tertiary); margin-top: var(--space-1); }
  #world-key-hint.active { color: var(--accent-text); }
  .kbd-toggle { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .cont-controls { display: grid; gap: var(--space-4); }
  .telemetry { --kpi-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid var(--line-subtle); border-radius: 0 0 var(--radius-lg) var(--radius-lg); overflow: hidden; }
  .telemetry :global(svg) { max-width: 100%; }
  .model-facts { margin-top: calc(-1 * var(--space-1)); }
  .run-ckpt-banner { display: grid; gap: var(--space-2); }
  .run-ckpt-name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .rail-stack :global(.seg) { width: 100%; }
  .rail-stack :global(.seg > :is(button, .tip)), .rail-stack :global(.tip > button) { flex: 1 1 auto; }
  .sampler { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .init-stack, .init-ds { display: grid; gap: var(--space-2); grid-template-columns: minmax(0, 1fr); }
  .seed-error { grid-column: 1 / -1; font-size: var(--type-sm-size); color: var(--danger-text); }
  .init-row { display: grid; grid-template-columns: minmax(0, 1fr) 96px auto; gap: var(--space-2); align-items: center; }
  .init-ds .init-row { grid-template-columns: minmax(0, 1fr) auto; }
  .cf-tools, .cf-head-acts, .cf-picker { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; min-width: 0; }
  .cf-tools { justify-content: space-between; gap: var(--space-3); }
  .cf-label { color: var(--text-secondary); font-weight: var(--weight-medium); }
  .cf-chip { display: flex; align-items: center; justify-content: center; gap: var(--space-1); min-height: var(--control-md); min-width: 64px; padding: var(--space-1) var(--space-2); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-inset); color: var(--text-secondary); font-size: var(--type-sm-size); }
  .cf-chip:not(.on) :global(svg) { visibility: hidden; }
  .cf-chip.on { background: var(--bg-active); border-color: var(--line-strong); color: var(--text-primary); font-weight: var(--weight-medium); }
  .cf-branches { display: grid; gap: var(--space-3); }
  .cf-branch { display: grid; grid-template-columns: 160px minmax(0, 1fr); gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); align-items: center; }
  .cf-branch-head { display: flex; flex-direction: column; align-items: start; gap: var(--space-1); }
  .cf-branch-name { font-size: var(--type-md-size); font-weight: var(--weight-semibold); }
  .cf-strip { display: grid; grid-template-columns: repeat(var(--frames), minmax(0, 1fr)); gap: var(--space-2); }
  .cf-frame { display: grid; justify-items: center; gap: var(--space-1); min-width: 0; }
  .cf-frame img, .cf-blank { width: 100%; max-height: 160px; object-fit: contain; image-rendering: pixelated; border-radius: var(--radius-sm); background: var(--bg-inset); }
  @media (hover: hover) { .act-btn:hover:not(:disabled), .cf-chip:hover { border-color: var(--line-control-hover); } }
  @media (pointer: coarse) { .world-pg :global(.btn), .cf-chip, .kbd-toggle :global(.switch) { min-height: 44px; } .rail-stack :global(.seg button) { padding-inline: var(--space-2); } }
  @media (max-width: 1023px) {
    .pg-grid { grid-template-columns: minmax(0, 1fr); }
    .settings-jump { display: flex; align-items: center; min-height: 44px; padding: var(--space-2) var(--space-3); gap: var(--space-2); border-bottom: 1px solid var(--line-subtle); color: var(--text-primary); font-weight: var(--weight-medium); }
    .frame-jump { display: inline-flex; align-items: center; min-height: 44px; gap: var(--space-1); padding: 0 var(--space-2); color: var(--text-secondary); font-size: var(--type-sm-size); border-radius: var(--radius-sm); }
    .settings-jump:hover, .frame-jump:hover { background: var(--bg-hover); color: var(--text-primary); }
    .current-model { flex: 1; min-width: 0; text-align: left; color: var(--text-secondary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  }
  @media (min-width: 768px) and (max-width: 1023px) {
    .rail-stack { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); align-items: start; gap: var(--space-4); }
    .run-ckpt-banner, .sampler { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .model-facts { align-self: center; margin: 0; }
  }
  @container (max-width: 519px) {
    .stage { grid-template-columns: minmax(0, 1fr); }
    .controller { padding: var(--space-3); gap: var(--space-2); border: none; }
    .canvas-well { padding: var(--space-3); }
    .pixel-canvas { max-height: min(272px, 32dvh); }
    .action-grid { max-width: 312px; width: 100%; align-self: center; }
    .act-btn { min-height: 52px; padding-block: var(--space-1); }
  }
  @media (max-width: 767px) {
    .init-stack > .init-row { grid-template-columns: minmax(0, 1fr) auto; }
    .init-stack > .init-row :global(.select) { grid-column: 1 / -1; }
    .telemetry { --kpi-columns: repeat(2, minmax(0, 1fr)); }
    .cf-branch { grid-template-columns: minmax(0, 1fr); }
    .cf-branch-head { flex-direction: row; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
    .cf-strip { gap: var(--space-1); }
    .cf-head-acts, .cf-label { width: 100%; }
    .cf-head-acts :global(.btn), .cf-head-acts :global(.seg), .cf-head-acts :global(.seg button) { flex: 1 1 auto; }
    .cf-picker { width: 100%; gap: var(--space-1); }
    .cf-chip { min-width: 44px; flex: 1 1 auto; }
    .cf-chip:not(.on) :global(svg) { display: none; }
  }
`;
