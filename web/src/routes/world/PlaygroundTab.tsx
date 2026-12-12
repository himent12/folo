// Interactive World Playground tab: pixelated stage (with Real vs Model split in browser), action controls, ODE sampler, counterfactual branching, and live telemetry.
import GitBranch from '$icons/git-branch';
import ArrowUp from '$icons/arrow-up';
import Check from '$icons/check';
import Play from '$icons/play';
import RotateCcw from '$icons/rotate-ccw';
import Sparkles from '$icons/sparkles';
import SlidersHorizontal from '$icons/sliders-horizontal';
import { computed, css, effect, For, Index, onCleanup, signal } from 'fw';
import type { WorldCheckpointKind, WorldDataset, WorldEnvInfo, WorldModel, WorldOdeSolver, WorldRun } from '$lib/api/types';
import Sparkline from '$lib/charts/Sparkline';
import { ms, num } from '$lib/format';
import { PHASE_TEXT } from '$lib/inference/browser';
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
import { createPlaygroundState, type InitSourceMode, type RunCheckpointTarget, type WorldRunOn } from './playgroundState';
import { actionKeys, actionLabel, drawRgbaToCanvas, drawUrlToCanvas, formatActionSpace, keyToDiscreteAction } from './worldCanvas';

export interface PlaygroundTabProps {
  models: WorldModel[];
  runs: WorldRun[];
  envs: WorldEnvInfo[];
  datasets: WorldDataset[];
  runsReady?: boolean;
  envsReady?: boolean;
  datasetsReady?: boolean;
  loading: boolean;
  error: unknown;
  initialModelId: string | null;
  initialRunTarget: RunCheckpointTarget | null;
  onRefresh: () => void;
  onSelectModel?: (id: string) => void;
  onSelectRunCheckpoint?: (checkpoint: WorldCheckpointKind) => void;
  setupAction?: JSX.Element;
}

const SOLVER_OPTIONS: { value: WorldOdeSolver; label: string }[] = [
  { value: 'euler', label: 'Euler' },
  { value: 'midpoint', label: 'Midpoint' },
  { value: 'heun', label: 'Heun' },
];

const DENOISE_OPTIONS = [
  { value: '1', label: '1' },
  { value: '2', label: '2' },
  { value: '3', label: '3' },
  { value: '4', label: '4' },
  { value: '8', label: '8' },
];

const HORIZON_OPTIONS = [
  { value: '3', label: '3 steps' },
  { value: '4', label: '4 steps' },
  { value: '6', label: '6 steps' },
];

const CHECKPOINT_OPTIONS: { value: WorldCheckpointKind; label: string }[] = [
  { value: 'best', label: 'best' },
  { value: 'last', label: 'last' },
];

export default function PlaygroundTab(props: PlaygroundTabProps) {
  const st = createPlaygroundState({
    models: () => props.models,
    runs: () => props.runs,
    envs: () => props.envs,
    datasets: () => props.datasets,
    runsReady: () => props.runsReady ?? true,
    envsReady: () => props.envsReady ?? true,
    datasetsReady: () => props.datasetsReady ?? true,
    initialModelId: () => props.initialModelId,
    initialRunTarget: () => props.initialRunTarget,
  });

  const predCanvas = signal<HTMLCanvasElement | null>(null);
  const realCanvas = signal<HTMLCanvasElement | null>(null);
  const displayed = signal<number | null>(null);
  const frameStatus = signal<'loading' | 'ready' | 'failed'>('loading');
  const retryDraw = signal(0);
  // Session telemetry advances before an image has decoded. Tie the description
  // to the pixels actually painted, and cancel obsolete loads on step or restart.
  effect(() => {
    retryDraw.get();
    const canvas = predCanvas.get();
    if (!canvas) return;
    const f = st.frame.get();
    const step = st.stepCount.get();
    const real = f.realRgba ? realCanvas.get() : null;
    if (step === 0 || (!f.url && !f.rgba)) {
      displayed.set(null);
      canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    }
    const finish = (ok: boolean) => {
      if (ok) displayed.set(step);
      frameStatus.set(ok ? 'ready' : 'failed');
    };
    if (f.rgba) {
      const predOk = drawRgbaToCanvas(canvas, f.rgba, f.width, f.height);
      const realOk = !f.realRgba || (real && drawRgbaToCanvas(real, f.realRgba, f.width, f.height));
      finish(predOk && !!realOk);
    } else if (f.url) {
      frameStatus.set('loading');
      const request = new AbortController();
      onCleanup(() => request.abort());
      void drawUrlToCanvas(canvas, f.url, f.width, f.height, request.signal).then((ok) => {
        if (!request.signal.aborted) finish(ok);
      });
    } else {
      frameStatus.set(st.busy.get() ? 'loading' : 'failed');
    }
  });
  const frameTitle = computed(() => frameStatus.get() === 'ready' ? 'Live frame'
    : displayed.get() != null ? 'Previous frame' : frameStatus.get() === 'loading' ? 'Loading frame' : 'Frame unavailable');
  const frameLabel = computed(() => displayed.get() === null ? frameTitle.get() : `World frame at step ${displayed.get()}`);

  const keys = computed(() => {
    const space = st.actionSpace.get();
    return space?.kind === 'discrete' ? actionKeys(space.names) : [];
  });
  const directional = computed(() => keys.get().length > 1 && keys.get().every((k) => k.slot));
  const pressing = signal<number | null>(null);
  async function stepDiscrete(index: number) {
    if (st.busy.peek() || st.cfRunning.peek()) return;
    pressing.set(index);
    try { await st.step(index); } finally { pressing.set(null); }
  }

  // Keep action keys local to the focusable frame. Page scrolling, shortcuts and
  // the native controls in the settings rail retain their normal key behaviour.
  let frame: HTMLDivElement | undefined;
  function retryFrame() {
    // The retry control disappears while loading. Leave focus on the image the user asked to see.
    frame?.focus({ preventScroll: true });
    retryDraw.set((n) => n + 1);
  }
  const frameFocused = signal(false);
  const keyboardEnabled = computed(() => st.keyboardActive.get() && st.actionSpace.get()?.kind === 'discrete');
  function frameKey(e: KeyboardEvent) {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
    if (!keyboardEnabled.peek() || document.activeElement !== frame || e.target !== frame) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      document.getElementById('world-keyboard-controls')?.focus();
      return;
    }
    const space = st.actionSpace.peek();
    if (space?.kind !== 'discrete') return;
    const idx = keyToDiscreteAction(e.key, space.names);
    if (idx === null) return;
    e.preventDefault();
    void stepDiscrete(idx);
  }
  function showSettings() {
    const heading = document.getElementById('world-session-title');
    if (!heading) return;
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    document.getElementById('world-session')?.scrollIntoView({ block: 'start' });
  }
  const targetName = computed(() => st.runTarget.get()
    ? (st.activeRun.get()?.name ?? st.runTarget.get()!.runId)
    : st.model.get()?.name);

  const locked = computed(() => st.busy.get() || st.cfRunning.get());
  // Keep the last valid value in the session. Other settings can also restart it.
  const seedDraft = signal(String(st.seed.peek()));
  const validSeed = computed(() => /^\d+$/.test(seedDraft.get()) && Number.isSafeInteger(Number(seedDraft.get())));
  const canReset = computed(() => !locked.get() && (st.initMode.get() === 'dataset' ? st.canSeedDataset.get() : validSeed.get()));
  function editSeed(raw: string) {
    seedDraft.set(raw);
    if (validSeed.peek()) st.seed.set(Number(raw));
  }

  const modelOptions = computed(() =>
    props.models.map((m) => ({ value: m.id, label: m.name })),
  );
  const envOptions = computed(() =>
    props.envs.map((e) => ({ value: e.id, label: e.name })),
  );
  const datasetOptions = computed(() =>
    props.datasets.map((d) => ({ value: d.id, label: d.name })),
  );
  const episodeOptions = computed(() =>
    st.episodes.get().map((ep) => ({ value: ep.id, label: `${ep.id} (${ep.split} · ${ep.frames}f)` })),
  );
  const hasRealSplit = computed(() => st.frame.get().realRgba !== null);
  const phaseNote = computed(() => {
    const ph = st.browserPhase();
    return st.runOn.get() !== 'server' && ph !== 'idle' && ph !== 'ready' ? PHASE_TEXT[ph] : null;
  });
  const stageMeta = computed(() => {
    const sz = st.activeSize.get();
    if (!sz) return undefined;
    return `${sz[0]}×${sz[1]}`;
  });
  const frameAspect = computed(() => `${st.frame.get().width} / ${st.frame.get().height}`);
  const hasTarget = computed(() => props.models.length > 0 || st.runTarget.get() !== null);
  const runHasBothCkpts = computed(() => {
    const r = st.activeRun.get();
    return Boolean(r?.has_best && r?.has_checkpoint);
  });
  const runOnNote = computed(() => {
    const w = st.webgpuDisabledReason.get();
    const c = st.cpuDisabledReason.get();
    if (w && c && w === c) return w;
    if (w) return w;
    return null;
  });

  return (
    <div class="world-pg" data-world-tab="playground">
      {props.error && !hasTarget.get() ? (
        <Panel pad="none">
          <ErrorState error={props.error} title="Could not load world models" retry={props.onRefresh} />
        </Panel>
      ) : props.loading && !hasTarget.get() ? (
        <Panel>
          <p class="muted-note">Loading world models…</p>
        </Panel>
      ) : !hasTarget.get() ? (
        <Panel pad="none">
          <EmptyState
            icon={Sparkles}
            title="No world models available"
            description={props.datasets.length ? 'Train a world model on one of your episode datasets, then try it here.' : 'Generate a dataset of episodes, then train a world model to try here.'}
            actions={props.setupAction}
          />
        </Panel>
      ) : (
        <>
          <div class="pg-grid">
            <Panel
              id="world-stage" title={frameTitle.get()}
              meta={stageMeta.get()}
              pad="none"
              actions={() => <Button size="sm" icon={RotateCcw} disabled={!canReset.get()} onclick={() => void st.reset()}>Reset</Button>}
            >
              <div class="stage-content">
                {st.error.get() ? <ErrorState compact error={st.error.get()} title="World session failed" retry={() => void st.startSession()} /> : null}
                {phaseNote.get() ? <p class="phase-note">{phaseNote.get()}</p> : null}
                {frameStatus.get() === 'failed' && !st.error.get() ? (
                  <div class="frame-warning">
                    <span role="status">Could not display step {st.stepCount.get()}.{displayed.get() != null ? ` Showing step ${displayed.get()}.` : ''}</span>
                    {st.frame.get().url || st.frame.get().rgba ? (
                      <Button size="sm" icon={RotateCcw} disabled={locked.get()} onclick={retryFrame}>Retry frame</Button>
                    ) : <span>Reset the session to load a new frame.</span>}
                  </div>
                ) : null}

                <button type="button" class="settings-jump" aria-controls="world-session" onclick={showSettings}>
                  <span class="current-model">{targetName.get()}</span>
                  <SlidersHorizontal aria-hidden="true" size={16} />
                  Session settings
                </button>
                <div class="stage">
                  <div
                    class="canvas-well" class:split={hasRealSplit.get()} role="group"
                    aria-label="Simulation frame" aria-describedby={keyboardEnabled.get() ? 'world-key-hint' : undefined}
                    tabindex={keyboardEnabled.get() ? 0 : -1} ref={(el) => (frame = el)}
                    onfocus={() => frameFocused.set(true)} onblur={() => frameFocused.set(false)} onkeydown={frameKey}
                  >
                    {hasRealSplit.get() ? (
                      <>
                        <figure class="frame-box">
                          <canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={(el) => realCanvas.set(el)} role="img" aria-label={`Real environment · ${frameLabel.get()}`} />
                          <figcaption>Real environment</figcaption>
                        </figure>
                        <figure class="frame-box">
                          <canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={(el) => predCanvas.set(el)} role="img" aria-label={`Prediction · ${frameLabel.get()}`} />
                          <figcaption>World model</figcaption>
                        </figure>
                      </>
                    ) : (
                      <figure class="frame-box">
                        <canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={(el) => predCanvas.set(el)} role="img" aria-label={frameLabel.get()} />
                      </figure>
                    )}
                  </div>

                  <div class="controller">
                    <div class="control-title">
                      <h3>Actions</h3>
                      {st.actionSpace.get() ? <span>{formatActionSpace(st.actionSpace.get()!)}</span> : null}
                    </div>
                    {st.actionSpace.get()?.kind === 'discrete' ? (
                      <>
                        <div class="action-grid" class:directional={directional.get()} role="group" aria-label="Discrete actions">
                          <For each={keys.get()} key={(k) => k.index}>
                            {(k) => (
                              <button
                                type="button"
                                class="act-btn"
                                class:pressed={pressing.get() === k().index}
                                data-slot={k().slot}
                                style:grid-row={directional.get() ? String(k().row) : undefined}
                                disabled={locked.get() && pressing.get() === null}
                                aria-disabled={locked.get()}
                                onclick={() => void stepDiscrete(k().index)}
                              >
                                {k().slot && k().slot !== 'center' ? <ArrowUp size={18} aria-hidden="true" /> : null}
                                <span class="act-name">{k().name}</span>
                                {k().hint && st.keyboardActive.get() ? <kbd>{k().hint}</kbd> : null}
                              </button>
                            )}
                          </For>
                        </div>
                        <div class="kbd-toggle">
                          <Switch id="world-keyboard-controls" label="Keyboard controls" checked={st.keyboardActive.get()} onchange={(enabled) => {
                            st.keyboardActive.set(enabled);
                            if (enabled) queueMicrotask(() => frame?.focus());
                          }} />
                          {keyboardEnabled.get() ? (
                            <span id="world-key-hint" class:active={frameFocused.get()}>
                              {frameFocused.get() ? 'Keys active · Esc to release' : 'Focus the frame to use keys'}
                            </span>
                          ) : null}
                        </div>
                      </>
                    ) : st.actionSpace.get()?.kind === 'continuous' ? (
                      <div class="cont-controls">
                        <Index each={Array.from({ length: (st.actionSpace.get() as { kind: 'continuous'; dim: number }).dim }, (_, i) => i)}>
                          {(axisIdx) => {
                            const sp = () => st.actionSpace.get() as { kind: 'continuous'; dim: number; names?: string[]; low: number[]; high: number[] };
                            const i = axisIdx();
                            return (
                              <Slider
                                label={sp().names?.[i] ?? `Axis ${i}`}
                                min={sp().low[i] ?? -1}
                                max={sp().high[i] ?? 1}
                                step={0.05}
                                value={st.continuousValues.get()[i] ?? 0}
                                oninput={(v) => {
                                  const next = [...st.continuousValues.peek()];
                                  next[i] = v;
                                  st.continuousValues.set(next);
                                }}
                              />
                            );
                          }}
                        </Index>
                        <Button variant="primary" icon={Play} disabled={locked.get()} onclick={() => void st.step([...st.continuousValues.peek()])}>
                          Step action
                        </Button>
                      </div>
                    ) : (
                      <p class="muted-note">Unknown action space.</p>
                    )}
                  </div>
                </div>
              </div>
              <div class="telemetry">
                <KpiStrip flush label="Live rollout telemetry">
                  <Stat size="sm" label="Step" value={num(st.stepCount.get())} sub={st.lastDone.get() === null ? 'Done —' : st.lastDone.get() ? 'Done · Yes' : 'Done · No'} />
                  <Stat size="sm" label="Frame rate" value={st.fps.get() !== null ? num(st.fps.get(), 1) : '—'} unit={st.fps.get() !== null ? 'fps' : undefined} />
                  <Stat size="sm" label="Latency" value={st.lastLatencyMs.get() !== null ? num(st.lastLatencyMs.get(), 1) : '—'} unit={st.lastLatencyMs.get() !== null ? 'ms' : undefined}
                    sub={() => <Sparkline values={st.latencyHistory.get()} width={88} height={16} color="var(--chart-1)" />} />
                  <Stat size="sm" label="Reward" value={st.lastReward.get() !== null ? num(st.lastReward.get(), 3) : '—'}
                    sub={() => <Sparkline values={st.rewardHistory.get()} width={88} height={16} color="var(--chart-2)" />} />
                </KpiStrip>
              </div>
            </Panel>

            <Panel title="Session settings" id="world-session" actions={() => (
              <button type="button" class="frame-jump" aria-controls="world-stage" onclick={() => {
                frame?.focus({ preventScroll: true });
                document.getElementById('world-stage')?.scrollIntoView({ block: 'start' });
              }}><ArrowUp size={16} aria-hidden="true" />Back to frame</button>
            )}>
              <div class="rail-stack">
                {st.runTarget.get() ? (
                  <div class="run-ckpt-banner" data-playground-run-target>
                    <div class="run-ckpt-head">
                      <Badge tone="accent">{`${st.runTarget.get()!.checkpoint} checkpoint`}</Badge>
                      <span class="run-ckpt-name">{st.activeRun.get()?.name ?? st.runTarget.get()!.runId}</span>
                    </div>
                    {runHasBothCkpts.get() ? (
                      <Segmented<WorldCheckpointKind> wrap
                        label="Active run checkpoint"
                        size="sm"
                        value={st.runTarget.get()!.checkpoint}
                        onchange={(v) => { st.selectRunCheckpoint(v); props.onSelectRunCheckpoint?.(v); }}
                        options={CHECKPOINT_OPTIONS}
                      />
                    ) : null}
                  </div>
                ) : null}

                {props.models.length > 0 ? (
                  <Field label="World model" for="world-model-select">
                    <Select
                      id="world-model-select"
                      label="World model"
                      value={st.runTarget.get() ? '' : st.modelId.get()}
                      options={st.runTarget.get() ? [{ value: '', label: `Run: ${st.activeRun.get()?.name ?? st.runTarget.get()!.runId} (${st.runTarget.get()!.checkpoint})` }, ...modelOptions.get()] : modelOptions.get()}
                      onchange={(v) => { if (!v) return; st.selectModel(v); props.onSelectModel?.(v); }}
                    />
                  </Field>
                ) : null}

                <div class="model-facts">
                  {st.activeArch.get() ? <Ident value={st.activeArch.get()!} /> : null}
                  <span>{`${st.solver.get()} · ${st.denoiseSteps.get()} ${st.denoiseSteps.get() === 1 ? 'step' : 'steps'}`}</span>
                  {st.activeMemoryChannels.get() > 0 ? <Badge>{`mem ${st.activeMemoryChannels.get()}ch`}</Badge> : null}
                  {st.activeLatentSpace.get() ? <Badge tone="accent">Latent</Badge> : null}
                </div>
                <Field label="Run on" hint={runOnNote.get() ?? undefined}>
                  <Segmented<WorldRunOn> wrap
                    label="Where to run world model inference"
                    value={st.runOn.get()}
                    onchange={(v) => st.runOn.set(v)}
                    options={[
                      { value: 'server', label: 'Server' },
                      { value: 'webgpu', label: 'WebGPU', disabled: !!st.webgpuDisabledReason.get(), tip: st.webgpuDisabledReason.get() ?? undefined },
                      { value: 'cpu', label: 'CPU', disabled: !!st.cpuDisabledReason.get(), tip: st.cpuDisabledReason.get() ?? undefined },
                    ]}
                  />
                </Field>

                <Field label="Start from">
                  <div class="init-stack">
                    <Segmented<InitSourceMode> wrap
                      label="Session initial state source"
                      size="sm"
                      value={st.initMode.get()}
                      onchange={(v) => st.initMode.set(v)}
                      options={[
                        { value: 'env', label: 'Environment' },
                        { value: 'dataset', label: 'Dataset frame', disabled: props.datasets.length === 0 || st.runOn.get() !== 'server', tip: st.runOn.get() !== 'server' ? 'Dataset frame seeding runs on the server.' : props.datasets.length === 0 ? 'No world datasets registered.' : undefined },
                      ]}
                    />
                    {st.initMode.get() === 'env' ? (
                      <div class="init-row">
                        <Select
                          id="world-env-select"
                          size="sm"
                          label="Environment"
                          value={st.envId.get()}
                          options={envOptions.get()}
                          onchange={(v) => st.selectEnv(v)}
                        />
                        <Input
                          suffix="seed"
                          size="sm"
                          type="number"
                          aria-label="Seed"
                          min={0} max={Number.MAX_SAFE_INTEGER} step={1}
                          value={seedDraft.get()}
                          invalid={!validSeed.get()}
                          aria-describedby={validSeed.get() ? undefined : 'world-seed-error'}
                          oninput={(e) => editSeed((e.currentTarget as HTMLInputElement).value)}
                        />
                        <Button size="sm" disabled={!canReset.get()} onclick={() => void st.reset()}>Apply</Button>
                        {!validSeed.get() ? <p id="world-seed-error" class="seed-error" role="alert">Use a whole number from 0 to {num(Number.MAX_SAFE_INTEGER)}.</p> : null}
                      </div>
                    ) : (
                      <div class="init-ds">
                        <Select
                          id="world-init-ds"
                          size="sm"
                          label="World dataset"
                          value={st.datasetId.get()}
                          options={datasetOptions.get()}
                          onchange={(v) => st.datasetId.set(v)}
                        />
                        <div class="init-row">
                          <Select
                            id="world-init-ep"
                            size="sm"
                            label="Episode"
                            value={st.episodeId.get()}
                            options={episodeOptions.get()}
                            disabled={st.episodesLoading.get() || !episodeOptions.get().length}
                            onchange={(v) => st.episodeId.set(v)}
                          />
                          <Button size="sm" disabled={locked.get() || !st.canSeedDataset.get()} onclick={() => void st.reset()}>Seed</Button>
                        </div>
                      </div>
                    )}
                  </div>
                </Field>

                <div class="sampler">
                  <Field label="ODE solver">
                    <Segmented<WorldOdeSolver> wrap
                      label="ODE integrator"
                      size="sm"
                      value={st.solver.get()}
                      onchange={(v) => st.solver.set(v)}
                      options={SOLVER_OPTIONS}
                    />
                  </Field>

                  <Field label="Denoise steps">
                    <Segmented<string> wrap
                      label="Denoising steps per frame"
                      size="sm"
                      value={String(st.denoiseSteps.get())}
                      onchange={(v) => st.denoiseSteps.set(Number(v))}
                      options={DENOISE_OPTIONS}
                    />
                  </Field>
                </div>
              </div>
            </Panel>
          </div>

          {/* Counterfactual Branching Panel */}
          <Panel title="Counterfactual branches" meta={st.cfBranches.get().length && st.cfLatencyMs.get() !== null ? `From step ${num(st.cfOrigin.get())} · ${ms(st.cfLatencyMs.get())}` : undefined}>
            <div class="cf-body">
              <div class="cf-tools">
                <div class="cf-picker" role="group" aria-label="Candidate counterfactual actions">
                  <span class="cf-label">Actions</span>
                  <For each={st.counterfactualChoices.get()} key={(c) => c.id}>
                    {(c) => {
                      const active = () => st.cfSelected.get().includes(c().id);
                      return (
                        <button
                          type="button"
                          class="cf-chip"
                          class:on={active()}
                          aria-pressed={active()}
                          onclick={() => st.toggleCounterfactual(c().id)}
                        >
                          <Check size={14} aria-hidden="true" />
                          <span>{actionLabel(c().label)}</span>
                        </button>
                      );
                    }}
                  </For>
                </div>

                <div class="cf-head-acts">
                  <Segmented<string> wrap
                    label="Counterfactual rollout horizon"
                    value={String(st.cfHorizon.get())}
                    onchange={(v) => st.cfHorizon.set(Number(v))}
                    options={HORIZON_OPTIONS}
                  />
                  <Button variant={st.actionSpace.get()?.kind === 'continuous' ? 'secondary' : 'primary'} icon={GitBranch} loading={st.cfRunning.get()}
                    disabled={locked.get() || !st.counterfactualChoices.get().length}
                    onclick={() => void st.runCounterfactuals()}>
                    Compare branches
                  </Button>
                </div>
              </div>
              <p class="cf-hint">Pick up to three actions. Each branch repeats one action and leaves the live session unchanged.</p>
              {st.cfError.get() ? <ErrorState compact error={st.cfError.get()} title="Counterfactual rollout failed" retry={() => void st.runCounterfactuals()} /> : null}

              {st.cfBranches.get().length ? (
                <div class="cf-branches" data-counterfactual-branches style={{ '--frames': Math.max(1, ...st.cfBranches.get().map((b) => b.frames.length)) }}>
                  <For each={st.cfBranches.get()} key={(b) => b.index}>
                    {(b) => (
                      <div class="cf-branch">
                        <div class="cf-branch-head">
                          <span class="cf-branch-name">{actionLabel(b().label)}</span>
                          <span class="branch-stats num">{`${b().frames.length} steps · ${b().cumulativeReward !== null ? `Total reward ${num(b().cumulativeReward, 2)}` : 'No reward head'}`}</span>
                          {b().anyDone ? <Badge tone="warning">Terminal</Badge> : null}
                        </div>
                        <div class="cf-strip">
                          <Index each={b().frames}>
                            {(url, idx) => (
                              <figure class="cf-frame">
                                {url() ? <img style:aspect-ratio={frameAspect.get()} src={url()} alt={`${b().label} step ${idx + 1}`} /> : <div class="cf-blank" style:aspect-ratio={frameAspect.get()} />}
                                <figcaption class="num">{`t+${idx + 1}`}</figcaption>
                              </figure>
                            )}
                          </Index>
                        </div>
                      </div>
                    )}
                  </For>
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
  @media (pointer: coarse) {
    .world-pg :global(.btn), .cf-chip, .kbd-toggle :global(.switch) { min-height: 44px; }
    .rail-stack :global(.seg button) { padding-inline: var(--space-2); }
  }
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
    .cf-head-acts { width: 100%; }
    .cf-head-acts :global(.btn), .cf-head-acts :global(.seg), .cf-head-acts :global(.seg button) { flex: 1 1 auto; }
    .cf-label { width: 100%; }
    .cf-picker { width: 100%; gap: var(--space-1); }
    .cf-chip { min-width: 44px; flex: 1 1 auto; }
    .cf-chip:not(.on) :global(svg) { display: none; }
  }
`;
