// Interactive World Playground tab: pixelated stage (with Real vs Model split in browser), action controls, ODE sampler, counterfactual branching, and live telemetry.
import GitBranch from '$icons/git-branch';
import Keyboard from '$icons/keyboard';
import Play from '$icons/play';
import RotateCcw from '$icons/rotate-ccw';
import Sparkles from '$icons/sparkles';
import { computed, css, effect, For, Index, onCleanup } from 'fw';
import type { WorldCheckpointKind, WorldDataset, WorldEnvInfo, WorldModel, WorldOdeSolver, WorldRun } from '$lib/api/types';
import Sparkline from '$lib/charts/Sparkline';
import { ms, num } from '$lib/format';
import { PHASE_TEXT } from '$lib/inference/browser';
import { isTyping } from '$lib/keys';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Slider from '$lib/ui/Slider';
import Stat from '$lib/ui/Stat';
import Switch from '$lib/ui/Switch';
import { createPlaygroundState, type InitSourceMode, type RunCheckpointTarget, type WorldRunOn } from './playgroundState';
import { drawRgbaToCanvas, drawUrlToCanvas, formatActionSpace, keyHintForAction, keyToDiscreteAction } from './worldCanvas';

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
  onGoModels?: () => void;
}

const INTERACTIVE_SELECTOR = 'button, a, [role="button"], [role="tab"], [role="radio"], [role="checkbox"], [role="switch"], summary';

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

  let predCanvas: HTMLCanvasElement | undefined;
  let realCanvas: HTMLCanvasElement | undefined;

  // Draw frame updates onto crisp pixelated canvases
  effect(() => {
    const f = st.frame.get();
    if (f.rgba) drawRgbaToCanvas(predCanvas, f.rgba, f.width, f.height);
    else if (f.url) void drawUrlToCanvas(predCanvas, f.url, f.width, f.height);
    if (f.realRgba) drawRgbaToCanvas(realCanvas, f.realRgba, f.width, f.height);
  });

  // Live keyboard controls for discrete action spaces (disabled while typing, on interactive controls, or while busy/rollout runs)
  effect(() => {
    if (!st.keyboardActive.get()) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || isTyping(e)) return;
      if (document.querySelector('dialog[open]')) return;
      const target = e.target as Element | null;
      if ((e.key === ' ' || e.key === 'Spacebar' || e.key === 'Enter') && target?.closest(INTERACTIVE_SELECTOR)) return;
      if (st.busy.peek() || st.cfRunning.peek()) return;
      const space = st.actionSpace.peek();
      if (!space || space.kind !== 'discrete') return;
      const idx = keyToDiscreteAction(e.key, space.names);
      if (idx === null) return;
      e.preventDefault();
      void st.step(idx);
    };
    window.addEventListener('keydown', onKeyDown);
    onCleanup(() => window.removeEventListener('keydown', onKeyDown));
  });

  const locked = computed(() => st.busy.get() || st.cfRunning.get());
  const canReset = computed(() => !locked.get() && (st.initMode.get() !== 'dataset' || st.canSeedDataset.get()));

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
    return `${sz[0]}×${sz[1]} · ${st.solver.get()} · ${st.denoiseSteps.get()} ${st.denoiseSteps.get() === 1 ? 'step' : 'steps'}`;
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
            description="Train a world model in the Runs tab or connect to a server with trained `.folo` world checkpoints to launch the interactive World Playground."
            actions={props.onGoModels ? () => <Button onclick={props.onGoModels}>View models</Button> : undefined}
          />
        </Panel>
      ) : (
        <>
          <div class="pg-grid">
            {/* Left 8-col Interactive Stage + Live Telemetry */}
            <div class="stage-col">
              <Panel
                title="Interactive Stage"
                meta={stageMeta.get()}
                actions={() => (
                  <div class="stage-acts">
                    {st.activeArch.get() ? <Ident value={st.activeArch.get()!} /> : null}
                    {st.activeMemoryChannels.get() > 0 ? <Badge mono>{`mem ${st.activeMemoryChannels.get()}ch`}</Badge> : null}
                    {st.activeLatentSpace.get() ? <Badge tone="accent">Latent</Badge> : null}
                    <Button size="sm" icon={RotateCcw} disabled={!canReset.get()} onclick={() => void st.reset()}>Reset</Button>
                  </div>
                )}
              >
                {st.error.get() ? <ErrorState compact error={st.error.get()} title="World session failed" retry={() => void st.startSession()} /> : null}
                {phaseNote.get() ? <p class="phase-note">{phaseNote.get()}</p> : null}

                <div class="canvas-well" class:split={hasRealSplit.get()}>
                  {hasRealSplit.get() ? (
                    <>
                      <figure class="frame-box">
                        <canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={(el) => (realCanvas = el)} width={st.frame.get().width} height={st.frame.get().height} aria-label="Real environment frame" />
                        <figcaption>Real environment</figcaption>
                      </figure>
                      <figure class="frame-box">
                        <canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={(el) => (predCanvas = el)} width={st.frame.get().width} height={st.frame.get().height} aria-label="Predicted world model frame" />
                        <figcaption>World model</figcaption>
                      </figure>
                    </>
                  ) : (
                    <figure class="frame-box single">
                      <canvas class="pixel-canvas" style:aspect-ratio={frameAspect.get()} ref={(el) => (predCanvas = el)} width={st.frame.get().width} height={st.frame.get().height} aria-label="Predicted world model frame" />
                      {st.frame.get().url ? (
                        <img class="sr-frame" src={st.frame.get().url!} alt={`World frame at step ${st.stepCount.get()}`} />
                      ) : null}
                    </figure>
                  )}
                </div>

                {/* Live Telemetry KPI Strip + Sparklines */}
                <div class="telemetry">
                  <KpiStrip min="112px" label="Live rollout telemetry">
                    <Stat size="sm" label="Step" value={num(st.stepCount.get())} />
                    <Stat size="sm" label="FPS" value={st.fps.get() !== null ? num(st.fps.get(), 1) : '—'} unit={st.fps.get() !== null ? 'fps' : undefined} />
                    <Stat size="sm" label="Latency" value={st.lastLatencyMs.get() !== null ? num(st.lastLatencyMs.get(), 1) : '—'} unit={st.lastLatencyMs.get() !== null ? 'ms' : undefined} />
                    <Stat size="sm" label="Reward" value={st.lastReward.get() !== null ? num(st.lastReward.get(), 3) : '—'} />
                    <Stat size="sm" label="Done" value={st.lastDone.get() === null ? '—' : st.lastDone.get() ? 'Yes' : 'No'} />
                  </KpiStrip>

                  <div class="sparks">
                    <div class="spark-card">
                      <div class="spark-head">
                        <span>Step latency</span>
                        <span class="num">{st.lastLatencyMs.get() !== null ? ms(st.lastLatencyMs.get()) : '—'}</span>
                      </div>
                      <Sparkline values={st.latencyHistory.get()} width={220} height={28} color="var(--chart-1)" />
                    </div>
                    <div class="spark-card">
                      <div class="spark-head">
                        <span>Reward trace</span>
                        <span class="num">{st.lastReward.get() !== null ? num(st.lastReward.get(), 3) : '—'}</span>
                      </div>
                      <Sparkline values={st.rewardHistory.get()} width={220} height={28} color="var(--chart-2)" />
                    </div>
                  </div>
                </div>
              </Panel>
            </div>

            {/* Right 4-col Controls Rail */}
            <div class="rail-col">
              <Panel title="Session & Sampler">
                <div class="rail-stack">
                  {st.runTarget.get() ? (
                    <div class="run-ckpt-banner" data-playground-run-target>
                      <div class="run-ckpt-head">
                        <Badge tone="accent">{`${st.runTarget.get()!.checkpoint} checkpoint`}</Badge>
                        <span class="run-ckpt-name">{st.activeRun.get()?.name ?? st.runTarget.get()!.runId}</span>
                      </div>
                      {runHasBothCkpts.get() ? (
                        <Segmented<WorldCheckpointKind>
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

                  <Field label="Run on" hint={runOnNote.get() ?? undefined}>
                    <Segmented<WorldRunOn>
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

                  <Field label="Init source">
                    <div class="init-stack">
                      <Segmented<InitSourceMode>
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
                            size="sm"
                            type="number"
                            aria-label="Seed"
                            value={st.seed.get()}
                            oninput={(e) => st.seed.set(Math.max(0, Number((e.currentTarget as HTMLInputElement).value) || 0))}
                          />
                          <Button size="sm" disabled={locked.get()} onclick={() => void st.reset()}>Apply</Button>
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

                  <Field label="ODE solver">
                    <Segmented<WorldOdeSolver>
                      label="ODE integrator"
                      size="sm"
                      value={st.solver.get()}
                      onchange={(v) => st.solver.set(v)}
                      options={SOLVER_OPTIONS}
                    />
                  </Field>

                  <Field label="Denoise steps">
                    <Segmented<string>
                      label="Denoising steps per frame"
                      size="sm"
                      value={String(st.denoiseSteps.get())}
                      onchange={(v) => st.denoiseSteps.set(Number(v))}
                      options={DENOISE_OPTIONS}
                    />
                  </Field>
                </div>
              </Panel>

              <Panel
                title="Action Controls"
                meta={st.actionSpace.get() ? formatActionSpace(st.actionSpace.get()!) : undefined}
              >
                {st.actionSpace.get()?.kind === 'discrete' ? (
                  <div class="action-pad-wrap">
                    <div class="action-grid" role="group" aria-label="Discrete actions">
                      <For each={(st.actionSpace.get() as { kind: 'discrete'; names: string[] }).names} key={(n) => n}>
                        {(name, idx) => (
                          <Button
                            variant="secondary"
                            disabled={locked.get()}
                            onclick={() => void st.step(idx())}
                          >
                            <span class="act-btn">
                              <span>{name()}</span>
                              <span class="key-hint">{keyHintForAction(name(), idx())}</span>
                            </span>
                          </Button>
                        )}
                      </For>
                    </div>
                    <div class="kbd-toggle">
                      <Switch
                        label="Keyboard controls"
                        hint="Arrow keys, WASD, or Space step the world while active."
                        checked={st.keyboardActive.get()}
                        onchange={(v) => st.keyboardActive.set(v)}
                      />
                    </div>
                  </div>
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
              </Panel>
            </div>
          </div>

          {/* Counterfactual Branching Panel */}
          <Panel
            title="Counterfactual Branching"
            meta={st.cfLatencyMs.get() !== null ? `rolled out in ${ms(st.cfLatencyMs.get())}` : 'branches without mutating live session'}
            actions={() => (
              <div class="cf-head-acts">
                <Segmented<string>
                  label="Counterfactual rollout horizon"
                  size="sm"
                  value={String(st.cfHorizon.get())}
                  onchange={(v) => st.cfHorizon.set(Number(v))}
                  options={HORIZON_OPTIONS}
                />
                <Button
                  variant="primary"
                  size="sm"
                  icon={GitBranch}
                  loading={st.cfRunning.get()}
                  disabled={st.busy.get() || st.cfRunning.get()}
                  onclick={() => void st.runCounterfactuals()}
                >
                  Compare Counterfactuals
                </Button>
              </div>
            )}
          >
            <div class="cf-body">
              <div class="cf-picker" role="group" aria-label="Candidate counterfactual actions">
                <span class="cf-label">Candidate actions:</span>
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
                        {c().label}
                      </button>
                    );
                  }}
                </For>
              </div>

              {st.cfError.get() ? <ErrorState compact error={st.cfError.get()} title="Counterfactual rollout failed" retry={() => void st.runCounterfactuals()} /> : null}

              {st.cfBranches.get().length ? (
                <div class="cf-branches" data-counterfactual-branches>
                  <For each={st.cfBranches.get()} key={(b) => b.index}>
                    {(b) => (
                      <div class="cf-branch">
                        <div class="cf-branch-head">
                          <span class="cf-branch-name">{b().label}</span>
                          <Meta>
                            <span>{`${b().frames.length} steps`}</span>
                            <span>{b().cumulativeReward !== null ? `Σ reward ${num(b().cumulativeReward, 2)}` : 'No reward head'}</span>
                          </Meta>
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
              ) : (
                <p class="cf-hint">
                  <Keyboard size={14} strokeWidth={1.75} aria-hidden="true" />
                  <span>Select 2–3 actions and click Compare Counterfactuals to branch from the current state without advancing your live session.</span>
                </p>
              )}
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}

css`
  .world-pg { display: flex; flex-direction: column; gap: var(--space-4); }
  .pg-grid { display: grid; grid-template-columns: minmax(0, 8fr) minmax(0, 4fr); gap: var(--space-4); align-items: start; }
  .stage-col, .rail-col { display: flex; flex-direction: column; gap: var(--space-4); min-width: 0; }
  .stage-acts { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; max-width: 100%; }
  .phase-note { margin-bottom: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .canvas-well { display: grid; place-items: center; padding: var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .canvas-well.split { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .frame-box { display: flex; flex-direction: column; align-items: center; gap: var(--space-2); width: 100%; }
  .frame-box.single { max-width: 360px; }
  .pixel-canvas { width: 100%; image-rendering: pixelated; border-radius: var(--radius-sm); border: 1px solid var(--line-default); background: var(--bg-app); }
  .run-ckpt-banner { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-2) var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .run-ckpt-head { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .run-ckpt-name { font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-primary); }
  .sr-frame { position: absolute; width: 1px; height: 1px; opacity: 0; pointer-events: none; }
  figcaption { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .telemetry { display: flex; flex-direction: column; gap: var(--space-3); margin-top: var(--space-4); }
  .sparks { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); }
  .spark-card { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); min-width: 0; }
  .spark-head { display: flex; justify-content: space-between; align-items: baseline; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .rail-stack { display: flex; flex-direction: column; gap: var(--space-4); }
  .init-stack, .init-ds { display: flex; flex-direction: column; gap: var(--space-2); }
  .init-row { display: grid; grid-template-columns: minmax(0, 1fr) 80px auto; gap: var(--space-2); align-items: center; }
  .init-ds .init-row { grid-template-columns: minmax(0, 1fr) auto; }
  .action-pad-wrap { display: flex; flex-direction: column; gap: var(--space-4); }
  .action-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(104px, 1fr)); gap: var(--space-2); }
  .act-btn { display: inline-flex; align-items: center; gap: var(--space-2); }
  .key-hint { font-size: var(--type-sm-size); color: var(--text-tertiary); font-weight: var(--weight-regular); }
  .kbd-toggle { padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .cont-controls { display: flex; flex-direction: column; gap: var(--space-3); }
  .muted-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .cf-head-acts { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; max-width: 100%; }
  .cf-body { display: flex; flex-direction: column; gap: var(--space-3); }
  .cf-picker { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .cf-label { font-size: var(--type-sm-size); color: var(--text-secondary); font-weight: var(--weight-medium); }
  .cf-chip { height: var(--control-sm); padding: 0 var(--space-3); border-radius: var(--radius-sm); border: 1px solid var(--line-control); background: var(--bg-inset); color: var(--text-secondary); font-size: var(--type-sm-size); cursor: pointer; }
  .cf-chip.on { background: var(--bg-active); border-color: var(--text-primary); color: var(--text-primary); font-weight: var(--weight-medium); }
  .cf-branches { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: var(--space-3); }
  .cf-branch { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); min-width: 0; }
  .cf-branch-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); flex-wrap: wrap; }
  .cf-branch-name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .cf-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(48px, 1fr)); gap: var(--space-2); }
  .cf-frame { display: flex; flex-direction: column; align-items: center; gap: var(--space-1); }
  .cf-frame img, .cf-blank { width: 100%; aspect-ratio: 1; image-rendering: pixelated; border-radius: var(--radius-xs); border: 1px solid var(--line-default); background: var(--bg-app); }
  .cf-hint { display: flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); max-inline-size: var(--measure); }
  @media (max-width: 1023px) { .pg-grid { grid-template-columns: minmax(0, 1fr); } }
  @media (max-width: 767px) { .sparks { grid-template-columns: minmax(0, 1fr); } .canvas-well.split { grid-template-columns: minmax(0, 1fr); } }
`;
