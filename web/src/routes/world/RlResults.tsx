// Results keep held-out rewards and learned-world metrics on separate, labelled axes.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Play from '$icons/play';
import Pause from '$icons/pause';
import { computed, css, effect, For, Key, onCleanup, signal } from 'fw';
import type { WorldRlExperiment, WorldRlFrame, WorldRlPoint, WorldRlReport } from '$lib/api/types';
import LineChart from '$lib/charts/LineChart';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import Slider from '$lib/ui/Slider';
import { signed } from './rlSession';

type Metric = Exclude<keyof WorldRlPoint, 'iteration'> | 'world_loss';
const metrics: { value: Metric; label: string }[] = [
  { value: 'imagined_return', label: 'Imagined return' }, { value: 'actor_loss', label: 'Actor loss' },
  { value: 'critic_loss', label: 'Critic loss' }, { value: 'entropy', label: 'Entropy' },
  { value: 'world_loss', label: 'World loss' },
];

const notes: Record<Metric, string> = {
  imagined_return: 'Model estimate with a curiosity bonus and critic values.',
  actor_loss: 'The objective used to update the policy.',
  critic_loss: 'Error in the critic’s return predictions.',
  entropy: 'Higher entropy means less predictable actions.',
  world_loss: 'Error in the world model’s predictions.',
};

function Replay(props: { frames: WorldRlFrame[] }) {
  const index = signal(0), playing = signal(false);
  const last = () => props.frames.length - 1;
  const moves = computed(() => new Set(props.frames.map((frame) => frame.action)).size);
  const nextReward = computed(() => {
    const at = index.get(), frames = props.frames;
    for (let offset = 1; offset < frames.length; offset++) {
      const i = (at + offset) % frames.length;
      if (frames[i]!.reward !== 0) return i;
    }
    return -1;
  });
  const total = computed(() => props.frames.slice(0, index.get() + 1).reduce((sum, frame) => sum + frame.reward, 0));
  const current = computed(() => props.frames[Math.min(index.get(), last())]);
  const seek = (i: number) => { playing.set(false); index.set(Math.max(0, Math.min(i, last()))); };
  function toggle() {
    if (!playing.peek() && index.peek() >= last()) seek(0);
    playing.set(!playing.peek());
  }
  effect(() => {
    if (!playing.get()) return;
    const timer = setInterval(() => {
      const next = index.peek() + 1;
      index.set(Math.min(next, last()));
      if (next >= last()) playing.set(false);
    }, 200);
    onCleanup(() => clearInterval(timer));
  });
  return (
    <Panel title="Policy replay" meta={moves.get() === 0 ? 'Episode 1' : moves.get() === 1 ? 'Episode 1 · One move only' : `Episode 1 · ${moves.get()} unique moves`} pad="none">
      {current.get() ? (
        <>
          <div class="stage">
            <img src={`data:image/png;base64,${current.get()!.png_base64}`} alt={`Simulator after step ${index.get() + 1}, ${current.get()!.action}`} />
          </div>
          <div class="transport">
            <Slider label="Step" value={index.get() + 1} min={1} max={props.frames.length} step={1}
              format={(v) => `${v} / ${props.frames.length}`} oninput={(v) => seek(v - 1)} />
            <div class="reward-track">
              <div class="marks" aria-hidden="true">
                <For each={props.frames} key={(_, i) => i}>{(frame, i) => (
                  <i class:gain={frame().reward > 0} class:loss={frame().reward < 0} class:here={index.get() === i()}
                    title={`Step ${i() + 1} · ${signed(frame().reward)}`}></i>
                )}</For>
              </div>
              <Button size="sm" disabled={nextReward.get() < 0}
                title={nextReward.get() < 0 ? 'No other steps with reward' : `Jump to step ${nextReward.get() + 1}`}
                onclick={() => seek(nextReward.get())}>Next reward</Button>
            </div>
            <div class="playback">
              <Button icon={ChevronLeft} aria-label="Previous step" disabled={index.get() === 0} onclick={() => seek(index.get() - 1)} />
              <Button icon={playing.get() ? Pause : Play} disabled={last() < 1} onclick={toggle}>{playing.get() ? 'Pause' : index.get() === last() ? 'Replay' : 'Play'}</Button>
              <Button icon={ChevronRight} aria-label="Next step" disabled={index.get() === last()} onclick={() => seek(index.get() + 1)} />
            </div>
          </div>
          <dl class="readout">
            <div><dt>Action</dt><dd>{current.get()!.action.replaceAll('_', ' ')}</dd></div>
            <div><dt>Reward</dt><dd class="num">{signed(current.get()!.reward)}</dd></div>
            <div><dt>Total</dt><dd class="num">{signed(total.get())}</dd></div>
            <div><dt>Done</dt><dd>{current.get()!.done ? 'Yes' : 'No'}</dd></div>
          </dl>
        </>
      ) : <p class="missing">No replay frames were recorded.</p>}
    </Panel>
  );
}

function Returns(props: { report: WorldRlReport }) {
  const rows = computed(() => [
    { label: 'Trained policy', value: props.report.trained_return, trained: true },
    { label: 'Before training', value: props.report.baseline_return, trained: false },
    { label: 'Random', value: props.report.random_return, trained: false },
  ]);
  const scale = computed(() => {
    const values = rows.get().map((r) => r.value), min = Math.min(0, ...values), max = Math.max(0, ...values);
    return (n: number) => 100 * (n - min) / (max - min || 1);
  });
  const delta = computed(() => props.report.trained_return - props.report.baseline_return);
  return (
    <Panel title="Simulator returns" actions={<Badge tone={delta.get() > 0 ? 'success' : delta.get() < 0 ? 'warning' : 'neutral'}>{delta.get() === 0 ? 'No change' : `${signed(delta.get())} vs. start`}</Badge>}>
      <div class="returns">
        <For each={rows.get()} key={(r) => r.label}>{(r) => (
          <div class="comparison" class:trained={r().trained}>
            <span>{r().label}</span>
            <div class="track" aria-hidden="true">
              <div class="bar" style:left={`${scale.get()(Math.min(0, r().value))}%`} style:width={`${Math.abs(scale.get()(r().value) - scale.get()(0))}%`}></div>
              <i style:left={`${scale.get()(0)}%`}></i>
            </div>
            <span class="num">{signed(r().value)}</span>
          </div>
        )}</For>
        <p>Mean total reward from the same {props.report.episodes} unseen starts, up to {props.report.max_steps} steps each. Higher is better.</p>
      </div>
    </Panel>
  );
}

/** Step-by-step metrics, available as soon as the first world update arrives. */
function LearningCurve(props: { run: WorldRlExperiment }) {
  const selected = signal<Metric | null>(null);
  const metric = computed<Metric>(() => selected.get() ?? (props.run.curve.length ? 'imagined_return' : 'world_loss'));
  const series = computed(() => {
    const key = metric.get();
    const points = key === 'world_loss'
      ? props.run.world_losses.map((y, i) => ({ x: i + 1, y }))
      : props.run.curve.map((p) => ({ x: p.iteration, y: p[key] }));
    return [{ id: key, label: metrics.find((m) => m.value === key)!.label, color: 'var(--chart-1)', points }];
  });
  const report = () => props.run.report;
  return (
    <Panel title="Learning curve" actions={
      <Select<Metric> size="sm" label="Training metric" value={metric.get()} onchange={(v) => selected.set(v)}
        options={metrics.map((m) => ({ ...m, disabled: m.value !== 'world_loss' && !props.run.curve.length }))} />
    }>
      <LineChart series={series.get()} height={156} label={series.get()[0]!.label}
        xInteger xTitle={(x) => `${metric.get() === 'world_loss' ? 'Update' : 'Iteration'} ${x}`}
        curve="linear" endDots valueFormat={(n) => n.toFixed(4)} />
      <div class="footnote">
        <p>{notes[metric.get()]}</p>
        {report() ? <span class="num">{report()!.world_steps} world · {report()!.actor_steps} actor · {report()!.critic_steps} critic updates</span> : null}
      </div>
    </Panel>
  );
}

// Keep the same metric picker mounted while the replay and measured results arrive.
export default function RlResults(props: { run: WorldRlExperiment }) {
  const report = () => props.run.report;
  const analysis = signal<HTMLElement>();
  effect(() => {
    if (report()) analysis.get()?.querySelector('select:focus')?.scrollIntoView({ block: 'nearest' });
  });
  return (
    <div class="results" class:solo={!report()} data-rl-report={report() ? '' : undefined}>
      {report() ? <Key when={report()}><Replay frames={report()!.replay} /></Key> : null}
      <div class="analysis" ref={analysis}>
        {report() ? <Returns report={report()!} /> : null}
        <LearningCurve run={props.run} />
      </div>
    </div>
  );
}

css`
  .results { display: grid; grid-template-columns: minmax(280px, 2fr) minmax(0, 3fr); gap: var(--space-4); align-items: start; }
  .results.solo { grid-template-columns: minmax(0, 1fr); }
  .analysis, .returns, .transport { min-width: 0; display: grid; gap: var(--space-4); }
  .returns, .transport { gap: var(--space-3); }
  .stage { display: grid; place-items: center; min-height: 224px; padding: var(--space-4); background: var(--bg-inset); border-block-end: 1px solid var(--line-subtle); }
  .stage img { width: min(100%, 248px); aspect-ratio: 1; image-rendering: pixelated; }
  .transport { padding: var(--space-4); }
  .reward-track { display: flex; align-items: center; gap: var(--space-3); }
  .marks { display: flex; align-items: center; gap: 1px; min-width: 0; flex: 1; height: 16px; }
  .marks i { position: relative; height: 100%; flex: 1; }
  .marks i::before { content: ''; position: absolute; inset: calc(50% - 1px) 0; background: var(--line-strong); border-radius: 1px; }
  .marks i.gain::before { top: 0; bottom: 8px; background: var(--success-text); }
  .marks i.loss::before { top: 8px; bottom: 0; background: var(--danger-text); }
  .marks i.here::after { content: ''; position: absolute; inset: auto 0 -4px; height: 2px; background: var(--text-primary); }
  .playback { display: flex; justify-content: center; gap: var(--space-2); }
  .readout { display: grid; grid-template-columns: minmax(0, 1.3fr) 1fr 1fr auto; gap: var(--space-3); padding: var(--space-4); border-top: 1px solid var(--line-subtle); margin: 0; }
  .readout dd { margin: var(--space-1) 0 0; font-weight: var(--weight-semibold); text-transform: capitalize; overflow-wrap: anywhere; }
  .readout dt, .returns p, .footnote, .missing { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .comparison { display: grid; grid-template-columns: 104px minmax(0, 1fr) 72px; gap: var(--space-2); align-items: center; color: var(--text-secondary); }
  .comparison.trained { color: var(--text-primary); font-weight: var(--weight-semibold); }
  .comparison .num { text-align: right; }
  .track { position: relative; height: 8px; background: var(--bg-active); border-radius: var(--radius-sm); }
  .track i { position: absolute; width: 1px; inset-block: -2px; background: var(--line-strong); }
  .bar { position: absolute; height: 100%; background: var(--text-tertiary); border-radius: var(--radius-sm); }
  .trained .bar { background: var(--chart-1); }
  .footnote { margin-top: var(--space-2); display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-4); justify-content: space-between; }
  .missing { padding: var(--space-4); }
  @media (max-width: 767px) {
    .results { grid-template-columns: minmax(0, 1fr); }
    .stage img { width: min(100%, 192px); }
  }
`;
