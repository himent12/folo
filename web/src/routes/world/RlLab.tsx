// RL Lab pairs real Omni training with measured simulator outcomes and a recorded example.
import Download from '$icons/download';
import Play from '$icons/play';
import RefreshCw from '$icons/refresh-cw';
import Square from '$icons/square';
import { computed, css, effect, Key, onCleanup, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import { FEATURE_WORLD_RL, type SystemInfo, type WorldRlEnvironment, type WorldRlExperiment } from '$lib/api/types';
import { downloadText } from '$lib/tableExport';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Field from '$lib/ui/Field';
import Input from '$lib/ui/Input';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Segmented from '$lib/ui/Segmented';
import recorded from '../../../../design/rl-example.json';
import RlResults from './RlResults';
import { phaseNames, sessionFor, validSeed } from './rlSession';

const example = recorded as WorldRlExperiment;
const environments = [{ value: 'arena' as const, label: 'Arena' }, { value: 'breakout' as const, label: 'Breakout' }];
const budgets = ['4', '8', '16', '32'].map((value) => ({ value, label: value }));
const title = (e: WorldRlEnvironment) => e === 'arena' ? 'Arena' : 'Breakout';

export default function RlLab(props: { system?: SystemInfo }) {
  const current = computed(() => sessionFor(hub.api, hub.epoch));
  const available = computed(() => hasFeature(props.system, FEATURE_WORLD_RL) && !hub.lacks(FEATURE_WORLD_RL));
  const s = () => current.get();
  const checking = () => s().recovery.get() !== null;
  const waiting = () => s().pending.get() !== null || checking() || data()?.phase === 'cancelling';
  const disabled = () => waiting() || s().running;
  const invalid = () => !validSeed(s().seed.get());
  const data = () => s().data.get();
  const shown = () => data() ?? example;
  const hint = () => s().environment.get() === 'arena'
    ? 'Collect stars and avoid hazards. The actor chooses from nine moves.'
    : 'Keep the ball in play. The actor can move left, stay still or move right.';

  effect(() => {
    const session = s();
    void hub.back;
    if (!available.get()) return;
    untrack(() => session.resume());
    onCleanup(() => session.pause());
  });
  function save() {
    const r = shown();
    downloadText(JSON.stringify(r, null, 2), `folo-rl-${r.config.environment}-${r.config.seed}.json`, 'application/json');
  }

  return (
    <div class="lab">
      {available.get() ? (
        <Panel title="Train a policy" meta="Omni · Server CPU">
          <div class="setup">
            <Field label="Environment">
              <Segmented<WorldRlEnvironment> label="Environment" options={environments} value={s().environment.get()} disabled={disabled()} onchange={(v) => s().environment.set(v)} />
            </Field>
            <Field label="Iterations">
              <Segmented label="Iterations" options={budgets} value={String(s().iterations.get())} disabled={disabled()} onchange={(v) => s().iterations.set(Number(v))} />
            </Field>
            <div class="seed">
              <Field label="Seed" for="rl-seed" error={invalid() ? 'Enter 0–4294967295.' : null}>
                <Input id="rl-seed" inputmode="numeric" value={s().seed.get()} disabled={disabled()} oninput={(e) => s().seed.set(e.currentTarget.value)} />
              </Field>
            </div>
            <div class="launch">
              <Button variant={s().running ? 'secondary' : 'primary'} icon={s().running ? Square : Play}
                disabled={!s().running && invalid()} aria-disabled={waiting() || undefined} aria-busy={waiting() || undefined}
                onkeydown={(e) => { if (e.repeat && e.key === 'Enter') e.preventDefault(); }}
                onclick={() => { if (!waiting()) void (s().running ? s().cancel() : s().start()); }}>
                {checking() ? 'Checking start…' : waiting() ? (s().running ? 'Stopping…' : 'Starting…') : s().running ? 'Stop experiment' : 'Start experiment'}
              </Button>
            </div>
          </div>
          <p class="help">{hint()} Each run starts from scratch.</p>
        </Panel>
      ) : (
        <div class="guide">
          <h2>Reinforcement learning</h2>
          <p>Explore a recorded experiment. To train your own policy, connect to a FOLO server with RL Lab enabled.</p>
        </div>
      )}

      {s().error.get() ? (
        <div class="warning" role="alert">
          <span>{s().error.get()}</span>
          {(s().running || checking()) && available.get() ? <Button size="sm" icon={RefreshCw} onclick={() => void s().refresh()}>Retry</Button> : null}
        </div>
      ) : null}

      <div class="summary" hidden={checking()}>
        <div class="identity">
          {data() ? <Badge tone={shown().phase === 'failed' ? 'danger' : shown().phase === 'completed' ? 'success' : 'neutral'}>{phaseNames[shown().phase]}</Badge>
            : <Badge tone="info">Recorded example</Badge>}
          <h2>{title(shown().config.environment)}</h2>
          <span class="num">Seed {shown().config.seed} · {shown().config.iterations} iterations</span>
        </div>
        {shown().report ? <Button icon={Download} size="sm" onclick={save}>Export JSON</Button> : null}
      </div>

      {s().running ? (
        <div class="progress" role="status">
          <span>{phaseNames[shown().phase]}{shown().phase === 'actor_training' ? ` · ${shown().curve.length} / ${shown().config.iterations}` : ''}</span>
          <span class="num">{Math.floor(shown().progress * 100)}%</span>
          <Progress label="Experiment progress" value={shown().progress} />
        </div>
      ) : null}
      {shown().error ? <p class="warning" role="alert">{shown().error}</p> : null}
      {!checking() && shown().world_losses.length > 0 ? <Key when={shown().id}><RlResults run={shown()} /></Key> : null}
    </div>
  );
}

css`
  .lab { min-width: 0; display: grid; gap: var(--space-4); grid-template-columns: minmax(0, 1fr); }
  .setup, .identity, .summary, .warning { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); }
  .summary[hidden] { display: none; }
  .launch :global([aria-busy="true"]) { cursor: progress; opacity: 0.8; }
  .setup { align-items: flex-start; gap: var(--space-4) var(--space-6); }
  .seed { width: 144px; max-width: 100%; }
  .launch { margin-inline-start: auto; padding-top: var(--space-6); }
  .help, .guide p, .identity { font-size: var(--type-sm-size); color: var(--text-secondary); line-height: var(--type-sm-line); }
  .help { margin-top: var(--space-3); }
  .guide { display: grid; gap: var(--space-1); }
  h2 { font-size: var(--type-lg-size); line-height: var(--type-lg-line); font-weight: var(--weight-semibold); color: var(--text-primary); }
  .identity { gap: var(--space-2); }
  .summary, .warning { justify-content: space-between; }
  .progress { display: grid; grid-template-columns: 1fr auto; gap: var(--space-2); }
  .progress > :last-child { grid-column: 1 / -1; }
  .warning { color: var(--danger-text); overflow-wrap: anywhere; }
  @media (max-width: 767px) {
    .setup { gap: var(--space-3); }
    .launch { padding-top: 0; margin-inline-start: 0; align-self: end; }
    .identity { flex-wrap: wrap; }
  }
`;
