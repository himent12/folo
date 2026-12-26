// Step 3 of RL Studio: configure RL training hyperparameters, launch multi-env training, and watch live SSE progress.
import Play from '$icons/play';
import { computed, css, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { RlBaseModel, RlEnv, RlPreset, RlRun, SystemInfo } from '$lib/api/types';
import { count, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Switch from '$lib/ui/Switch';
import { toast } from '$lib/ui/toast';
import { SubmitAction, formRequest } from './Controls';
import LiveRunMonitor from './LiveRunMonitor';
import { BASE_KIND_LABEL, PRESET_DEFAULTS } from './state';

const PRESET_OPTIONS: { value: RlPreset; label: string }[] = [
  { value: 'fast', label: 'Fast' },
  { value: 'balanced', label: 'Balanced' },
  { value: 'sota', label: 'SOTA' },
];

// Use the same bounds in the input and request. Invalid entries fall back to Balanced.
function presetField(key: keyof typeof PRESET_DEFAULTS.balanced, id: string, label: string, min: number, max: number, hint?: string) {
  const fallback = PRESET_DEFAULTS.balanced[key];
  const value = signal<string | number>(String(fallback));
  return {
    apply: (preset: RlPreset) => value.set(String(PRESET_DEFAULTS[preset][key])),
    read() {
      const raw = String(value.peek() ?? '').trim();
      const n = Number(raw);
      return raw && Number.isInteger(n) && n >= min && n <= max ? n : fallback;
    },
    input: () => (
      <Field label={label} for={id} hint={hint}>
        <Input id={id} type="number" min={min} max={max} bind:value={value} />
      </Field>
    ),
  };
}

export default function RunPanel(props: {
  baseModel: RlBaseModel | null;
  selectedEnvs: RlEnv[];
  selectedCount: number;
  system: SystemInfo | undefined;
  activeRun: RlRun | null;
  onStarted: (run: RlRun) => void;
  onRefresh: () => void;
  onContinuePolicy: (policyId: string) => void;
}) {
  const runName = signal('');
  const preset = signal<RlPreset>('balanced');
  const iterations = presetField('iterations', 'rl-iters', 'Iterations', 1, 500);
  const episodes = presetField('episodesPerEnv', 'rl-eps', 'Episodes / env', 1, 64);
  const dyna = presetField('dynaRounds', 'rl-dyna', 'Dyna rounds', 1, 100);
  const horizon = presetField('horizon', 'rl-horizon', 'Horizon', 1, 64);
  const adapt = presetField('adaptEpochs', 'rl-adapt', 'Adapt epochs', 0, 50, 'Dynamics warm-up before RL.');
  const fields = [iterations, episodes, dyna, horizon];
  const device = signal('auto');
  const ranked = signal(false);
  const { busy, error, submit } = formRequest();

  const needsAdapt = computed(() => !!props.baseModel && (props.baseModel.kind === 'detect' || props.baseModel.kind === 'world'));
  const deviceOptions = computed(() => {
    const gpus = (props.system?.gpus ?? []).map((g) => ({ value: `gpu:${g.ordinal}`, label: `gpu:${g.ordinal} (${g.name})` }));
    return [{ value: 'auto', label: 'auto (recommended)' }, ...gpus, { value: 'cpu', label: 'cpu' }];
  });

  function applyPreset(next: RlPreset) {
    preset.set(next);
    for (const field of fields) field.apply(next);
    adapt.apply(next);
  }

  const gateReason = computed(() =>
    !props.baseModel ? 'Select a base model in Step 1'
      : props.selectedEnvs.length !== props.selectedCount ? 'Load all selected environments in Step 2 or clear the selection'
      : props.selectedEnvs.length === 0 ? 'Select at least one RL environment in Step 2'
      : null,
  );

  function launch() {
    const base = props.baseModel;
    if (!base || gateReason.peek()) return;
    void submit(() => hub.api.createRlRun({
      name: runName.peek().trim() || null,
      base_model_id: base.id,
      env_ids: props.selectedEnvs.map((e) => e.id),
      preset: preset.peek(),
      iterations: iterations.read(),
      episodes_per_env: episodes.read(),
      dyna_rounds: dyna.read(),
      horizon: horizon.read(),
      adapt_epochs: needsAdapt.peek() ? adapt.read() : 0,
      device: device.peek(),
      ranked: ranked.peek(),
    }), (run) => {
      props.onStarted(run);
      toast.success('RL training started', `${run.name} across ${count(run.env_ids.length, 'environment')}.`);
    });
  }

  return (
    <div class="run-panel-wrap">
      <Panel title="3. Launch RL training" meta={props.selectedCount ? `${count(props.selectedCount, 'env')} selected` : 'Pick environments above'}>
        <div class="launch-grid">
          <div class="summary-bar">
            <Meta>
              <span>
                Base:{' '}
                <b>{props.baseModel ? `${props.baseModel.name} (${BASE_KIND_LABEL[props.baseModel.kind]})` : 'None selected'}</b>
              </span>
              <span class="num">
                Environments: <b>{num(props.selectedCount)}</b>
              </span>
            </Meta>
            {props.selectedEnvs.length > 0 ? (
              <div class="sel-badges">
                {props.selectedEnvs.slice(0, 4).map((e) => <Badge tone="neutral">{e.name}</Badge>)}
                {props.selectedEnvs.length > 4 ? <Badge tone="outline">{`+${props.selectedEnvs.length - 4} more`}</Badge> : null}
              </div>
            ) : null}
          </div>

          <div class="cfg-row">
            <Field label="Preset">
              <Segmented<RlPreset> size="sm" label="RL training preset" value={preset.get()} onchange={applyPreset} options={PRESET_OPTIONS} />
            </Field>
            <Field label="Run name" for="rl-run-name">
              <Input id="rl-run-name" bind:value={runName} placeholder={props.baseModel ? `${props.baseModel.name}-rl` : 'Auto-generated'} />
            </Field>
            <Field label="Device" for="rl-device">
              <Select id="rl-device" bind:value={device} options={deviceOptions.get()} />
            </Field>
          </div>

          <div class="num-grid">
            {fields.map((field) => field.input())}
            {needsAdapt.get() ? adapt.input() : null}
          </div>

          <div class="launch-foot">
            <Switch
              label="Ranked imagined-action optimization"
              hint="Rank competing imagined rollouts from shared replay states."
              bind:checked={ranked}
            />
            <SubmitAction icon={Play} busy={busy.get()} reason={gateReason.get()} submit={launch} label="Start RL training" />
          </div>

          {error.get() ? <ErrorState error={error.get()} title="Could not start RL training" compact /> : null}
        </div>
      </Panel>

      {props.activeRun ? (
        <LiveRunMonitor run={props.activeRun} onRefresh={props.onRefresh} onContinuePolicy={props.onContinuePolicy} />
      ) : null}
    </div>
  );
}

css`
  .run-panel-wrap { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); }
  .launch-grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); }
  .summary-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .summary-bar b { color: var(--text-primary); font-weight: var(--weight-semibold); }
  .sel-badges { display: flex; flex-wrap: wrap; gap: var(--space-1); min-width: 0; }
  .sel-badges :global(.badge) { max-width: 100%; height: auto; min-height: 20px; padding-block: 2px; line-height: var(--type-sm-line); white-space: normal; overflow-wrap: anywhere; }
  .cfg-row { display: grid; grid-template-columns: auto minmax(180px, 1fr) minmax(180px, 1fr); gap: var(--space-3); align-items: end; }
  .num-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: var(--space-3); }
  .launch-foot { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-4); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  @media (max-width: 1023px) { .cfg-row { grid-template-columns: minmax(0, 1fr); } }
`;
