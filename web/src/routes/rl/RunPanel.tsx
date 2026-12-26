// Step 3 of RL Studio: configure RL training hyperparameters, launch multi-env training, and watch live SSE progress.
import Play from '$icons/play';
import { computed, css, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { RlBaseModel, RlEnv, RlPreset, RlRun, SystemInfo } from '$lib/api/types';
import { count, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Switch from '$lib/ui/Switch';
import { toast } from '$lib/ui/toast';
import LiveRunMonitor from './LiveRunMonitor';
import { BASE_KIND_LABEL, PRESET_DEFAULTS } from './state';

const PRESET_OPTIONS: { value: RlPreset; label: string }[] = [
  { value: 'fast', label: 'Fast' },
  { value: 'balanced', label: 'Balanced' },
  { value: 'sota', label: 'SOTA' },
];

const parseIntPos = (s: string | number, fallback: number, min = 1, max = 500) => {
  const raw = String(s ?? '').trim();
  if (!raw) return fallback;
  const n = Number(raw);
  return Number.isInteger(n) && n >= min && n <= max ? n : fallback;
};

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
  const iterations = signal<string | number>(String(PRESET_DEFAULTS.balanced.iterations));
  const episodesPerEnv = signal<string | number>(String(PRESET_DEFAULTS.balanced.episodesPerEnv));
  const dynaRounds = signal<string | number>(String(PRESET_DEFAULTS.balanced.dynaRounds));
  const horizon = signal<string | number>(String(PRESET_DEFAULTS.balanced.horizon));
  const adaptEpochs = signal<string | number>(String(PRESET_DEFAULTS.balanced.adaptEpochs));
  const device = signal('auto');
  const ranked = signal(false);
  const starting = signal(false);
  const startErr = signal<unknown>(null);

  const needsAdapt = computed(() => !!props.baseModel && (props.baseModel.kind === 'detect' || props.baseModel.kind === 'world'));
  const deviceOptions = computed(() => {
    const gpus = (props.system?.gpus ?? []).map((g) => ({ value: `gpu:${g.ordinal}`, label: `gpu:${g.ordinal} (${g.name})` }));
    return [{ value: 'auto', label: 'auto (recommended)' }, ...gpus, { value: 'cpu', label: 'cpu' }];
  });

  function applyPreset(next: RlPreset) {
    preset.set(next);
    const d = PRESET_DEFAULTS[next];
    iterations.set(String(d.iterations));
    episodesPerEnv.set(String(d.episodesPerEnv));
    dynaRounds.set(String(d.dynaRounds));
    horizon.set(String(d.horizon));
    adaptEpochs.set(String(d.adaptEpochs));
  }

  const gateReason = computed(() =>
    !props.baseModel ? 'Select a base model in Step 1'
      : props.selectedEnvs.length !== props.selectedCount ? 'Load all selected environments in Step 2 or clear the selection'
      : props.selectedEnvs.length === 0 ? 'Select at least one RL environment in Step 2'
      : null,
  );

  async function launch() {
    const base = props.baseModel;
    if (!base || gateReason.peek() || starting.peek()) return;
    starting.set(true);
    startErr.set(null);
    try {
      const run = await hub.api.createRlRun({
        name: runName.peek().trim() || null,
        base_model_id: base.id,
        env_ids: props.selectedEnvs.map((e) => e.id),
        preset: preset.peek(),
        iterations: parseIntPos(iterations.peek(), 20, 1, 500),
        episodes_per_env: parseIntPos(episodesPerEnv.peek(), 4, 1, 64),
        dyna_rounds: parseIntPos(dynaRounds.peek(), 2, 1, 100),
        horizon: parseIntPos(horizon.peek(), 6, 1, 64),
        adapt_epochs: needsAdapt.peek() ? parseIntPos(adaptEpochs.peek(), 2, 0, 50) : 0,
        device: device.peek(),
        ranked: ranked.peek(),
      });
      props.onStarted(run);
      toast.success('RL training started', `${run.name} across ${count(run.env_ids.length, 'environment')}.`);
    } catch (err) {
      startErr.set(err);
    } finally {
      starting.set(false);
    }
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
            <Field label="Iterations" for="rl-iters">
              <Input id="rl-iters" type="number" min={1} max={500} bind:value={iterations} />
            </Field>
            <Field label="Episodes / env" for="rl-eps">
              <Input id="rl-eps" type="number" min={1} max={64} bind:value={episodesPerEnv} />
            </Field>
            <Field label="Dyna rounds" for="rl-dyna">
              <Input id="rl-dyna" type="number" min={1} max={100} bind:value={dynaRounds} />
            </Field>
            <Field label="Horizon" for="rl-horizon">
              <Input id="rl-horizon" type="number" min={1} max={64} bind:value={horizon} />
            </Field>
            {needsAdapt.get() ? (
              <Field label="Adapt epochs" for="rl-adapt" hint="Dynamics warm-up before RL.">
                <Input id="rl-adapt" type="number" min={0} max={50} bind:value={adaptEpochs} />
              </Field>
            ) : null}
          </div>

          <div class="launch-foot">
            <Switch
              label="Ranked imagined-action optimization"
              hint="Rank competing imagined rollouts from shared replay states."
              checked={ranked.get()}
              onchange={(on) => ranked.set(on)}
            />
            <div class="launch-cta">
              <Gate reason={gateReason.get()}>
                {(reason) => (
                  <Button
                    variant="primary"
                    icon={Play}
                    loading={starting.get()}
                    disabled={!!reason()}
                    aria-describedby={reason()}
                    onclick={() => void launch()}
                  >
                    Start RL training
                  </Button>
                )}
              </Gate>
              {gateReason.get() ? <span class="gate-why">{gateReason.get()}</span> : null}
            </div>
          </div>

          {startErr.get() ? <ErrorState error={startErr.get()} title="Could not start RL training" compact /> : null}
        </div>
      </Panel>

      {props.activeRun ? (
        <LiveRunMonitor run={props.activeRun} onRefresh={props.onRefresh} onContinuePolicy={props.onContinuePolicy} />
      ) : null}
    </div>
  );
}

css`
  .run-panel-wrap { display: grid; gap: var(--space-4); }
  .launch-grid { display: grid; gap: var(--space-4); }
  .summary-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .summary-bar b { color: var(--text-primary); font-weight: var(--weight-semibold); }
  .sel-badges { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .cfg-row { display: grid; grid-template-columns: auto minmax(180px, 1fr) minmax(180px, 1fr); gap: var(--space-3); align-items: end; }
  .num-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: var(--space-3); }
  .launch-foot { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-4); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .launch-cta { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); }
  .gate-why { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  @media (max-width: 1023px) { .cfg-row { grid-template-columns: minmax(0, 1fr); } }
`;
