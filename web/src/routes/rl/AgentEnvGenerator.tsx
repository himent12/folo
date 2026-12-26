// Step 2A of RL Studio: generate a tailored batch of RL environments with Codex, Antigravity, or Claude Code.
import CircleAlert from '$icons/circle-alert';
import Sparkles from '$icons/sparkles';
import { computed, css, effect, For, signal } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { GenerateRlEnvsResponse, LabelAgent, RlBaseModel } from '$lib/api/types';
import { count, num, sentence } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import CodeText from '$lib/ui/CodeText';
import Field from '$lib/ui/Field';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Switch from '$lib/ui/Switch';
import TextArea from '$lib/ui/TextArea';
import { toast } from '$lib/ui/toast';
import { AgentChoice } from '../label/agentChoice';
import AgentFields from '../label/AgentFields';
import { modelLabel, usageFacts } from '../label/words';
import Callout from '../run/Callout';
import { quickPromptsFor, type DifficultySpread } from './state';

const COUNT_PRESETS = [
  { value: '2', label: '2' },
  { value: '4', label: '4' },
  { value: '6', label: '6' },
  { value: '8', label: '8' },
] as const;

const SPREAD_OPTIONS: { value: DifficultySpread; label: string }[] = [
  { value: 'curriculum', label: 'Curriculum' },
  { value: 'uniform', label: 'Uniform' },
  { value: 'hard', label: 'Hard' },
];

export default function AgentEnvGenerator(props: {
  baseModel: RlBaseModel | null;
  isActiveBase: (id: string) => boolean;
  selectedIds: readonly string[];
  agents: readonly LabelAgent[] | undefined;
  agentsError: unknown;
  retryAgents: () => void;
  onGenerated: (res: GenerateRlEnvsResponse, autoSelect: boolean) => void;
}) {
  const choice = new AgentChoice(() => props.agents);
  const goal = signal('');
  const countText = signal<string | number>('4');
  const spread = signal<DifficultySpread>('curriculum');
  const busy = signal(false);
  const genErr = signal<unknown>(null);
  const lastRes = signal<GenerateRlEnvsResponse | null>(null);

  // A base switch (even away and back) or leaving Studio retires this form's requests.
  const baseId = computed(() => props.baseModel?.id);
  let revision = 0;
  effect(() => {
    void baseId.get();
    void hub.epoch;
    busy.set(false);
    genErr.set(null);
    lastRes.set(null);
    return () => { revision++; };
  });

  const parsedCount = computed(() => {
    const raw = String(countText.get() ?? '').trim();
    if (!raw) return null;
    const n = Number(raw);
    return Number.isInteger(n) && n >= 1 && n <= 12 ? n : null;
  });
  const countPreset = computed(() => {
    const raw = String(countText.get() ?? '').trim();
    return ['2', '4', '6', '8'].includes(raw) ? raw : '';
  });
  const agent = computed(() => choice.agent);
  const prompts = computed(() => quickPromptsFor(props.baseModel));

  const gateReason = computed(() =>
    !props.baseModel ? 'Select a base model in Step 1 first'
      : !agent.get() ? (props.agents ? 'Install Codex, Antigravity, or Claude Code on the server' : 'Checking available agent CLIs…')
      : parsedCount.get() === null ? 'Choose between 1 and 12 environments'
      : null,
  );

  const errInfo = computed(() => {
    const e = genErr.get();
    if (!e) return null;
    if (e instanceof ApiError) return { message: e.message, hint: e.hint };
    return { message: e instanceof Error ? e.message : String(e), hint: null };
  });

  const lastUsage = computed(() => (lastRes.get() ? usageFacts(lastRes.get()!.usage) : []));

  async function generate() {
    const req = choice.request(), base = props.baseModel, n = parsedCount.peek();
    if (!req || !base || n === null || busy.peek()) return;
    const form = revision, epoch = hub.epoch, selection = props.selectedIds;
    // Registration or navigation can change the live selection before the cleanup effect runs.
    const current = () => form === revision && epoch === hub.epoch && props.isActiveBase(base.id);
    busy.set(true);
    genErr.set(null);
    try {
      const res = await hub.api.generateRlEnvs({
        ...req,
        base_model_id: base.id,
        goal: goal.peek().trim(),
        count: n,
        difficulty_spread: spread.peek(),
      });
      if (epoch !== hub.epoch) return;
      // Each gallery edit replaces the ID array. Always show saved batches, but keep newer picks.
      const autoSelect = current() && selection === props.selectedIds;
      props.onGenerated(res, autoSelect);
      if (!current()) return;
      lastRes.set(res);
      toast.success(`Generated ${count(res.envs.length, 'RL environment')}`,
        autoSelect ? `Selected automatically for ${base.name}.` : 'Saved to the gallery. Your selection is unchanged.');
    } catch (err) {
      if (current()) genErr.set(err);
    } finally {
      if (current()) busy.set(false);
    }
  }

  return (
    <Panel
      title="2. Generate RL environments with AI agent"
      meta={agent.get()?.version ? `${agent.get()!.name} v${agent.get()!.version}` : 'Codex · Antigravity · Claude Code'}
      actions={() => (
        agent.get() ? (
          <Badge tone="accent">{`${agent.get()!.name} · ${modelLabel(choice.model || null, agent.get())}`}</Badge>
        ) : null
      )}
    >
      <div class="gen-layout">
        <div class="col-agent">
          <AgentFields
            agents={props.agents}
            agentsError={props.agentsError}
            retryAgents={props.retryAgents}
            choice={choice}
            effortHint={(a) => `Higher reasoning effort designs richer dynamics and reward shaping with ${a.name}.`}
          />
          {choice.fastOffered && agent.get() ? (
            <Switch
              label="Fast"
              hint={`${agent.get()!.name}'s faster service tier: generates environments sooner and uses more account usage.`}
              checked={choice.fast}
              onchange={(on) => (choice.fast = on)}
            />
          ) : null}
        </div>

        <div class="col-goal">
          <Field
            label="Task / RL goal"
            for="rl-env-goal"
            hint={props.baseModel ? `Describe what ${props.baseModel.name} should master. Leave blank for an automatic curriculum.` : 'Describe the skills, edge cases, or curriculum the agent should design.'}
          >
            <TextArea
              id="rl-env-goal"
              bind:value={goal}
              rows={3}
              placeholder="e.g. Track moving bolts under partial occlusion, then evade fast hazards with sparse rewards..."
            />
          </Field>

          <div class="prompt-chips" role="group" aria-label="Quick RL goal prompts">
            <For each={prompts.get()}>
              {(p) => (
                <button type="button" class="prompt-chip" onclick={() => goal.set(p())}>
                  {p()}
                </button>
              )}
            </For>
          </div>

          <div class="gen-controls">
            <Field label="Environment count" for="rl-env-count" error={parsedCount.get() === null ? 'Enter a whole number from 1 to 12.' : null}>
              <div class="count-row">
                <Segmented
                  size="sm"
                  label="Environment count presets"
                  value={countPreset.get()}
                  onchange={(v) => countText.set(v)}
                  options={[...COUNT_PRESETS]}
                />
                <div class="count-input">
                  <Input id="rl-env-count" type="number" min={1} max={12} bind:value={countText} aria-label="Custom environment count" />
                </div>
              </div>
            </Field>

            <Field label="Difficulty spread">
              <Segmented<DifficultySpread>
                size="sm"
                label="Difficulty spread"
                value={spread.get()}
                onchange={(v) => spread.set(v)}
                options={SPREAD_OPTIONS}
              />
            </Field>
          </div>

          <div class="gen-submit">
            <Gate reason={gateReason.get()}>
              {(reason) => (
                <Button
                  variant="primary"
                  icon={Sparkles}
                  loading={busy.get()}
                  disabled={!!reason()}
                  aria-describedby={reason()}
                  onclick={() => void generate()}
                >
                  {`Generate ${num(parsedCount.get() ?? 4)} ${parsedCount.get() === 1 ? 'environment' : 'environments'}`}
                </Button>
              )}
            </Gate>
            {gateReason.get() ? <span class="gate-why">{gateReason.get()}</span> : null}
          </div>

          {errInfo.get() ? (
            <Callout tone="danger" icon={CircleAlert} title="Environment generation failed" role="alert">
              <CodeText text={sentence(errInfo.get()!.message)} />
              {errInfo.get()!.hint ? <p class="err-hint"><CodeText text={sentence(errInfo.get()!.hint!)} /></p> : null}
            </Callout>
          ) : null}

          {lastRes.get() ? (
            <div class="suite-summary" data-rl-suite-summary role="status">
              <p class="suite-rationale">{lastRes.get()!.rationale ?? `Generated ${count(lastRes.get()!.envs.length, 'environment')}.`}</p>
              {lastUsage.get().length ? (
                <p class="suite-usage num">
                  <Meta>
                    <span>Suite usage</span>
                    <For each={lastUsage.get()}>{(f) => <span>{f()}</span>}</For>
                  </Meta>
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
    </Panel>
  );
}

css`
  .gen-layout { display: grid; grid-template-columns: minmax(260px, 340px) minmax(0, 1fr); gap: var(--space-5); align-items: start; }
  .col-agent, .col-goal { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); min-width: 0; }
  .col-agent :global(.seg) { justify-self: start; }
  .prompt-chips { display: flex; flex-wrap: wrap; gap: var(--space-1-5); }
  .prompt-chip { padding: var(--space-1) var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-default); background: var(--bg-inset); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); text-align: left; cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .prompt-chip:hover { border-color: var(--line-strong); color: var(--text-primary); }
  .gen-controls { display: flex; flex-wrap: wrap; gap: var(--space-4); align-items: start; }
  .count-row { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .count-input { width: 68px; }
  .gen-submit { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); }
  .gate-why { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .err-hint { margin-top: var(--space-1); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .suite-summary { display: grid; gap: var(--space-1); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .suite-rationale { font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-primary); }
  .suite-usage { font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 1023px) { .gen-layout { grid-template-columns: minmax(0, 1fr); } }
`;
