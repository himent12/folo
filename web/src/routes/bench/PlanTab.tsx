// Conditions / plan editor tab on a benchmark page, plus "Design the plan with an agent" dialog.
import Eye from '$icons/eye';
import Lock from '$icons/lock';
import RotateCw from '$icons/rotate-cw';
import Sparkles from '$icons/sparkles';
import { bindable, computed, createUniqueId, css, effect, For, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Bench, BenchCatalog, BenchCondition, BenchDesign, BenchPlan, BenchPlanCondition, LabelAgent } from '$lib/api/types';
import { diffPlans, planCondition, planPasses, setWeight, toggleCondition, toggleSeverity, unreadableWeight, weightError, type PlanChange } from '$lib/bench/plan';
import { DESIGN_NOTE_MAX, GROUP_NAME, GROUPS, SEVERITIES } from '$lib/bench/rules';
import { AGENT_NAME } from '$lib/label';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Spinner from '$lib/ui/Spinner';
import Switch from '$lib/ui/Switch';
import TextArea from '$lib/ui/TextArea';
import { tooltip } from '$lib/ui/tooltip';
import AgentFields from '../label/AgentFields';
import type { AgentChoice } from '../label/agentChoice';
import { modelLabel, usageFacts } from '../label/words';
import Callout from '../run/Callout';
import { agentMissingWhy, DialogFooter } from './dialogForm';
import Preview from './Preview';
import { conditionsText, FROZEN } from './words';

export interface PlanTabProps {
  bench: Bench;
  editable: boolean;
  catalog: BenchCatalog;
  agents?: readonly LabelAgent[];
  draft?: BenchPlan;
  typed?: Record<string, string>;
  error: string | null;
  elsewhere: boolean;
  dirty: boolean;
  hasUnreadable?: boolean;
  saving: boolean;
  onsave: () => void;
  ondiscard: () => void;
  ondesign: () => void;
  designWhy: string | null;
}

export default function PlanTab(props: PlanTabProps) {
  const draft = bindable(props, 'draft') as Signal<BenchPlan>, typed = bindable(props, 'typed') as Signal<Record<string, string>>;
  const plan = computed(() => (props.editable ? draft.get() : props.bench.plan));
  const preview = signal(untrack(() => props.bench.plan.conditions[0]?.condition ?? props.catalog.conditions[0]?.id ?? 'haze'));
  const severity = signal(3);
  const error = () => (props.editable ? props.error : null);

  const groups = computed(() => GROUPS.map((g) => ({ g, conditions: props.catalog.conditions.filter((c) => c.group === g) })).filter((x) => x.conditions.length));
  const designer = computed(() => {
    const by = plan.get().designed_by;
    if (!by) return null;
    const matched = props.agents?.find((x) => x.id === by.agent);
    const label = by.model ? (matched?.models.find((m) => m.id === by.model)?.label ?? `${by.model[0]!.toUpperCase()}${by.model.slice(1)}`) : null;
    return `${AGENT_NAME[by.agent]}${label ? ` (${label})` : ''}`;
  });
  const isDefault = computed(() => {
    const p = plan.get();
    return !p.designed_by && p.conditions.length === props.catalog.default_plan.conditions.length && p.conditions.every((c) => c.weight === 1 && c.severities.join() === '1,3,5');
  });

  function setTyped(id: string, v: string) {
    typed.set({ ...typed.peek(), [id]: v });
    const w = Number(v);
    if (v.trim() && Number.isFinite(w)) draft.set(setWeight(draft.peek(), id, w));
  }
  function show(id: string) {
    preview.set(id);
    const c = planCondition(plan.peek(), id);
    if (c && !c.severities.includes(severity.peek())) severity.set(c.severities.at(-1) ?? 3);
  }

  const row = (c: () => BenchCondition) => {
    const pc = computed(() => planCondition(plan.get(), c().id));
    const on = () => !!pc.get();
    const wErr = () => (!pc.get() || !props.editable ? null : unreadableWeight(typed.get()[c().id]) ? weightError(Number.NaN) : weightError(pc.get()!.weight));
    return (
      <li class="cond" class:off={!on()} class:shown={preview.get() === c().id}>
        <div class="c-main">
          {props.editable ? (
            <Switch label={c().name} hint={c().description} checked={on()} onchange={(v) => draft.set(toggleCondition(draft.peek(), c().id, v, props.catalog, props.bench.plan))} />
          ) : <><span class="c-name">{c().name}</span><span class="c-desc">{c().description}</span></>}
        </div>
        {pc.get() ? (
          <>
            <div class="c-sev" role="group" aria-label={`Severities of ${c().name}`}>
              <For each={SEVERITIES} key={(s) => s}>
                {(s) => {
                  const has = () => pc.get()!.severities.includes(s()), only = () => has() && pc.get()!.severities.length === 1;
                  return (
                    <>
                      {props.editable ? (
                        <button type="button" class="sev" class:has={has()} aria-pressed={has()} aria-label={`Severity ${s()}`} disabled={only()} use:tooltip={only() ? 'A condition runs at one severity at least: turn it off instead' : null} onclick={() => draft.set(toggleSeverity(draft.peek(), c().id, s()))}>{s()}</button>
                      ) : <span class="sev static" class:has={has()} aria-label={has() ? `Severity ${s()}: runs` : `Severity ${s()}: not run`}>{s()}</span>}
                    </>
                  );
                }}
              </For>
            </div>
            <div class="c-weight">
              {props.editable ? (
                <label class="w">
                  <span class="w-x" aria-hidden="true">×</span>
                  <input type="number" min="0.5" max="10" step="0.5" inputmode="decimal" aria-label={`Weight of ${c().name}`} aria-invalid={wErr() ? 'true' : undefined} value={typed.get()[c().id] ?? String(pc.get()!.weight)} oninput={(e) => setTyped(c().id, e.currentTarget.value)} />
                </label>
              ) : <span class="w-static num" aria-label={`Weight ${pc.get()!.weight}`}>× {pc.get()!.weight}</span>}
            </div>
          </>
        ) : <div class="c-not">Not in the plan</div>}
        <div class="c-eye"><Button variant="ghost" size="sm" icon={Eye} aria-label={`Preview ${c().name}`} aria-pressed={preview.get() === c().id} onclick={() => show(c().id)} /></div>
        {pc.get()?.why ? <span class="c-why"><Sparkles size={12} strokeWidth={1.75} aria-hidden="true" /><span>{pc.get()!.why}</span></span> : null}
        {wErr() ? <p class="c-err" role="alert">{c().name}: {wErr()}.</p> : null}
      </li>
    );
  };

  return (
    <div class="tab">
      {!props.editable ? (
        <div class="frozen">
          <Callout tone="neutral" icon={Lock} title={FROZEN} role="note">
            To change it, delete those entries (failed and stopped ones do not count) or make a new benchmark with the plan you want.
          </Callout>
        </div>
      ) : null}
      <div class="grid">
        <div class="plan">
          <Panel
            title="Plan"
            meta={`${plan.get().conditions.length} of ${props.catalog.conditions.length} conditions · ${planPasses(plan.get())} severities`}
            class={props.editable && (props.dirty || props.saving) ? 'unsaved-plan' : ''}
            pad="none"
            actions={() => (
              <>
                {props.editable ? (
                  props.dirty || props.saving ? (
                    <>
                      <span class="unsaved" data-gate-why>Unsaved changes</span>
                      <Button variant="ghost" size="sm" disabled={props.saving} onclick={props.ondiscard}>Discard</Button>
                      <Gate reason={error() ? 'Fix the plan first' : null}>
                        {(why) => <Button variant="primary" size="sm" loading={props.saving} disabled={!!why()} aria-describedby={why()} onclick={props.onsave}>Save plan</Button>}
                      </Gate>
                    </>
                  ) : (
                    <>
                      {props.hasUnreadable ? <Button variant="ghost" size="sm" onclick={props.ondiscard}>Discard</Button> : null}
                      <Gate reason={props.designWhy}>
                        {(why) => <Button size="sm" icon={Sparkles} disabled={!!why()} aria-describedby={why()} onclick={props.ondesign}>Design with an agent</Button>}
                      </Gate>
                    </>
                  )
                ) : null}
              </>
            )}
          >
            <div class="about">
              {designer.get() ? (
                <>
                  <p class="by"><Sparkles size={14} strokeWidth={1.75} aria-hidden="true" /><span>Designed by {designer.get()}{props.dirty ? ' · not saved yet' : ''}</span></p>
                  {plan.get().rationale ? <p class="rationale">{plan.get().rationale}</p> : null}
                </>
              ) : (
                <p class="rationale">
                  {isDefault.get()
                    ? 'The default plan: every condition at severities 1, 3 and 5, each counting the same. Weight what your camera meets, or let an agent design it from the description.'
                    : !plan.get().conditions.length
                      ? 'No conditions: entries run the unchanged images only, and the score has no robustness axis.'
                      : 'Written by hand.'}
                </p>
              )}
              {error() ? <p class="plan-err" role="alert">{error()}</p> : null}
              {props.editable && props.elsewhere ? (
                <p class="plan-elsewhere" role="status">Changed elsewhere while you edited: the plan was saved from another tab or window. Save plan replaces it with yours; Discard shows it.</p>
              ) : null}
            </div>
            <For each={groups.get()} key={(x) => x.g}>
              {(x) => (
                <section class="group" aria-labelledby={`grp-${x().g}`}>
                  <h3 class="group-label" id={`grp-${x().g}`}>{GROUP_NAME[x().g]}</h3>
                  <ul><For each={x().conditions} key={(c) => c.id}>{(c) => row(c)}</For></ul>
                </section>
              )}
            </For>
          </Panel>
        </div>
        <aside class="rail" aria-label="Preview">
          <Preview bench={props.bench} catalog={props.catalog} bind:condition={preview} bind:severity={severity} />
        </aside>
      </div>
    </div>
  );
}

export interface DesignDialogProps {
  open?: boolean;
  bench: Bench;
  catalog: BenchCatalog;
  current: BenchPlan;
  agents: readonly LabelAgent[] | undefined;
  agentsError: unknown;
  retryAgents: () => void;
  choice: AgentChoice;
  onuse: (plan: BenchPlan) => void;
}

/** "Design the plan with an agent" dialog: asks an agent once for a plan and previews the diff against current. */
export function DesignDialog(props: DesignDialogProps) {
  const open = bindable(props, 'open', false), uid = createUniqueId();
  const note = signal(''), step = signal<'ask' | 'asking' | 'proposal'>('ask'), design = signal<BenchDesign | null>(null), error = signal<unknown>(undefined);
  let ctrl: AbortController | null = null;
  effect(() => {
    if (open.get()) return;
    ctrl?.abort(); ctrl = null; step.set('ask'); design.set(null); error.set(undefined);
  });
  const agent = computed(() => props.choice.agent);
  const asked = computed(() => (agent.get() ? `${agent.get()!.name} (${modelLabel(props.choice.model || null, agent.get()!)})` : 'The agent'));
  const why = computed(() => agentMissingWhy(agent.get(), props.agents) ?? (note.get().length > DESIGN_NOTE_MAX ? 'Shorten the note first' : null));
  async function ask() {
    const a = props.choice.request();
    if (!a) return;
    ctrl?.abort(); ctrl = new AbortController();
    const sig = ctrl.signal;
    step.set('asking'); error.set(undefined);
    try {
      const d = await hub.api.designBench(props.bench.id, { agent: a.agent, model: a.model, effort: a.effort, note: note.peek().trim() }, sig);
      if (!sig.aborted) (design.set(d), step.set('proposal'));
    } catch (e) {
      if (!sig.aborted) (error.set(e), step.set('ask'));
    }
  }
  const diff = computed(() => (design.get() ? diffPlans(props.current, design.get()!.plan, props.catalog.conditions) : null));
  const name = (id: string) => props.catalog.conditions.find((c) => c.id === id)?.name ?? id;
  const sev = (c: BenchPlanCondition | null) => (c ? c.severities.join(', ') : '');
  const proposedBy = computed(() => {
    const by = design.get()?.plan.designed_by;
    return by ? `${AGENT_NAME[by.agent]}${by.model ? ` (${modelLabel(by.model, props.agents?.find((x) => x.id === by.agent))})` : ''}` : asked.get();
  });
  const change = (c: () => PlanChange, kind: 'added' | 'removed' | 'changed') => (
    <li class="ch">
      <span class="ch-head">
        <span class="ch-name">{name(c().condition)}</span>
        <span class="ch-what num">
          {kind === 'added' && c().to ? <Meta><span>severities {sev(c().to)}</span><span>weight {c().to!.weight}</span></Meta>
            : kind === 'removed' ? <span>left out</span>
            : c().from && c().to ? <Meta>{c().parts.includes('severities') ? <span>severities {sev(c().from)} → {sev(c().to)}</span> : null}{c().parts.includes('weight') ? <span>weight {c().from!.weight} → {c().to!.weight}</span> : null}</Meta> : null}
        </span>
      </span>
      {c().to?.why ? <span class="ch-why">{c().to!.why}</span> : null}
    </li>
  );
  return (
    <Dialog
      bind:open={open} size={step.get() === 'proposal' ? 'lg' : 'md'}
      title={step.get() === 'proposal' ? 'Proposed plan' : 'Design the plan with an agent'}
      description={step.get() === 'proposal'
        ? `${proposedBy.get()} proposes ${conditionsText(design.get()?.plan.conditions.length ?? 0)} for ${props.bench.name}, set against the current plan. Use this plan puts it in the editor, unsaved.`
        : 'One request, no tools: the agent reads the description, the classes and four of the images, and answers with a plan from the catalog. You see it next to the current plan first.'}
      footer={() => (
        <>
          {step.get() === 'proposal' ? (
            <>
              <Button variant="ghost" onclick={() => open.set(false)}>Discard</Button>
              <Button icon={RotateCw} onclick={() => step.set('ask')}>Ask again</Button>
              <Button variant="primary" onclick={() => { const d = design.peek(); if (d) (props.onuse(d.plan), open.set(false)); }}>Use this plan</Button>
            </>
          ) : step.get() === 'asking' ? (
            <Button onclick={() => open.set(false)}>Cancel</Button>
          ) : (
            <DialogFooter why={why.get()} reason={why.get()} onCancel={() => open.set(false)} onSubmit={ask} icon={error.get() ? RotateCw : Sparkles} submitLabel={error.get() ? 'Try again' : `Ask ${agent.get()?.name ?? 'the agent'}`} />
          )}
        </>
      )}
    >
      {step.get() === 'ask' ? (
        <div class="d-form">
          {error.get() ? <ErrorState error={error.get()} title="The agent did not give a plan" compact /> : null}
          <div class="reads">
            <span class="group-label">What it reads</span>
            {props.bench.description.trim() ? <p class="d-desc">{props.bench.description}</p> : <p class="d-desc none">No description yet: the agent has only the classes and the images to go on. Describe the camera on the benchmark's page first for a plan that fits it.</p>}
            <p class="d-facts num"><Meta><span>{props.bench.classes.length} classes: {props.bench.classes.join(', ')}</span><span>4 of its images</span></Meta></p>
          </div>
          <AgentFields agents={props.agents} agentsError={props.agentsError} retryAgents={props.retryAgents} choice={props.choice} effortHint={(a) => `More effort means more reasoning before it answers. The default, ${a.default_effort}, is enough for one plan.`} />
          <Field label="Note" for={`${uid}-note`} hint="Optional. Anything to add for this request: what matters most, what to leave out.">
            <TextArea id={`${uid}-note`} bind:value={note} rows={2} placeholder="Most footage is at dusk. Ignore compression: the camera records to a card." />
          </Field>
        </div>
      ) : step.get() === 'asking' ? (
        <div class="asking" role="status">
          <Spinner size={16} />
          <div class="a-text">
            <p class="a-title">{asked.get()} is designing the plan</p>
            <p class="a-sub">One request in flight, with the description, {props.bench.classes.length} classes and 4 images. It can take up to two minutes.</p>
          </div>
        </div>
      ) : design.get() && diff.get() ? (
        <div class="proposal">
          {design.get()!.plan.rationale ? <div class="p-rationale"><span class="group-label">Why</span><p>{design.get()!.plan.rationale}</p></div> : null}
          <p class="p-sum num"><Meta><span>{conditionsText(design.get()!.plan.conditions.length)}</span><span>{planPasses(design.get()!.plan)} severities</span><For each={usageFacts(design.get()!.usage)} key={(f) => f}>{(f) => <span>{f()}</span>}</For></Meta></p>
          {diff.get()!.added.length ? <section aria-label="Added"><h3 class="group-label">Added · {diff.get()!.added.length}</h3><ul><For each={diff.get()!.added} key={(c) => c.condition}>{(c) => change(c, 'added')}</For></ul></section> : null}
          {diff.get()!.changed.length ? <section aria-label="Changed"><h3 class="group-label">Changed · {diff.get()!.changed.length}</h3><ul><For each={diff.get()!.changed} key={(c) => c.condition}>{(c) => change(c, 'changed')}</For></ul></section> : null}
          {diff.get()!.removed.length ? <section aria-label="Left out"><h3 class="group-label">Left out · {diff.get()!.removed.length}</h3><p class="removed">{diff.get()!.removed.map((c) => name(c.condition)).join(', ')}</p></section> : null}
          {diff.get()!.kept.length ? <section aria-label="Kept"><h3 class="group-label">Kept as they are · {diff.get()!.kept.length}</h3><ul><For each={diff.get()!.kept} key={(c) => c.condition}>{(c) => <>{c().to?.why ? change(c, 'changed') : <li class="ch"><span class="ch-name">{name(c().condition)}</span></li>}</>}</For></ul></section> : null}
        </div>
      ) : null}
    </Dialog>
  );
}

css`
  .tab, .d-form, .proposal { display: grid; gap: var(--space-4); }
  .d-form :global(.seg) { justify-self: start; }
  .grid { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .plan :global(.panel.unsaved-plan > header) { position: sticky; top: var(--size-topbar); z-index: var(--z-sticky); background: var(--bg-panel); border-bottom: 1px solid var(--line-subtle); border-radius: var(--radius-lg) var(--radius-lg) 0 0; }
  .rail { position: sticky; top: calc(var(--size-topbar) + var(--space-4)); min-width: 0; }
  .about { display: grid; gap: var(--space-2); padding: 0 var(--space-4) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .by { display: flex; align-items: center; gap: var(--space-2); font-weight: var(--weight-medium); }
  .by :global(svg) { color: var(--text-tertiary); }
  .rationale { color: var(--text-secondary); max-inline-size: none; }
  .plan-err, .c-err { font-size: var(--type-sm-size); color: var(--danger-text); }
  .plan-elsewhere { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .unsaved { font-size: var(--type-sm-size); color: var(--text-secondary); margin-right: var(--space-1); }
  .group + .group { border-top: 1px solid var(--line-subtle); }
  .group .group-label { padding: var(--space-3) var(--space-4) var(--space-1); }
  .cond { display: grid; grid-template-columns: minmax(0, 1fr) 136px 72px auto; align-items: center; column-gap: var(--space-4); padding: var(--space-3) var(--space-3) var(--space-3) var(--space-4); }
  .cond.shown { background: var(--bg-active); box-shadow: var(--select-bar); }
  .c-main { display: grid; gap: 2px; min-width: 0; }
  .c-main :global(.switch .label), .c-name, .a-title, .ch-name { font-weight: var(--weight-medium); }
  .cond.off .c-main :global(.switch .label), .cond.off .c-name { color: var(--text-secondary); }
  .c-main :global(.switch .hint) { max-inline-size: none; }
  .c-desc, .c-why { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .c-why { grid-column: 1; display: grid; grid-template-columns: 12px minmax(0, 1fr); gap: 6px; margin-top: var(--space-2); color: var(--text-secondary); }
  .c-why :global(svg) { margin-top: 2px; color: var(--text-tertiary); }
  .c-sev { display: flex; gap: var(--space-1); }
  .c-not { grid-column: span 2; justify-self: start; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .sev { position: relative; display: grid; place-items: center; width: 24px; height: 24px; border-radius: var(--radius-sm); border: 1px solid var(--line-control); background: none; color: var(--text-tertiary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .sev.has { border-color: var(--text-primary); background: var(--bg-active); color: var(--text-primary); font-weight: var(--weight-medium); }
  @media (hover: hover) { button.sev:hover:not(:disabled):not(.has) { border-color: var(--line-control-hover); color: var(--text-primary); } }
  button.sev:disabled { cursor: not-allowed; }
  @media (pointer: coarse) {
    .sev { width: 40px; height: 40px; }
    button.sev::after { content: ''; position: absolute; inset: -2px; }
  }
  .sev.static { border-color: transparent; color: var(--text-tertiary); }
  .sev.static.has { border-color: transparent; background: var(--bg-active); color: var(--text-primary); font-weight: var(--weight-medium); }
  .c-weight { justify-self: end; }
  .w { display: flex; align-items: center; gap: 2px; height: var(--control-md); padding: 0 var(--space-2); border-radius: var(--radius-md); border: 1px solid var(--line-control); background: var(--bg-panel); }
  .w:has(input:focus-visible) { outline: var(--size-focus-ring) solid var(--focus); outline-offset: var(--size-focus-offset); }
  .w:has(input[aria-invalid='true']) { border-color: var(--danger-solid); }
  .w-x { color: var(--text-tertiary); }
  .w input { width: 40px; border: 0; background: none; color: var(--text-primary); font: inherit; font-variant-numeric: tabular-nums; text-align: right; outline: none; }
  @media (pointer: coarse) { .w input { font-size: var(--type-lg-size); } }
  .w-static, .d-desc.none, .d-facts, .a-sub, .removed { color: var(--text-secondary); }
  .c-err { grid-column: 1 / -1; margin-top: var(--space-1); }
  .reads { display: grid; gap: var(--space-1); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-raised); }
  .d-desc { color: var(--text-primary); }
  .d-facts, .p-sum, .ch-why { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .asking { display: grid; grid-template-columns: 16px minmax(0, 1fr); gap: var(--space-3); align-items: start; padding: var(--space-3) 0 var(--space-2); }
  .p-rationale { display: grid; gap: var(--space-1); }
  .p-rationale p { color: var(--text-primary); font-weight: var(--weight-regular); }
  .proposal section { display: grid; gap: var(--space-2); }
  .proposal ul { display: grid; border-top: 1px solid var(--line-subtle); }
  .ch { display: grid; gap: 2px; padding: var(--space-2) 0; border-bottom: 1px solid var(--line-subtle); }
  .ch-head { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-3); }
  .ch-what { font-size: var(--type-sm-size); color: var(--text-secondary); text-align: right; }
  @media (max-width: 1023px) {
    .grid { grid-template-columns: minmax(0, 1fr); }
    .rail { position: static; order: -1; }
    .cond { padding-top: var(--space-2); padding-bottom: var(--space-2); }
    .cond:not(.shown) .c-main :global(.switch .hint), .cond:not(.shown) .c-desc { display: none; }
  }
  @media (max-width: 767px) {
    .cond { grid-template-columns: minmax(0, 1fr) auto auto; row-gap: var(--space-2); padding-right: var(--space-2); }
    .c-main { grid-row: 1; grid-column: 1 / span 2; }
    .c-eye { grid-row: 1; grid-column: 3; align-self: start; }
    .c-sev { grid-row: 2; grid-column: 1; }
    .c-weight { grid-row: 2; grid-column: 2; }
    .c-not { grid-row: 2; grid-column: 1 / span 2; justify-self: start; }
    .c-why { grid-row: 3; grid-column: 1 / -1; margin-top: 0; }
    .ch-head { flex-wrap: wrap; }
    .ch-what { text-align: left; }
  }
`;
