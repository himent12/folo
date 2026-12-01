/**
 * Model and backend pickers for Playground: single-model selector + Run on switch, or Model A / Model B selectors
 * with per-side backend switches, Swap A/B, and Side-by-side / Split layout toggle. Renders in both the 320 px
 * desktop rail (`inRail`) and the full-width toolbar row below 1024 px.
 */
import ArrowLeftRight from '$icons/arrow-left-right';
import ArrowUpRight from '$icons/arrow-up-right';
import { computed, css, type Signal } from 'fw';
import type { Model } from '$lib/api/types';
import { href } from '$lib/router';
import type { ModelChoice } from '$lib/scoreSummary';
import Button from '$lib/ui/Button';
import Segmented from '$lib/ui/Segmented';
import Select, { type SelectOption } from '$lib/ui/Select';
import { tooltip } from '$lib/ui/tooltip';
import type { CompareViewMode } from './compare';
import type { RunOn } from './predict';

export interface ModelPickersProps {
  compare: boolean;
  inRail: boolean;
  ranked: Model[];
  choices: ModelChoice<Model>[];
  modelAId: string | null;
  modelBId: string | null;
  modelA: Model | null;
  modelB: Model | null;
  metaA: string | null;
  metaB: string | null;
  chooseModelA: (id: string) => void;
  chooseModelB: (id: string) => void;
  swapModels: () => void;
  runOnA: Signal<RunOn>;
  runOnB: Signal<RunOn>;
  compareView: Signal<CompareViewMode>;
  webgpu: boolean;
  browserOff: string | null;
  runOnNote: string | null;
}

const VIEW_MODES: { value: CompareViewMode; label: string }[] = [
  { value: 'side-by-side', label: 'Side by side' },
  { value: 'split', label: 'Split' },
];

interface CompareSideProps {
  badge: 'A' | 'B';
  label: string;
  id: string | null;
  model: Model | null;
  meta: string | null;
  options: SelectOption<string>[];
  backendOptions: { value: RunOn; label: string; disabled?: boolean; tip?: string }[];
  choose: (v: string) => void;
  runOn: Signal<RunOn>;
  browserOff: string | null;
  swapDisabled?: boolean;
  swapModels?: () => void;
}

// Separate component so reactive model/meta props update the existing <Select> in place without dropping focus.
function CompareSide(p: CompareSideProps) {
  return (
    <div class="ab-side">
      <div class="ab-head">
        <span class="ab-tag" class:b={p.badge === 'B'}>{p.badge}</span>
        <span class="ab-label">{p.label}</span>
        {p.badge === 'A' ? (
          <span class="ab-swap" use:tooltip={'Swap Model A and Model B'}>
            <Button size="sm" variant="ghost" icon={ArrowLeftRight} aria-label="Swap Model A and Model B" disabled={p.swapDisabled} onclick={p.swapModels}>
              Swap
            </Button>
          </span>
        ) : null}
      </div>
      <div class="ab-row">
        <Select label={p.label} value={p.id ?? ''} options={p.options} onchange={p.choose} describedby={p.model ? `compare-meta-${p.badge}` : undefined} />
        {p.model ? <Button icon={ArrowUpRight} href={href(`/models/${p.model.id}`)} aria-label={`Open ${p.model.name}`} /> : null}
      </div>
      {p.model ? <p class="pick-meta num" id={`compare-meta-${p.badge}`}>{p.meta ?? 'Not evaluated'}</p> : null}
      {p.browserOff ? null : (
        <div class="ab-runon" role="group" aria-label={`${p.label} run on`}>
          <Segmented label={`Run ${p.label} on`} size="sm" bind:value={p.runOn} options={p.backendOptions} />
        </div>
      )}
    </div>
  );
}

export default function ModelPickers(props: ModelPickersProps) {
  const options = computed(() => props.choices.map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })));
  const backendOptions = computed(() => [
    { value: 'server' as const, label: 'Server' },
    { value: 'webgpu' as const, label: 'WebGPU', disabled: !props.webgpu, tip: 'No WebGPU in this browser' },
    { value: 'cpu' as const, label: 'CPU' },
  ]);

  return (
    <>
      {props.compare ? (
        <div class={props.inRail ? 'ab-rail' : 'ab-tools'}>
          <div class="ab-sides">
            <CompareSide
              badge="A"
              label="Model A"
              id={props.modelAId}
              model={props.modelA}
              meta={props.metaA}
              options={options.get()}
              backendOptions={backendOptions.get()}
              choose={props.chooseModelA}
              runOn={props.runOnA}
              browserOff={props.browserOff}
              swapDisabled={props.modelAId === props.modelBId && props.runOnA.get() === props.runOnB.get()}
              swapModels={props.swapModels}
            />
            <CompareSide
              badge="B"
              label="Model B"
              id={props.modelBId}
              model={props.modelB}
              meta={props.metaB}
              options={options.get()}
              backendOptions={backendOptions.get()}
              choose={props.chooseModelB}
              runOn={props.runOnB}
              browserOff={props.browserOff}
            />
          </div>
          <div class="ab-view" role="group" aria-label="Compare layout">
            <span class="ab-label">Layout</span>
            <Segmented label="Compare layout" size="sm" bind:value={props.compareView} options={VIEW_MODES} />
          </div>
        </div>
      ) : (
        <div class={props.inRail ? 'pg-rail' : 'pg-tools'}>
          {props.ranked.length ? (
            <>
              <div class="model-pick">
                <span class="pick-label">Model</span>
                <Select
                  label="Model"
                  value={props.modelAId ?? ''}
                  options={options.get()}
                  onchange={props.chooseModelA}
                  describedby={props.modelA ? 'model-meta' : undefined}
                />
                {props.modelA ? <Button icon={ArrowUpRight} href={href(`/models/${props.modelA.id}`)} aria-label={`Open ${props.modelA.name}`} /> : null}
                {props.modelA ? <p class="pick-meta num" id="model-meta">{props.metaA ?? 'Not evaluated'}</p> : null}
              </div>
              {props.browserOff ? null : (
                <div class="runon" role="group" aria-label="Run on" aria-describedby={props.runOnNote ? 'runon-note' : undefined}>
                  <span class="pick-label" aria-hidden="true">Run on</span>
                  <span class="runon-seg">
                    <Segmented label="Run the model on" size="sm" bind:value={props.runOnA} options={backendOptions.get()} />
                    {props.runOnNote ? <span class="sr-only" id="runon-note">{props.runOnNote}</span> : null}
                  </span>
                </div>
              )}
            </>
          ) : null}
        </div>
      )}
    </>
  );
}

css`
  .model-pick { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: var(--space-1) var(--space-2); width: 400px; }
  .pick-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); text-wrap: pretty; }
  .model-pick .pick-meta { grid-column: 2 / -1; }
  .pg-tools { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-6); }
  .pg-tools .model-pick { flex: 1 1 320px; width: auto; min-width: 0; }
  .pg-tools .runon { flex-wrap: wrap; row-gap: var(--space-1); }
  .pg-tools .runon-seg { display: contents; }
  .model-pick :global(.select), .ab-row :global(.select) { min-width: 0; }
  .pg-rail { display: grid; gap: var(--space-4); }
  .pg-rail .model-pick { grid-template-columns: minmax(0, 1fr) auto; width: auto; }
  .pg-rail .model-pick .pick-label, .pg-rail .model-pick .pick-meta { grid-column: 1 / -1; }
  .pg-rail .runon { flex-direction: column; align-items: stretch; gap: var(--space-1); }
  .pg-rail .runon-seg { display: grid; }
  .pg-rail .pick-label { color: var(--text-secondary); }
  .runon { display: flex; align-items: center; gap: var(--space-2); }
  .model-pick + .runon { align-self: flex-start; min-height: var(--control-md); }
  .pick-label { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .runon-seg { display: flex; }
  .ab-rail { display: grid; gap: var(--space-4); }
  .ab-sides { display: grid; gap: var(--space-3); }
  .ab-side { display: grid; gap: var(--space-1); min-width: 0; }
  .ab-head { display: flex; align-items: center; gap: var(--space-2); min-height: 24px; }
  .ab-tag {
    display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: var(--radius-xs);
    background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); font-weight: var(--weight-semibold); flex-shrink: 0;
  }
  .ab-tag.b { background: var(--info-muted); color: var(--info-text); }
  .ab-label { color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .ab-swap { margin-left: auto; display: inline-flex; }
  .ab-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); }
  .ab-runon { display: flex; margin-top: 2px; }
  .ab-view { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .ab-tools { display: grid; gap: var(--space-3); padding: var(--space-3) var(--space-4); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .ab-tools .ab-sides { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  @media (max-width: 1023px) {
    .pg-tools { margin-top: calc(-1 * var(--space-1)); }
  }
  @media (max-width: 767px) {
    .pg-tools { flex-direction: column; align-items: stretch; gap: var(--space-2); margin-top: 0; }
    .pg-tools .model-pick { flex: none; }
    .pg-tools .runon { justify-content: space-between; }
    .ab-tools { padding: var(--space-3); }
    .ab-tools .ab-sides { grid-template-columns: minmax(0, 1fr); gap: var(--space-3); }
  }
`;
