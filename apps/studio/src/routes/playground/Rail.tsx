// Playground side-column & mobile controls: Rail, SidePanels, PhoneDetails, ModelPickers, sliders, DisplayToggles, Swatch.
import ArrowLeftRight from '$icons/arrow-left-right';
import ArrowUp from '$icons/arrow-up';
import ArrowUpRight from '$icons/arrow-up-right';
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import { bindable, computed, css, signal, type Signal } from 'fw';
import type { Model, Prediction } from '$lib/api/types';
import { ms } from '$lib/format';
import { href } from '$lib/router';
import type { ModelChoice } from '$lib/scoreSummary';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select, { type SelectOption } from '$lib/ui/Select';
import Slider from '$lib/ui/Slider';
import { tooltip } from '$lib/ui/tooltip';
import { formatConfThreshold } from './perClassConf';
import { DEFAULTS, type RunOn, type Source } from './predict';
import type { CompareViewMode } from './useCompare';

const NMS_TIP = 'Non-max suppression: a lower-scoring box of the same class is dropped when it overlaps a kept one by more than this.';
const CONF_HINT = 'Hide boxes scored below this.', IOU_HINT = 'Suppress same-class overlaps above this.', MAX_HINT = 'Keep at most this many boxes.';
const round = (v: number) => String(Math.round(v));
const VIEW_MODES: { value: CompareViewMode; label: string }[] = [{ value: 'side-by-side', label: 'Side by side' }, { value: 'split', label: 'Split' }];
const STACKED_MODES = VIEW_MODES.map((m) => (m.value === 'side-by-side' ? { ...m, label: 'Stacked' } : m));

/** Small square class color swatch. */
export function Swatch(props: { color: string }) { return <span class="sw" style:background={props.color} aria-hidden="true"></span>; }

/** Collapsible section header button with animated chevron, title, and optional trailing badge. */
export function DisclosureToggle(props: { open: boolean; title: string; onToggle: () => void; toggleClass: string; titleClass: string; badge?: () => JSX.Element }) {
  return (
    <button type="button" class={`disc-toggle ${props.toggleClass}`} aria-expanded={props.open} onclick={props.onToggle}>
      <ChevronRight size={14} class={props.open ? 'chev open' : 'chev'} aria-hidden="true" />
      <span class={props.titleClass}>{props.title}</span>
      {props.badge?.()}
    </button>
  );
}

const noNms = (inline?: boolean) => <p class="no-nms" class:inline={!!inline}><span>Overlap (IoU)</span><span class="faint">Not used · end-to-end model</span></p>;

interface SliderValues { conf?: number; iou?: number; onIouEdit?: () => void; maxDet?: number }

export function SecondarySliders(props: SliderValues & { inline: boolean; o2o?: boolean }) {
  const iou = bindable(props, 'iou', DEFAULTS.iou), maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <>
      {props.o2o ? noNms(props.inline) : <div title={NMS_TIP}><Slider id={props.inline ? 'pg-iou-quick' : 'pg-iou'} inline={props.inline} label="Overlap (IoU)" bind:value={iou} oninput={props.onIouEdit} min={0.05} max={0.95} step={0.05} hint={IOU_HINT} /></div>}
      <Slider inline={props.inline} label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} hint={MAX_HINT} />
    </>
  );
}

export function RailThresholds(props: SliderValues & { o2o: boolean; perClassThresholds?: (() => JSX.Element) | null }) {
  const conf = bindable(props, 'conf', DEFAULTS.conf), iou = bindable(props, 'iou', DEFAULTS.iou), maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <>
      <div class="r-sliders">
        <span use:tooltip={CONF_HINT}><Slider label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} /></span>
        {props.o2o ? noNms(false) : <span use:tooltip={`${IOU_HINT} ${NMS_TIP}`}><Slider id="pg-iou" label="Overlap (IoU)" bind:value={iou} oninput={props.onIouEdit} min={0.05} max={0.95} step={0.05} /></span>}
        <span use:tooltip={MAX_HINT}><Slider label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} /></span>
      </div>
      {props.perClassThresholds?.()}
    </>
  );
}

export function MoreBody(props: SliderValues & { tablet: boolean; o2o?: boolean; toggles: () => JSX.Element; perClassThresholds?: (() => JSX.Element) | null; inferenceOptions?: (() => JSX.Element) | null }) {
  const conf = bindable(props, 'conf', DEFAULTS.conf), iou = bindable(props, 'iou', DEFAULTS.iou), maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <div class="sheet-body">
      <div class="more-sliders">
        {props.tablet ? (
          <>{props.o2o ? noNms(true) : null}<Slider inline label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} /></>
        ) : (
          <><Slider inline label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} /><SecondarySliders inline o2o={props.o2o} bind:iou={iou} onIouEdit={props.onIouEdit} bind:maxDet={maxDet} /></>
        )}
      </div>
      {props.perClassThresholds?.()}
      {props.inferenceOptions?.()}
      <div class="more-toggles">{props.toggles()}</div>
    </div>
  );
}

export function DisplayToggles(props: { labels?: boolean; scores?: boolean; truth?: boolean; dataset: boolean }) {
  const labels = bindable(props, 'labels', true), scores = bindable(props, 'scores', true), truth = bindable(props, 'truth', false);
  const toggle = (label: string, sig: Signal<boolean>) => (
    <button type="button" class="tog" class:on={sig.get()} aria-pressed={sig.get()} onclick={() => sig.set(!sig.peek())}>
      <span class="tog-box" aria-hidden="true">{sig.get() ? <Check size={10} strokeWidth={3} /> : null}</span>
      {label}
    </button>
  );
  return <>{toggle('Labels', labels)}{toggle('Scores', scores)}{props.dataset ? toggle('Ground truth', truth) : null}</>;
}

// Separate component so reactive model/meta props update the existing <Select> in place without dropping focus.
function CompareSide(p: {
  badge: 'A' | 'B'; label: string; id: string | null; model: Model | null; meta: string | null;
  options: SelectOption<string>[]; backendOptions: { value: RunOn; label: string; disabled?: boolean; tip?: string }[];
  choose: (v: string) => void; runOn: Signal<RunOn>; browserOff: string | null; swapDisabled?: boolean; swapModels?: () => void;
}) {
  return (
    <div class="ab-side">
      <div class="ab-head">
        <span class="ab-tag" class:b={p.badge === 'B'}>{p.badge}</span>
        <span class="ab-label">{p.label}</span>
        {p.badge === 'A' ? (
          <span class="ab-swap" use:tooltip={'Swap Model A and Model B'}>
            <Button size="sm" variant="ghost" icon={ArrowLeftRight} aria-label="Swap Model A and Model B" disabled={p.swapDisabled} onclick={p.swapModels}>Swap</Button>
          </span>
        ) : null}
      </div>
      <div class="ab-row">
        <Select label={p.label} value={p.id ?? ''} options={p.options} onchange={p.choose} describedby={p.model ? `compare-meta-${p.badge}` : undefined} />
        {p.model ? <Button icon={ArrowUpRight} href={href(`/models/${p.model.id}`)} aria-label={`Open ${p.model.name}`} /> : null}
      </div>
      {p.model ? <p class="pick-meta num" id={`compare-meta-${p.badge}`}>{p.meta ?? 'Not evaluated'}</p> : null}
      {p.browserOff ? null : <div class="ab-runon" role="group" aria-label={`${p.label} run on`}><Segmented label={`Run ${p.label} on`} size="sm" bind:value={p.runOn} options={p.backendOptions} /></div>}
    </div>
  );
}

export function ModelPickers(props: {
  compare: boolean; inRail: boolean; phone?: boolean; compact?: boolean; ranked: Model[]; choices: ModelChoice<Model>[];
  modelAId: string | null; modelBId: string | null; modelA: Model | null; modelB: Model | null;
  metaA: string | null; metaB: string | null; chooseModelA: (id: string) => void; chooseModelB: (id: string) => void;
  swapModels: () => void; runOnA: Signal<RunOn>; runOnB: Signal<RunOn>; compareView: Signal<CompareViewMode>;
  webgpu: boolean; browserOff: string | null; runOnNote: string | null;
}) {
  const expanded = signal(false), compact = computed(() => !!props.compact && !!props.modelA && !!props.modelB);
  const layout = () => <Segmented label="Compare layout" size="sm" bind:value={props.compareView} options={props.phone ? STACKED_MODES : VIEW_MODES} />;
  const options = computed(() => props.choices.map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })));
  const backendOptions = computed(() => [
    { value: 'server' as const, label: 'Server' },
    { value: 'webgpu' as const, label: 'WebGPU', disabled: !props.webgpu, tip: 'No WebGPU in this browser' },
    { value: 'cpu' as const, label: 'CPU' },
  ]);

  return (
    <>
      {props.compare ? (
        <div class={props.inRail ? 'ab-rail' : 'ab-tools'} class:compact={compact.get()}>
          {compact.get() ? (
            <div class="ab-view">
              <Button variant="ghost" aria-expanded={expanded.get()} aria-controls="compare-models" iconRight={ChevronRight} onclick={() => expanded.set((v) => !v)}>Models</Button>
              {layout()}
            </div>
          ) : null}
          <div id="compare-models" class="ab-sides" hidden={compact.get() && !expanded.get()}>
            <CompareSide badge="A" label="Model A" id={props.modelAId} model={props.modelA} meta={props.metaA} options={options.get()} backendOptions={backendOptions.get()} choose={props.chooseModelA} runOn={props.runOnA} browserOff={props.browserOff} swapDisabled={props.modelAId === props.modelBId && props.runOnA.get() === props.runOnB.get()} swapModels={props.swapModels} />
            <CompareSide badge="B" label="Model B" id={props.modelBId} model={props.modelB} meta={props.metaB} options={options.get()} backendOptions={backendOptions.get()} choose={props.chooseModelB} runOn={props.runOnB} browserOff={props.browserOff} />
          </div>
          {compact.get() ? null : <div class="ab-view"><span class="ab-label">Layout</span>{layout()}</div>}
        </div>
      ) : (
        <div class={props.inRail ? 'pg-rail' : 'pg-tools'}>
          {props.ranked.length ? (
            <>
              <div class="model-pick">
                <span class="pick-label">Model</span>
                <Select label="Model" value={props.modelAId ?? ''} options={options.get()} onchange={props.chooseModelA} describedby={props.modelA ? 'model-meta' : undefined} />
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

export default function Rail(props: {
  inspecting?: { model: string; side: string | null; conf: number; perClass: boolean } | null;
  pickers: () => JSX.Element; inferenceOptions?: (() => JSX.Element) | null; thresholds: () => JSX.Element;
  resetButton: () => JSX.Element; toggles: (() => JSX.Element) | null; compareSummary?: (() => JSX.Element) | null;
  detections: () => JSX.Element; timing: () => JSX.Element; where: string | null;
}) {
  return (
    <aside class="rail" class:inspecting={!!props.inspecting} aria-label="Model and results" data-scrolls>
      <section class="sec" aria-label="Model">{props.pickers}</section>
      {props.inferenceOptions ? <section class="sec inf" aria-label="Inference options">{props.inferenceOptions}</section> : null}
      <section class="sec" aria-labelledby="pg-thresholds">
        <div class="sec-head"><h2 id="pg-thresholds">Thresholds</h2>{props.resetButton}</div>
        {props.thresholds}
      </section>
      {props.toggles ? <section class="sec show" role="group" aria-label="Show on the image">{props.toggles}</section> : null}
      {props.compareSummary ? <section class="sec" aria-labelledby="pg-compare-summary"><div class="sec-head"><h2 id="pg-compare-summary">A/B Summary</h2></div>{props.compareSummary}</section> : null}
      {props.inspecting ? (
        <button class="inspect-bar num" type="button" title="Back to model settings"
          onclick={(e) => {
            const rail = e.currentTarget.closest('aside')!; rail.scrollTop = 0;
            const fields = rail.querySelectorAll<HTMLSelectElement>('section:first-child select');
            (fields[props.inspecting?.side === 'B' ? 1 : 0] ?? fields[0])?.focus({ preventScroll: true });
          }}>
          {props.inspecting.side ? <b>{props.inspecting.side}</b> : null}
          <span class="truncate">{props.inspecting.model}</span>
          <span class="conf">{props.inspecting.perClass ? 'Per class' : 'Conf ≥ ' + formatConfThreshold(props.inspecting.conf)}</span>
          <ArrowUp size={14} aria-hidden="true" />
          <span class="sr-only">Back to model settings</span>
        </button>
      ) : null}
      <section class="sec det">{props.detections}</section>
      <section class="sec" aria-labelledby="pg-timing">
        <div class="sec-head"><h2 id="pg-timing">Timing{props.where ? <span class="meta">{props.where}</span> : null}</h2></div>
        {props.timing}
      </section>
    </aside>
  );
}

export function SidePanels(props: {
  source: Source | null; result: { boxes: Prediction['boxes']; ms: number } | null; counts: [number, number][];
  pred: Prediction | null; where: string; conf?: number; resetButton: () => JSX.Element;
  secondarySliders: (inline: boolean) => JSX.Element; perClassThresholds?: (() => JSX.Element) | null;
  inferenceOptions?: (() => JSX.Element) | null; displayToggles: () => JSX.Element; showAllButton: () => JSX.Element;
  classList: () => JSX.Element; timingBody: () => JSX.Element;
}) {
  const conf = bindable(props, 'conf', 0);
  return (
    <div class="aside" class:tucked={!!props.source}>
      <div class="thresholds">
        <Panel title="Thresholds" divided actions={props.resetButton}>
          <div class="sliders"><Slider label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} hint={CONF_HINT} />{props.secondarySliders(false)}</div>
          {props.perClassThresholds?.()}
          {props.inferenceOptions?.()}
          {props.source ? <div class="show" role="group" aria-label="Show on the image">{props.displayToggles}</div> : null}
        </Panel>
      </div>
      <div class="classes"><Panel title="Classes" meta={props.result ? `${props.counts.length} found` : undefined} divided actions={props.showAllButton}>{props.classList}</Panel></div>
      <div class="timing"><Panel title="Timing" meta={props.pred ? props.where : undefined} divided>{props.timingBody}</Panel></div>
    </div>
  );
}

export function PhoneDetails(props: {
  result: { boxes: Prediction['boxes']; ms: number } | null; counts: [number, number][]; hidden: Set<number>;
  pred: Prediction | null; where: string; timingMeta?: string | null; showAllButton: () => JSX.Element;
  classList: () => JSX.Element; timingBody: () => JSX.Element;
}) {
  const timingSummary = () =>
    props.timingMeta !== undefined ? props.timingMeta : props.pred ? (props.where ? `${ms(props.pred.timing.total_ms)} · ${props.where}` : ms(props.pred.timing.total_ms)) : null;

  return (
    <div class="discs">
      <details class="disc">
        <summary>
          <ChevronRight size={14} aria-hidden="true" /><span class="disc-title">Classes</span>
          {props.result ? <span class="disc-meta num">{props.counts.length} found{props.hidden.size ? ` · ${props.hidden.size} hidden` : ''}</span> : null}
        </summary>
        <div class="disc-body">{props.hidden.size ? <div class="disc-act">{props.showAllButton}</div> : null}{props.classList}</div>
      </details>
      <details class="disc">
        <summary><ChevronRight size={14} aria-hidden="true" /><span class="disc-title">Timing</span>{timingSummary() ? <span class="disc-meta num">{timingSummary()}</span> : null}</summary>
        <div class="disc-body">{props.timingBody}</div>
      </details>
    </div>
  );
}

css`
  :global([data-theme='light']) .sw { box-shadow: inset 0 0 0 1px #0a0e1433; }
  :global(.disc-toggle) { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: var(--control-sm); padding: 0; color: var(--text-primary); text-align: left; }
  :global(.disc-toggle svg.chev) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  :global(.disc-toggle svg.chev.open) { transform: rotate(90deg); }
  .r-sliders, .pg-rail, .ab-rail { display: grid; gap: var(--space-4); }
  .r-sliders > span { display: block; }
  .r-sliders :global(output.val), .sliders :global(output.val) { font-family: var(--font-sans); font-variant-numeric: tabular-nums; }
  .no-nms { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .no-nms.inline { align-items: center; min-height: 44px; }
  .sheet-body { overflow-y: auto; overscroll-behavior: contain; padding: 0 var(--space-4) var(--space-3); }
  .more-sliders :global(.slider.inline) { grid-template-columns: 112px minmax(0, 1fr) 48px; min-height: 44px; }
  .more-toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 2px; min-height: 44px; margin-left: calc(-1 * var(--space-2)); }
  .tog { display: inline-flex; align-items: center; gap: 6px; height: var(--control-sm); padding: 0 var(--space-2); border-radius: var(--radius-sm); font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .tog:hover { background: var(--bg-hover); color: var(--text-primary); }
  .tog.on { color: var(--text-primary); }
  .tog-box { display: grid; place-items: center; width: 12px; height: 12px; border-radius: 3px; box-shadow: inset 0 0 0 1px var(--line-control); }
  .tog.on .tog-box { background: var(--text-primary); color: var(--text-inverse); box-shadow: none; }
  :global(.show) .tog:first-child { margin-left: calc(-1 * var(--space-2)); }
  .model-pick { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: var(--space-1) var(--space-2); width: 400px; }
  .pick-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); text-wrap: pretty; }
  .model-pick .pick-meta { grid-column: 2 / -1; }
  .pg-tools { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-6); }
  .pg-tools .model-pick { flex: 1 1 320px; width: auto; min-width: 0; }
  .pg-tools .runon { flex-wrap: wrap; row-gap: var(--space-1); }
  .pg-tools .runon-seg { display: contents; }
  .model-pick :global(.select), .ab-row :global(.select) { min-width: 0; }
  .pg-rail .model-pick { grid-template-columns: minmax(0, 1fr) auto; width: auto; }
  .pg-rail .model-pick .pick-label, .pg-rail .model-pick .pick-meta { grid-column: 1 / -1; }
  .pg-rail .runon { flex-direction: column; align-items: stretch; gap: var(--space-1); }
  .pg-rail .runon-seg { display: grid; }
  .pg-rail .pick-label { color: var(--text-secondary); }
  .runon { display: flex; align-items: center; gap: var(--space-2); }
  .model-pick + .runon { align-self: flex-start; min-height: var(--control-md); }
  .pick-label { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .runon-seg { display: flex; }
  .ab-sides { display: grid; gap: var(--space-3); }
  .ab-sides[hidden] { display: none; }
  .ab-side { display: grid; gap: var(--space-1); min-width: 0; }
  .ab-head { display: flex; align-items: center; gap: var(--space-2); min-height: 24px; }
  .ab-tag { display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: var(--radius-xs); background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); font-weight: var(--weight-semibold); flex-shrink: 0; }
  .ab-tag.b { background: var(--info-muted); color: var(--info-text); }
  .ab-label { color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .ab-swap { margin-left: auto; display: inline-flex; }
  .ab-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); }
  .ab-runon { display: flex; margin-top: 2px; }
  .ab-view { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .ab-tools { display: grid; gap: var(--space-3); padding: var(--space-3) var(--space-4); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .ab-tools .ab-sides { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .rail { display: flex; flex-direction: column; max-height: var(--fit-h); overflow-y: auto; overscroll-behavior: contain; scroll-padding-block: var(--space-4); --control-md: var(--control-lg); background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); }
  .rail.inspecting { scroll-padding-top: 48px; }
  .inspect-bar { position: sticky; top: 0; z-index: 3; flex: none; display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: 36px; padding: var(--space-1) var(--space-4); background: var(--bg-raised); border-block: 1px solid var(--line-subtle); color: var(--text-primary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .inspect-bar:focus-visible, .disc summary:focus-visible { outline-offset: -2px; }
  .inspect-bar .conf { margin-left: auto; color: var(--text-secondary); white-space: nowrap; font-weight: var(--weight-regular); }
  .inspect-bar:hover .conf { color: var(--text-primary); }
  @media (pointer: coarse) { .inspect-bar, .ab-swap :global(.btn), :global(.more-toggles) .tog { min-height: 44px; } }
  .sec { padding: var(--space-4); }
  .sec + .sec { border-top: 1px solid var(--line-subtle); }
  .sec.det { padding: 0 0 var(--space-4); }
  .sec.show { display: flex; flex-wrap: wrap; gap: 2px; padding: var(--space-2) var(--space-4); }
  .sec.inf { padding: var(--space-3) var(--space-4); }
  .sec-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); min-height: var(--control-sm); margin: calc(-1 * var(--space-1)) 0 var(--space-3); }
  .rail h2 { display: flex; align-items: baseline; gap: var(--space-2); font-size: var(--type-base-size); line-height: var(--type-base-line); font-weight: var(--weight-medium); color: var(--text-primary); }
  .meta { font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .aside { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); min-width: 0; }
  .aside .show { display: flex; flex-wrap: wrap; gap: 2px; margin-top: var(--space-4); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .sliders { display: grid; gap: var(--space-5); }
  .discs { display: grid; gap: var(--space-2); order: 3; }
  .disc { border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .disc summary { display: flex; align-items: center; gap: var(--space-2); min-height: 44px; padding: 0 var(--space-4); list-style: none; cursor: pointer; border-radius: inherit; }
  .disc summary :global(svg) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .disc[open] summary :global(svg) { transform: rotate(90deg); }
  .disc-title { font-weight: var(--weight-medium); }
  .disc-meta { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .disc-body { padding: 0 var(--space-4) var(--space-4); }
  .disc-act { display: flex; justify-content: flex-end; margin-bottom: var(--space-1); }
  @media (max-width: 1023px) { .pg-tools { margin-top: calc(-1 * var(--space-1)); } .aside { display: contents; } .thresholds { order: 2; } .classes { order: 4; } .timing { order: 5; } }
  @media (min-width: 768px) and (max-width: 1023px) {
    .aside { order: 2; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-template-rows: auto 1fr; gap: var(--space-4); }
    .thresholds { grid-row: span 2; display: grid; }
    .timing { align-self: start; }
    .aside.tucked .thresholds { display: none; }
    .aside.tucked { grid-template-rows: auto; }
    .aside.tucked .classes, .aside.tucked .timing { display: grid; align-self: stretch; }
  }
  @media (max-width: 767px) {
    .pg-tools { flex-direction: column; align-items: stretch; gap: var(--space-2); margin-top: 0; }
    .pg-tools .model-pick { flex: none; }
    .pg-tools .runon { justify-content: space-between; }
    .ab-tools { padding: var(--space-3); }
    .ab-tools.compact { padding: var(--space-1) var(--space-2); }
    .ab-tools.compact .ab-view { padding-top: 0; border: 0; }
    .ab-tools.compact .ab-sides { padding: 0 var(--space-1) var(--space-2); }
    .ab-view :global(.btn) { min-height: 44px; }
    .ab-view :global(.btn[aria-expanded='true'] svg) { transform: rotate(90deg); }
    .ab-tools .ab-sides { grid-template-columns: minmax(0, 1fr); gap: var(--space-3); }
    .aside.tucked { display: none; }
  }
`;
