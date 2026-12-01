/**
 * Playground side-column & mobile disclosure containers:
 * - `Rail`: 320 px desktop rail beside the image from 1024 px.
 * - `SidePanels`: narrow/tablet panels (Thresholds, Classes, Timing) interleaved under the image.
 * - `PhoneDetails`: phone disclosures for Classes and Timing under the detections.
 */
import ChevronRight from '$icons/chevron-right';
import { bindable, css } from 'fw';
import type { Prediction } from '$lib/api/types';
import { ms } from '$lib/format';
import Panel from '$lib/ui/Panel';
import Slider from '$lib/ui/Slider';
import { formatConfThreshold } from './perClassConf';
import type { Source } from './source';

export interface RailProps {
  pickers: () => JSX.Element;
  inferenceOptions?: (() => JSX.Element) | null;
  thresholds: () => JSX.Element;
  resetButton: () => JSX.Element;
  toggles: (() => JSX.Element) | null;
  compareSummary?: (() => JSX.Element) | null;
  detections: () => JSX.Element;
  timing: () => JSX.Element;
  where: string | null;
}

export default function Rail(props: RailProps) {
  return (
    <aside class="rail" aria-label="Model and results">
      <section class="sec" aria-label="Model">{props.pickers}</section>
      {props.inferenceOptions ? <section class="sec inf" aria-label="Inference options">{props.inferenceOptions}</section> : null}
      <section class="sec" aria-labelledby="pg-thresholds">
        <div class="sec-head">
          <h2 id="pg-thresholds">Thresholds</h2>
          {props.resetButton}
        </div>
        {props.thresholds}
      </section>
      {props.toggles ? <section class="sec show" role="group" aria-label="Show on the image">{props.toggles}</section> : null}
      {props.compareSummary ? (
        <section class="sec" aria-labelledby="pg-compare-summary">
          <div class="sec-head"><h2 id="pg-compare-summary">A/B Summary</h2></div>
          {props.compareSummary}
        </section>
      ) : null}
      <section class="sec det">{props.detections}</section>
      <section class="sec" aria-labelledby="pg-timing">
        <div class="sec-head">
          <h2 id="pg-timing">Timing{props.where ? <span class="meta">{props.where}</span> : null}</h2>
        </div>
        {props.timing}
      </section>
    </aside>
  );
}

export interface SidePanelsProps {
  source: Source | null;
  result: { boxes: Prediction['boxes']; ms: number } | null;
  counts: [number, number][];
  pred: Prediction | null;
  where: string;
  conf?: number;
  resetButton: () => JSX.Element;
  secondarySliders: (inline: boolean) => JSX.Element;
  perClassThresholds?: (() => JSX.Element) | null;
  inferenceOptions?: (() => JSX.Element) | null;
  displayToggles: () => JSX.Element;
  showAllButton: () => JSX.Element;
  classList: () => JSX.Element;
  timingBody: () => JSX.Element;
}

export function SidePanels(props: SidePanelsProps) {
  const conf = bindable(props, 'conf', 0);
  return (
    <div class="aside" class:tucked={!!props.source}>
      <div class="thresholds">
        <Panel title="Thresholds" divided actions={props.resetButton}>
          <div class="sliders">
            <Slider label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} hint="Hide boxes scored below this." />
            {props.secondarySliders(false)}
          </div>
          {props.perClassThresholds ? props.perClassThresholds() : null}
          {props.inferenceOptions ? props.inferenceOptions() : null}
          {props.source ? <div class="show" role="group" aria-label="Show on the image">{props.displayToggles}</div> : null}
        </Panel>
      </div>
      <div class="classes">
        <Panel title="Classes" meta={props.result ? `${props.counts.length} found` : undefined} divided actions={props.showAllButton}>
          {props.classList}
        </Panel>
      </div>
      <div class="timing">
        <Panel title="Timing" meta={props.pred ? props.where : undefined} divided>{props.timingBody}</Panel>
      </div>
    </div>
  );
}

export interface PhoneDetailsProps {
  result: { boxes: Prediction['boxes']; ms: number } | null;
  counts: [number, number][];
  hidden: Set<number>;
  pred: Prediction | null;
  where: string;
  timingMeta?: string | null;
  showAllButton: () => JSX.Element;
  classList: () => JSX.Element;
  timingBody: () => JSX.Element;
}

export function PhoneDetails(props: PhoneDetailsProps) {
  const timingSummary = () =>
    props.timingMeta !== undefined
      ? props.timingMeta
      : props.pred
        ? props.where ? `${ms(props.pred.timing.total_ms)} · ${props.where}` : ms(props.pred.timing.total_ms)
        : null;

  return (
    <div class="discs">
      <details class="disc">
        <summary>
          <ChevronRight size={14} aria-hidden="true" />
          <span class="disc-title">Classes</span>
          {props.result ? <span class="disc-meta num">{props.counts.length} found{props.hidden.size ? ` · ${props.hidden.size} hidden` : ''}</span> : null}
        </summary>
        <div class="disc-body">
          {props.hidden.size ? <div class="disc-act">{props.showAllButton}</div> : null}
          {props.classList}
        </div>
      </details>
      <details class="disc">
        <summary>
          <ChevronRight size={14} aria-hidden="true" />
          <span class="disc-title">Timing</span>
          {timingSummary() ? <span class="disc-meta num">{timingSummary()}</span> : null}
        </summary>
        <div class="disc-body">{props.timingBody}</div>
      </details>
    </div>
  );
}

css`
  .rail {
    display: flex; flex-direction: column; max-height: var(--fit-h); overflow-y: auto; overscroll-behavior: contain;
    background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg);
  }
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
  .sliders :global(output.val) { font-family: var(--font-sans); font-variant-numeric: tabular-nums; }
  .discs { display: grid; gap: var(--space-2); order: 3; }
  .disc { border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .disc summary { display: flex; align-items: center; gap: var(--space-2); min-height: 44px; padding: 0 var(--space-4); list-style: none; cursor: pointer; border-radius: inherit; }
  .disc summary::-webkit-details-marker { display: none; }
  .disc summary :global(svg) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .disc[open] summary :global(svg) { transform: rotate(90deg); }
  .disc summary:focus-visible { outline-offset: -2px; }
  .disc-title { font-weight: var(--weight-medium); }
  .disc-meta { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .disc-body { padding: 0 var(--space-4) var(--space-4); }
  .disc-act { display: flex; justify-content: flex-end; margin-bottom: var(--space-1); }
  @media (max-width: 1023px) {
    .aside { display: contents; }
    .thresholds { order: 2; }
    .classes { order: 4; }
    .timing { order: 5; }
  }
  @media (min-width: 768px) and (max-width: 1023px) {
    .aside { order: 2; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-template-rows: auto 1fr; gap: var(--space-4); }
    .thresholds { grid-row: span 2; display: grid; }
    .timing { align-self: start; }
    .aside.tucked .thresholds { display: none; }
    .aside.tucked { grid-template-rows: auto; }
    .aside.tucked .classes, .aside.tucked .timing { display: grid; align-self: stretch; }
  }
  @media (max-width: 767px) {
    .aside.tucked { display: none; }
  }
`;
