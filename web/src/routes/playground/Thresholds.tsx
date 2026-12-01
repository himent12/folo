/**
 * Threshold sliders in their three homes (desktop rail, narrow panels, and phone sheet / tablet popover)
 * plus `DisplayToggles` (Labels, Scores, Ground truth).
 */
import Check from '$icons/check';
import { bindable, css } from 'fw';
import Slider from '$lib/ui/Slider';
import { tooltip } from '$lib/ui/tooltip';
import { formatConfThreshold } from './perClassConf';
import { DEFAULTS } from './predict';

const NMS_TIP = 'Non-max suppression: a lower-scoring box of the same class is dropped when it overlaps a kept one by more than this.';
export const CONF_HINT = 'Hide boxes scored below this.';
const IOU_HINT = 'Suppress same-class overlaps above this.';
const MAX_HINT = 'Keep at most this many boxes.';
const round = (v: number) => String(Math.round(v));

interface SliderValues {
  conf?: number;
  iou?: number;
  maxDet?: number;
}

const noNms = (inline?: boolean) => (
  <p class="no-nms" class:inline={!!inline}>
    <span>Overlap (IoU)</span>
    <span class="faint">Not used · end-to-end model</span>
  </p>
);

/** Overlap and Max detections, with their hints (the Thresholds panel), or inline (a sheet's rows). */
export function SecondarySliders(props: SliderValues & { inline: boolean; o2o?: boolean }) {
  const iou = bindable(props, 'iou', DEFAULTS.iou);
  const maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <>
      {props.o2o ? noNms(props.inline) : (
        <div title={NMS_TIP}>
          <Slider inline={props.inline} label="Overlap (IoU)" bind:value={iou} min={0.05} max={0.95} step={0.05} hint={IOU_HINT} />
        </div>
      )}
      <Slider inline={props.inline} label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} hint={MAX_HINT} />
    </>
  );
}

/** The rail's thresholds: each explanation a tooltip on its slider. */
export function RailThresholds(props: SliderValues & { o2o: boolean; perClassThresholds?: (() => JSX.Element) | null }) {
  const conf = bindable(props, 'conf', DEFAULTS.conf);
  const iou = bindable(props, 'iou', DEFAULTS.iou);
  const maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <>
      <div class="r-sliders">
        <span use:tooltip={CONF_HINT}><Slider label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} /></span>
        {props.o2o ? noNms(false) : (
          <span use:tooltip={`${IOU_HINT} ${NMS_TIP}`}><Slider label="Overlap (IoU)" bind:value={iou} min={0.05} max={0.95} step={0.05} /></span>
        )}
        <span use:tooltip={MAX_HINT}><Slider label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} /></span>
      </div>
      {props.perClassThresholds ? props.perClassThresholds() : null}
    </>
  );
}

/** Phone sheet / tablet popover body: thresholds, per-class overrides, inference options, and display toggles. */
export function MoreBody(
  props: SliderValues & {
    tablet: boolean;
    o2o?: boolean;
    toggles: () => JSX.Element;
    perClassThresholds?: (() => JSX.Element) | null;
    inferenceOptions?: (() => JSX.Element) | null;
  },
) {
  const conf = bindable(props, 'conf', DEFAULTS.conf);
  const iou = bindable(props, 'iou', DEFAULTS.iou);
  const maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <div class="sheet-body">
      <div class="more-sliders">
        {props.tablet ? (
          <>
            {props.o2o ? noNms(true) : null}
            <Slider inline label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} />
          </>
        ) : (
          <>
            <Slider inline label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} />
            <SecondarySliders inline o2o={props.o2o} bind:iou={iou} bind:maxDet={maxDet} />
          </>
        )}
      </div>
      {props.perClassThresholds ? props.perClassThresholds() : null}
      {props.inferenceOptions ? props.inferenceOptions() : null}
      <div class="more-toggles">{props.toggles()}</div>
    </div>
  );
}

export interface DisplayTogglesProps {
  labels?: boolean;
  scores?: boolean;
  truth?: boolean;
  dataset: boolean;
}

/** What is drawn on the image: Labels, Scores and (a dataset image) Ground truth. */
export function DisplayToggles(props: DisplayTogglesProps) {
  const labels = bindable(props, 'labels', true);
  const scores = bindable(props, 'scores', true);
  const truth = bindable(props, 'truth', false);
  const toggle = (label: string, on: () => boolean, set: (v: boolean) => void) => (
    <button type="button" class="tog" class:on={on()} aria-pressed={on()} onclick={() => set(!on())}>
      <span class="tog-box" aria-hidden="true">{on() ? <Check size={10} strokeWidth={3} /> : null}</span>
      {label}
    </button>
  );
  return (
    <>
      {toggle('Labels', () => labels.get(), (v) => labels.set(v))}
      {toggle('Scores', () => scores.get(), (v) => scores.set(v))}
      {props.dataset ? toggle('Ground truth', () => truth.get(), (v) => truth.set(v)) : null}
    </>
  );
}

css`
  .r-sliders { display: grid; gap: var(--space-4); }
  .r-sliders > span { display: block; }
  .r-sliders :global(output.val) { font-family: var(--font-sans); font-variant-numeric: tabular-nums; }
  .no-nms { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .no-nms.inline { align-items: center; min-height: 44px; }
  .sheet-body { overflow-y: auto; overscroll-behavior: contain; padding: 0 var(--space-4) var(--space-3); }
  .more-sliders :global(.slider.inline) { grid-template-columns: 112px minmax(0, 1fr) 48px; min-height: 44px; }
  .more-toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 2px; min-height: 44px; margin-left: calc(-1 * var(--space-2)); }
  .tog {
    display: inline-flex; align-items: center; gap: 6px; height: var(--control-sm); padding: 0 var(--space-2);
    border-radius: var(--radius-sm); font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap;
    transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard);
  }
  .tog:hover { background: var(--bg-hover); color: var(--text-primary); }
  .tog.on { color: var(--text-primary); }
  .tog-box { display: grid; place-items: center; width: 12px; height: 12px; border-radius: 3px; box-shadow: inset 0 0 0 1px var(--line-control); }
  .tog.on .tog-box { background: var(--text-primary); color: var(--text-inverse); box-shadow: none; }
  :global(.show) .tog:first-child { margin-left: calc(-1 * var(--space-2)); }
  @media (pointer: coarse) {
    :global(.more-toggles) .tog { height: 44px; }
  }
`;
