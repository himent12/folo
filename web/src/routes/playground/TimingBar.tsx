// Prediction timing breakdown (`TimingBar`) and Playground timing section (`PlaygroundTiming`).
import { computed, css, For } from 'fw';
import type { EffectiveInference, Model, Prediction, Timing } from '$lib/api/types';
import { ms, num } from '$lib/format';
import { detectorInfoBadge, effectiveSummary, inferenceMetaLabel, type BrowserEngine, type DetectorInfo, type WasmPrecision } from '$lib/inference/browser';
import Skeleton from '$lib/ui/Skeleton';
import { deviceLabel } from './playgroundState';
import { playgroundEffective } from './predict';

const matchedEngineInfo = (pred: Prediction | null, engine: BrowserEngine | null | undefined, fallback: DetectorInfo | null | undefined): DetectorInfo | null =>
  !pred?.backend ? null : (engine?.infoFor(pred) ?? (fallback && fallback.backend === pred.backend && (!fallback.modelId || fallback.modelId === pred.model_id) ? fallback : null));

const browserBadgeFor = (pred: Prediction | null, info: DetectorInfo | null, model: Model | null): string | null =>
  !pred?.backend ? null : info ? detectorInfoBadge(info) : model ? [model.arch, ...(model.arch.startsWith('folo2-') ? ['FOLO v2'] : []), ...(model.head ? [model.head] : [])].join(' · ') : null;

export default function TimingBar(props: {
  timing: Timing; device: string; cold?: boolean; mode?: string | null; effective?: EffectiveInference | null;
  engineBadge?: string | null; precision?: WasmPrecision | null; precisionFallback?: string | null;
}) {
  const effLine = computed(() => effectiveSummary(props.effective));
  const displayEngineBadge = computed(() => (!props.engineBadge ? null : props.precision === 'int8' ? props.engineBadge.replace(/\s*·\s*INT8$/, '') : props.engineBadge));
  const parts = computed(() => [
    { key: 'pre', label: 'Preprocess', what: 'decode, resize', v: props.timing.preprocess_ms, color: 'var(--text-tertiary)' },
    { key: 'inf', label: 'Inference', what: 'the model', v: props.timing.inference_ms, color: 'var(--text-primary)' },
    { key: 'post', label: 'Postprocess', what: 'boxes, NMS', v: props.timing.postprocess_ms, color: 'var(--line-strong)' },
  ]);
  const sum = computed(() => parts.get().reduce((a, p) => a + p.v, 0) || 1);
  const total = computed(() => props.timing.total_ms || sum.get());
  const split = computed(() => ms(total.get()).split(' '));

  return (
    <div class="timing">
      <div class="head">
        <span class="total num">{split.get()[0]}<span class="unit">{split.get()[1]}</span></span>
        {props.cold ? null : <span class="rate num">{num(1000 / total.get(), 0)} img/s</span>}
      </div>
      {props.cold ? <p class="cold">Includes loading the model: the next image runs faster.</p> : null}
      <div class="bar" role="img" aria-label={`Preprocess ${ms(props.timing.preprocess_ms)}, inference ${ms(props.timing.inference_ms)}, postprocess ${ms(props.timing.postprocess_ms)}`}>
        <For each={parts.get()} key={(p) => p.key}>{(p) => <span style:flex-grow={p().v / sum.get()} style:background={p().color}></span>}</For>
      </div>
      <ul class="legend">
        <For each={parts.get()} key={(p) => p.key}>
          {(p) => (
            <li>
              <span class="sw" style:background={p().color} aria-hidden="true"></span>
              <span class="name">{p().label} <span class="what">{p().what}</span></span>
              <span class="v num">{ms(p().v)}</span>
              <span class="pct num">{Math.round((p().v / sum.get()) * 100)}%</span>
            </li>
          )}
        </For>
      </ul>
      <p class="device"><span class="faint">Device</span> <span class="mono">{props.device}</span></p>
      {displayEngineBadge.get() ? (
        <p class="device engine" data-browser-engine-info>
          <span class="faint">Engine</span>
          <span class="engine-val">{props.precision === 'int8' ? <span class="prec-pill" data-browser-precision="int8">INT8</span> : null}<span class="mono">{displayEngineBadge.get()}</span></span>
        </p>
      ) : null}
      {props.precisionFallback ? <p class="prec-fallback" data-precision-fallback>{props.precisionFallback}</p> : null}
      {props.mode ? <p class="device mode"><span class="faint">Mode</span> <span class="mono">{props.mode}</span></p> : null}
      {effLine.get() ? <p class="device eff" data-timing-effective><span class="faint">Preset</span> <span class="mono">{effLine.get()}</span></p> : null}
    </div>
  );
}

export function PlaygroundTiming(props: {
  compare: boolean; narrow: boolean; sliderIou?: number; modelA: Model | null; modelB: Model | null; predA: Prediction | null; predB: Prediction | null;
  predictingA: boolean; predictingB: boolean; resultMsA: number | null; adapter?: string | null; engine?: BrowserEngine | null; engineInfo?: DetectorInfo | null;
}) {
  const infoA = () => matchedEngineInfo(props.predA, props.engine, props.engineInfo);
  const infoB = () => matchedEngineInfo(props.predB, props.engine, props.engineInfo);
  const bar = (pred: () => Prediction, model: () => Model | null, info: () => DetectorInfo | null) => (
    <TimingBar timing={pred().timing} device={deviceLabel(pred(), info()?.adapter ?? props.adapter)} cold={pred().cold} effective={playgroundEffective(pred(), props.sliderIou, model()?.head === 'o2o')} engineBadge={browserBadgeFor(pred(), info(), model())} precision={info()?.precision ?? null} precisionFallback={info()?.precisionFallback ?? null} mode={inferenceMetaLabel(pred().inference)} />
  );
  const abBlock = (side: 'A' | 'B') => {
    const isB = side === 'B', pred = () => (isB ? props.predB : props.predA), model = () => (isB ? props.modelB : props.modelA);
    const info = () => (isB ? infoB() : infoA()), predicting = () => (isB ? props.predictingB : props.predictingA);
    return (
      <div class="ab-t-block">
        <p class="ab-t-head">{side} · {model()?.name ?? `Model ${side}`}</p>
        {pred() ? bar(() => pred()!, model, info) : predicting() ? <div class="t-sk"><Skeleton h="24px" w="50%" /><Skeleton h="8px" /></div> : <p class="hint">Waiting for Model {side}.</p>}
      </div>
    );
  };

  return (
    <>
      {props.compare ? <div class="ab-timing">{abBlock('A')}{abBlock('B')}</div> : props.predA ? (
        <>
          {bar(() => props.predA!, () => props.modelA, infoA)}
          {!props.narrow && props.resultMsA !== null ? <p class="refilter num">Thresholds re-filtered in {props.resultMsA < 0.01 ? '<0.01' : props.resultMsA.toFixed(2)} ms</p> : null}
        </>
      ) : props.predictingA ? <div class="t-sk"><Skeleton h="28px" w="50%" /><Skeleton h="8px" /><Skeleton h="14px" /><Skeleton h="14px" /></div> : <p class="hint">Timing appears after a run.</p>}
    </>
  );
}

css`
  .timing, .t-sk { display: grid; gap: var(--space-3); }
  .cold, .refilter, .hint { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .cold { margin-top: calc(-1 * var(--space-2)); }
  .head { display: flex; align-items: baseline; justify-content: space-between; }
  .total { font-size: var(--type-2xl-size); line-height: var(--type-2xl-line); letter-spacing: var(--type-2xl-tracking); font-weight: var(--weight-semibold); }
  .unit { margin-left: 4px; font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); letter-spacing: 0; }
  .rate { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .bar { display: flex; gap: 2px; height: 8px; border-radius: var(--radius-full); overflow: hidden; background: var(--bg-active); }
  .bar span { flex-basis: 0; min-width: 3px; }
  .legend { display: grid; gap: 2px; }
  .legend li { display: grid; grid-template-columns: auto 1fr auto 36px; align-items: center; gap: var(--space-2); height: 22px; font-size: var(--type-sm-size); }
  .sw { width: 8px; height: 8px; border-radius: 2px; }
  .name { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-secondary); }
  .what { margin-left: var(--space-1); color: var(--text-tertiary); }
  .v { font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .pct { text-align: right; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .device { display: flex; justify-content: space-between; align-items: center; gap: var(--space-2); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); }
  .engine-val { display: inline-flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .prec-pill { padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); font-weight: var(--weight-medium); white-space: nowrap; }
  .prec-fallback { margin-top: calc(-1 * var(--space-2)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--warning-text); }
  .refilter { margin-top: var(--space-3); }
  .ab-timing { display: grid; gap: var(--space-4); }
  .ab-t-block { display: grid; gap: var(--space-2); }
  .ab-t-block + .ab-t-block { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .ab-t-head { font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
`;
