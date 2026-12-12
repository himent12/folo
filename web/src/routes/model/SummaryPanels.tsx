// Model Detail summary panels: headline KPI strip/grid, operating-point thresholds bar, and three-column details list.
import ChevronDown from '$icons/chevron-down';
import Download from '$icons/download';
import ScanSearch from '$icons/scan-search';
import SlidersHorizontal from '$icons/sliders-horizontal';
import { bindable, computed, css, defaults, For, signal } from 'fw';
import type { Evaluation } from '$lib/api/evaluation';
import type { Resource } from '$lib/api/resource';
import type { Dataset, Model, Run, ThroughputTable } from '$lib/api/types';
import { e2eMs } from '$lib/benchmarks';
import { classInk } from '$lib/design/classInk';
import { evaluatedOn, metricsLabel, sourceShort, splitWord, type EvalSource } from '$lib/evaluated';
import { atBestF1, bytes, compact, conf, count, date, metric, num } from '$lib/format';
import { FROM_SCRATCH, type Origin } from '$lib/lineage';
import { prefs } from '$lib/prefs';
import { publishedSummary } from '$lib/published';
import { href } from '$lib/router';
import { latencyMs, latencyRange, measuredLatency } from '$lib/throughput';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import KpiStrip from '$lib/ui/KpiStrip';
import Lineage from '$lib/ui/Lineage';
import Meta from '$lib/ui/Meta';
import { Figure } from '$lib/ui/Stat';
import { formatConfThreshold } from '../playground/perClassConf';
import { HEAD_LABEL, PRECISION_LABEL } from '../run/resolved';
import { trainedFor, weightsEpoch, type ModelOperatingSummary, type ServerModelCalibration } from './helpers';

export interface KpiSummaryProps { m: Model; source: EvalSource; ev: Evaluation | null; head: 'o2m' | 'o2o'; grid?: boolean; kpiFolded?: boolean; kpiOpen?: boolean; helpOpen?: boolean; }
export interface ThresholdsBarProps { operatingPoint: ModelOperatingSummary; calibrated: ServerModelCalibration | null; canCalibrate: boolean; calibrating?: boolean; onCalibrate?: () => void; onDownload: () => void; onApplyPlayground: () => void; }
export interface ProvenanceErrors { run?: unknown; metrics?: unknown; dataset?: unknown; parent?: unknown; }
export interface ModelContext { runId?: string | null; run: Run | null; dataset: Dataset | null; parent: Model | null; epochs: number | null; errors?: ProvenanceErrors; }
export interface DetailsListProps {
  m: Model; tp: Resource<ThroughputTable | null>; run: Run | null | undefined; context: Resource<ModelContext>;
  source: EvalSource; ev: Evaluation | null; lineage: Origin | null; unevaluated?: boolean; stored: string | null;
  head: 'o2m' | 'o2o'; removed: (id: string | null | undefined) => boolean; aboutOpen?: boolean;
}

const F16_BYTES_PER_PARAM = 2.03;
const PROV_LABELS: readonly [keyof ProvenanceErrors, string][] = [['run', 'source run'], ['metrics', 'training history'], ['dataset', 'source dataset'], ['parent', 'parent model']];
const splitUnit = (s: string): [string, string] => { const m = /^(.*?)\s?([kMB]|[KMGT]?i?B|[kMGT]B)$/.exec(s); return m ? [m[1]!, m[2]!] : [s, '']; };
const phoneKpis = (m: Model) => [
  { label: 'mAP50-95', value: m.metrics?.map50_95 }, { label: 'mAP50', value: m.metrics?.map50 },
  { label: 'Precision', value: m.metrics?.precision }, { label: 'Recall', value: m.metrics?.recall },
];

/** Model headline numbers: 5-tile KPI strip on wider screens, or foldable 2x2 grid on phones. */
export function KpiSummary(props: KpiSummaryProps) {
  const p = defaults(props, { grid: false, kpiFolded: false });
  const kpiOpen = bindable(props, 'kpiOpen');
  const helpOpen = bindable(props, 'helpOpen');
  const fromFile = () => !p.m.run_id;
  const noCutoff = () => p.m.metrics?.best_f1_conf != null && p.m.metrics.precision === 0 && p.m.metrics.recall === 0;
  const label = () => (fromFile() ? 'Metrics stored with the file' : metricsLabel(p.source));
  const tiles = () => {
    const [m, mm] = [p.m, p.m.metrics];
    const where = fromFile() ? null : [p.source.datasetName, p.source.split].filter(Boolean).join(' · ') || null;
    const [[pv, pu], [bv, bu]] = [splitUnit(compact(m.params)), splitUnit(bytes(m.bytes, prefs.units))];
    const dtype = m.precision === 'f32' || m.precision === 'f16' ? `${m.precision} weights` : null;
    return [
      { key: 'map', label: 'mAP50-95', value: metric(mm?.map50_95), sub: where ? `IoU 0.50–0.95 · ${where}` : 'IoU 0.50–0.95' },
      { key: 'map50', label: 'mAP50', value: metric(mm?.map50), sub: 'IoU 0.50' },
      { key: 'pr', label: 'Precision / Recall', pair: [metric(mm?.precision), metric(mm?.recall)] as const, sub: noCutoff() ? 'No useful threshold' : atBestF1(mm?.best_f1_conf) },
      { key: 'params', label: 'Parameters', value: pv, unit: pu, sub: `${num(m.flops_g, 1)} GFLOPs` },
      { key: 'size', label: 'File size', value: bv, unit: bu, sub: ['.folo', dtype].filter(Boolean).join(' · ') },
    ] as { key: string; label: string; value?: string; unit?: string; pair?: readonly [string, string]; sub: string }[];
  };
  const kHelp = () => <InfoButton label="What these metrics mean" controls="metric-help" bind:open={helpOpen} class="k-help" />;
  const metricHelp = () => (
    <dl class="k-body" id="metric-help">
      <div><dt>AP and mAP</dt><dd>AP is the area under one class's precision–recall curve. mAP is the mean of AP over all {p.m.classes.length} classes; per-class tables show AP.</dd></div>
      <div><dt>50 and 50-95</dt><dd>The overlap (IoU) a box needs with a true box to count as found: 0.50, or AP averaged over IoU 0.50 to 0.95 in 0.05 steps.</dd></div>
      <div>
        <dt>Precision, recall</dt>
        <dd>
          Measured at the confidence that gives the best F1 (precision and recall balanced, averaged over classes, at IoU 0.50): the model's best trade-off between missed objects and false boxes.{' '}
          {noCutoff() ? <>These weights had no correct detections at that point.</> : p.m.metrics?.best_f1_conf != null ? <>Here conf {conf(p.m.metrics.best_f1_conf)}, from the epoch that wrote these weights.</> : <>This model's file does not say which threshold that was.</>}
        </dd>
      </div>
      <div>
        <dt>Evaluated on</dt>
        <dd>
          {fromFile() ? (
            <>Not recorded: these numbers came with the file, and it does not say which dataset or split they are on (so the Models list does not rank them).{sourceShort(p.source) ? ` The curves and the matrix are this server's own evaluation, on ${sourceShort(p.source)}.` : ''}</>
          ) : (
            <>{evaluatedOn(p.source, p.ev ? p.ev.images : null)}, at {p.m.imgsz} px, {p.head === 'o2o' ? 'end to end (the one-to-one head, no NMS)' : 'with NMS IoU 0.7'}.</>
          )}
        </dd>
      </div>
    </dl>
  );

  return (
    <>
      {p.grid ? (
        <section class="kpi-grid num" class:folded={p.kpiFolded} aria-label={label()}>
          {p.kpiFolded ? (
            <button type="button" class="kpi-line" aria-expanded={kpiOpen.get()} aria-controls="kpi-cells" onclick={() => kpiOpen.set(!kpiOpen.get())}>
              <span class="kl-name">mAP50-95</span><span class="kl-value">{metric(p.m.metrics?.map50_95)}</span>
              <span class="kl-verb">All metrics <ChevronDown size={14} aria-hidden="true" /></span>
            </button>
          ) : null}
          {!p.kpiFolded || kpiOpen.get() ? (
            <>
              <dl class="kg" id="kpi-cells">
                <For each={phoneKpis(p.m)} key={(k) => k.label}>
                  {(k, i) => <div class="kg-cell" class:hero={i() === 0}><dt>{k().label}{i() === 0 ? kHelp() : null}</dt><dd>{metric(k().value)}</dd></div>}
                </For>
              </dl>
              {helpOpen.get() ? metricHelp() : null}
            </>
          ) : null}
        </section>
      ) : (
        <section class="kpis" aria-label={label()}>
          <KpiStrip>
            <For each={tiles()} key={(k) => k.key}>
              {(k, i) => (
                <div class={`kpi ${k().key}`} class:hero={i() === 0}>
                  <span class="k-label"><span class="truncate">{k().label}</span>{i() === 0 ? kHelp() : null}</span>
                  <span class="k-value num"><Figure value={k().pair ? k().pair!.join(' / ') : k().value!} unit={k().unit} /></span>
                  <span class="k-sub" title={k().sub}>{k().sub}</span>
                </div>
              )}
            </For>
            {helpOpen.get() ? metricHelp() : null}
          </KpiStrip>
        </section>
      )}
    </>
  );
}

/** Operating point and server-calibrated threshold bar inside Model Detail (`#pr`). */
export function ThresholdsBar(props: ThresholdsBarProps) {
  const [cal, op] = [() => props.calibrated, () => props.operatingPoint];
  const globalConf = () => cal()?.payload.global.best_conf ?? op().globalConf;
  const macroF1 = () => cal()?.payload.macro_f1 ?? op().macroF1;
  const n = () => cal()?.payload.per_class.length ?? op().classCount;

  return (
    <div class="thr-bar" data-model-thresholds={cal() ? 'calibrated' : 'operating-point'}>
      <div class="thr-info">
        <span class="thr-title">{cal() ? 'Calibrated thresholds' : 'Operating point'}</span>
        <span class="thr-meta num">{cal() ? 'global conf' : 'best-F1 conf'} {formatConfThreshold(globalConf())} · macro-F1 {metric(macroF1())} · {n()} {n() === 1 ? 'class' : 'classes'}</span>
        <span class="thr-hint">
          {cal() ? 'Only classes with a positive F1 get an override. All other classes use the global confidence threshold.'
            : props.canCalibrate ? 'Calibrate via validation for per-class thresholds.json download and Playground overrides, or apply the global threshold now.'
              : <>Measured global best-F1 threshold; run <span class="mono">folo val --save-thresholds</span> for per-class thresholds.json.</>}
        </span>
      </div>
      <div class="thr-actions">
        {!cal() && props.canCalibrate && props.onCalibrate ? (
          <Button size="sm" variant="ghost" icon={SlidersHorizontal} loading={!!props.calibrating} data-calibrate-thresholds onclick={props.onCalibrate}>{props.calibrating ? 'Calibrating…' : 'Calibrate per-class'}</Button>
        ) : null}
        {cal() || props.canCalibrate ? (
          <Button size="sm" variant="ghost" icon={Download} loading={!!props.calibrating} data-download-thresholds onclick={props.onDownload}>Download thresholds.json</Button>
        ) : null}
        <Button size="sm" icon={ScanSearch} disabled={!!props.calibrating} data-apply-playground onclick={props.onApplyPlayground}>Apply in Playground</Button>
      </div>
    </div>
  );
}

/** Model details panel: three-column label/value grid of specs, provenance, classes, and latency. */
export function DetailsList(props: DetailsListProps) {
  const aboutOpen = bindable(props, 'aboutOpen');
  const expandedFor = signal<string | null>(null);
  const classesOpen = computed(() => expandedFor.get() === props.m.id);
  const provErrorParts = computed(() => {
    const [data, errs] = [props.context.data, props.context.data?.errors];
    if (props.context.loading || !errs || (data!.runId !== undefined && data!.runId !== props.m.run_id)) return [];
    return PROV_LABELS.filter(([k]) => errs[k] !== undefined).map(([, label]) => label);
  });
  const here = computed(() => measuredLatency(props.tp.data, props.m.arch, props.m.imgsz));
  const [m, done, src, h, refMs] = [() => props.m, () => props.context.data?.epochs ?? null, () => props.source, () => here.get()!, () => e2eMs[props.m.arch]];
  const epochLabel = () => weightsEpoch(m(), props.run, done());
  const chips = (slice: readonly string[], offset: number) => (
    <For each={slice} key={(_, i) => i + offset}>{(c, i) => <span class="chip"><span class="sw" style:background={classInk(i() + offset)} aria-hidden="true"></span>{c()}</span>}</For>
  );

  return (
    <>
      <div class="details" id="model-details">
        <dl class="col">
          <div class="kv"><dt>Architecture</dt><dd><Ident value={m().arch} /></dd></div>
          <div class="kv"><dt>Input size</dt><dd class="num">{m().imgsz} × {m().imgsz} px</dd></div>
          <div class="kv"><dt>Parameters</dt><dd class="num">{compact(m().params)} <span class="faint">({m().params.toLocaleString('en-US')})</span></dd></div>
          <div class="kv"><dt>Compute</dt><dd class="num">{num(m().flops_g, 1)} GFLOPs</dd></div>
          <div class="kv"><dt>Head</dt><dd>{HEAD_LABEL[props.head]}</dd></div>
          {m().trained_with ? <div class="kv"><dt>Trained in</dt><dd>{m().trained_with!.amp ? PRECISION_LABEL.amp : PRECISION_LABEL.f32}</dd></div> : null}
        </dl>
        <dl class="col">
          {m().trained_with ? <div class="kv" id="model-trained-for"><dt>Trained for</dt><dd class="num">{trainedFor(m(), props.run, done())}</dd></div> : null}
          {epochLabel() ? <div class="kv"><dt>Weights from</dt><dd class="num">{epochLabel()}</dd></div> : null}
          {props.stored ? <div class="kv"><dt>Stored as</dt><dd>{props.stored}</dd></div> : null}
          <div class="kv">
            <dt>File size</dt>
            <dd class="evald">
              <span class="num">{bytes(m().bytes, prefs.units)}</span>
              {m().trained_with && !m().fused ? <span class="faint">training checkpoint with optimizer state; exported as FOLO f16, about {bytes(m().params * F16_BYTES_PER_PARAM, prefs.units)}</span> : null}
            </dd>
          </div>
          <div class="kv">
            <dt>Classes</dt>
            <dd class="classes" id="model-classes">
              {chips(m().classes.slice(0, 10), 0)}
              {m().classes.length > 10 ? (
                <>
                  <button type="button" class="more-classes" aria-expanded={classesOpen.get()} aria-controls="model-classes-more" onclick={() => expandedFor.set(classesOpen.peek() ? null : props.m.id)}>
                    {classesOpen.get() ? 'Show fewer' : `+${m().classes.length - 10} more`}
                  </button>
                  {classesOpen.get() ? <span class="classes-more" id="model-classes-more">{chips(m().classes.slice(10), 10)}</span> : null}
                </>
              ) : null}
            </dd>
          </div>
          <div class="kv" class:stack={!m().run_id && m().source === 'published'}>
            <dt>Source</dt>
            <dd>
              {m().run_id ? (
                <>
                  <a class="link" href={href(`/runs/${m().run_id}`)}>{props.run?.name ?? m().run_id}</a>{' '}
                  {props.context.data?.dataset ? (
                    <><span class="faint">{' on '}</span>{!props.removed(props.context.data.dataset.id) ? <a class="link" href={href(`/datasets/${props.context.data.dataset.id}`)}>{props.context.data.dataset.name}</a> : <span>{props.context.data.dataset.name}</span>}</>
                  ) : null}
                </>
              ) : m().source === 'published' ? (
                <>
                  <span class="pub">Published weights{m().about ? <InfoButton label="Where these weights come from" controls="model-about" bind:open={aboutOpen} /> : null}</span>{' '}
                  <span class="about">{publishedSummary(m())}</span>{' '}
                  {m().about && aboutOpen.get() ? <span class="about" id="model-about">{m().about}</span> : null}
                </>
              ) : <span class="muted">Imported .folo file</span>}
            </dd>
          </div>
        </dl>
        <dl class="col">
          <div class="kv">
            <dt>Evaluated on</dt>
            <dd class="evald">
              {props.unevaluated ? <span class="muted">Not evaluated: no registered dataset has its classes</span>
                : src().datasetName && src().datasetId && !props.removed(src().datasetId) ? <a class="link" href={href(`/datasets/${encodeURIComponent(src().datasetId!)}`)}>{src().datasetName}</a>
                : src().datasetName ? <span>{src().datasetName}</span> : null}{' '}
              {props.unevaluated ? null : <span class="num" class:faint={!!src().datasetName}>{src().split ? `${splitWord(src().split!)} split` : 'split not reported'}{props.ev ? `, ${count(props.ev.images, 'image')}` : ''}</span>}
            </dd>
          </div>
          {props.lineage ? <div class="kv"><dt>Started from</dt><dd>{props.lineage.kind !== 'scratch' ? <Lineage origin={props.lineage} /> : <span class="muted">{FROM_SCRATCH}</span>}</dd></div> : null}
          <div class="kv"><dt>Model id</dt><dd><Ident value={m().id} class="muted" /></dd></div>
          <div class="kv"><dt>Created</dt><dd>{date(m().created)}</dd></div>
          {here.get() ? (
            <div class="kv">
              <dt>Measured latency</dt>
              <dd class="latency">
                <span class="num">{latencyMs(h().latency_ms)}</span>
                <Meta class="figs num"><span>on this server</span><span>{latencyRange(h().latency_ms_low, h().latency_ms_high)}</span></Meta>
                <Meta class="figs num"><span>{num(h().samples)} predictions</span><span>{m().imgsz} px</span><span>{h().precision}</span></Meta>
              </dd>
            </div>
          ) : null}
          <div class="kv">
            <dt>Reference latency</dt>
            <dd class="latency">
              {refMs() !== undefined ? (
                <><span class="num">{refMs()!.toFixed(2)} ms</span><Meta class="figs num"><Ident value={m().arch} /><span>640 px</span><span>RTX 4080 SUPER</span><span>end to end</span></Meta></>
              ) : <span class="faint">Not measured for <Ident value={m().arch} /> yet</span>}
            </dd>
          </div>
        </dl>
      </div>
      {provErrorParts.get().length ? (
        <div class="prov-err" role="status" data-provenance-error>
          <span>Could not load {provErrorParts.get().join(', ')}.</span>{' '}
          <Button size="sm" variant="ghost" loading={props.context.refreshing} onclick={() => void props.context.refresh()}>Retry</Button>
        </div>
      ) : null}
    </>
  );
}

css`
  .kpis { --kpi-columns: minmax(0, 2fr) minmax(0, 1fr) minmax(0, 1.5fr) minmax(0, 1fr) minmax(0, 1fr); position: relative; }
  .kpi { display: grid; grid-template-rows: 16px 40px 16px; gap: 6px; align-content: start; min-width: 0; }
  .k-label, .k-sub { font-size: var(--type-sm-size); line-height: 16px; color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .k-value { align-self: end; font-size: var(--type-2xl-size); line-height: 32px; letter-spacing: var(--type-2xl-tracking); font-weight: var(--weight-semibold); }
  .k-label { display: flex; align-items: center; gap: var(--space-1); min-width: 0; overflow: visible; }
  dt :global(.k-help), .k-label :global(.k-help) { margin: -4px 0; }
  .k-body { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3) var(--space-8); padding: var(--space-4); background: var(--bg-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .k-body > div { display: grid; grid-template-columns: 112px minmax(0, 1fr); align-content: start; gap: var(--space-3); max-width: calc(112px + var(--space-3) + var(--measure)); }
  .k-body dt { color: var(--text-primary); font-weight: var(--weight-medium); white-space: nowrap; }
  .k-body dd { min-width: 0; text-align: left; overflow-wrap: anywhere; color: var(--text-secondary); }
  .hero .k-value { font-size: var(--type-3xl-size); line-height: 40px; letter-spacing: var(--type-3xl-tracking); }
  .kpi-grid { position: relative; display: grid; border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); overflow: hidden; }
  .kg { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; background: var(--line-subtle); }
  .kg-cell { display: grid; grid-template-rows: 16px 32px; gap: 2px; padding: var(--space-2) var(--space-4); background: var(--bg-panel); min-width: 0; }
  .kg dt { display: flex; align-items: center; gap: var(--space-1); font-size: var(--type-sm-size); line-height: 16px; color: var(--text-tertiary); white-space: nowrap; }
  .kg .hero dt { color: var(--text-secondary); }
  .kg dd { min-width: 0; overflow-wrap: anywhere; text-align: left; padding-top: 6px; font-size: var(--type-lg-size); line-height: 26px; letter-spacing: var(--type-lg-tracking); font-weight: var(--weight-semibold); }
  .kg .hero dd { padding-top: 0; font-size: var(--type-2xl-size); line-height: var(--type-2xl-line); letter-spacing: var(--type-2xl-tracking); }
  .kpi-grid .k-body, .kpi-line + .kg { border-top: 1px solid var(--line-subtle); }
  .kpi-line { display: flex; align-items: baseline; gap: var(--space-2); width: 100%; min-height: 48px; padding: var(--space-3) var(--space-4); text-align: left; }
  .kpi-line:focus-visible { outline-offset: -2px; }
  .kl-name, .kl-verb { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .kl-value { font-size: var(--type-lg-size); line-height: 24px; letter-spacing: var(--type-lg-tracking); font-weight: var(--weight-semibold); }
  .kl-verb { display: inline-flex; align-self: center; align-items: center; gap: var(--space-1); margin-left: auto; }
  .kl-verb :global(svg) { color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .kpi-line[aria-expanded='true'] .kl-verb :global(svg) { transform: rotate(180deg); }
  .thr-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); background: var(--bg-panel); }
  .thr-info { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-1) var(--space-3); min-width: 0; }
  .thr-title, .thr-meta, .thr-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .thr-title { font-weight: var(--weight-medium); color: var(--text-primary); }
  .thr-meta, .thr-hint .mono { color: var(--text-secondary); }
  .thr-hint { flex-basis: 100%; color: var(--text-tertiary); }
  .thr-actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .link { color: var(--text-primary); }
  .link:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); }
  .sw { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
  .details { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: var(--space-8); align-items: start; }
  .details dt { color: var(--text-tertiary); white-space: nowrap; }
  .details dd { min-width: 0; overflow-wrap: anywhere; }
  .col { display: grid; align-content: start; min-width: 0; }
  .kv { display: grid; grid-template-columns: 112px minmax(0, 1fr); align-items: baseline; gap: var(--space-3); min-height: var(--control-md); padding: var(--space-1) 0; }
  .kv.stack dd { display: grid; gap: 2px; }
  .pub { display: inline-flex; align-items: center; gap: var(--space-1); }
  .about { max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); text-wrap: pretty; }
  .evald { display: grid; justify-items: start; }
  .evald .faint, .latency .faint, .latency :global(.figs) { font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .details dd.latency { display: grid; justify-items: start; gap: 2px; text-align: left; overflow-wrap: normal; }
  .latency :global(.figs) { color: var(--text-secondary); }
  .classes, .classes-more { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1); }
  .classes-more { flex-basis: 100%; }
  .chip { display: inline-flex; align-items: center; gap: 6px; height: 20px; padding: 0 6px; border-radius: var(--radius-xs); background: var(--bg-active); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .more-classes { display: inline-flex; align-items: center; height: 20px; padding: 0 var(--space-2); border-radius: var(--radius-xs); border: 1px solid var(--line-default); font-size: var(--type-sm-size); color: var(--text-secondary); cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .more-classes:hover { border-color: var(--line-strong); background: var(--bg-hover); color: var(--text-primary); }
  @media (pointer: coarse) { .more-classes { min-height: 44px; padding: 0 var(--space-3); } }
  .prov-err { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); margin-top: var(--space-3); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  @media (max-width: 1279px) { .details { grid-template-columns: repeat(2, minmax(0, 1fr)); } .col { display: contents; } }
  @media (max-width: 1023px) { .kpis { --kpi-columns: repeat(6, minmax(0, 1fr)); } .kpi { grid-column: span 2; } .kpi.params, .kpi.size { grid-column: span 3; } .k-body > div { grid-template-columns: minmax(0, 1fr); gap: 2px; max-width: var(--measure); } }
  @media (max-width: 767px) { .details { grid-template-columns: minmax(0, 1fr); } .k-body { grid-template-columns: minmax(0, 1fr); padding: var(--space-3); } .k-body > div { grid-template-columns: minmax(0, 1fr); gap: 2px; } }
`;
