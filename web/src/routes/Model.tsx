// One model (`#/models/<id>`): scores, PR curves, calibrated thresholds, confusion matrix, details, and export.
import ArrowLeft from '$icons/arrow-left';
import ChevronDown from '$icons/chevron-down';
import Copy from '$icons/copy';
import Download from '$icons/download';
import GitCompare from '$icons/git-compare-arrows';
import Play from '$icons/play';
import ScanSearch from '$icons/scan-search';
import Sparkles from '$icons/sparkles';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, effect, MediaQuery, onCleanup, signal, tick } from 'fw';
import { ApiError } from '$lib/api/client';
import { fromModelEval } from '$lib/api/evaluation';
import { hub } from '$lib/api/index';
import { refreshOnModelsChange } from '$lib/api/models';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { RL_FEATURE, type Dataset, type Model as ModelT, type Run } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { fallbackNotice, sourceShort, splitWord, type EvalSource } from '$lib/evaluated';
import { ago, bytes, date, num } from '$lib/format';
import { FROM_SCRATCH_META, origin } from '$lib/lineage';
import { prefs } from '$lib/prefs';
import { href, router } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { copyText, pageCommands, type PageCommand } from '$lib/shell/pageCommands';
import { loadThroughput } from '$lib/throughput';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import Lineage from '$lib/ui/Lineage';
import Menu from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import Tabs from '$lib/ui/Tabs';
import { toast } from '$lib/ui/toast';
import ConfusionPanel from './model/ConfusionPanel';
import ExportDialog from './model/ExportDialog';
import {
  buildModelOperatingPoint, downloadModelThresholds, finishedEpochs, formatServerCalibration,
  THRESHOLD_CALIBRATION_FEATURE, weightsEpoch, type ServerModelCalibration,
} from './model/helpers';
import PrCurves from './model/PrCurves';
import { DetailsList, KpiSummary, ThresholdsBar, type ModelContext, type ProvenanceErrors } from './model/SummaryPanels';
import { datasetPresence, datasetsFor } from './overview/newDatasets';
import { formatConfThreshold } from './playground/perClassConf';
import { DEFAULTS as PLAYGROUND_DEFAULTS } from './playground/predict';
import { playgroundPath, stageThresholdHandoff } from './playground/session';
import Callout from './run/Callout';

export type ModelSection = 'curves' | 'classes' | 'confusion' | 'details';
export const MODEL_SECTIONS: { value: ModelSection; label: string }[] = [
  { value: 'curves', label: 'Curves' }, { value: 'classes', label: 'Classes' },
  { value: 'confusion', label: 'Confusion' }, { value: 'details', label: 'Details' },
];
/** Whether a section is visible: always on wider screens, only the active tab on phones. */
export const sectionShown = (phone: boolean, section: ModelSection, part: ModelSection) => !phone || section === part;
const isNotFound = (e: unknown) => e instanceof ApiError && e.status === 404;

export default function Model() {
  const id = computed(() => router.route.params.id ?? '');
  const model = new Resource((s) => hub.api.model(id.get(), s));
  refreshOnModelsChange(model);
  const gone = computed(() => (model.stale instanceof ApiError && model.stale.status === 404 ? model.stale : null));
  const crumbLabel = computed(() => model.data?.name ?? id.get());
  effect(() => setCrumbs({ label: 'Models', path: '/models' }, { label: crumbLabel.get() }));

  const runId = computed(() => model.data?.run_id ?? null);
  const finetunePath = (mid: string) => `/runs/new?weights=${encodeURIComponent(mid)}`;
  const tryPath = (mid: string) => `/playground?model=${encodeURIComponent(mid)}`;
<<<<<<< HEAD
  const comparePath = () => `/models/compare?ids=${encodeURIComponent(model.data!.id)}`;
=======
  const rlPath = (mid: string) => `/rl?base=${encodeURIComponent(`detect:${mid}`)}`;
  const hasRl = computed(() => !hub.lacks(RL_FEATURE) && hasFeature(sys.data, RL_FEATURE));
>>>>>>> 6b7b3e8f5 (rl: add agent-generated RL environments for any base model)

  pageCommands((): PageCommand[] => {
    const m = model.data;
    if (!m) return [];
    return [
      ...(m.fused !== true ? [{ id: 'model-finetune', label: `Fine-tune from ${m.name}`, match: ['Fine-tune', 'New run', 'Train'], icon: Play, run: () => router.go(finetunePath(m.id)) }] : []),
      ...(hasRl.get() ? [{ id: 'model-rl', label: `RL ${m.name}`, match: ['RL this model', 'Reinforcement learning', 'Environments'], icon: Sparkles, run: () => router.go(rlPath(m.id)) }] : []),
      { id: 'model-export', label: `Export ${m.name}`, match: ['Export model', 'ONNX'], icon: Download, run: () => exportOpen.set(true) },
      ...(operatingPoint.get() ? [
        ...(serverCal.get() || canCalibrate.get() ? [{ id: 'model-download-thresholds', label: 'Download calibrated thresholds (JSON)', match: ['thresholds.json', 'per-class'], icon: Download, run: () => void downloadThresholds() }] : []),
        { id: 'model-apply-playground', label: 'Apply calibrated thresholds in Playground', match: ['Playground', 'thresholds'], icon: ScanSearch, run: () => applyThresholdsInPlayground() },
      ] : []),
      { id: 'model-try', label: `Try ${m.name} in Playground`, match: ['Try model'], icon: ScanSearch, run: () => router.go(tryPath(m.id)) },
      { id: 'model-copy-id', label: 'Copy model id', match: [m.id], icon: Copy, run: () => void copyText(m.id, 'model id') },
    ];
  });

  const context = new Resource<ModelContext>(async (s) => {
    const rid = runId.get();
    if (!rid) return { runId: null, run: null, dataset: null, parent: null, epochs: null, errors: {} };
    let run: Run;
    try { run = await hub.api.run(rid, s); }
    catch (e) {
      if (s.aborted || (e instanceof DOMException && e.name === 'AbortError')) throw e;
      return { runId: rid, run: null, dataset: null, parent: null, epochs: null, errors: isNotFound(e) ? {} : { run: e } };
    }
    if (s.aborted) throw new DOMException('Aborted', 'AbortError');
    const from = origin(run.config.weights);
    const [metricsRes, datasetRes, parentRes] = await Promise.allSettled([
      hub.api.runMetrics(rid, s, Math.max(1, run.step)),
      hub.api.dataset(run.config.dataset_id, s),
      from.kind === 'model' ? hub.api.model(from.id, s) : Promise.resolve(null),
    ]);
    if (s.aborted) throw new DOMException('Aborted', 'AbortError');
    const errors: ProvenanceErrors = {};
    const take = <T,>(res: PromiseSettledResult<T>, key: keyof ProvenanceErrors, record = true): T | null => {
      if (res.status === 'fulfilled') return res.value;
      if (record && !isNotFound(res.reason)) errors[key] = res.reason;
      return null;
    };
    const epochs = finishedEpochs(run, take(metricsRes, 'metrics', run.status !== 'completed' && run.status !== 'stopped')?.epochs ?? null);
    const dataset: Dataset | null = take(datasetRes, 'dataset');
    const parent: ModelT | null = take(parentRes, 'parent');
    return { runId: rid, run, dataset, parent, epochs, errors };
  });
  refreshOnModelsChange(context);
  const lineage = computed(() => (context.data?.run ? origin(context.data.run.config.weights, context.data.parent ? [context.data.parent] : []) : null));

  const evaluation = new Resource((s) => hub.api.modelEval(id.get(), s));
  const sys = new Resource((s) => hub.api.system(s));
  const tp = new Resource((s) => loadThroughput(hub.api, s));
  const unevaluable = computed(() => evaluation.error instanceof ApiError && evaluation.error.code === 'no_matching_dataset');
  const evalHint = computed(() => (evaluation.error instanceof ApiError && evaluation.error.code === 'path_not_found' && /\bis gone\b/.test(evaluation.error.message) ? 'Move the dataset’s folder back where it was, then Retry.' : undefined));
  const ev = computed(() => {
    if (!evaluation.data) return null;
    const e = fromModelEval(evaluation.data), ds = context.data?.dataset;
    if (ds && e.source.datasetId === null && e.source.datasetName === null) e.source = { ...e.source, datasetId: ds.id, datasetName: ds.name };
    return e;
  });

  const operatingPoint = computed(() => (ev.get() ? buildModelOperatingPoint(ev.get()!) : null));
  const serverCal = signal<ServerModelCalibration | null>(null), calibrating = signal(false);
  let calAbort: AbortController | null = null, calSeq = 0;
  effect(() => { void [id.get(), hub.epoch]; calAbort?.abort(); calAbort = null; calSeq++; serverCal.set(null); calibrating.set(false); });
  onCleanup(() => calAbort?.abort());

  const canCalibrate = computed(() => { const e = ev.get(); return Boolean(hub.api.valModel && e?.source.datasetId && e?.source.split && (sys.data?.features ?? []).includes(THRESHOLD_CALIBRATION_FEATURE)); });

  async function fetchServerCalibration(): Promise<ServerModelCalibration | null> {
    if (serverCal.peek()) return serverCal.peek();
    const mData = model.data, e = ev.peek();
    if (!mData || !e?.source.datasetId || !e.source.split || !hub.api.valModel) return null;
    calAbort?.abort();
    const ctrl = (calAbort = new AbortController()), seq = ++calSeq;
    calibrating.set(true);
    try {
      const res = await hub.api.valModel({ model_id: mData.id, dataset_id: e.source.datasetId, split: e.source.split }, ctrl.signal);
      if (ctrl.signal.aborted || seq !== calSeq) return null;
      const formatted = formatServerCalibration(res.thresholds, mData.classes);
      if (!formatted) {
        const why = res.thresholds?.global?.best_f1 === 0 ? 'Validation found no useful confidence threshold.' : 'Validation did not return calibrated per-class thresholds.';
        toast.error(new Error(why), 'Calibration unavailable', { key: 'model-thresholds' });
        return null;
      }
      serverCal.set(formatted);
      return formatted;
    } catch (err) {
      if (!ctrl.signal.aborted && seq === calSeq) toast.error(err, 'Could not calibrate thresholds', { key: 'model-thresholds' });
      return null;
    } finally { if (seq === calSeq) { calAbort = null; calibrating.set(false); } }
  }

  const calSummary = (cal: ServerModelCalibration) => {
    const n = cal.payload.per_class.length;
    return `global ${formatConfThreshold(cal.payload.global.best_conf)} and ${n} ${n === 1 ? 'class threshold' : 'class thresholds'}`;
  };
  async function calibrateThresholds() {
    const cal = await fetchServerCalibration();
    if (cal) toast.success('Thresholds calibrated', `G${calSummary(cal).slice(1)} ready for download or Playground.`, undefined, { key: 'model-thresholds' });
  }
  async function downloadThresholds() {
    const mData = model.data, cal = mData ? await fetchServerCalibration() : null;
    if (mData && cal && downloadModelThresholds(mData.name, cal))
      toast.success('Thresholds downloaded', `Saved ${calSummary(cal)} (ready for folo predict --thresholds or Playground).`, undefined, { key: 'model-thresholds' });
  }
  function applyThresholdsInPlayground() {
    const mData = model.data, op = operatingPoint.peek();
    if (!mData || !op) return;
    const cal = serverCal.peek(), globalConf = cal?.payload.global.best_conf ?? op.globalConf, perClassConf = cal?.perClassConf ?? {};
    stageThresholdHandoff({ modelId: mData.id, modelName: mData.name, globalConf, perClassConf, classes: mData.classes });
    router.go(playgroundPath({ model: mData.id, source: null, conf: globalConf, iou: PLAYGROUND_DEFAULTS.iou, maxDet: PLAYGROUND_DEFAULTS.maxDet, perClassConf, explicitConf: true, explicitPerClass: true }));
  }

  const source = computed((): EvalSource => {
    if (ev.get()) return ev.get()!.source;
    const ds = context.data?.dataset ?? null;
    if (!ds) return { datasetId: null, datasetName: null, split: null, fallback: null };
    const empty = ds.splits.val === 0;
    return { datasetId: ds.id, datasetName: ds.name, split: empty ? 'train' : 'val', fallback: empty ? { requested: 'val', reason: 'empty_split', message: '' } : null };
  });
  const named = () => ((model.error && !model.data) || gone.get() ? [] : [context.data?.dataset?.id, source.get().datasetId]);
  const presence = datasetPresence(datasetsFor(named), named);
  const removed = (dsId: string | null | undefined) => presence(dsId) === 'removed';
  const notice = computed(() => fallbackNotice(source.get()));
  const prMeta = computed(() => {
    const src = source.get();
    return `${(phone.current ? (src.split ? `${splitWord(src.split)} split` : null) : sourceShort(src)) ?? 'precision by recall'} · IoU 0.5`;
  });

  const phone = new MediaQuery(media.phone, false);
  const allCurves = signal(false), exportOpen = signal(false), section = signal<ModelSection>('curves'), pickH = signal(0), backTo = signal<number | null>(null);
  const prSelected = signal<number[]>([]), prHovered = signal<number | null>(null), kpiOpen = signal(false), helpOpen = signal(false), aboutOpen = signal(false), metaOpen = signal(false);
  const showing = (part: ModelSection) => sectionShown(phone.current, section.get(), part);
  const smooth = (): ScrollBehavior => (matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth');
  effect(() => { if (section.get() !== 'curves') backTo.set(null); });

  async function jumpSection(to: ModelSection, scrollSel: string, focusSel: string, block: ScrollLogicalPosition) {
    section.set(to); await tick();
    document.querySelector<HTMLElement>(focusSel)?.focus({ preventScroll: true });
    document.querySelector<HTMLElement>(scrollSel)?.scrollIntoView({ block, behavior: smooth() });
  }
  const viewCurve = (cls: number) => (backTo.set(cls), jumpSection('curves', '#pr', '#pr .back', 'start'));
  const backToClasses = () => { const sel = `#per-class .disc[data-cls="${backTo.peek()}"]`; return jumpSection('classes', sel, sel, 'center'); };

  const stored = computed(() => {
    const md = model.data, p = md?.precision === 'f32' || md?.precision === 'f16' ? md.precision : null;
    return !p && md?.fused !== true ? null : [p, md?.fused === true ? 'fused, inference only' : null].filter(Boolean).join(' · ');
  });
  const curvesMode = { get: () => (allCurves.get() ? 'all' : 'band') as 'all' | 'band', set: (v: 'all' | 'band') => allCurves.set(v === 'all') };
  const m = () => model.data!, run = () => context.data?.run, done = () => context.data?.epochs ?? null, head = () => model.data!.head ?? 'o2m', map50 = () => (model.data!.run_id ? (model.data!.metrics?.map50 ?? null) : null);

  const provenance = () => (
    <>
      {m().run_id ? (
        <>
          <span>trained by <a class="link" href={href(`/runs/${m().run_id}`)}>{run()?.name ?? m().run_id}</a></span>
          {weightsEpoch(m(), run(), done()) ? <span>{weightsEpoch(m(), run(), done())}</span> : null}
          {lineage.get() && lineage.get()!.kind !== 'scratch' ? <span>fine-tuned from <Lineage origin={lineage.get()!} /></span>
            : lineage.get()?.kind === 'scratch' ? <span>{FROM_SCRATCH_META}</span> : null}
        </>
      ) : m().source === 'published' ? <span title={m().about}>published weights</span> : <span>imported</span>}
      <span class="faint" title={date(m().created)}>created {ago(m().created)}</span>
    </>
  );

  const evalFallback = (skeleton: () => JSX.Element) =>
    unevaluable.get() ? (
      <EmptyState title="Not evaluated" description={`No registered dataset has this model's ${m().classes.length === 1 ? 'class' : `${num(m().classes.length)} classes`}. Register one with the same classes, in the same order, to see its curves and per-class figures.`} />
    ) : evaluation.error ? (
      <ErrorState error={evaluation.error} retry={() => evaluation.refresh()} compact title="Could not load the evaluation" hint={evalHint.get()} />
    ) : skeleton();

  return (
    <>
      {(model.error && !model.data) || gone.get() ? (
        <Page title="Model" actions={() => <Button icon={ArrowLeft} href={href('/models')}>All models</Button>}>
          <ErrorState error={gone.get() ?? model.error} retry={() => model.refresh()} title="Could not load this model" />
        </Page>
      ) : !model.data ? (
        <Page title="Model" sub={() => <Skeleton w="320px" h="14px" />}><Skeleton h="106px" r="var(--radius-lg)" /><Skeleton h="480px" r="var(--radius-lg)" /></Page>
      ) : (
        <>
          <Page
            title={m().name} inlineActions={phone.current}
            sub={() => phone.current ? (
              <>
                <button type="button" class="meta-line num" aria-expanded={metaOpen.get()} aria-controls="model-meta" onclick={() => metaOpen.set(!metaOpen.get())}>
                  <Meta line><Ident value={m().arch} /><span>{m().classes.length} classes</span><span>{m().imgsz} px</span></Meta>
                  <ChevronDown size={14} aria-hidden="true" />
                </button>{' '}
                {metaOpen.get() ? <div class="meta-more" id="model-meta"><Meta><span class="num">{bytes(m().bytes, prefs.units)}</span>{provenance()}</Meta></div> : null}
              </>
            ) : <Meta><Ident value={m().arch} /><span class="num">{m().classes.length} classes</span><span class="num">{m().imgsz} px</span>{provenance()}</Meta>}
            actions={() => phone.current ? (
              <>
                <Button variant="primary" icon={ScanSearch} aria-label="Try in Playground" href={href(tryPath(m().id))}>Try</Button>
                <Menu label="More model actions" items={[
                  { label: 'Compare', icon: GitCompare, href: href(comparePath()) },
                  ...(m().fused !== true ? [{ label: 'Fine-tune', icon: Play, onclick: () => router.go(finetunePath(m().id)) }] : []),
                  ...(hasRl.get() ? [{ label: 'RL this model', icon: Sparkles, onclick: () => router.go(rlPath(m().id)) }] : []),
                  { label: 'Export', icon: Download, onclick: () => exportOpen.set(true) },
                ]} />
              </>
            ) : (
              <>
                <Button icon={GitCompare} href={href(comparePath())}>Compare</Button>
                {m().fused !== true ? <Button icon={Play} href={href(finetunePath(m().id))}>Fine-tune</Button> : null}
                {hasRl.get() ? <Button icon={Sparkles} href={href(rlPath(m().id))}>RL this model</Button> : null}
                <Button icon={Download} onclick={() => exportOpen.set(true)}>Export</Button>
                <Button variant="primary" icon={ScanSearch} href={href(tryPath(m().id))}>Try in Playground</Button>
              </>
            )}
          >
            {!phone.current ? <KpiSummary m={m()} source={source.get()} ev={ev.get()} head={head()} bind:helpOpen={helpOpen} /> : null}
            {notice.get() ? <Callout tone="warning" icon={TriangleAlert} title={notice.get()!.title} role="note" label="Evaluation split">{notice.get()!.why}</Callout> : null}
            {phone.current ? <div class="phone-pick" bind:offsetHeight={pickH}><Tabs label="Model sections" idPrefix="model-sec" bind:value={section} tabs={MODEL_SECTIONS} /></div> : null}
            <div class="parts" id="model-sec-panel" role={phone.current ? 'tabpanel' : undefined} aria-labelledby={phone.current ? `model-sec-${section.get()}` : undefined} style={{ '--pick-height': phone.current ? `${pickH.get()}px` : undefined }}>
              {phone.current ? <KpiSummary m={m()} source={source.get()} ev={ev.get()} head={head()} grid kpiFolded={phone.current} bind:kpiOpen={kpiOpen} bind:helpOpen={helpOpen} /> : null}
              <div class="part" class:off={!showing('curves')}>
                <Panel
                  title="Precision–recall" meta={prMeta.get()} pad="none" id="pr"
                  actions={() => <>{ev.get() && m().classes.length > 10 && !phone.current ? <Segmented size="sm" label="Curves shown" bind:value={curvesMode} options={[{ value: 'band', label: 'Band' }, { value: 'all', label: 'All curves' }]} /> : null}</>}
                >
                  {ev.get() ? (
                    <>
                      <PrCurves classes={m().classes} ev={ev.get()!} map50={map50()} view={phone.current ? 'curves' : 'all'} bind:allCurves={allCurves} modeInHeader bind:selected={prSelected} bind:hovered={prHovered} onback={backTo.get() !== null ? backToClasses : undefined} />
                      {operatingPoint.get() ? (
                        <ThresholdsBar operatingPoint={operatingPoint.get()!} calibrated={serverCal.get()} canCalibrate={canCalibrate.get()} calibrating={calibrating.get()} onCalibrate={() => void calibrateThresholds()} onDownload={() => void downloadThresholds()} onApplyPlayground={applyThresholdsInPlayground} />
                      ) : ev.get()!.bestF1Conf !== null ? (
                        <p class="no-threshold">Validation found no useful confidence threshold. Use <b>Try</b> to inspect predictions with the usual Playground settings.</p>
                      ) : null}
                    </>
                  ) : evalFallback(() => <div class="sk"><Skeleton h="24px" w="200px" /><Skeleton h="360px" /></div>)}
                </Panel>
              </div>
              {phone.current ? (
                <div class="part" class:off={!showing('classes')}>
                  <Panel title="Per class" meta={`${m().classes.length} classes · IoU 0.5`} pad="none" id="per-class">
                    {ev.get() ? <PrCurves classes={m().classes} ev={ev.get()!} map50={map50()} view="classes" bind:selected={prSelected} bind:hovered={prHovered} onviewcurve={viewCurve} />
                      : evalFallback(() => <div class="sk">{[0, 1, 2, 3, 4, 5].map(() => <Skeleton h="16px" />)}</div>)}
                  </Panel>
                </div>
              ) : null}
              <div class="part" class:off={!showing('confusion')}><ConfusionPanel m={m()} ev={ev.get()} source={source.get()} phone={phone} bind:section={section} evaluation={evaluation} /></div>
              <div class="part" class:off={!showing('details')}><Panel title={phone.current ? undefined : 'Details'} id="details"><DetailsList m={m()} tp={tp} run={run()} context={context} source={source.get()} ev={ev.get()} lineage={lineage.get()} unevaluated={unevaluable.get()} stored={stored.get()} head={head()} removed={removed} bind:aboutOpen={aboutOpen} /></Panel></div>
            </div>
          </Page>
          <ExportDialog model={m()} bind:open={exportOpen} datasetPath={context.data?.dataset?.path ?? null} evalSplit={source.get().split ?? null} />
        </>
      )}
    </>
  );
}

css`
  .link, :global(a.ident.link) { color: var(--text-primary); }
  .link:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); }
  .meta-line { display: inline-flex; align-items: center; gap: var(--space-1); min-width: 0; max-width: 100%; min-height: var(--control-md); color: var(--text-secondary); text-align: left; }
  @media (pointer: coarse) { .meta-line { min-height: 44px; } }
  .meta-line :global(svg) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .meta-line[aria-expanded='true'] :global(svg) { transform: rotate(180deg); }
  .meta-more { flex-basis: 100%; display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .part { display: grid; min-width: 0; }
  .off { display: none; }
  .phone-pick { position: sticky; top: var(--size-topbar); z-index: var(--z-sticky); margin-top: calc(-1 * var(--space-2)); background: var(--bg-app); }
  .phone-pick :global([role='tab']) { flex: 1; justify-content: center; }
  .parts { display: flex; flex-direction: column; gap: inherit; min-width: 0; }
  .sk { display: grid; gap: var(--space-2); padding: 0 var(--space-4) var(--space-4); }
  .no-threshold { padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  @media (max-width: 767px) { .parts { --pick-bottom: calc(var(--size-topbar) + var(--pick-height, 0px) + var(--space-2)); } .part :global(#pr), .part :global(#cm) { scroll-margin-top: var(--pick-height, 0px); } }
`;
