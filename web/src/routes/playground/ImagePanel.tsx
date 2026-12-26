// Playground image panel (`ImagePanel`), empty-state drop zone (`DropZone`), and dataset image picker (`DatasetPicker`).
import ChevronDown from '$icons/chevron-down';
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import ChevronUp from '$icons/chevron-up';
import FileUp from '$icons/file-up';
import ImageIcon from '$icons/image';
import ImageOff from '$icons/image-off';
import Images from '$icons/images';
import Play from '$icons/play';
import Scan from '$icons/scan';
import TriangleAlert from '$icons/triangle-alert';
import Upload from '$icons/upload';
import X from '$icons/x';
import { bindable, computed, css, defaults, effect, For, Index, Key, MediaQuery, onCleanup, Show, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Dataset, DatasetImage as Img, Model, Prediction, Split } from '$lib/api/types';
import { classColor, media } from '$lib/design/tokens';
import DatasetImage from '$lib/detect/DatasetImage';
import DetectionView, { type ViewTrail } from '$lib/detect/DetectionView';
import { ms, num } from '$lib/format';
import { inferenceShortTag, PHASE_TEXT, type Backend, type BrowserEngine } from '$lib/inference/browser';
import { TOUCH_ONLY } from '$lib/shell/shortcuts';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Kbd from '$lib/ui/Kbd';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import SheetHandle from '$lib/ui/SheetHandle';
import { sheetDrag } from '$lib/ui/sheetDrag';
import Skeleton from '$lib/ui/Skeleton';
import Slider from '$lib/ui/Slider';
import Viewfinder from '$lib/ui/Viewfinder';
import { formatConfThreshold } from './perClassConf';
import { FORMATS, type Seg } from './playgroundState';
import { BACKEND_NAME, DEFAULTS, isEngineSuppressed, playgroundEffective, px, score, sourceImageKey, type Det, type Source } from './predict';
import { Swatch } from './Rail';
import ZoomStage, { createZoomState, resetZoomState, visibleLabelSlice } from './ZoomStage';

const SIX = Array.from({ length: 6 }), TWELVE = Array.from({ length: 12 }), PAGE = 24, SPLITS: Split[] = ['val', 'train', 'test'];
const SOURCES: { value: Seg; label: string; icon: typeof ImageIcon }[] = [
  { value: 'file', label: 'Image', icon: ImageIcon }, { value: 'dataset', label: 'Dataset', icon: Images },
  { value: 'video', label: 'Video', icon: Play }, { value: 'webcam', label: 'Camera', icon: Scan },
];

function DropZone(props: {
  dragging?: boolean; samples: { ds: Dataset; img: Img }[] | undefined; onbrowse: () => void; onpick: () => void;
  onvideo?: () => void; oncamera?: () => void; onsample: (ds: Dataset, img: Img) => void;
}) {
  const p = defaults(props, { dragging: false }), touchOnly = new MediaQuery(TOUCH_ONLY, false), phone = new MediaQuery(media.phone, false);
  const touch = () => touchOnly.current || phone.current;

  return (
    <div class="zone" class:dragging={p.dragging}>
      <div class="finder">
        <Viewfinder
          dragging={p.dragging}
          title={touch() ? 'Choose an image to detect objects' : p.dragging ? 'Release to detect' : 'Drop an image to detect objects'}
          description={() => <>{touch() ? <>{FORMATS} (other images are converted), from your photos, camera or files.</> : <>{FORMATS} (other images are converted). You can also paste from the clipboard with <span class="nowrap"><Kbd keys="Mod+V" />.</span></>}</>}
          actions={() => (
            <div class="sources">
              <Button size="lg" variant="primary" icon={Upload} onclick={p.onbrowse}>{touch() ? 'Choose an image' : 'Browse files'}</Button>
              <Button size="lg" icon={Images} onclick={p.onpick}>Pick from a dataset</Button>
              {p.onvideo ? <Button size="lg" icon={Play} onclick={p.onvideo}>Open video</Button> : null}
              {p.oncamera ? <Button size="lg" icon={Scan} onclick={p.oncamera}>Live camera</Button> : null}
            </div>
          )}
        />
      </div>
      {p.samples === undefined || p.samples.length > 0 ? (
        <div class="samples">
          <p class="overline">Try a sample</p>
          <ul>
            {p.samples === undefined ? (
              <Index each={SIX}>{() => <li><Skeleton h="100%" r="var(--radius-sm)" image /></li>}</Index>
            ) : (
              <For each={p.samples} key={(s) => s.ds.id + s.img.id}>
                {(s) => (
                  <li>
                    <button type="button" class="sample" onclick={() => p.onsample(s().ds, s().img)} aria-label={`Try ${s().img.file} from ${s().ds.name}`} title={`${s().ds.name} / ${s().img.file}`}>
                      <DatasetImage datasetId={s().ds.id} imageId={s().img.id} width={s().img.width} height={s().img.height} thumb={160} classes={s().ds.classes} fit="cover" compact />
                      <span class="tag">{s().ds.name}</span>
                    </button>
                  </li>
                )}
              </For>
            )}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

export function DatasetPicker(props: { open?: boolean; onpick: (d: Dataset, img: Img, at: number) => void; onclose?: () => void; prefer?: readonly string[] }) {
  const p = defaults(props, { prefer: [] as readonly string[] }), open = bindable(props, 'open', false);
  const datasets = new Resource((s) => (open.get() ? hub.api.datasets(s) : Promise.resolve(null)));
  const chosen = signal<string | null>(null), split = signal<Split>('val'), offset = signal(0);
  const list = computed(() => datasets.data ?? []), preferKey = computed(() => p.prefer.join('|'));
  const ds = computed(() => list.get().find((d) => d.id === chosen.get()) ?? list.get().find((d) => d.classes.join('|') === preferKey.get()) ?? list.get()[0] ?? null);
  const dsId = computed(() => ds.get()?.id ?? null), splitN = computed(() => { const d = ds.get(); return d ? d.splits[split.get()] : 0; });

  effect(() => { const d = ds.get(); if (!d) return; untrack(() => { offset.set(0); if (d.splits[split.get()] === 0) split.set(SPLITS.find((x) => d.splits[x] > 0) ?? 'train'); }); });
  const images = new Resource((s) => { const id = dsId.get(), sp = split.get(), off = offset.get(); return id && open.get() ? hub.api.datasetImages(id, { split: sp, offset: off, limit: PAGE }, s) : Promise.resolve(null); });
  const splits = computed(() => { const d = ds.get(); return SPLITS.filter((s) => !d || d.splits[s] > 0).map((s) => ({ value: s, label: s, meta: d ? num(d.splits[s]) : undefined })); });

  const pick = (img: Img) => { const d = ds.peek(); if (!d) return; p.onpick(d, img, offset.peek() + Math.max(0, images.data?.images.indexOf(img) ?? 0)); open.set(false); };

  return (
    <Dialog
      bind:open={open} title="Pick an image" description="Run the model on an image from a registered dataset." size="lg" onclose={p.onclose}
      footer={() => (
        <>
          <span class="range num">{splitN.get() ? <>{num(offset.get() + 1)}–{num(Math.min(splitN.get(), offset.get() + PAGE))} of {num(splitN.get())}</> : null}</span>
          <Button size="sm" variant="ghost" icon={ChevronLeft} aria-label="Previous page" disabled={offset.get() === 0} onclick={() => offset.set(Math.max(0, offset.get() - PAGE))} />
          <Button size="sm" variant="ghost" icon={ChevronRight} aria-label="Next page" disabled={offset.get() + PAGE >= splitN.get()} onclick={() => offset.set(offset.get() + PAGE)} />
        </>
      )}
    >
      {datasets.error && !datasets.data ? <ErrorState error={datasets.error} retry={() => datasets.refresh()} compact />
        : datasets.data && list.get().length === 0 ? <EmptyState icon={Images} title="No datasets registered" description="Register a dataset first, or drop an image file instead." />
          : (
            <>
              <div class="bar">
                <div class="ds-select"><Select label="Dataset" value={ds.get()?.id ?? ''} options={list.get().map((d) => ({ value: d.id, label: d.name }))} disabled={!list.get().length} onchange={(v) => { chosen.set(v); offset.set(0); }} /></div>
                <Segmented label="Split" size="sm" bind:value={split} options={splits.get()} onchange={() => offset.set(0)} />
              </div>
              {images.error ? <ErrorState error={images.error} retry={() => images.refresh()} compact /> : (
                <div class="grid" aria-busy={images.loading}>
                  {!images.data || images.loading ? <Index each={TWELVE}>{() => <Skeleton h="auto" r="var(--radius-sm)" class="thumb-sk" image />}</Index> : (
                    <For each={images.data?.images ?? []} key={(img) => img.id}>
                      {(img) => (
                        <button type="button" class="thumb" onclick={() => pick(img())} aria-label={`Use ${img().file}${img().boxes.length ? '' : ', no boxes'}`} title={img().file}>
                          <DatasetImage datasetId={ds.get()?.id ?? ''} imageId={img().id} width={img().width} height={img().height} thumb={192} classes={ds.get()?.classes ?? []} fit="cover" compact />
                          {!img().boxes.length ? <span class="bare" aria-hidden="true">No boxes</span> : null}
                        </button>
                      )}
                    </For>
                  )}
                </div>
              )}
            </>
          )}
    </Dialog>
  );
}

interface ImagePanelProps {
  notice: 'file' | 'error' | null; noticeEl?: HTMLElement | undefined; badFile: { name: string; why: string | null } | null;
  model: Model | null; chooseWeights: () => void; browse: () => void; runOn?: 'server' | Backend; error: unknown; onRetry?: () => void;
  oom: boolean; browserOff: string | null; smaller: Model | null; localBackend: Backend; chooseModel: (id: string) => void;
  ondragover: (e: DragEvent) => void; ondragleave: (e: DragEvent) => void; ondrop: (e: DragEvent) => void;
  source: Source | null; seg?: Seg; onSeg: (v: Seg) => void; runOnNote: string | null; sourceName: string; shortName: string;
  dims: { width: number; height: number } | null; pickerOpen?: boolean; clear: () => void; dragging: boolean;
  samples: { ds: Dataset; img: Img }[] | undefined; setSource: (s: Source) => void; src: string | null;
  imageError?: boolean; onImageLoad?: (ok: boolean) => void; onImageRetry?: () => void;
  pred: Prediction | null; cut?: boolean; kept: Det[]; trails?: readonly ViewTrail[]; truthBoxes: Img['boxes']; truthOnly?: Set<number> | null;
  classes: string[]; labels: boolean; scores: boolean; only: Set<number> | null; activeIdx: number | null; selectedIdx: number | null;
  hover?: Det | null; pickFromImage: (i: number) => void; predicting: boolean; unsyncedPreview?: 'ready' | 'loading' | 'error' | null;
  engine: BrowserEngine; sheetShown: boolean; tablet: boolean; o2o?: boolean; rail: boolean; conf?: number; hasPerClassConf?: boolean; iou?: number; onIouEdit?: () => void;
  result: { boxes: Det[]; ms: number } | null; rows: { b: Det; i: number }[]; hidden: Set<number>; maxDet: number; weightsMissing: boolean;
  moreBtn?: HTMLElement | undefined; closeSheet: () => void; moreOpen?: boolean; sheetTitle: string; sheetEl?: HTMLElement | undefined;
  resetButton: () => JSX.Element; moreBody: () => JSX.Element; compareStage?: (() => JSX.Element) | null;
  compareFacts?: { countA: number | null; countB: number | null; deltaText: string | null; side: string; selected: Det | undefined } | null;
  phone?: boolean; mediaActive?: boolean; mediaLabel?: string; liveStage?: (() => JSX.Element) | null;
  mediaBar?: (() => JSX.Element) | null; batchBar?: (() => JSX.Element) | null; zoomResetKey?: string; keepPrevious?: boolean;
  onOpenVideo?: () => void; onStartWebcam?: () => void;
}

export default function ImagePanel(props: ImagePanelProps) {
  const singleZoom = createZoomState();
  effect(() => { if (!props.source || !props.dims || props.imageError || props.compareStage) { resetZoomState(singleZoom, false); singleZoom.clipping.set(false); } });
  const noticeEl = bindable(props, 'noticeEl') as Signal<HTMLElement | undefined>, runOn = bindable(props, 'runOn', 'server');
  const seg = bindable(props, 'seg', 'file'), pickerOpen = bindable(props, 'pickerOpen', false);
  const hover = bindable(props, 'hover', null), conf = bindable(props, 'conf', DEFAULTS.conf), iou = bindable(props, 'iou', DEFAULTS.iou);
  const moreBtn = bindable(props, 'moreBtn') as Signal<HTMLElement | undefined>, moreOpen = bindable(props, 'moreOpen', false);
  const sheetEl = bindable(props, 'sheetEl') as Signal<HTMLElement | undefined>;

  const sel = () => (props.compareStage ? props.compareFacts?.selected : props.selectedIdx !== null ? props.kept[props.selectedIdx] : undefined);
  const effective = computed(() => playgroundEffective(props.pred, iou.get(), !!props.o2o));
  const isO2o = computed(() => !!props.o2o || effective.get()?.head === 'o2o');
  const hideQuickIou = computed(() => !!props.o2o || (!(props.compareStage || props.compareFacts) && effective.get()?.head === 'o2o'));
  const activeIou = computed(() => {
    const eff = effective.get();
    return isEngineSuppressed(props.pred) && eff && Number.isFinite(eff.iou) ? eff.iou : iou.get();
  });
  const hideDefaultIou = computed(() => {
    const eff = effective.get();
    return Math.abs(activeIou.get() - DEFAULTS.iou) <= 1e-6 && !(isEngineSuppressed(props.pred) && eff?.overrides?.includes('iou'));
  });
  const confLabel = () => (props.hasPerClassConf ? 'per-class conf' : `conf ≥ ${formatConfThreshold(conf.get())}`);
  const hasStageContent = () => !!props.source || !!props.mediaActive;
  let viewer: HTMLDivElement | undefined;
  const still = computed(() => (props.source && !props.mediaActive && props.dims ? sourceImageKey(props.source) : null));
  let lastImage = still.peek();
  effect(() => {
    const next = still.get();
    if (next === lastImage) return;
    lastImage = next;
    if (!next || !untrack(() => props.phone || props.tablet)) return;
    const frame = requestAnimationFrame(() => viewer?.scrollIntoView?.({ block: 'start' }));
    onCleanup(() => cancelAnimationFrame(frame));
  });
  const whereOn = () => `${props.model?.name} on ${runOn.get() === 'server' ? 'the server' : `this browser · ${BACKEND_NAME[runOn.get() as Backend]}`}`;
  const waitingText = () =>
    props.predicting ? 'Running inference…' : props.unsyncedPreview === 'error' ? 'Video unavailable' : props.unsyncedPreview ? 'Preview frame — not yet detected' : props.weightsMissing ? 'Waiting for the model file' : 'Waiting for a model';

  function onSheetFocusOut(e: FocusEvent) {
    if (!props.sheetShown) return;
    const next = e.relatedTarget as Node | null;
    if (!next || sheetEl.peek()?.contains(next) || moreBtn.peek()?.contains(next) || (next instanceof Element && next.closest('dialog[open]'))) return;
    moreOpen.set(false);
  }

  const dropHint = () => <>{props.dragging ? <div class="drop-hint"><span>Drop to replace</span></div> : null}</>;

  return (
    <div class="viewer" ref={(el) => (viewer = el)} class:loaded={hasStageContent()} ondragover={props.ondragover} ondragleave={props.ondragleave} ondrop={props.ondrop}>
      <Panel pad="none">
        <div class="vbar">
          {props.phone && props.source ? (
            <span class="source-picker"><Select<Seg> label="Image source" size="sm" bind:value={seg} onchange={props.onSeg} options={SOURCES} /></span>
          ) : (
            <span class="seg"><Segmented label="Image source" size="sm" iconOnly={props.phone || !!props.source} bind:value={seg} onchange={props.onSeg} options={SOURCES} /></span>
          )}
          {props.runOnNote && !hasStageContent() ? <span class="vbar-note" aria-hidden="true">{props.runOnNote}</span> : null}
          {props.source ? (
            <>
              {props.unsyncedPreview && props.mediaLabel
                ? <span class="src-name mono truncate" title={props.mediaLabel}>{props.mediaLabel}</span>
                : <span class="src-name mono truncate" title={props.sourceName}>{props.shortName}</span>}
              {props.dims ? <span class="src-dims num">{props.dims.width}×{props.dims.height}</span> : null}
              <span class="vbar-gap"></span>
              {props.rail ? (
                <span class="vb-facts num" class:gives={!props.result && props.notice === 'error'}>
                  {props.compareFacts ? (
                    <>
                      <span class="fi">A <b>{props.compareFacts.countA === null ? '—' : props.compareFacts.countA}</b></span>
                      <span class="fi">B <b>{props.compareFacts.countB === null ? '—' : props.compareFacts.countB}</b></span>
                      {props.compareFacts.deltaText !== null ? <span class="fi">Δ {props.compareFacts.deltaText}</span> : null}
                    </>
                  ) : props.result ? (
                    <>
                      <span class="fi"><b>{props.rows.length}</b> shown of {num(props.pred?.boxes.length)}{props.cut ? '+' : ''}<span class="cand"> candidates</span></span>
                      {props.hidden.size ? <span class="fi">{props.hidden.size} {props.hidden.size === 1 ? 'class' : 'classes'} hidden</span> : null}
                      {inferenceShortTag(props.pred?.inference) ? <span class="fi">{inferenceShortTag(props.pred?.inference)}</span> : null}
                      {props.pred ? <span class="fi">{ms(props.pred.timing.total_ms)}</span> : null}
                    </>
                  ) : props.notice === 'error' ? <span class="fi truncate" title={whereOn()}>{whereOn()}</span> : <span class="fi">{waitingText()}</span>}
                </span>
              ) : null}
              <Button size="sm" variant="ghost" class="replace" aria-label="Replace image" icon={props.phone ? undefined : props.source.kind === 'dataset' ? Images : Upload} onclick={() => (props.source?.kind === 'dataset' ? pickerOpen.set(true) : props.browse())}>Replace</Button>
              <Button size="sm" variant="ghost" class="clear" icon={X} aria-label="Clear image" onclick={props.clear} />
            </>
          ) : props.mediaActive ? (
            <>
              {props.mediaLabel ? <span class="src-name mono truncate" title={props.mediaLabel}>{props.mediaLabel}</span> : null}
              <span class="vbar-gap"></span>
              <Button size="sm" variant="ghost" class="clear" icon={X} aria-label="Close media" onclick={props.clear} />
            </>
          ) : null}
        </div>

        {props.notice ? (
          <Key when={props.notice}>
            <div class="notice cta-row" ref={noticeEl}>
              {props.notice === 'file' ? (
                <div class="need-file" class:bad={!!props.badFile} role="alert">
                  {props.badFile ? <TriangleAlert size={16} strokeWidth={1.75} aria-hidden="true" /> : <FileUp size={16} strokeWidth={1.75} aria-hidden="true" />}
                  <div class="nf-body">
                    {props.badFile ? (
                      <>
                        <p class="n-title">{props.badFile.why ? `${props.badFile.name} could not be loaded` : `${props.badFile.name} is not a .folo weights file`}</p>
                        <p class="nf-text">{props.badFile?.why ? <>{props.badFile?.why} </> : null}Choose {props.model?.name}'s <span class="mono">weights/best.folo</span> from its run's folder, or run it on the server.</p>
                      </>
                    ) : (
                      <>
                        <p class="n-title">This server cannot send model files yet</p>
                        <p class="nf-text">To run {props.model?.name} in the browser, choose its <span class="mono">.folo</span> file (<span class="mono">weights/best.folo</span> in the run's folder), or run it on the server.</p>
                      </>
                    )}
                    <div class="nf-actions cta-stack">
                      <Button size="sm" variant="primary" icon={FileUp} onclick={props.chooseWeights}>Choose .folo file</Button>
                      <Button size="sm" onclick={() => runOn.set('server')}>Run on the server</Button>
                    </div>
                  </div>
                </div>
              ) : (
                <ErrorState
                  error={props.error} title="Prediction failed" retry={props.onRetry} compact
                  hint={!props.oom ? undefined : props.browserOff ? (props.smaller ? 'Use a smaller model.' : undefined) : props.smaller ? 'Run it in this browser, or use a smaller model.' : 'Run it in this browser instead.'}
                  actions={() => (
                    <>
                      {props.oom && !props.browserOff ? (
                        <>
                          <Button size="sm" variant="primary" onclick={() => runOn.set(props.localBackend)}>Run in this browser</Button>
                          {props.smaller ? <Button size="sm" title={`${props.smaller?.name} is ${props.smaller?.arch}: a smaller model of the same classes`} onclick={() => props.smaller && props.chooseModel(props.smaller.id)}>Use {props.smaller?.name}</Button> : null}
                        </>
                      ) : null}
                    </>
                  )}
                />
              )}
            </div>
          </Key>
        ) : null}

        <div class="stage" class:empty={!hasStageContent()} class:compare={!!props.compareStage} class:single-view={!!props.source && !!props.dims && !props.compareStage && !props.imageError && !props.liveStage} style={{ '--ar': props.dims ? `${props.dims.width} / ${props.dims.height}` : undefined }}>
          {!hasStageContent() ? (
            <DropZone dragging={props.dragging} samples={props.samples} onbrowse={() => props.browse()} onpick={() => pickerOpen.set(true)} onvideo={props.onOpenVideo} oncamera={props.onStartWebcam} onsample={(ds, img) => props.setSource({ kind: 'dataset', ds, img })} />
          ) : props.liveStage ? (
            <>{props.liveStage}{dropHint()}</>
          ) : props.source && props.dims ? (
            <>
              {props.imageError ? (
                <div class="image-failed" role="status"><ImageOff size={18} strokeWidth={1.75} aria-hidden="true" /><span>Image unavailable</span>{props.onImageRetry ? <Button size="sm" variant="secondary" onclick={props.onImageRetry}>Retry</Button> : null}</div>
              ) : props.compareStage ? props.compareStage : (
                <ZoomStage zoom={singleZoom} resetKey={props.zoomResetKey ?? sourceImageKey(props.source)} imageWidth={props.dims.width} imageHeight={props.dims.height}>
                  <DetectionView
                    src={props.src} width={props.dims.width} height={props.dims.height} boxes={props.pred ? props.kept : []}
                    trails={props.pred ? props.trails : undefined} truth={props.truthBoxes} truthOnly={props.truthOnly}
                    classes={props.classes} labels={props.labels} scores={props.scores} only={props.only}
                    labelSlice={visibleLabelSlice(singleZoom, props.dims.width, props.dims.height)}
                    active={props.activeIdx} selected={props.selectedIdx} onhover={(i) => hover.set(i === null ? null : (props.kept[i] ?? null))}
                    onselect={props.pickFromImage} onload={props.onImageLoad} keepPrevious={props.keepPrevious} alt={props.sourceName}
                  />
                </ZoomStage>
              )}
              {!props.compareStage && props.notice === 'error' && !props.imageError ? <div class="failed-veil"><span>No boxes: the prediction failed</span></div> : null}
              {!props.compareStage && props.predicting ? (
                <>
                  <div class="scan" aria-hidden="true"><span></span></div>
                  <span class="busy" role="status">{runOn.get() === 'server' || hub.api.mock ? `Detecting with ${props.model?.name}…` : PHASE_TEXT[props.engine.phase] || 'Starting…'}</span>
                </>
              ) : null}
              {dropHint()}
            </>
          ) : null}
        </div>
        {props.mediaBar?.()}
        {props.batchBar?.()}

        {props.source ? (
          <div class="qconf" class:covered={props.sheetShown && !props.tablet} class:single={props.tablet && hideQuickIou.get()}>
            <Slider inline label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} />
            {props.tablet && !hideQuickIou.get() ? (
              <div class="qiou" title="Non-max suppression: a lower-scoring box of the same class is dropped when it overlaps a kept one by more than this.">
                <Slider id="pg-iou-quick" inline label="Overlap (IoU)" bind:value={iou} oninput={props.onIouEdit} min={0.05} max={0.95} step={0.05} />
              </div>
            ) : null}
          </div>
        ) : null}

        {props.source && (props.result || props.compareFacts) ? (
          <p class="pick-line num" class:empty={!sel()} aria-live="polite">
            <Show when={sel()}>{(s) => <>{props.compareFacts ? <b>{props.compareFacts.side}</b> : null}<Swatch color={classColor(s().class)} /><b>{s().name}</b> {score(s().score)}<span class="sep" aria-hidden="true">·</span>{px(s().x2 - s().x1)}×{px(s().y2 - s().y1)} px</>}</Show>
          </p>
        ) : null}

        {props.source && !props.rail ? (
          <>
            <div class="vfoot num">
              {props.compareFacts ? (
                <>
                  <span class="fi">A <b>{props.compareFacts.countA ?? '—'}</b> · B <b>{props.compareFacts.countB ?? '—'}</b></span>
                  <span class="fi" class:wide={!props.hasPerClassConf}>{confLabel()}</span>
                  <span class="grow"></span>
                </>
              ) : props.result ? (
                <>
                  <span class="fi"><b>{props.rows.length}</b> shown <span class="wide">of {num(props.pred?.boxes.length)}{props.cut ? '+' : ''} candidates</span></span>
                  <span class="fi" class:wide={!props.hasPerClassConf}>{confLabel()}</span>
                  {!isO2o.get() ? <span class="fi" class:wide={hideDefaultIou.get()}>IoU {activeIou.get().toFixed(2)}</span> : null}
                  {props.maxDet < DEFAULTS.maxDet ? <span class="fi">max {Math.round(props.maxDet)}</span> : null}
                  {props.hidden.size ? <span class="fi">{props.hidden.size} {props.hidden.size === 1 ? 'class' : 'classes'} hidden</span> : null}
                  {inferenceShortTag(props.pred?.inference) ? <span class="fi">{inferenceShortTag(props.pred?.inference)}</span> : null}
                  <span class="grow"></span>
                  {props.selectedIdx === null && props.rows.length > 0 && !props.compareStage ? <span class="tap">Tap a box to inspect</span> : null}
                  <span class="faint">filtered in {props.result.ms < 0.01 ? '<0.01' : props.result.ms.toFixed(2)} ms</span>
                </>
              ) : (
                <><span class={props.notice === 'error' ? 'faint truncate' : 'faint'}>{props.notice === 'error' ? whereOn() : waitingText()}</span><span class="grow"></span></>
              )}
              <span class="more-btn" ref={moreBtn} onfocusout={onSheetFocusOut}>
                <Button size="sm" variant="ghost" iconRight={props.tablet ? ChevronDown : ChevronUp} aria-expanded={props.sheetShown} aria-controls="pg-more" onclick={() => (props.sheetShown ? props.closeSheet() : moreOpen.set(true))}>{props.sheetTitle}</Button>
              </span>
            </div>
            <Show when={props.sheetShown ? (props.tablet ? 'pop' : 'sheet') : null} keyed>
              {(mode) => (
                <div class={mode()} id="pg-more" role="dialog" aria-modal="false" aria-labelledby="pg-more-title" tabindex={-1} ref={sheetEl} onfocusout={onSheetFocusOut}>
                  {mode() === 'pop' ? (
                    <div class="pop-head"><h2 id="pg-more-title">{props.sheetTitle}</h2>{props.resetButton}</div>
                  ) : (
                    <div class="sheet-head" use:sheetDrag={{ sheet: () => sheetEl.get(), close: props.closeSheet }}>
                      <SheetHandle /><h2 id="pg-more-title">{props.sheetTitle}</h2>{props.resetButton}
                      <Button size="sm" variant="ghost" icon={X} aria-label={`Close ${props.sheetTitle.toLowerCase()}`} onclick={props.closeSheet} />
                    </div>
                  )}
                  {props.moreBody}
                </div>
              )}
            </Show>
          </>
        ) : null}
      </Panel>
    </div>
  );
}

css`
  .zone { display: flex; flex-direction: column; align-items: center; gap: var(--space-4); height: 100%; padding: var(--space-4) var(--space-4) var(--space-8); background: var(--bg-inset); transition: background-color var(--dur-fast) var(--ease-standard); }
  .finder { display: grid; width: 100%; flex: none; min-height: clamp(280px, calc(100dvh - 420px), 480px); --vf-pad: var(--space-6); container-type: inline-size; }
  .sources { display: flex; align-items: center; justify-content: center; gap: var(--space-2); flex-wrap: wrap; }
  @container (max-width: 639px) { .sources { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); width: min(100%, 360px); } .sources :global(.btn) { padding-inline: var(--space-2); } }
  @container (max-width: 359px) { .sources { grid-template-columns: 1fr; width: min(100%, 240px); } }
  .zone.dragging { background: color-mix(in srgb, var(--bg-inset), var(--accent-solid) 6%); }
  .samples { display: grid; justify-items: center; gap: var(--space-3); width: 100%; max-width: 600px; }
  .samples .overline { display: flex; align-items: center; gap: var(--space-3); width: 100%; color: var(--text-secondary); font-weight: var(--weight-medium); }
  .samples .overline::before, .samples .overline::after { content: ''; flex: 1; border-top: 1px solid var(--line-default); }
  .samples ul, .grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: var(--space-2); }
  .samples ul { width: 100%; }
  .samples li, .grid :global(.thumb-sk) { aspect-ratio: 1; }
  .sample { position: relative; width: 100%; height: 100%; border-radius: var(--radius-md); overflow: hidden; box-shadow: 0 0 0 1px var(--line-default); transition: box-shadow var(--dur-fast) var(--ease-standard), transform var(--dur-fast) var(--ease-standard); }
  .sample:hover { box-shadow: 0 0 0 2px var(--accent-line); transform: translateY(-2px); }
  .sample:focus-visible, .thumb:focus-visible { outline-offset: 2px; }
  .tag { position: absolute; left: 4px; bottom: 4px; max-width: calc(100% - 8px); overflow: hidden; white-space: nowrap; text-overflow: ellipsis; padding: 0 4px; border-radius: var(--radius-xs); background: var(--bg-overlay); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: 16px; }
  .bar { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); margin-bottom: var(--space-3); flex-wrap: wrap; }
  .ds-select { width: 220px; }
  .thumb { position: relative; aspect-ratio: 1; border-radius: var(--radius-sm); overflow: hidden; box-shadow: 0 0 0 1px var(--line-subtle); transition: box-shadow var(--dur-fast) var(--ease-standard); }
  .thumb:hover { box-shadow: 0 0 0 1px var(--text-tertiary); }
  .bare { position: absolute; left: 4px; bottom: 4px; padding: 0 var(--space-1); border-radius: var(--radius-xs); background: var(--bg-scrim); color: var(--text-primary); font-size: var(--type-sm-size); line-height: 18px; pointer-events: none; }
  :global([data-theme='light']) .bare { background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); }
  .range { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .vbar { display: flex; align-items: center; gap: var(--space-3); min-height: 40px; padding: var(--space-1) var(--space-2) var(--space-1) var(--space-3); border-bottom: 1px solid var(--line-subtle); }
  .vb-facts { display: flex; flex-shrink: 0; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); white-space: nowrap; }
  .vb-facts.gives { flex-shrink: 1; min-width: 0; }
  .vb-facts .truncate, .vfoot .truncate { min-width: 0; }
  .vb-facts b, .vfoot b { color: var(--text-primary); font-weight: var(--weight-medium); }
  @media (min-width: 1024px) and (max-width: 1279px) { .vb-facts .cand, .vbar :global(.replace .label) { display: none; } .vbar :global(.replace) { width: var(--control-sm); padding: 0; } }
  .seg { flex-shrink: 0; display: flex; }
  .src-name { min-width: 0; color: var(--text-secondary); font-size: var(--type-sm-size); }
  .src-dims { color: var(--text-tertiary); font-size: var(--type-sm-size); flex-shrink: 0; }
  .vbar-gap, .grow { flex: 1; }
  .vbar-note { min-width: 0; margin-left: auto; padding-right: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); text-align: right; }
  .notice { padding: 0 var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .need-file { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3) 0; }
  .need-file > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--text-tertiary); }
  .need-file.bad > :global(svg) { color: var(--danger-text); }
  .nf-body { display: grid; gap: 2px; min-width: 0; }
  .n-title { font-weight: var(--weight-medium); }
  .n-title:focus, .notice :global(.title:focus), .sheet:focus { outline: none; }
  .nf-text { color: var(--text-secondary); }
  .nf-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); margin-top: var(--space-2); }
  .stage { position: relative; height: var(--stage-h); background: var(--bg-inset); }
  .stage.empty { height: auto; display: flex; flex-direction: column; border-radius: 0 0 calc(var(--radius-lg) - 1px) calc(var(--radius-lg) - 1px); overflow: hidden; }
  .scan { position: absolute; inset: 0; overflow: hidden; pointer-events: none; }
  .scan span { position: absolute; left: 0; right: 0; height: 2px; background: var(--accent-line); box-shadow: 0 0 12px var(--accent-line); opacity: 0.7; animation: scan 1.2s var(--ease-standard) infinite alternate; }
  @keyframes scan { from { top: 0; } to { top: calc(100% - 2px); } }
  @media (prefers-reduced-motion: reduce) { .scan span { display: none; } }
  .busy { position: absolute; top: var(--space-3); left: var(--space-3); padding: 2px 8px; border-radius: var(--radius-sm); background: var(--bg-overlay); box-shadow: var(--shadow-md); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .image-failed { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--space-2); padding: var(--space-4); background: var(--bg-inset); color: var(--text-tertiary); font-size: var(--type-sm-size); text-align: center; }
  .failed-veil { position: absolute; inset: 0; display: grid; place-items: center; padding: var(--space-4); background: color-mix(in srgb, var(--bg-inset) 72%, transparent); pointer-events: none; }
  .failed-veil span { padding: var(--space-1) var(--space-3); border-radius: var(--radius-sm); background: var(--bg-overlay); box-shadow: var(--shadow-md); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); text-align: center; }
  .drop-hint { position: absolute; inset: var(--space-3); display: grid; place-items: center; border-radius: var(--radius-md); border: 1px dashed var(--accent-line); background: color-mix(in srgb, var(--bg-inset) 70%, transparent); font-weight: var(--weight-medium); }
  .vfoot { display: flex; align-items: center; gap: var(--space-2); height: 32px; padding: 0 var(--space-3); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); color: var(--text-secondary); white-space: nowrap; overflow: hidden; }
  .fi + .fi::before { content: '·'; margin-right: var(--space-2); color: var(--text-tertiary); }
  .qconf, .tap, .pick-line { display: none; }
  .qconf :global(.slider) { flex: 1; min-width: 0; }
  .qconf :global(output.val) { font-family: var(--font-sans); font-variant-numeric: tabular-nums; }
  .sheet { position: fixed; left: 0; right: 0; bottom: calc(var(--tabbar-h) + env(safe-area-inset-bottom)); z-index: var(--z-overlay); display: flex; flex-direction: column; max-height: 45dvh; background: var(--bg-overlay); border-top: 1px solid var(--line-default); border-radius: var(--radius-xl) var(--radius-xl) 0 0; box-shadow: var(--shadow-lg); animation: sheet-in var(--dur-slow) var(--ease-out); transition: transform var(--dur-fast) var(--ease-standard); }
  @keyframes sheet-in { from { transform: translateY(100%); } }
  .sheet-head { position: relative; display: flex; align-items: center; gap: var(--space-1); min-height: 48px; padding: var(--space-2) var(--space-2) 0 var(--space-4); touch-action: none; }
  .sheet-head h2 { flex: 1; font-size: var(--type-md-size); line-height: var(--type-md-line); letter-spacing: var(--type-md-tracking); font-weight: var(--weight-medium); }
  .qconf :global(.slider.inline) { grid-template-columns: 112px minmax(0, 1fr) 48px; }
  .more-btn { display: none; flex-shrink: 0; }
  .more-btn :global(svg) { transition: transform var(--dur-fast) var(--ease-standard); }
  .more-btn :global([aria-expanded='true'] svg) { transform: rotate(180deg); }
  @media (pointer: coarse) { .vfoot { height: auto; min-height: 48px; } .more-btn :global(.btn) { min-height: 44px; } }
  @media (max-width: 1023px) { :global(.layout.fit) .stage { height: auto; aspect-ratio: var(--ar); max-height: var(--stage-h); padding: var(--space-1); } .stage.empty { height: auto; min-height: 0; } .viewer { order: 1; } }
  @media (min-width: 768px) and (max-width: 1023px) {
    .zone { padding-bottom: var(--space-4); }
    .finder { min-height: 0; --vf-pad: var(--space-6); }
    .qconf { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-6); align-items: center; min-height: 48px; padding: 0 var(--space-4); border-top: 1px solid var(--line-subtle); }
    .qconf.single { grid-template-columns: minmax(0, 1fr); }
    .qconf :global(.slider.inline) { grid-template-columns: auto minmax(0, 1fr) 48px; }
    .more-btn { display: inline-flex; }
    .vfoot { height: auto; min-height: 32px; flex-wrap: wrap; row-gap: var(--space-1); padding-block: var(--space-1); }
    .vfoot .more-btn { margin-left: auto; }
    .vfoot .wide { display: none; }
    .viewer { position: relative; }
    .pop { position: absolute; top: calc(100% + 6px); right: var(--space-2); z-index: var(--z-overlay); width: 360px; background: var(--bg-overlay); border: 1px solid var(--line-default); border-radius: var(--radius-lg); box-shadow: var(--shadow-lg); color: var(--text-primary); font-size: var(--type-base-size); white-space: normal; animation: pop-in var(--dur-fast) var(--ease-out); }
    .pop:focus { outline: none; }
    .pop-head { display: flex; align-items: center; gap: var(--space-1); min-height: 40px; padding: var(--space-1) var(--space-2) 0 var(--space-4); }
    .pop-head h2 { flex: 1; font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-medium); }
    @keyframes pop-in { from { opacity: 0; transform: translateY(-2px); } }
  }
  @media (max-width: 767px) {
    .zone { gap: var(--space-6); padding: var(--space-3) var(--space-3) var(--space-6); }
    .finder { min-height: 0; --vf-pad: var(--space-8) var(--space-4); }
    .samples ul, .grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .ds-select { width: 100%; }
    .viewer.loaded { margin: 0 calc(-1 * var(--space-4)); }
    .viewer.loaded :global(.panel) { border-left: 0; border-right: 0; border-radius: 0; }
    .viewer.loaded .vbar, .viewer.loaded .vfoot, .viewer.loaded .notice, .viewer.loaded .pick-line, .viewer.loaded .qconf { padding-left: var(--space-4); padding-right: var(--space-4); }
    .viewer.loaded .vbar { padding-right: var(--space-2); gap: var(--space-2); }
    .viewer.loaded .vfoot { height: auto; min-height: 40px; flex-wrap: wrap; row-gap: var(--space-1); padding-top: var(--space-1); padding-bottom: var(--space-1); padding-right: var(--space-2); }
    .vfoot .grow, .vbar .src-dims, .vbar-gap, .vfoot .wide, .vfoot .faint { display: none; }
    .vfoot .more-btn { margin-left: auto; }
    .more-btn { display: inline-flex; }
    .vbar .src-name { display: block; flex: 1; }
    .source-picker { flex: none; width: 100px; }
    .vbar :global(.replace) { --h: 44px; padding-inline: var(--space-1); }
    .vbar:has(.source-picker) { gap: var(--space-1); }
    .tap { display: inline; color: var(--text-tertiary); }
    .pick-line { display: flex; align-items: center; gap: 6px; min-height: 32px; padding: 0 var(--space-3); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); color: var(--text-secondary); white-space: nowrap; overflow: hidden; }
    .pick-line.empty { min-height: 0; border-top: 0; }
    .pick-line b { color: var(--text-primary); font-weight: var(--weight-medium); }
    .pick-line .sep { color: var(--text-tertiary); }
    .qconf.covered { visibility: hidden; }
    .qconf { display: flex; align-items: center; gap: var(--space-3); min-height: 48px; padding: 0 var(--space-3); border-top: 1px solid var(--line-subtle); }
    .stage, :global(.layout.fit) .stage { height: auto; aspect-ratio: var(--ar, 4 / 3); max-height: 70vh; }
    .stage.compare:not(.empty), :global(.layout.fit) .stage.compare:not(.empty) { aspect-ratio: auto; max-height: none; height: clamp(360px, min(62dvh, 100dvh - 308px - env(safe-area-inset-bottom)), 608px); }
    .stage.compare:not(.empty):has(:global(.compare-grid)), :global(.layout.fit) .stage.compare:not(.empty):has(:global(.compare-grid)) { height: clamp(400px, 100dvh - 144px - env(safe-area-inset-bottom), 760px); }
    .stage.single-view, :global(.layout.fit) .stage.single-view { aspect-ratio: auto; max-height: none; }
    .stage.single-view :global(.zoom-stage) { aspect-ratio: var(--ar); height: auto; max-height: 65dvh; }
    .stage:not(.empty) { padding: var(--space-1); }
    .stage.empty { aspect-ratio: auto; max-height: none; min-height: 0; }
  }
`;
