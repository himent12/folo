// Evaluation sample grid (`Samples`) and full-size `SampleInspector` modal with keyboard navigation and box filters.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import ImageOff from '$icons/image-off';
import { batch, computed, css, effect, For, Index, MediaQuery, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Box, RunSamples, Sample, ScoredBox } from '$lib/api/types';
import { matchImage } from '$lib/bench/match';
import { media } from '$lib/design/tokens';
import DatasetImage from '$lib/detect/DatasetImage';
import { scoresTitle } from '$lib/evaluated';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import { observeResize } from '$lib/ui/internal';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select.tsx';
import Skeleton from '$lib/ui/Skeleton';
import Slider from '$lib/ui/Slider';
import { usePhone } from '../routeUi';

export type SampleFilter = 'all' | 'fp' | 'fn' | 'tp';
export type SampleSort = 'order' | 'worst' | 'fp' | 'fn';
export type ReviewedSample = Sample & { fp: number; fn: number; tp: number; meanIou: number | null };
export const sampleOrders: { value: SampleSort; label: string }[] = [
  { value: 'order', label: 'Original order' }, { value: 'worst', label: 'Worst errors' },
  { value: 'fp', label: 'Most false positives' }, { value: 'fn', label: 'Most misses' },
];
const validBox = (b: Box) => Number.isFinite(b.x1) && Number.isFinite(b.y1) && Number.isFinite(b.x2) && Number.isFinite(b.y2) && b.x2 > b.x1 && b.y2 > b.y1;

/** Scores one validation sample at `confidence` (malformed predictions above threshold still count as FP). */
export function reviewSample(sample: Sample, confidence: number): ReviewedSample {
  const truth = sample.truth.filter(validBox), kept = sample.pred.filter((p) => Number.isFinite(p.score) && p.score >= confidence), pred = kept.filter(validBox);
  const { missed, detections } = matchImage(truth, pred), tp = truth.length - missed;
  return { ...sample, truth, pred, tp, fp: kept.length - tp, fn: missed, meanIou: tp ? detections.reduce((sum, box) => sum + box.iou, 0) / tp : null };
}

/** Filters and sorts reviewed samples worst-first (misses then lower IoU break ties), preserving server order on ties. */
export function selectSamples(samples: ReviewedSample[], filter: SampleFilter, sort: SampleSort) {
  const selected = samples.filter((s) => filter === 'all' || s[filter] > 0), errors = (s: ReviewedSample) => s.fp + s.fn, iouKey = (s: ReviewedSample) => s.meanIou ?? (errors(s) ? 0 : 2);
  if (sort === 'worst') return selected.sort((a, b) => errors(b) - errors(a) || b.fn - a.fn || iouKey(a) - iouKey(b));
  if (sort === 'fp' || sort === 'fn') return selected.sort((a, b) => b[sort] - a[sort] || errors(b) - errors(a));
  return selected;
}

interface SamplesProps {
  runId: string; classes: string[]; epochsDone: number; title?: string;
  unavailable?: boolean; datasetGone?: boolean; ended?: boolean; pending?: boolean;
}
interface SampleInspectorProps<T extends Sample> {
  samples: T[]; index: number | null; onindex: (i: number | null) => void;
  epoch: number | undefined; classes: string[]; preds: (s: T) => ScoredBox[];
  truth: (s: T) => Box[]; describe: (s: T) => string; datasetGone?: boolean;
}

const fileCaches = new WeakMap<object, Map<string, Promise<string | null>>>();
const compactOrders = sampleOrders.map((o) => ({
  ...o, short: { order: 'Order', worst: 'Worst', fp: 'Most FP', fn: 'Most FN' }[o.value],
}));
const SHOW_OPTIONS = [{ value: 'both' as const, label: 'Both' }, { value: 'pred' as const, label: 'Predicted' }, { value: 'truth' as const, label: 'Truth' }];

/** Resolves a dataset image's base file name once per API instance, or null when unavailable. */
export function imageFileName(datasetId: string, imageId: string): Promise<string | null> {
  const api = hub.api;
  let names = fileCaches.get(api);
  if (!names) fileCaches.set(api, (names = new Map()));
  const key = `${datasetId}/${imageId}`;
  let p = names.get(key);
  if (!p) {
    const digits = imageId.replace(/^\D+/, ''), at = digits !== '' ? Number(digits) : NaN, cache = names;
    p = Number.isFinite(at)
      ? api.datasetImages(datasetId, { offset: at, limit: 1 }).then(
          (r) => { const img = r.images[0]; return img && img.id === imageId ? (img.file.split(/[\\/]/).pop() ?? img.file) : null; },
          () => null,
        )
      : Promise.resolve(null);
    cache.set(key, p);
    p.then((n) => n === null && cache.delete(key));
  }
  return p;
}

/** Modal inspector for stepping through evaluation samples with buttons or Left/Right arrow keys. */
export function SampleInspector<T extends Sample>(props: SampleInspectorProps<T>) {
  const sample = computed(() => (props.index === null ? null : (props.samples[props.index] ?? null))), file = signal<string | null>(null);
  effect(() => {
    const s = sample.get();
    file.set(null);
    if (!s || props.datasetGone) return;
    let live = true;
    void imageFileName(s.dataset_id, s.image_id).then((n) => live && file.set(n));
    return () => { live = false; };
  });

  const count = () => props.samples.length;
  const step = (d: number) => {
    const i = props.index, next = i === null ? -1 : i + d;
    if (next >= 0 && next < count()) props.onindex(next);
  };
  effect(() => {
    if (props.index === null) return;
    const onkey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
      if (document.querySelectorAll('dialog[open]').length > 1 || (e.target instanceof Element && e.target.closest('input, select, textarea, [role="slider"]'))) return;
      e.preventDefault();
      step(e.key === 'ArrowLeft' ? -1 : 1);
    };
    window.addEventListener('keydown', onkey);
    return () => window.removeEventListener('keydown', onkey);
  });

  const title = computed(() => {
    const i = props.index;
    if (i === null) return 'Sample';
    const at = file.get() ?? `Sample ${i + 1} of ${count()}`;
    return props.epoch ? `${at} · epoch ${props.epoch}` : at;
  });

  return (
    <Dialog open={props.index !== null} onclose={() => props.onindex(null)} title={title.get()} description={sample.get() ? props.describe(sample.get()!) : undefined} size="lg" footer={() => <><span class="pos num" aria-live="polite">{(props.index ?? 0) + 1} of {count()}</span><Button icon={ChevronLeft} disabled={!props.index} onclick={() => step(-1)} title="Previous sample (←)">Previous</Button><Button iconRight={ChevronRight} disabled={props.index === null || props.index >= count() - 1} onclick={() => step(1)} title="Next sample (→)">Next</Button></>}>
      {sample.get() && props.datasetGone ? <p class="none">The dataset was removed, so this image is gone; the counts above are from the run.</p>
        : sample.get() ? <div class="big" style:aspect-ratio={`${sample.get()!.width} / ${sample.get()!.height}`} style:width={`min(100%, calc((min(720px, 100dvh - 48px) - 200px) * ${sample.get()!.width / sample.get()!.height}))`}><DatasetImage datasetId={sample.get()!.dataset_id} imageId={sample.get()!.image_id} width={sample.get()!.width} height={sample.get()!.height} boxes={props.preds(sample.get()!)} truth={props.truth(sample.get()!)} classes={props.classes} /></div> : null}
    </Dialog>
  );
}

export default function Samples(props: SamplesProps) {
  // Run samples only retain predictions at 0.25 and above (GET /runs/{id}/samples).
  const minConfidence = 0.25;
  const pick = signal('latest'), show = signal<'both' | 'pred' | 'truth'>('both'), conf = signal(minConfidence);
  const filter = signal<SampleFilter>('all'), order = signal<SampleSort>('order');
  const selected = signal<string | null>(null), cols = signal(4), showAll = signal(false), gridEl = signal<HTMLElement>();
  const FIRST = computed(() => cols.get() * Math.max(1, Math.round(8 / cols.get())));
  effect(() => {
    const el = gridEl.get();
    if (!el) return;
    const measure = () => cols.set(Math.max(1, getComputedStyle(el).gridTemplateColumns.split(' ').filter(Boolean).length));
    measure();
    return observeResize(el, measure);
  });

  const phone = usePhone(), wide = new MediaQuery(media.desktop, false);
  const rid = computed(() => props.runId), done = computed(() => props.epochsDone);
  const epoch = computed(() => { const n = done.get(), p = pick.get(); return p === 'latest' || Number(p) > n ? n : Number(p); });
  let samplesRef: Resource<{ runId: string; page: RunSamples } | null> | null = null;
  let prevRun = untrack(() => rid.get()), prevHubEpoch = untrack(() => hub.epoch);
  effect(() => {
    const id = rid.get(), hubEpoch = hub.epoch;
    if (id === prevRun && hubEpoch === prevHubEpoch) return;
    prevRun = id; prevHubEpoch = hubEpoch;
    untrack(() => batch(() => {
      pick.set('latest'); show.set('both'); conf.set(minConfidence);
      filter.set('all'); order.set('order'); selected.set(null); showAll.set(false);
      if (samplesRef) { samplesRef.data = undefined; samplesRef.error = undefined; samplesRef.stale = undefined; }
    }));
  });
  const samples = new Resource(async (s) => {
    const id = rid.get(), n = done.get(), ep = epoch.get();
    return n > 0 ? { runId: id, page: await hub.api.runSamples(id, ep, s) } : null;
  });
  samplesRef = samples;
  const current = computed(() => (samples.data?.runId === rid.get() ? samples.data.page : null));

  effect(() => { const n = done.get(), p = pick.peek(); if (p !== 'latest' && Number(p) > n) pick.set('latest'); });

  const options = computed(() => {
    const n = props.epochsDone;
    return [
      { value: 'latest', label: `Latest (epoch ${Math.max(1, n)})` },
      ...Array.from({ length: n }, (_, i) => n - i).filter((e) => e === 1 || e % 5 === 0).map((e) => ({ value: String(e), label: `Epoch ${e}` })),
    ];
  });
  const reviewed = computed(() => (current.get()?.samples ?? []).map((s) => reviewSample(s, conf.get())));
  const filtered = computed(() => selectSamples(reviewed.get(), filter.get(), order.get()));
  const shown = computed(() => showAll.get() ? filtered.get() : filtered.get().slice(0, FIRST.get()));
  const filters = computed(() => {
    const all = reviewed.get();
    const opt = (value: SampleFilter, label: string) => ({
      value, label, meta: String(value === 'all' ? all.length : all.filter((s) => s[value] > 0).length),
    });
    return [opt('all', 'All'), opt('fp', 'FP'), opt('fn', 'FN'), opt('tp', 'TP')];
  });
  const open = computed(() => {
    const id = selected.get();
    if (id === null) return null;
    const i = filtered.get().findIndex((s) => s.image_id === id);
    return i < 0 ? null : i;
  });
  effect(() => { if (open.get() === null && selected.get() !== null) selected.set(null); });
  const preds = (s: ReviewedSample) => show.get() === 'truth' ? [] : s.pred;
  const truth = (s: ReviewedSample) => show.get() === 'pred' ? [] : s.truth;
  const describe = (s: ReviewedSample) =>
    `${s.tp} matched · ${s.fp} false positives · ${s.fn} missed · confidence ≥ ${conf.get().toFixed(2)}${s.meanIou === null ? '' : ' · mean IoU ' + s.meanIou.toFixed(2)}`;
  const confSlider = () => <div class="conf"><Slider label="Min confidence" bind:value={conf} min={minConfidence} max={0.95} step={0.05} inline /></div>;

  return (
    <>
      <Panel title={props.title ?? `${scoresTitle(null)} samples`} meta={current.get() && !phone.current && !wide.current ? `epoch ${current.get()!.epoch}` : undefined} id="samples" actions={() => <>{props.epochsDone > 0 ? <div class="ctl">{!phone.current ? <Segmented size="sm" label="Show boxes" bind:value={show} options={SHOW_OPTIONS} /> : null}<Select size="sm" label="Epoch" bind:value={pick} options={options.get()} />{wide.current ? confSlider() : null}</div> : null}</>}>
        {props.epochsDone > 0 ? (
          <div class="bar-c">
            <div class="bar">
              <div class="legend" aria-hidden="true"><span><i class="solid" />prediction</span><span><i class="dashed" /><span class="long">ground truth</span><span class="short">truth</span></span><span>IoU ≥ 0.50</span></div>
              {!wide.current ? confSlider() : null}
            </div>
          </div>
        ) : null}
        {props.unavailable ? <p class="none">Samples show once the run's metrics load.</p>
          : props.epochsDone === 0 && !props.pending ? <p class="none">{props.ended ? 'No samples: it ended before its first validation.' : 'Samples appear after the first validation pass.'}</p>
            : samples.error && !current.get() && props.datasetGone ? <p class="none">The dataset was removed, so its sample images are gone.</p>
              : samples.error && !current.get() ? <ErrorState error={samples.error} retry={() => samples.refresh()} compact />
                : !current.get() || props.pending ? <div class="grid" ref={gridEl}><Index each={Array.from({ length: FIRST.get() })}>{() => <Skeleton h="auto" class="cell-sk" r="var(--radius-md)" />}</Index></div> : (
                  <>
                    {reviewed.get().length ? (
                      <div class="triage">
                        <div class="filters">
                          <Segmented<SampleFilter> size="sm" label="Filter samples" bind:value={filter} options={filters.get()} describedby="sample-matches" wrap />
                          <Select<SampleSort> size="sm" label="Sort samples" bind:value={order} options={phone.current ? compactOrders : sampleOrders} />
                          {phone.current ? <Select size="sm" label="Show boxes" bind:value={show} options={SHOW_OPTIONS} /> : null}
                        </div>
                        <p class="hint" id="sample-matches">FP = false positives · FN = missed objects · TP = matches</p>
                      </div>
                    ) : null}
                    {!filtered.get().length ? <div class="empty-samples" role="status">{reviewed.get().length ? <><span>No samples match at this confidence.</span><Button size="sm" onclick={() => filter.set('all')}>Show all</Button></> : <span>No sample images were saved for this epoch.</span>}</div> : null}
                    <div class="grid" ref={gridEl}>
                      <For each={shown.get()} key={(s) => s.image_id}>{(s) => (
                        <button class="cell" onclick={() => selected.set(s().image_id)} aria-label={`${props.datasetGone ? 'The dataset was removed ' : ''}Open sample ${s().image_id}. ${describe(s())}`}>
                          <span class="sample-image" style:aspect-ratio={`${s().width} / ${s().height}`}>{props.datasetGone ? <span class="gone"><ImageOff size={16} strokeWidth={1.75} aria-hidden="true" />The dataset was removed</span> : <DatasetImage datasetId={s().dataset_id} imageId={s().image_id} width={s().width} height={s().height} thumb={384} boxes={preds(s())} truth={truth(s())} classes={props.classes} compact />}</span>
                          <span class="count num" aria-hidden="true"><span class:matched={s().tp > 0}>{s().tp} TP</span>{s().fp ? <span class="false">{s().fp} FP</span> : null}{s().fn ? <span class="missed">{s().fn} FN</span> : null}</span>
                        </button>
                      )}</For>
                    </div>
                    {filtered.get().length > FIRST.get() ? <button type="button" class="more" aria-expanded={showAll.get()} onclick={() => showAll.set(!showAll.peek())}>{showAll.get() ? 'Show fewer' : `Show all ${filtered.get().length} samples`}</button> : null}
                  </>
                )}
      </Panel>
      <SampleInspector samples={filtered.get()} index={open.get()} onindex={(i) => selected.set(i === null ? null : filtered.get()[i]?.image_id ?? null)} epoch={current.get()?.epoch} classes={props.classes} preds={preds} truth={truth} describe={describe} datasetGone={props.datasetGone} />
    </>
  );
}

css`
  .ctl { display: flex; gap: var(--space-2); align-items: center; }
  .bar-c { container-type: inline-size; margin-bottom: var(--space-3); }
  .bar { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2) var(--space-4); min-height: var(--control-sm); }
  .legend .short { display: none; }
  @container (max-width: 640px) { .legend .long { display: none; } .legend .short { display: inline; } }
  @container (max-width: 560px) { .bar { flex-direction: column; align-items: stretch; } .bar .conf { flex: none; width: 100%; min-width: 0; } }
  .legend { display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-4); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .legend > span { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .legend i { width: 14px; height: 10px; border-radius: 1px; }
  .solid { border: 2px solid; border-image: linear-gradient(90deg, var(--class-0), var(--class-1), var(--class-2)) 1; }
  .dashed { border: 1px dashed var(--text-secondary); }
  .conf { flex: 0 1 260px; min-width: 220px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(152px, 1fr)); gap: var(--space-2); }
  .more { align-self: flex-start; margin-top: var(--space-3); height: 28px; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .more:hover { color: var(--text-primary); }
  @media (pointer: coarse) { .more { height: 44px; } }
  .grid :global(.cell-sk) { aspect-ratio: 4 / 3; }
  .sample-image { position: relative; display: block; width: 100%; overflow: hidden; }
  .cell { position: relative; display: flex; flex-direction: column; justify-content: space-between; min-width: 0; border-radius: var(--radius-md); overflow: hidden; box-shadow: 0 0 0 1px var(--line-subtle); transition: box-shadow var(--dur-fast) var(--ease-standard); }
  .cell:hover { box-shadow: 0 0 0 1px var(--line-strong); }
  .cell:focus-visible { outline-offset: 2px; }
  .triage { display: grid; gap: var(--space-2); margin-bottom: var(--space-3); }
  .filters, .empty-samples { display: flex; gap: var(--space-2); flex-wrap: wrap; align-items: center; }
  .filters { justify-content: space-between; }
  .hint, .empty-samples { color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .empty-samples { padding: var(--space-3) 0; }
  .count { display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: var(--space-2); width: 100%; padding: var(--space-1); background: var(--bg-panel); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); }
  .count .matched { color: var(--success-text); }
  .count .false { color: var(--danger-text); }
  .count .missed { color: var(--warning-text); }
  .count > span { white-space: nowrap; }
  .none, .gone, .pos { color: var(--text-tertiary); }
  .gone { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--space-1); width: 100%; height: 100%; padding: var(--space-2); font-size: var(--type-sm-size); text-align: center; background: var(--bg-inset); }
  .big { margin-inline: auto; border-radius: var(--radius-md); overflow: hidden; }
  .pos { margin-right: auto; align-self: center; font-size: var(--type-sm-size); }
  @media (max-width: 767px) {
    .grid, .filters { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .filters :global(.seg) { grid-column: 1 / -1; width: 100%; }
    .filters :global(.seg button) { flex: 1; padding-inline: var(--space-1); }
  }
`;
