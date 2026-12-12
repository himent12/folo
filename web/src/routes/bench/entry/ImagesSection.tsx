/** Per-Image Error-Analysis Explorer: error filters, diagnostic sorts, layer toggles, CSV/JSON export, box inspector, and MatchView canvas. */
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Download from '$icons/download';
import Eye from '$icons/eye';
import EyeOff from '$icons/eye-off';
import FileJson from '$icons/file-json';
import { computed, css, effect, For, MediaQuery, onWindow, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Bench, BenchAccuracy, BenchDetection, BenchEntry, BenchEntryImage, Box } from '$lib/api/types';
import { containFit, edgeRoom, insetFit, placeBox } from '$lib/bench/frame';
import { matchImage } from '$lib/bench/match';
import { media } from '$lib/design/tokens';
import { placeChips } from '$lib/detect/chips';
import { cancelOnRemove } from '$lib/detect/DetectionView';
import { conf, num } from '$lib/format';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import { dominantAspect } from '$lib/ui/TileGrid';
import { tooltip } from '$lib/ui/tooltip';
import { bestF1Conf, imagesShownText, imagesText } from '../words';
import {
  exportBenchErrorsCsv, exportBenchErrorsJson, filterAndSortImages, hasBenchErrorRows, summarizeGalleryErrors,
  type ErrorFilter, type ErrorSort, type ImageDiagnostics, type Outcome,
} from './errorExport';

/** Images per gallery page. */
export const GALLERY_PAGE = 24;

export interface MatchViewProps {
  src: string | null;
  width: number;
  height: number;
  truth: readonly Box[];
  detections: readonly BenchDetection[];
  classes: readonly string[];
  full?: boolean;
  active?: string | null;
  showTruth?: boolean;
  showPred?: boolean;
  showErrors?: boolean;
  alt?: string;
}

interface Mark { key: string; box: Box; outcome: Outcome; visual: Outcome | 'plain-pred' | 'plain-truth'; score: number | undefined; }

/** Image canvas rendering matched TP/FP/FN or plain GT/Pred boxes with edge-safe thumbnail insets and full-view chips. */
export function MatchView(props: MatchViewProps) {
  const full = () => props.full ?? false, active = () => props.active ?? null;
  const showTruth = () => props.showTruth ?? true, showPred = () => props.showPred ?? true, showErrors = () => props.showErrors ?? true;
  const cw = signal(0), ch = signal(0), loaded = signal(false);
  effect(() => { void props.src; loaded.set(false); });

  const m = computed(() => matchImage(props.truth, props.detections));
  const marks = computed<Mark[]>(() => {
    const mm = m.get(), err = showErrors(), predOn = showPred(), out: Mark[] = [];
    if (predOn) for (const d of mm.detections) { const outcome: Outcome = d.truth === null ? 'wrong' : 'right'; out.push({ key: `d${d.index}`, box: d.det as Box, outcome, visual: err ? outcome : 'plain-pred', score: d.det.score }); }
    if (showTruth()) props.truth.forEach((t, i) => {
      if (mm.found[i] === null) out.push({ key: `t${i}`, box: t, outcome: 'missed', visual: err ? 'missed' : 'plain-truth', score: undefined });
      else if (!predOn || !err) out.push({ key: `t${i}`, box: t, outcome: 'right', visual: 'plain-truth', score: undefined });
    });
    return out;
  });

  const on = (b: Box) => b.x2 > 0 && b.y2 > 0 && b.x1 < props.width && b.y1 < props.height;
  const plain = computed(() => containFit(cw.get(), ch.get(), props.width, props.height));
  const room = computed(() => {
    const f = plain.get();
    if (!f || full()) return 0;
    const r = edgeRoom(f, cw.get(), ch.get(), marks.get().flatMap((k) => (on(k.box) ? [{ ...k.box, reach: k.visual === 'wrong' ? 5.5 : 2.5 }] : [])));
    return 4 * r < Math.min(cw.get(), ch.get()) ? r : 0;
  });
  const geo = computed(() => insetFit(cw.get(), ch.get(), props.width, props.height, room.get()));
  const name = (c: number) => props.classes[c] ?? `class ${c}`;
  const chipText = (k: Mark) => k.visual === 'missed' ? `missed ${name(k.box.class)}` : k.visual === 'plain-truth' ? `GT ${name(k.box.class)}` : `${name(k.box.class)}${k.score !== undefined && k.score < 1 ? ` ${k.score.toFixed(2)}` : ''}`;
  const order = computed(() => marks.get().map((k, i) => ({ k, i })).sort((a, b) => Number(a.k.outcome === 'right') - Number(b.k.outcome === 'right')));
  const chips = computed(() => {
    const g = geo.get();
    if (!g || !full()) return [];
    const w = cw.get(), h = ch.get(), small = w < 480, ord = order.get();
    const placed = placeChips(
      ord.map(({ k }) => ({ x: g.ox + k.box.x1 * g.s, y: g.oy + k.box.y1 * g.s, w: Math.ceil(chipText(k).length * (small ? 5.8 : 6.4) + (small ? 10 : 12)) + (k.visual === 'wrong' ? 12 : 0), bw: (k.box.x2 - k.box.x1) * g.s, bh: (k.box.y2 - k.box.y1) * g.s })),
      { minX: Math.max(0, g.ox) + 4, maxX: Math.min(w, g.ox + props.width * g.s) - 4, minY: Math.max(0, g.oy) + 2, maxY: Math.min(h, g.oy + props.height * g.s) - 2 },
      small ? 14 : 16, { small },
    );
    const out: (ReturnType<typeof placeChips>[number] | undefined)[] = [];
    ord.forEach(({ i }, n) => (out[i] = placed[n]));
    return out;
  });

  return (
    <div class="mv" class:full={full()} class:small={cw.get() > 0 && cw.get() < 480} bind:clientWidth={cw} bind:clientHeight={ch}>
      {props.src ? (
        <img ref={cancelOnRemove} src={props.src} alt={props.alt ?? ''} class:loaded={loaded.get()} style:inset={`${room.get()}px`} style:width={`calc(100% - ${2 * room.get()}px)`} style:height={`calc(100% - ${2 * room.get()}px)`} draggable="false" onload={() => loaded.set(true)} />
      ) : null}
      {geo.get() ? (
        <div class="layer" aria-hidden="true">
          <For each={marks.get()} key={(k) => k.key}>
            {(k, n) => {
              const at = computed(() => {
                const r = placeBox(room.get() > 0 && !on(k().box) ? plain.get()! : geo.get()!, k().box);
                const w = Math.max(1, r.width), h = Math.max(1, r.height), c = full() ? 0 : 0.5;
                return { left: r.left - (w - r.width) * c, top: r.top - (h - r.height) * c, width: w, height: h };
              });
              const chip = () => chips.get()[n()];
              return (
                <div class={`box ${k().visual}`} class:on={active() === k().key} class:dim={active() !== null && active() !== k().key} style:left={`${at.get().left}px`} style:top={`${at.get().top}px`} style:width={`${at.get().width}px`} style:height={`${at.get().height}px`}>
                  {k().visual === 'wrong' ? <span class="x" /> : null}
                  {full() && chip() && (!chip()!.hidden || active() === k().key) ? (
                    <span class="chip" style:left={`${chip()!.dx - 2 + (k().visual === 'wrong' ? 12 : 0)}px`} style:top={`${chip()!.dy - 2}px`}>
                      {k().visual === 'missed' ? `missed ${name(k().box.class)}` : k().visual === 'plain-truth' ? `GT ${name(k().box.class)}` : (
                        <>{name(k().box.class)}{k().score !== undefined && k().score! < 1 ? <span class="sc">{k().score!.toFixed(2)}</span> : null}</>
                      )}
                    </span>
                  ) : null}
                </div>
              );
            }}
          </For>
        </div>
      ) : null}
    </div>
  );
}

export interface ImagesSectionProps { bench: Bench; entry: BenchEntry; accuracy: BenchAccuracy; }

const SORT_OPTIONS: { value: ErrorSort; label: string }[] = [
  { value: 'worst', label: 'Highest errors' }, { value: 'fn', label: 'Most missed (FN)' }, { value: 'fp', label: 'Most false pos (FP)' },
  { value: 'lowest-iou', label: 'Lowest IoU' }, { value: 'lowest-score', label: 'Lowest score' }, { value: 'order', label: 'Benchmark order' },
];
const SORT_SENTENCE: Record<ErrorSort, string> = {
  worst: 'The most missed and wrong first.', fn: 'Images with the most missed ground truth (FN) first.',
  fp: 'Images with the most false positives (FP) first.', 'lowest-iou': 'Images with the lowest matched IoU first.',
  'lowest-score': 'Images with the lowest confidence detections first.', order: 'In the benchmark’s order.',
};
const EXPORTS = [
  { kind: 'csv', icon: Download, label: 'CSV', run: exportBenchErrorsCsv },
  { kind: 'json', icon: FileJson, label: 'JSON', run: exportBenchErrorsJson },
] as const;

export default function ImagesSection(props: ImagesSectionProps) {
  const phone = new MediaQuery(media.phone, false);
  const errorFilter = signal<ErrorFilter>('all'), errorSort = signal<ErrorSort>('worst');
  const showTruth = signal(true), showPred = signal(true), showErrors = signal(true);
  const layerDefs: readonly { label: string; sig: Signal<boolean> }[] = [{ label: 'GT', sig: showTruth }, { label: 'Pred', sig: showPred }, { label: 'Errors', sig: showErrors }];

  const images = signal<BenchEntryImage[]>([]), total = signal<number | null>(null), takenAt = signal<number | null>(null);
  const loading = signal(false), error = signal<unknown>(undefined), urls = signal<Record<string, string>>({});
  let seq = 0;
  const serverSort = computed<'worst' | 'order'>(() => (errorSort.get() === 'order' ? 'order' : 'worst'));

  async function load(reset: boolean) {
    const my = ++seq;
    loading.set(true); error.set(undefined);
    try {
      const page = await hub.api.benchEntryImages(props.bench.id, props.entry.id, { sort: serverSort.peek(), offset: reset ? 0 : images.peek().length, limit: GALLERY_PAGE });
      if (my !== seq) return;
      images.set(reset ? page.images : [...images.peek(), ...page.images]);
      total.set(page.total);
      takenAt.set(page.conf ?? props.accuracy.best_conf);
      for (const { image: { id } } of page.images) {
        if (urls.peek()[id]) continue;
        hub.api.benchImageUrl(props.bench.id, id, { thumb: 384 }).then((u) => urls.set((all) => ({ ...all, [id]: u })), () => {});
      }
    } catch (e) {
      if (my === seq) error.set(e);
    } finally {
      if (my === seq) loading.set(false);
    }
  }

  const benchId = computed(() => props.bench.id), entryId = computed(() => props.entry.id);
  effect(() => {
    void serverSort.get(); void benchId.get(); void entryId.get();
    if (hub.mode === 'connecting') return;
    void hub.epoch;
    images.set([]); total.set(null); takenAt.set(null);
    untrack(() => void load(true));
  });

  const summary = computed(() => summarizeGalleryErrors(images.get()));
  const visible = computed(() => filterAndSortImages(images.get(), errorFilter.get(), errorSort.get(), props.bench.classes));
  const hasExportErrors = computed(() => hasBenchErrorRows(visible.get(), errorFilter.get()));
  const exportInput = () => ({ bench: props.bench, entry: props.entry, analyzed: visible.peek(), filter: errorFilter.peek(), sort: errorSort.peek(), conf: takenAt.peek(), loadedImages: images.peek().length, totalImages: total.peek() });
  const filterOptions = computed(() => {
    const s = summary.get(), c = phone.current, meta = (n: number) => (s.total ? num(n) : undefined);
    return [
      { value: 'all' as const, label: 'All', meta: meta(s.total) },
      { value: 'fn' as const, label: c ? 'FN' : 'Missed (FN)', meta: meta(s.withFn) },
      { value: 'fp' as const, label: c ? 'FP' : 'False pos (FP)', meta: meta(s.withFp) },
      { value: 'errors' as const, label: c ? 'Errors' : 'Any error', meta: meta(s.withErrors) },
    ];
  });
  const ratio = computed(() => (images.get().length ? dominantAspect(images.get().map((im) => im.image)) : 4 / 3));

  const openId = signal<string | null>(null), fullUrl = signal<string | null>(null), active = signal<string | null>(null);
  const openIdx = computed(() => (openId.get() === null ? -1 : visible.get().findIndex((v) => v.item.image.id === openId.get())));
  const shownEntry = computed(() => (openIdx.get() >= 0 ? visible.get()[openIdx.get()]! : null));
  const shown = computed(() => shownEntry.get()?.item ?? null);

  effect(() => {
    const im = shown.get();
    fullUrl.set(null); active.set(null);
    if (!im) return;
    let gone = false;
    hub.api.benchImageUrl(benchId.get(), im.image.id).then((u) => !gone && fullUrl.set(u), () => {});
    return () => (gone = true);
  });

  async function step(d: number) {
    const currentId = openId.peek();
    if (currentId === null || loading.peek()) return;
    const list = visible.peek(), at = list.findIndex((v) => v.item.image.id === currentId), next = at + d;
    if (at < 0 || next < 0) return;
    if (next >= list.length) {
      const t = total.peek();
      if (t !== null && images.peek().length >= t) return;
      await load(false);
      if (openId.peek() !== currentId) return;
      const updated = visible.peek(), idxNow = updated.findIndex((v) => v.item.image.id === currentId);
      if (idxNow >= 0 && updated[idxNow + d]) openId.set(updated[idxNow + d]!.item.image.id);
      return;
    }
    if (list[next]) openId.set(list[next]!.item.image.id);
  }

  onWindow('keydown', (e: KeyboardEvent) => {
    if (openId.peek() === null || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    if (document.querySelectorAll('dialog[open]').length > 1 || (e.target as HTMLElement | null)?.closest('input, select, textarea')) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') (e.preventDefault(), void step(e.key === 'ArrowRight' ? 1 : -1));
  });

  const shownText = () => {
    if (!props.entry.scored) return 'Every box it gave, on the unchanged images.';
    const at = takenAt.get();
    if (at === null) return 'Its detections on the unchanged images.';
    return imagesShownText(at, bestF1Conf(props.accuracy), images.get().length >= (total.get() ?? Infinity) && images.get().every((im) => !im.detections.length));
  };
  const name = (c: number) => props.bench.classes[c] ?? `class ${c}`;

  const layerToggles = () => (
    <div class="layers" role="group" aria-label="Canvas box layers">
      <For each={layerDefs} key={(l) => l.label}>
        {(l) => <Button size="sm" variant={l().sig.get() ? 'secondary' : 'ghost'} icon={l().sig.get() ? Eye : EyeOff} aria-pressed={l().sig.get()} onclick={() => l().sig.set((v) => !v)}>{l().label}</Button>}
      </For>
    </div>
  );
  const legend = () => (
    <>
      {showErrors.get() ? (
        <>
          <span class="lg"><i class="k right" aria-hidden="true" />TP (Right)</span>
          <span class="lg"><i class="k wrong" aria-hidden="true"><b /></i>FP (Wrong)</span>
          <span class="lg"><i class="k missed" aria-hidden="true" />FN (Missed GT)</span>
        </>
      ) : (
        <>
          <span class="lg"><i class="k plain-pred" aria-hidden="true" />Predicted</span>
          <span class="lg"><i class="k plain-truth" aria-hidden="true" />Ground truth</span>
        </>
      )}
    </>
  );
  const tally = (d: () => ImageDiagnostics, showIou = false) => (
    <>
      {showErrors.get() ? (
        <>
          <span class="err-pill tp">TP {d().tp}</span>{' '}
          {d().fp ? <span class="err-pill fp">FP {d().fp}</span> : null}{' '}
          {d().fn ? <span class="err-pill fn">FN {d().fn}</span> : null}{' '}
          {!d().fp && !d().fn ? <span class="ok">{d().truthCount ? 'Clean' : 'Empty'}</span> : null}
          {showIou && d().meanIou !== null ? <span class="t-item faint">mIoU {num(d().meanIou, 2)}</span> : null}
        </>
      ) : <span class="t-item faint">{d().truthCount} GT · {d().tp + d().fp} pred</span>}
    </>
  );

  const isFiltered = computed(() => errorFilter.get() !== 'all');
  const posText = computed(() => {
    const i = openIdx.get();
    return i < 0 ? '' : isFiltered.get() ? `${num(i + 1)} of ${num(visible.get().length)} matching` : `${num(i + 1)} of ${num(total.get() ?? visible.get().length)}`;
  });
  const canStepNext = computed(() => {
    const i = openIdx.get();
    return i >= 0 && (i + 1 < visible.get().length || (total.get() !== null && images.get().length < total.get()!));
  });

  return (
    <>
      <Panel title="Images" meta={total.get() !== null ? imagesText(total.get()!) : undefined} id="images" actions={() => <Select size="sm" label="Sort evaluated images" bind:value={errorSort} options={SORT_OPTIONS} />}>
        <div class="head">
          <p class="what">{shownText()} {SORT_SENTENCE[errorSort.get()]}</p>
          <div class="explorer-bar">
            <Segmented size="sm" label="Filter images by error" bind:value={errorFilter} options={filterOptions.get()} />
            <div class="explorer-right">
              {layerToggles()}
              <div class="export-acts" role="group" aria-label="Export loaded errors">
                <span class="scope">
                  <strong>Export loaded errors</strong>
                  <span class="num" aria-live="polite">
                    {total.get() == null ? `${num(images.get().length)} loaded` : `${num(images.get().length)} of ${num(total.get()!)} loaded`}
                    {isFiltered.get() ? ` · ${num(visible.get().length)} matching` : ''}
                  </span>
                </span>
                <For each={EXPORTS} key={(x) => x.kind}>
                  {(x) => (
                    <span use:tooltip={!hasExportErrors.get() ? 'No failure cases in the current filter' : undefined}>
                      <Button size="sm" variant="secondary" icon={phone.current ? undefined : x().icon} disabled={!hasExportErrors.get()} data-bench-error-export={x().kind} aria-label={`Export loaded errors as ${x().label}`} onclick={() => x().run(exportInput())}>{x().label}</Button>
                    </span>
                  )}
                </For>
              </div>
            </div>
          </div>
          <p class="legend">{legend()}</p>
        </div>
        {error.get() && !images.get().length ? (
          <ErrorState error={error.get()} compact title="Could not load its images" retry={() => load(true)} />
        ) : (
          <>
            {!loading.get() && images.get().length > 0 && visible.get().length === 0 ? (
              <div class="filter-empty" role="status">
                <p>No loaded images match this error filter ({num(images.get().length)} inspected).</p>
                <div class="filter-empty-actions">
                  <Button size="sm" variant="secondary" onclick={() => errorFilter.set('all')}>Show all</Button>
                  {total.get() !== null && images.get().length < total.get()! ? <Button size="sm" variant="primary" loading={loading.get()} onclick={() => load(false)}>Load {Math.min(GALLERY_PAGE, total.get()! - images.get().length)} more</Button> : null}
                </div>
              </div>
            ) : (
              <ul class="grid" aria-label={`Images of ${props.entry.name}, ${SORT_OPTIONS.find((o) => o.value === errorSort.get())?.label.toLowerCase() ?? 'worst first'}`}>
                <For each={visible.get()} key={(entry) => entry.item.image.id}>
                  {(entry) => {
                    const im = () => entry().item, d = () => entry().diag;
                    return (
                      <li>
                        <button type="button" class="tile" onclick={() => openId.set(im().image.id)}>
                          <span class="sr-only image-description">{`${im().image.file}: ${d().tp} of ${d().truthCount} found, ${d().fn} missed, ${d().fp} wrong. Open`}</span>
                          <span class="img" style:aspect-ratio={ratio.get()}>
                            <MatchView src={urls.get()[im().image.id] ?? null} width={im().image.width} height={im().image.height} truth={im().image.boxes} detections={im().detections} classes={props.bench.classes} showTruth={showTruth.get()} showPred={showPred.get()} showErrors={showErrors.get()} alt="" />
                          </span>
                          <span class="cap num">{tally(d)}</span>
                        </button>
                      </li>
                    );
                  }}
                </For>
                {loading.get() ? (
                  <For each={Array.from({ length: images.get().length ? 4 : 8 }, (_, k) => k)} key={(k) => k}>
                    {() => <li aria-hidden="true"><span class="tile sk"><span class="img" style:aspect-ratio={ratio.get()}><Skeleton h="100%" r="0" image /></span><span class="cap"><Skeleton w="60%" h="12px" /></span></span></li>}
                  </For>
                ) : null}
              </ul>
            )}
            {total.get() !== null ? (
              <div class="foot">
                <span class="count num" role="status" aria-live="polite">
                  {isFiltered.get() ? `${num(visible.get().length)} matching of ${num(images.get().length)} loaded (${num(total.get()!)} total)` : `${num(images.get().length)} of ${num(total.get()!)}`}
                </span>
                {images.get().length < total.get()! ? <Button size="sm" loading={loading.get() && images.get().length > 0} onclick={() => load(false)}>Show {Math.min(GALLERY_PAGE, total.get()! - images.get().length)} more</Button> : null}
              </div>
            ) : null}
          </>
        )}
      </Panel>

      <Dialog
        open={shown.get() !== null} onclose={() => openId.set(null)} title={shown.get()?.image.file ?? 'Image'} size="lg" class="viewer"
        footer={() => (
          <>
            <span class="v-pos num" aria-live="polite">{posText.get()}</span>
            <Button icon={ChevronLeft} disabled={openIdx.get() <= 0} onclick={() => step(-1)}>Previous</Button>
            <Button iconRight={ChevronRight} loading={loading.get()} disabled={!canStepNext.get()} onclick={() => step(1)}>Next</Button>
          </>
        )}
      >
        {shownEntry.get() ? (
          <div class="v-body">
            <div class="v-img" style={{ 'aspect-ratio': `${shown.get()!.image.width} / ${shown.get()!.image.height}`, '--ar': shown.get()!.image.width / shown.get()!.image.height }}>
              <MatchView src={fullUrl.get()} width={shown.get()!.image.width} height={shown.get()!.image.height} truth={shown.get()!.image.boxes} detections={shown.get()!.detections} classes={props.bench.classes} showTruth={showTruth.get()} showPred={showPred.get()} showErrors={showErrors.get()} full active={active.get()} alt={shown.get()!.image.file} />
            </div>
            <div class="v-side">
              <p class="v-tally num">{tally(() => shownEntry.get()!.diag, true)}</p>
              {layerToggles()}
              <p class="legend">{legend()}</p>
              <ul class="v-list" aria-label={`Boxes of ${shown.get()!.image.file}`}>
                <For each={shownEntry.get()!.diag.boxes} key={(r) => r.key} fallback={<li class="v-none">No true box and no detection.</li>}>
                  {(r) => {
                    const isPredRow = () => r().key.startsWith('d'), canHighlight = () => (isPredRow() ? showPred.get() : showTruth.get());
                    const swatchClass = () => (showErrors.get() ? r().outcome : isPredRow() ? 'plain-pred' : 'plain-truth');
                    return (
                      <li tabindex={0} class:on={active.get() === r().key} onpointerenter={() => canHighlight() && active.set(r().key)} onpointerleave={() => active.set(null)} onfocus={() => canHighlight() && active.set(r().key)} onblur={() => active.set(null)}>
                        <i class={`k ${swatchClass()}`} aria-hidden="true">{showErrors.get() && r().outcome === 'wrong' ? <b /> : null}</i>
                        <div class="v-info">
                          <span class="v-cls">{name(r().cls)}</span>
                          <span class="v-what" class:mismatch={showErrors.get() && r().cause === 'class-mismatch'}>{showErrors.get() ? r().detail : isPredRow() ? 'Predicted' : 'Ground truth'}</span>
                        </div>
                        <span class="v-sc num">{r().score !== null && props.entry.scored ? conf(r().score!) : ''}</span>
                      </li>
                    );
                  }}
                </For>
              </ul>
            </div>
          </div>
        ) : null}
      </Dialog>
    </>
  );
}

css`
  .mv { position: relative; width: 100%; height: 100%; background: var(--bg-inset); user-select: none; --ok: var(--success-solid); --bad: var(--danger-solid); --miss: var(--warning-solid); }
  .mv > img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; opacity: 0; transition: opacity var(--dur-base) var(--ease-standard); }
  .mv > img.loaded { opacity: 1; }
  .mv .layer { position: absolute; inset: 0; pointer-events: none; }
  .mv .box { position: absolute; box-sizing: content-box; margin: -1px; border: 1px solid var(--c); box-shadow: 0 0 0 1px var(--class-halo); }
  .mv .box.right { --c: var(--ok); }
  .mv .box.wrong { --c: var(--bad); }
  .mv .box.missed, .mv .box.plain-truth { --c: var(--miss); border-style: dashed; box-shadow: none; filter: drop-shadow(0 0 0.75px var(--class-halo)) drop-shadow(0 0 0.75px var(--class-halo)); }
  .mv .box.plain-truth { --c: var(--info-solid); }
  .mv .box.plain-pred { --c: var(--accent-solid); }
  .mv .x { position: absolute; left: -4px; top: -4px; width: 8px; height: 8px; border-radius: 2px; background: linear-gradient(45deg, transparent 42%, var(--class-halo) 42% 58%, transparent 58%), linear-gradient(-45deg, transparent 42%, var(--class-halo) 42% 58%, transparent 58%), var(--bad); box-shadow: 0 0 0 1px var(--class-halo); }
  .mv.full .box { margin: -2px; border-width: 2px; box-shadow: 0 0 0 1.5px var(--class-halo), inset 0 0 0 1px var(--class-halo); }
  .mv.full .box.missed, .mv.full .box.plain-truth { box-shadow: none; }
  .mv.full .x { left: -8px; top: -8px; width: 14px; height: 14px; }
  .mv .chip { position: absolute; z-index: 1; display: inline-flex; align-items: center; gap: 4px; height: 16px; padding: 0 4px; border-radius: 3px; background: var(--c); color: var(--class-chip-text); font-size: var(--type-xs-size); /* small: image chip */ line-height: 1; font-weight: var(--weight-medium); white-space: nowrap; box-shadow: 0 0 0 1px var(--class-halo); }
  .mv.small .chip { height: 14px; font-size: var(--type-micro-size); /* small: image chip (views under 480 px) */ }
  .mv .sc { font-variant-numeric: tabular-nums; opacity: 0.85; }
  .mv .box.on { z-index: 3; }
  .mv.full .box.on { margin: -3px; /* grid-ok: equals the stroke width */ border-width: 3px; }
  .mv .box.dim { opacity: 0.35; }
  .head { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-2); margin-bottom: var(--space-3); }
  .what { min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .explorer-bar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-2) var(--space-3); min-width: 0; max-width: 100%; }
  .explorer-bar :global(.seg button) { flex-shrink: 0; }
  .export-acts .scope { display: grid; gap: 2px; font-size: var(--type-sm-size); color: var(--text-secondary); margin-right: var(--space-1); }
  .export-acts strong { font-weight: var(--weight-medium); color: var(--text-primary); }
  .explorer-right, .layers, .export-acts { display: inline-flex; align-items: center; flex-wrap: wrap; gap: var(--space-1); }
  .explorer-right { gap: var(--space-2) var(--space-4); }
  .legend { display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-4); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .lg, .t-item { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .err-pill { display: inline-flex; align-items: center; padding: 0 6px; border-radius: var(--radius-xs); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); white-space: nowrap; }
  .err-pill.tp { background: color-mix(in srgb, var(--success-solid) 14%, transparent); color: var(--success-text); }
  .err-pill.fp { background: color-mix(in srgb, var(--danger-solid) 14%, transparent); color: var(--danger-text); }
  .err-pill.fn { background: color-mix(in srgb, var(--warning-solid) 16%, transparent); color: var(--warning-text); }
  .k { position: relative; flex-shrink: 0; width: 14px; height: 10px; border: 2px solid var(--c); border-radius: 1px; }
  .k.right { --c: var(--success-solid); }
  .k.wrong { --c: var(--danger-solid); }
  .k.missed { --c: var(--warning-solid); border-style: dashed; }
  .k.plain-pred { --c: var(--accent-solid); }
  .k.plain-truth { --c: var(--info-solid); border-style: dashed; }
  .k b { position: absolute; left: -4px; top: -4px; width: 8px; height: 8px; border-radius: 2px; background: linear-gradient(45deg, transparent 40%, var(--bg-panel) 40% 60%, transparent 60%), linear-gradient(-45deg, transparent 40%, var(--bg-panel) 40% 60%, transparent 60%), var(--danger-solid); }
  .filter-empty { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--space-3); padding: var(--space-8) var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); color: var(--text-secondary); font-size: var(--type-sm-size); text-align: center; }
  .filter-empty-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: var(--space-2); }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: var(--space-3); }
  .tile { display: grid; gap: var(--space-2); width: 100%; text-align: left; border-radius: var(--radius-md); }
  .img { display: block; width: 100%; border-radius: var(--radius-md); overflow: hidden; background: var(--bg-inset); }
  @media (hover: hover) { .tile:not(.sk):hover .img { box-shadow: 0 0 0 1px var(--line-strong); } }
  .cap { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-2); min-height: 20px; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .ok { color: var(--text-secondary); }
  .faint { color: var(--text-tertiary); }
  .foot { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); margin-top: var(--space-4); }
  .count { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .v-body { display: grid; grid-template-columns: minmax(0, 1fr) 296px; gap: var(--space-4); align-items: start; }
  .v-img { width: min(100%, calc(64dvh * var(--ar))); margin: 0 auto; border-radius: var(--radius-md); overflow: hidden; }
  .v-side { display: grid; gap: var(--space-3); min-width: 0; }
  .v-tally { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-2); }
  .v-list { display: grid; max-height: 44dvh; overflow-y: auto; }
  .v-list li { display: grid; grid-template-columns: 16px minmax(0, 1fr) 40px; align-items: center; gap: var(--space-2); min-height: 36px; padding: var(--space-1); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); border-radius: var(--radius-xs); }
  .v-list li.on, .v-list li:focus-visible { background: var(--bg-hover); }
  .v-info { display: grid; min-width: 0; }
  .v-cls { color: var(--text-primary); font-weight: var(--weight-medium); }
  .v-what { color: var(--text-secondary); }
  .v-what.mismatch { color: var(--warning-text); }
  .v-sc, .v-none { color: var(--text-tertiary); }
  .v-sc { text-align: right; }
  .v-pos { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (min-width: 768px) { :global(dialog.lg.viewer) { width: min(1140px, calc(100vw - 48px)); } }
  @media (max-width: 1023px) { .v-body { grid-template-columns: minmax(0, 1fr); } }
  @media (pointer: coarse) {
    .explorer-bar :global(.btn) { --h: 44px; }
  }
  @media (max-width: 767px) {
    .explorer-bar :global(.seg) { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); width: 100%; }
    .explorer-bar :global(.seg button) { height: 44px; padding: 0; flex-direction: column; gap: 0; }
    .explorer-right, .export-acts { width: 100%; }
    .export-acts { padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
    .export-acts .scope { flex: 1; min-width: 0; }
    .export-acts :global(.btn) { min-width: 44px; padding-inline: var(--space-2); }
    .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2); }
  }
`;
