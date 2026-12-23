/** Labeling job image toolbar, upload status banner, drop target, virtualized tile grid, and `LabelTile`. */
import Check from '$icons/check';
import CircleAlert from '$icons/circle-alert';
import FolderOpen from '$icons/folder-open';
import ImageOff from '$icons/image-off';
import ImagePlus from '$icons/image-plus';
import Pencil from '$icons/pencil';
import Scan from '$icons/scan';
import Upload from '$icons/upload';
import { computed, createRoot, css, effect, getOwner, Key, MediaQuery, onCleanup, signal, untrack, type Signal } from 'fw';
import type { Box, LabelImage, Split } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import DatasetImage from '$lib/detect/DatasetImage';
import { count, num } from '$lib/format';
import { TOUCH_ONLY } from '$lib/shell/shortcuts';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import { gridView } from '$lib/ui/gridView';
import { rafResize } from '$lib/ui/internal';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import TileGrid, { dominantAspect, type Density } from '$lib/ui/TileGrid';
import ToggleButton from '$lib/ui/ToggleButton';
import Viewfinder from '$lib/ui/Viewfinder';
import { DisplayMenu } from '../dataset/ToolbarControls';
import { distinctClips, extraReasons, formatTimestampMs, hasVideoProvenance, ProvenanceBadge, reasonLabel, splitHintLabel, STANDARD_REASONS } from './Provenance';
import UploadStatus, { type Uploads } from './UploadStatus';
import { isEmptyModelProposal } from './words';

export type Show = 'all' | 'pending' | 'review' | 'reviewed' | 'failed';

export const inFilter = (img: LabelImage, show: Show) =>
  show === 'all' || (show === 'pending' ? img.status === 'pending' || img.status === 'labeling'
    : show === 'review' || show === 'reviewed' ? img.status === 'labeled' && !!img.reviewed === (show === 'reviewed')
    : img.status === show);

export function emptyFilterDescription(show: Show, c: { pending: number; labeling: number; review: number; reviewed: number; failed: number }): string {
  if (show === 'all') return 'No images in this job yet.';
  if (show === 'failed') return 'No images are currently marked Failed.';
  if (show === 'review') return c.labeling > 0 ? 'No images ready to review. The agent is still labeling images.' : c.reviewed > 0 ? 'Every labeled image is reviewed.' : 'No labeled images yet: run an agent or open an image to label it.';
  if (show === 'reviewed') return 'No image is reviewed yet: open one and press Enter or Looks right when its labels look right.';
  return c.failed > 0 ? 'No images waiting to be labeled. Check Failed to retry the rest.' : 'Every image has labels.';
}

const NO_BOXES: Box[] = [];

export function LabelTile(props: { img: LabelImage; jobId: string; classes: readonly string[]; boxes: boolean; density: Density }) {
  const labeled = () => props.img.status === 'labeled', imageId = computed(() => props.img.id);
  const confirmEmpty = () => isEmptyModelProposal(props.img);
  return (
    <span class="tile" class:failed={props.img.status === 'failed'}>
      <DatasetImage jobId={props.jobId} imageId={imageId.get()} width={props.img.width} height={props.img.height} thumb={256} boxes={props.boxes && labeled() ? props.img.boxes : NO_BOXES} classes={props.classes} compact fit="contain" alt="" />
      <span class="marks">
        {props.img.status === 'labeling' ? <span class="mark live"><span class="dot" aria-hidden="true"></span>Labeling</span>
          : props.img.status === 'failed' ? <span class="mark"><CircleAlert size={12} strokeWidth={2} class="bad" aria-hidden="true" />Failed</span>
          : confirmEmpty() ? <span class="mark confirm-empty" data-confirm-empty>0 boxes · confirm empty</span>
          : labeled() && props.img.boxes.length === 0 ? <span class="mark">No objects</span> : null}{' '}
        {props.img.source === 'manual' && props.img.status !== 'labeling' ? <span class="mark"><Pencil size={12} strokeWidth={2} aria-hidden="true" />Edited</span> : null}{' '}
        {labeled() && props.img.reviewed ? <span class="mark"><Check size={12} strokeWidth={2} aria-hidden="true" />Reviewed</span> : null}
      </span>{' '}
      {props.img.provenance ? <ProvenanceBadge provenance={props.img.provenance} density={props.density} />
        : props.density !== 's' ? <span class="file"><span class="mono truncate">{props.img.file}</span></span> : null}
    </span>
  );
}

const FILTERS = [['all', 'All'], ['pending', 'To label'], ['review', 'To review'], ['reviewed', 'Reviewed'], ['failed', 'Failed']] as const;
const DENSITIES = [{ value: 's', label: 'S' }, { value: 'm', label: 'M' }, { value: 'l', label: 'L' }] as const;
const SPLIT_OPTIONS = [
  { value: '', label: 'All splits' },
  { value: 'train', label: splitHintLabel('train') },
  { value: 'val', label: splitHintLabel('val') },
  { value: 'test', label: splitHintLabel('test') },
];

export default function ImagesArea(props: {
  jobId: string; classes: readonly string[]; images: readonly LabelImage[]; show: Show; uploads: Uploads;
  filter?: {
    classId: number | null;
    clip?: string | null;
    clips?: readonly string[];
    reason?: string | null;
    split?: Split | null;
    hasProvenance?: boolean;
    customReasons?: readonly string[];
    total: number;
    shown: readonly LabelImage[];
  };
  onclass?: (value: string | null) => void;
  onclip?: (value: string | null) => void;
  onreason?: (value: string | null) => void;
  onsplit?: (value: string | null) => void;
  onclear?: () => void;
  onshow: (s: Show) => void; onopen: (id: string) => void; onbrowse: () => void; onadd: (tab: 'upload' | 'folder') => void;
}) {
  const touchOnly = new MediaQuery(TOUCH_ONLY, false), phoneQuery = new MediaQuery(media.phone, false);
  const phone = computed(() => phoneQuery.current), touch = computed(() => touchOnly.current || phone.get());
  // A side-by-side agent panel leaves less room than the viewport suggests.
  const width = signal(0);
  const measure = (node: HTMLElement) => rafResize(node, () => width.set(node.clientWidth));
  const hasProvenance = computed(() => props.filter?.hasProvenance ?? hasVideoProvenance(props.images));
  const totalImages = computed(() => props.filter?.total ?? props.images.length);
  const hasImages = computed(() => totalImages.get() > 0);
  const compact = computed(() => phone.get() || (width.get() > 0 && width.get() < 720));
  const split = computed(() => width.get() > 0 && width.get() < (hasProvenance.get() ? 560 : 425) && hasImages.get() && ((!!props.onclass && props.classes.length > 0) || hasProvenance.get()));
  const display = () => <DisplayMenu boxes={gridView.boxes} density={gridView.density} onboxes={(on) => (gridView.boxes = on)} ondensity={(d) => (gridView.density = d)} />;
  const counts = computed(() => {
    const c = { all: props.images.length, pending: 0, labeling: 0, review: 0, reviewed: 0, failed: 0 };
    for (const i of props.images) {
      if (i.status === 'labeling') { c.pending++; c.labeling++; }
      else if (i.status === 'pending') c.pending++;
      else if (i.status === 'labeled') c[i.reviewed ? 'reviewed' : 'review']++;
      else if (i.status === 'failed') c.failed++;
    }
    return c;
  });
  const shown = computed(() => props.filter?.shown ?? (props.show === 'all' ? props.images : props.images.filter((i) => inFilter(i, props.show))));
  const classId = () => props.filter?.classId ?? null;
  const clipFilter = () => props.filter?.clip ?? null;
  const reasonFilter = () => props.filter?.reason ?? null;
  const splitFilter = () => props.filter?.split ?? null;
  const clipsList = computed(() => props.filter?.clips ?? distinctClips(props.images));
  const showClassPicker = computed(() => !!props.onclass && hasImages.get() && props.classes.length > 0);
  const showClipPicker = computed(() => hasProvenance.get() && !!props.onclip && hasImages.get() && clipsList.get().length > 0);
  const showReasonPicker = computed(() => hasProvenance.get() && !!props.onreason && hasImages.get());
  const showSplitPicker = computed(() => hasProvenance.get() && !!props.onsplit && hasImages.get());
  const filterKey = () => `${props.show}:${classId() ?? 'all'}:${clipFilter() ?? 'all'}:${reasonFilter() ?? 'all'}:${splitFilter() ?? 'all'}`;
  const classOptions = computed(() => [{ value: '', label: 'All classes' }, ...props.classes.map((label, i) => ({ value: String(i), label }))]);
  const clipOptions = computed(() => [{ value: '', label: 'All clips' }, ...clipsList.get().map((c) => ({ value: c, label: c }))]);
  const reasonOptions = computed(() => {
    const custom = props.filter?.customReasons ?? extraReasons(props.images);
    return [
      { value: '', label: 'All reasons' },
      ...STANDARD_REASONS.map((r) => ({ value: r, label: reasonLabel(r) })),
      ...custom.map((r) => ({ value: r, label: reasonLabel(r) })),
    ];
  });
  const classPicker = () => showClassPicker.get() ? (
    <span class="class-pick">
      <Select label="Filter images by class" size="sm" options={classOptions.get()} value={String(classId() ?? '')}
        onchange={(value) => props.onclass?.(value || null)} />
    </span>
  ) : null;
  const clipPicker = () => showClipPicker.get() ? (
    <span class="prov-pick">
      <Select label="Filter images by clip" size="sm" options={clipOptions.get()} value={clipFilter() ?? ''}
        onchange={(value) => props.onclip?.(value || null)} />
    </span>
  ) : null;
  const reasonPicker = () => showReasonPicker.get() ? (
    <span class="prov-pick">
      <Select label="Filter images by selection reason" size="sm" options={reasonOptions.get()} value={reasonFilter() ?? ''}
        onchange={(value) => props.onreason?.(value || null)} />
    </span>
  ) : null;
  const splitPicker = () => showSplitPicker.get() ? (
    <span class="prov-pick">
      <Select label="Filter images by split role" size="sm" options={SPLIT_OPTIONS} value={splitFilter() ?? ''}
        onchange={(value) => props.onsplit?.((value || null) as Split | null)} />
    </span>
  ) : null;
  const filterStatus = signal('');
  let prevShow = untrack(filterKey);
  effect(() => {
    const cur = filterKey();
    if (cur === prevShow) return;
    prevShow = cur;
    const total = totalImages.peek();
    if (!total) return void filterStatus.set('');
    const n = shown.peek().length;
    filterStatus.set(n < total ? `Showing ${num(n)} of ${count(total, 'image')}.` : `Showing all ${count(total, 'image')}.`);
  });
  const options = computed(() => FILTERS.map(([value, label]) => ({ value, label, meta: num(counts.get()[value]) })));
  const aspect = computed(() => dominantAspect(props.images.slice(0, 64)));

  const dragging = signal(false);
  let depth = 0;
  const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files');
  const ondragenter = (e: DragEvent) => { if (hasFiles(e)) { e.preventDefault(); depth++; dragging.set(true); } };
  const ondragleave = () => { depth = Math.max(0, depth - 1); if (!depth) dragging.set(false); };
  const ondrop = (e: DragEvent) => { if (!hasFiles(e)) return; e.preventDefault(); depth = 0; dragging.set(false); void props.uploads.files([...(e.dataTransfer?.files ?? [])]); };

  const label = (i: number) => {
    const img = shown.get()[i];
    if (!img) return 'Image';
    const labeled = img.status === 'labeled';
    const prov = img.provenance;
    const emptyState = isEmptyModelProposal(img) ? '0 boxes · confirm empty' : labeled && !img.boxes.length ? 'No objects' : '';
    const splitText = prov?.split_hint ? splitHintLabel(prov.split_hint) : '';
    const seenReasons = new Set<string>();
    const reasonTexts = (prov?.reasons ?? []).flatMap((r) => {
      const trimmed = r.trim();
      if (!trimmed || seenReasons.has(trimmed)) return [];
      seenReasons.add(trimmed);
      const text = reasonLabel(trimmed);
      return splitText && text === splitText ? [] : [text];
    });
    const provParts = prov ? [
      prov.clip,
      typeof prov.timestamp_ms === 'number' && Number.isFinite(prov.timestamp_ms) ? formatTimestampMs(prov.timestamp_ms) : '',
      splitText,
      ...reasonTexts,
    ] : [];
    return [emptyState, img.source === 'manual' && img.status !== 'labeling' ? 'Edited' : '', labeled && img.reviewed ? 'Reviewed' : '', img.file, ...provParts, labeled ? count(img.boxes.length, 'box') : img.status].filter(Boolean).join(' ');
  };

  interface Tile { node: Node; img: Signal<LabelImage>; at: Comment | null; dispose: () => void }
  const owner = getOwner(), tiles = new Map<string, Tile>();
  let sweeping = false;
  const sweep = () => {
    if (sweeping) return;
    sweeping = true;
    queueMicrotask(() => { sweeping = false; for (const [id, t] of tiles) if (!t.at) { t.dispose(); tiles.delete(id); } });
  };
  const make = (img: LabelImage): Tile => createRoot((dispose) => {
    const sig = signal(img);
    return { node: (<LabelTile img={sig.get()} jobId={props.jobId} classes={props.classes} boxes={gridView.boxes} density={gridView.density} />) as Node, img: sig, at: null, dispose };
  }, owner);
  onCleanup(() => tiles.clear());

  const tile = (i: () => number) => {
    const img = computed(() => shown.get()[i()]), anchor = document.createComment('');
    let held: Tile | null = null;
    const letGo = () => { if (held?.at === anchor) { held.node.parentNode?.removeChild(held.node); held.at = null; } held = null; sweep(); };
    effect(() => {
      const cur = img.get(), t = cur && (tiles.get(cur.id) ?? tiles.set(cur.id, make(cur)).get(cur.id)!);
      if (held && held !== t) letGo();
      if (!cur || !t) return;
      t.img.set(cur);
      if (t.at !== anchor) { anchor.parentNode?.insertBefore(t.node, anchor); t.at = anchor; }
      held = t;
    });
    onCleanup(letGo);
    return anchor;
  };

  const emptyFiltered = () => {
    const cls = classId(), clp = clipFilter(), rsn = reasonFilter(), spl = splitFilter();
    if (cls === null && clp === null && rsn === null && spl === null) return emptyFilterDescription(props.show, counts.get());
    if (clp === null && rsn === null && spl === null) {
      return props.show === 'all' ? `No images have a “${props.classes[cls!]}” box.`
        : `No images with a “${props.classes[cls!]}” box match this status.`;
    }
    const criteria = [
      cls !== null ? `class “${props.classes[cls]}”` : null,
      clp !== null ? `clip “${clp}”` : null,
      rsn !== null ? `reason “${reasonLabel(rsn)}”` : null,
      spl !== null ? `split “${splitHintLabel(spl)}”` : null,
      props.show !== 'all' ? 'this status' : null,
    ].filter(Boolean);
    return `No images match ${criteria.join(' and ')}.`;
  };

  return (
    <section class="area" aria-label="Images" ondragenter={ondragenter} ondragover={(e) => hasFiles(e) && e.preventDefault()} ondragleave={ondragleave} ondrop={ondrop}>
      <div class="lj-toolbar" class:compact={compact.get()} class:split={split.get()} use:measure>
        {compact.get() ? (
          <>
            <div class="filters" class:wrap={hasProvenance.get()}><span class="pick"><Select label="Filter images by status" size="sm" options={options.get().map((o) => ({ value: o.value, label: `${o.label} · ${o.meta}`, short: split.get() ? o.label : undefined }))} value={props.show} onchange={props.onshow} /></span>
            {classPicker()}{clipPicker()}{reasonPicker()}{splitPicker()}</div>
            {split.get() ? <span class="summary">{count(shown.get().length, 'image')}</span> : null}
            {display()}
            {split.get() ? <Button size="sm" icon={ImagePlus} onclick={() => props.onadd('upload')}>Add images</Button>
              : <Button size="sm" icon={ImagePlus} aria-label="Add images" onclick={() => props.onadd('upload')} />}
          </>
        ) : (
          <>
            <Segmented label="Filter images by status" size="sm" options={options.get()} value={props.show} onchange={props.onshow} disabled={!hasImages.get()} />
            {classPicker()}{clipPicker()}{reasonPicker()}{splitPicker()}
            <span class="spacer"></span>
            {width.get() && width.get() < 910 ? display() : (
              <>
                <ToggleButton pressed={gridView.boxes} label="Boxes" icon={Scan} onchange={(on) => (gridView.boxes = on)} />
                <Segmented label="Thumbnail size" size="sm" options={[...DENSITIES]} value={gridView.density} onchange={(d) => (gridView.density = d)} />
              </>
            )}
            <Button size="sm" icon={ImagePlus} onclick={() => props.onadd('upload')}>Add images</Button>
          </>
        )}
      </div>

      <UploadStatus uploads={props.uploads} />
      <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>

      {!hasImages.get() ? (
        <div class="zone" class:dragging={dragging.get()}>
          <Viewfinder
            dragging={dragging.get()} title={touch.get() ? 'Choose images to label' : dragging.get() ? 'Release to add them' : 'Drop images to label'}
            description={() => <>{touch.get() ? 'JPEG, PNG, BMP or WebP, from your photos or files.' : 'JPEG, PNG, BMP or WebP, as many as you like. They stay in this job until you make a dataset.'}</>}
            actions={() => (
              <>
                <Button variant="primary" icon={Upload} onclick={props.onbrowse}>{touch.get() ? 'Choose images' : 'Browse files'}</Button>
                <Button icon={FolderOpen} onclick={() => props.onadd('folder')}>Add a folder on the server</Button>
              </>
            )}
          />
        </div>
      ) : shown.get().length === 0 ? (
        <Panel><EmptyState icon={ImageOff} title="No images here"
          description={emptyFiltered()}
          actions={() => <Button onclick={() => props.onclear ? props.onclear() : props.onshow('all')}>Show all</Button>} /></Panel>
      ) : (
        <div class="grid-wrap">
          <Key when={filterKey()}>
            <TileGrid total={shown.get().length} density={gridView.density} aspect={aspect.get()} label={label} onopen={(i) => { const img = shown.peek()[i]; if (img) props.onopen(img.id); }} toolbar=".lj-toolbar" tile={tile} />
          </Key>
          {dragging.get() && !touch.get() ? <div class="over"><Viewfinder dragging title="Release to add them" description={() => <>They join the job as images to label.</>} /></div> : null}
        </div>
      )}
    </section>
  );
}

css`
  .area { display: grid; gap: var(--space-3); align-content: start; min-width: 0; }
  .lj-toolbar { position: sticky; top: var(--size-topbar); z-index: calc(var(--z-sticky) - 1); display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2) var(--space-3); margin: calc(var(--space-2) * -1) 0 0; padding: var(--space-2) 0; background: color-mix(in srgb, var(--bg-app) 92%, transparent); backdrop-filter: blur(8px); }
  .spacer { flex: 1; }
  .lj-toolbar.compact { flex-wrap: nowrap; gap: var(--space-2); }
  .filters { display: flex; flex: 1; min-width: 0; gap: var(--space-2); }
  .filters.wrap { flex-wrap: wrap; }
  .lj-toolbar.split { flex-wrap: wrap; }
  .split .filters { flex-basis: 100%; }
  .summary { flex: 1; color: var(--text-secondary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .pick, .class-pick, .prov-pick { flex: 1; min-width: 0; }
  .class-pick, .prov-pick { flex-basis: 136px; max-width: 192px; }
  .compact .class-pick, .compact .prov-pick { flex-basis: 0; max-width: none; }
  .compact .filters.wrap .pick, .compact .filters.wrap .class-pick, .compact .filters.wrap .prov-pick { flex: 1 1 128px; }
  .compact .pick { flex-grow: 1.2; }
  .zone { display: grid; border-radius: var(--radius-lg); background: var(--bg-inset); --vf-pad: var(--space-8) var(--space-6); min-height: 360px; transition: background-color var(--dur-fast) var(--ease-standard); }
  .zone.dragging { background: color-mix(in srgb, var(--bg-inset), var(--accent-solid) 6%); }
  .grid-wrap { position: relative; }
  .over { position: absolute; inset: 0; display: grid; border-radius: var(--radius-lg); background: color-mix(in srgb, var(--bg-app) 86%, transparent); pointer-events: none; }
  .tile { position: absolute; inset: 0; }
  .failed :global(.dsimg) { opacity: 0.55; }
  .marks, .file { position: absolute; left: 4px; right: 4px; display: flex; gap: var(--space-1); pointer-events: none; }
  .marks { top: 4px; flex-wrap: wrap; }
  .file { bottom: 4px; opacity: 0; transition: opacity var(--dur-fast) var(--ease-standard); }
  :global(.cell:hover) .file, :global(.cell:focus-visible) .file { opacity: 1; }
  .mark, .file > span { display: inline-flex; align-items: center; gap: 4px; height: 18px; padding: 0 4px; border-radius: var(--radius-xs); background: var(--bg-scrim); color: var(--text-primary); font-size: var(--type-micro-size); /* small: image chip (a thumbnail's state) */ font-weight: var(--weight-medium); backdrop-filter: blur(4px); white-space: nowrap; }
  .file > span { display: block; line-height: 18px; font-weight: var(--weight-regular); }
  :global([data-theme='light']) .mark, :global([data-theme='light']) .file > span { background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); }
  .mark :global(.bad) { color: var(--danger-text); }
  .mark.confirm-empty { box-shadow: inset 0 0 0 1px var(--warning-solid); }
  .dot { position: relative; width: 6px; height: 6px; border-radius: 50%; background: var(--accent-solid); }
  .dot::after { content: ''; position: absolute; inset: 0; border-radius: 50%; background: var(--accent-line); pointer-events: none; will-change: transform, opacity; animation: label-tile-pulse 2.4s var(--ease-out) infinite; }
  @keyframes label-tile-pulse { 0% { opacity: 0.55; transform: scale(1); } 33%, 100% { opacity: 0; transform: scale(2.33); } }
  :global([data-theme='light']) .dot { background: var(--accent-line); }
  @media (prefers-reduced-motion: reduce) { .dot::after { content: none; animation: none; will-change: auto; } }
  @media (max-width: 767px) { .zone { min-height: 0; --vf-pad: var(--space-8) var(--space-4); } }
`;
