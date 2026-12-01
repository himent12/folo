/** Labeling job image toolbar, upload status banner, drop target, and virtualized tile grid keyed by image id. */
import FolderOpen from '$icons/folder-open';
import ImageOff from '$icons/image-off';
import ImagePlus from '$icons/image-plus';
import Scan from '$icons/scan';
import Upload from '$icons/upload';
import { computed, createRoot, css, effect, getOwner, Key, MediaQuery, onCleanup, signal, untrack, type Signal } from 'fw';
import type { LabelImage } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { count, num } from '$lib/format';
import { TOUCH_ONLY } from '$lib/shell/shortcuts';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import { gridView } from '$lib/ui/gridView';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import TileGrid, { dominantAspect } from '$lib/ui/TileGrid';
import ToggleButton from '$lib/ui/ToggleButton';
import Viewfinder from '$lib/ui/Viewfinder';
import DisplayMenu from '../dataset/DisplayMenu';
import LabelTile from './LabelTile';
import UploadStatus, { type Uploads } from './UploadStatus';

export type Show = 'all' | 'pending' | 'review' | 'reviewed' | 'failed';

export const inFilter = (img: LabelImage, show: Show) =>
  show === 'all' ||
  (show === 'pending'
    ? img.status === 'pending' || img.status === 'labeling'
    : show === 'review' || show === 'reviewed'
      ? img.status === 'labeled' && !!img.reviewed === (show === 'reviewed')
      : img.status === show);

export function emptyFilterDescription(
  show: Show,
  c: { pending: number; labeling: number; review: number; reviewed: number; failed: number },
): string {
  if (show === 'all') return 'No images in this job yet.';
  if (show === 'failed') return 'No images are currently marked Failed.';
  if (show === 'review') {
    if (c.labeling > 0) return 'No images ready to review. The agent is still labeling images.';
    return c.reviewed > 0 ? 'Every labeled image is reviewed.' : 'No labeled images yet: run an agent or open an image to label it.';
  }
  if (show === 'reviewed') return 'No image is reviewed yet: open one and press Enter or Looks right when its labels look right.';
  return c.failed > 0 ? 'No images waiting to be labeled. Check Failed to retry the rest.' : 'Every image has labels.';
}

export interface ImagesAreaProps {
  jobId: string;
  classes: readonly string[];
  images: readonly LabelImage[];
  show: Show;
  uploads: Uploads;
  onshow: (s: Show) => void;
  onopen: (id: string) => void;
  onbrowse: () => void;
  onadd: (tab: 'upload' | 'folder') => void;
}

const FILTERS = [
  ['all', 'All'],
  ['pending', 'To label'],
  ['review', 'To review'],
  ['reviewed', 'Reviewed'],
  ['failed', 'Failed'],
] as const;

const DENSITIES = [
  { value: 's', label: 'S' },
  { value: 'm', label: 'M' },
  { value: 'l', label: 'L' },
] as const;

export default function ImagesArea(props: ImagesAreaProps) {
  const touchOnly = new MediaQuery(TOUCH_ONLY, false);
  const phoneQuery = new MediaQuery(media.phone, false);
  const phone = computed(() => phoneQuery.current);
  const touch = computed(() => touchOnly.current || phone.get());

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
  const shown = computed(() => (props.show === 'all' ? props.images : props.images.filter((i) => inFilter(i, props.show))));
  const filterStatus = signal('');
  let prevShow = untrack(() => props.show);
  effect(() => {
    const cur = props.show;
    if (cur === prevShow) return;
    prevShow = cur;
    const total = untrack(() => props.images.length);
    if (!total) return void filterStatus.set('');
    const n = shown.peek().length;
    filterStatus.set(n < total ? `Showing ${num(n)} of ${count(total, 'image')}.` : `Showing all ${count(total, 'image')}.`);
  });
  const options = computed(() => FILTERS.map(([value, label]) => ({ value, label, meta: num(counts.get()[value]) })));
  const aspect = computed(() => dominantAspect(props.images.slice(0, 64)));

  const dragging = signal(false);
  let depth = 0;
  const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files');
  function ondragenter(e: DragEvent) {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth++;
    dragging.set(true);
  }
  function ondragleave() {
    depth = Math.max(0, depth - 1);
    if (!depth) dragging.set(false);
  }
  function ondrop(e: DragEvent) {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    dragging.set(false);
    void props.uploads.files([...(e.dataTransfer?.files ?? [])]);
  }

  const label = (i: number) => {
    const img = shown.get()[i];
    return img
      ? `${img.file}, ${img.status === 'labeled' ? `${count(img.boxes.length, 'box')}${img.reviewed ? ', reviewed' : ''}` : img.status}`
      : 'Image';
  };

  // Keyed tile pool: each visible image owns one LabelTile node moved across grid cells so shifts never reload thumbnails.
  interface Tile { node: Node; img: Signal<LabelImage>; at: Comment | null; dispose: () => void; }
  const owner = getOwner();
  const tiles = new Map<string, Tile>();
  let sweeping = false;
  function sweep() {
    if (sweeping) return;
    sweeping = true;
    queueMicrotask(() => {
      sweeping = false;
      for (const [id, t] of tiles) {
        if (t.at) continue;
        t.dispose();
        tiles.delete(id);
      }
    });
  }
  const make = (img: LabelImage): Tile =>
    createRoot((dispose) => {
      const sig = signal(img);
      const node = (<LabelTile img={sig.get()} jobId={props.jobId} classes={props.classes} boxes={gridView.boxes} density={gridView.density} />) as Node;
      return { node, img: sig, at: null, dispose };
    }, owner);
  onCleanup(() => tiles.clear());

  const tile = (i: () => number) => {
    const img = computed(() => shown.get()[i()]);
    const anchor = document.createComment('');
    let held: Tile | null = null;
    const letGo = () => {
      if (held?.at === anchor) {
        held.node.parentNode?.removeChild(held.node);
        held.at = null;
      }
      held = null;
      sweep();
    };
    effect(() => {
      const cur = img.get();
      const t = cur && (tiles.get(cur.id) ?? tiles.set(cur.id, make(cur)).get(cur.id)!);
      if (held && held !== t) letGo();
      if (!cur || !t) return;
      t.img.set(cur);
      if (t.at !== anchor) {
        anchor.parentNode?.insertBefore(t.node, anchor);
        t.at = anchor;
      }
      held = t;
    });
    onCleanup(letGo);
    return anchor;
  };

  return (
    <section
      class="area"
      aria-label="Images"
      ondragenter={ondragenter}
      ondragover={(e) => hasFiles(e) && e.preventDefault()}
      ondragleave={ondragleave}
      ondrop={ondrop}
    >
      <div class="lj-toolbar" class:phone={phone.get()}>
        {phone.get() ? (
          <>
            <span class="pick">
              <Select
                label="Filter images by status"
                size="sm"
                options={options.get().map((o) => ({ value: o.value, label: `${o.label} · ${o.meta}` }))}
                value={props.show}
                onchange={props.onshow}
              />
            </span>
            <DisplayMenu boxes={gridView.boxes} density={gridView.density} onboxes={(on) => (gridView.boxes = on)} ondensity={(d) => (gridView.density = d)} />
            <Button size="sm" icon={ImagePlus} aria-label="Add images" onclick={() => props.onadd('upload')} />
          </>
        ) : (
          <>
            <Segmented label="Filter images by status" size="sm" options={options.get()} value={props.show} onchange={props.onshow} disabled={!props.images.length} />
            <span class="spacer"></span>
            <ToggleButton pressed={gridView.boxes} label="Boxes" icon={Scan} onchange={(on) => (gridView.boxes = on)} />
            <Segmented label="Thumbnail size" size="sm" options={[...DENSITIES]} value={gridView.density} onchange={(d) => (gridView.density = d)} />
            <Button size="sm" icon={ImagePlus} onclick={() => props.onadd('upload')}>Add images</Button>
          </>
        )}
      </div>

      <UploadStatus uploads={props.uploads} />
      <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>

      {props.images.length === 0 ? (
        <div class="zone" class:dragging={dragging.get()}>
          <Viewfinder
            dragging={dragging.get()}
            title={touch.get() ? 'Choose images to label' : dragging.get() ? 'Release to add them' : 'Drop images to label'}
            description={() => (
              <>
                {touch.get()
                  ? 'JPEG, PNG, BMP or WebP, from your photos or files.'
                  : 'JPEG, PNG, BMP or WebP, as many as you like. They stay in this job until you make a dataset.'}
              </>
            )}
            actions={() => (
              <>
                <Button variant="primary" icon={Upload} onclick={props.onbrowse}>{touch.get() ? 'Choose images' : 'Browse files'}</Button>
                <Button icon={FolderOpen} onclick={() => props.onadd('folder')}>Add a folder on the server</Button>
              </>
            )}
          />
        </div>
      ) : shown.get().length === 0 ? (
        <Panel>
          <EmptyState
            icon={ImageOff}
            title="No images here"
            description={emptyFilterDescription(props.show, counts.get())}
            actions={() => <Button onclick={() => props.onshow('all')}>Show all</Button>}
          />
        </Panel>
      ) : (
        <div class="grid-wrap">
          <Key when={props.show}>
            <TileGrid
              total={shown.get().length}
              density={gridView.density}
              aspect={aspect.get()}
              label={label}
              onopen={(i) => {
                const img = shown.peek()[i];
                if (img) props.onopen(img.id);
              }}
              toolbar=".lj-toolbar"
              tile={tile}
            />
          </Key>
          {dragging.get() && !touch.get() ? (
            <div class="over">
              <Viewfinder dragging title="Release to add them" description={() => <>They join the job as images to label.</>} />
            </div>
          ) : null}
        </div>
      )}
    </section>
  );
}

css`
  .area { display: grid; gap: var(--space-3); align-content: start; min-width: 0; }
  .lj-toolbar {
    position: sticky;
    top: var(--size-topbar);
    z-index: calc(var(--z-sticky) - 1);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: var(--space-2) var(--space-3);
    margin: calc(var(--space-2) * -1) 0 0;
    padding: var(--space-2) 0;
    background: color-mix(in srgb, var(--bg-app) 92%, transparent);
    backdrop-filter: blur(8px);
  }
  .spacer { flex: 1; }
  .lj-toolbar.phone { flex-wrap: nowrap; gap: var(--space-2); }
  .pick { flex: 1; min-width: 0; }
  .zone { display: grid; border-radius: var(--radius-lg); background: var(--bg-inset); --vf-pad: var(--space-8) var(--space-6); min-height: 360px; transition: background-color var(--dur-fast) var(--ease-standard); }
  .zone.dragging { background: color-mix(in srgb, var(--bg-inset), var(--accent-solid) 6%); }
  .grid-wrap { position: relative; }
  .over { position: absolute; inset: 0; display: grid; border-radius: var(--radius-lg); background: color-mix(in srgb, var(--bg-app) 86%, transparent); pointer-events: none; }
  @media (max-width: 767px) {
    .zone { min-height: 0; --vf-pad: var(--space-8) var(--space-4); }
  }
`;
