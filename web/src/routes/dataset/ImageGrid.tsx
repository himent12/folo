/** Virtualised dataset thumbnail grid with visible-over-overscan warm-up and dominant-aspect cells. */
import { computed, css, effect, onCleanup, signal, untrack } from 'fw';
import type { DatasetImage as ImageInfo } from '$lib/api/types';
import DatasetImage from '$lib/detect/DatasetImage';
import { count } from '$lib/format';
import TileGrid, { dominantAspect, type Density } from '$lib/ui/TileGrid';
import { stem } from './health';
import type { ImagePager } from './pager';

export interface ImageGridProps {
  pager: ImagePager;
  classes: readonly string[];
  density: Density;
  boxes: boolean;
  only: ReadonlySet<number> | null;
  onopen: (index: number, id: string) => void;
  reveal?: { i: number } | null;
}

const NO_BOXES: never[] = [];

export default function ImageGrid(props: ImageGridProps) {
  let lastAspect = 4 / 3;
  const aspect = computed(() => {
    const sample = props.pager.sampleFirstPage(64);
    if (sample) lastAspect = dominantAspect(sample);
    return lastAspect;
  });

  const label = (i: number) => {
    const img = props.pager.get(i);
    return img ? `${stem(img.file)}, ${img.split}, ${count(img.boxes.length, 'box')}` : 'Loading image';
  };

  let openSeq = 0;
  onCleanup(() => openSeq++);
  function open(i: number) {
    const seq = ++openSeq;
    const img = props.pager.get(i);
    if (img) props.onopen(i, img.id);
    else void props.pager.at(i).then((loaded) => loaded && seq === openSeq && props.onopen(i, loaded.id));
  }

  const tile = (i: () => number, inView: () => boolean, scrollSeq: () => number) => {
    const img = computed(() => props.pager.get(i()));
    const initImg = untrack(() => img.get());
    const initOn = untrack(inView) && !!initImg;
    let readyKey = initOn ? `${initImg.id}:${untrack(() => props.pager.revisionOf(i()))}` : '';
    const ready = signal(initOn);
    effect(() => {
      const cur = img.get();
      if (!cur) {
        readyKey = '';
        ready.set(false);
        return;
      }
      const key = `${cur.id}:${props.pager.revisionOf(i())}`;
      if (inView() || typeof requestAnimationFrame === 'undefined') {
        readyKey = key;
        ready.set(true);
        return;
      }
      if (readyKey === key && ready.peek()) return;
      const seq = scrollSeq();
      ready.set(false);
      const id = requestAnimationFrame(() => {
        if (untrack(scrollSeq) !== seq) return;
        readyKey = key;
        ready.set(true);
      });
      return () => cancelAnimationFrame(id);
    });
    let last: ImageInfo | undefined;
    const im = () => (last = img.get() ?? last)!;
    return (
      <>
        {img.get() && ready.get() ? (
          <span class="tile" class:bare={im().boxes.length === 0}>
            <DatasetImage
              datasetId={props.pager.datasetId} imageId={im().id} rev={props.pager.revisionOf(i())}
              width={im().width} height={im().height} thumb={256} priority={inView() ? 'high' : 'low'}
              boxes={props.boxes ? im().boxes : NO_BOXES} classes={props.classes} only={props.only}
              compact fit="contain" alt=""
            />
            {props.density !== 's' ? (
              <span class="meta">
                <span class="file mono truncate">{stem(im().file)}</span>
                <span class="n num">{im().boxes.length}</span>
              </span>
            ) : null}
          </span>
        ) : (
          <span class="ph" class:still={!!props.pager.error}></span>
        )}
      </>
    );
  };

  return (
    <TileGrid
      total={props.pager.total ?? 0}
      density={props.density}
      aspect={aspect.get()}
      label={label}
      onopen={open}
      onrange={(lo, hi, visLo, visHi) => props.pager.ensure(lo, hi, visLo, visHi)}
      toolbar=".ds-toolbar"
      directional
      reveal={props.reveal}
      tile={tile}
    />
  );
}

css`
  .tile, .ph { position: absolute; inset: 0; }
  .meta {
    position: absolute;
    left: 4px;
    right: 4px;
    bottom: 4px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-1);
    pointer-events: none;
    opacity: 0;
    transform: translateY(2px);
    transition: opacity var(--dur-fast) var(--ease-standard), transform var(--dur-fast) var(--ease-standard);
  }
  .meta > span {
    height: 18px;
    display: inline-flex;
    align-items: center;
    padding: 0 4px;
    border-radius: var(--radius-xs);
    background: var(--bg-scrim);
    color: var(--text-primary);
    font-size: var(--type-micro-size); /* small: image chip (the thumbnail's box count) */
    backdrop-filter: blur(4px);
  }
  :global([data-theme='light']) .meta > span { background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); color: var(--text-primary); }
  :global(.cell:hover) .meta, :global(.cell:focus-visible) .meta, .tile.bare .meta { opacity: 1; transform: none; }
  :global(.cell:not(:hover, :focus-visible)) .tile.bare .meta .file { visibility: hidden; }
  .ph {
    background: linear-gradient(90deg, transparent, var(--bg-hover), transparent);
    background-size: 200% 100%;
    animation: shimmer 1.4s linear 6;
  }
  .ph.still { animation: none; }
  @keyframes shimmer {
    from { background-position: 100% 0; }
    to { background-position: -100% 0; }
  }
`;
