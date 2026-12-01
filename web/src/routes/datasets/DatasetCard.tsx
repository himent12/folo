/** Dataset card with lazy 2x2 thumbnail mosaic, stretched link, facts line, and bottom class-balance strip. */
import ImageOff from '$icons/image-off';
import { computed, css, effect, For, onCleanup, onMount, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { DatasetImage as ImageInfo } from '$lib/api/types';
import ClassStrip from '$lib/detect/ClassStrip';
import DatasetImage from '$lib/detect/DatasetImage';
import { count } from '$lib/format';
import { href } from '$lib/router';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Skeleton from '$lib/ui/Skeleton';
import { imageCount } from '../dataset/health';
import { PROBLEM_LABEL, type ListedDataset } from './problem';

/** Number of images in a card mosaic. */
export const MOSAIC = 4;
const TILES = [0, 1, 2, 3];

/** Card facts line: "2,400 images · 8 classes" (adds "(last known)" when unreadable/missing). */
export const cardFacts = (d: ListedDataset) =>
  `${count(imageCount(d), 'image')}${d.problem ? ' (last known)' : ''} · ${count(d.classes.length, 'class')}`;

export interface DatasetCardProps {
  dataset: ListedDataset;
  /** Compact variant used on Overview (shorter mosaic, tighter padding, mosaic hidden on phones). */
  compact?: boolean;
}

export default function DatasetCard(props: DatasetCardProps) {
  const d = () => props.dataset;
  const images = signal<ImageInfo[] | null>(null);
  const failed = signal(false);
  const rev = signal(0);
  let el!: HTMLElement;
  let ctl: AbortController | undefined;
  let seen = false;
  onCleanup(() => ctl?.abort());

  function load() {
    ctl?.abort();
    const c = (ctl = new AbortController());
    images.set(null);
    failed.set(false);
    if (d().problem) return;
    hub.api.datasetImages(d().id, { limit: MOSAIC }, c.signal).then(
      (r) => !c.signal.aborted && images.set(r.images.slice(0, MOSAIC)),
      () => !c.signal.aborted && failed.set(true),
    );
  }
  const show = () => {
    seen = true;
    load();
  };

  const baseKey = computed(() => [d().id, d().problem ?? '', imageCount(d()), d().classes.join('\n')].join('|'));
  const revKey = computed(() => d().revision);
  const statsKey = computed(() => {
    const s = d().stats;
    return s ? [s.boxes, s.empty_images, s.broken_labels, s.class_counts.join(','), s.box_size_hist.counts.join(',')].join('|') : undefined;
  });
  let lastId: string | undefined;
  let lastBase: string | undefined;
  let lastRev: string | undefined;
  let lastStats: string | undefined;
  effect(() => {
    const base = baseKey.get();
    const revision = revKey.get();
    const stats = statsKey.get();
    const cur = d();
    untrack(() => {
      if (lastId !== undefined && cur.id !== lastId) {
        lastRev = undefined;
        lastStats = undefined;
      }
      const changed =
        (lastBase !== undefined && base !== lastBase) ||
        (lastRev !== undefined && revision !== undefined && revision !== lastRev) ||
        (lastStats !== undefined && stats !== undefined && stats !== lastStats);
      if (seen && (changed || (failed.get() && !cur.pending && !cur.problem))) {
        if (changed) rev.set(rev.peek() + 1);
        load();
      }
      lastId = cur.id;
      lastBase = base;
      if (revision !== undefined) lastRev = revision;
      else if (cur.problem) lastRev = undefined;
      if (stats !== undefined) lastStats = stats;
      else if (cur.problem) lastStats = undefined;
    });
  });

  onMount(() => {
    if (props.compact || typeof IntersectionObserver === 'undefined') return void show();
    const io = new IntersectionObserver(
      (entries) => {
        if (!entries.some((e) => e.isIntersecting)) return;
        io.disconnect();
        show();
      },
      { rootMargin: '200px' },
    );
    io.observe(el);
    return () => io.disconnect();
  });

  return (
    <li class="card" class:compact={props.compact} data-id={d().id} data-name={d().name} ref={(node) => (el = node)}>
      <div class="mosaic">
        <For each={TILES} key={(i) => i}>
          {(i) => {
            const im = () => images.get()?.[i()];
            return (
              <span class="tile">
                {d().problem || failed.get() ? (
                  i() === 0 ? (
                    <span class="none">
                      <ImageOff size={16} strokeWidth={1.75} aria-hidden="true" />
                      {!d().problem ? (
                        <Button size="sm" variant="ghost" class="retry" aria-label={`Retry the images of ${d().name}`} onclick={load}>
                          Retry
                        </Button>
                      ) : null}
                    </span>
                  ) : null
                ) : images.get() === null ? (
                  <Skeleton w="100%" h="100%" r="0" image />
                ) : im() ? (
                  <DatasetImage
                    datasetId={d().id} imageId={im()!.id} rev={rev.get()}
                    width={im()!.width} height={im()!.height} thumb={256}
                    boxes={im()!.boxes} classes={d().classes} compact fit="cover" alt=""
                  />
                ) : null}
              </span>
            );
          }}
        </For>
      </div>
      <div class="body">
        <a class="name truncate" href={href(`/datasets/${d().id}`)} title={d().name}>
          {d().name}
        </a>
        <span class="facts">
          <span class="num truncate">{cardFacts(d())}</span>
          <span class="tag">{d().format.toUpperCase()}</span>
        </span>
      </div>
      <div class="foot">
        {d().problem ? (
          <Badge tone="warning">{PROBLEM_LABEL[d().problem!]}</Badge>
        ) : d().stats ? (
          <ClassStrip counts={d().stats!.class_counts} classes={d().classes} height={4} />
        ) : d().pending ? (
          <Skeleton h="4px" r="999px" />
        ) : (
          <span class="no-strip"></span>
        )}
      </div>
    </li>
  );
}

/** Loading placeholder matching DatasetCard geometry. */
export function DatasetCardSkeleton(props: { compact?: boolean }) {
  return (
    <li class="card" class:compact={props.compact} aria-hidden="true">
      <div class="mosaic">
        <For each={TILES} key={(i) => i}>
          {() => (
            <span class="tile">
              <Skeleton w="100%" h="100%" r="0" image />
            </span>
          )}
        </For>
      </div>
      <div class="body">
        <Skeleton w="45%" h="14px" />
        <Skeleton w="60%" h="10px" />
      </div>
      <div class="foot">
        <Skeleton h="4px" r="999px" />
      </div>
    </li>
  );
}

css`
  .card {
    position: relative;
    display: flex;
    flex-direction: column;
    min-width: 0;
    overflow: hidden;
    background: var(--bg-panel);
    border: 1px solid var(--line-panel);
    border-radius: var(--radius-lg);
    transition: border-color var(--dur-fast) var(--ease-standard);
  }
  .card:hover { border-color: var(--line-strong); }
  .card:has(.name:focus-visible) {
    outline: var(--size-focus-ring) solid var(--focus);
    outline-offset: var(--size-focus-offset);
  }
  .mosaic {
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 1px;
    height: 136px;
    background: var(--line-subtle);
    border-bottom: 1px solid var(--line-subtle);
  }
  .tile {
    position: relative;
    display: flex;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    background: var(--bg-inset);
  }
  .tile > :global(*) { flex: 1; }
  .none {
    position: absolute;
    inset: 0;
    display: grid;
    place-content: center;
    justify-items: center;
    gap: var(--space-1);
    color: var(--text-tertiary);
  }
  .tile :global(.retry) { position: relative; z-index: 2; }
  .body {
    display: grid;
    gap: var(--space-1);
    padding: var(--space-3) var(--space-4) var(--space-2);
  }
  .name {
    display: block;
    font-size: var(--type-md-size);
    line-height: var(--type-md-line);
    letter-spacing: var(--type-md-tracking);
    font-weight: var(--weight-medium);
    color: var(--text-primary);
  }
  .name:focus-visible { outline: none; }
  .name::after { content: ''; position: absolute; inset: 0; z-index: 1; }
  .facts {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-width: 0;
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    color: var(--text-secondary);
  }
  .tag {
    flex-shrink: 0;
    margin-left: auto;
    padding: 0 var(--space-1-5);
    border-radius: var(--radius-xs);
    background: var(--bg-active);
    color: var(--text-secondary);
    font-size: var(--type-sm-size);
    line-height: var(--control-xs);
    font-weight: var(--weight-medium);
  }
  .foot {
    position: relative;
    z-index: 2;
    pointer-events: none;
    display: flex;
    align-items: center;
    min-height: var(--control-sm);
    padding: 0 var(--space-4) var(--space-3);
  }
  .foot > :global(*) { flex: 1; min-width: 0; pointer-events: auto; }
  .compact .mosaic { height: 112px; }
  .compact .body { flex: 1; align-content: start; padding: var(--space-2) var(--space-3) var(--space-1); }
  .compact .facts { align-items: start; }
  .compact .facts .num { white-space: normal; }
  .compact .foot { padding: 0 var(--space-3) var(--space-2); }
  @media (max-width: 767px) {
    .compact .mosaic { display: none; }
  }
  .no-strip { height: 4px; border-radius: var(--radius-full); background: var(--bg-active); }
`;
