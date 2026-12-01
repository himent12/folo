/**
 * An image with detection boxes drawn over it in screen pixels (crisp at any size):
 * - Full size (inspector, Playground): 2 px class-colour stroke in a dark halo (1.5 px out, 1 px in) with label chips.
 * - Compact thumbnails: 1 px stroke in a 1 px halo and no chips; hovered/selected gets full weight.
 * - Ground truth is dashed underneath (class colour at full size; neutral white outside the halo in compact mode).
 * - Selection uses a 3 px accent stroke, accent chip edge, 30% receding context, and viewfinder corners under 32 px.
 */
import { computed, css, defaults, effect, Index, onCleanup, signal } from 'fw';
import { classColor } from '$lib/design/tokens';
import { CHIP_H, placeChips } from './chips';

export interface ViewBox {
  class: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score?: number;
  /** Persistent ByteTrack ID rendered as `#<track_id>` when live multi-object tracking is active. */
  track_id?: number;
}

export interface ViewTrail {
  track_id: number;
  class: number;
  points: readonly { x: number; y: number }[];
}

export interface DetectionViewProps {
  src: string | null;
  width: number;
  height: number;
  boxes?: ViewBox[];
  truth?: ViewBox[];
  /** Optional short per-track motion trails rendered underneath boxes when live tracking is paused/inspected. */
  trails?: readonly ViewTrail[];
  classes: readonly string[];
  labels?: boolean;
  scores?: boolean;
  /** Only show these classes (null = all). */
  only?: ReadonlySet<number> | null;
  /** Optional class-visibility filter for `truth` boxes when dataset class indices differ from model class indices. */
  truthOnly?: ReadonlySet<number> | null;
  /** Index into `boxes` to emphasise (e.g. hovered in a list). */
  active?: number | null;
  onhover?: (i: number | null) => void;
  /** Index into `boxes` that is selected (persistent): drawn with a selection outline and a class-colour fill. */
  selected?: number | null;
  /** Click / tap on a box. Pointer only: keyboard users select from a list of the same boxes. */
  onselect?: (i: number) => void;
  fit?: 'contain' | 'cover';
  /** Thin strokes and no chips, for thumbnails. */
  compact?: boolean;
  /** Hint for the browser's fetch scheduler (`high` for visible viewport tiles, `low` for overscan). */
  priority?: 'high' | 'low' | 'auto';
  /** Keep the previous frame opaque across local `src` updates (avoids blank-frame flicker during video/webcam ticks). */
  keepPrevious?: boolean;
  alt?: string;
  /** Called once the image has loaded (or failed). */
  onload?: (ok: boolean) => void;
}

const NO_BOXES: ViewBox[] = [];

export default function DetectionView(props: DetectionViewProps) {
  const p = defaults(props, {
    boxes: NO_BOXES,
    truth: NO_BOXES,
    labels: true,
    scores: true,
    only: null,
    active: null,
    selected: null,
    fit: 'contain',
    compact: false,
    alt: '',
  });

  const cw = signal(0);
  const ch = signal(0);
  const loaded = signal(false);

  const geo = computed(() => {
    const w = cw.get();
    const h = ch.get();
    const { width, height, fit } = p;
    if (!w || !h || !width || !height) return null;
    const s = fit === 'contain' ? Math.min(w / width, h / height) : Math.max(w / width, h / height);
    return { s, ox: (w - width * s) / 2, oy: (h - height * s) / 2 };
  });

  const shownClass = (cls: number) => !p.only || p.only.has(cls);
  const shown = (b: ViewBox) => shownClass(b.class);
  const shownTruth = (b: ViewBox) => (p.truthOnly !== undefined ? !p.truthOnly || p.truthOnly.has(b.class) : shown(b));
  const small = computed(() => cw.get() > 0 && cw.get() < 480);
  const chipH = computed(() => (small.get() ? 14 : CHIP_H));
  const underPx = (b: ViewBox, px: number) => {
    const g = geo.get();
    return !!g && Math.min(b.x2 - b.x1, b.y2 - b.y1) * g.s < px;
  };
  const tiny = (b: ViewBox) => underPx(b, 20);
  const small32 = (b: ViewBox) => underPx(b, 32);
  const name = (c: number) => p.classes[c] ?? `class ${c}`;
  const chipLabel = (b: ViewBox) => (b.track_id !== undefined ? `#${b.track_id} ${name(b.class)}` : name(b.class));
  const boxStyle = (b: ViewBox) => {
    const g = geo.get()!;
    return {
      '--c': classColor(b.class),
      left: `${g.ox + b.x1 * g.s}px`,
      top: `${g.oy + b.y1 * g.s}px`,
      width: `${(b.x2 - b.x1) * g.s}px`,
      height: `${(b.y2 - b.y1) * g.s}px`,
    };
  };

  /** Label chips placed in screen pixels (see ./chips). Widths are estimated from the text (11 px Geist). */
  const chips = computed(() => {
    const g = geo.get();
    if (!g || !p.labels || p.compact) return [];
    const sm = small.get();
    const { scores, width, height } = p;
    const w = cw.get();
    const h = ch.get();
    return placeChips(
      p.boxes.map((b) =>
        shown(b)
          ? {
              x: g.ox + b.x1 * g.s,
              y: g.oy + b.y1 * g.s,
              w: Math.ceil(chipLabel(b).length * (sm ? 5.8 : 6.4) + (sm ? 10 : 12) + (scores && b.score !== undefined ? (sm ? 28 : 32) : 0)),
              bw: (b.x2 - b.x1) * g.s,
              bh: (b.y2 - b.y1) * g.s,
              reserve: !tiny(b),
            }
          : null,
      ),
      { minX: Math.max(0, g.ox) + 4, maxX: Math.min(w, g.ox + width * g.s) - 4, minY: Math.max(0, g.oy) + 2, maxY: Math.min(h, g.oy + height * g.s) - 2 },
      chipH.get(),
      { small: sm },
    );
  });

  const src = computed(() => p.src);
  let loadSeq = 0;
  onCleanup(() => loadSeq++);
  effect.pre(() => {
    void src.get();
    loadSeq++;
    if (!p.keepPrevious) loaded.set(false);
  });

  function onImgLoad(e: Event) {
    const el = e.currentTarget as HTMLImageElement;
    const seq = loadSeq;
    const active = () => seq === loadSeq && el.hasAttribute('src');
    const finish = () => {
      if (!active()) return;
      loaded.set(true);
      p.onload?.(true);
    };
    if (el.naturalWidth > 0 && typeof el.decode === 'function') {
      void el.decode().then(finish, () => {
        if (active()) p.onload?.(false);
      });
    } else finish();
  }

  function onImgError(e: Event) {
    const el = e.currentTarget as HTMLImageElement;
    if (!el.hasAttribute('src')) return;
    loadSeq++;
    loaded.set(false);
    p.onload?.(false);
  }

  let layerEl: HTMLDivElement | undefined;

  function boxIndex(el: EventTarget | null): number | null {
    const node = el instanceof Element ? el : el instanceof Node ? el.parentElement : null;
    const box = node?.closest<HTMLElement>('[data-box]');
    if (!box || (layerEl && !layerEl.contains(box))) return null;
    const i = Number(box.dataset.box);
    return Number.isInteger(i) ? i : null;
  }

  function onLayerPointerOver(e: PointerEvent) {
    if (!p.onhover) return;
    const to = boxIndex(e.target);
    if (to !== null && to !== boxIndex(e.relatedTarget)) p.onhover(to);
  }

  function onLayerPointerOut(e: PointerEvent) {
    if (p.onhover && boxIndex(e.target) !== null && boxIndex(e.relatedTarget) === null) p.onhover(null);
  }

  function onLayerClick(e: MouseEvent) {
    const i = p.onselect ? boxIndex(e.target) : null;
    if (i !== null) p.onselect!(i);
  }

  return (
    <div class="view" class:compact={p.compact} class:small={small.get()} class:cover={p.fit === 'cover'} bind:clientWidth={cw} bind:clientHeight={ch}>
      {p.src ? (
        <img
          ref={cancelOnRemove}
          fetchpriority={p.priority}
          src={p.src}
          alt={p.alt}
          decoding="async"
          class:loaded={loaded.get()}
          style:object-fit={p.fit}
          draggable="false"
          onload={onImgLoad}
          onerror={onImgError}
        />
      ) : null}
      {geo.get() ? (
        <div
          class="layer"
          ref={(el) => (layerEl = el)}
          aria-hidden="true"
          onpointerover={p.onhover ? onLayerPointerOver : undefined}
          onpointerout={p.onhover ? onLayerPointerOut : undefined}
          onclick={p.onselect ? onLayerClick : undefined}
        >
          {p.trails?.length ? (
            <svg class="trails" aria-hidden="true">
              <Index each={p.trails}>
                {(t) => {
                  const g = () => geo.get()!;
                  const pts = () => t().points.map((pt) => `${(g().ox + pt.x * g().s).toFixed(1)},${(g().oy + pt.y * g().s).toFixed(1)}`).join(' ');
                  const head = () => t().points[t().points.length - 1]!;
                  return (
                    <>
                      {shownClass(t().class) && t().points.length >= 2 ? (
                        <g style={{ '--c': classColor(t().class) }}>
                          <polyline class="trail-halo" points={pts()} />
                          <polyline class="trail-line" points={pts()} />
                          <circle class="trail-head" cx={g().ox + head().x * g().s} cy={g().oy + head().y * g().s} r={3} />
                        </g>
                      ) : null}
                    </>
                  );
                }}
              </Index>
            </svg>
          ) : null}
          <Index each={p.truth}>
            {(b) => <>{shownTruth(b()) ? <div class="box truth" class:fade={p.selected !== null} style={boxStyle(b())}></div> : null}</>}
          </Index>
          <Index each={p.boxes}>
            {(b, i) => {
              const c = () => chips.get()[i];
              // With viewfinder corners, the chip steps 8 px further from the box so it never covers them.
              const corners = () => p.selected === i && small32(b()) && !c()?.inside;
              const clear = () => (corners() && c()?.side !== 'beside' ? (c()?.side === 'below' ? 8 : -8) : 0);
              const clearX = () => (corners() && c()?.side === 'beside' ? (c()!.dx < 0 ? -8 : 8) : 0);
              return (
                <>
                  {shown(b()) ? (
                    <div
                      class="box"
                      class:active={p.active === i}
                      class:selected={p.selected === i}
                      class:dim={p.active !== null && p.active !== i && p.selected !== i}
                      class:recede={p.selected !== null && p.selected !== i && p.active !== i}
                      data-box={i}
                      style={boxStyle(b())}
                    >
                      {p.selected === i && small32(b()) ? <span class="vf"></span> : null}
                      {p.labels && !p.compact && ((!c()?.hidden && !tiny(b())) || p.active === i || p.selected === i) ? (
                        <>
                          {c() && c()!.leader > 0 ? (
                            <span
                              class="leader"
                              style:left={`${Math.max(0, (c()?.dx ?? 0) + 6) - 2}px`}
                              style:top={`${(b().y2 - b().y1) * geo.get()!.s + 2}px`}
                              style:height={`${(c()?.dy ?? 0) - (b().y2 - b().y1) * geo.get()!.s - 4 + clear()}px`}
                            ></span>
                          ) : null}
                          <span
                            class="chip"
                            class:inside={c()?.inside}
                            class:below={c()?.side === 'below'}
                            style:left={`${(c()?.dx ?? 0) - 2 + clearX()}px`}
                            style:top={`${(c()?.dy ?? -17) - 2 + clear()}px`}
                          >
                            {chipLabel(b())}
                            {p.scores && b().score !== undefined ? <span class="score">{b().score!.toFixed(2)}</span> : null}
                          </span>
                        </>
                      ) : null}
                    </div>
                  ) : null}
                </>
              );
            }}
          </Index>
        </div>
      ) : null}
    </div>
  );
}

css`
  .view {
    position: relative;
    width: 100%;
    height: 100%;
    background: var(--bg-inset);
    user-select: none;
  }
  .view.cover { overflow: hidden; }
  img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    max-width: none;
    opacity: 0;
    transition: opacity var(--dur-base) var(--ease-standard);
  }
  img.loaded { opacity: 1; }
  .layer,
  .trails {
    position: absolute;
    inset: 0;
    pointer-events: none;
  }
  .trails {
    width: 100%;
    height: 100%;
    overflow: visible;
  }
  .trail-halo,
  .trail-line {
    fill: none;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  .trail-halo { stroke: var(--class-halo); stroke-width: 4; opacity: 0.7; }
  .trail-line { stroke: var(--c); stroke-width: 2; opacity: 0.85; }
  .trail-head { fill: var(--c); stroke: var(--class-halo); stroke-width: 1; }
  .box {
    position: absolute;
    box-sizing: content-box;
    margin: -2px;
    border: 2px solid var(--c);
    box-shadow: 0 0 0 1.5px var(--class-halo), inset 0 0 0 1px var(--class-halo);
    pointer-events: auto;
    transition: opacity var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard);
  }
  .box.active,
  .box.selected {
    background: color-mix(in srgb, var(--c) calc(var(--class-fill-opacity) * 100%), transparent);
    z-index: 2;
  }
  .box.selected {
    margin: -3px; /* grid-ok: equals the stroke width */
    border: 3px solid var(--accent-solid);
    box-shadow: 0 0 0 1px var(--class-halo), 0 0 0 3px color-mix(in srgb, var(--class-halo) 50%, transparent);
    z-index: 5;
  }
  .box.selected .chip {
    z-index: 6;
    box-shadow: 0 0 0 1.5px var(--accent-solid), 0 0 0 2.5px var(--class-halo);
  }
  .vf {
    position: absolute;
    inset: -8px;
    pointer-events: none;
    --arm: 6px;
    background:
      linear-gradient(var(--accent-solid) 0 0) left top / var(--arm) 2px,
      linear-gradient(var(--accent-solid) 0 0) left top / 2px var(--arm),
      linear-gradient(var(--accent-solid) 0 0) right top / var(--arm) 2px,
      linear-gradient(var(--accent-solid) 0 0) right top / 2px var(--arm),
      linear-gradient(var(--accent-solid) 0 0) left bottom / var(--arm) 2px,
      linear-gradient(var(--accent-solid) 0 0) left bottom / 2px var(--arm),
      linear-gradient(var(--accent-solid) 0 0) right bottom / var(--arm) 2px,
      linear-gradient(var(--accent-solid) 0 0) right bottom / 2px var(--arm);
    background-repeat: no-repeat;
    filter: drop-shadow(0 0 1px var(--class-halo)) drop-shadow(0 0 1px var(--class-halo));
  }
  .box.dim {
    border-color: color-mix(in srgb, var(--c) 55%, transparent);
    box-shadow: 0 0 0 1.5px color-mix(in srgb, var(--class-halo) 50%, transparent);
  }
  .box.recede {
    border-color: color-mix(in srgb, var(--c) 30%, transparent);
    box-shadow: 0 0 0 1.5px color-mix(in srgb, var(--class-halo) 30%, transparent);
  }
  .box.recede .chip,
  .box.recede .leader,
  .box.truth.fade { opacity: 0.3; }
  @media (pointer: coarse) {
    .box:not(.truth)::before {
      content: '';
      position: absolute;
      left: 50%;
      top: 50%;
      width: max(100%, 32px);
      height: max(100%, 32px);
      transform: translate(-50%, -50%);
    }
  }
  .box.truth {
    margin: -1.5px; /* grid-ok: equals the stroke width */
    border: 1.5px dashed var(--c);
    box-shadow: none;
    filter: drop-shadow(0 0 0.75px var(--class-halo)) drop-shadow(0 0 0.75px var(--class-halo));
    opacity: 0.85;
    pointer-events: none;
  }
  .compact .box {
    margin: -1px;
    border-width: 1px;
    box-shadow: 0 0 0 1px var(--class-halo);
  }
  .compact .box.active,
  .compact .box.selected {
    margin: -2px;
    border-width: 2px;
    box-shadow: 0 0 0 1.5px var(--class-halo);
  }
  .compact .box.selected { border-color: var(--accent-solid); }
  .compact .box.truth {
    margin: 0;
    border: 0;
    outline: 1px dashed #ffffff;
    outline-offset: 2px;
    opacity: 1;
  }
  .chip {
    position: absolute;
    z-index: 1;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    height: 16px;
    padding: 0 4px;
    border-radius: 3px 3px 3px 0;
    background: var(--c);
    color: var(--class-chip-text);
    font-size: var(--type-xs-size); /* small: image chip */
    line-height: 1;
    font-weight: var(--weight-medium);
    white-space: nowrap;
    box-shadow: 0 0 0 1px var(--class-halo);
  }
  .leader {
    position: absolute;
    width: 1px;
    background: var(--c);
    box-shadow: 0 0 0 1px var(--class-halo);
    pointer-events: none;
  }
  .chip.inside { border-radius: 0 0 3px 0; }
  .chip.below { border-radius: 3px; }
  .small .chip {
    height: 14px;
    padding: 0 4px;
    gap: 4px;
    font-size: var(--type-micro-size); /* small: image chip (views under 480 px) */
  }
  .small .score { font-size: var(--type-micro-size); /* small: image chip */ }
  .score {
    font-variant-numeric: tabular-nums;
    font-size: var(--type-micro-size); /* small: image chip (the score after the name) */
    opacity: 0.8;
  }
`;

/** Removes `src` on unmount so detached `<img>` elements cancel in-flight fetches (stress s1-datasets-2). */
export function cancelOnRemove(el: HTMLImageElement): void {
  onCleanup(() => el.removeAttribute('src'));
}
