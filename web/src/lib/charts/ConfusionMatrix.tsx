// Row-normalised confusion matrix with sequential luminance ramp, keyboard grid navigation, reveal API, and paged phone overview.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import ChevronsLeft from '$icons/chevrons-left';
import ChevronsRight from '$icons/chevrons-right';
import { computed, createUniqueId, css, defaults, effect, Index, onCleanup, signal, tick } from 'fw';
import { classColor } from '$lib/design/tokens';
import { prefs } from '$lib/prefs';
import { FLOOR, rampShare, sharePct } from './confusionInk';
import { rampFlip } from './rampInk';
import { canDismissChartOnEscape } from './pin';

export interface OverviewGeometry { cell: number; gap: number; size: number; }
/** Imperative API exposed via the `expose` prop. */
export interface ConfusionMatrixApi { reveal(r: number, c: number, block?: ScrollLogicalPosition): void; }
export interface ConfusionMatrixProps {
  classes: string[];
  matrix: number[][];
  label?: string;
  minCell?: number;
  maxCell?: number;
  scale?: boolean;
  values?: 'share' | 'count';
  classIds?: number[];
  /** Correct matches in the original classes combined into the synthetic (-1) row. */
  groupedCorrect?: number;
  expose?: (api: ConfusionMatrixApi) => void;
}

/** Fits an n×n overview thumbnail inside `maxSize` px (cells clamped to [minCell, 20]). */
export function overviewGeometry(n: number, maxSize = 168, minCell = 6): OverviewGeometry {
  const gap = 1, k = Math.max(1, n), cell = Math.max(minCell, Math.min(20, Math.floor((maxSize + gap) / k) - gap));
  return { cell, gap, size: k * cell + (k - 1) * gap };
}
/** Maps a thumbnail coordinate (px) to its `{ r, c }` cell, or null outside bounds. */
export const overviewHit = (px: number, py: number, g: OverviewGeometry, n: number) =>
  n < 1 || px < 0 || py < 0 || px >= g.size || py >= g.size ? null : { r: Math.min(n - 1, Math.floor(py / (g.cell + g.gap))), c: Math.min(n - 1, Math.floor(px / (g.cell + g.gap))) };
/** Left edge and width (px) of the overview band covering 1-based columns `first..last`. */
export const overviewWindow = (first: number, last: number, g: OverviewGeometry) => ({ x: (first - 1) * (g.cell + g.gap), w: (last - first + 1) * (g.cell + g.gap) - g.gap });
/** Whole columns per page and exact cell width when a matrix overflows `width`; null if all columns fit. */
export function pageFit(width: number, head: number, minCell: number, gap: number, n: number): { cols: number; cell: number } | null {
  const room = width - head, cols = Math.max(1, Math.floor(room / (minCell + gap)));
  return cols >= n ? null : { cols, cell: Math.floor((room / cols - gap) * 100) / 100 };
}
/** 1-based inclusive column range visible at `scrollLeft` for `cols`-wide pages of `step` px. */
export function pageRange(scrollLeft: number, step: number, cols: number, n: number): { first: number; last: number } {
  const first = Math.min(Math.max(1, n - cols + 1), Math.max(1, Math.round(scrollLeft / step) + 1));
  return { first, last: Math.min(n, first + cols - 1) };
}

type At = { r: number; c: number };
const HEAD = 98;
const countText = (n: number) => (n < 1000 ? String(n) : n < 9950 ? `${(n / 1000).toFixed(1)}k` : `${Math.round(n / 1000)}k`);

/** Accessible confusion matrix grid with stepped luminance shading, roving tabindex, and horizontal column paging. */
export default function ConfusionMatrix(props: ConfusionMatrixProps) {
  const p = defaults(props, { label: 'Confusion matrix', maxCell: 72, scale: false });
  const flip = computed(() => rampFlip(prefs.activeTheme));
  const theme = computed(() => prefs.resolvedTheme), uid = createUniqueId();
  const hovered = signal<At | null>(null), pinned = signal<At | null>(null), focus = signal<At>({ r: 0, c: 0 });
  const moreRight = signal(false), range = signal<{ first: number; last: number } | null>(null), fit = signal<{ cols: number; cell: number } | null>(null);
  const readoutH = signal(0), headerH = signal(0);
  let root!: HTMLDivElement, header!: HTMLDivElement, restoreFocus = false, scrollRaf = 0;

  const fixed = computed(() => p.minCell !== undefined);
  const names = computed(() => [...p.classes, 'background']), n = computed(() => names.get().length);
  const inBounds = (at: At | null) => (at && at.r >= 0 && at.r < n.get() && at.c >= 0 && at.c < n.get() ? at : null);
  const activeHovered = computed(() => inBounds(hovered.get())), activePinned = computed(() => inBounds(pinned.get()));

  effect.pre(() => {
    const max = Math.max(0, n.get() - 1), f = focus.peek();
    if (f.r > max || f.c > max) {
      const active = typeof document !== 'undefined' ? document.activeElement : null;
      if (root && active && root.contains(active)) restoreFocus = true;
      focus.set({ r: Math.min(f.r, max), c: Math.min(f.c, max) });
    }
  });
  effect(() => {
    const max = Math.max(0, n.get() - 1), h = hovered.peek(), pin = pinned.peek();
    if (h && (h.r > max || h.c > max)) hovered.set(null);
    if (pin && (pin.r > max || pin.c > max)) pinned.set(null);
    if (!restoreFocus) return;
    restoreFocus = false;
    const active = typeof document !== 'undefined' ? document.activeElement : null;
    if (active && active !== document.body && !root?.contains(active)) return;
    const f = focus.peek();
    root?.querySelector<HTMLElement>(`[data-r="${f.r}"][data-c="${f.c}"]`)?.focus({ preventScroll: true });
  });

  const rowSums = computed(() => p.matrix.map((row) => row.reduce((a, b) => a + b, 0)));
  const norm = (r: number, c: number) => { const s = rowSums.get()[r] ?? 0; return s ? (p.matrix[r]?.[c] ?? 0) / s : 0; };
  const cells = computed(() => {
    const t = theme.get(), cutoff = flip.get(), nm = names.get(), sums = rowSums.get();
    return nm.map((rname, r) => nm.map((cname, c) => {
      const count = p.matrix[r]?.[c] ?? 0, v = norm(r, c), share = sharePct(v), s = rampShare(v, t);
      const total = (sums[r] ?? 0).toLocaleString('en-US') + (r !== nm.length - 1 ? '' : sums[r] === 1 ? ' false detection' : ' false detections');
      const tally = `${count.toLocaleString('en-US')} of ${total}`;
      const breakdown = r === c && p.classIds?.[r] === -1 && p.groupedCorrect != null
        ? `${p.groupedCorrect.toLocaleString('en-US')} correct · ${(count - p.groupedCorrect).toLocaleString('en-US')} confused with another grouped class`
        : '';
      return {
        zero: !count, v, t: p.values === 'count' ? countText(count) : share, hi: s > cutoff, s,
        tally, breakdown, percent: `${share || '0'}%`,
        label: r === nm.length - 1 && c === nm.length - 1 ? 'Background to background, not applicable'
          : `${r === nm.length - 1 ? `False detection of ${cname}` : c === nm.length - 1 ? `${rname} missed` : `${rname} predicted as ${cname}`}: ${tally}, ${share || '0'}%${breakdown ? '. ' + breakdown : ''}`,
      };
    }));
  });

  function measure() {
    const min = parseFloat(getComputedStyle(root).getPropertyValue('--min-cell')) || p.minCell || 22;
    const next = pageFit(root.clientWidth, HEAD, min, 2, n.peek()), cur = fit.peek();
    if (next?.cols !== cur?.cols || next?.cell !== cur?.cell) fit.set(next);
  }
  function measureScroll() {
    if (!root || !root.isConnected) return;
    header.scrollLeft = root.scrollLeft;
    const f = fit.peek();
    if (!f) return (moreRight.set(root.scrollLeft + root.clientWidth < root.scrollWidth - 1), range.set(null));
    const count = n.peek(), step = f.cell + 2, next = pageRange(root.scrollLeft, step, f.cols, count), cur = range.peek();
    moreRight.set(false);
    if (!cur || cur.first !== next.first || cur.last !== next.last) {
      range.set(next);
      // After paging, Tab enters a visible cell instead of scrolling back to
      // the old column. Never move an already-focused cell during a pan.
      const at = focus.peek();
      if (!root.contains(document.activeElement) && (at.c < next.first - 1 || at.c >= next.last)) {
        focus.set({ r: at.r, c: next.first - 1 });
      }
    }
  }
  onCleanup(() => scrollRaf && cancelAnimationFrame(scrollRaf));
  const onscroll = () => {
    header.scrollLeft = root.scrollLeft;
    if (!scrollRaf) scrollRaf = requestAnimationFrame(() => ((scrollRaf = 0), measureScroll()));
  };
  const behavior = (): ScrollBehavior => (matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth');
  function scrollColumns(left: number) {
    // Commit the page and its Tab stop together. An animated jump would
    // temporarily move the stop onto columns that are passing through.
    root.scrollTo({ left, behavior: 'instant' });
    measureScroll();
  }
  const page = (dir: 1 | -1) => {
    const f = fit.peek(), r = range.peek();
    if (!f || !r || (dir < 0 ? r.first <= 1 : r.last >= n.peek())) return;
    scrollColumns(Math.max(0, (r.first - 1 + dir * f.cols) * (f.cell + 2)));
  };
  const toEdge = (dir: 1 | -1) => {
    focus.set({ r: focus.peek().r, c: dir > 0 ? n.peek() - 1 : 0 });
    scrollColumns(dir > 0 ? root.scrollWidth : 0);
  };
  const activate = (at: At) => { focus.set(at); hovered.set(at); pinned.set(at); };
  props.expose?.({
    reveal(r: number, c: number, block: ScrollLogicalPosition = 'center') {
      const cell = root?.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`);
      if (!cell) return;
      activate({ r, c });
      cell.focus({ preventScroll: true });
      cell.scrollIntoView({ block, inline: 'nearest', behavior: behavior() });
    },
  });

  effect(() => {
    if (!fixed.get()) return;
    void n.get();
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(root);
    return () => ro.disconnect();
  });
  effect(() => {
    if (!fixed.get()) return;
    void fit.get(); void n.get();
    let live = true;
    void tick().then(() => live && measureScroll());
    return () => (live = false);
  });

  function cellCoords(el: EventTarget | null): At | null {
    const node = el instanceof Element ? el : el instanceof Node ? el.parentElement : null;
    const cell = node?.closest<HTMLElement>('.cell[data-r][data-c]');
    if (!cell || !root?.contains(cell)) return null;
    const r = Number(cell.dataset.r), c = Number(cell.dataset.c);
    return Number.isInteger(r) && Number.isInteger(c) ? { r, c } : null;
  }
  // Scrolling a cell under a stationary pointer fires pointerover. Only
  // actual movement or a click may override the keyboard's pinned reading.
  let pointerX = NaN, pointerY = NaN;
  const rememberPointer = (e: PointerEvent) => { pointerX = e.clientX; pointerY = e.clientY; };
  const onpointermove = (e: PointerEvent) => {
    if (e.pointerType === 'touch' || (e.clientX === pointerX && e.clientY === pointerY)) return;
    rememberPointer(e);
    const at = cellCoords(e.target), old = hovered.peek();
    if (at && (at.r !== old?.r || at.c !== old.c)) hovered.set(at);
  };
  const onpointerout = (e: PointerEvent) => { if (cellCoords(e.target) && !cellCoords(e.relatedTarget)) hovered.set(pinned.peek()); };
  const onfocusin = (e: FocusEvent) => { const at = cellCoords(e.target); if (at) activate(at); };
  const onfocusout = (e: FocusEvent) => { if (cellCoords(e.target) && !cellCoords(e.relatedTarget)) (hovered.set(null), pinned.set(null)); };
  const onclick = (e: MouseEvent) => { const at = cellCoords(e.target); if (at) activate(at); };

  function onkeydown(e: KeyboardEvent) {
    if (e.defaultPrevented || e.altKey) return;
    const max = n.peek() - 1, mod = e.ctrlKey || e.metaKey;
    let { r, c } = focus.peek();
    if (e.key === 'Escape') {
      if ((pinned.peek() === null && hovered.peek() === null) || !canDismissChartOnEscape(e)) return;
      return (e.preventDefault(), pinned.set(null), hovered.set(null));
    }
    if (!mod && e.key === 'ArrowRight') c = Math.min(max, c + 1);
    else if (!mod && e.key === 'ArrowLeft') c = Math.max(0, c - 1);
    else if (!mod && e.key === 'ArrowDown') r = Math.min(max, r + 1);
    else if (!mod && e.key === 'ArrowUp') r = Math.max(0, r - 1);
    else if (e.key === 'Home') (c = 0, mod && (r = 0));
    else if (e.key === 'End') (c = max, mod && (r = max));
    else return;
    e.preventDefault();
    const at = { r, c };
    focus.set(at);
    const next = root.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`);
    if (next) {
      if (document.activeElement === next) activate(at);
      else next.focus({ preventScroll: true });
      next.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
  }

  const dotColor = (i: number) => { const id = i < p.classes.length ? (p.classIds?.[i] ?? i) : -1; return id >= 0 ? classColor(id) : 'var(--text-tertiary)'; };
  const geo = computed(() => overviewGeometry(n.get(), 44, 2));
  const band = computed(() => (range.get() ? overviewWindow(range.get()!.first, range.get()!.last, geo.get()) : null));

  function onmap(e: MouseEvent) {
    const rect = (e.currentTarget as SVGElement).getBoundingClientRect();
    const hit = overviewHit(e.clientX - rect.left, e.clientY - rect.top, geo.peek(), n.peek());
    const cell = hit && root?.querySelector<HTMLElement>(`[data-r="0"][data-c="${hit.c}"]`);
    if (!cell) return;
    const box = root.getBoundingClientRect(), at = cell.getBoundingClientRect();
    root.scrollTo({ left: root.scrollLeft + at.left - box.left - (box.width - at.width) / 2, behavior: behavior() });
  }

  const reading = computed(() => {
    const at = activeHovered.get();
    return at && cells.get()[at.r]?.[at.c];
  });
  const readout = () => (
    <p class="readout" class:faint={!activeHovered.get()} class:tracker={fixed.get()} id={`${uid}-readout`} bind:offsetHeight={readoutH}>
      {activeHovered.get() ? (
        activeHovered.get()!.r === n.get() - 1 && activeHovered.get()!.c === n.get() - 1 ?
          'Background to background · not applicable' :
        <>
          {activeHovered.get()!.r === n.get() - 1 ? <>False detection of <b>{names.get()[activeHovered.get()!.c]}</b></> :
            activeHovered.get()!.c === n.get() - 1 ? <><b>{names.get()[activeHovered.get()!.r]}</b> missed</> :
            <><b>{names.get()[activeHovered.get()!.r]}</b> predicted as <b>{names.get()[activeHovered.get()!.c]}</b></>}:{' '}
          <span class="num measure">{reading.get()?.tally} ({reading.get()?.percent})</span>
          {reading.get()?.breakdown ? <span class="num breakdown">{reading.get()!.breakdown}</span> : null}
        </>
      ) : range.get() ? 'Tap a cell for its counts.' : 'Hover, tap or arrow through the cells for counts.'}
    </p>
  );

  const cellAt = (r: number, c: number) => {
    const cell = () => cells.get()[r]?.[c];
    const on = () => { const h = activeHovered.get(); return !!h && (h.r === r || h.c === c); };
    return (
      <div
        class="cell"
        class:zero={!!cell()?.zero}
        class:hl={on()}
        class:pin={activePinned.get() !== null && activePinned.get()!.r === r && activePinned.get()!.c === c}
        role="gridcell"
        tabindex={focus.get().r === r && focus.get().c === c ? 0 : -1}
        data-r={r}
        data-c={c}
        aria-label={cell()?.label}
        style={{ '--s': cell()?.s }}
      >
        {(cell()?.v ?? 0) > 0 ? (
          <>
            <span class="v" class:hi={cell()!.hi} class:long={cell()!.t.length > 2} class:longer={cell()!.t.length > 3} aria-hidden="true">{cell()!.t}</span>
            <i class="mark" class:hi={cell()!.hi} aria-hidden="true"></i>
          </>
        ) : null}
      </div>
    );
  };

  return (
    <>
      {range.get() && band.get() ? (
        <div class="ov">
          <svg class="ov-map" width={geo.get().size} height={geo.get().size} viewBox={`0 0 ${geo.get().size} ${geo.get().size}`} aria-hidden="true" onclick={onmap}>
            <Index each={names.get()}>
              {(_, r) => (
                <Index each={names.get()}>
                  {(_c, c) => (
                    <rect class="ov-cell" class:zero={!p.matrix[r]?.[c]} x={c * (geo.get().cell + geo.get().gap)} y={r * (geo.get().cell + geo.get().gap)} width={geo.get().cell} height={geo.get().cell} rx="1" style={{ '--s': cells.get()[r]?.[c]?.s }} />
                  )}
                </Index>
              )}
            </Index>
            <rect class="ov-band" x={band.get()!.x - 1.5} y="-1.5" width={band.get()!.w + 3} height={geo.get().size + 3} rx="2" />
            {activePinned.get() ? (
              <rect class="ov-pin" x={activePinned.get()!.c * (geo.get().cell + geo.get().gap) - 1} y={activePinned.get()!.r * (geo.get().cell + geo.get().gap) - 1} width={geo.get().cell + 2} height={geo.get().cell + 2} rx="2" />
            ) : null}
          </svg>
          <div class="ov-side">
            <div class="range num" role="group" aria-label="Columns in view">
              <button type="button" class="pg" aria-label="Previous columns" aria-disabled={range.get()!.first <= 1} onclick={() => page(-1)}><ChevronLeft size={16} aria-hidden="true" /></button>
              <span aria-live="polite"><span class="col-caption">Columns </span>{`${range.get()!.first}–${range.get()!.last} of ${n.get()}`}</span>
              <button type="button" class="pg" aria-label={`Next columns${range.get()!.last < n.get() ? ', up to background' : ''}`} aria-disabled={range.get()!.last >= n.get()} onclick={() => page(1)}><ChevronRight size={16} aria-hidden="true" /></button>
            </div>
            <button
              type="button" class="jump"
              aria-label={range.get()!.last < n.get() ? 'Jump to the background column (misses)' : 'First columns'}
              onclick={() => toEdge(range.get()!.last < n.get() ? 1 : -1)}
            >
              {range.get()!.last < n.get() ? <>Background<ChevronsRight size={14} aria-hidden="true" /></> : <><ChevronsLeft size={14} aria-hidden="true" />First columns</>}
            </button>
          </div>
        </div>
      ) : null}
      {fixed.get() ? readout() : null}
      <div
        class="matrix"
        class:fixed={fixed.get()}
        class:paged={!!fit.get()}
        style={{ '--readout-h': `${readoutH.get()}px`, '--header-h': `${headerH.get()}px`, '--fit': fit.get() ? `${fit.get()!.cell}px` : undefined, '--n': n.get(), '--min-cell': p.minCell !== undefined ? `${p.minCell}px` : undefined, '--max-cell': `${p.maxCell}px` }}
        role="grid"
        aria-label={p.label}
        aria-describedby={`${uid}-readout`}
      >
        <div class="tracks headers" role="row" data-scrolls={fit.get() ? true : undefined}
          ref={(el) => (header = el)} bind:offsetHeight={headerH}>
          <div class="corner" role="columnheader"><span>Predicted →</span><span>True ↓</span></div>
          <Index each={names.get()}>{(name, c) => <div class="colhead" role="columnheader" title={name()}><span class="dot" style:background={dotColor(c)}></span><span class="lbl">{name()}</span></div>}</Index>
        </div>
        <div class="tracks cm" data-scrolls={fit.get() ? true : undefined} class:more-r={moreRight.get()}
          ref={(e) => (root = e)}
          onkeydown={onkeydown}
          onscroll={onscroll}
          onpointerdown={rememberPointer}
          onpointermove={onpointermove}
          onpointerout={onpointerout}
          onfocusin={onfocusin}
          onfocusout={onfocusout}
          onclick={onclick}
        >
          <Index each={names.get()}>
            {(rname, r) => (
              <div class="row" role="row">
                <div class="rowhead" role="rowheader" title={rname()}><span class="dot" style:background={dotColor(r)}></span><span class="lbl">{rname()}</span></div>
                <Index each={names.get()}>{(_c, c) => cellAt(r, c)}</Index>
              </div>
            )}
          </Index>
        </div>
      </div>
      {p.scale ? (
        <div class="scale" aria-hidden="true">
          <span class="scale-name">Share of row total</span>
          <span class="ramp-key">
            <span class="none"></span>
            <Index each={[0.005, FLOOR[0], FLOOR[1]]}>{(v) => <span class="step" style={{ '--s': rampShare(v(), theme.get()) }}></span>}</Index>
            <span class="ramp" style={{ '--s0': rampShare(FLOOR[2], theme.get()), '--s1': rampShare(1, theme.get()) }}></span>
            <span class="tick none-t">None</span>
            <Index each={['<1%', '1%', '5%']}>{(t) => <span class="tick">{t()}</span>}</Index>
            <span class="tick ramp-ticks"><span>10%</span><span>100%</span></span>
          </span>
        </div>
      ) : null}
      {!fixed.get() ? readout() : null}
    </>
  );
}

css`
  .row { display: contents; }
  .matrix { min-width: 0; }
  .tracks { display: grid; grid-template-columns: minmax(64px, 96px) repeat(var(--n), minmax(22px, 1fr)); gap: 2px; font-size: var(--type-sm-size); line-height: var(--type-sm-line); overflow-x: auto; }
  .headers { overflow: hidden; margin-bottom: 2px; background: var(--bg-panel); }
  .fixed .headers { position: sticky; z-index: 2; top: calc(var(--size-topbar) + var(--pick-height, 0px) + var(--readout-h)); box-shadow: 0 2px 0 var(--bg-panel); }
  .fixed .tracks { grid-template-columns: 96px repeat(var(--n), minmax(var(--min-cell), var(--max-cell))); overscroll-behavior-x: contain; scroll-padding-inline: 98px 24px; }
  .paged .tracks { grid-template-columns: 96px repeat(var(--n), var(--fit)); }
  .paged .cm { scroll-snap-type: x mandatory; scroll-padding-inline: 98px 0; }
  .paged .cell[data-r='0'] { scroll-snap-align: start; }
  .paged .colhead .lbl { flex-shrink: 0; }
  .paged .cell { min-width: 0; }
  .cm.more-r { mask-image: linear-gradient(to left, transparent, #000 24px); }
  .fixed .corner, .fixed .rowhead { position: sticky; left: 0; z-index: 1; background: var(--bg-panel); box-shadow: 2px 0 0 var(--bg-panel); }
  .fixed .cell { min-width: var(--min-cell); }
  @media (pointer: coarse) { .matrix.fixed { --min-cell: 44px !important; } }
  .corner { display: flex; flex-direction: column; justify-content: flex-end; gap: 2px; color: var(--text-tertiary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); padding: 0 0 4px; white-space: nowrap; }
  .colhead { display: flex; flex-direction: column; align-items: center; justify-content: flex-end; gap: 4px; min-height: 64px; padding-bottom: 4px; color: var(--text-secondary); }
  .colhead .lbl { writing-mode: vertical-rl; transform: rotate(180deg); max-height: 72px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .rowhead { display: flex; align-items: center; gap: 6px; min-width: 0; color: var(--text-secondary); padding-right: 4px; }
  .rowhead .lbl { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .dot { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
  :global([data-theme='light']) .dot { box-shadow: inset 0 0 0 1px #0a0e1433; }
  .cell { aspect-ratio: 1; display: grid; place-items: center; border-radius: 3px; background: color-mix(in oklab, var(--text-primary) calc(var(--s) * 100%), var(--bg-panel)); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; color: var(--text-secondary); transition: box-shadow var(--dur-fast) var(--ease-standard); min-width: 22px; container-type: inline-size; }
  .mark { display: none; width: 4px; height: 4px; border-radius: 50%; background: currentColor; }
  @container (max-width: 19.98px) { .cell .v { display: none; } .cell .mark { display: block; } }
  @container (max-width: 27.98px) { .cell .v.long { display: none; } .cell .v.long + .mark { display: block; } }
  @container (max-width: 35.98px) { .cell .v.longer { display: none; } .cell .v.longer + .mark { display: block; } }
  .cell.zero { background: var(--bg-panel); box-shadow: inset 0 0 0 1px var(--line-subtle); }
  .cell.hl, .cell.zero.hl { box-shadow: inset 0 0 0 1px var(--line-strong); }
  .cell.pin:not(:focus-visible) { box-shadow: inset 0 0 0 2px var(--text-primary), inset 0 0 0 3px var(--bg-panel); }
  :global([data-theme='dark']) .cell :is(.v, .mark) { color: #ffffff; }
  :global([data-theme='dark']) .cell :is(.v, .mark).hi, :global([data-theme='light']) .cell :is(.v, .mark) { color: #000000; }
  :global([data-theme='light']) .cell :is(.v, .mark).hi { color: #ffffff; }
  .cell .v.hi { font-weight: var(--weight-medium); }
  .range { display: grid; grid-template-columns: 44px minmax(0, 1fr) 44px; align-items: center; gap: var(--space-1-5); text-align: center; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); white-space: nowrap; }
  .pg { display: grid; place-items: center; width: 44px; height: 44px; border-radius: var(--radius-md); color: var(--text-secondary); }
  .pg:focus-visible { outline-offset: -3px; }
  .pg:hover:not([aria-disabled='true']) { background: var(--bg-hover); color: var(--text-primary); }
  .pg[aria-disabled='true'] { cursor: default; color: var(--text-disabled); }
  .readout { margin-top: var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .ov { display: flex; align-items: center; gap: var(--space-2); container: matrix-nav / inline-size; margin-bottom: var(--space-3); }
  .readout.tracker {
    position: sticky; top: var(--size-topbar); z-index: 3; margin: 0; padding-block: var(--space-2);
    background: var(--bg-panel); border-bottom: 1px solid var(--line-subtle); overflow-wrap: anywhere;
  }
  .fixed .cell { scroll-margin-top: calc(var(--pick-height, 0px) + var(--readout-h) + var(--header-h) + 2px); }
  .matrix .cell:focus-visible { outline-offset: -3px; box-shadow: inset 0 0 0 4px var(--bg-panel); }
  @media (max-width: 767px) {
    .readout.tracker { top: calc(var(--size-topbar) + var(--pick-height, 0px)); min-height: calc(2 * var(--type-sm-line) + var(--space-4) + 1px); }
  }
  .measure { display: inline-block; max-width: 100%; white-space: normal; color: var(--text-primary); }
  .breakdown { display: block; }
  .jump { position: relative; display: inline-flex; align-items: center; gap: var(--space-1); justify-self: start; min-height: 28px; margin-left: calc(var(--space-2) * -1); padding: 0 var(--space-2); border-radius: var(--radius-sm); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .jump:hover { background: var(--bg-hover); }
  .jump::after { content: ''; position: absolute; inset: -8px 0; }
  @media (pointer: coarse) { .jump { min-height: 44px; } .jump::after { content: none; } }
  .ov-side { display: grid; grid-template-columns: 232px 120px; align-items: center; gap: 0 var(--space-2); min-width: 0; }
  .ov-side .jump { justify-self: stretch; justify-content: center; margin-left: 0; padding: 0 var(--space-1); }
  @container matrix-nav (max-width: 424px) {
    .ov-side { grid-template-columns: 1fr; flex: 1; }
    .ov-side .jump { min-height: 44px; }
    .ov-side .jump::after { content: none; }
  }
  @container matrix-nav (max-width: 292px) {
    .col-caption { display: block; }
  }
  .ov-map { display: block; overflow: visible; cursor: pointer; touch-action: manipulation; }
  .ov-cell { fill: color-mix(in oklab, var(--text-primary) calc(var(--s) * 100%), var(--bg-panel)); }
  .ov-cell.zero { fill: var(--bg-panel); stroke: var(--line-subtle); stroke-width: 1; }
  .ov-band { fill: none; stroke: var(--text-secondary); stroke-width: 1; }
  .ov-pin { fill: none; stroke: var(--accent-line); stroke-width: 2; }
  .readout b { color: var(--text-primary); font-weight: var(--weight-medium); }
  .num { font-variant-numeric: tabular-nums; }
  .scale { display: flex; flex-wrap: wrap; align-items: flex-start; gap: var(--space-1) var(--space-3); max-width: 440px; margin-top: var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .ramp-key { flex: 1 1 240px; display: grid; grid-template-columns: 48px 32px 32px 32px minmax(96px, 1fr); column-gap: 4px; row-gap: var(--space-1); padding-top: 4px; }
  .none, .step, .ramp { height: 8px; border-radius: 2px; }
  .none { width: 32px; background: var(--bg-panel); box-shadow: inset 0 0 0 1px var(--line-default); }
  .tick { white-space: nowrap; text-align: center; font-variant-numeric: tabular-nums; }
  .tick.none-t { width: 32px; }
  .step { background: color-mix(in oklab, var(--text-primary) calc(var(--s) * 100%), var(--bg-panel)); }
  .ramp { background: linear-gradient(to right in oklab, color-mix(in oklab, var(--text-primary) calc(var(--s0) * 100%), var(--bg-panel)), color-mix(in oklab, var(--text-primary) calc(var(--s1) * 100%), var(--bg-panel))); }
  .ramp-ticks { display: flex; justify-content: space-between; }
`;
