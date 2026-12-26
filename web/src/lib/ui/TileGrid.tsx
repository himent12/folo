/** Virtualised grid of image tiles over window scroll with roving focus and directional overscan. */
import { batch, computed, css, effect, For, Index, signal, tick, untrack } from 'fw';
import { offAll, on } from './internal';

export type Density = 's' | 'm' | 'l';

export function dominantAspect(images: Iterable<{ width: number; height: number } | undefined>): number {
  const seen = new Map<number, number>();
  for (const im of images) {
    if (!im?.width || !im.height) continue;
    const a = Math.round((im.width / im.height) * 100) / 100;
    seen.set(a, (seen.get(a) ?? 0) + 1);
  }
  let best = 4 / 3, n = 0;
  for (const [a, c] of seen) if (c > n) [best, n] = [a, c];
  return Math.min(16 / 9, Math.max(3 / 4, best));
}

export interface TileGridProps {
  total: number; density: Density; aspect: number; label: (i: number) => string; onopen: (i: number) => void;
  onrange?: (lo: number, hi: number, visLo: number, visHi: number) => void; toolbar: string;
  tile: (i: () => number, inView: () => boolean, scrollSeq: () => number) => JSX.Element;
  directional?: boolean; reveal?: { i: number } | null;
}

const MIN = { s: 112, m: 172, l: 248 } as const, GAP = 8;

export default function TileGrid(props: TileGridProps) {
  let el: HTMLDivElement | undefined, toolbarEl: Element | null = null, toolbarSel = '';
  let lastScrollY = typeof window !== 'undefined' ? window.scrollY : 0;
  let scrolledDuringResize = false, moveScrollY: number | null = null;
  const width = signal(0), top = signal(0), head = signal(0), vh = signal(800), focusIdx = signal(0), scrollDir = signal<-1 | 0 | 1>(0), scrollSeq = signal(0);

  const safeAspect = computed(() => (Number.isFinite(props.aspect) && props.aspect > 0 ? Math.max(0.1, props.aspect) : 4 / 3));
  const cols = computed(() => Math.max(1, Math.floor((width.get() + GAP) / (MIN[props.density] + GAP))));
  const cellW = computed(() => (width.get() ? (width.get() - GAP * (cols.get() - 1)) / cols.get() : MIN[props.density]));
  const cellH = computed(() => Math.max(1, Math.round(cellW.get() / safeAspect.get())));
  const rowH = computed(() => cellH.get() + GAP);
  const rows = computed(() => Math.ceil(props.total / cols.get()));
  // If only the gap below a row clears the sticky toolbar, the tiles are already hidden.
  const viewFirst = computed(() => Math.max(0, Math.floor((head.get() - top.get() + GAP) / rowH.get())));
  const viewLast = computed(() => Math.min(rows.get(), Math.ceil((vh.get() - top.get()) / rowH.get())));
  const overscan = (dir: -1 | 1) => (!props.directional ? 2 : scrollDir.get() === dir ? 3 : scrollDir.get() === -dir ? 1 : 2);
  const first = computed(() => Math.max(0, viewFirst.get() - overscan(-1)));
  const last = computed(() => Math.min(rows.get(), viewLast.get() + overscan(1)));
  const visible = computed(() => Array.from({ length: Math.max(0, last.get() - first.get()) }, (_, k) => first.get() + k));
  const tabIdx = computed(() => {
    const f = focusIdx.get(), c = cols.get();
    return f < props.total && f >= first.get() * c && f < last.get() * c ? f : Math.min(Math.max(0, props.total - 1), Math.min(rows.get(), viewFirst.get()) * c);
  });

  function resolveToolbar(): Element | null {
    const sel = props.toolbar;
    if (!toolbarEl || !toolbarEl.isConnected || toolbarSel !== sel) (toolbarSel = sel, toolbarEl = sel ? document.querySelector(sel) : null);
    return toolbarEl;
  }

  function measure(fromScroll = false, userScroll = fromScroll) {
    if (!el) return;
    const nextWidth = el.clientWidth, nextTop = el.getBoundingClientRect().top, nextScrollY = window.scrollY;
    const tb = resolveToolbar(), nextHead = tb ? Math.max(0, tb.getBoundingClientRect().bottom) : 0, nextVh = window.innerHeight;
    const fromMove = userScroll && moveScrollY !== null && nextScrollY !== lastScrollY && Math.abs(nextScrollY - moveScrollY) <= 2;
    if (userScroll || !fromScroll) moveScrollY = null;
    // Mobile browser chrome can resize viewport height in the same frame as a user scroll.
    scrolledDuringResize = userScroll && !fromMove && nextWidth === width.peek() && nextVh !== vh.peek()
      && (nextScrollY !== lastScrollY || nextTop !== top.peek());
    batch(() => {
      if (fromScroll) {
        const dy = nextScrollY - lastScrollY;
        const dir = dy > 0 || (dy === 0 && nextTop < top.peek()) ? 1 : dy < 0 || (dy === 0 && nextTop > top.peek()) ? -1 : 0;
        if (dir) (scrollDir.set(dir), scrollSeq.set((n) => n + 1));
      }
      lastScrollY = nextScrollY;
      width.set(nextWidth); top.set(nextTop); head.set(nextHead); vh.set(nextVh);
    });
  }

  effect(() => {
    let raf = 0, sawScroll = false, disposed = false;
    const schedule = (isScroll: boolean) => {
      if (disposed) return;
      const firstScrollInFrame = isScroll && !sawScroll;
      if (isScroll) sawScroll = true;
      if (typeof requestAnimationFrame === 'undefined') { const s = sawScroll; sawScroll = false; return measure(s); }
      if (!raf) raf = requestAnimationFrame(() => { const s = sawScroll; raf = 0; sawScroll = false; if (!disposed) measure(s); });
      if (firstScrollInFrame) scrollSeq.set((n) => n + 1);
    };
    const ro = typeof ResizeObserver === 'undefined' || !el ? null : new ResizeObserver(() => el && el.clientWidth !== width.peek() && schedule(false));
    measure(false);
    if (el) ro?.observe(el);
    const off = offAll([on(window, 'scroll', () => schedule(true), { passive: true }), on(window, 'resize', () => schedule(false))]);
    return () => {
      disposed = true;
      if (raf && typeof cancelAnimationFrame !== 'undefined') cancelAnimationFrame(raf);
      raf = 0; ro?.disconnect(); off();
    };
  });

  effect(() => { void cols.get(); void props.total; void props.density; untrack(() => (scrollDir.set(0), measure(false))); });

  let lastRange: [number, number, number, number, TileGridProps['onrange']] | null = null;
  effect(() => {
    const c = cols.get(), total = props.total, lo = Math.min(total, first.get() * c), hi = Math.min(total, Math.max(lo, last.get() * c));
    const visLo = Math.min(total, Math.max(lo, viewFirst.get() * c)), visHi = Math.min(hi, Math.max(visLo, Math.max(0, viewLast.get()) * c)), cb = props.onrange;
    if (lastRange && lastRange[0] === lo && lastRange[1] === hi && lastRange[2] === visLo && lastRange[3] === visHi && lastRange[4] === cb) return;
    lastRange = [lo, hi, visLo, visHi, cb];
    cb?.(lo, hi, visLo, visHi);
  });

  const cellAt = (i: number) => el?.querySelector<HTMLElement>(`[data-i="${i}"]`);

  async function moveTo(i: number) {
    if (!el || !props.total) return;
    const j = Math.max(0, Math.min(props.total - 1, i));
    focusIdx.set(j);
    const rowTop = el.getBoundingClientRect().top + window.scrollY + Math.floor(j / cols.peek()) * rowH.peek();
    const tb = resolveToolbar(), minTop = (tb ? tb.getBoundingClientRect().bottom : 48) + 8, foot = window.innerHeight - (window.innerWidth < 768 ? 72 : 8);
    let targetY: number | null = null;
    if (rowTop - window.scrollY < minTop) targetY = rowTop - minTop;
    else if (rowTop + cellH.peek() - window.scrollY > foot) targetY = rowTop + cellH.peek() - foot;
    if (targetY !== null) {
      const prevY = window.scrollY;
      window.scrollTo({ top: targetY });
      const clamped = Math.max(0, targetY);
      moveScrollY = window.scrollY === prevY && clamped !== prevY ? clamped : null;
      measure(true, false);
    }
    await tick();
    cellAt(j)?.focus({ preventScroll: true });
  }
  // A narrower grid can reuse the focused cell. A shorter viewport can remove its row.
  // Preserve the image in either case, but only scroll to a previously visible tile.
  let refocus: { cell: HTMLElement; i: number; reveal: boolean } | undefined;
  effect.pre(() => {
    void cols.get(); void rowH.get(); void vh.get();
    const skipReveal = scrolledDuringResize;
    scrolledDuringResize = false;
    const cell = document.activeElement, i = focusIdx.peek();
    if (!(cell instanceof HTMLElement) || !cell.matches('[role="gridcell"]') || !el?.contains(cell)) return;
    const reveal = !skipReveal && !!lastRange && i >= lastRange[2] && i < lastRange[3];
    refocus = { cell, i, reveal };
  });
  effect(() => {
    void cols.get(); void rowH.get(); void vh.get();
    if (!refocus) return;
    const { cell, i, reveal } = refocus;
    refocus = undefined;
    if (document.activeElement !== document.body && document.activeElement !== cell) return;
    if (reveal) return untrack(() => void moveTo(i));
    const target = cellAt(i);
    if (target) target.focus({ preventScroll: true });
    else cell.blur(); // The old node may now represent a different image.
  });
  effect(() => { if (props.reveal) untrack(() => void moveTo(props.reveal!.i)); });

  function onkeydown(e: KeyboardEvent) {
    const c = cols.peek(), page = Math.max(1, Math.floor((window.innerHeight - 160) / rowH.peek())) * c;
    const delta: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: c, ArrowUp: -c, PageDown: page, PageUp: -page };
    if (Object.hasOwn(delta, e.key)) (e.preventDefault(), void moveTo(focusIdx.peek() + delta[e.key]!));
    else if (e.key === 'Home' || e.key === 'End') (e.preventDefault(), void moveTo(e.key === 'Home' ? 0 : props.total - 1));
    else if (e.key === 'Enter' || e.key === ' ') (e.preventDefault(), props.onopen(focusIdx.peek()));
  }

  const cellsOf = (r: () => number) => Array.from({ length: Math.max(0, Math.min(cols.get(), props.total - r() * cols.get())) });
  const readScrollSeq = () => scrollSeq.get();

  return (
    <div class={`grid d-${props.density}`} ref={(e) => (el = e)} style:height={`${rows.get() * rowH.get() - (rows.get() ? GAP : 0)}px`} role="grid" aria-label="Images" aria-rowcount={rows.get()} aria-colcount={cols.get()} tabindex={-1} onkeydown={onkeydown}>
      <For each={visible.get()}>
        {(r) => {
          const inView = () => r() >= viewFirst.get() && r() < viewLast.get();
          return (
            <div class="row" role="row" aria-rowindex={r() + 1} style:top={`${r() * rowH.get()}px`} style:height={`${cellH.get()}px`} style:gap={`${GAP}px`}>
              <Index each={cellsOf(r)}>
                {(_, c) => {
                  const i = () => r() * cols.get() + c;
                  return (
                    <div class="cell" role="gridcell" data-i={i()} tabindex={i() === tabIdx.get() ? 0 : -1} aria-colindex={c + 1} aria-label={props.label(i())} style:width={`${cellW.get()}px`} onfocus={() => focusIdx.set(i())} onclick={() => props.onopen(i())}>
                      {props.tile(i, inView, readScrollSeq)}
                    </div>
                  );
                }}
              </Index>
            </div>
          );
        }}
      </For>
    </div>
  );
}

css`
  .grid { position: relative; width: 100%; contain: layout; }
  .grid:focus { outline: none; }
  .row { position: absolute; left: 0; right: 0; display: flex; contain: layout style; }
  .cell { position: relative; flex-shrink: 0; height: 100%; border-radius: var(--radius-md); overflow: hidden; contain: layout style; cursor: zoom-in; background: var(--bg-inset); box-shadow: inset 0 0 0 1px var(--line-subtle); }
  .d-s .cell { border-radius: var(--radius-sm); }
  .cell::after { content: ''; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px var(--line-subtle); pointer-events: none; transition: box-shadow var(--dur-fast) var(--ease-standard); }
  .cell:hover::after { box-shadow: inset 0 0 0 1px var(--line-strong); }
  .cell:focus-visible { outline-offset: 1px; border-radius: var(--radius-md); }
  @media (hover: none) { .cell { cursor: pointer; } }
`;
