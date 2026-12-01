/** Full-size dataset image inspector with zoom/pan, box overlay toggle, keyboard stepping, and InspectorRail. */
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Maximize from '$icons/maximize';
import Minus from '$icons/minus';
import Plus from '$icons/plus';
import Scan from '$icons/scan';
import X from '$icons/x';
import { computed, css, cubicOut, effect, fly, Key, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { Box, DatasetImage as ImageInfo } from '$lib/api/types';
import { createRectCache } from '$lib/charts/rectCache';
import DatasetImage from '$lib/detect/DatasetImage';
import { count, num } from '$lib/format';
import Button from '$lib/ui/Button';
import { DialogStatus } from '$lib/ui/feedback';
import { rememberFocus } from '$lib/ui/focus';
import Kbd from '$lib/ui/Kbd';
import { motion } from '$lib/ui/motion';
import Spinner from '$lib/ui/Spinner';
import { tooltip } from '$lib/ui/tooltip';
import InspectorRail from './InspectorRail';
import { stem } from './health';
import type { ImagePager } from './pager';

export interface InspectorProps {
  pager: ImagePager;
  classes: readonly string[];
  imageId: string | null;
  only: ReadonlySet<number> | null;
  onnavigate: (id: string) => void;
  onclose: () => void;
  onmissing: (id: string) => void;
}

const PAN: Record<string, [number, number]> = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
const NO_BOXES: Box[] = [];
const CLICK_SLOP = 4;
const clampAxis = (t: number, d: number, v: number) => (d <= v ? (v - d) / 2 : Math.min(0, Math.max(v - d, t)));

export default function Inspector(props: InspectorProps) {
  const id = computed(() => props.imageId);
  let dialog!: HTMLDialogElement;
  const viewport = signal<HTMLDivElement>();
  const vw = signal(0);
  const vh = signal(0);
  const hovered = signal<number | null>(null);
  const selected = signal<number | null>(null);
  const showBoxes = signal(true);
  const statusNote = signal('');
  let noteSeq = 0;
  let unmounted = false;

  function announce(message: string) {
    const seq = ++noteSeq;
    if (statusNote.peek() === message) {
      statusNote.set('');
      queueMicrotask(() => !unmounted && seq === noteSeq && id.peek() && statusNote.set(message));
    } else statusNote.set(message);
  }
  function toggleBoxes() {
    const next = !showBoxes.peek();
    showBoxes.set(next);
    if (!next) hovered.set(null);
    announce(next ? 'Boxes shown.' : 'Boxes hidden.');
  }

  const idx = computed(() => {
    const i = id.get();
    return i ? props.pager.indexOf(i) : -1;
  });
  const img = computed(() => (idx.get() >= 0 ? props.pager.get(idx.get()) : undefined));
  const total = computed(() => props.pager.total ?? 0);

  let restore: (() => void) | null = null;
  let lastAnnouncedId: string | null = null;
  effect(() => {
    if (id.get() && !dialog.open) {
      restore = rememberFocus();
      dialog.showModal();
      dialog.focus();
    } else if (!id.get() && dialog.open) dialog.close();
  });

  effect(() => {
    const curId = id.get();
    if (!curId) {
      lastAnnouncedId = null;
      noteSeq++;
      untrack(() => statusNote.set(''));
      return;
    }
    const cur = img.get();
    const pos = idx.get();
    if (!cur || pos < 0) return;
    if (lastAnnouncedId !== null && lastAnnouncedId !== cur.id) {
      const boxes = count(cur.boxes.length, 'labelled box', 'labelled boxes');
      const hidden = untrack(() => !showBoxes.get());
      untrack(() => announce(`${stem(cur.file)}, image ${num(pos + 1)} of ${num(total.peek())}, ${boxes}${hidden ? ', boxes hidden' : ''}.`));
    }
    lastAnnouncedId = cur.id;
  });

  const status = new DialogStatus();
  effect(() => {
    void id.get();
    status.clear();
  });

  effect(() => {
    const want = id.get();
    const changed = props.pager.revision > 0 && props.pager.refreshed >= 0;
    if (!want || (!changed && untrack(() => props.pager.indexOf(want)) >= 0)) return;
    let live = true;
    void props.pager.find(want).then((i) => live && i < 0 && props.onmissing(want), () => {});
    return () => {
      live = false;
    };
  });

  // Prefetch neighbours and cancel unfinished prefetches on step/close.
  effect(() => {
    const at = idx.get();
    if (at < 0) return;
    props.pager.ensure(at - 1, at + 2);
    const ds = props.pager.datasetId;
    let live = true;
    const pre: HTMLImageElement[] = [];
    for (const j of [at + 1, at - 1]) {
      const n = untrack(() => props.pager.get(j));
      if (n) {
        void hub.api.imageUrl(ds, n.id).then((u) => {
          if (!live) return;
          const im = new Image();
          im.src = u;
          pre.push(im);
        }, () => {});
      }
    }
    return () => {
      live = false;
      for (const im of pre) if (!im.complete) im.removeAttribute('src');
    };
  });

  const stepDir = signal(0);
  let pendingIdx: number | null = null;
  let stepToken = 0;
  const clearPendingStep = () => {
    pendingIdx = null;
    stepToken++;
  };

  onCleanup(() => {
    unmounted = true;
    clearPendingStep();
    const r = restore;
    restore = null;
    if (dialog?.open) dialog.close();
    r?.();
  });

  effect(() => {
    void id.get();
    void props.pager;
    void props.pager.revision;
    clearPendingStep();
  });

  async function step(d: number) {
    const pager = props.pager;
    const openId = id.peek();
    const base = pendingIdx !== null ? pendingIdx : idx.peek();
    if (!openId || !dialog?.open || base < 0) return;
    const j = base + d;
    if (j < 0 || j >= total.peek()) return;
    pendingIdx = j;
    stepDir.set(Math.sign(j - idx.peek()) || d);
    const token = ++stepToken;
    const rev = pager.revision;
    if (j === idx.peek()) {
      pendingIdx = null;
      return;
    }
    try {
      const n = await pager.at(j);
      if (unmounted || !dialog?.open || token !== stepToken || props.pager !== pager || pager.revision !== rev || id.peek() !== openId) return;
      pendingIdx = null;
      if (n) props.onnavigate(n.id);
    } catch {
      if (token === stepToken) pendingIdx = null;
    }
  }

  // ---------- zoom & pan ----------
  const z = signal(1);
  const tx = signal(0);
  const ty = signal(0);
  const glide = signal(false);
  const dragging = signal(false);
  const touched = signal(false);

  const s0 = computed(() => {
    const im = img.get();
    return im && vw.get() && vh.get() ? Math.min(vw.get() / im.width, vh.get() / im.height) : 1;
  });
  const maxZ = computed(() => (img.get() ? Math.max(2, (8 / s0.get()) | 0) : 8));
  const dw = computed(() => (img.get() ? img.get()!.width * s0.get() * z.get() : 0));
  const dh = computed(() => (img.get() ? img.get()!.height * s0.get() * z.get() : 0));
  const x = computed(() => clampAxis(tx.get(), dw.get(), vw.get()));
  const y = computed(() => clampAxis(ty.get(), dh.get(), vh.get()));
  const zoomPct = computed(() => Math.round(s0.get() * z.get() * 100));
  const zoomLabel = computed(() => (z.get() <= 1.001 ? 'Fit' : `${zoomPct.get()}%`));

  const pointers = new Map<number, { x: number; y: number }>();
  let pinch: { d: number; mx: number; my: number } | null = null;
  let downOrigin: { id: number; x: number; y: number; moved: boolean; multi: boolean } | null = null;
  let justClickZoomed = false;
  let suppressDblclick = false;
  const resetClickZoom = () => {
    justClickZoomed = false;
    suppressDblclick = false;
  };

  effect(() => {
    void id.get();
    untrack(() => {
      z.set(1);
      hovered.set(null);
      selected.set(null);
      pointers.clear();
      pinch = null;
      downOrigin = null;
      resetClickZoom();
      dragging.set(false);
    });
  });

  function zoomAt(f: number, px = vw.peek() / 2, py = vh.peek() / 2, eased = true) {
    resetClickZoom();
    glide.set(eased);
    const zz = z.peek();
    const s = s0.peek();
    const nz = Math.min(maxZ.peek(), Math.max(1, zz * f));
    const ux = (px - x.peek()) / (s * zz);
    const uy = (py - y.peek()) / (s * zz);
    z.set(nz);
    tx.set(px - ux * s * nz);
    ty.set(py - uy * s * nz);
  }

  function fit() {
    resetClickZoom();
    glide.set(true);
    z.set(1);
  }

  function zoomToBox(b: Box) {
    if (!img.peek()) return;
    const w = vw.peek();
    const h = vh.peek();
    const s = s0.peek();
    const nz = Math.min(maxZ.peek(), Math.max(1, Math.min((w * 0.45) / (Math.max(8, b.x2 - b.x1) * s), (h * 0.45) / (Math.max(8, b.y2 - b.y1) * s))));
    glide.set(true);
    z.set(nz);
    tx.set(w / 2 - ((b.x1 + b.x2) / 2) * s * nz);
    ty.set(h / 2 - ((b.y1 + b.y2) / 2) * s * nz);
  }

  function pick(i: number) {
    const b = img.peek()?.boxes[i];
    if (!b) return;
    if (selected.peek() === i && showBoxes.peek()) {
      selected.set(null);
      fit();
      return;
    }
    selected.set(i);
    if (!showBoxes.peek()) showBoxes.set(true);
    zoomToBox(b);
  }

  let animating = false;
  const rectCache = createRectCache();
  effect(() => {
    void vw.get();
    void vh.get();
    rectCache.clear();
  });
  function local(e: { clientX: number; clientY: number }) {
    const v = viewport.peek()!;
    const running = animating || !!dialog?.getAnimations?.().some((a) => a.playState === 'running');
    const r = running ? v.getBoundingClientRect() : rectCache.get(v);
    return [e.clientX - r.left, e.clientY - r.top] as const;
  }

  effect(() => {
    const v = viewport.get();
    if (!v) return;
    const onwheel = (e: WheelEvent) => {
      e.preventDefault();
      touched.set(true);
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? vh.peek() : 1;
      const [px, py] = local(e);
      zoomAt(Math.exp(-e.deltaY * unit * (e.ctrlKey ? 0.01 : 0.002)), px, py, false);
    };
    const onAnim = (active: boolean) => () => {
      animating = active;
      rectCache.clear();
    };
    const onStart = onAnim(true);
    const onDone = onAnim(false);
    v.addEventListener('wheel', onwheel, { passive: false });
    dialog?.addEventListener('animationstart', onStart);
    dialog?.addEventListener('animationend', onDone);
    dialog?.addEventListener('animationcancel', onDone);
    return () => {
      v.removeEventListener('wheel', onwheel);
      dialog?.removeEventListener('animationstart', onStart);
      dialog?.removeEventListener('animationend', onDone);
      dialog?.removeEventListener('animationcancel', onDone);
    };
  });

  function pinchState() {
    const [a, b] = [...pointers.values()];
    return a && b ? { d: Math.hypot(a.x - b.x, a.y - b.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 } : null;
  }

  function onpointerdown(e: PointerEvent) {
    if (e.button !== 0 || (e.target instanceof Element && e.target.closest('button, a'))) return;
    if (pointers.size === 0) rectCache.clear();
    touched.set(true);
    viewport.peek()?.setPointerCapture?.(e.pointerId);
    const [px, py] = local(e);
    pointers.set(e.pointerId, { x: px, y: py });
    if (pointers.size === 1) downOrigin = { id: e.pointerId, x: px, y: py, moved: false, multi: false };
    else if (downOrigin) {
      downOrigin.multi = true;
      resetClickZoom();
    }
    pinch = pointers.size === 2 ? pinchState() : null;
    dragging.set(true);
    glide.set(false);
  }

  function onpointermove(e: PointerEvent) {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const [px, py] = local(e);
    pointers.set(e.pointerId, { x: px, y: py });
    if (downOrigin && downOrigin.id === e.pointerId && !downOrigin.moved && Math.hypot(px - downOrigin.x, py - downOrigin.y) > CLICK_SLOP) {
      downOrigin.moved = true;
      resetClickZoom();
    }
    if (pointers.size >= 2) {
      const now = pinchState();
      if (now && pinch && pinch.d > 0) {
        tx.set(x.peek() + (now.mx - pinch.mx));
        ty.set(y.peek() + (now.my - pinch.my));
        zoomAt(now.d / pinch.d, now.mx, now.my, false);
      }
      pinch = now;
    } else {
      tx.set(x.peek() + (px - prev.x));
      ty.set(y.peek() + (py - prev.y));
    }
  }

  function releasePointer(id: number, clearAll = false) {
    pointers.delete(id);
    pinch = pointers.size === 2 ? pinchState() : null;
    if (pointers.size === 0 || clearAll) {
      if (pointers.size === 0) dragging.set(false);
      downOrigin = null;
    }
  }

  function onpointerup(e: PointerEvent) {
    const [px, py] = local(e);
    const cleanClick =
      e.pointerType !== 'touch' && downOrigin !== null && downOrigin.id === e.pointerId &&
      !downOrigin.moved && !downOrigin.multi && pointers.size === 1 &&
      Math.hypot(px - downOrigin.x, py - downOrigin.y) <= CLICK_SLOP;
    releasePointer(e.pointerId);
    if (cleanClick && z.peek() <= 1.001 && img.peek()) {
      zoomAt(2.5, px, py);
      justClickZoomed = true;
      suppressDblclick = true;
    }
  }

  function onpointercancel(e: PointerEvent) {
    releasePointer(e.pointerId, true);
    resetClickZoom();
  }

  function ondblclick(e: MouseEvent) {
    if (e.target instanceof Element && e.target.closest('button, a')) return;
    if (suppressDblclick) return resetClickZoom();
    const [px, py] = local(e);
    if (z.peek() >= maxZ.peek() * 0.99) fit();
    else zoomAt(2.5, px, py);
  }

  function onviewportkey(e: KeyboardEvent) {
    const d = PAN[e.key];
    if (!d || !e.shiftKey || e.metaKey || e.ctrlKey || e.altKey) return;
    e.preventDefault();
    e.stopPropagation();
    glide.set(true);
    tx.set(x.peek() + d[0] * Math.max(24, vw.peek() / 10));
    ty.set(y.peek() + d[1] * Math.max(24, vh.peek() / 10));
  }

  function onkeydown(e: KeyboardEvent) {
    if (e.metaKey || e.ctrlKey || e.altKey || (e.shiftKey && e.key in PAN)) return;
    const k = e.key;
    if (k === 'j' || k === 'J' || k === 'ArrowRight') void step(1);
    else if (k === 'k' || k === 'K' || k === 'ArrowLeft') void step(-1);
    else if (k === '+' || k === '=') zoomAt(1.5);
    else if (k === '-' || k === '_') zoomAt(1 / 1.5);
    else if (k === '0') fit();
    else if (k === 'b' || k === 'B') toggleBoxes();
    else return;
    e.preventDefault();
    touched.set(true);
  }

  const toolBtn = (text: string, keys: string, icon: Parameters<typeof Button>[0]['icon'], label: string, onclick: () => void, disabled?: () => boolean) => (
    <span use:tooltip={{ text, keys }}>
      <Button variant="ghost" size="sm" icon={icon} aria-label={label} disabled={disabled?.()} onclick={onclick} />
    </span>
  );

  const boxesTool = () => (
    <span use:tooltip={{ text: showBoxes.get() ? 'Hide boxes' : 'Show boxes', keys: 'B' }}>
      <Button
        variant="ghost" size="sm" icon={Scan} class={showBoxes.get() ? 'boxes-on' : 'boxes-off'}
        aria-pressed={showBoxes.get()} aria-label="Show boxes" aria-keyshortcuts="B" onclick={toggleBoxes}
      />
    </span>
  );

  const zoomTools = () => (
    <div class="group" role="group" aria-label="Zoom">
      {toolBtn('Zoom out', '-', Minus, 'Zoom out', () => zoomAt(1 / 1.5), () => z.get() <= 1)}
      <button type="button" class="zoom num" onclick={fit} use:tooltip={{ text: 'Fit to view', keys: '0' }} aria-label={`Zoom ${zoomPct.get()}%. Fit to view`}>
        {zoomLabel.get()}
      </button>
      {toolBtn('Zoom in', '+', Plus, 'Zoom in', () => zoomAt(1.5), () => z.get() >= maxZ.get())}
      {toolBtn('Fit', '0', Maximize, 'Fit to view', fit)}
    </div>
  );

  let last: ImageInfo | undefined;
  const im = () => (last = img.get() ?? last)!;

  return (
    <dialog
      ref={(e) => (dialog = e)}
      tabindex={-1}
      class="insp"
      style={{ '--ar': img.get() ? im().width / im().height : undefined }}
      aria-label={img.get() ? `Image ${stem(im().file)}` : 'Image'}
      onclose={() => {
        if (unmounted) return;
        clearPendingStep();
        if (id.peek()) props.onclose();
        const r = restore;
        restore = null;
        r?.();
      }}
      onkeydown={onkeydown}
    >
      <header>
        <div class="title">
          {img.get() ? (
            <>
              <span class="file mono truncate" title={im().file}>{stem(im().file)}</span>
              <span class="split" title="Split">{im().split}<span class="split-word"> split</span></span>
            </>
          ) : (
            <span class="file faint">Loading…</span>
          )}
          {idx.get() >= 0 ? (
            <span class="pos num" aria-label={`Image ${num(idx.get() + 1)} of ${num(total.get())}`}>
              {num(idx.get() + 1)} <i>of</i> {num(total.get())}
            </span>
          ) : null}
        </div>
        <div class="tools">
          <div class="head-zoom">
            {boxesTool()}
            <span class="sep" aria-hidden="true"></span>
            {zoomTools()}
          </div>
          <span class="sep head-zoom" aria-hidden="true"></span>
          <div class="group" role="group" aria-label="Navigate">
            {toolBtn('Previous', 'K', ChevronLeft, 'Previous image', () => void step(-1), () => idx.get() <= 0)}
            {toolBtn('Next', 'J', ChevronRight, 'Next image', () => void step(1), () => idx.get() < 0 || idx.get() >= total.get() - 1)}
          </div>
          <span class="sep" aria-hidden="true"></span>
          {toolBtn('Close', 'Escape', X, 'Close', () => dialog.close())}
        </div>
      </header>

      <div class="body">
        <div
          class="viewport" class:zoomed={z.get() > 1} class:dragging={dragging.get()}
          ref={viewport} bind:clientWidth={vw} bind:clientHeight={vh}
          role="group" aria-roledescription="image viewer" tabindex={0} aria-describedby="insp-keys"
          aria-label={img.get() ? `${stem(im().file)} with ${count(im().boxes.length, 'labelled box', 'labelled boxes')}${showBoxes.get() ? '' : ' (boxes hidden)'}` : 'Loading image'}
          onkeydown={onviewportkey}
          onpointerenter={() => rectCache.clear()}
          onpointerleave={() => pointers.size === 0 && rectCache.clear()}
          onpointerdown={onpointerdown}
          onpointermove={onpointermove}
          onpointerup={onpointerup}
          onpointercancel={onpointercancel}
          onclick={(e) => {
            if (e.detail === 1) {
              if (justClickZoomed) justClickZoomed = false;
              else suppressDblclick = false;
            }
          }}
          ondblclick={ondblclick}
        >
          {img.get() ? (
            <Key when={im().id}>
              <div
                class="stage" class:glide={glide.get()}
                style:width={`${dw.get()}px`} style:height={`${dh.get()}px`}
                style:transform={`translate3d(${x.get()}px, ${y.get()}px, 0)`}
                in:fly={{ x: 16 * stepDir.get(), duration: motion(120), easing: cubicOut }}
              >
                <DatasetImage
                  datasetId={props.pager.datasetId} imageId={im().id} rev={props.pager.revisionOf(idx.get())}
                  width={im().width} height={im().height} boxes={showBoxes.get() ? im().boxes : NO_BOXES}
                  classes={props.classes} only={props.only} active={hovered.get()} selected={selected.get()}
                  onhover={(i) => hovered.set(i)} alt={stem(im().file)}
                />
              </div>
            </Key>
          ) : (
            <div class="loading"><Spinner /></div>
          )}
          <div class="hint" class:touched={touched.get()} aria-hidden="true">
            <span class="fine"><Kbd keys="J" subtle /><Kbd keys="K" subtle /> step</span>
            <span class="fine"><Kbd keys="B" subtle /> boxes</span>
            <span class="fine">click or scroll to zoom · drag or <Kbd keys="Shift" subtle /> arrows to pan</span>
            <span class="touch">Pinch to zoom · drag to pan</span>
          </div>
        </div>
        <p id="insp-keys" class="sr-only">
          Left and right arrows, or J and K: previous and next image. Shift and arrows: pan. Click, double-click, or plus and
          minus: zoom. 0: fit the whole image. B: show or hide boxes.
        </p>
        <div class="zoom-bar">
          <div class="bar-controls">
            {boxesTool()}
            <span class="sep" aria-hidden="true"></span>
            {zoomTools()}
          </div>
          <p class="touch-hint">Pinch to zoom · drag to pan · double-tap to zoom in</p>
        </div>

        <InspectorRail img={img.get()} classes={props.classes} only={props.only} bind:hovered={hovered} selected={selected.get()} pick={pick} status={status} />
      </div>
      <p class="sr-only" role="status" aria-live="polite" data-inspector-status>{statusNote.get()}</p>
    </dialog>
  );
}

css`
  .insp {
    --rail: 288px;
    --box-w: min(1480px, calc(100vw - 48px));
    --box-h: min(960px, calc(100dvh - 48px));
    width: min(var(--box-w), max(640px, calc((var(--box-h) - 48px) * var(--ar, 1.3333) + var(--rail))));
    height: min(var(--box-h), max(480px, calc((var(--box-w) - var(--rail)) / var(--ar, 1.3333) + 48px)));
    max-width: none;
    max-height: none;
    margin: auto;
    padding: 0;
    border: 0;
    border-radius: var(--radius-xl);
    background: var(--bg-overlay);
    color: var(--text-primary);
    box-shadow: var(--shadow-lg);
    overflow: hidden;
  }
  .insp:focus, .insp:focus-visible, .viewport:focus { outline: none; }
  .insp[open] { display: flex; flex-direction: column; animation: enter var(--dur-slow) var(--ease-out); }
  .insp::backdrop { background: var(--bg-scrim); backdrop-filter: blur(2px); }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-3);
    height: 48px;
    padding: 0 var(--space-2) 0 var(--space-4);
    border-bottom: 1px solid var(--line-subtle);
    flex-shrink: 0;
  }
  .title { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .file { font-weight: var(--weight-medium); }
  .split { flex-shrink: 0; white-space: nowrap; color: var(--text-tertiary); }
  .pos { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .pos i { font-style: normal; color: var(--text-disabled); }
  .tools, .bar-controls { display: flex; align-items: center; gap: var(--space-1); }
  .group { display: flex; align-items: center; gap: 2px; }
  .tools span, .zoom-bar span { display: inline-flex; }
  .tools :global(.boxes-on), .zoom-bar :global(.boxes-on) { background: var(--bg-active); color: var(--text-primary); }
  .tools :global(.boxes-off), .zoom-bar :global(.boxes-off) { color: var(--text-tertiary); }
  .head-zoom { display: contents; }
  .zoom-bar, .hint .touch { display: none; }
  .sep { width: 1px; height: 16px; margin: 0 var(--space-1); background: var(--line-default); }
  .zoom { min-width: 48px; height: var(--control-sm); padding: 0 6px; border-radius: var(--radius-sm); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .zoom:hover { background: var(--bg-hover); color: var(--text-primary); }
  .body { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) var(--rail); }
  .viewport { position: relative; overflow: hidden; background: var(--bg-inset); touch-action: none; cursor: zoom-in; }
  :global([data-theme='light']) .viewport { background: color-mix(in srgb, var(--text-primary) 96%, var(--bg-inset)); }
  .viewport:focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
  .viewport.zoomed { cursor: grab; }
  .viewport.dragging.zoomed { cursor: grabbing; }
  .stage { position: absolute; left: 0; top: 0; will-change: transform; }
  .stage.glide { transition: transform var(--dur-fast) var(--ease-out), width var(--dur-fast) var(--ease-out), height var(--dur-fast) var(--ease-out); }
  .loading { position: absolute; inset: 0; display: grid; place-items: center; color: var(--text-tertiary); }
  .hint {
    position: absolute;
    left: var(--space-3);
    bottom: var(--space-3);
    display: flex;
    gap: var(--space-3);
    padding: 4px 8px;
    border-radius: var(--radius-md);
    background: color-mix(in srgb, var(--bg-overlay) 82%, transparent);
    backdrop-filter: blur(6px);
    font-size: var(--type-sm-size);
    color: var(--text-tertiary);
    pointer-events: none;
    transition: opacity var(--dur-slow) var(--ease-in);
  }
  .hint span { display: inline-flex; align-items: center; gap: 4px; }
  .hint.touched { opacity: 0; }
  @media (pointer: coarse) {
    .hint .fine { display: none; }
    .hint .touch { display: inline-flex; }
  }
  @keyframes enter {
    from { opacity: 0; transform: scale(0.985); }
  }
  @media (max-width: 1023px) {
    .insp { --rail: 248px; }
  }
  @media (min-width: 768px) and (max-width: 1279px) {
    .insp { height: var(--box-h); }
  }
  @media (max-width: 767px) {
    .insp { width: 100vw; height: 100dvh; border-radius: 0; }
    header { padding-left: var(--space-3); }
    .split-word, .head-zoom, .hint { display: none; }
    .body { position: relative; display: flex; flex-direction: column; }
    .viewport { flex: none; width: 100%; aspect-ratio: var(--ar, 4 / 3); max-height: 70vh; }
    .zoom-bar { flex: none; display: grid; justify-items: center; padding: 0 var(--space-3) var(--space-2); border-top: 1px solid var(--line-subtle); }
    .zoom-bar .group { height: 44px; }
    .zoom-bar .zoom { min-width: 56px; height: 44px; }
    .touch-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  }
`;
