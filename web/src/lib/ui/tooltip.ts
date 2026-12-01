// Shared collision-aware tooltip action (`use:tooltip`), popover-hosted inside open dialogs or body.
import { formatKeys } from '$lib/keys';
import { on } from './internal';

export type Side = 'top' | 'bottom' | 'right' | 'left';
export type TooltipOptions = string | { text: string; keys?: string; side?: Side } | null | undefined;
interface Box { left: number; top: number; right: number; bottom: number; }

const GAP = 8;
/** Minimum margin kept from viewport edges and fixed chrome. */
export const EDGE = 8;
const ARROW_INSET = 8;
const GRACE_MS = 150;
const FOCUSABLE = 'button, a[href], input, select, textarea, [tabindex]';

/** Computes collision-aware tooltip coordinates, flipped side, and arrow offset within `bounds`. */
export function placeTip(anchor: Box, size: { width: number; height: number }, side: Side, bounds: Box) {
  const room: Record<Side, number> = { top: anchor.top - bounds.top, bottom: bounds.bottom - anchor.bottom, left: anchor.left - bounds.left, right: bounds.right - anchor.right };
  const need = (s: Side) => (s === 'top' || s === 'bottom' ? size.height : size.width) + GAP;
  const opposite: Record<Side, Side> = { top: 'bottom', bottom: 'top', left: 'right', right: 'left' };
  let s = side;
  if (room[s] < need(s)) {
    const o = opposite[s];
    if (room[o] >= need(o)) s = o;
    else if (s === 'left' || s === 'right') s = room.top >= need('top') || room.top > room.bottom ? 'top' : 'bottom';
    else if (room[o] > room[s]) s = o;
  }
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  const cx = (anchor.left + anchor.right) / 2;
  const cy = (anchor.top + anchor.bottom) / 2;
  const vert = s === 'top' || s === 'bottom';
  const x = vert ? clamp(cx - size.width / 2, bounds.left, bounds.right - size.width) : s === 'left' ? anchor.left - GAP - size.width : anchor.right + GAP;
  const y = vert ? (s === 'top' ? anchor.top - GAP - size.height : anchor.bottom + GAP) : clamp(cy - size.height / 2, bounds.top, bounds.bottom - size.height);
  const arrow = vert ? clamp(cx - x, ARROW_INSET, size.width - ARROW_INSET) : clamp(cy - y, ARROW_INSET, size.height - ARROW_INSET);
  return { x: Math.round(x), y: Math.round(y), side: s, arrow: Math.round(arrow) };
}

/** Placement bounds for a tooltip or InfoButton popover: viewport minus fixed chrome, narrowed to enclosing panel if wide enough. */
export function boundsFor(node: HTMLElement, width: number): Box {
  const vw = document.documentElement.clientWidth || window.innerWidth;
  const view = { left: EDGE, top: EDGE, right: vw - EDGE, bottom: window.innerHeight - EDGE };
  const a = node.getBoundingClientRect();
  for (const c of document.querySelectorAll<HTMLElement>('[data-tip-chrome]')) {
    if (c.contains(node)) continue;
    const r = c.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    if (r.bottom <= a.top) view.top = Math.max(view.top, r.bottom + EDGE);
    else if (r.top >= a.bottom) view.bottom = Math.min(view.bottom, r.top - EDGE);
  }
  const panel = node.closest<HTMLElement>('[data-tip-bounds], section.panel, [role="dialog"], dialog');
  if (!panel) return view;
  const p = panel.getBoundingClientRect();
  const left = Math.max(view.left, p.left);
  const right = Math.min(view.right, p.right);
  return right - left >= width ? { ...view, left, right } : view;
}

let tip: HTMLDivElement | null = null;
let showTimer: ReturnType<typeof setTimeout> | undefined;
let hideTimer: ReturnType<typeof setTimeout> | undefined;
let lastHide = 0;
let activeAnchor: HTMLElement | null = null;
let pendingAnchor: HTMLElement | null = null;
let hideCurrent: (() => void) | null = null;

const leave = () => {
  if (!activeAnchor) return;
  clearTimeout(hideTimer);
  hideTimer = setTimeout(() => hideCurrent?.(), GRACE_MS);
};

/** True when the browser supports the Popover API. */
export const popovers = () => typeof HTMLElement !== 'undefined' && 'showPopover' in HTMLElement.prototype;

function mount(host: HTMLElement): HTMLDivElement {
  if (!tip) {
    tip = document.createElement('div');
    tip.className = 'folo-tooltip';
    tip.setAttribute('role', 'tooltip');
    tip.id = 'folo-tooltip';
    tip.hidden = true;
    if (popovers()) tip.popover = 'manual';
    tip.addEventListener('pointerenter', () => clearTimeout(hideTimer));
    tip.addEventListener('pointerleave', leave);
  }
  tip.hidden = false;
  if (tip.parentElement !== host) host.appendChild(tip);
  if (popovers() && !tip.matches(':popover-open')) tip.showPopover();
  return tip;
}

const norm = (o: TooltipOptions) => (!o ? null : typeof o === 'string' ? { text: o, side: 'top' as const } : { side: 'top' as const, ...o });

/** Action (`use:tooltip`) attaching a hoverable, keyboard-accessible tooltip to `node`. */
export function tooltip(node: HTMLElement, opts: TooltipOptions) {
  let o = norm(opts);
  let described: HTMLElement = node;
  let offActive: (() => void)[] = [];
  const target = () => (node.matches(FOCUSABLE) ? node : (node.querySelector<HTMLElement>(FOCUSABLE) ?? node));
  const own = (el: HTMLElement) => (el.getAttribute('aria-describedby') ?? '').split(/\s+/).filter((id) => id && id !== 'folo-tooltip');
  const release = (el: HTMLElement) => {
    const rest = own(el);
    if (rest.length) el.setAttribute('aria-describedby', rest.join(' '));
    else el.removeAttribute('aria-describedby');
  };
  const cancelPending = () => {
    if (pendingAnchor === node) (clearTimeout(showTimer), (pendingAnchor = null));
  };

  const paint = (el: HTMLDivElement) => {
    if (!o) return;
    el.textContent = o.text;
    if (o.keys) {
      const k = document.createElement('span');
      k.className = 'folo-tooltip-keys';
      for (const part of formatKeys(o.keys)) {
        const kb = document.createElement('kbd');
        kb.textContent = part;
        k.appendChild(kb);
      }
      el.appendChild(k);
    }
    const t = el.getBoundingClientRect();
    const p = placeTip(node.getBoundingClientRect(), t, o.side, boundsFor(node, t.width));
    el.dataset.side = p.side;
    el.style.setProperty('--arrow', `${p.arrow}px`);
    el.style.transform = `translate(${p.x}px, ${p.y}px)`;
  };

  const hide = () => {
    cancelPending();
    if (activeAnchor !== node) return;
    clearTimeout(hideTimer);
    activeAnchor = null;
    if (hideCurrent === hide) hideCurrent = null;
    if (tip && 'show' in tip.dataset) {
      delete tip.dataset.show;
      lastHide = Date.now();
      if (popovers() && tip.matches(':popover-open')) tip.hidePopover();
      tip.hidden = true;
      tip.textContent = '';
    }
    offActive.forEach((f) => f());
    offActive = [];
    release(described);
  };

  const show = (immediate: boolean, focused?: HTMLElement) => {
    if (!o) return;
    clearTimeout(showTimer);
    pendingAnchor = node;
    const delay = immediate || activeAnchor !== null || Date.now() - lastHide < 300 ? 0 : 450;
    showTimer = setTimeout(() => {
      if (pendingAnchor === node) pendingAnchor = null;
      if (!o || !node.isConnected) return;
      clearTimeout(hideTimer);
      if (activeAnchor && activeAnchor !== node) hideCurrent?.();
      const el = mount(node.closest<HTMLElement>('dialog[open]') ?? document.body);
      el.dataset.show = '';
      activeAnchor = node;
      hideCurrent = hide;
      paint(el);
      const next = focused ?? target();
      if (next !== described) release(described);
      described = next;
      described.setAttribute('aria-describedby', [...own(described), el.id].join(' '));
      offActive.forEach((f) => f());
      offActive = [
        on<KeyboardEvent>(document, 'keydown', (e) => { if (e.key === 'Escape') (e.preventDefault(), hide()); }),
        on(window, 'scroll', (e) => {
          const t = e.target;
          if (t !== window && t !== e.currentTarget && t !== document && !(t instanceof Node && t.contains(node))) return;
          clearTimeout(showTimer);
          pendingAnchor = null;
          hide();
        }, { capture: true, passive: true }),
      ];
    }, delay);
  };

  const offNode = [
    on(node, 'pointerenter', () => { if (activeAnchor === node) clearTimeout(hideTimer); show(false); }),
    on(node, 'pointerleave', () => { cancelPending(); if (activeAnchor === node) leave(); }),
    on<FocusEvent>(node, 'focusin', (e) => { if (e.target instanceof HTMLElement && e.target.matches(':focus-visible')) show(true, e.target); }),
    on(node, 'focusout', hide),
    on(node, 'pointerdown', hide),
  ];

  return {
    update(next: TooltipOptions) {
      o = norm(next);
      if (!o) { if (activeAnchor === node || pendingAnchor === node) hide(); }
      else if (activeAnchor === node && tip && 'show' in tip.dataset) paint(tip);
    },
    destroy() {
      o = null;
      cancelPending();
      if (activeAnchor === node) hide();
      offNode.forEach((f) => f());
    },
  };
}
