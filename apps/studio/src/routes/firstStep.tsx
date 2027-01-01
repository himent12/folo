// Shared first-step action (Add dataset vs New run) plus lightweight route helpers (scroll-spy, query patching).
import Plus from '$icons/plus';
import { computed, effect, onCleanup, onWindow, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { useVisibilityRefresh } from './routeUi';
import type { Dataset } from '$lib/api/types';
import { href, router, type RouteName } from '$lib/router';
import { entryState } from '$lib/shell/entryMemory';
import Button from '$lib/ui/Button';
import { datasetChanges } from './datasets/changes';

/** Last section whose top has reached `line`, else the first section (never snaps to the last on bottom-out). */
export function sectionAt(tops: readonly { id: string; top: number }[], line: number): string | undefined {
  let id = tops[0]?.id;
  for (const t of tops) if (t.top <= line) id = t.id;
  return id;
}

/** Keys that scroll the page, releasing a section pinned by click or URL. */
export const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);

/** The server answered with no dataset (still loading or failed: not known, so New run as before). */
export const noDatasetsYet = (datasets: readonly Dataset[] | undefined): boolean => datasets?.length === 0;

/** Where the first step leads and what it says: Add dataset while the server has none, else New run. */
export const firstStepHref = (noDatasets: boolean) => href(noDatasets ? '/datasets?add=folder' : '/runs/new');
export const firstStepLabel = (noDatasets: boolean) => (noDatasets ? 'Add dataset' : 'New run');

/** Keeps a page's dataset list current after a dataset action in this tab or when the tab becomes visible again. */
export function refreshOnDatasetChange(datasets: { refresh(): Promise<void> }): void {
  const seen = datasetChanges.peek();
  effect(() => { if (datasetChanges.get() !== seen) untrack(() => void datasets.refresh()); });
  useVisibilityRefresh(() => void datasets.refresh());
}

/** Datasets list resource wired to `refreshOnDatasetChange`, plus `noDatasets` flag. */
export function useDatasets() {
  const datasets = new Resource((s) => hub.api.datasets(s));
  refreshOnDatasetChange(datasets);
  return { datasets, noDatasets: computed(() => noDatasetsYet(datasets.data)) };
}

export default function FirstStepAction(props: { noDatasets: boolean; primary?: boolean }) {
  return <Button variant={props.primary ? 'primary' : 'secondary'} icon={Plus} href={firstStepHref(props.noDatasets)}>{firstStepLabel(props.noDatasets)}</Button>;
}

/** Shared section scroll-spy, active-link reveal, and heading focus jump for JumpNav and Settings. */
export function useScrollSpy<T extends string | undefined>(opts: {
  sections: () => readonly { id: string }[];
  initial: T;
  fallback?: T;
  line: (el: HTMLElement | undefined) => number;
  ignoreKey: string;
  vertical?: () => boolean;
  requireVisible?: boolean;
  focusTarget: (id: string, el: HTMLElement) => HTMLElement;
}) {
  const current = signal<T>(opts.initial), el = signal<HTMLElement>();
  let chosen: string | null = null, spy = () => {};

  effect(() => {
    const list = opts.sections();
    void el.get();
    let raf = 0;
    const update = () => {
      raf = 0;
      if (chosen) return void current.set(chosen as T);
      const tops = list.flatMap((x) => { const s = document.getElementById(x.id); return s ? [{ id: x.id, top: s.getBoundingClientRect().top }] : []; });
      current.set((sectionAt(tops, opts.line(el.peek()) + 24) ?? opts.fallback) as T);
    };
    spy = update;
    const onscroll = () => { if (!raf) raf = requestAnimationFrame(update); };
    const release = () => { if (chosen !== null) { chosen = null; onscroll(); } };
    const onkey = (e: KeyboardEvent) => { if (SCROLL_KEYS.has(e.key) && !(e.target as HTMLElement | null)?.closest(opts.ignoreKey)) release(); };
    const onpointer = (e: PointerEvent) => e.target === document.documentElement && release();
    const listeners: [string, EventListener, AddEventListenerOptions?][] = [
      ['scroll', onscroll, { passive: true }], ['resize', onscroll], ['wheel', release, { passive: true }],
      ['touchmove', release, { passive: true }], ['keydown', onkey as EventListener], ['pointerdown', onpointer as EventListener],
    ];
    update();
    for (const [ev, fn, o] of listeners) window.addEventListener(ev, fn, o);
    return () => { cancelAnimationFrame(raf); for (const [ev, fn] of listeners) window.removeEventListener(ev, fn); };
  });

  function reveal(on?: HTMLElement | null) {
    const nav = el.get();
    if (!nav || !on || (opts.requireVisible && !nav.offsetParent)) return;
    if (opts.vertical?.()) {
      const top = on.offsetTop;
      if (top < nav.scrollTop || top + on.offsetHeight > nav.scrollTop + nav.clientHeight)
        nav.scrollTo({ top: Math.max(0, top - (nav.clientHeight - on.offsetHeight) / 2), behavior: 'instant' });
      return;
    }
    const left = on.offsetLeft - nav.offsetLeft;
    if (left - 48 < nav.scrollLeft || left + on.offsetWidth + 48 > nav.scrollLeft + nav.clientWidth)
      nav.scrollTo({ left: Math.max(0, left - (nav.clientWidth - on.offsetWidth) / 2), behavior: 'instant' });
  }
  effect(() => { void current.get(); opts.vertical?.(); reveal(el.get()?.querySelector<HTMLElement>('a.on')); });

  function goTo(id: string, keyboard = false) {
    chosen = id; current.set(id as T);
    const target = document.getElementById(id);
    if (!target) return;
    target.scrollIntoView({ block: 'start' });
    const heading = opts.focusTarget(id, target);
    if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true, ...(keyboard ? {} : { focusVisible: false }) });
    spy();
  }

  return { current, el, goTo, reveal, isChosen: (id: string) => chosen === id, clearChosen: () => (chosen = null) };
}

/** Shared URL query-param patcher with push/back history pairing for detail screens with modal inspectors/editors. */
export function useQueryPatch(routeName: RouteName, id: () => string, basePath: (id: string) => string, entryKey: string) {
  const from = entryState<string>(entryKey);
  const view = (path: string, q: URLSearchParams | string) => `${path}?${q}`;
  let backingEntry: number | null = null, backTimer: ReturnType<typeof setTimeout> | undefined;
  const clearBacking = () => { backingEntry = null; clearTimeout(backTimer); backTimer = undefined; };
  onCleanup(router.onEntry(clearBacking));
  onCleanup(clearBacking);
  onWindow('popstate', () => { if (backingEntry !== null && router.entry === backingEntry) clearBacking(); });

  function setQuery(patch: Record<string, string | null>, push = false, replaceOnly = false) {
    const curId = id();
    if (router.location.name !== routeName || router.location.params.id !== curId) return;
    const before = router.route.query.toString(), q = new URLSearchParams(router.route.query);
    for (const [k, v] of Object.entries(patch)) v === null ? q.delete(k) : q.set(k, v);
    const s = q.toString();
    if (s === before) return;
    const at = router.route.path, path = `${basePath(curId)}${s ? `?${s}` : ''}`;
    if (push) {
      clearBacking();
      const was = router.entry;
      router.go(path);
      if (router.entry !== was) from.set(view(at, before));
    } else if (!replaceOnly && from.get() === view(at, s)) {
      if (backingEntry === router.entry) return;
      backingEntry = router.entry; clearTimeout(backTimer); backTimer = setTimeout(clearBacking, 200);
      history.back();
    } else {
      clearBacking();
      if (replaceOnly && patch.image === null) from.set(undefined);
      router.go(path, { replace: true });
    }
  }
  return { setQuery, isBacking: () => backingEntry === router.entry };
}
