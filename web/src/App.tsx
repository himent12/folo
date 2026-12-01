// The shell (sidebar, top bar, tab bar, palette, shortcuts, toasts, run watch) and the current route's screen.
// Screens load lazily as their own chunks (./routes.ts) while holding the previous screen and route until ready.
import { computed, createRoot, css, Dynamic, effect, flush, getOwner, Key, onCleanup, onMount, signal, tick, untrack, type Component, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { isChunkEvalError } from '$lib/chunkError';
import { applyTheme } from '$lib/design/applyTheme';
import { retryFailedStyles } from '$lib/failedStyles';
import { prefs } from '$lib/prefs';
import { router, type Route } from '$lib/router';
import type { CommandPaletteProps } from '$lib/shell/CommandPalette';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import { installEntryMemory } from '$lib/shell/entryMemory';
import GChordIndicator from '$lib/shell/GChordIndicator';
import RunWatch from '$lib/shell/RunWatch.tsx';
import { holdRouteFocus, isNewPage } from '$lib/shell/routeFocus';
import { installShortcuts } from '$lib/shell/shortcuts';
import Sidebar from '$lib/shell/Sidebar';
import SidebarLive from '$lib/shell/SidebarLive';
import TabBar from '$lib/shell/TabBar';
import Topbar from '$lib/shell/Topbar';
import Toaster from '$lib/ui/Toaster';
import { errorDetail, toast } from '$lib/ui/toast';
import { screens as appScreens, type Screens } from './routes';
import NotFound from './routes/NotFound';
import ScreenError, { DemoError, ScreenCrash } from './ScreenError';

type Screen = { path: string | null; comp: Component<Record<string, never>> | null };
type CommandPaletteModule = { default: Component<CommandPaletteProps> };
type ShortcutsDialogModule = { default: Component<{ open?: boolean }> };

const NONE: Screen = { path: null, comp: null };
const IDLE_PRELOAD_MS = 1000;

export interface AppProps {
  /** The screens' chunks (tests pass their own); default: the app's (./routes.ts). */
  screens?: Screens;
  /** Lazy loader for CommandPalette (tests may override); default: dynamic import. */
  loadPalette?: () => Promise<CommandPaletteModule>;
  /** Lazy loader for ShortcutsDialog (tests may override); default: dynamic import. */
  loadShortcuts?: () => Promise<ShortcutsDialogModule>;
}

export default function App(props: AppProps) {
  const screens = untrack(() => props.screens) ?? appScreens;
  const paletteOpen = signal(false);
  const paletteComp = signal<Component<CommandPaletteProps> | null>(null);
  const shortcutsOpen = signal(false);
  const shortcutsComp = signal<Component<{ open?: boolean }> | null>(null);
  let pendingQuery = '';
  const clearPendingQuery = () => (pendingQuery = '');
  const takePendingQuery = () => {
    const q = pendingQuery;
    pendingQuery = '';
    return q;
  };
  let mounted = true;
  onCleanup(() => (mounted = false));

  const closeOverlay = (open: Signal<boolean>, sync = false, onClose?: () => void) => {
    if (!open.peek()) return;
    onClose?.();
    open.set(false);
    if (sync) flush();
  };

  const isStalePaletteOpen = () => {
    const el = document.querySelector<HTMLDialogElement>('dialog.palette');
    return paletteOpen.peek() && !!el && !el.open;
  };

  const openPalette = () => {
    closeOverlay(shortcutsOpen, true);
    if (isStalePaletteOpen()) closeOverlay(paletteOpen, true);
    paletteOpen.set(true);
    if (paletteComp.peek()) flush();
  };

  const openShortcuts = () => {
    closeOverlay(paletteOpen, true, clearPendingQuery);
    shortcutsOpen.set(true);
  };

  const closeShellOverlays = () => {
    closeOverlay(shortcutsOpen);
    closeOverlay(paletteOpen, false, clearPendingQuery);
  };

  effect(() => applyTheme(document.documentElement, prefs.activeTheme));

  // Close overlays on path changes and real history entry moves, not same-path `replace: true` URL syncs.
  let prevPath = router.location.path;
  effect(() => {
    const path = router.location.path;
    if (path === prevPath) return;
    prevPath = path;
    closeShellOverlays();
  });
  onCleanup(router.onEntry(closeShellOverlays));

  /** Lazily imports an overlay chunk on first open, guarding against unmount, stacked modals, and eval errors. */
  function lazyOverlay<P>(opts: {
    open: Signal<boolean>;
    comp: Signal<Component<P> | null>;
    key: string;
    title: string;
    blockedSelector: string;
    load: () => Promise<{ default: Component<P> }>;
    onClose?: () => void;
  }) {
    let inflight: Promise<void> | null = null;
    effect(() => {
      if (!opts.open.get()) {
        opts.onClose?.();
        return;
      }
      if (opts.comp.peek() || inflight) return;
      inflight = opts.load().then(
        (m) => {
          inflight = null;
          if (!mounted) return;
          toast.clear(opts.key);
          if (opts.open.peek() && document.querySelector(opts.blockedSelector)) {
            opts.onClose?.();
            opts.open.set(false);
          }
          opts.comp.set(() => m.default);
        },
        (e: unknown) => {
          inflight = null;
          if (!mounted || !opts.open.peek()) return;
          opts.onClose?.();
          opts.open.set(false);
          if (isChunkEvalError(e)) {
            toast.show({ tone: 'error', title: opts.title, detail: errorDetail(e), action: { label: 'Reload', run: () => location.reload() }, key: opts.key });
          } else {
            toast.error(e, opts.title, { key: opts.key });
          }
        },
      );
    });
  }

  lazyOverlay({
    open: paletteOpen,
    comp: paletteComp,
    key: 'palette',
    title: 'Could not load command palette',
    blockedSelector: 'dialog[open]:not(.palette):not(.shortcuts)',
    load: () => (untrack(() => props.loadPalette) ?? (() => (void retryFailedStyles(), import('$lib/shell/CommandPalette'))))(),
    onClose: clearPendingQuery,
  });

  lazyOverlay({
    open: shortcutsOpen,
    comp: shortcutsComp,
    key: 'shortcuts',
    title: 'Could not load keyboard shortcuts',
    blockedSelector: 'dialog[open]:not(.shortcuts)',
    load: () => (untrack(() => props.loadShortcuts) ?? (() => (void retryFailedStyles(), import('$lib/shell/ShortcutsDialog'))))(),
  });

  // Buffer keystrokes typed after Ctrl/Cmd+K while the CommandPalette chunk is still loading.
  effect(() => {
    if (!paletteOpen.get() || paletteComp.get()) return;
    const capture = (e: KeyboardEvent) => {
      if (e.isComposing || ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === 'k')) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        closeOverlay(paletteOpen, false, clearPendingQuery);
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === 'Enter' || e.key === 'Backspace' || e.key.length === 1) {
        e.preventDefault();
        e.stopPropagation();
        if (e.key === 'Backspace') pendingQuery = pendingQuery.slice(0, -1);
        else if (e.key.length === 1) pendingQuery += e.key;
      }
    };
    window.addEventListener('keydown', capture, true);
    return () => window.removeEventListener('keydown', capture, true);
  });

  effect(() => {
    if (paletteOpen.get()) screens.preloadAll();
  });

  onMount(() => {
    void hub.connect();
    const forget = installEntryMemory(() => screen.peek().path);
    const uninstall = installShortcuts({
      palette: () => (isStalePaletteOpen() || !paletteOpen.peek() ? openPalette() : closeOverlay(paletteOpen, false, clearPendingQuery)),
      shortcuts: openShortcuts,
      gChord: () => screens.preloadAll(),
      escape: () => {
        if (paletteOpen.peek() && !paletteComp.peek()) return (closeOverlay(paletteOpen, false, clearPendingQuery), true);
        if (shortcutsOpen.peek() && !shortcutsComp.peek()) return (shortcutsOpen.set(false), true);
        return false;
      },
    });
    const intent = (e: Event) => screens.preloadHref((e.target as Element | null)?.closest?.('a[href^="#/"]')?.getAttribute('href'));
    document.addEventListener('pointerover', intent, { passive: true });
    document.addEventListener('focusin', intent);
    document.addEventListener('touchstart', intent, { passive: true });
    return () => {
      forget();
      uninstall();
      document.removeEventListener('pointerover', intent);
      document.removeEventListener('focusin', intent);
      document.removeEventListener('touchstart', intent);
    };
  });

  const waiting = (to: Route) => to.name !== 'not-found' && screens.screenOf(to.name) === undefined && !screens.failure(to.name);
  const failed: Component<Record<string, never>> = () => <ScreenError screens={screens} />;
  const demoFailed: Component<Record<string, never>> = () => <DemoError error={hub.demoError} />;
  const show = (Comp: Screen['comp']) => {
    if (!Comp) return undefined;
    let drop = () => {};
    try {
      return createRoot((dispose) => ((drop = dispose), <Comp />), getOwner());
    } catch (error) {
      drop();
      console.error(error);
      return <ScreenCrash error={error} />;
    }
  };

  let last: Screen = NONE;
  onCleanup(router.holdWhile((to) => last.path !== null && hub.demoError === null && waiting(to)));
  const screen = computed(
    () => {
      const to = router.location;
      if (to.name !== 'not-found' && waiting(to)) void screens.preload(to.name).catch(() => {});
      const r = router.route;
      if (hub.demoError !== null) return (last = { path: r.path, comp: demoFailed });
      if (r.name === 'not-found') return (last = { path: r.path, comp: NotFound });
      const comp = screens.screenOf(r.name);
      if (comp !== undefined) return (last = { path: r.path, comp });
      if (screens.failure(r.name)) return (last = { path: r.path, comp: failed });
      return last;
    },
    { equals: (a, b) => a.path === b.path && a.comp === b.comp },
  );

  const started = computed(() => screen.get().path !== null);
  effect(() => {
    if (!started.get() || (navigator as { connection?: { saveData?: boolean } }).connection?.saveData) return;
    let stop: (() => void) | undefined;
    const t = setTimeout(() => (stop = screens.preloadStaggered()), IDLE_PRELOAD_MS);
    return () => (clearTimeout(t), stop?.());
  });

  // Focus the heading on a new page (or after recovering from a chunk error when focus was inside main).
  let mainEl!: HTMLElement;
  let shownPath = router.route.path;
  let shownComp: Screen['comp'] | null = null;
  let releaseFocus: (() => void) | null = null;
  const dropFocusHold = () => (releaseFocus?.(), (releaseFocus = null));
  onCleanup(dropFocusHold);
  effect(() => {
    const { path, comp } = screen.get();
    const focusFree = () => {
      const at = document.activeElement;
      return at === null || at === document.body || !!mainEl?.contains(at);
    };
    const newPage = path !== null && isNewPage(shownPath, path);
    const recovered = (shownComp === failed || shownComp === demoFailed) && comp !== failed && comp !== demoFailed && focusFree();
    shownComp = comp;
    if (path === null || (!newPage && !recovered)) return;
    shownPath = path;
    dropFocusHold();
    let cancelled = false;
    let rafId = 0;
    void tick().then(() => {
      if (cancelled) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        if (!cancelled && mainEl?.isConnected && router.route.path === path && (newPage || focusFree())) {
          dropFocusHold();
          releaseFocus = holdRouteFocus(mainEl);
        }
      });
    });
    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
    };
  });

  function skipToContent(e: MouseEvent) {
    e.preventDefault();
    if (!mainEl?.isConnected) return;
    mainEl.focus();
    mainEl.scrollIntoView?.({ block: 'start' });
  }

  return (
    <>
      <a class="skip" href="#content" onclick={skipToContent}>
        Skip to content
      </a>
      <div class="app">
        <Sidebar live={(collapsed) => <SidebarLive collapsed={collapsed()} />} footer={(collapsed) => <ConnectionStatus collapsed={collapsed()} />} />
        <div class="main">
          <Topbar onsearch={openPalette} />
          <main id="content" tabindex={-1} ref={(e) => (mainEl = e)}>
            <Key when={screen.get()}>{() => show(untrack(() => screen.get().comp))}</Key>
          </main>
        </div>
        <TabBar />
      </div>
      {paletteComp.get() ? <Dynamic component={paletteComp.get()!} bind:open={paletteOpen} onshortcuts={openShortcuts} takeInitialQuery={takePendingQuery} /> : null}
      {shortcutsComp.get() ? <Dynamic component={shortcutsComp.get()!} bind:open={shortcutsOpen} /> : null}
      <GChordIndicator />
      <Toaster />
      <RunWatch />
    </>
  );
}

css`
  .app { display: flex; min-height: 100dvh; }
  .main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  main { flex: 1; min-width: 0; outline: none; }
  .skip {
    position: fixed;
    top: 8px;
    left: 8px;
    z-index: var(--z-toast);
    padding: 6px 12px;
    border-radius: var(--radius-md);
    background: var(--accent-solid);
    color: var(--accent-on);
    font-weight: var(--weight-medium);
    transform: translateY(-200%);
  }
  .skip:focus-visible { transform: none; }
  @media (min-width: 768px) and (max-width: 1023px) {
    main { padding-bottom: var(--toast-h); }
  }
  @media (max-width: 767px) {
    .app :global(.shell-rail) { display: none; }
    main { padding-bottom: calc(var(--tabbar-h) + var(--space-2) + var(--toast-h) + env(safe-area-inset-bottom)); }
  }
`;
