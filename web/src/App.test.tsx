// @vitest-environment happy-dom
// Shell, lazy screen loading, chunk failure recovery, focus management, preloading, and lazy overlays.
import { bindable, flush, onMount } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, type Rendered } from '../framework/testing';

vi.mock('fw', async (orig) => ({ ...(await orig<typeof import('fw')>()), fly: () => ({}) }));
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { parse, router } from '$lib/router';
import { restoringScroll } from '$lib/shell/entryMemory';
import { toast } from '$lib/ui/toast';
import App, { type AppProps } from './App';
import * as RunScreen from './routes/Run';
import { Screens, type ScreenModule, type ScreenName } from './routes';
import { entryScript, leaveDemoUrl } from './ScreenError';

type Loader = () => Promise<ScreenModule>;

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((a, b) => ((resolve = a), (reject = b)));
  return { promise, resolve, reject };
}

const until = (get: () => unknown, what: string) =>
  vi.waitFor(() => {
    flush();
    if (!get()) throw new Error(`still waiting for ${what}`);
  }, { timeout: 3000, interval: 10 });

async function settle() {
  for (let i = 0; i < 5; i++) {
    await new Promise((r) => setTimeout(r, 0));
    flush();
  }
}

const screen = (text: string): ScreenModule => ({ default: () => <p class="fake">{text}</p> });
const headingScreen = (text: string): ScreenModule => ({ default: () => <h1 tabindex={-1} data-route-focus>{text}</h1> });
const screensOf = (map: Partial<Record<ScreenName, string | Loader>>) =>
  new Screens((name) => {
    const entry = map[name];
    return typeof entry === 'string' ? () => Promise.resolve(screen(entry)) : entry;
  });

const press = (key: string, init: KeyboardEventInit = {}, on: EventTarget = window) => {
  on.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init }));
  flush();
};

const fakeOverlay = (cls: string) => ({
  default: (p: { open?: boolean; onshortcuts?: () => void; takeInitialQuery?: () => string }) => {
    const open = bindable(p, 'open', false);
    return (
      <div class={`lazy-${cls}`} data-open={String(open.get())}>
        <button class={`close-${cls}`} onclick={() => open.set(false)}>Close</button>
      </div>
    );
  },
});

let target: HTMLElement;
const cleanups: (() => void)[] = [];
const addCleanup = (fn: () => void) => void cleanups.push(fn);
const main = () => target.querySelector('main')!;
const mainButtons = () => [...main().querySelectorAll('button')].map((b) => b.textContent?.trim());

function mountApp(hash: string, props: AppProps): Rendered {
  router.route = parse(hash);
  const view = render(() => <App {...props} />, target);
  let alive = true;
  const unmount = () => {
    if (!alive) return;
    alive = false;
    view.unmount();
  };
  addCleanup(unmount);
  return { container: view.container, unmount };
}

function patchDialog() {
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true;
  };
  HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
    this.open = false;
    this.dispatchEvent(new Event('close'));
  };
}

function queueDialogCloses() {
  const queued: HTMLDialogElement[] = [];
  const orig = HTMLDialogElement.prototype.close;
  HTMLDialogElement.prototype.close = function (this: HTMLDialogElement) {
    this.open = false;
    queued.push(this);
  };
  addCleanup(() => (HTMLDialogElement.prototype.close = orig));
  return queued;
}

beforeEach(() => {
  vi.spyOn(hub, 'connect').mockResolvedValue();
  hub.api = new MockApi('normal', 0);
  hub.mode = 'mock';
  target = document.body.appendChild(document.createElement('div'));
  addCleanup(() => target.remove());
});

afterEach(() => {
  let firstError: unknown;
  while (cleanups.length) {
    try {
      cleanups.pop()!();
    } catch (e) {
      firstError ??= e;
    }
  }
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
  for (const t of toast.items) toast.dismiss(t.id);
  toast.hold(false);
  sessionStorage.clear();
  hub.demoError = null;
  hub.demoSlow = false;
  router.route = parse('#/');
  if (firstError !== undefined) throw firstError;
});

describe('the screen kept on display while the next one loads', () => {
  it('keeps its own route: Run stays on run_7d1e and asks nothing of model_b', async () => {
    const run = vi.spyOn(MockApi.prototype, 'run');
    const events = vi.spyOn(MockApi.prototype, 'runEvents');
    const model = deferred<ScreenModule>();
    mountApp('#/runs/run_7d1e', { screens: screensOf({ run: () => Promise.resolve(RunScreen), model: () => model.promise }) });
    await until(() => run.mock.calls.length > 0 && main().querySelector('.page'), 'the run page');

    router.route = parse('#/models/model_b');
    await settle();
    expect(router.location.params.id).toBe('model_b');
    expect(router.route.params.id).toBe('run_7d1e');
    expect(main().querySelector('.page')).not.toBeNull();

    model.resolve(screen('the model page'));
    await until(() => main().querySelector('.fake'), 'the model page');
    expect(router.route.params.id).toBe('model_b');
    expect(main().textContent).toBe('the model page');
    await settle();
    const ids = [...run.mock.calls, ...events.mock.calls].map((call) => call[0]);
    expect(ids.length).toBeGreaterThan(0);
    expect(ids.every((id) => id === 'run_7d1e')).toBe(true);
  });
});

describe('a screen whose chunk fails to load', () => {
  for (const [what, served, says] of [
    ['another build', '/assets/index-NEW.js', 'Studio was updated'],
    ['the same build', '/assets/index-OLD.js', 'Could not load this screen'],
  ] as const) {
    it(`asks for a reload only when the server serves ${what} of Studio`, async () => {
      const query = document.querySelector.bind(document);
      vi.spyOn(document, 'querySelector').mockImplementation(((sel: string) =>
        sel === 'script[type="module"][src]' ? Object.assign(document.createElement('div'), { getAttribute: () => '/assets/index-OLD.js' }) : query(sel)) as typeof document.querySelector);
      const fetch = vi.fn(async () => new Response(`<!doctype html><script>theme()</script><script type="module" crossorigin src="${served}"></script>`));
      vi.stubGlobal('fetch', fetch);
      mountApp('#/runs', { screens: screensOf({ runs: () => Promise.reject(new TypeError('Failed to fetch dynamically imported module')) }) });
      await until(() => main().querySelector('[role="alert"]') && fetch.mock.calls.length > 0, 'the error');
      await settle();
      expect(main().querySelector('.title')?.textContent).toBe(says);
      expect(mainButtons()).toEqual(says === 'Studio was updated' ? ['Reload'] : ['Retry']);
    });
  }

  it("reads a built index.html's entry script", () => {
    expect(entryScript('<script>x()</script>\n<script type="module" crossorigin src="/assets/index-C2L3TdP8.js"></script>')).toBe('/assets/index-C2L3TdP8.js');
    expect(entryScript('<p>no app here</p>')).toBeNull();
  });

  const failOnceModels = () => {
    let tries = 0;
    const screens = screensOf({
      models: () => (++tries === 1 ? Promise.reject(new TypeError('Failed to fetch dynamically imported module')) : Promise.resolve(screen('the models'))),
    });
    return { screens, tries: () => tries };
  };

  it('shows an error with Retry, which loads it again', async () => {
    const { screens, tries } = failOnceModels();
    mountApp('#/models', { screens });
    await until(() => main().querySelector('[role="alert"]'), 'the error');
    expect(main().querySelector('h1')?.textContent).toBe('Models');
    expect(main().querySelector('.title')?.textContent).toBe('Could not load this screen');
    expect(main().textContent).toContain('Failed to fetch dynamically imported module');
    const retry = [...main().querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Retry')!;
    retry.focus();
    retry.click();
    await until(() => main().querySelector('.fake'), 'the models page');
    expect(tries()).toBe(2);
    expect(main().querySelector('[role="alert"]')).toBeNull();
    await until(() => document.activeElement !== document.body && main().contains(document.activeElement), 'focus in the screen');
  });

  it('leaves focus the user moved out of main before the recovered screen takes it', async () => {
    const { screens } = failOnceModels();
    mountApp('#/models', { screens });
    await until(() => main().querySelector('[role="alert"]'), 'the error');
    await settle();
    const frames: FrameRequestCallback[] = [];
    vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((f) => (frames.push(f), frames.length));
    const outside = target.appendChild(document.createElement('button'));
    const retry = [...main().querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Retry')!;
    retry.focus();
    retry.click();
    await until(() => main().querySelector('.fake') && frames.length > 0, 'the models page and its focus frame');
    outside.focus();
    for (const f of frames.splice(0)) f(0);
    flush();
    expect(document.activeElement).toBe(outside);
  });

  it('shows the screen once a later preload (a link hovered) brings the chunk in', async () => {
    const { screens, tries } = failOnceModels();
    mountApp('#/models', { screens });
    await until(() => main().querySelector('[role="alert"]'), 'the error');
    await settle();
    expect(tries()).toBe(1);
    screens.preloadHref('#/models');
    await until(() => main().querySelector('.fake'), 'the models page');
    expect(main().textContent).toBe('the models');
  });

  it('keeps the screen on display, and its route, until the failure, then shows the error in its place', async () => {
    const model = deferred<ScreenModule>();
    mountApp('#/runs', { screens: screensOf({ runs: 'the runs', model: () => model.promise }) });
    await until(() => main().querySelector('.fake'), 'the runs page');
    router.route = parse('#/models/model_b');
    await settle();
    expect(main().textContent).toBe('the runs');
    expect(router.route.name).toBe('runs');
    model.reject(new TypeError('Failed to fetch dynamically imported module'));
    await until(() => main().querySelector('[role="alert"]'), 'the error');
    expect(router.route.name).toBe('model');
    expect(main().querySelector('.fake')).toBeNull();
  });

  it('offers Reload instead of Retry when a lazy route chunk throws while evaluating', async () => {
    mountApp('#/models', { screens: screensOf({ models: () => Promise.reject(new SyntaxError('Unexpected token <')) }) });
    await until(() => main().querySelector('[role="alert"]'), 'the eval error');
    expect(main().querySelector('.title')?.textContent).toBe('This screen could not be loaded');
    expect(main().textContent).toContain('Unexpected token <');
    expect(mainButtons()).toEqual(['Reload']);
  });

  it('shows a recoverable DemoError with Reload and Leave demo data when the built-in demo chunk fails to evaluate', async () => {
    hub.mode = 'connecting';
    hub.demoError = new ReferenceError('mockInit is not defined');
    mountApp('#/', { screens: screensOf({ overview: 'the overview' }) });
    await until(() => main().querySelector('[role="alert"]'), 'the demo error');
    expect(main().querySelector('.title')?.textContent).toBe('Could not load demo data');
    expect(main().textContent).toContain('mockInit is not defined');
    expect(mainButtons()).toEqual(['Reload', 'Leave demo data']);
    const conn = target.querySelector('.conn')!;
    expect(conn.querySelector('.label')?.textContent ?? conn.getAttribute('aria-label')).toBe('Demo failed');
    expect(leaveDemoUrl('http://localhost:5173/?mock=1&scenario=error&keep=yes#/runs')).toBe('http://localhost:5173/?keep=yes#/runs');
  });
});

describe('the scroll an entry kept, when its screen waits for its chunk', () => {
  it('is brought back once the screen shows, and its focus does not send it to the top (review R3)', async () => {
    vi.useFakeTimers();
    let y = 0;
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => { y = to; }) as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => 5000);
    router.route = parse('#/runs');
    sessionStorage.setItem('folo.entries', JSON.stringify([[router.entry, { y: 600 }]]));
    const runs = deferred<ScreenModule>();
    mountApp('#/runs', { screens: screensOf({ runs: () => runs.promise }) });
    await vi.advanceTimersByTimeAsync(1000);
    flush();
    expect(main().textContent).toBe('');
    expect(restoringScroll()).toBe(true);

    runs.resolve(screen('the runs'));
    await vi.advanceTimersByTimeAsync(1000);
    flush();
    expect(main().textContent).toBe('the runs');
    expect([restoringScroll(), y]).toEqual([false, 600]);
  });
});

describe('a screen that throws while it is created', () => {
  it('shows the error with Reload instead of keeping the screen before, and the next page still opens', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    mountApp('#/', {
      screens: screensOf({
        overview: 'the overview',
        settings: () => Promise.resolve({ default: () => { throw new TypeError('e.trim is not a function'); } }),
        runs: 'the runs',
      }),
    });
    await until(() => main().querySelector('.fake'), 'the overview');

    router.route = parse('#/settings');
    await until(() => !main().querySelector('.fake'), 'the overview to go');
    expect(main().textContent).toContain('This page could not be shown');
    expect(main().textContent).toContain('e.trim is not a function');
    expect(mainButtons().some((b) => b?.includes('Reload'))).toBe(true);

    router.route = parse('#/runs');
    await until(() => main().textContent === 'the runs', 'the runs');
  });

  it('disposes what the screen built before it threw: none of its effects run', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    let started = 0;
    let stopped = 0;
    const Poller = () => {
      onMount(() => ((started++), () => stopped++));
      return <i>polls</i>;
    };
    const Thrower = (): JSX.Element => {
      throw new TypeError('the sibling broke');
    };
    mountApp('#/', {
      screens: screensOf({ overview: 'the overview', settings: () => Promise.resolve({ default: () => <div><Poller /><Thrower /></div> }) }),
    });
    await until(() => main().querySelector('.fake'), 'the overview');

    router.route = parse('#/settings');
    await until(() => main().textContent?.includes('the sibling broke'), 'the crash');
    await settle();
    expect(started - stopped).toBe(0);
  });
});

describe('G-chord indicator, guarded/staggered route preloading, and lazy ShortcutsDialog', () => {
  const trackingScreens = (names: ScreenName[]) => {
    const loaded: ScreenName[] = [];
    const screens = new Screens((name) =>
      names.includes(name) ? () => ((loaded.push(name)), Promise.resolve(screen(name))) : undefined,
    );
    return { screens, loaded };
  };

  it('guards G-key preloadAll and shows the G-chord indicator only on valid G chords', async () => {
    const screens = screensOf({ overview: 'the overview', runs: 'the runs' });
    const preloadAll = vi.spyOn(screens, 'preloadAll');
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    mountApp('#/', { screens });
    await until(() => main().querySelector('.fake'), 'the overview');

    const input = target.appendChild(document.createElement('input'));
    input.focus();
    press('g', {}, input);
    expect(preloadAll).not.toHaveBeenCalled();
    expect(target.querySelector('.g-chord')).toBeNull();
    input.remove();

    press('g', { ctrlKey: true });
    expect(preloadAll).not.toHaveBeenCalled();
    expect(target.querySelector('.g-chord')).toBeNull();

    press('g');
    expect(preloadAll).toHaveBeenCalledTimes(1);
    expect(target.querySelector('.g-chord')?.textContent).toContain('Runs');

    press('r');
    await until(() => !target.querySelector('.g-chord'), 'g-chord outro');
    expect(go).toHaveBeenCalledWith('/runs');
  });

  it('staggers idle route preloading (nav before detail screens) and cancels cleanly on unmount', async () => {
    vi.useFakeTimers();
    const g = globalThis as { requestIdleCallback?: unknown };
    const origIdle = g.requestIdleCallback;
    delete g.requestIdleCallback;
    addCleanup(() => { if (origIdle !== undefined) g.requestIdleCallback = origIdle; });

    const { screens, loaded } = trackingScreens(['overview', 'run', 'datasets', 'runs', 'models', 'benchmarks', 'playground']);
    const view = mountApp('#/', { screens });
    await vi.advanceTimersByTimeAsync(0);
    flush();
    expect(loaded).toEqual(['overview']);

    await vi.advanceTimersByTimeAsync(1000);
    expect(loaded).toEqual(['overview', 'datasets', 'runs']);

    await vi.advanceTimersByTimeAsync(250);
    expect(loaded).toEqual(['overview', 'datasets', 'runs', 'models', 'benchmarks']);

    view.unmount();
    await vi.advanceTimersByTimeAsync(5000);
    expect(loaded).toEqual(['overview', 'datasets', 'runs', 'models', 'benchmarks']);
  });

  it('uses requestIdleCallback for staggered preloading and cancels pending idle callbacks on unmount', async () => {
    vi.useFakeTimers();
    const g = globalThis as { requestIdleCallback?: (cb: () => void) => number; cancelIdleCallback?: (id: number) => void };
    const origIdle = g.requestIdleCallback;
    const origCancel = g.cancelIdleCallback;
    addCleanup(() => {
      if (origIdle !== undefined) g.requestIdleCallback = origIdle; else delete g.requestIdleCallback;
      if (origCancel !== undefined) g.cancelIdleCallback = origCancel; else delete g.cancelIdleCallback;
    });
    const idleCallbacks = new Map<number, () => void>();
    let nextId = 0;
    const cancelSpy = vi.fn((id: number) => void idleCallbacks.delete(id));
    g.requestIdleCallback = (cb) => (idleCallbacks.set(++nextId, cb), nextId);
    g.cancelIdleCallback = cancelSpy;

    const { screens, loaded } = trackingScreens(['overview', 'datasets', 'runs', 'models']);
    const view = mountApp('#/', { screens });
    await vi.advanceTimersByTimeAsync(1000);
    expect(loaded).toEqual(['overview']);
    expect(idleCallbacks.size).toBe(1);

    const [id1, cb1] = [...idleCallbacks.entries()][0]!;
    idleCallbacks.delete(id1);
    cb1();
    await vi.advanceTimersByTimeAsync(250);
    expect(loaded).toEqual(['overview', 'datasets', 'runs']);
    expect(idleCallbacks.size).toBe(1);

    view.unmount();
    expect(cancelSpy).toHaveBeenCalledTimes(1);
    expect(idleCallbacks.size).toBe(0);
  });

  it('skips idle staggered preloading when Save-Data is enabled', async () => {
    vi.useFakeTimers();
    const origConn = Object.getOwnPropertyDescriptor(navigator, 'connection');
    Object.defineProperty(navigator, 'connection', { configurable: true, value: { saveData: true } });
    addCleanup(() => {
      if (origConn) Object.defineProperty(navigator, 'connection', origConn);
      else delete (navigator as { connection?: unknown }).connection;
    });

    const { screens, loaded } = trackingScreens(['overview', 'datasets', 'runs']);
    mountApp('#/', { screens });
    await vi.advanceTimersByTimeAsync(5000);
    flush();
    expect(loaded).toEqual(['overview']);
  });

  it('lazy-loads ShortcutsDialog on first open, caches it across close/reopen, and retries after a fetch failure', async () => {
    let attempts = 0;
    const loadShortcuts = vi.fn(async () => {
      if (++attempts === 1) throw new TypeError('Failed to fetch dynamically imported module');
      return fakeOverlay('shortcuts');
    });
    mountApp('#/', { screens: screensOf({ overview: 'the overview' }), loadShortcuts });
    await until(() => main().querySelector('.fake'), 'the overview');

    expect(loadShortcuts).not.toHaveBeenCalled();
    expect(target.querySelector('.lazy-shortcuts')).toBeNull();

    press('?');
    await settle();
    expect(loadShortcuts).toHaveBeenCalledTimes(1);
    expect(target.querySelector('.lazy-shortcuts')).toBeNull();
    const errToast = toast.items.find((t) => t.tone === 'error' && t.title === 'Could not load keyboard shortcuts');
    expect(errToast).toBeDefined();
    expect(errToast?.action).toBeUndefined();

    press('?');
    await until(() => target.querySelector('.lazy-shortcuts[data-open="true"]'), 'lazy shortcuts dialog');
    expect(loadShortcuts).toHaveBeenCalledTimes(2);
    expect(toast.items.some((t) => t.key === 'shortcuts')).toBe(false);

    target.querySelector<HTMLButtonElement>('.close-shortcuts')!.click();
    flush();
    expect(target.querySelector('.lazy-shortcuts')?.getAttribute('data-open')).toBe('false');

    press('?');
    expect(target.querySelector('.lazy-shortcuts')?.getAttribute('data-open')).toBe('true');
    expect(loadShortcuts).toHaveBeenCalledTimes(2);
  });

  it('Escape cancels a pending lazy ShortcutsDialog open without navigating back on a detail page', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const pending = deferred<{ default: (p: { open?: boolean }) => JSX.Element }>();
    const loadShortcuts = vi.fn(() => pending.promise);
    mountApp('#/runs/run_7d1e', { screens: screensOf({ run: 'the run detail' }), loadShortcuts });
    await until(() => main().querySelector('.fake'), 'the run detail');

    press('?');
    expect(loadShortcuts).toHaveBeenCalledTimes(1);
    press('Escape');
    expect(go).not.toHaveBeenCalled();

    pending.resolve({ default: (p: { open?: boolean }) => <div class="lazy-shortcuts" data-open={String(!!p.open)} /> });
    await until(() => target.querySelector('.lazy-shortcuts'), 'cached shortcuts component');
    expect(target.querySelector('.lazy-shortcuts')?.getAttribute('data-open')).toBe('false');
  });

  it('offers Reload on the error toast when lazy ShortcutsDialog or CommandPalette fails to evaluate', async () => {
    mountApp('#/', {
      screens: screensOf({ overview: 'the overview' }),
      loadShortcuts: vi.fn(async () => { throw new SyntaxError('Unexpected token <'); }),
      loadPalette: vi.fn(async () => { throw new ReferenceError('paletteInit is not defined'); }),
    });
    await until(() => main().querySelector('.fake'), 'the overview');

    press('?');
    await until(() => toast.items.some((t) => t.key === 'shortcuts'), 'shortcuts eval error toast');
    expect(toast.items.find((t) => t.key === 'shortcuts')?.action?.label).toBe('Reload');

    press('k', { ctrlKey: true });
    await until(() => toast.items.some((t) => t.key === 'palette'), 'palette eval error toast');
    expect(toast.items.find((t) => t.key === 'palette')?.action?.label).toBe('Reload');
  });
});

describe('lazy CommandPalette', () => {
  beforeEach(patchDialog);

  it('defers loading until first Ctrl+K, retries after fetch failure, and caches across close/reopen via Cmd+K and header button', async () => {
    let attempts = 0;
    const loadPalette = vi.fn(async () => {
      if (++attempts === 1) throw new TypeError('Failed to fetch dynamically imported module');
      return fakeOverlay('palette');
    });
    mountApp('#/', { screens: screensOf({ overview: 'the overview' }), loadPalette });
    await until(() => main().querySelector('.fake'), 'the overview');

    expect(loadPalette).not.toHaveBeenCalled();
    expect(target.querySelector('.lazy-palette')).toBeNull();

    press('k', { ctrlKey: true });
    await until(() => toast.items.some((t) => t.tone === 'error' && t.title === 'Could not load command palette'), 'error toast');
    expect(toast.items.find((t) => t.key === 'palette')?.action).toBeUndefined();
    expect(loadPalette).toHaveBeenCalledTimes(1);
    expect(target.querySelector('.lazy-palette')).toBeNull();

    target.querySelector<HTMLButtonElement>('header button[aria-label="Search and commands"]')!.click();
    await until(() => target.querySelector('.lazy-palette[data-open="true"]'), 'lazy palette open');
    expect(loadPalette).toHaveBeenCalledTimes(2);
    expect(toast.items.some((t) => t.key === 'palette')).toBe(false);

    target.querySelector<HTMLButtonElement>('.close-palette')!.click();
    flush();
    expect(target.querySelector('.lazy-palette')?.getAttribute('data-open')).toBe('false');

    press('k', { metaKey: true });
    expect(target.querySelector('.lazy-palette')?.getAttribute('data-open')).toBe('true');
    expect(loadPalette).toHaveBeenCalledTimes(2);
  });

  it('buffers keystrokes typed while the palette chunk loads, suppresses background shortcuts, and focuses the real input', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const pending = deferred<typeof import('$lib/shell/CommandPalette')>();
    const loadPalette = vi.fn(() => pending.promise);
    mountApp('#/', { screens: screensOf({ overview: 'the overview' }), loadPalette });
    await until(() => main().querySelector('.fake'), 'the overview');

    press('k', { ctrlKey: true });
    for (const key of ['n', 'x', 'Backspace', 'e', 'w']) press(key);
    expect(go).not.toHaveBeenCalled();
    expect(loadPalette).toHaveBeenCalledTimes(1);

    pending.resolve(await import('$lib/shell/CommandPalette'));
    await until(() => target.querySelector<HTMLDialogElement>('dialog.palette[open] input'), 'real CommandPalette open');

    const input = target.querySelector<HTMLInputElement>('dialog.palette[open] input')!;
    expect(input.value).toBe('new');
    await until(() => document.activeElement === input, 'palette search input focused');
    expect(input.selectionStart).toBe(3);

    target.querySelector<HTMLButtonElement>('dialog.palette button[aria-label="Close"]')!.click();
    flush();
    press('k', { ctrlKey: true });
    expect(input.value).toBe('');
  });

  it('Escape and second Ctrl+K cancel a pending palette load without navigating back or popping open late', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const pending = deferred<{ default: (p: { open?: boolean; onshortcuts: () => void; takeInitialQuery?: () => string }) => JSX.Element }>();
    const loadPalette = vi.fn(() => pending.promise);
    mountApp('#/runs/run_7d1e', { screens: screensOf({ run: 'the run detail' }), loadPalette });
    await until(() => main().querySelector('.fake'), 'the run detail');

    press('k', { ctrlKey: true });
    press('a');
    press('Escape');
    expect(go).not.toHaveBeenCalled();

    press('k', { ctrlKey: true });
    press('b');
    press('k', { ctrlKey: true });
    expect(loadPalette).toHaveBeenCalledTimes(1);

    let seenSeed = 'UNSET';
    pending.resolve({
      default: (p) => {
        const open = bindable(p, 'open', false);
        return (
          <div class="lazy-palette" data-open={String(open.get())}>
            <button class="read-seed" onclick={() => (seenSeed = p.takeInitialQuery?.() ?? '')}>Seed</button>
          </div>
        );
      },
    });
    await until(() => target.querySelector('.lazy-palette'), 'cached palette component');
    expect(target.querySelector('.lazy-palette')?.getAttribute('data-open')).toBe('false');
    target.querySelector<HTMLButtonElement>('.read-seed')!.click();
    expect(seenSeed).toBe('');
  });

  it('closes an open ShortcutsDialog on Ctrl+K, navigates cleanly to the chosen route, and focuses the destination heading', async () => {
    const [realPalette, realShortcuts] = await Promise.all([import('$lib/shell/CommandPalette'), import('$lib/shell/ShortcutsDialog')]);
    mountApp('#/', {
      screens: screensOf({ overview: () => Promise.resolve(headingScreen('Overview')), models: () => Promise.resolve(headingScreen('Models')) }),
      loadPalette: () => Promise.resolve(realPalette),
      loadShortcuts: () => Promise.resolve(realShortcuts),
    });
    await until(() => main().querySelector('h1')?.textContent === 'Overview', 'Overview rendered');

    press('?');
    await until(() => target.querySelector<HTMLDialogElement>('dialog.shortcuts[open]'), 'ShortcutsDialog open');

    press('k', { ctrlKey: true });
    await until(() => target.querySelector<HTMLDialogElement>('dialog.palette[open] input'), 'CommandPalette open');
    expect(target.querySelector('dialog.shortcuts[open]')).toBeNull();

    const input = target.querySelector<HTMLInputElement>('dialog.palette[open] input')!;
    input.value = 'models';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flush();
    await until(() => target.querySelector('dialog.palette [role="option"][aria-selected="true"]')?.textContent?.includes('Models'), 'Models option selected');
    press('Enter', {}, input);

    await until(() => router.route.name === 'models' && main().querySelector('h1')?.textContent === 'Models', 'Models route rendered');
    expect(target.querySelector('dialog[open]')).toBeNull();
    await until(() => document.activeElement === main().querySelector('h1'), 'focus on Models heading');
  });

  it('closes ShortcutsDialog and CommandPalette on real history/path navigation, but keeps them open during same-path replace URL syncs', async () => {
    const [realPalette, realShortcuts] = await Promise.all([import('$lib/shell/CommandPalette'), import('$lib/shell/ShortcutsDialog')]);
    router.go('/playground', { replace: true });
    addCleanup(() => router.go('/', { replace: true }));
    mountApp('#/playground', {
      screens: screensOf({ playground: 'the playground', dataset: 'the dataset', models: 'the models' }),
      loadPalette: () => Promise.resolve(realPalette),
      loadShortcuts: () => Promise.resolve(realShortcuts),
    });
    await until(() => main().querySelector('.fake'), 'playground');

    press('k', { ctrlKey: true });
    await until(() => target.querySelector('dialog.palette[open]'), 'CommandPalette open');
    router.go('/playground?model=m_1&conf=0.35', { replace: true });
    await settle();
    expect(target.querySelector('dialog.palette[open]')).not.toBeNull();

    router.go('/datasets/ds_1', { replace: true });
    await until(() => main().textContent === 'the dataset', 'dataset');
    expect(target.querySelector('dialog.palette[open]')).toBeNull();

    press('?');
    await until(() => target.querySelector('dialog.shortcuts[open]'), 'ShortcutsDialog open');
    router.go('/datasets/ds_1?image=img_1');
    await until(() => !target.querySelector('dialog.shortcuts[open]'), 'ShortcutsDialog closed on history entry move');

    press('k', { ctrlKey: true });
    await until(() => target.querySelector('dialog.palette[open]'), 'CommandPalette open');
    router.route = parse('#/models');
    await until(() => main().textContent === 'the models', 'models');
    expect(target.querySelector('dialog.palette[open]')).toBeNull();
  });

  it('keeps CommandPalette closed if an unrelated modal dialog opens while its chunk is still loading', async () => {
    const pending = deferred<typeof import('$lib/shell/CommandPalette')>();
    mountApp('#/', { screens: screensOf({ overview: 'the overview' }), loadPalette: () => pending.promise });
    await until(() => main().querySelector('.fake'), 'overview');

    press('k', { ctrlKey: true });
    const modal = target.appendChild(document.createElement('dialog'));
    modal.setAttribute('open', '');
    pending.resolve(await import('$lib/shell/CommandPalette'));
    await settle();
    expect(target.querySelector('dialog.palette[open]')).toBeNull();
    modal.remove();
  });

  it('ignores a stale queued native close event when ShortcutsDialog is reopened via CommandPalette', async () => {
    const queuedCloses = queueDialogCloses();
    const [realPalette, realShortcuts] = await Promise.all([import('$lib/shell/CommandPalette'), import('$lib/shell/ShortcutsDialog')]);
    mountApp('#/', {
      screens: screensOf({ overview: 'the overview' }),
      loadPalette: () => Promise.resolve(realPalette),
      loadShortcuts: () => Promise.resolve(realShortcuts),
    });
    await until(() => main().querySelector('.fake'), 'overview');

    press('?');
    await until(() => target.querySelector('dialog.shortcuts[open]'), 'ShortcutsDialog open');
    press('k', { ctrlKey: true });
    await until(() => target.querySelector('dialog.palette[open] input'), 'CommandPalette open');
    const input = target.querySelector<HTMLInputElement>('dialog.palette[open] input')!;
    input.value = 'keyboard shortcuts';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flush();
    await until(() => target.querySelector('dialog.palette [role="option"][aria-selected="true"]')?.textContent?.includes('Keyboard shortcuts'), 'Keyboard shortcuts option selected');
    press('Enter', {}, input);
    await until(() => target.querySelector('dialog.shortcuts[open]'), 'ShortcutsDialog reopened');

    for (const dlg of queuedCloses.splice(0)) dlg.dispatchEvent(new Event('close'));
    flush();
    expect(target.querySelector('dialog.shortcuts[open]')).not.toBeNull();
    expect(target.querySelector('dialog.palette[open]')).toBeNull();
  });

  it('focuses #content on Skip to content without mutating the hash route to NotFound', async () => {
    history.replaceState(history.state, '', '#/settings');
    mountApp('#/settings', { screens: screensOf({ settings: 'the settings' }) });
    await until(() => main().querySelector('.fake'), 'settings screen');

    const skip = target.querySelector<HTMLAnchorElement>('a.skip')!;
    expect(skip).not.toBeNull();
    skip.focus();
    const click = new MouseEvent('click', { bubbles: true, cancelable: true });
    skip.dispatchEvent(click);
    flush();

    expect(click.defaultPrevented).toBe(true);
    expect(location.hash).toBe('#/settings');
    expect(router.route.name).toBe('settings');
    expect(document.activeElement).toBe(main());
  });

  it('cancels superseded focus frames on rapid route transitions and cleans up on unmount', async () => {
    const frames: { id: number; cb: FrameRequestCallback; cancelled: boolean }[] = [];
    let nextId = 0;
    const cancelSpy = vi.spyOn(globalThis, 'cancelAnimationFrame').mockImplementation((id: number) => {
      const f = frames.find((x) => x.id === id);
      if (f) f.cancelled = true;
    });
    vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((cb) => {
      const id = ++nextId;
      frames.push({ id, cb, cancelled: false });
      return id;
    });
    const view = mountApp('#/', {
      screens: screensOf({ overview: () => Promise.resolve(headingScreen('Overview')), models: () => Promise.resolve(headingScreen('Models')) }),
    });
    await until(() => main().querySelector('h1')?.textContent === 'Overview', 'Overview');

    router.route = parse('#/models');
    await until(() => main().querySelector('h1')?.textContent === 'Models' && frames.length >= 1, 'Models focus frame');
    const firstFrame = frames.at(-1)!;

    router.route = parse('#/');
    await until(() => main().querySelector('h1')?.textContent === 'Overview' && frames.length >= 2, 'Overview focus frame');
    expect(firstFrame.cancelled).toBe(true);
    expect(cancelSpy).toHaveBeenCalledWith(firstFrame.id);

    const secondFrame = frames.at(-1)!;
    view.unmount();
    expect(secondFrame.cancelled).toBe(true);
  });

  it('reopens the command palette on immediate Ctrl+K after Escape before queued native close fires', async () => {
    const queuedCloses = queueDialogCloses();
    mountApp('#/', { screens: screensOf({ overview: 'home' }) });
    await until(() => main().querySelector('.fake'), 'overview');

    press('k', { ctrlKey: true });
    await until(() => target.querySelector('dialog.palette[open]'), 'palette open');
    const dlg = target.querySelector<HTMLDialogElement>('dialog.palette')!;

    dlg.open = false;
    queuedCloses.push(dlg);
    press('k', { ctrlKey: true });
    expect(dlg.open).toBe(true);

    for (const d of queuedCloses.splice(0)) d.dispatchEvent(new Event('close'));
    flush();
    expect(target.querySelector('dialog.palette[open]')).not.toBeNull();
  });
});
