// @vitest-environment happy-dom
// Shell, lazy screen loading, chunk failure recovery, focus management, preloading, and lazy overlays.
import { bindable, flush, onMount } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createTestScope, deferred, pressKey, render, settle, until, type Rendered } from '../framework/testing';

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
const screen = (text: string): ScreenModule => ({ default: () => <p class="fake">{text}</p> });
const headingScreen = (text: string): ScreenModule => ({ default: () => <h1 tabindex={-1} data-route-focus>{text}</h1> });
const screensOf = (map: Partial<Record<ScreenName, string | Loader>>) =>
  new Screens((name) => { const e = map[name]; return typeof e === 'string' ? () => Promise.resolve(screen(e)) : e; });
const trackingScreens = (names: ScreenName[]) => {
  const loaded: ScreenName[] = [];
  return { screens: new Screens((name) => (names.includes(name) ? () => ((loaded.push(name)), Promise.resolve(screen(name))) : undefined)), loaded };
};
const press = (key: string, init: KeyboardEventInit = {}, on: EventTarget = window) => pressKey(on, key, init);
const fakeOverlay = (cls: string) => ({
  default: (p: { open?: boolean; onshortcuts?: () => void; takeInitialQuery?: () => string }) => {
    const open = bindable(p, 'open', false);
    return <div class={`lazy-${cls}`} data-open={String(open.get())}><button class={`close-${cls}`} onclick={() => open.set(false)}>Close</button></div>;
  },
});

const env = createTestScope({
  restoreMocks: true,
  afterMocks: () => {
    for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false);
    sessionStorage.clear(); hub.demoError = null; hub.demoSlow = false; router.route = parse('#/');
  },
});
const { defer: addCleanup, stubProp, stubRaf } = env;
let target: HTMLElement;
const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = target) => root.querySelector<T>(sel);
const main = () => q('main')!;
const mainButtons = () => [...main().querySelectorAll('button')].map((b) => b.textContent?.trim());
const mainBtn = (label: string) => [...main().querySelectorAll('button')].find((b) => b.textContent?.trim() === label)!;

function mountApp(hash: string, props: AppProps): Rendered {
  router.route = parse(hash);
  const view = render(() => <App {...props} />, target);
  return { container: view.container, unmount: addCleanup(view.unmount) };
}
async function mountReady(hash: string, props: AppProps, sel = '.fake') {
  const view = mountApp(hash, props); await until(() => q(sel, main()), `${hash} ${sel}`); return view;
}
const mountOverview = (extra: Omit<AppProps, 'screens'> = {}, sel = '.fake') => mountReady('#/', { screens: screensOf({ overview: 'the overview' }), ...extra }, sel);
const realOverlays = async () => {
  const [p, s] = await Promise.all([import('$lib/shell/CommandPalette'), import('$lib/shell/ShortcutsDialog')]);
  return { loadPalette: () => Promise.resolve(p), loadShortcuts: () => Promise.resolve(s) };
};
async function pickPaletteOption(query: string, optionText: string) {
  const input = await until(() => q<HTMLInputElement>('dialog.palette[open] input'), 'CommandPalette open');
  input.value = query; input.dispatchEvent(new Event('input', { bubbles: true })); flush();
  await until(() => q('dialog.palette [role="option"][aria-selected="true"]')?.textContent?.includes(optionText), `${optionText} option selected`);
  press('Enter', {}, input);
}
function queueDialogCloses() {
  const queued: HTMLDialogElement[] = [];
  stubProp(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; queued.push(this); }, writable: true });
  return { queued, drain: () => { for (const d of queued.splice(0)) d.dispatchEvent(new Event('close')); flush(); } };
}
const failOnceModels = () => {
  let tries = 0;
  return { screens: screensOf({ models: () => (++tries === 1 ? Promise.reject(new TypeError('Failed to fetch dynamically imported module')) : Promise.resolve(screen('the models'))) }), tries: () => tries };
};
const stubIdle = () => {
  const g = globalThis as { requestIdleCallback?: (cb: () => void) => number; cancelIdleCallback?: (id: number) => void };
  const [origIdle, origCancel] = [g.requestIdleCallback, g.cancelIdleCallback];
  addCleanup(() => {
    if (origIdle !== undefined) g.requestIdleCallback = origIdle; else delete g.requestIdleCallback;
    if (origCancel !== undefined) g.cancelIdleCallback = origCancel; else delete g.cancelIdleCallback;
  });
  return g;
};

beforeEach(() => { vi.spyOn(hub, 'connect').mockResolvedValue(); hub.api = new MockApi('normal', 0); hub.mode = 'mock'; target = env.hostEl('div'); });
afterEach(env.reset);

describe('App routing, chunk recovery, scroll restoration & crashes', () => {
  it('keeps displayed screen & route while next chunk loads, and recovers on chunk fetch/eval/demo errors', async () => {
    const run = vi.spyOn(MockApi.prototype, 'run'), events = vi.spyOn(MockApi.prototype, 'runEvents'), model = deferred<ScreenModule>();
    const v0 = mountApp('#/runs/run_7d1e', { screens: screensOf({ run: () => Promise.resolve(RunScreen), model: () => model.promise }) });
    await until(() => run.mock.calls.length > 0 && q('.page', main()), 'the run page');
    router.route = parse('#/models/model_b'); await settle();
    expect([router.location.params.id, router.route.params.id, Boolean(q('.page', main()))]).toEqual(['model_b', 'run_7d1e', true]);
    model.resolve(screen('the model page')); await until(() => q('.fake', main()), 'the model page');
    expect([router.route.params.id, main().textContent]).toEqual(['model_b', 'the model page']); await settle();
    const ids = [...run.mock.calls, ...events.mock.calls].map((c) => c[0]);
    expect([ids.length > 0, ids.every((id) => id === 'run_7d1e')]).toEqual([true, true]); v0.unmount();

    expect([entryScript('<script>x()</script>\n<script type="module" crossorigin src="/assets/index-C2L3TdP8.js"></script>'), entryScript('<p>no app here</p>')]).toEqual(['/assets/index-C2L3TdP8.js', null]);
    for (const [served, says, btn] of [['/assets/index-NEW.js', 'Studio was updated', 'Reload'], ['/assets/index-OLD.js', 'Could not load this screen', 'Retry']] as const) {
      const origQ = document.querySelector.bind(document);
      const spy = vi.spyOn(document, 'querySelector').mockImplementation(((sel: string) => sel === 'script[type="module"][src]' ? Object.assign(document.createElement('div'), { getAttribute: () => '/assets/index-OLD.js' }) : origQ(sel)) as typeof document.querySelector);
      const fetchSpy = vi.fn(async () => new Response(`<!doctype html><script>theme()</script><script type="module" crossorigin src="${served}"></script>`));
      vi.stubGlobal('fetch', fetchSpy);
      const v = mountApp('#/runs', { screens: screensOf({ runs: () => Promise.reject(new TypeError('Failed to fetch dynamically imported module')) }) });
      await until(() => q('[role="alert"]', main()) && fetchSpy.mock.calls.length > 0, 'the error'); await settle();
      expect([q('.title', main())?.textContent, mainButtons()]).toEqual([says, [btn]]);
      v.unmount(); spy.mockRestore(); vi.unstubAllGlobals();
    }

    const m1 = failOnceModels(), v1 = await mountReady('#/models', { screens: m1.screens }, '[role="alert"]');
    expect([q('h1', main())?.textContent, q('.title', main())?.textContent, main().textContent?.includes('Failed to fetch dynamically imported module')]).toEqual(['Models', 'Could not load this screen', true]);
    const retry = mainBtn('Retry'); retry.focus(); retry.click();
    await until(() => q('.fake', main()), 'the models page'); expect([m1.tries(), q('[role="alert"]', main())]).toEqual([2, null]);
    await until(() => document.activeElement !== document.body && main().contains(document.activeElement), 'focus in the screen'); v1.unmount();

    const v2 = await mountReady('#/models', { screens: failOnceModels().screens }, '[role="alert"]'); await settle();
    const raf = stubRaf(), outside = target.appendChild(document.createElement('button'));
    const r2 = mainBtn('Retry'); r2.focus(); r2.click();
    await until(() => q('.fake', main()) && raf.queue.size > 0, 'the models page and its focus frame');
    outside.focus(); raf.flush(); expect(document.activeElement).toBe(outside); v2.unmount(); outside.remove();

    const m3 = failOnceModels(), v3 = await mountReady('#/models', { screens: m3.screens }, '[role="alert"]'); await settle();
    expect(m3.tries()).toBe(1); m3.screens.preloadHref('#/models');
    await until(() => q('.fake', main()), 'the models page'); expect(main().textContent).toBe('the models'); v3.unmount();

    const m4 = deferred<ScreenModule>(), v4 = await mountReady('#/runs', { screens: screensOf({ runs: 'the runs', model: () => m4.promise }) });
    router.route = parse('#/models/model_b'); await settle(); expect([main().textContent, router.route.name]).toEqual(['the runs', 'runs']);
    m4.reject(new TypeError('Failed to fetch dynamically imported module'));
    await until(() => q('[role="alert"]', main()), 'the error'); expect([router.route.name, q('.fake', main())]).toEqual(['model', null]); v4.unmount();

    const v5 = await mountReady('#/models', { screens: screensOf({ models: () => Promise.reject(new SyntaxError('Unexpected token <')) }) }, '[role="alert"]');
    expect([q('.title', main())?.textContent, main().textContent?.includes('Unexpected token <'), mainButtons()]).toEqual(['This screen could not be loaded', true, ['Reload']]); v5.unmount();

    hub.mode = 'connecting'; hub.demoError = new ReferenceError('mockInit is not defined');
    await mountOverview({}, '[role="alert"]');
    const conn = q('.conn')!;
    expect([q('.title', main())?.textContent, main().textContent?.includes('mockInit is not defined'), mainButtons(), q('.label', conn)?.textContent ?? conn.getAttribute('aria-label'), leaveDemoUrl('http://localhost:5173/?mock=1&scenario=error&keep=yes#/runs')])
      .toEqual(['Could not load demo data', true, ['Reload', 'Leave demo data'], 'Demo failed', 'http://localhost:5173/?keep=yes#/runs']);
  });

  it('restores entry scroll after chunk load, handles render crashes/disposal, skip link, and rapid focus frames', async () => {
    vi.useFakeTimers(); let y = 0;
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => { y = to; }) as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => 5000);
    router.route = parse('#/runs'); sessionStorage.setItem('folo.entries', JSON.stringify([[router.entry, { y: 600 }]]));
    const runs = deferred<ScreenModule>(), v0 = mountApp('#/runs', { screens: screensOf({ runs: () => runs.promise }) });
    await vi.advanceTimersByTimeAsync(1000); flush(); expect([main().textContent, restoringScroll()]).toEqual(['', true]);
    runs.resolve(screen('the runs')); await vi.advanceTimersByTimeAsync(1000); flush();
    expect([main().textContent, restoringScroll(), y]).toEqual(['the runs', false, 600]); v0.unmount(); vi.useRealTimers();

    vi.spyOn(console, 'error').mockImplementation(() => {});
    const v1 = await mountReady('#/', { screens: screensOf({ overview: 'the overview', settings: () => Promise.resolve({ default: () => { throw new TypeError('e.trim is not a function'); } }), runs: 'the runs' }) });
    router.route = parse('#/settings'); await until(() => !q('.fake', main()), 'the overview to go');
    expect([main().textContent?.includes('This page could not be shown'), main().textContent?.includes('e.trim is not a function'), mainButtons().some((b) => b?.includes('Reload'))]).toEqual([true, true, true]);
    router.route = parse('#/runs'); await until(() => main().textContent === 'the runs', 'the runs'); v1.unmount();

    let started = 0, stopped = 0;
    const Poller = () => (onMount(() => ((started++), () => stopped++)), <i>polls</i>), Thrower = (): JSX.Element => { throw new TypeError('the sibling broke'); };
    const v2 = await mountReady('#/', { screens: screensOf({ overview: 'the overview', settings: () => Promise.resolve({ default: () => <div><Poller /><Thrower /></div> }) }) });
    router.route = parse('#/settings'); await until(() => main().textContent?.includes('the sibling broke'), 'the crash'); await settle();
    expect(started - stopped).toBe(0); v2.unmount();

    history.replaceState(history.state, '', '#/settings');
    const v3 = await mountReady('#/settings', { screens: screensOf({ settings: 'the settings' }) });
    const skip = q<HTMLAnchorElement>('a.skip')!; expect(skip).not.toBeNull(); skip.focus();
    const click = new MouseEvent('click', { bubbles: true, cancelable: true }); skip.dispatchEvent(click); flush();
    expect([click.defaultPrevented, location.hash, router.route.name, document.activeElement === main()]).toEqual([true, '#/settings', 'settings', true]); v3.unmount();

    const raf = stubRaf();
    const v4 = mountApp('#/', { screens: screensOf({ overview: () => Promise.resolve(headingScreen('Overview')), models: () => Promise.resolve(headingScreen('Models')) }) });
    await until(() => q('h1', main())?.textContent === 'Overview', 'Overview');
    router.route = parse('#/models'); await until(() => q('h1', main())?.textContent === 'Models' && raf.queue.size >= 1, 'Models focus frame');
    const firstId = [...raf.queue.keys()].at(-1)!;
    router.route = parse('#/'); await until(() => q('h1', main())?.textContent === 'Overview' && raf.cancel.mock.calls.length >= 1 && [...raf.queue.keys()].some((id) => id !== firstId), 'Overview focus frame');
    const secondId = [...raf.queue.keys()].find((id) => id !== firstId);
    expect([raf.queue.has(firstId), raf.cancel.mock.calls.some(([id]) => id === firstId), secondId !== undefined, secondId !== undefined && raf.queue.has(secondId)]).toEqual([false, true, true, true]);
    v4.unmount(); expect([raf.queue.has(secondId!), raf.cancel.mock.calls.some(([id]) => id === secondId)]).toEqual([false, true]);
  });
});

describe('G-chord, staggered route preloading & lazy overlays', () => {
  beforeEach(() => env.stubDialog({ dispatchClose: true }));

  it('guards G-chord, staggers idle preloading (timer, requestIdleCallback, Save-Data), and cancels cleanly', async () => {
    const screens = screensOf({ overview: 'the overview', runs: 'the runs' });
    const preloadAll = vi.spyOn(screens, 'preloadAll'), go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const v0 = await mountReady('#/', { screens });
    const input = target.appendChild(document.createElement('input'));
    input.focus(); press('g', {}, input); expect([preloadAll.mock.calls.length, q('.g-chord')]).toEqual([0, null]); input.remove();
    press('g', { ctrlKey: true }); expect([preloadAll.mock.calls.length, q('.g-chord')]).toEqual([0, null]);
    press('g'); expect([preloadAll.mock.calls.length, q('.g-chord')?.textContent?.includes('Runs')]).toEqual([1, true]);
    press('r'); await until(() => !q('.g-chord'), 'g-chord outro'); expect(go).toHaveBeenCalledWith('/runs'); v0.unmount();

    vi.useFakeTimers(); delete stubIdle().requestIdleCallback;
    const t1 = trackingScreens(['overview', 'run', 'datasets', 'runs', 'models', 'benchmarks', 'playground']);
    const v1 = mountApp('#/', { screens: t1.screens });
    for (const [ms, want] of [[0, ['overview']], [1000, ['overview', 'datasets', 'runs']], [250, ['overview', 'datasets', 'runs', 'models', 'benchmarks']]] as const) {
      await vi.advanceTimersByTimeAsync(ms); flush(); expect(t1.loaded).toEqual(want);
    }
    v1.unmount(); await vi.advanceTimersByTimeAsync(5000); expect(t1.loaded).toEqual(['overview', 'datasets', 'runs', 'models', 'benchmarks']);

    const g = stubIdle(), idleCallbacks = new Map<number, () => void>(); let nextId = 0;
    const cancelSpy = vi.fn((id: number) => void idleCallbacks.delete(id));
    g.requestIdleCallback = (cb) => (idleCallbacks.set(++nextId, cb), nextId); g.cancelIdleCallback = cancelSpy;
    const t2 = trackingScreens(['overview', 'datasets', 'runs', 'models']), v2 = mountApp('#/', { screens: t2.screens });
    await vi.advanceTimersByTimeAsync(1000); expect([t2.loaded, idleCallbacks.size]).toEqual([['overview'], 1]);
    const [id1, cb1] = [...idleCallbacks.entries()][0]!; idleCallbacks.delete(id1); cb1();
    await vi.advanceTimersByTimeAsync(250); expect([t2.loaded, idleCallbacks.size]).toEqual([['overview', 'datasets', 'runs'], 1]);
    v2.unmount(); expect([cancelSpy.mock.calls.length, idleCallbacks.size]).toEqual([1, 0]);

    const origConn = Object.getOwnPropertyDescriptor(navigator, 'connection');
    const connection = Object.assign(new EventTarget(), { saveData: true });
    Object.defineProperty(navigator, 'connection', { configurable: true, value: connection });
    addCleanup(() => { if (origConn) Object.defineProperty(navigator, 'connection', origConn); else delete (navigator as { connection?: unknown }).connection; });
    const t3 = trackingScreens(['overview', 'datasets', 'runs']);
    mountApp('#/', { screens: t3.screens, loadPalette: async () => fakeOverlay('palette') });
    await vi.advanceTimersByTimeAsync(5000); flush();
    expect(idleCallbacks.size).toBe(0);
    const runsLink = q('nav a[href="#/runs"]')!;
    for (const event of ['pointerover', 'focusin', 'touchstart']) runsLink.dispatchEvent(new Event(event, { bubbles: true }));
    press('g'); press('Escape'); press('k', { ctrlKey: true }); await vi.advanceTimersByTimeAsync(0); flush();
    expect(q('.lazy-palette')?.getAttribute('data-open')).toBe('true');
    expect(t3.loaded).toEqual(['overview']);
    router.route = parse('#/runs'); await vi.advanceTimersByTimeAsync(0); flush();
    expect(t3.loaded).toEqual(['overview', 'runs']);
    expect(main().textContent).toBe('runs');
    connection.saveData = false; connection.dispatchEvent(new Event('change')); flush();
    await vi.advanceTimersByTimeAsync(1000); expect(idleCallbacks.size).toBe(1);
    connection.saveData = true; connection.dispatchEvent(new Event('change')); flush();
    expect(idleCallbacks.size).toBe(0);
    expect(t3.loaded).toEqual(['overview', 'runs']);
    vi.useRealTimers();
  });

  it('lazy-loads overlays with retry/eval-error Reload/cancel/keystroke buffering/modal blocking', async () => {
    for (const cfg of [
      { key: 'shortcuts', prop: 'loadShortcuts' as const, title: 'Could not load keyboard shortcuts', first: () => press('?'), second: () => press('?'), reopen: () => press('?') },
      { key: 'palette', prop: 'loadPalette' as const, title: 'Could not load command palette', first: () => press('k', { ctrlKey: true }), second: () => q<HTMLButtonElement>('header button[aria-label^="Search and commands"]')!.click(), reopen: () => press('k', { metaKey: true }) },
    ]) {
      let attempts = 0;
      const loader = vi.fn(async () => (++attempts === 1 ? Promise.reject(new TypeError('Failed to fetch dynamically imported module')) : fakeOverlay(cfg.key)));
      const v = await mountOverview({ [cfg.prop]: loader }); expect([loader.mock.calls.length, q(`.lazy-${cfg.key}`)]).toEqual([0, null]);
      cfg.first(); const errToast = await until(() => toast.items.find((t) => t.tone === 'error' && t.title === cfg.title), 'error toast');
      expect([loader.mock.calls.length, q(`.lazy-${cfg.key}`), errToast.key, errToast.action]).toEqual([1, null, cfg.key, undefined]);
      cfg.second(); await until(() => q(`.lazy-${cfg.key}[data-open="true"]`), `lazy ${cfg.key} open`);
      expect([loader.mock.calls.length, toast.items.some((t) => t.key === cfg.key)]).toEqual([2, false]);
      q<HTMLButtonElement>(`.close-${cfg.key}`)!.click(); flush(); expect(q(`.lazy-${cfg.key}`)?.getAttribute('data-open')).toBe('false');
      cfg.reopen(); expect([q(`.lazy-${cfg.key}`)?.getAttribute('data-open'), loader.mock.calls.length]).toEqual(['true', 2]); v.unmount();
    }

    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const pS = deferred<{ default: (p: { open?: boolean }) => JSX.Element }>(), loadShortcuts = vi.fn(() => pS.promise);
    const vS = await mountReady('#/runs/run_7d1e', { screens: screensOf({ run: 'the run detail' }), loadShortcuts });
    press('?'); expect(loadShortcuts).toHaveBeenCalledTimes(1); press('Escape'); expect(go).not.toHaveBeenCalled();
    pS.resolve({ default: (p) => <div class="lazy-shortcuts" data-open={String(!!p.open)} /> });
    await until(() => q('.lazy-shortcuts'), 'cached shortcuts'); expect(q('.lazy-shortcuts')?.getAttribute('data-open')).toBe('false'); vS.unmount();

    const vEval = await mountOverview({ loadShortcuts: vi.fn(async () => { throw new SyntaxError('Unexpected token <'); }), loadPalette: vi.fn(async () => { throw new ReferenceError('paletteInit is not defined'); }) });
    for (const [key, trigger] of [['shortcuts', () => press('?')], ['palette', () => press('k', { ctrlKey: true })]] as const) {
      trigger(); await until(() => toast.items.some((t) => t.key === key), `${key} eval error toast`);
      expect(toast.items.find((t) => t.key === key)?.action?.label).toBe('Reload');
    }
    vEval.unmount();

    const pBuf = deferred<typeof import('$lib/shell/CommandPalette')>(), loadBuf = vi.fn(() => pBuf.promise);
    const vBuf = await mountOverview({ loadPalette: loadBuf });
    press('k', { ctrlKey: true }); for (const key of ['n', 'x', 'Backspace', 'e', 'w']) press(key);
    expect([go.mock.calls.length, loadBuf.mock.calls.length]).toEqual([0, 1]);
    pBuf.resolve(await import('$lib/shell/CommandPalette'));
    const input = await until(() => q<HTMLInputElement>('dialog.palette[open] input'), 'real CommandPalette open');
    expect(input.value).toBe('new'); await until(() => document.activeElement === input, 'palette search input focused'); expect(input.selectionStart).toBe(3);
    q<HTMLButtonElement>('dialog.palette button[aria-label="Close"]')!.click(); flush(); press('k', { ctrlKey: true }); expect(input.value).toBe(''); vBuf.unmount();

    const pCan = deferred<{ default: (p: { open?: boolean; onshortcuts: () => void; takeInitialQuery?: () => string }) => JSX.Element }>(), loadCan = vi.fn(() => pCan.promise);
    const vCan = await mountReady('#/runs/run_7d1e', { screens: screensOf({ run: 'the run detail' }), loadPalette: loadCan });
    press('k', { ctrlKey: true }); press('a'); press('Escape'); expect(go).not.toHaveBeenCalled();
    press('k', { ctrlKey: true }); press('b'); press('k', { ctrlKey: true }); expect(loadCan).toHaveBeenCalledTimes(1);
    let seenSeed = 'UNSET';
    pCan.resolve({ default: (p) => { const open = bindable(p, 'open', false); return <div class="lazy-palette" data-open={String(open.get())}><button class="read-seed" onclick={() => (seenSeed = p.takeInitialQuery?.() ?? '')}>Seed</button></div>; } });
    await until(() => q('.lazy-palette'), 'cached palette'); expect(q('.lazy-palette')?.getAttribute('data-open')).toBe('false');
    q<HTMLButtonElement>('.read-seed')!.click(); expect(seenSeed).toBe(''); vCan.unmount(); go.mockRestore();

    const pBlock = deferred<typeof import('$lib/shell/CommandPalette')>(), vBlock = await mountOverview({ loadPalette: () => pBlock.promise });
    press('k', { ctrlKey: true }); const modal = target.appendChild(document.createElement('dialog')); modal.setAttribute('open', '');
    pBlock.resolve(await import('$lib/shell/CommandPalette')); await settle(); expect(q('dialog.palette[open]')).toBeNull(); modal.remove(); vBlock.unmount();
  });

  it('handles real overlay transitions and history/path navigation', async () => {
    const overlays = await realOverlays();
    const vNav = mountApp('#/', { screens: screensOf({ overview: () => Promise.resolve(headingScreen('Overview')), models: () => Promise.resolve(headingScreen('Models')) }), ...overlays });
    await until(() => q('h1', main())?.textContent === 'Overview', 'Overview rendered');
    press('?'); await until(() => q('dialog.shortcuts[open]'), 'ShortcutsDialog open');
    press('k', { ctrlKey: true }); await until(() => q('dialog.palette[open] input'), 'CommandPalette open'); expect(q('dialog.shortcuts[open]')).toBeNull();
    await pickPaletteOption('models', 'Models');
    await until(() => router.route.name === 'models' && q('h1', main())?.textContent === 'Models', 'Models route rendered');
    expect(q('dialog[open]')).toBeNull(); await until(() => document.activeElement === q('h1', main()), 'focus on Models heading'); vNav.unmount();

    router.go('/playground', { replace: true }); addCleanup(() => router.go('/', { replace: true }));
    const vPath = await mountReady('#/playground', { screens: screensOf({ playground: 'the playground', dataset: 'the dataset', models: 'the models' }), ...overlays });
    press('k', { ctrlKey: true }); await until(() => q('dialog.palette[open]'), 'CommandPalette open');
    router.go('/playground?model=m_1&conf=0.35', { replace: true }); await settle(); expect(q('dialog.palette[open]')).not.toBeNull();
    router.go('/datasets/ds_1', { replace: true }); await until(() => main().textContent === 'the dataset', 'dataset'); expect(q('dialog.palette[open]')).toBeNull();
    press('?'); await until(() => q('dialog.shortcuts[open]'), 'ShortcutsDialog open');
    router.go('/datasets/ds_1?image=img_1'); await until(() => !q('dialog.shortcuts[open]'), 'ShortcutsDialog closed');
    press('k', { ctrlKey: true }); await until(() => q('dialog.palette[open]'), 'CommandPalette open');
    router.route = parse('#/models'); await until(() => main().textContent === 'the models', 'models'); expect(q('dialog.palette[open]')).toBeNull(); vPath.unmount();
  });

  it('ignores stale queued native close events on ShortcutsDialog reopen and immediate Ctrl+K', async () => {
    const closes = queueDialogCloses(), vRace = await mountOverview(await realOverlays());
    press('?'); await until(() => q('dialog.shortcuts[open]'), 'ShortcutsDialog open');
    press('k', { ctrlKey: true }); await pickPaletteOption('keyboard shortcuts', 'Keyboard shortcuts');
    await until(() => q('dialog.shortcuts[open]'), 'ShortcutsDialog reopened');
    closes.drain(); expect([Boolean(q('dialog.shortcuts[open]')), q('dialog.palette[open]')]).toEqual([true, null]); vRace.unmount();

    const closes2 = queueDialogCloses(); await mountReady('#/', { screens: screensOf({ overview: 'home' }) });
    press('k', { ctrlKey: true }); await until(() => q('dialog.palette[open]'), 'palette open');
    const dlg = q<HTMLDialogElement>('dialog.palette')!; dlg.open = false; closes2.queued.push(dlg);
    press('k', { ctrlKey: true }); expect(dlg.open).toBe(true); closes2.drain(); expect(q('dialog.palette[open]')).not.toBeNull();
  });
});
