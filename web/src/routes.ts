// The fw app's route table: each route maps to its own lazy screen chunk under src/routes/.
import { signal, untrack, type Component, type Signal } from 'fw';
import { retryFailedStyles } from '$lib/failedStyles';
import { parse, type RouteName } from '$lib/router';

/** Every route except not-found (App renders that itself), mapped to its file under src/routes/ (no extension). */
export const ROUTES: Record<Exclude<RouteName, 'not-found'>, string> = {
  'bench-compare': 'BenchCompare', 'bench-entry': 'BenchEntry', 'bench-loop': 'BenchLoop',
  benchmark: 'Benchmark', benchmarks: 'Benchmarks', dataset: 'Dataset', datasets: 'Datasets',
  'label-job': 'LabelJob', 'label-jobs': 'LabelJobs', model: 'Model', models: 'Models',
  overview: 'Overview', playground: 'Playground', world: 'World',
  run: 'Run', 'run-compare': 'RunCompare', 'run-new': 'RunNew', runs: 'Runs', settings: 'Settings',
};

export type ScreenName = Exclude<RouteName, 'not-found'>;
type ScreenComponent = Component<Record<string, never>>;
export type ScreenModule = { default: ScreenComponent };
export interface StaggerOptions { batch?: number; delayMs?: number; order?: readonly ScreenName[] }

const NAV_ORDER: readonly ScreenName[] = ['overview', 'datasets', 'runs', 'models', 'benchmarks', 'playground', 'world', 'settings'];
const STAGGER_ORDER: readonly ScreenName[] = [...NAV_ORDER, ...(Object.keys(ROUTES) as ScreenName[]).filter((n) => !NAV_ORDER.includes(n))];

/** Reactive lazy screen chunk loader with per-route caching, failure tracking, and idle staggered preloading. */
export class Screens {
  readonly #loaderOf: (name: ScreenName) => (() => Promise<ScreenModule>) | undefined;
  readonly #states = new Map<ScreenName, Signal<{ comp?: ScreenComponent; failed?: { error: unknown } }>>();
  readonly #loading = new Map<ScreenName, Promise<ScreenComponent | null>>();

  constructor(loaderOf: (name: ScreenName) => (() => Promise<ScreenModule>) | undefined) {
    this.#loaderOf = loaderOf;
  }

  #state(name: ScreenName) {
    let s = this.#states.get(name);
    if (s === undefined) this.#states.set(name, (s = signal({})));
    return s;
  }

  /** Loaded screen component, null when unported, or undefined while not yet loaded. Reactive. */
  screenOf(name: ScreenName): ScreenComponent | null | undefined {
    return this.#loaderOf(name) ? this.#state(name).get().comp : null;
  }

  /** Last load failure while the chunk remains unloaded. Reactive. */
  failure(name: ScreenName): { error: unknown } | undefined {
    if (!this.#loaderOf(name)) return undefined;
    const s = this.#state(name).get();
    return s.comp ? undefined : s.failed;
  }

  /** Loads a route's chunk (once; retried after a failure). State updates only asynchronously on settlement. */
  preload(name: ScreenName): Promise<ScreenComponent | null> {
    let p = this.#loading.get(name);
    if (p) return p;
    const load = this.#loaderOf(name);
    p = load
      ? load().then(
          (m) => (this.#state(name).set({ comp: m.default }), m.default),
          (e: unknown) => {
            this.#loading.delete(name);
            if (!untrack(() => this.#state(name).get().comp)) this.#state(name).set({ failed: { error: e } });
            throw e;
          },
        )
      : Promise.resolve(null);
    this.#loading.set(name, p);
    return p;
  }

  /** Preloads the screen an app hash link (`#/runs/run_7d1e`) leads to; anything else is ignored. */
  preloadHref(href: string | null | undefined): void {
    if (!href?.startsWith('#/')) return;
    const { name } = parse(href);
    if (name !== 'not-found') void this.preload(name).catch(() => {});
  }

  /** Preloads every screen (for keyboard jumps or command palette). */
  preloadAll(): void {
    for (const name of Object.keys(ROUTES) as ScreenName[]) void this.preload(name).catch(() => {});
  }

  /** Preloads remaining screens in small idle batches (nav screens first). Returns a cancel function. */
  preloadStaggered(opts: StaggerOptions = {}): () => void {
    const batch = Math.max(1, opts.batch ?? 2), delayMs = opts.delayMs ?? 250;
    const queue = (opts.order ?? STAGGER_ORDER).filter((name) => !!this.#loaderOf(name));
    let i = 0, cancelled = false, timer: ReturnType<typeof setTimeout> | undefined, idleId: number | undefined;
    const g = globalThis as { requestIdleCallback?: (f: () => void, o?: { timeout: number }) => number; cancelIdleCallback?: (id: number) => void };

    const nextIdle = () => {
      if (cancelled || i >= queue.length) return;
      if (g.requestIdleCallback) idleId = g.requestIdleCallback(() => ((idleId = undefined), step()), { timeout: 2000 });
      else step();
    };
    const step = () => {
      if (cancelled) return;
      const pending: Promise<unknown>[] = [];
      while (i < queue.length && pending.length < batch) {
        const name = queue[i++]!;
        if (this.#loading.has(name) || untrack(() => this.#state(name).get().comp) !== undefined) continue;
        pending.push(this.preload(name).catch(() => {}));
      }
      if (i < queue.length) void Promise.allSettled(pending).then(() => { if (!cancelled) timer = setTimeout(() => ((timer = undefined), nextIdle()), delayMs); });
    };

    nextIdle();
    return () => {
      cancelled = true;
      if (timer !== undefined) clearTimeout(timer);
      if (idleId !== undefined) g.cancelIdleCallback?.(idleId);
    };
  }
}

const files = import.meta.glob<ScreenModule>(['./routes/*.tsx', '!./routes/*.test.tsx', '!./routes/*.testing.tsx', '!./routes/NotFound.tsx']);

/** The app's screens; each load retries previously failed stylesheets without blocking the chunk. */
export const screens = new Screens((name) => {
  const load = files[`./routes/${ROUTES[name]}.tsx`];
  return load && (() => (void retryFailedStyles(), load()));
});

/** Loads a route's chunk (see `Screens.preload`). */
export const preload = (name: ScreenName) => screens.preload(name);
