// Hash router (`#/runs/run_7d1e`) for static file servers including `folo serve`; path URLs redirect to hash on load.

import { computed, signal } from 'fw';

export type RouteName =
  | 'overview'
  | 'datasets'
  | 'dataset'
  | 'label-jobs'
  | 'label-job'
  | 'runs'
  | 'run-new'
  | 'run-compare'
  | 'run'
  | 'models'
  | 'model'
  | 'benchmarks'
  | 'benchmark'
  | 'bench-entry'
  | 'bench-compare'
  | 'bench-loop'
  | 'playground'
  | 'settings'
  | 'not-found';

export interface Route {
  name: RouteName;
  params: Record<string, string>;
  query: URLSearchParams;
  path: string;
}

const table: [RouteName, RegExp, string[]][] = [
  ['overview', /^\/$/, []],
  ['datasets', /^\/datasets$/, []],
  ['label-jobs', /^\/datasets\/label$/, []],
  ['label-job', /^\/datasets\/label\/([^/]+)$/, ['id']],
  ['dataset', /^\/datasets\/([^/]+)$/, ['id']],
  ['runs', /^\/runs$/, []],
  ['run-new', /^\/runs\/new$/, []],
  ['run-compare', /^\/runs\/compare$/, []],
  ['run', /^\/runs\/([^/]+)$/, ['id']],
  ['models', /^\/models$/, []],
  ['model', /^\/models\/([^/]+)$/, ['id']],
  ['benchmarks', /^\/benchmarks$/, []],
  ['bench-compare', /^\/benchmarks\/([^/]+)\/compare$/, ['id']],
  ['bench-entry', /^\/benchmarks\/([^/]+)\/entries\/([^/]+)$/, ['id', 'entryId']],
  ['bench-loop', /^\/benchmarks\/([^/]+)\/loops\/([^/]+)$/, ['id', 'loopId']],
  ['benchmark', /^\/benchmarks\/([^/]+)$/, ['id']],
  ['playground', /^\/playground$/, []],
  ['settings', /^\/settings$/, []],
];

const SECTION: Partial<Record<RouteName, string>> = {
  dataset: 'datasets',
  'label-jobs': 'datasets',
  'label-job': 'datasets',
  run: 'runs',
  'run-new': 'runs',
  'run-compare': 'runs',
  model: 'models',
  benchmark: 'benchmarks',
  'bench-entry': 'benchmarks',
  'bench-compare': 'benchmarks',
  'bench-loop': 'benchmarks',
};

/** Parses `#/path?query` into a route. Exported for tests. */
export function parse(hash: string): Route {
  const raw = hash.replace(/^#/, '') || '/';
  const qIdx = raw.indexOf('?');
  const pathPart = qIdx < 0 ? raw : raw.slice(0, qIdx) || '/';
  const path = pathPart === '/' ? '/' : pathPart.replace(/\/+$/, '') || '/';
  const query = new URLSearchParams(qIdx < 0 ? '' : raw.slice(qIdx + 1));
  for (const [name, re, keys] of table) {
    const m = re.exec(path);
    if (!m) continue;
    const params: Record<string, string> = {};
    try {
      keys.forEach((k, i) => (params[k] = decodeURIComponent(m[i + 1] ?? '')));
    } catch {
      return { name: 'not-found', params: {}, query, path };
    }
    return { name, params, query, path };
  }
  return { name: 'not-found', params: {}, query, path };
}

/** The top-level section a route belongs to (for nav highlighting). */
export const section = (name: RouteName): string => SECTION[name] ?? name;

const PAGE_KEYS = new Set(['mock', 'scenario']);

/**
 * Rewrites a direct path URL under `base` (`/datasets` -> `/#/datasets`) into its hash route, keeping page query keys
 * (`mock`, `scenario`) outside the hash and any existing hash route intact. Returns null if no rewrite is needed.
 */
export function hashUrl(loc: { pathname: string; search: string; hash: string }, base = '/'): string | null {
  if (!loc.pathname.startsWith(base)) return null;
  const rest = loc.pathname.slice(base.length).replace(/^\/+|\/+$/g, '');
  if (!rest || rest === 'index.html') return null;
  if (loc.hash && loc.hash !== '#') return `${base}${loc.search}${loc.hash}`;
  const page = new URLSearchParams();
  const route = new URLSearchParams();
  for (const [k, v] of new URLSearchParams(loc.search)) (PAGE_KEYS.has(k) ? page : route).append(k, v);
  const q = (p: URLSearchParams) => (String(p) ? `?${p}` : '');
  return `${base}${q(page)}#/${rest}${q(route)}`;
}

if (typeof location !== 'undefined' && typeof history !== 'undefined') {
  const base = import.meta.env?.BASE_URL?.startsWith('/') ? import.meta.env.BASE_URL : '/';
  const to = hashUrl(location, base);
  if (to) history.replaceState(history.state, '', to);
}

/** Asked before navigation: `true` proceeds; `false` holds until the page calls `proceed()` or drops it. */
export type NavigationGuard = (to: Route, proceed: () => void) => boolean;

/** Emitted after moving to another history entry (not `replace`). */
export interface EntryChange {
  from: number;
  to: number;
  traverse: boolean;
}

const TRAVERSAL_MS = 1000;
const hashOf = (r: Route) => `#${r.path}${String(r.query) ? `?${r.query}` : ''}`;
const posOf = (state: unknown): number | null => {
  const pos = (state as { pos?: unknown } | null)?.pos;
  return typeof pos === 'number' ? pos : null;
};

/** Hash router tracking history positions (`pos`) so guards can hold Back/Forward/link moves without corrupting history. */
class Router {
  #location = signal<Route>(parse(typeof location === 'undefined' ? '' : location.hash));
  #hold = signal<((to: Route) => boolean) | null>(null);
  #shown: Route = this.#location.peek();
  #route = computed(() => {
    const to = this.#location.get();
    const hold = this.#hold.get();
    if (hold === null || !hold(to)) this.#shown = to;
    return this.#shown;
  });
  #guards = new Set<NavigationGuard>();
  #entryListeners = new Set<(e: EntryChange) => void>();
  #pos = 0;
  #travelling: { pos: number; on: boolean; timer: ReturnType<typeof setTimeout>; then: (() => void)[] } | null = null;

  /** The route on display (held on the previous screen while `holdWhile` is true). */
  get route(): Route { return this.#route.get(); }
  set route(v: Route) {
    this.#location.set(v);
    if (this.#hold.peek() === null) this.#shown = v;
  }
  /** The URL's route, ahead of `route` while held (e.g. next screen's chunk loading). */
  get location(): Route { return this.#location.get(); }
  /** Current tab history position (key for per-entry state). */
  get entry(): number { return this.#pos; }

  /** Holds `route` on display while `hold(to)` is true; returns cleanup. */
  holdWhile(hold: (to: Route) => boolean): () => void {
    this.#hold.set(() => hold);
    return () => { if (this.#hold.peek() === hold) this.#hold.set(null); };
  }

  /** Subscribes to history entry changes (`lib/shell/entryMemory`); returns cleanup. */
  onEntry(fn: (e: EntryChange) => void): () => void {
    this.#entryListeners.add(fn);
    return () => this.#entryListeners.delete(fn);
  }

  /** Registers a navigation guard; returns cleanup. */
  guard(guard: NavigationGuard): () => void {
    this.#guards.add(guard);
    return () => this.#guards.delete(guard);
  }

  constructor() {
    if (typeof window === 'undefined') return;
    this.#pos = posOf(history.state) ?? 0;
    this.#stamp(this.#pos);
    window.addEventListener('popstate', () => this.#moved());
    window.addEventListener('hashchange', () => this.#moved());
  }

  /** Navigate to an app path like `/runs/run_7d1e`. */
  go(path: string, opts: { replace?: boolean } = {}) {
    const hash = `#${path}`;
    const curHash = opts.replace ? location.hash : location.hash || '#/';
    if (!this.#travelling && curHash === hash && hashOf(parse(hash)) === hashOf(this.#location.peek())) return;
    const navigate = () => this.#settled(() => this.#navigate(hash, opts.replace));
    if (this.#allowed(parse(hash), navigate)) navigate();
  }

  #entered(from: number, to: number, traverse: boolean) {
    for (const fn of this.#entryListeners) fn({ from, to, traverse });
  }

  #settled(step: () => void) {
    if (this.#travelling) this.#travelling.then.push(step);
    else step();
  }

  #allowed(to: Route, proceed: () => void): boolean {
    const guards = [...this.#guards];
    const check = (start: number): boolean => {
      for (let i = start; i < guards.length; i++) {
        const g = guards[i]!;
        if (!this.#guards.has(g)) continue;
        let done = false;
        const once = () => {
          if (done) return;
          done = true;
          if (check(i + 1)) proceed();
        };
        if (!g(to, once)) return false;
      }
      return true;
    };
    return check(0);
  }

  #navigate(hash: string, replace = false) {
    this.#arrived();
    if (replace) {
      history.replaceState({ pos: this.#pos }, '', hash);
      this.route = parse(hash);
    } else if (location.hash !== hash) {
      const from = this.#pos;
      history.pushState({ pos: ++this.#pos }, '', hash);
      this.#entered(from, this.#pos, false);
      this.route = parse(hash);
    }
  }

  #stamp(pos: number) {
    history.replaceState({ ...(history.state as object | null), pos }, '');
  }

  #moved() {
    const hash = location.hash;
    const known = posOf(history.state);
    const travel = this.#travelling;
    if (travel) {
      if (known !== travel.pos) return;
      this.#arrived();
      const was = this.#pos;
      this.#pos = travel.pos;
      if (travel.on) {
        this.#entered(was, travel.pos, true);
        this.route = parse(hash);
      }
      travel.then.forEach((step) => this.#settled(step));
      return;
    }
    const pos = known ?? this.#pos + 1;
    const next = parse(hash);
    if (pos === this.#pos && hashOf(next) === hashOf(this.#location.peek())) return;
    const from = this.#pos;
    let syncing = true;
    let proceeded = false;
    const proceed = () => {
      if (syncing) { proceeded = true; return; }
      this.#settled(() => (known === null ? this.#navigate(hash) : this.#travel(pos, true)));
    };
    let ok = false;
    try { ok = this.#allowed(next, proceed); } finally { syncing = false; }
    if (ok || proceeded) {
      if (known === null) this.#stamp(pos);
      this.#pos = pos;
      if (pos !== from) this.#entered(from, pos, known !== null);
      this.route = next;
    } else {
      this.#pos = pos;
      this.#travel(from, false);
    }
  }

  #travel(pos: number, on: boolean) {
    this.#arrived();
    if (pos === this.#pos) return;
    const page = hashOf(this.location);
    const then: (() => void)[] = [];
    const timer = setTimeout(() => {
      this.#travelling = null;
      if (on) {
        const was = this.#pos;
        const nextPos = posOf(history.state) ?? this.#pos;
        this.#pos = nextPos;
        if (nextPos !== was) this.#entered(was, nextPos, true);
        this.route = parse(location.hash);
      } else {
        this.#pos = pos;
        history.replaceState({ pos }, '', page);
      }
      then.forEach((step) => this.#settled(step));
    }, TRAVERSAL_MS);
    this.#travelling = { pos, on, timer, then };
    history.go(pos - this.#pos);
  }

  #arrived() {
    if (this.#travelling) clearTimeout(this.#travelling.timer);
    this.#travelling = null;
  }
}

export const router = new Router();

/** `href` for an app path. */
export const href = (path: string) => `#${path}`;
