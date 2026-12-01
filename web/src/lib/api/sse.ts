// Fetch-backed SSE stream with silence watchdog (three missed 15 s keep-alives), backoff reconnect, and wake hooks.
import type { AccessWatch } from './access';
import type { Reachability } from './reach';
import type { BenchEventMap, LabelEventMap, RunEventMap } from './types';

/** Event handlers keyed by SSE `event:` name, plus `reconnect` and `connection` lifecycle callbacks. */
export type EventHandlers<M> = { [K in keyof M]?: (data: M[K]) => void } & {
  reconnect?: () => void;
  connection?: (state: 'open' | 'reconnecting') => void;
};

/** SSE event names for a training run (`GET /api/runs/{id}/events`). */
export const RUN_EVENTS: readonly (keyof RunEventMap)[] = ['status', 'step', 'epoch', 'log', 'queue', 'cloud'];
/** SSE event names for a labeling job (`GET /api/label/jobs/{id}/events`). */
export const LABEL_EVENTS: readonly (keyof LabelEventMap)[] = ['job', 'image', 'removed', 'reload', 'log'];
/** SSE event names for a benchmark (`GET /api/bench/benchmarks/{id}/events`). */
export const BENCH_EVENTS: readonly (keyof BenchEventMap)[] = ['bench', 'entry', 'loop', 'removed'];
/** Silence timeout (ms) before an unresponsive stream is aborted and reopened (3 × 15 s keep-alive). */
export const STREAM_SILENCE_MS = 45_000;

/** Reconnect backoff strategy. */
export interface Backoff {
  delay(attempt: number): number;
}

/** Default exponential backoff: 1 s, 2 s, 4 s, 8 s, capped at 15 s. */
export const defaultBackoff: Backoff = { delay: (attempt) => Math.min(15_000, 1000 * 2 ** attempt) };

/** Incremental SSE text parser: invokes `emit(eventName, data)` on each complete event, ignoring comments. */
export function sseParser(emit: (name: string, data: string) => void): (chunk: string) => void {
  let buf = '';
  let name = '';
  let data: string[] = [];
  const line = (l: string) => {
    if (l === '') {
      if (data.length) emit(name || 'message', data.join('\n'));
      name = '';
      data = [];
      return;
    }
    if (l.startsWith(':')) return;
    const colon = l.indexOf(':');
    const field = colon < 0 ? l : l.slice(0, colon);
    let value = colon < 0 ? '' : l.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') name = value;
    else if (field === 'data') data.push(value);
  };
  return (chunk) => {
    buf += chunk;
    // Defer a trailing `\r` in case the next chunk starts with `\n`.
    const end = buf.endsWith('\r') ? buf.length - 1 : buf.length;
    const lines = buf.slice(0, end).split(/\r\n|\r|\n/);
    buf = (lines.pop() ?? '') + buf.slice(end);
    for (const l of lines) line(l);
  };
}

/** Optional reachability, access, and recovery hooks wired from `HttpApi` / `Hub`. */
export interface StreamWatch {
  reach?: Reachability;
  access?: AccessWatch;
  onRecover?: (fn: () => void) => () => void;
}

/** Opens an SSE stream at `url`, dispatching JSON payloads for `events`; returns a close function. */
export function openEventStream<M>(
  url: string,
  events: readonly (keyof M & string)[],
  handlers: EventHandlers<M>,
  backoff: Backoff = defaultBackoff,
  silence: number = STREAM_SILENCE_MS,
  watch?: StreamWatch,
): () => void {
  const wanted = new Set<string>(events);
  let closed = false;
  let attempt = 0;
  let hadError = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let watchdog: ReturnType<typeof setTimeout> | undefined;
  let ctrl: AbortController | null = null;
  let heard = 0;

  const clearTimers = () => { clearTimeout(timer); timer = undefined; clearTimeout(watchdog); watchdog = undefined; };
  const emit = (name: string, data: string) => {
    if (!wanted.has(name)) return;
    const handler = handlers[name as keyof M] as ((d: unknown) => void) | undefined;
    if (!handler) return;
    try { handler(JSON.parse(data)); } catch (e) { console.warn(`bad SSE '${name}' payload`, e); }
  };

  const drop = (notifyReachFailed = true, immediate = false) => {
    if (closed) return;
    const old = ctrl;
    ctrl = null;
    old?.abort();
    clearTimers();
    hadError = true;
    if (notifyReachFailed) watch?.reach?.failed();
    handlers.connection?.('reconnecting');
    if (immediate) {
      attempt = 0;
      void connect();
      return;
    }
    timer = setTimeout(() => { timer = undefined; void connect(); }, backoff.delay(attempt++));
  };

  const checkSilence = () => {
    if (closed || ctrl === null) return;
    const idle = Date.now() - heard;
    if (idle >= silence) drop();
    else watchdog = setTimeout(checkSilence, silence - idle);
  };

  const wake = () => {
    if (closed) return;
    if (ctrl === null && timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
      attempt = 0;
      void connect();
    } else if (ctrl !== null && Date.now() - heard >= silence) drop(true, true);
  };
  const onVisible = () => { if (typeof document !== 'undefined' && document.visibilityState === 'visible') wake(); };
  const hasWin = typeof window !== 'undefined' && typeof window.addEventListener === 'function';
  const hasDoc = typeof document !== 'undefined' && typeof document.addEventListener === 'function';
  if (hasWin) window.addEventListener('online', wake);
  if (hasDoc) document.addEventListener('visibilitychange', onVisible);
  const offRecover = watch?.onRecover?.(wake);

  const connect = async () => {
    if (closed) return;
    const my = new AbortController();
    ctrl = my;
    heard = Date.now();
    clearTimeout(watchdog);
    watchdog = setTimeout(checkSilence, silence);
    const seen = watch?.access?.checks ?? 0;
    let res: Response;
    try {
      res = await fetch(url, { headers: { accept: 'text/event-stream' }, cache: 'no-store', signal: my.signal });
    } catch {
      if (ctrl === my) drop();
      return;
    }
    if (ctrl !== my) return void res.body?.cancel().catch(() => {});
    if (res.status === 401 || res.status === 403) {
      res.body?.cancel().catch(() => {});
      watch?.reach?.ok();
      watch?.access?.refused(seen);
      return drop(false);
    }
    if (!res.ok) {
      res.body?.cancel().catch(() => {});
      const outage = res.status === 500 || (res.status >= 502 && res.status <= 504);
      if (!outage) watch?.reach?.ok();
      return drop(outage);
    }
    if (!res.body || !(res.headers.get('content-type') ?? '').includes('text/event-stream')) {
      res.body?.cancel().catch(() => {});
      return drop();
    }
    heard = Date.now();
    attempt = 0;
    watch?.reach?.ok();
    handlers.connection?.('open');
    if (hadError) { hadError = false; handlers.reconnect?.(); }
    const feed = sseParser(emit);
    const decoder = new TextDecoder();
    const reader = res.body.getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (ctrl !== my) return;
        if (done) {
          const tail = decoder.decode();
          if (tail) feed(tail);
          break;
        }
        heard = Date.now();
        feed(decoder.decode(value, { stream: true }));
      }
    } catch {
      // Aborted or broken stream: `ctrl === my` below decides whether to reconnect.
    }
    if (ctrl === my) drop();
  };

  void connect();
  return () => {
    closed = true;
    clearTimers();
    if (hasWin) window.removeEventListener('online', wake);
    if (hasDoc) document.removeEventListener('visibilitychange', onVisible);
    offRecover?.();
    const old = ctrl;
    ctrl = null;
    old?.abort();
  };
}
