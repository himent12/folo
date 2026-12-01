// CDP Network event accounting for scripts/perf.mjs: counts HTTP requests and wire bytes up to a timestamp.

export const isStream = (/** @type {string} */ u) => {
  try {
    return /\/events$/.test(new URL(u).pathname);
  } catch {
    return false;
  }
};

/**
 * @typedef {{ id: string, hop: number, ts: number, url: string, kind: 'sent' | 'bytes', n: number, loader: string }} WireEvent
 * @typedef {{ cached: Set<string>, events: WireEvent[], inflight: Map<string, string>, streams: Set<string>, last: number, stale: Set<string>,
 *   upTo(t: number, from?: number): { bytes: number, requests: number, urls: string[] }, reset(): void }} Wire
 */

const fromCache = (/** @type {any} */ r) => !!(r?.fromDiskCache || r?.fromPrefetchCache || r?.fromServiceWorker);

/**
 * Follows CDP `Network.*` events and exposes `upTo(t, from)` for wire counts cut at `t`.
 * @param {{ on(event: string, f: (e: any) => void): unknown }} cdp
 * @param {() => number} now
 * @returns {Wire}
 */
export function wireOf(cdp, now = Date.now) {
  /** @type {Map<string, string>} */ const urlOf = new Map();
  /** @type {Map<string, number>} */ const hopOf = new Map();
  /** @type {Map<string, string>} */ const loaderOf = new Map();
  /** @type {Wire} */
  const wire = {
    cached: new Set(),
    events: [],
    inflight: new Map(),
    streams: new Set(),
    last: now(),
    stale: new Set(),
    upTo(t, from = -Infinity) {
      let bytes = 0;
      /** @type {string[]} */
      const urls = [];
      for (const e of this.events) {
        if (e.ts > t || e.ts < from || this.stale.has(e.loader) || this.cached.has(`${e.id}#${e.hop}`)) continue;
        if (e.kind === 'sent') urls.push(e.url);
        else bytes += e.n;
      }
      return { bytes, requests: urls.length, urls };
    },
    reset() {
      this.cached.clear();
      this.events.length = 0;
      for (const l of loaderOf.values()) if (l) this.stale.add(l);
    },
  };
  const hopKey = (/** @type {string} */ id) => `${id}#${hopOf.get(id) ?? 0}`;
  const touch = (/** @type {string} */ id) => {
    const u = urlOf.get(id);
    if (u === undefined || !(wire.streams.has(id) || isStream(u))) wire.last = now();
  };
  const push = (/** @type {string} */ id, /** @type {number} */ ts, /** @type {'sent' | 'bytes'} */ kind, /** @type {number} */ n) =>
    wire.events.push({ id, hop: hopOf.get(id) ?? 0, ts, url: urlOf.get(id) ?? '', kind, n, loader: loaderOf.get(id) ?? '' });

  cdp.on('Network.requestWillBeSent', (e) => {
    if (!/^https?:/.test(e.request.url)) return;
    if (e.redirectResponse) {
      if (fromCache(e.redirectResponse)) wire.cached.add(hopKey(e.requestId));
      push(e.requestId, e.timestamp, 'bytes', e.redirectResponse.encodedDataLength ?? 0);
      hopOf.set(e.requestId, (hopOf.get(e.requestId) ?? 0) + 1);
    }
    urlOf.set(e.requestId, e.request.url);
    loaderOf.set(e.requestId, e.loaderId ?? '');
    wire.inflight.set(e.requestId, e.request.url);
    touch(e.requestId);
    push(e.requestId, e.timestamp, 'sent', 1);
  });
  cdp.on('Network.requestServedFromCache', (e) => void wire.cached.add(hopKey(e.requestId)));
  cdp.on('Network.responseReceived', (e) => {
    if (!urlOf.has(e.requestId)) return;
    if (/event-stream/.test(e.response.mimeType)) wire.streams.add(e.requestId);
    if (fromCache(e.response)) wire.cached.add(hopKey(e.requestId));
    touch(e.requestId);
    push(e.requestId, e.timestamp, 'bytes', e.response.encodedDataLength ?? 0);
  });
  cdp.on('Network.dataReceived', (e) => {
    if (!urlOf.has(e.requestId)) return;
    touch(e.requestId);
    push(e.requestId, e.timestamp, 'bytes', e.encodedDataLength);
  });
  cdp.on('Network.loadingFinished', (e) => {
    if (!urlOf.has(e.requestId)) return;
    touch(e.requestId);
    wire.inflight.delete(e.requestId);
    let had = 0, hop = 0;
    for (const x of wire.events) {
      if (x.id !== e.requestId) continue;
      if (x.kind === 'sent') hop = had;
      else had += x.n;
    }
    const more = e.encodedDataLength - (had - hop);
    if (more > 0) push(e.requestId, e.timestamp, 'bytes', more);
  });
  cdp.on('Network.loadingFailed', (e) => {
    if (!urlOf.has(e.requestId)) return;
    touch(e.requestId);
    wire.inflight.delete(e.requestId);
  });
  return wire;
}

/**
 * Waits until no non-stream request is inflight and none has moved for `quiet` ms (up to `max` ms).
 * @param {Pick<Wire, 'inflight' | 'streams' | 'last'>} wire
 * @param {(ms: number) => Promise<unknown>} sleep
 */
export async function settleRequests(wire, sleep, quiet = 500, max = 15_000, now = Date.now) {
  const out = () => [...wire.inflight].filter(([id, u]) => !wire.streams.has(id) && !isStream(u));
  for (const end = now() + max; now() < end; ) {
    if (!out().length && now() - wire.last >= quiet) return;
    await sleep(25);
  }
  throw new Error(`the requests never went quiet within ${max / 1000} s: ${out().slice(0, 5).map(([, u]) => new URL(u).pathname).join(', ')}`);
}
