// Performance of Studio on the production build, alone or against a baseline (`--baseline-dist` / `--ref`), plus CDP Network accounting (`wireOf`, `settleRequests`).
//   node scripts/perf.mjs [--runs 5] [--out dir] [--api url | --folo bin [--base-folo bin]] [--only bundle,cold,warm,nav,live,large] [--net rtt,Mbps] [--served base=url,app=url] [--long-runs N] [--cycles 20] [--live-secs 15] [--baseline-dist dir | --ref gitref] [--app app|base|both]
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { cpus, totalmem } from 'node:os';
import { join, resolve } from 'node:path';
import { brotliCompressSync, constants as zc, gzipSync } from 'node:zlib';
import { buildApps, check, defaultOut, elapsed, fetchJson, isMain, launchBrowser, median, opt, rootFrom, serveVite, spawnFolo, timeStamp } from './entries.mjs';

export const isStream = (/** @type {string} */ u) => { try { return /\/events$/.test(new URL(u).pathname); } catch { return false; } };
/** @typedef {{ id: string, hop: number, ts: number, url: string, kind: 'sent' | 'bytes', n: number, loader: string }} WireEvent
 * @typedef {{ cached: Set<string>, events: WireEvent[], inflight: Map<string, string>, streams: Set<string>, last: number, stale: Set<string>, upTo(t: number, from?: number): { bytes: number, requests: number, urls: string[] }, reset(): void }} Wire */
const fromCache = (/** @type {any} */ r) => !!(r?.fromDiskCache || r?.fromPrefetchCache || r?.fromServiceWorker);

/** Follows CDP `Network.*` events and exposes `upTo(t, from)` for wire counts cut at `t`. @param {{ on(event: string, f: (e: any) => void): unknown }} cdp @param {() => number} now @returns {Wire} */
export function wireOf(cdp, now = Date.now) {
  /** @type {Map<string, string>} */ const urlOf = new Map(), loaderOf = new Map();
  /** @type {Map<string, number>} */ const hopOf = new Map();
  /** @type {Wire} */ const wire = {
    cached: new Set(), events: [], inflight: new Map(), streams: new Set(), last: now(), stale: new Set(),
    upTo(t, from = -Infinity) {
      let bytes = 0; /** @type {string[]} */ const urls = [];
      for (const e of this.events) if (e.ts <= t && e.ts >= from && !this.stale.has(e.loader) && !this.cached.has(`${e.id}#${e.hop}`))
        e.kind === 'sent' ? urls.push(e.url) : (bytes += e.n);
      return { bytes, requests: urls.length, urls };
    },
    reset() { this.cached.clear(); this.events.length = 0; for (const l of loaderOf.values()) if (l) this.stale.add(l); },
  };
  const hopKey = (id) => `${id}#${hopOf.get(id) ?? 0}`;
  const touch = (id) => { const u = urlOf.get(id); if (u === undefined || !(wire.streams.has(id) || isStream(u))) wire.last = now(); };
  const push = (id, ts, kind, n) => wire.events.push({ id, hop: hopOf.get(id) ?? 0, ts, url: urlOf.get(id) ?? '', kind, n, loader: loaderOf.get(id) ?? '' });
  cdp.on('Network.requestWillBeSent', (e) => {
    if (!/^https?:/.test(e.request.url)) return;
    if (e.redirectResponse) {
      if (fromCache(e.redirectResponse)) wire.cached.add(hopKey(e.requestId));
      push(e.requestId, e.timestamp, 'bytes', e.redirectResponse.encodedDataLength ?? 0);
      hopOf.set(e.requestId, (hopOf.get(e.requestId) ?? 0) + 1);
    }
    urlOf.set(e.requestId, e.request.url); loaderOf.set(e.requestId, e.loaderId ?? ''); wire.inflight.set(e.requestId, e.request.url);
    touch(e.requestId); push(e.requestId, e.timestamp, 'sent', 1);
  });
  cdp.on('Network.requestServedFromCache', (e) => void wire.cached.add(hopKey(e.requestId)));
  cdp.on('Network.responseReceived', (e) => {
    if (!urlOf.has(e.requestId)) return;
    if (/event-stream/.test(e.response.mimeType)) wire.streams.add(e.requestId);
    if (fromCache(e.response)) wire.cached.add(hopKey(e.requestId));
    touch(e.requestId); push(e.requestId, e.timestamp, 'bytes', e.response.encodedDataLength ?? 0);
  });
  cdp.on('Network.dataReceived', (e) => { if (urlOf.has(e.requestId)) (touch(e.requestId), push(e.requestId, e.timestamp, 'bytes', e.encodedDataLength)); });
  cdp.on('Network.loadingFinished', (e) => {
    if (!urlOf.has(e.requestId)) return;
    touch(e.requestId); wire.inflight.delete(e.requestId);
    let had = 0, hop = 0;
    for (const x of wire.events) if (x.id === e.requestId) x.kind === 'sent' ? (hop = had) : (had += x.n);
    if (e.encodedDataLength > had - hop) push(e.requestId, e.timestamp, 'bytes', e.encodedDataLength - (had - hop));
  });
  cdp.on('Network.loadingFailed', (e) => { if (urlOf.has(e.requestId)) (touch(e.requestId), wire.inflight.delete(e.requestId)); });
  return wire;
}

/** Waits until no non-stream request is inflight and none has moved for `quiet` ms (up to `max` ms). @param {Pick<Wire, 'inflight' | 'streams' | 'last'>} wire @param {(ms: number) => Promise<unknown>} sleep */
export async function settleRequests(wire, sleep, quiet = 500, max = 15_000, now = Date.now) {
  const out = () => [...wire.inflight].filter(([id, u]) => !wire.streams.has(id) && !isStream(u));
  for (const end = now() + max; now() < end; ) { if (!out().length && now() - wire.last >= quiet) return; await sleep(25); }
  throw new Error(`the requests never went quiet within ${max / 1000} s: ${out().slice(0, 5).map(([, u]) => new URL(u).pathname).join(', ')}`);
}

if (isMain(import.meta.url)) {
  const root = rootFrom(import.meta.url), args = process.argv.slice(2);
  const baselineDist = opt(args, '--baseline-dist'), ref = opt(args, '--ref'), appArg = opt(args, '--app') ?? (baselineDist || ref ? 'both' : 'app');
  check(['app', 'base', 'both'].includes(appArg), `--app ${appArg}: expected app, base or both`);
  check(appArg === 'app' || baselineDist || ref, `--app ${appArg} needs a baseline: --baseline-dist <dir> or --ref <git ref>`);
  const numOpt = (f, d) => Math.max(1, Number(opt(args, f) ?? d));
  const runs = numOpt('--runs', 5), longRuns = numOpt('--long-runs', Math.min(runs, 2)), cycles = numOpt('--cycles', 20), liveSecs = numOpt('--live-secs', 15);
  let api = opt(args, '--api');
  const folo = opt(args, '--folo'), baseFolo = opt(args, '--base-folo') ?? folo, servedArg = opt(args, '--served');
  check(!(api && folo), '--api and --folo: pick one');
  const served = servedArg ? Object.fromEntries(servedArg.split(',').map((kv) => { const [k, v] = kv.split('='); check((k === 'base' || k === 'app') && v, `--served ${servedArg}: expected base=<url>,app=<url>`); return [k, v.replace(/\/$/, '')]; })) : null;
  check(!(served && (api || folo)), '--served with --api or --folo: pick one');
  const phases = new Set((opt(args, '--only') ?? 'bundle,cold,nav,live,large').split(',').map((s) => s.trim())), netArg = opt(args, '--net');
  const net = netArg ? (() => { const [rtt, mbps] = netArg.split(',').map(Number); check(rtt >= 0 && mbps > 0, `--net ${netArg}: expected <rtt ms>,<Mbit/s>`); return { offline: false, latency: rtt, downloadThroughput: (mbps * 1e6) / 8, uploadThroughput: (mbps * 1e6) / 8 }; })() : null;
  const outDir = resolve(opt(args, '--out') ?? defaultOut(root, `perf/${timeStamp()}`)), started = Date.now(), VIEW = { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 };
  mkdirSync(outDir, { recursive: true });
  /** @typedef {'base' | 'app'} App */ /** @typedef {{ key: string, label: string, path: string, ready: string }} Screen */
  const apps = /** @type {App[]} */ (appArg === 'both' ? ['base', 'app'] : [appArg]);

  async function screens() {
    let run = 'run_7d1e', dataset = 'ds_fasteners';
    if (api) {
      const [rs, ds] = await Promise.all([fetchJson(`${api}/api/runs`), fetchJson(`${api}/api/datasets`)]);
      run = (rs.runs.find((r) => r.status === 'running') ?? rs.runs[0])?.id ?? run;
      dataset = ds.datasets.sort((a, b) => b.images - a.images)[0]?.id ?? dataset;
    }
    /** @type {Screen[]} */ const list = [
      ['overview', 'Overview', '/', 'table[aria-label="Recent runs"][aria-busy="false"] tbody tr'],
      ['runs', 'Runs', '/runs', 'table.runs[aria-busy="false"] tbody tr[data-row]'],
      ['run', `Run (${run}, live)`, `/runs/${run}`, 'main svg[aria-roledescription=chart] path'],
      ['dataset', `Dataset (${dataset})`, `/datasets/${dataset}`, 'main .cell img'],
      ['models', 'Models', '/models', 'table.models[aria-busy="false"] tbody tr'],
      ['playground', 'Playground', '/playground', 'main button.sample'],
      ['benchmarks', 'Benchmarks', '/benchmarks', 'table.benches[aria-busy="false"] tbody tr[data-row]'],
      ['settings', 'Settings', '/settings', 'body:has(.conn:is(.live, .mock)) main details.tech summary'],
    ].map(([key, label, path, ready]) => ({ key, label, path, ready }));
    return api && !(await fetch(`${api}/api/bench/benchmarks`)).ok ? list.filter((s) => s.key !== 'benchmarks') : list;
  }

  function buildRef(gitRef) {
    const tree = resolve(outDir, '.base-tree'), into = resolve(outDir, '.base-dist'), git = (a) => execFileSync('git', a, { cwd: root, stdio: 'inherit' });
    rmSync(tree, { recursive: true, force: true }); git(['worktree', 'add', '--detach', tree, gitRef]);
    try {
      const env = { ...process.env }; delete env.NODE_ENV;
      const studioDir = existsSync(join(tree, 'apps', 'studio', 'package.json')) ? join(tree, 'apps', 'studio') : join(tree, 'web');
      const npm = (a) => execFileSync('npm', a, { cwd: studioDir, stdio: 'inherit', shell: process.platform === 'win32', env });
      npm(['ci', '--include=dev', '--no-audit', '--no-fund']); npm(['exec', '--', 'vite', 'build', '--outDir', into, '--emptyOutDir']);
    } finally { git(['worktree', 'remove', '--force', tree]); }
    return into;
  }

  /** @type {Record<App, string>} */ const dists = { app: resolve(outDir, '.dist'), base: baselineDist ? resolve(baselineDist) : '' };
  if (apps.includes('app')) await buildApps(root, dists.app);
  if (apps.includes('base') && ref) dists.base = buildRef(ref);
  check(!apps.includes('base') || existsSync(join(dists.base, 'index.html')), `no index.html in the baseline build ${dists.base}`);
  const baseLabel = ref ? `\`${ref}\` (built from its Studio)` : baselineDist ? `\`${baselineDist}\`` : '';

  const servers = [], bases = /** @type {Record<App, string>} */ ({}), loadedUrls = new Set(), failures = [];
  let serverDied = '', chrome = '', browser = /** @type {any} */ (null), SCREENS = /** @type {Screen[]} */ ([]), byKey = /** @type {Record<string, Screen>} */ ({});

  async function startServers() {
    if (served) {
      for (const a of apps) {
        check(served[a], `--served names no server for ${a}`); bases[a] = served[a];
        check((await (await fetch(`${served[a]}/`)).text()) === readFileSync(join(dists[a], 'index.html'), 'utf8'), `--served ${a}=${served[a]} serves another build than ${dists[a]} (its index.html differs)`);
      }
      api = served[apps[0]]; return;
    }
    for (const [i, a] of apps.entries()) {
      const s = folo ? await spawnFolo(a === 'base' ? /** @type {string} */ (baseFolo) : folo, ['serve', '--json', '--mock', '--port', '0', '--web-dir', dists[a]], { onExit: (why) => (serverDied = `${a === 'base' ? baseFolo : folo} serve (${dists[a]}) exited (${why}) during the run`) })
        : await serveVite({ root, port: 5197 + i * 10, prod: true, outDir: dists[a], build: false, api });
      servers.push(s); bases[a] = s.base;
      if (folo) api ??= s.base;
    }
  }

  const url = (app, path) => `${bases[app]}/${api || served ? '' : '?mock=1'}#${path}`;
  function instrument(sel) {
    /** @type {any} */ const P = { sel, readyDom: null, ready: null, longtasks: [], raf: 0, onReady: null };
    Object.defineProperty(window, '__perf', { value: P });
    try { new PerformanceObserver((l) => { for (const e of l.getEntries()) P.longtasks.push([e.startTime, e.duration]); }).observe({ type: 'longtask', buffered: true }); } catch {}
    const raf = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = (cb) => raf((t) => (P.raf++, cb(t)));
    P.check = () => { if (P.readyDom === null && P.sel && document.querySelector(P.sel)) ((P.readyDom = performance.now()), raf(() => ((P.ready = performance.now()), P.onReady?.()))); };
    new MutationObserver(() => P.check()).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
  }
  const metrics = async (cdp) => Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map((m) => [m.name, m.value]));
  const afterGc = async (cdp) => (await cdp.send('HeapProfiler.collectGarbage'), await cdp.send('HeapProfiler.collectGarbage'), { heapMB: (await cdp.send('Runtime.getHeapUsage')).usedSize / 2 ** 20, m: await metrics(cdp) });
  const readPerf = (page) => page.evaluate(() => { const P = /** @type {any} */ (window).__perf; return { ready: P.ready, raf: P.raf, lt: P.longtasks.length }; });
  async function openReady(page, app, path, timeout = 30_000) {
    await page.goto(url(app, path), { waitUntil: 'commit' });
    try { await page.waitForFunction(() => /** @type {any} */ (window).__perf.ready !== null, null, { timeout, polling: 16 }); }
    catch (e) {
      const what = await page.evaluate(() => `${location.hash} waits for ${/** @type {any} */ (window).__perf?.sel}; the page shows: ${(document.querySelector('main') ?? document.body).innerText.replace(/\s+/g, ' ').slice(0, 160)}`).catch(() => '');
      throw new Error(`${e instanceof Error ? e.message.split('\n')[0] : e} (${what})`);
    }
  }
  async function withPage(sel, cache, fn) {
    const ctx = await browser.newContext(VIEW);
    try {
      const page = await ctx.newPage(), cdp = await ctx.newCDPSession(page);
      for (const [m, p] of [['Network.enable'], ['Network.setCacheDisabled', { cacheDisabled: !cache }], ...(net ? [['Network.emulateNetworkConditions', net]] : []), ['Performance.enable'], ['HeapProfiler.enable']]) await cdp.send(m, p);
      await page.addInitScript(instrument, sel);
      if (served) cdp.on('Network.requestWillBeSent', (e) => void loadedUrls.add(e.request.url));
      return await fn({ page, cdp, wire: wireOf(cdp) });
    } finally { await ctx.close(); }
  }
  async function sample(what, f) {
    try { check(!serverDied, serverDied); const v = await f(); check(!serverDied, serverDied); return v; }
    catch (e) { const msg = `${what}: ${e instanceof Error ? e.message : e}`; failures.push(msg); console.warn(`! ${msg}`); return undefined; }
  }

  const cold = (app, screen) => withPage(screen.ready, false, async ({ page, cdp, wire }) => {
    await openReady(page, app, screen.path);
    const m = await metrics(cdp), at = m.NavigationStart + (await readPerf(page)).ready / 1000;
    const t = await page.evaluate(async () => {
      const P = /** @type {any} */ (window).__perf;
      const fcp = await new Promise((done) => { new PerformanceObserver((l) => { const e = l.getEntries().find((x) => x.name === 'first-contentful-paint'); if (e) done(e.startTime); }).observe({ type: 'paint', buffered: true }); setTimeout(() => done(null), 2000); });
      return { fcp, ready: P.ready, longtasks: P.longtasks.filter((l) => l[0] < P.ready), elements: document.querySelectorAll('*').length };
    });
    const g = await afterGc(cdp), got = wire.upTo(at), doc = wire.events.find((e) => e.kind === 'sent');
    check(doc && doc.ts >= m.NavigationStart && doc.ts <= at, `the page's clock and CDP's disagree (navigation ${m.NavigationStart}, document request ${doc?.ts}, mark ${at})`);
    return {
      fcp: t.fcp, ready: t.ready, script: m.ScriptDuration * 1000, task: m.TaskDuration * 1000, layout: m.LayoutDuration * 1000, recalc: m.RecalcStyleDuration * 1000,
      longTasks: t.longtasks.length, longTaskMs: t.longtasks.reduce((s, l) => s + l[1], 0), heapMB: g.heapMB, elements: t.elements,
      nodes: g.m.Nodes, listeners: g.m.JSEventListeners, requests: got.requests, kb: got.bytes / 1024, startup: got.urls,
    };
  });

  const warm = (app, screen) => withPage(screen.ready, true, async ({ page, cdp, wire }) => {
    await openReady(page, app, screen.path); await settleRequests(wire, (ms) => page.waitForTimeout(ms));
    await page.goto('about:blank'); wire.reset(); await openReady(page, app, screen.path);
    const start = (await metrics(cdp)).NavigationStart, { ready } = await readPerf(page), at = start + ready / 1000;
    await page.waitForTimeout(250);
    const got = wire.upTo(at, start), fcp = await page.evaluate(() => performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? null);
    return { fcp, ready, requests: got.requests, kb: got.bytes / 1024 };
  });

  const navOrder = ['runs', 'run', 'dataset', 'models', 'playground', 'benchmarks', 'settings', 'overview'];
  const nav = (app) => {
    const order = navOrder.filter((k) => byKey[k]).map((k) => byKey[k]);
    return withPage(byKey.overview.ready, false, async ({ page, cdp }) => {
      await openReady(page, app, '/'); await page.waitForTimeout(500);
      /** @type {Record<string, number[]>} */ const times = Object.fromEntries(order.map((s) => [s.key, []]));
      let first = null;
      for (let c = 0; c < cycles; c++) {
        for (const s of order) times[s.key].push(await page.evaluate(({ sel, path }) => new Promise((done, fail) => {
          const P = /** @type {any} */ (window).__perf; P.sel = sel; P.readyDom = P.ready = null;
          const t0 = performance.now(), timer = setTimeout(() => fail(new Error(`${path}: ${sel} never showed`)), 20_000);
          P.onReady = () => (clearTimeout(timer), (P.onReady = null), done(P.ready - t0));
          location.hash = `#${path}`; P.check();
        }), { sel: s.ready, path: s.path }));
        if (c === 0) first = await afterGc(cdp);
      }
      const end = await afterGc(cdp);
      return { times, heapFirstMB: first?.heapMB ?? 0, heapEndMB: end.heapMB, heapGrowthMB: end.heapMB - (first?.heapMB ?? 0), nodesFirst: first?.m.Nodes ?? 0, nodesEnd: end.m.Nodes, listenersFirst: first?.m.JSEventListeners ?? 0, listenersEnd: end.m.JSEventListeners };
    });
  };

  const live = (app, screen) => withPage(screen.ready, false, async ({ page, cdp }) => {
    await openReady(page, app, screen.path); await page.waitForTimeout(2000);
    const g0 = await afterGc(cdp), p0 = await readPerf(page), m0 = await metrics(cdp), t0 = Date.now();
    await page.waitForTimeout(liveSecs * 1000);
    const m1 = await metrics(cdp), secs = (Date.now() - t0) / 1000, p1 = await readPerf(page), g1 = await afterGc(cdp);
    return { busyPct: ((m1.TaskDuration - m0.TaskDuration) / secs) * 100, scriptMsPerS: ((m1.ScriptDuration - m0.ScriptDuration) * 1000) / secs, layoutsPerS: (m1.LayoutCount - m0.LayoutCount) / secs, recalcsPerS: (m1.RecalcStyleCount - m0.RecalcStyleCount) / secs, rafPerS: (p1.raf - p0.raf) / secs, longTasks: p1.lt - p0.lt, heapGrowthMB: g1.heapMB - g0.heapMB, nodesGrowth: g1.m.Nodes - g0.m.Nodes, listenersGrowth: g1.m.JSEventListeners - g0.m.JSEventListeners };
  });

  const large = (app) => withPage(byKey.dataset.ready, false, async ({ page }) => {
    await openReady(page, app, byKey.dataset.path);
    const { ready: firstTiles } = await readPerf(page);
    await page.waitForTimeout(500); await page.mouse.move(VIEW.viewport.width / 2 + 100, VIEW.viewport.height / 2);
    const lt0 = (await readPerf(page)).lt, t0 = Date.now();
    let steps = 0, maxTiles = 0;
    for (; steps < 600; steps++) {
      await page.mouse.wheel(0, 800);
      const s = await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => {
        let el = document.querySelector('main .cell')?.parentElement ?? null;
        while (el && !(el.scrollHeight > el.clientHeight + 1 && /auto|scroll/.test(getComputedStyle(el).overflowY))) el = el.parentElement;
        const sc = el ?? document.scrollingElement ?? document.documentElement;
        done({ end: sc.scrollTop + sc.clientHeight >= sc.scrollHeight - 2, tiles: document.querySelectorAll('main .cell').length });
      })));
      maxTiles = Math.max(maxTiles, s.tiles);
      if (s.end) break;
    }
    const ms = Date.now() - t0;
    return { firstTiles, scrollMs: ms, steps: steps + 1, msPerStep: ms / (steps + 1), longTasks: (await readPerf(page)).lt - lt0, maxTiles };
  });

  const sizes = (dist, paths) => {
    let raw = 0, g = 0, b = 0;
    for (const p of paths) {
      const f = join(dist, p.replace(/^\//, '')); check(existsSync(f), `${p} is not in the build ${dist}`);
      const buf = readFileSync(f);
      raw += buf.length; g += gzipSync(buf, { level: 9 }).length; b += brotliCompressSync(buf, { params: { [zc.BROTLI_PARAM_QUALITY]: 11 } }).length;
    }
    return { files: paths.length, raw, gzip: g, brotli: b };
  };
  const bundle = (app, startupUrls) => {
    const dist = dists[app], html = readFileSync(join(dist, 'index.html'), 'utf8');
    const ejs = [...html.matchAll(/<script[^>]+type="module"[^>]+src="([^"]+)"/g), ...html.matchAll(/<link[^>]+rel="modulepreload"[^>]+href="([^"]+)"/g)].map((m) => m[1]);
    const ecss = [...html.matchAll(/<link[^>]+rel="stylesheet"[^>]+href="([^"]+)"/g)].map((m) => m[1]);
    const local = startupUrls.map((u) => new URL(u).pathname), sjs = local.filter((p) => p.endsWith('.js')), scss = local.filter((p) => p.endsWith('.css'));
    return { entryJs: sizes(dist, ejs), entryCss: sizes(dist, ecss), startupJs: sizes(dist, sjs), startupCss: sizes(dist, scss), startupRequests: startupUrls.length, mockInStartup: sjs.some((p) => existsSync(join(dist, p)) && readFileSync(join(dist, p), 'utf8').includes('ds_fasteners_mini')) };
  };
  const emitted = (app) => {
    const dist = dists[app], files = readdirSync(join(dist, 'assets')), pick = (ext) => files.filter((f) => f.endsWith(ext)).map((f) => `/assets/${f}`);
    return { js: sizes(dist, pick('.js')), css: sizes(dist, pick('.css')), wasm: pick('.wasm').reduce((s, f) => s + statSync(join(dist, f)).size, 0) };
  };

  const mkRaw = () => ({ cold: {}, warm: {}, nav: [], live: { run: [], overview: [] }, large: [] });
  /** @type {Record<App, any>} */ const raw = { base: mkRaw(), app: mkRaw() }, bundles = /** @type {Record<App, any>} */ ({}), emittedAll = Object.fromEntries(apps.map((a) => [a, emitted(a)]));
  const orderFor = (i) => (apps.length === 2 && i % 2 === 1 ? [...apps].reverse() : apps), log = (s) => console.log(`[${elapsed(started)}s] ${s}`);

  try {
    await startServers(); browser = await launchBrowser(); chrome = browser.version();
    SCREENS = await screens(); byKey = Object.fromEntries(SCREENS.map((s) => [s.key, s]));
    const runPass = async (kind, fn, count, overviewOnly = false) => {
      for (let r = 0; r < count; r++) {
        for (const [si, s] of SCREENS.entries()) if (!overviewOnly || s.key === 'overview') for (const app of orderFor(r + si)) {
          const v = await sample(`${kind} ${app} ${s.key}`, () => fn(app, s));
          if (!v) continue;
          if (kind === 'cold' && s.key === 'overview' && !bundles[app]) bundles[app] = bundle(app, v.startup);
          delete v.startup; (raw[app][kind][s.key] ??= []).push(v);
        }
        log(`${kind} run ${r + 1}/${count}`);
      }
    };
    if (phases.has('cold') || phases.has('bundle')) await runPass('cold', cold, phases.has('cold') ? runs : 1, !phases.has('cold'));
    if (phases.has('warm')) await runPass('warm', warm, runs);
    for (let r = 0; r < longRuns; r++) for (const app of orderFor(r)) {
      if (phases.has('nav')) { const n = await sample(`nav ${app}`, () => nav(app)); if (n) raw[app].nav.push(n); log(`nav ${app} ${r + 1}/${longRuns}`); }
      if (phases.has('live')) { for (const k of ['run', 'overview']) { const lv = await sample(`live ${app} ${k}`, () => live(app, byKey[k])); if (lv) raw[app].live[k].push(lv); } log(`live ${app} ${r + 1}/${longRuns}`); }
      if (phases.has('large')) { const g = await sample(`large ${app}`, () => large(app)); if (g) raw[app].large.push(g); log(`large ${app} ${r + 1}/${longRuns}`); }
    }
    for (const u of loadedUrls) for (const a of apps) {
      const p = u.startsWith(`${bases[a]}/`) ? new URL(u).pathname : '';
      check(!p.startsWith('/assets/') || existsSync(join(dists[a], p.slice(1))), `--served ${a}=${bases[a]} loaded ${p}, which is not in the build ${dists[a]}`);
    }
  } finally { await browser?.close(); for (const s of servers) await s.close(); }

  const fmt = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : '–'), vals = (xs, k) => xs?.map((v) => v[k]).filter((x) => x !== null);
  const cellOf = (xs, d) => { if (!xs?.length) return '–'; const med = median(xs), lo = Math.min(...xs), hi = Math.max(...xs); return xs.length > 1 && lo !== hi ? `${fmt(med, d)} (${fmt(lo, d)}–${fmt(hi, d)})` : fmt(med, d); };
  const change = (a, b) => { if (!a?.length || !b?.length) return ''; const ma = median(a), mb = median(b); if (!ma) return mb ? 'new' : '0%'; const pct = ((mb - ma) / Math.abs(ma)) * 100; return `${pct > 0 ? '+' : ''}${pct.toFixed(1)}%`; };

  /** @type {string[]} */ const md = [];
  const head = ['| metric | base | app | change |', '|---|---:|---:|---:|'];
  const row = (name, get, d) => md.push(`| ${name} | ${apps.includes('base') ? cellOf(get('base'), d) : '–'} | ${apps.includes('app') ? cellOf(get('app'), d) : '–'} | ${change(get('base'), get('app'))} |`);
  const table = (title, specs, get, /** @type {(() => void) | undefined} */ pre = undefined) => { md.push(...title, ...head); pre?.(); for (const [l, k, d] of specs) row(l, (a) => get(a, k), d); md.push(''); };

  md.push(
    `# Studio perf: ${apps.join(' vs ')}`, '',
    `${new Date().toISOString()} · ${cpus()[0]?.model ?? '?'} ×${cpus().length}, ${Math.round(totalmem() / 2 ** 30)} GB · Chrome ${chrome} headless · ` +
      `production build (${served ? `served at ${Object.entries(served).map(([k, v]) => `${k} ${v}`).join(', ')}` : folo ? `served by ${folo}${baseFolo !== folo ? `, the baseline's by ${baseFolo}` : ''}` : 'vite preview'}) · ` +
      `data: ${folo ? "the server's mock" : api ? `server ${api}` : 'in-browser mock (?mock=1)'} · ` +
      `${net ? `network: ${netArg} (RTT ms, Mbit/s), Chrome's network throttling (a delay per request and a bandwidth cap; no TCP set-up or slow start) · ` : ''}${runs} cold run(s) per screen, ` +
      `${longRuns} nav/live/large run(s), ${cycles} nav cycles, ${liveSecs} s live · ${elapsed(started)} s in all${apps.length === 2 ? ' · alternated (base first, then app first)' : ''}. Cells: median (min–max). Times in ms.`, '',
    ...(apps.includes('base') ? [`base: ${baseLabel}; app: this checkout.`, ''] : []),
    ...(failures.length ? [`**${failures.length} sample(s) failed** (left out of the numbers):`, '', ...failures.map((f) => `- ${f}`), ''] : []),
  );

  if (phases.has('bundle') || phases.has('cold')) {
    const kb = (n) => fmt(n / 1024, 1);
    table(['## Bundle', ''], [
      ['entry JS (HTML script + modulepreload), KB raw', (x) => x.entryJs.raw / 1024, 1], ['entry JS, KB gzip', (x) => x.entryJs.gzip / 1024, 1], ['entry JS, KB brotli', (x) => x.entryJs.brotli / 1024, 1],
      ['entry CSS, KB raw', (x) => x.entryCss.raw / 1024, 1], ['entry CSS, KB gzip', (x) => x.entryCss.gzip / 1024, 1],
      ['JS requested before Overview shows, KB raw', (x) => x.startupJs.raw / 1024, 1], ['JS requested before Overview shows, KB brotli', (x) => x.startupJs.brotli / 1024, 1],
      ['JS files requested before Overview shows', (x) => x.startupJs.files, 0], ['requests sent before Overview shows (all)', (x) => x.startupRequests, 0],
    ], (a, pick) => (bundles[a] ? [pick(bundles[a])] : undefined));
    md.push(`In-browser mock in the startup JS: ${apps.map((a) => `${a} ${bundles[a] ? (bundles[a].mockInStartup ? '**yes**' : 'no') : '?'}`).join(', ')}. ` +
      `All emitted: ${apps.map((a) => { const e = emittedAll[a]; return `${a} JS ${kb(e.js.raw)} KB raw / ${kb(e.js.gzip)} gzip / ${kb(e.js.brotli)} brotli in ${e.js.files} files, CSS ${kb(e.css.raw)} KB raw / ${kb(e.css.gzip)} gzip in ${e.css.files} files`; }).join('; ')}.`, '');
  }
  const BASE_LOAD = [['first contentful paint', 'fcp', 0], ['content shown (+1 frame)', 'ready', 0]];
  const WIRE_LOAD = [['requests sent by content shown (on the wire)', 'requests', 0], ['KB received by content shown (on the wire)', 'kb', 1]];
  if (phases.has('cold')) {
    md.push('## Cold load (fresh context, cache off)', '');
    const specs = [...BASE_LOAD, ['ScriptDuration', 'script', 0], ['TaskDuration', 'task', 0], ['LayoutDuration', 'layout', 1], ['RecalcStyleDuration', 'recalc', 1], ['long tasks', 'longTasks', 0], ['long tasks, ms', 'longTaskMs', 0], ['JS heap after GC, MB', 'heapMB', 2], ['DOM elements', 'elements', 0], ['DOM nodes (CDP)', 'nodes', 0], ['JS event listeners', 'listeners', 0], ...WIRE_LOAD];
    for (const s of SCREENS) table([`### ${s.label} \`#${s.path}\``, '', `Content: \`${s.ready}\``, ''], specs, (a, k) => vals(raw[a].cold[s.key], k));
  }
  if (phases.has('warm')) {
    md.push('## Warm load (a reload of the same build, the first load having filled the cache)', '', 'Not a return visit after a release: a new build renames almost every chunk (on main too), and those are fetched again.', '', ...head);
    for (const s of SCREENS) for (const [label, k, d] of [...BASE_LOAD, ...WIRE_LOAD]) row(`${s.label}: ${label}`, (a) => vals(raw[a].warm[s.key], k), d);
    md.push('');
  }
  if (phases.has('nav')) table([`## Navigation (${cycles} cycles through the screens, from a loaded Overview)`, ''], [
    ['heap after GC after cycle 1, MB', 'heapFirstMB', 2], ['heap after GC at the end, MB', 'heapEndMB', 2], [`heap growth over ${cycles - 1} cycles, MB (leak)`, 'heapGrowthMB', 2],
    ['DOM nodes after cycle 1', 'nodesFirst', 0], ['DOM nodes at the end', 'nodesEnd', 0], ['listeners after cycle 1', 'listenersFirst', 0], ['listeners at the end', 'listenersEnd', 0],
  ], (a, k) => vals(raw[a].nav, k), () => {
    row('any screen, ms', (a) => raw[a].nav.flatMap((n) => Object.values(n.times).flat()), 1);
    for (const s of navOrder.filter((k) => byKey[k])) row(`→ ${byKey[s].label}, ms`, (a) => raw[a].nav.flatMap((n) => n.times[s]), 1);
  });
  if (phases.has('live')) {
    const specs = [['main thread busy, %', 'busyPct', 1], ['script, ms/s', 'scriptMsPerS', 1], ['layouts/s', 'layoutsPerS', 1], ['style recalcs/s', 'recalcsPerS', 1], ['app rAF callbacks/s', 'rafPerS', 1], ['long tasks', 'longTasks', 0], ['heap growth after GC, MB', 'heapGrowthMB', 2], ['DOM node growth', 'nodesGrowth', 0], ['listener growth', 'listenersGrowth', 0]];
    for (const k of ['run', 'overview']) table([`## Live: ${liveSecs} s on ${byKey[k].label}`, ''], specs, (a, f) => vals(raw[a].live[k], f));
  }
  if (phases.has('large')) table([`## Large list: ${byKey.dataset.label} image grid, wheel-scrolled to the end`, ''], [
    ['first tiles shown, ms', 'firstTiles', 0], ['scroll to the end, ms', 'scrollMs', 0], ['wheel steps (800 px)', 'steps', 0],
    ['ms per wheel step (+1 frame)', 'msPerStep', 1], ['long tasks while scrolling', 'longTasks', 0], ['most tiles mounted at once', 'maxTiles', 0],
  ], (a, f) => vals(raw[a].large, f));

  writeFileSync(join(outDir, 'perf.json'), JSON.stringify({ apps, runs, longRuns, cycles, liveSecs, api: api ?? null, screens: SCREENS, bundles, emitted: emittedAll, raw }, null, 1));
  writeFileSync(join(outDir, 'perf.md'), md.join('\n'));
  console.log(`${md.join('\n')}\n\nperf: ${elapsed(started)} s -> ${join(outDir, 'perf.md')}`);
}
