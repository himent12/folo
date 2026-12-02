// Unit tests for web/scripts/: CLI helpers, builtCssCheck, load-faults reference, lint-spacing, perf wire accounting, themes, and PNG codec.
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { transform } from 'lightningcss';
import { describe, expect, it } from 'vitest';
import { missingTwins } from './builtCss.mjs';
import { isMain, opt, spawnFolo } from './entries.mjs';
import { lintCss, lintMedia, lintScriptMedia, lintSmallText } from './lint-spacing.mjs';
import { referenceGaps } from './load-faults.mjs';
import { decodePng, encodePng } from './parity.mjs';
import { settleRequests, wireOf } from './perf.mjs';
import { builtinThemes, cssVar, leaves } from './tokens.mjs';

describe('opt', () => {
  it('returns undefined when absent, value when present, and throws when missing a value', () => {
    expect(opt(['--images', 'dir'], '--agent')).toBeUndefined();
    expect(opt(['--images', 'dir', '--agent', 'codex'], '--agent')).toBe('codex');
    expect(opt(['--epochs', '1', '--epochs', '5'], '--epochs')).toBe('5');
    expect(() => opt(['--images', 'dir', '--agent'], '--agent')).toThrow('--agent: missing value');
    expect(() => opt(['--epochs'], '--epochs')).toThrow('--epochs: missing value');
    expect(() => opt(['--count', '2', '--count'], '--count')).toThrow('--count: missing value');
  });
});

describe('isMain', () => {
  it('matches direct paths, Windows \\\\?\\ extended-length paths, and symlinks/junctions, and rejects non-matching paths', () => {
    const herePath = fileURLToPath(import.meta.url);
    expect(isMain(import.meta.url, herePath)).toBe(true);
    expect(isMain(import.meta.url, `\\\\?\\${herePath}`)).toBe(true);
    expect(isMain(import.meta.url)).toBe(false);
    expect(isMain(import.meta.url, '')).toBe(false);
    expect(isMain(import.meta.url, join(herePath, '..', 'entries.mjs'))).toBe(false);

    const scratch = mkdtempSync(join(process.env.FOLO_TEST_TMP || tmpdir(), 'folo-ismain-'));
    try {
      const realDir = join(scratch, 'real');
      const linkDir = join(scratch, 'link');
      mkdirSync(realDir);
      const realFile = join(realDir, 'entry.mjs');
      writeFileSync(realFile, '');
      symlinkSync(realDir, linkDir, process.platform === 'win32' ? 'junction' : 'dir');
      const linkedFile = join(linkDir, 'entry.mjs');
      expect(isMain(pathToFileURL(realFile).href, linkedFile)).toBe(true);
      expect(isMain(pathToFileURL(linkedFile).href, realFile)).toBe(true);
      expect(isMain(pathToFileURL(realFile).href, `\\\\?\\${linkedFile}`)).toBe(true);
    } finally {
      rmSync(scratch, { recursive: true, force: true });
    }
  });
});

describe('spawnFolo', () => {
  it('parses chunked, reordered listening JSON lines and closes promptly without waiting 5s', async () => {
    const script = [
      'process.stdout.write("booting...\\n");',
      'process.stdout.write(\'{"url":"http://127.0.0.1:4321/",\');',
      'setTimeout(() => process.stdout.write(\'"event":"listening"}\\n\'), 20);',
      'setInterval(() => {}, 60_000);',
    ].join('');
    const started = await spawnFolo(process.execPath, ['-e', script], { stderr: 'ignore', timeoutMs: 5000 });
    expect(started.base).toBe('http://127.0.0.1:4321');
    expect(started.listening).toEqual({ url: 'http://127.0.0.1:4321/', event: 'listening' });
    const t0 = Date.now();
    await started.close();
    expect(Date.now() - t0).toBeLessThan(2000);
  });

  it('kills the child process and rejects on startup timeout', async () => {
    const scratch = mkdtempSync(join(process.env.FOLO_TEST_TMP || tmpdir(), 'folo-spawn-'));
    try {
      const pidFile = join(scratch, 'pid.txt');
      const script = `require('node:fs').writeFileSync(${JSON.stringify(pidFile)}, String(process.pid)); setInterval(() => {}, 60_000);`;
      await expect(spawnFolo(process.execPath, ['-e', script], { stderr: 'ignore', timeoutMs: 500 })).rejects.toThrow('did not say it listens');
      const pid = Number(readFileSync(pidFile, 'utf8'));
      const deadline = Date.now() + 2000;
      let alive = true;
      while (alive && Date.now() < deadline) {
        try { process.kill(pid, 0); await new Promise((r) => setTimeout(r, 25)); } catch { alive = false; }
      }
      expect(alive).toBe(false);
    } finally {
      rmSync(scratch, { recursive: true, force: true });
    }
  });
});

describe('zero-dependency scripts', () => {
  it('tokens.mjs, lint-spacing.mjs, and entries.mjs have no top-level third-party imports', () => {
    for (const file of ['entries.mjs', 'tokens.mjs', 'lint-spacing.mjs']) {
      const src = readFileSync(new URL(`./${file}`, import.meta.url), 'utf8');
      const imports = [...src.matchAll(/^\s*import\s+[^'"]*['"]([^'"]+)['"]/gm)].map((m) => m[1]);
      for (const spec of imports) expect(spec.startsWith('node:') || spec.startsWith('./'), `${file} imports ${spec}`).toBe(true);
    }
  });
});

describe('missingTwins', () => {
  it('flags missing unprefixed twins, accepts twins/unprefixed/pseudo-elements, and catches lightningcss prefix drops', () => {
    expect(missingTwins('.bar{-webkit-backdrop-filter:blur(12px)saturate(1.4)}')).toEqual(['.bar: -webkit-backdrop-filter']);
    expect(missingTwins('.a{-webkit-backdrop-filter:blur(2px);backdrop-filter:blur(2px)}')).toEqual([]);
    expect(missingTwins('.a{backdrop-filter:blur(2px)}')).toEqual([]);
    expect(missingTwins('@media (max-width:767px){.t{-webkit-backdrop-filter:blur(16px);backdrop-filter:blur(16px)}}')).toEqual([]);
    expect(missingTwins('@media (max-width:767px){.t{-webkit-backdrop-filter:blur(16px)}}')).toHaveLength(1);
    expect(missingTwins('input::-webkit-slider-thumb{-webkit-appearance:none}')).toEqual([]);
    const built = (code) => transform({ filename: 'a.css', code: Buffer.from(code), minify: true, targets: { chrome: 94 << 16, safari: 16 << 16 } }).code.toString();
    expect(missingTwins(built('.a{backdrop-filter:blur(12px) saturate(1.4);-webkit-backdrop-filter:blur(12px) saturate(1.4)}'))).toHaveLength(1);
    expect(missingTwins(built('.a{backdrop-filter:blur(12px) saturate(1.4)}'))).toEqual([]);
  });
});

describe('load-faults referenceGaps', () => {
  it('checks for both the screen own stylesheet and shared-*.css without partial suffix matches', () => {
    const full = ['/assets/index-a1.css', '/assets/shared-b2.css', '/assets/Overview-c3.css'];
    expect(referenceGaps('Overview', full)).toEqual([]);
    expect(referenceGaps('Overview', ['/assets/index-a1.css'])).toEqual(['Overview-*.css', 'shared-*.css']);
    expect(referenceGaps('Settings', full)).toEqual(['Settings-*.css']);
    expect(referenceGaps('Settings', ['/assets/shared-b2.css', '/assets/AppSettings-d4.css'])).toEqual(['Settings-*.css']);
  });
});

describe('lint-spacing', () => {
  it('lintCss: checks spacing grid, multiline values, comments, var() math, grid-ok, and px font sizes', () => {
    expect(lintCss('a { padding: 8px 12px; }')).toEqual([]);
    expect(lintCss('a { padding: 3px; }')).toHaveLength(1);
    const multi = lintCss('a {\n  padding:\n    3px;\n}');
    expect(multi).toHaveLength(1);
    expect(multi[0]).toContain('line 2');
    expect(lintCss('a {\n  /* padding: 3px;\n     margin: 5px; */\n  gap: 8px;\n}')).toEqual([]);
    expect(lintCss('a { top: calc(var(--x) - 3px); }')).toEqual([]);
    expect(lintCss('a { margin: 7px; /* grid-ok */ }')).toEqual([]);
    expect(lintCss('a { font-size: 15px; }')[0]).toContain('--type-*-size');
    expect(lintCss('a { font-size: var(--type-sm-size); }')).toEqual([]);
    expect(lintCss('a { font-size: 0.7em; }')).toEqual([]);
    expect(lintCss('a { font-size: 9px; /* grid-ok */ }')).toEqual([]);
    expect(lintCss('a { font: 10px Geist; }')[0]).toContain('--type-*-size');
    expect(lintCss('a { font: inherit; }')).toEqual([]);
  });

  it('lintMedia & lintScriptMedia: enforces tier boundaries and media tokens', () => {
    for (const q of ['(max-width: 767px)', '(min-width: 768px)', '(max-width: 1023px)', '(min-width: 1024px)', '(max-width: 1279px)', '(min-width: 1280px)'])
      expect(lintMedia(`@media ${q} { a { color: red; } }`), q).toEqual([]);
    expect(lintMedia('@media (min-width: 768px) and (max-width: 1023px) { a { color: red; } }')).toEqual([]);
    for (const q of ['(max-width: 959px)', '(max-width: 768px)', '(min-width: 767px)', '(max-width: 640px)', '(max-width: 48em)', '(width < 768px)', '(min-width: 768px) and (max-width: 1199px)'])
      expect(lintMedia(`@media ${q} { a { color: red; } }`), q).toHaveLength(1);
    expect(lintMedia('@media (pointer: coarse) { a {} }\n@media (prefers-reduced-motion: reduce) { a {} }')).toEqual([]);
    expect(lintMedia('@container (max-width: 640px) { a {} }')).toEqual([]);
    expect(lintMedia('/* @media (max-width: 959px) */ a {}')).toEqual([]);
    expect(lintMedia('a {}\n\n@media (max-width: 1099px) { a {} }', null, 10)[0]).toContain('line 12');

    expect(lintScriptMedia("const q = matchMedia('(max-width: 959px)');")[0]).toContain('not a tier boundary');
    expect(lintScriptMedia("const q = new MediaQuery('max-width: 767px', false);")[0]).toContain('use `media`');
    expect(lintScriptMedia('const q = new MediaQuery(media.phone, false);')).toEqual([]);
    expect(lintScriptMedia("const m = matchMedia('(prefers-reduced-motion: reduce)');")).toEqual([]);
    expect(lintScriptMedia('<div style="max-width: 320px"></div>')).toEqual([]);
  });

  it('lintSmallText: enforces 12 px text floor, reason scopes, proximity, and non-stylesheet px sizes', () => {
    expect(lintSmallText('a { font-size: var(--type-xs-size); }', null, { css: true })).toHaveLength(1);
    expect(lintSmallText('a { line-height: var(--type-micro-line); }', null, { css: true })).toHaveLength(1);
    expect(lintSmallText('a { font-size: var(--type-sm-size); }', null, { css: true })).toEqual([]);
    expect(lintSmallText('a { font-size: var(--type-xs-size); /* small: chart tick */ }', null, { css: true })).toEqual([]);
    expect(lintSmallText('a {\n  /* small: image chip */\n  font-size: var(--type-micro-size);\n}', null, { css: true })).toEqual([]);
    expect(lintSmallText('/* small: image chip */\na {\n  font-size: var(--type-micro-size);\n}', null, { css: true })).toHaveLength(1);
    expect(lintSmallText('a { font-size: var(--type-micro-size); /* small: chart tick */ }', null, { css: true })[0]).toContain('does not allow micro');
    expect(lintSmallText('a { font-size: var(--type-xs-size); /* small: keycap mark */ }', null, { css: true })[0]).toContain('does not allow xs');
    expect(lintSmallText('a { font-size: var(--type-xs-size); /* small: hint */ }', null, { css: true })).toHaveLength(1);
    expect(lintSmallText('a { font-size: var(--type-xs-size); /* small: image chip */ }', null, { css: true })).toEqual([]);
    expect(lintSmallText('<span style="font-size: var(--type-xs-size)">x</span>')).toHaveLength(1);
    expect(lintSmallText('<!-- small: chart tick -->\n<text style="font-size: var(--type-xs-size)">1</text>')).toEqual([]);
    expect(lintSmallText("ctx.font = '10px Geist';")[0]).toContain('outside a stylesheet');
    expect(lintSmallText('<text font-size="10px">1</text>')[0]).toContain('outside a stylesheet');
    expect(lintSmallText('// font-size: var(--type-xs-size)')).toEqual([]);
    expect(lintSmallText('<span style="font-size:10px; line-height:var(--type-sm-line)">x</span>')[0]).toContain('font-size:10px');
    expect(lintSmallText('<text style="font-size: var(--type-sm-size)" x="10px">1</text>')).toEqual([]);
  });
});

describe('perf wire accounting', () => {
  const harness = () => {
    const cdp = new EventEmitter();
    let t = 0;
    const now = () => t, advance = (/** @type {number} */ ms) => void (t += ms);
    const emit = (/** @type {string} */ name, /** @type {any} */ e) => cdp.emit(`Network.${name}`, e);
    return { now, advance, emit, w: wireOf(cdp, now) };
  };
  const sent = (/** @type {string} */ requestId, /** @type {number} */ timestamp, url = `http://x/${requestId}`, /** @type {any} */ redirectResponse = undefined) =>
    ({ requestId, timestamp, request: { url }, ...(redirectResponse ? { redirectResponse } : {}) });
  const response = (/** @type {string} */ requestId, /** @type {number} */ timestamp, /** @type {number} */ encodedDataLength, mimeType = 'text/javascript') =>
    ({ requestId, timestamp, response: { mimeType, encodedDataLength } });

  it('counts headers, partial bodies, redirect hops, unanswered requests, and skips cached/data/late events', () => {
    const { emit, w } = harness();
    emit('requestWillBeSent', sent('doc', 0.9));
    emit('responseReceived', response('doc', 1.0, 336, 'text/html'));
    emit('loadingFinished', { requestId: 'doc', timestamp: 1.1, encodedDataLength: 2965 });
    emit('requestWillBeSent', sent('a', 1.0));
    emit('responseReceived', response('a', 1.1, 300));
    emit('dataReceived', { requestId: 'a', timestamp: 1.2, encodedDataLength: 1000 });
    emit('dataReceived', { requestId: 'a', timestamp: 2.5, encodedDataLength: 500 });
    emit('requestWillBeSent', sent('h', 1.0));
    emit('responseReceived', response('h', 1.9, 250));
    emit('requestWillBeSent', sent('b', 1.5));
    emit('requestWillBeSent', sent('r', 1.0));
    emit('requestWillBeSent', sent('r', 1.2, 'http://x/r2', { encodedDataLength: 200 }));
    emit('responseReceived', response('r', 1.3, 100));
    emit('dataReceived', { requestId: 'r', timestamp: 1.4, encodedDataLength: 50 });
    emit('loadingFinished', { requestId: 'r', timestamp: 1.5, encodedDataLength: 150 });
    emit('requestWillBeSent', sent('late', 2.1));
    emit('responseReceived', response('late', 2.2, 99));
    emit('requestWillBeSent', sent('c', 1.0));
    emit('requestServedFromCache', { requestId: 'c' });
    emit('responseReceived', response('c', 1.0, 999));
    emit('requestWillBeSent', sent('d', 1.0, 'data:image/png;base64,AA'));
    const got = w.upTo(2.0);
    expect(got.urls).toEqual(['http://x/doc', 'http://x/a', 'http://x/h', 'http://x/b', 'http://x/r', 'http://x/r2']);
    expect(got.bytes).toBe(2965 + 300 + 1000 + 250 + 200 + 100 + 50);
    expect(w.upTo(3).bytes).toBe(got.bytes + 500 + 99);
  });

  it('tracks per-hop cache status across redirects, `from` lower bound, and stale loaders (issue #309)', () => {
    const h1 = harness();
    h1.emit('requestWillBeSent', sent('r', 1.0, 'http://x/a'));
    h1.emit('requestWillBeSent', sent('r', 1.1, 'http://x/b', { encodedDataLength: 180 }));
    h1.emit('requestServedFromCache', { requestId: 'r' });
    h1.emit('responseReceived', { requestId: 'r', timestamp: 1.2, response: { mimeType: 'text/javascript', encodedDataLength: 0, fromDiskCache: true } });
    h1.emit('loadingFinished', { requestId: 'r', timestamp: 1.3, encodedDataLength: 0 });
    expect(h1.w.upTo(2)).toEqual({ bytes: 180, requests: 1, urls: ['http://x/a'] });
    h1.emit('requestWillBeSent', sent('s', 1.0, 'http://x/c'));
    h1.emit('requestWillBeSent', sent('s', 1.1, 'http://x/d', { encodedDataLength: 0, fromDiskCache: true }));
    h1.emit('responseReceived', response('s', 1.2, 120));
    h1.emit('loadingFinished', { requestId: 's', timestamp: 1.3, encodedDataLength: 120 });
    expect(h1.w.upTo(2)).toEqual({ bytes: 180 + 120, requests: 2, urls: ['http://x/a', 'http://x/d'] });

    const h2 = harness();
    h2.w.reset();
    h2.emit('requestWillBeSent', sent('old', 4.0));
    h2.emit('responseReceived', response('old', 4.1, 700));
    h2.emit('requestWillBeSent', sent('doc', 5.1));
    h2.emit('responseReceived', response('doc', 5.2, 300, 'text/html'));
    expect(h2.w.upTo(6, 5.0)).toEqual({ bytes: 300, requests: 1, urls: ['http://x/doc'] });

    const h3 = harness();
    h3.emit('requestWillBeSent', { ...sent('L1', 1.0), loaderId: 'L1' });
    h3.emit('requestWillBeSent', { ...sent('s', 1.5, 'http://x/api/runs/run_1/events'), loaderId: 'L1' });
    h3.emit('responseReceived', response('s', 1.6, 200, 'text/event-stream'));
    h3.w.reset();
    h3.emit('requestWillBeSent', { ...sent('L2', 5.1), loaderId: 'L2' });
    h3.emit('dataReceived', { requestId: 's', timestamp: 5.2, encodedDataLength: 400 });
    h3.emit('responseReceived', response('L2', 5.3, 300, 'text/html'));
    h3.emit('requestWillBeSent', sent('w', 5.4));
    expect(h3.w.upTo(6, 5.0)).toEqual({ bytes: 300, requests: 2, urls: ['http://x/L2', 'http://x/w'] });
  });

  it('settleRequests: waits full quiet window, ignores SSE streams, and reports hanging requests', async () => {
    const h1 = harness();
    let fired = false;
    await settleRequests(h1.w, async (ms) => {
      h1.advance(ms);
      if (!fired && h1.now() >= 490) {
        fired = true;
        h1.emit('requestWillBeSent', sent('x', 1));
        h1.emit('loadingFinished', { requestId: 'x', timestamp: 1.01, encodedDataLength: 10 });
      }
    }, 500, 15_000, h1.now);
    expect(fired).toBe(true);
    expect(h1.now()).toBeGreaterThanOrEqual(490 + 500);

    const h2 = harness();
    h2.emit('requestWillBeSent', sent('s', 0, 'http://x/api/runs/run_1/events'));
    h2.emit('requestWillBeSent', sent('img', 0, 'http://x/api/img.jpg'));
    await settleRequests(h2.w, async (ms) => {
      h2.advance(ms);
      h2.emit('dataReceived', { requestId: 's', timestamp: h2.now() / 1000, encodedDataLength: 5 });
      if (h2.now() === 1000) h2.emit('loadingFinished', { requestId: 'img', timestamp: 1, encodedDataLength: 10 });
    }, 500, 15_000, h2.now);
    expect(h2.now()).toBe(1500);

    const h3 = harness();
    h3.emit('requestWillBeSent', sent('slow', 0, 'http://x/api/slow'));
    await expect(settleRequests(h3.w, async (ms) => h3.advance(ms), 500, 2000, h3.now)).rejects.toThrow('/api/slow');
  });
});

describe('tokens themes & cssVar', () => {
  const tokens = JSON.parse(readFileSync(new URL('../../design/tokens.json', import.meta.url), 'utf8'));
  const withThemes = (/** @type {Record<string, unknown>} */ themes) => ({ ...tokens, themes });
  const dflt = { dark: { name: 'Dark', mode: 'dark', color: {} }, light: { name: 'Light', mode: 'light', color: {} } };

  it('resolves built-in themes, merges overrides, rejects malformed themes, and maps cssVar names', () => {
    const out = builtinThemes(tokens);
    expect(out.map((t) => t.id)).toEqual(['dark', 'midnight', 'dim', 'contrast-dark', 'light', 'paper', 'contrast-light']);
    expect(out[0]?.color).toEqual(Object.fromEntries(Object.entries(tokens.color.dark).filter(([k]) => !k.startsWith('$'))));
    for (const t of out) expect(leaves(t.color).map(([p]) => p)).toEqual(leaves(tokens.color[t.mode]).map(([p]) => p));

    const series = ['#000001', '#000002', '#000003', '#000004', '#000005', '#000006'];
    const merged = builtinThemes(withThemes({ ...dflt, x: { name: 'X', mode: 'dark', color: { bg: { app: '#010203' }, chart: { series } } } })).find((th) => th.id === 'x');
    expect(merged?.color.bg).toMatchObject({ app: '#010203', panel: tokens.color.dark.bg.panel });
    expect(merged?.color.chart).toMatchObject({ series, fill: tokens.color.dark.chart.fill });

    const bad = (/** @type {Record<string, unknown>} */ extra) => () => builtinThemes(withThemes({ ...dflt, ...extra }));
    expect(bad({ x: { name: 'X', mode: 'dusk', color: {} } })).toThrow('themes.x.mode');
    expect(bad({ x: { name: '', mode: 'dark', color: {} } })).toThrow('themes.x.name');
    expect(bad({ x: { name: 'X', mode: 'dark', colour: {} } })).toThrow('themes.x.colour: unknown key');
    expect(bad({ x: { name: 'X', mode: 'dark', color: { bg: { ap: '#000000' } } } })).toThrow('themes.x.color.bg.ap: not a colour token');
    expect(bad({ x: { name: 'X', mode: 'dark', color: { bg: { app: 'black' } } } })).toThrow('themes.x.color.bg.app');
    expect(bad({ x: { name: 'X', mode: 'dark', color: { chart: { series: ['#000000'] } } } })).toThrow('themes.x.color.chart.series');
    expect(bad({ x: { name: 'X', mode: 'dark', color: { chart: { area_opacity: 2 } } } })).toThrow('themes.x.color.chart.area_opacity');
    expect(() => builtinThemes(withThemes({ midnight: { name: 'M', mode: 'dark', color: {} }, light: dflt.light }))).toThrow('the first dark theme must be "dark"');
    expect(() => builtinThemes(withThemes({ dark: { ...dflt.dark, color: { bg: { app: '#000000' } } }, light: dflt.light }))).toThrow('has no overrides');
    expect(() => builtinThemes(withThemes({ dark: dflt.dark }))).toThrow('no light theme');

    expect(['bg.app', 'accent.solid_hover', 'focus', 'chart.series.0', 'chart.fill.5', 'chart.text.2', 'chart.area_opacity'].map(cssVar)).toEqual([
      '--bg-app', '--accent-solid-hover', '--focus', '--chart-1', '--chart-fill-6', '--chart-text-3', '--chart-area-opacity',
    ]);
  });
});

describe('parity PNG codec', () => {
  it('round-trips RGBA images cleanly', () => {
    const img = { width: 2, height: 2, data: new Uint8Array([255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 12, 34, 56, 78]) };
    const decoded = decodePng(encodePng(img));
    expect([decoded.width, decoded.height, [...decoded.data]]).toEqual([2, 2, [...img.data]]);
  });
});
