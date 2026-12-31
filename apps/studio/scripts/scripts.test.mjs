// Unit tests for apps/studio/scripts/: CLI helpers, builtCssCheck, load-faults reference, leaks limit, lint-spacing, perf wire accounting, themes, and PNG codec.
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
import { leakProblem } from './leaks.mjs';
import { referenceGaps } from './load-faults.mjs';
import { decodePng, encodePng } from './parity.mjs';
import { settleRequests, wireOf } from './perf.mjs';
import { builtinThemes, cssVar, leaves } from './tokens.mjs';

const withScratch = (/** @type {string} */ prefix, /** @type {(dir: string) => any} */ fn) => {
  const dir = mkdtempSync(join(process.env.FOLO_TEST_TMP || tmpdir(), prefix)), done = () => rmSync(dir, { recursive: true, force: true });
  try { const r = fn(dir); return r instanceof Promise ? r.finally(done) : (done(), r); } catch (e) { done(); throw e; }
};

describe('entries & zero-dependency scripts', () => {
  it('opt parses flags and rejects missing values', () => {
    expect([opt(['--images', 'dir'], '--agent'), opt(['--images', 'dir', '--agent', 'codex'], '--agent'), opt(['--epochs', '1', '--epochs', '5'], '--epochs')]).toEqual([undefined, 'codex', '5']);
    for (const [args, flag] of [[['--images', 'dir', '--agent'], '--agent'], [['--epochs'], '--epochs'], [['--count', '2', '--count'], '--count']])
      expect(() => opt(/** @type {string[]} */ (args), /** @type {string} */ (flag))).toThrow(`${flag}: missing value`);
  });

  it('isMain matches direct paths, Windows \\\\?\\ paths, and symlinks/junctions', () => {
    const here = fileURLToPath(import.meta.url);
    expect([isMain(import.meta.url, here), isMain(import.meta.url, `\\\\?\\${here}`), isMain(import.meta.url), isMain(import.meta.url, ''), isMain(import.meta.url, join(here, '..', 'entries.mjs'))]).toEqual([true, true, false, false, false]);
    withScratch('folo-ismain-', (scratch) => {
      const realDir = join(scratch, 'real'), linkDir = join(scratch, 'link'), realFile = join(realDir, 'entry.mjs'), linkedFile = join(linkDir, 'entry.mjs');
      mkdirSync(realDir); writeFileSync(realFile, '');
      symlinkSync(realDir, linkDir, process.platform === 'win32' ? 'junction' : 'dir');
      expect([isMain(pathToFileURL(realFile).href, linkedFile), isMain(pathToFileURL(linkedFile).href, realFile), isMain(pathToFileURL(realFile).href, `\\\\?\\${linkedFile}`)]).toEqual([true, true, true]);
    });
  });

  it('spawnFolo parses chunked listening JSON, closes promptly, and kills child on timeout', async () => {
    const started = await spawnFolo(process.execPath, ['-e', 'process.stdout.write("booting...\\n");process.stdout.write(\'{"url":"http://127.0.0.1:4321/",\');setTimeout(() => process.stdout.write(\'"event":"listening"}\\n\'), 20);setInterval(() => {}, 60_000);'], { stderr: 'ignore', timeoutMs: 5000 });
    expect([started.base, started.listening]).toEqual(['http://127.0.0.1:4321', { url: 'http://127.0.0.1:4321/', event: 'listening' }]);
    const t0 = Date.now(); await started.close(); expect(Date.now() - t0).toBeLessThan(2000);
    await withScratch('folo-spawn-', async (scratch) => {
      const pidFile = join(scratch, 'pid.txt');
      await expect(spawnFolo(process.execPath, ['-e', `require('node:fs').writeFileSync(${JSON.stringify(pidFile)}, String(process.pid)); setInterval(() => {}, 60_000);`], { stderr: 'ignore', timeoutMs: 500 })).rejects.toThrow('did not say it listens');
      const pid = Number(readFileSync(pidFile, 'utf8'));
      let alive = true;
      for (const end = Date.now() + 2000; alive && Date.now() < end; ) { try { process.kill(pid, 0); await new Promise((r) => setTimeout(r, 25)); } catch { alive = false; } }
      expect(alive).toBe(false);
    });
  });

  it('tokens.mjs, lint-spacing.mjs, and entries.mjs have no top-level third-party imports', () => {
    for (const file of ['entries.mjs', 'tokens.mjs', 'lint-spacing.mjs'])
      for (const [, spec] of readFileSync(new URL(`./${file}`, import.meta.url), 'utf8').matchAll(/^\s*import\s+[^'"]*['"]([^'"]+)['"]/gm))
        expect(spec.startsWith('node:') || spec.startsWith('./'), `${file} imports ${spec}`).toBe(true);
  });
});

describe('builtCss, load-faults, leaks, and parity PNG codec', () => {
  it('missingTwins flags missing unprefixed twins and catches lightningcss prefix drops', () => {
    const built = (code) => transform({ filename: 'a.css', code: Buffer.from(code), minify: true, targets: { chrome: 94 << 16, safari: 16 << 16 } }).code.toString();
    expect(missingTwins('.bar{-webkit-backdrop-filter:blur(12px)saturate(1.4)}')).toEqual(['.bar: -webkit-backdrop-filter']);
    for (const ok of ['.a{-webkit-backdrop-filter:blur(2px);backdrop-filter:blur(2px)}', '.a{backdrop-filter:blur(2px)}', '@media (max-width:767px){.t{-webkit-backdrop-filter:blur(16px);backdrop-filter:blur(16px)}}', 'input::-webkit-slider-thumb{-webkit-appearance:none}', built('.a{backdrop-filter:blur(12px) saturate(1.4)}')])
      expect(missingTwins(ok), ok).toEqual([]);
    expect([missingTwins('@media (max-width:767px){.t{-webkit-backdrop-filter:blur(16px)}}').length, missingTwins(built('.a{backdrop-filter:blur(12px) saturate(1.4);-webkit-backdrop-filter:blur(12px) saturate(1.4)}')).length]).toEqual([1, 1]);
  });

  it('referenceGaps checks screen own stylesheet + shared-*.css without suffix false matches, and PNG codec round-trips RGBA', () => {
    const full = ['/assets/index-a1.css', '/assets/shared-b2.css', '/assets/Overview-c3.css'];
    expect([referenceGaps('Overview', full), referenceGaps('Overview', ['/assets/index-a1.css']), referenceGaps('Settings', full), referenceGaps('Settings', ['/assets/shared-b2.css', '/assets/AppSettings-d4.css'])]).toEqual([[], ['Overview-*.css', 'shared-*.css'], ['Settings-*.css'], ['Settings-*.css']]);
    const img = { width: 2, height: 2, data: new Uint8Array([255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 12, 34, 56, 78]) };
    const dec = decodePng(encodePng(img));
    expect([dec.width, dec.height, [...dec.data]]).toEqual([2, 2, [...img.data]]);
  });

  it('leakProblem finds a page kept on each visit, whatever one count says, and allows a few nodes, caches and a lone spike', () => {
    const fine = { 'a few nodes': [1118, 1125, 1133, 1137, 1141, 1149, 1153], 'caches first': [900, 4000, 4000, 4000, 4000, 4000, 4000], 'last count high': [1000, 1000, 1000, 1000, 1000, 1000, 2000], 'one kept for good': [1000, 1000, 1000, 1000, 2100, 2100, 2100] };
    for (const [name, nodes] of Object.entries(fine)) expect(leakProblem(name, nodes)).toBe('');
    const leaks = { editor: [1191, 1958, 2732, 3499, 4270, 5037, 5804], 'warm-up count high': [1000, 5000, 1800, 2600, 3400, 4200, 5000], 'last count low': [1000, 1800, 2600, 3400, 4200, 5000, 1800], 'every other visit': [1000, 1000, 2600, 2600, 4200, 4200, 5800] };
    for (const [name, nodes] of Object.entries(leaks)) expect(leakProblem(name, nodes)).toMatch(new RegExp(`^${name}: a visit leaves \\d+ DOM nodes behind`));
  });
});

describe('lint-spacing', () => {
  it('checks spacing grid, media tier boundaries, and 12 px text floor', () => {
    for (const ok of ['a { padding: 8px 12px; }', 'a {\n  /* padding: 3px;\n     margin: 5px; */\n  gap: 8px;\n}', 'a { top: calc(var(--x) - 3px); }', 'a { margin: 7px; /* grid-ok */ }', 'a { font-size: var(--type-sm-size); }', 'a { font-size: 0.7em; }', 'a { font-size: 9px; /* grid-ok */ }', 'a { font: inherit; }'])
      expect(lintCss(ok), ok).toEqual([]);
    const multi = lintCss('a {\n  padding:\n    3px;\n}');
    expect([lintCss('a { padding: 3px; }').length, multi.length, multi[0], lintCss('a { font-size: 15px; }')[0], lintCss('a { font: 10px Geist; }')[0]]).toEqual([1, 1, expect.stringContaining('line 2'), expect.stringContaining('--type-*-size'), expect.stringContaining('--type-*-size')]);

    for (const q of ['(max-width: 767px)', '(min-width: 768px)', '(max-width: 1023px)', '(min-width: 1024px)', '(max-width: 1279px)', '(min-width: 1280px)', '(min-width: 768px) and (max-width: 1023px)'])
      expect(lintMedia(`@media ${q} { a { color: red; } }`), q).toEqual([]);
    for (const q of ['(max-width: 959px)', '(max-width: 768px)', '(min-width: 767px)', '(max-width: 640px)', '(max-width: 48em)', '(width < 768px)', '(min-width: 768px) and (max-width: 1199px)'])
      expect(lintMedia(`@media ${q} { a { color: red; } }`), q).toHaveLength(1);
    for (const ok of ['@media (pointer: coarse) { a {} }\n@media (prefers-reduced-motion: reduce) { a {} }', '@container (max-width: 640px) { a {} }', '/* @media (max-width: 959px) */ a {}'])
      expect(lintMedia(ok), ok).toEqual([]);
    expect([lintMedia('a {}\n\n@media (max-width: 1099px) { a {} }', null, 10)[0], lintScriptMedia("const q = matchMedia('(max-width: 959px)');")[0], lintScriptMedia("const q = new MediaQuery('max-width: 767px', false);")[0]]).toEqual([expect.stringContaining('line 12'), expect.stringContaining('not a tier boundary'), expect.stringContaining('use `media`')]);
    for (const ok of ['const q = new MediaQuery(media.phone, false);', "const m = matchMedia('(prefers-reduced-motion: reduce)');", '<div style="max-width: 320px"></div>'])
      expect(lintScriptMedia(ok), ok).toEqual([]);

    for (const [text, opts] of [
      ['a { font-size: var(--type-sm-size); }', { css: true }], ['a { font-size: var(--type-xs-size); /* small: chart tick */ }', { css: true }],
      ['a {\n  /* small: image chip */\n  font-size: var(--type-micro-size);\n}', { css: true }], ['a { font-size: var(--type-xs-size); /* small: image chip */ }', { css: true }],
      ['<!-- small: chart tick -->\n<text style="font-size: var(--type-xs-size)">1</text>', undefined], ['// font-size: var(--type-xs-size)', undefined], ['<text style="font-size: var(--type-sm-size)" x="10px">1</text>', undefined],
    ]) expect(lintSmallText(/** @type {string} */ (text), null, /** @type {any} */ (opts)), String(text)).toEqual([]);
    for (const [text, opts, want] of [
      ['a { font-size: var(--type-xs-size); }', { css: true }, ''], ['a { line-height: var(--type-micro-line); }', { css: true }, ''],
      ['/* small: image chip */\na {\n  font-size: var(--type-micro-size);\n}', { css: true }, ''],
      ['a { font-size: var(--type-micro-size); /* small: chart tick */ }', { css: true }, 'does not allow micro'],
      ['a { font-size: var(--type-xs-size); /* small: keycap mark */ }', { css: true }, 'does not allow xs'],
      ['a { font-size: var(--type-xs-size); /* small: hint */ }', { css: true }, ''], ['<span style="font-size: var(--type-xs-size)">x</span>', undefined, ''],
      ["ctx.font = '10px Geist';", undefined, 'outside a stylesheet'], ['<text font-size="10px">1</text>', undefined, 'outside a stylesheet'],
      ['<span style="font-size:10px; line-height:var(--type-sm-line)">x</span>', undefined, 'font-size:10px'],
    ]) { const r = lintSmallText(/** @type {string} */ (text), null, /** @type {any} */ (opts)); expect(r, String(text)).toHaveLength(1); if (want) expect(r[0], String(text)).toContain(want); }
  });
});

describe('perf wire accounting', () => {
  const harness = () => {
    const cdp = new EventEmitter(); let t = 0;
    const emit = (/** @type {string} */ n, /** @type {any} */ e) => cdp.emit(`Network.${n}`, e);
    return {
      now: () => t, advance: (/** @type {number} */ ms) => void (t += ms), w: wireOf(cdp, () => t),
      req: (id, ts, url = `http://x/${id}`, extra = {}) => emit('requestWillBeSent', { requestId: id, timestamp: ts, request: { url }, ...extra }),
      res: (id, ts, encodedDataLength, mimeType = 'text/javascript', extra = {}) => emit('responseReceived', { requestId: id, timestamp: ts, response: { mimeType, encodedDataLength, ...extra } }),
      data: (id, ts, encodedDataLength) => emit('dataReceived', { requestId: id, timestamp: ts, encodedDataLength }),
      fin: (id, ts, encodedDataLength) => emit('loadingFinished', { requestId: id, timestamp: ts, encodedDataLength }),
      cache: (id) => emit('requestServedFromCache', { requestId: id }),
    };
  };

  it('counts headers, partial bodies, redirect hops, unanswered/cached/stale requests, and settles quietly', async () => {
    const h = harness();
    h.req('doc', 0.9); h.res('doc', 1.0, 336, 'text/html'); h.fin('doc', 1.1, 2965);
    h.req('a', 1.0); h.res('a', 1.1, 300); h.data('a', 1.2, 1000); h.data('a', 2.5, 500);
    h.req('h', 1.0); h.res('h', 1.9, 250); h.req('b', 1.5);
    h.req('r', 1.0); h.req('r', 1.2, 'http://x/r2', { redirectResponse: { encodedDataLength: 200 } }); h.res('r', 1.3, 100); h.data('r', 1.4, 50); h.fin('r', 1.5, 150);
    h.req('late', 2.1); h.res('late', 2.2, 99);
    h.req('c', 1.0); h.cache('c'); h.res('c', 1.0, 999);
    h.req('d', 1.0, 'data:image/png;base64,AA');
    const got = h.w.upTo(2.0);
    expect([got.urls, got.bytes, h.w.upTo(3).bytes]).toEqual([['http://x/doc', 'http://x/a', 'http://x/h', 'http://x/b', 'http://x/r', 'http://x/r2'], 4865, 5464]);

    const h1 = harness();
    h1.req('r', 1.0, 'http://x/a'); h1.req('r', 1.1, 'http://x/b', { redirectResponse: { encodedDataLength: 180 } }); h1.cache('r'); h1.res('r', 1.2, 0, 'text/javascript', { fromDiskCache: true }); h1.fin('r', 1.3, 0);
    expect(h1.w.upTo(2)).toEqual({ bytes: 180, requests: 1, urls: ['http://x/a'] });
    h1.req('s', 1.0, 'http://x/c'); h1.req('s', 1.1, 'http://x/d', { redirectResponse: { encodedDataLength: 0, fromDiskCache: true } }); h1.res('s', 1.2, 120); h1.fin('s', 1.3, 120);
    expect(h1.w.upTo(2)).toEqual({ bytes: 300, requests: 2, urls: ['http://x/a', 'http://x/d'] });

    const h2 = harness(); h2.w.reset();
    h2.req('old', 4.0); h2.res('old', 4.1, 700); h2.req('doc', 5.1); h2.res('doc', 5.2, 300, 'text/html');
    expect(h2.w.upTo(6, 5.0)).toEqual({ bytes: 300, requests: 1, urls: ['http://x/doc'] });

    const h3 = harness();
    h3.req('L1', 1.0, 'http://x/L1', { loaderId: 'L1' }); h3.req('s', 1.5, 'http://x/api/runs/run_1/events', { loaderId: 'L1' }); h3.res('s', 1.6, 200, 'text/event-stream');
    h3.w.reset();
    h3.req('L2', 5.1, 'http://x/L2', { loaderId: 'L2' }); h3.data('s', 5.2, 400); h3.res('L2', 5.3, 300, 'text/html'); h3.req('w', 5.4);
    expect(h3.w.upTo(6, 5.0)).toEqual({ bytes: 300, requests: 2, urls: ['http://x/L2', 'http://x/w'] });

    const s1 = harness(); let fired = false;
    await settleRequests(s1.w, async (ms) => { s1.advance(ms); if (!fired && s1.now() >= 490) (fired = true, s1.req('x', 1), s1.fin('x', 1.01, 10)); }, 500, 15_000, s1.now);
    expect([fired, s1.now() >= 990]).toEqual([true, true]);
    const s2 = harness(); s2.req('s', 0, 'http://x/api/runs/run_1/events'); s2.req('img', 0, 'http://x/api/img.jpg');
    await settleRequests(s2.w, async (ms) => { s2.advance(ms); s2.data('s', s2.now() / 1000, 5); if (s2.now() === 1000) s2.fin('img', 1, 10); }, 500, 15_000, s2.now);
    expect(s2.now()).toBe(1500);
    const s3 = harness(); s3.req('slow', 0, 'http://x/api/slow');
    await expect(settleRequests(s3.w, async (ms) => s3.advance(ms), 500, 2000, s3.now)).rejects.toThrow('/api/slow');
  });
});

describe('tokens themes & cssVar', () => {
  const tokens = JSON.parse(readFileSync(new URL('../../../design/tokens.json', import.meta.url), 'utf8'));
  const withThemes = (/** @type {Record<string, unknown>} */ themes) => ({ ...tokens, themes });
  const dflt = { dark: { name: 'Dark', mode: 'dark', color: {} }, light: { name: 'Light', mode: 'light', color: {} } };

  it('resolves built-in themes, merges overrides, rejects malformed themes, and maps cssVar names', () => {
    const out = builtinThemes(tokens);
    expect(out.map((t) => t.id)).toEqual(['dark', 'midnight', 'dim', 'contrast-dark', 'light', 'paper', 'contrast-light']);
    expect(out[0]?.color).toEqual(Object.fromEntries(Object.entries(tokens.color.dark).filter(([k]) => !k.startsWith('$'))));
    for (const t of out) expect(leaves(t.color).map(([p]) => p)).toEqual(leaves(tokens.color[t.mode]).map(([p]) => p));

    const series = ['#000001', '#000002', '#000003', '#000004', '#000005', '#000006'];
    const merged = builtinThemes(withThemes({ ...dflt, x: { name: 'X', mode: 'dark', color: { bg: { app: '#010203' }, chart: { series } } } })).find((th) => th.id === 'x');
    expect([merged?.color.bg, merged?.color.chart]).toEqual([expect.objectContaining({ app: '#010203', panel: tokens.color.dark.bg.panel }), expect.objectContaining({ series, fill: tokens.color.dark.chart.fill })]);

    for (const [themesObj, err] of [
      [{ ...dflt, x: { name: 'X', mode: 'dusk', color: {} } }, 'themes.x.mode'],
      [{ ...dflt, x: { name: '', mode: 'dark', color: {} } }, 'themes.x.name'],
      [{ ...dflt, x: { name: 'X', mode: 'dark', colour: {} } }, 'themes.x.colour: unknown key'],
      [{ ...dflt, x: { name: 'X', mode: 'dark', color: { bg: { ap: '#000000' } } } }, 'themes.x.color.bg.ap: not a colour token'],
      [{ ...dflt, x: { name: 'X', mode: 'dark', color: { bg: { app: 'black' } } } }, 'themes.x.color.bg.app'],
      [{ ...dflt, x: { name: 'X', mode: 'dark', color: { chart: { series: ['#000000'] } } } }, 'themes.x.color.chart.series'],
      [{ ...dflt, x: { name: 'X', mode: 'dark', color: { chart: { area_opacity: 2 } } } }, 'themes.x.color.chart.area_opacity'],
      [{ midnight: { name: 'M', mode: 'dark', color: {} }, light: dflt.light }, 'the first dark theme must be "dark"'],
      [{ dark: { ...dflt.dark, color: { bg: { app: '#000000' } } }, light: dflt.light }, 'has no overrides'],
      [{ dark: dflt.dark }, 'no light theme'],
    ]) expect(() => builtinThemes(withThemes(/** @type {Record<string, unknown>} */ (themesObj))), String(err)).toThrow(String(err));

    expect(['bg.app', 'accent.solid_hover', 'focus', 'chart.series.0', 'chart.fill.5', 'chart.text.2', 'chart.area_opacity'].map(cssVar)).toEqual([
      '--bg-app', '--accent-solid-hover', '--focus', '--chart-1', '--chart-fill-6', '--chart-text-3', '--chart-area-opacity',
    ]);
  });
});
