// Screenshots every screen and state into apps/studio/shots/<round>/, or runs layout QA checks (`--qa`, CI).
//   npm run shoot [round] [--only a,b] [--out dir] [--base url] [--prod] [--exact] [--jobs N] [--theme id]
//   npm run qa            (checks only, no shots; exits 1 on overflow, blank section, covered control, or cut select)
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, EOL } from 'node:os';
import { resolve } from 'node:path';
import { check, elapsed, launchBrowser, onlyFilter, opt, positionalArgs, rootFrom, serveVite, timeStamp } from './entries.mjs';
import { scenes } from './scenes.mjs';
import { quiet, quietWaits } from './scenes/drive.mjs';

const root = rootFrom(import.meta.url), args = process.argv.slice(2);
const { only, picked } = onlyFilter(args), qa = args.includes('--qa'), exact = args.includes('--exact'), paused = qa || exact;
const themeId = opt(args, '--theme');
const themeMode = themeId ? (() => {
  const t = JSON.parse(readFileSync(resolve(root, '../..', 'design', 'tokens.json'), 'utf8')).themes?.[themeId];
  check(t && !themeId.startsWith('$'), `--theme ${themeId}: not a built-in theme of design/tokens.json`);
  return /** @type {'dark' | 'light'} */ (t.mode);
})() : undefined;

const ENTRY = '/', SCOPE_PREFIXES = ['svelte-', process.env.FOLO_SCOPE_PREFIX ?? 'fw-'];
const round = positionalArgs(args, ['--only', '--out', '--base', '--jobs', '--theme'])[0] ?? timeStamp();
const outDir = opt(args, '--out') ? resolve(/** @type {string} */ (opt(args, '--out'))) : resolve(root, 'shots', round);
const jobsArg = opt(args, '--jobs'), started = Date.now(), FIXED_NOW = new Date('2026-11-08T14:30:00Z');
const VIEWPORTS = { desktop: { width: 1440, height: 900 }, wide: { width: 1280, height: 800 }, laptop: { width: 1024, height: 768 }, tablet: { width: 820, height: 1180 }, mobile: { width: 390, height: 844 }, small: { width: 320, height: 640 } };

const given = opt(args, '--base');
const server = given ? { base: given.replace(/\/$/, ''), close: async () => {} }
  : await serveVite({ root, port: 5199, prod: qa || args.includes('--prod'), outDir: resolve(root, qa ? 'node_modules/.qa-dist' : 'node_modules/.shoot-dist') });
const base = server.base;
if (!qa) (only || rmSync(outDir, { recursive: true, force: true }), mkdirSync(outDir, { recursive: true }));

async function settle(page) {
  for (let i = 0; i < 40; i++) { if (!(await page.evaluate(() => [...document.images].filter((im) => !im.complete).length))) break; await page.waitForTimeout(100); }
  await page.clock.runFor(50); await page.waitForTimeout(150);
  if (paused) await quiet(page);
}

/** Makes a paused-clock page wait for real-time work (blobs, decodes, fetches, fonts, DOM mutations) around clock steps. */
async function makeQuiet(page) {
  let inflight = 0;
  page.on('request', () => inflight++); page.on('requestfinished', () => inflight--); page.on('requestfailed', () => inflight--);
  await page.addInitScript(() => {
    let pending = 0, mutations = 0;
    const track = (obj, key) => {
      const f = obj?.[key];
      if (typeof f === 'function') obj[key] = function (...a) { pending++; try { return Promise.resolve(f.apply(this, a)).finally(() => pending--); } catch (e) { pending--; throw e; } };
    };
    for (const [obj, key] of [[globalThis.OffscreenCanvas?.prototype, 'convertToBlob'], [globalThis, 'createImageBitmap'], [HTMLImageElement.prototype, 'decode'], [globalThis, 'fetch']]) track(obj, key);
    const toBlob = HTMLCanvasElement.prototype.toBlob;
    HTMLCanvasElement.prototype.toBlob = function (cb, ...rest) { pending++; return toBlob.call(this, (b) => (pending--, cb(b)), ...rest); };
    new MutationObserver(() => mutations++).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
    Object.defineProperty(globalThis, '__foloQuiet', { value: () => [pending + [...document.images].filter((im) => !im.complete).length + (document.fonts.status === 'loading' ? 1 : 0), mutations] });
  });
  const wait = async () => {
    for (let last = -1, still = 0, end = Date.now() + 3000; Date.now() < end; ) {
      const s = await page.evaluate(() => /** @type {any} */ (globalThis).__foloQuiet?.() ?? null).catch(() => null);
      if ((still = s && s[0] === 0 && inflight <= 0 && s[1] === last ? still + 1 : 0) >= 2) return;
      last = s ? s[1] : -1; await page.waitForTimeout(25);
    }
  };
  quietWaits.set(page, wait);
  const runFor = page.clock.runFor.bind(page.clock);
  page.clock.runFor = async (ms) => {
    await wait();
    if (typeof ms !== 'number') return runFor(ms).then(wait);
    for (let part = Math.max(250, Math.ceil(ms / 20)), left = ms; left > 0; left -= part) (await runFor(Math.min(part, left)), await wait());
  };
}

/** Normalized DOM dump (`<shot>.dom.txt`) for scripts/parity.mjs. */
const domDump = (page) => page.evaluate((prefixes) => {
  const out = [], q = (v) => JSON.stringify(v.replace(/blob:[^\s"')]+/g, 'blob:*'));
  const walk = (node, depth) => {
    const pad = '  '.repeat(depth); let text = '';
    const flush = () => { const t = text.replace(/\s+/g, ' ').trim(); if (t) out.push(`${pad}${JSON.stringify(t)}`); text = ''; };
    for (const n of node.childNodes) {
      if (n.nodeType === Node.TEXT_NODE) { text += n.textContent ?? ''; continue; }
      if (n.nodeType !== Node.ELEMENT_NODE) continue;
      flush();
      const el = /** @type {Element} */ (n), tag = el.tagName.toLowerCase();
      if (tag === 'script') continue;
      const attrs = [];
      for (const a of el.attributes) {
        if (a.name.startsWith('data-svelte')) continue;
        if (a.name === 'class') { const cls = [...el.classList].filter((c) => !prefixes.some((p) => c.startsWith(p))).sort(); if (cls.length) attrs.push(['class', cls.join(' ')]); }
        else if (a.name === 'style') { const decl = a.value.split(';').map((d) => d.trim().replace(/\s*:\s*/, ': ')).filter(Boolean).sort(); if (decl.length) attrs.push(['style', decl.join('; ')]); }
        else attrs.push([a.name, a.value]);
      }
      if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) attrs.push([':value', el.value]);
      if (el instanceof HTMLInputElement && (el.type === 'checkbox' || el.type === 'radio')) attrs.push([':checked', String(el.checked)]);
      attrs.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
      out.push(`${pad}<${tag}${attrs.map(([k, v]) => ` ${k}=${q(v)}`).join('')}>`);
      walk(el, depth + 1);
    }
    flush();
  };
  return (walk(document.body, 0), out.join('\n') + '\n');
}, SCOPE_PREFIXES);

/** Runs all four layout QA checks (horizontal overflow / cut facts, blank sections / wrapping header actions, covered controls, cut selects) plus phone-picker detection. */
const qaChecks = (page) => page.evaluate((prefixes) => {
  const issues = [], add = (tag, selector, px = 0, text = '') => issues.push({ tag, selector, px, text });
  const cs = getComputedStyle, rect = (el) => el.getBoundingClientRect(), qsa = (s, r = /** @type {ParentNode} */ (document)) => [...r.querySelectorAll(s)];
  const shown = (el) => el.checkVisibility({ checkVisibilityCSS: true, checkOpacity: true }), cssVisible = (el) => el.checkVisibility({ checkVisibilityCSS: true });
  const trim = (s, lim = 40) => s.replace(/\s+/g, ' ').trim().slice(0, lim);
  const textOf = (el, lim = 40) => trim((el instanceof HTMLElement ? el.innerText : el.textContent) ?? '', lim);
  const labelOf = (el, lim = 40) => trim(el.getAttribute('aria-label') ?? textOf(el, lim), lim);
  const shortTag = (e, maxCls = 3, withId = true) => {
    const cls = [...e.classList].filter((c) => !prefixes.some((p) => c.startsWith(p))).slice(0, maxCls);
    return `${e.tagName.toLowerCase()}${withId && e.id ? `#${e.id}` : ''}${cls.length ? `.${cls.join('.')}` : ''}`;
  };
  const describe = (el) => { const p = []; for (let e = el; e && e !== document.body && p.length < 3; e = e.parentElement) p.unshift(shortTag(e)); return p.join(' > '); };
  const anyAncestor = (start, stop, pred) => { for (let e = start; e && e !== stop; e = e.parentElement) if (pred(e)) return true; return false; };

  // 1. Horizontal overflow & cut facts.
  const doc = document.documentElement;
  if (doc.scrollWidth - doc.clientWidth > 1) add('overflow', '(page)', doc.scrollWidth - doc.clientWidth);
  const hiddenBySelf = (el) => {
    const s = cs(el), r = rect(el);
    const clipped = ((s.clipPath && s.clipPath !== 'none') || (s.clip && s.clip !== 'auto'))
      && (r.width <= 1 || r.height <= 1 || /inset\(\s*50%|rect\(\s*0(px)?[ ,]+0(px)?[ ,]+0(px)?[ ,]+0/.test(`${s.clipPath} ${s.clip}`));
    return s.display === 'none' || s.visibility === 'hidden' || clipped || (el.getAttribute('aria-hidden') === 'true' && s.position === 'absolute');
  };
  const masked = (el) => !!el && [cs(el).maskImage, cs(el).webkitMaskImage].some((m) => m && m !== 'none');
  const FACT = '.ui-meta, [data-fact]', hits = [], clippedFacts = [];
  for (const el of qsa('body *')) {
    if (!(el instanceof HTMLElement) || !el.clientWidth) continue;
    const px = el.scrollWidth - el.clientWidth;
    if (px <= 1) continue;
    const s = cs(el);
    if (s.textOverflow === 'ellipsis') { if ((el.matches(FACT) || el.querySelector(FACT)) && cssVisible(el)) add('overflow', `cut fact: ${describe(el)}`, px, textOf(el)); continue; }
    if (el.closest('[data-scrolls]') || (/auto|scroll/.test(s.overflowX) && (masked(el) || masked(el.parentElement))) || anyAncestor(el, document.body, hiddenBySelf)) continue;
    (el.closest(FACT) && cssVisible(el) ? clippedFacts : hits).push({ el, px });
  }
  const pseudo = (e) => ['::before', '::after'].some((p) => { const ps = cs(e, p); return ps.position === 'absolute' && ps.content !== 'none'; });
  const innermost = (xs) => xs.filter((h) => !xs.some((o) => o !== h && h.el.contains(o.el) && o.px >= h.px - 1));
  for (const h of innermost(clippedFacts)) add('overflow', `cut fact: ${describe(h.el)}`, h.px, textOf(h.el));
  for (const h of innermost(hits)) {
    const r = rect(h.el), desc = qsa('*', h.el).slice(0, 3000);
    let worst = 1, d = null;
    for (const c of desc) { const cr = rect(c), over = Math.max(cr.right - r.right, r.left - cr.left); if ((cr.width || cr.height) && over > worst + 0.5) ((worst = over), (d = c)); }
    if (d && anyAncestor(d, h.el, (e) => { const s = cs(e); return s.position === 'absolute' || s.position === 'fixed' || parseFloat(s.marginLeft) < 0 || parseFloat(s.marginRight) < 0; })) continue;
    if (!d && (pseudo(h.el) || desc.some(pseudo))) continue;
    add('overflow', describe(h.el) + (d ? `  [widest: ${describe(d).split(' > ').pop()}]` : ''), h.px, textOf(d ?? h.el));
  }

  // 2. Blank sections & wrapping page header actions.
  const replaced = new Set(['IMG', 'SVG', 'CANVAS', 'VIDEO', 'INPUT', 'SELECT', 'TEXTAREA', 'BUTTON']);
  const main = document.querySelector('main'), mainBoxes = [];
  if (main) for (const el of qsa('*', main)) {
    const r = rect(el);
    if (r.width < 1 || r.height < 1) continue;
    const seen = replaced.has(el.tagName.toUpperCase()) || [...el.childNodes].some((n) => n.nodeType === Node.TEXT_NODE && n.textContent?.trim()) || (() => {
      const s = cs(el);
      return (s.backgroundColor !== 'rgba(0, 0, 0, 0)' && s.backgroundColor !== 'transparent')
        || ['top', 'right', 'bottom', 'left'].some((side) => parseFloat(s.getPropertyValue(`border-${side}-width`)) > 0) || s.backgroundImage !== 'none';
    })();
    if (seen && shown(el) && !anyAncestor(el, main, (e) => cs(e).position === 'fixed')) mainBoxes.push({ el, r });
  }
  const reachBelow = (y) => {
    let top = Infinity, bottom = -Infinity;
    for (const { r } of mainBoxes) if (r.top >= y - 1) ((top = Math.min(top, r.top)), (bottom = Math.max(bottom, r.bottom)));
    return bottom > top ? bottom - Math.max(y, top) : 0;
  };
  for (const ctl of qsa('[role=tab][aria-selected="true"], [role=radiogroup] [role=radio][aria-checked="true"]').filter(shown)) {
    const group = ctl.closest('[role=tablist], [role=radiogroup]'), groupName = group?.getAttribute('aria-label') ?? '', ids = (ctl.getAttribute('aria-controls') ?? '').split(/\s+/).filter(Boolean);
    if (ids.length) {
      for (const id of ids) { const t = document.getElementById(id), h = t ? rect(t).height : 0; if (!t || !shown(t) || h <= 40) add('blank', `${groupName || 'tabs'} › ${labelOf(ctl)}: #${id} ${!t ? 'missing' : !shown(t) ? 'hidden' : `${Math.round(h)}px tall`}`); }
      continue;
    }
    if (!main || !group || !(groupName === 'Show' || ctl.closest('.phone-pick'))) continue;
    const pickBottom = rect(group).bottom, reach = reachBelow(pickBottom);
    if (reach < 40) add('blank', `section picker "${groupName}" › ${labelOf(ctl)}: ${Math.round(reach)}px of content under it`);
    const first = window.scrollY > 0 ? Infinity : Math.min(...mainBoxes.filter(({ el, r }) => r.top >= pickBottom - 1 && !anyAncestor(el.parentElement, main, (e) => cs(e).overflowY !== 'visible' && r.top < rect(e).top - 0.5)).map(({ r }) => r.top));
    if (Number.isFinite(first) && Math.abs(first - pickBottom - 12) > 1) add('blank', `section picker "${groupName}" › ${labelOf(ctl)}: the section starts ${Math.round(first - pickBottom)}px under it, not 12`);
  }
  if (main && shown(main)) {
    const header = main.querySelector('.page > header'), reach = reachBelow(header && shown(header) ? rect(header).bottom : rect(main).top);
    if (reach < 80) add('blank', `main: ${Math.round(reach)}px of content under the page header`);
  }
  for (const acts of qsa('.page > header .actions')) {
    if (!shown(acts)) continue;
    const tops = qsa('.btn, [data-gate-why]', acts).filter((el) => shown(el) && rect(el).width > 0 && !anyAncestor(el.parentElement, acts, (e) => e.matches('[role=menu], [role=dialog], dialog') || ['fixed', 'absolute'].includes(cs(e).position))).map(rect);
    const rows = tops.filter((r, i) => tops.findIndex((q) => Math.abs(q.top + q.height / 2 - (r.top + r.height / 2)) < 8) === i).length;
    if (rows > 1) add('blank', `page header: its actions wrap onto ${rows} rows`);
  }

  // 3. Covered controls & 4. Cut selects.
  const allowedCover = (el) => anyAncestor(el, document.body, (e) => {
    if (e.matches('dialog, [popover], [role=menu], [role=dialog], [role=tooltip]')) return true;
    const s = cs(e);
    if (s.position === 'fixed') return true;
    if (s.position !== 'sticky') return false;
    const top = parseFloat(s.top), parent = e.parentElement?.closest('[data-scrolls]');
    const origin = parent && parent.scrollTop > 0 ? rect(parent).top + parent.clientTop : 0;
    return Number.isFinite(top) && Math.abs(rect(e).top - origin - top) < 1.5;
  });
  const outsideScroller = (el, y) => anyAncestor(el.parentElement, document.body, (e) => {
    if (!e.hasAttribute('data-scrolls') || e.scrollHeight <= e.clientHeight || !['auto', 'scroll'].includes(cs(e).overflowY)) return false;
    const top = rect(e).top + e.clientTop;
    return y < top || y >= top + e.clientHeight;
  });
  for (const el of qsa('main button, main select, main input:not([type=hidden]), main [role=tab], main [role=radio], main [role=radiogroup], main a.btn')) {
    if (!shown(el) || cs(el).pointerEvents === 'none') continue;
    const r = rect(el), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    if (r.width < 8 || r.height < 8) continue;
    for (const [x, y] of [[cx, cy], [cx, r.top + 3], [cx, r.bottom - 3], [r.left + 3, cy], [r.right - 3, cy]]) {
      if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) continue;
      const hit = document.elementFromPoint(x, y);
      if (!hit || hit === el || el.contains(hit) || hit.contains(el) || allowedCover(hit) || outsideScroller(el, y)) continue;
      add('covered', `covered: ${shortTag(el, 2, false)} "${labelOf(el, 32)}" under ${shortTag(hit, 2, false)} "${labelOf(hit, 32)}"`);
      break;
    }
  }
  const ctx = document.createElement('canvas').getContext('2d');
  if (ctx) for (const el of qsa('main select')) {
    if (!(el instanceof HTMLSelectElement) || !shown(el)) continue;
    const sname = el.getAttribute('aria-label') ?? '', shownEl = el.parentElement?.querySelector('.shown');
    if (shownEl instanceof HTMLElement) { if (shownEl.scrollWidth > shownEl.clientWidth + 1) add('covered', `cut select: "${sname}" shows "${shownEl.textContent?.trim()}"`); continue; }
    const text = el.selectedOptions[0]?.textContent?.trim() ?? '';
    if (!text) continue;
    const s = cs(el); ctx.font = `${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
    if (ctx.measureText(text).width > el.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight) + 1) add('covered', `cut select: "${sname}" shows "${text}"`);
  }
  return { issues, picker: qsa('.phone-pick, [role=radiogroup][aria-label="Show"]').some(cssVisible) };
}, SCOPE_PREFIXES);

const EXACT_ARGS = exact ? ['--disable-gpu', '--disable-lcd-text', '--disable-partial-raster', '--disable-accelerated-2d-canvas', '--disable-checker-imaging', '--disable-features=DecodeJpeg420ImagesToYUV,DecodeLossyWebPImagesToYUV', '--force-color-profile=srgb'] : [];
const browser = await launchBrowser({ args: EXACT_ARGS, logFallback: true }), yellow = (t) => `\u001b[1;33m${t}\u001b[0m`;
let count = 0;
const failures = [], shots = [], failed = {}, overflows = [];
const fail = (name, why) => (failures.push(`${name}: ${why}`), (failed[name] ??= why));

async function shot(page, scene, vp, name) {
  const full = scene.fullPage ?? (vp !== 'mobile' && vp !== 'small');
  await page.evaluate((keep) => { if (!keep) window.scrollTo(0, 0); const a = document.activeElement; if (a instanceof HTMLElement && a.classList.contains('skip')) a.blur(); }, !!scene.keepScroll && !full);
  if (full && await page.evaluate(() => [...document.querySelectorAll('body *')].some((el) => { const cs = getComputedStyle(el), r = el.getBoundingClientRect(); return cs.position === 'fixed' && cs.display !== 'none' && cs.visibility !== 'hidden' && r.height > 24 && r.width > 200; })))
    for (let k = 0; k < 2; k++) { const h = await page.evaluate(() => document.documentElement.scrollHeight), cur = page.viewportSize(); if (!cur || cur.height >= h) break; await page.setViewportSize({ width: cur.width, height: Math.min(h, 8000) }); await settle(page); }
  if (exact) writeFileSync(resolve(outDir, `${name}.dom.txt`), await domDump(page));
  await page.screenshot({ path: resolve(outDir, `${name}.png`), fullPage: full, ...(exact ? { animations: /** @type {const} */ ('disabled'), caret: /** @type {const} */ ('hide') } : {}) });
  shots.push(name);
}

async function shoot(scene, theme, vp, touch = false) {
  const name = `${scene.name}--${themeId ?? theme}--${vp}${touch ? '+touch' : ''}`;
  const context = await browser.newContext({ viewport: VIEWPORTS[vp], hasTouch: touch, deviceScaleFactor: vp === 'mobile' || vp === 'small' ? 2 : 1, colorScheme: theme === 'light' ? 'light' : 'dark', reducedMotion: 'reduce' });
  const page = await context.newPage();
  page.on('pageerror', (e) => fail(name, e.message));
  let picker = false;
  try {
    await page.clock.install({ time: paused ? FIXED_NOW.getTime() - 3_600_000 : FIXED_NOW });
    if (paused) await page.clock.pauseAt(FIXED_NOW);
    await page.addInitScript(([t, id]) => { localStorage.setItem('folo.theme', t); localStorage.setItem('folo.shoot', '1'); if (id) localStorage.setItem('folo.prefs', JSON.stringify({ theme: t, [`${t}Theme`]: id })); }, [theme, themeId ?? '']);
    if (exact) await page.addInitScript(() => (Math.random = () => 0.5));
    if (paused) await makeQuiet(page);
    const res = await page.goto(`${base}${ENTRY}?mock=1${scene.search ? `&${scene.search}` : ''}#${scene.path}`, { waitUntil: 'networkidle' });
    check(!res || res.ok(), `${ENTRY} answered ${res?.status()}`);
    await page.evaluate(() => document.fonts.ready);
    await page.clock.runFor(scene.advance ?? 2000);
    if (scene.setup) await scene.setup(page, { vp, theme });
    await settle(page);
    if (exact) { count++; await shot(page, scene, vp, name); return false; }
    const resQa = await qaChecks(page);
    for (const o of resQa.issues) (overflows.push({ name, selector: o.selector, px: o.px, text: o.text }), console.warn(`${yellow(`! ${o.tag}`)} ${name}  ${o.selector}${o.px > 0 ? `  +${o.px}px` : ''}`));
    picker = resQa.picker; count++;
    if (!qa) await shot(page, scene, vp, name);
  } catch (e) { fail(name, e instanceof Error ? e.message : String(e)); }
  finally { await context.close(); }
  return picker;
}

const qaSizes = (process.env.FOLO_QA_SIZES ?? 'wide,tablet,mobile,small').split(',').map((v) => v.trim());
const qaJobs = [], shotJobs = [];
try {
  for (const scene of scenes) {
    const themes = (scene.themes ?? ['dark', 'light']).filter((m) => !themeMode || m === themeMode);
    if (!themes.length) continue;
    const viewports = scene.viewports ?? ['desktop', 'mobile'];
    if (!qa) { for (const theme of themes) for (const vp of viewports) if (picked(`${scene.name}--${themeId ?? theme}--${vp}`)) shotJobs.push(() => shoot(scene, theme, vp).then(() => {})); continue; }
    const first = themes.includes('dark') ? 'dark' : themes[0];
    for (const vp of (scene.qaViewports ?? viewports).filter((v) => qaSizes.includes(v))) {
      if (!picked(`${scene.name}--${themeId ?? first}--${vp}`)) continue;
      const touch = (vp === 'mobile' || vp === 'small') && scene.touch !== false;
      qaJobs.push(async () => { if ((await shoot(scene, first, vp, touch)) && first === 'dark' && themes.includes('light')) await shoot(scene, 'light', vp, touch); });
    }
  }
  const [shard, shards] = (process.env.FOLO_QA_SHARD ?? '1/1').split('/').map(Number);
  check(Number.isInteger(shard) && Number.isInteger(shards) && shard >= 1 && shard <= shards, `FOLO_QA_SHARD=${process.env.FOLO_QA_SHARD}: expected i/n with 1 <= i <= n`);
  const queue = [...qaJobs.filter((_, i) => i % shards === shard - 1), ...shotJobs];
  const jobs = qa || exact ? Math.max(1, Number(jobsArg) || Number(process.env.FOLO_QA_JOBS) || Math.min(8, availableParallelism())) : 1;
  await Promise.all(Array.from({ length: jobs }, async () => { for (let job = queue.shift(); job; job = queue.shift()) await job(); }));
} finally { await browser.close(); await server.close(); }

const secs = elapsed(started);
console.log(qa ? `QA: ${count} scene states checked in ${secs} s${process.env.FOLO_QA_SHARD ? ` (shard ${process.env.FOLO_QA_SHARD})` : ''}` : `${count} shots -> ${outDir} (${secs} s)`);
if (exact) writeFileSync(resolve(outDir, 'shoot.json'), JSON.stringify({ entry: ENTRY, base, only: only ?? null, missing: null, secs, shots: shots.sort(), failed }, null, 1));

const report = resolve(outDir, only ? `qa-${only.replace(/[^\w-]+/g, '_')}.txt` : 'qa.txt');
const order = (n) => scenes.findIndex((s) => s.name === n.split('--')[0]);
overflows.sort((a, b) => order(a.name) - order(b.name) || a.name.localeCompare(b.name));
if (overflows.length) {
  const shotCount = new Set(overflows.map((o) => o.name)).size, wide = overflows.filter((o) => o.px > 0).length;
  const head = `SHOOT QA: ${wide} element(s) overflow horizontally, ${overflows.length - wide} blank section(s) or covered control(s), in ${shotCount} ${qa ? 'state' : 'shot'}(s)`;
  const lines = overflows.map((o) => {
    const [scene, theme, vp] = o.name.split('--');
    const what = o.px > 0 ? `+${String(o.px).padStart(4)}px` : o.selector.startsWith('covered') ? 'covered' : o.selector.startsWith('cut select') ? '    cut' : ' blank';
    return `${scene.padEnd(28)} ${theme.padEnd(5)} ${vp.padEnd(7)} ${what}  ${o.selector}${o.text ? `  "${o.text}"` : ''}`;
  });
  if (!qa) writeFileSync(report, [head, ...lines, ''].join(EOL));
  const bar = '='.repeat(Math.max(head.length, 72));
  console.warn([yellow(bar), yellow(head), yellow(bar), ...lines, yellow(bar), ...(qa ? [] : [`(saved to ${report})`])].join(EOL));
  if (qa) process.exitCode = 1;
} else (qa || rmSync(report, { force: true }), console.log('Shoot QA: nothing overflows horizontally, no blank sections, no covered controls.'));
if (failures.length) (console.error(`${failures.length} problem(s):\n  ${failures.join('\n  ')}`), (process.exitCode = 1));
