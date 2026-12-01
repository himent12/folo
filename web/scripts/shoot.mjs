// Screenshots every screen and state into web/shots/<round>/, or runs layout QA checks (`--qa`, CI).
//   npm run shoot [round] [--only a,b] [--out dir] [--base url] [--prod] [--exact] [--jobs N] [--theme id]
//   npm run qa            (checks only, no shots; exits 1 on overflow, blank section, covered control, or cut select)
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, EOL } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchBrowser, opt, positionalArgs, serveVite } from './entries.mjs';
import { scenes } from './scenes.mjs';
import { quiet, quietWaits } from './scenes/drive.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const VALUED = ['--only', '--out', '--base', '--jobs', '--theme'];
const only = opt(args, '--only');
const onlyParts = only ? only.split(',').map((s) => s.trim()).filter(Boolean) : [];
const picked = (/** @type {string} */ name) => !onlyParts.length || onlyParts.some((p) => name.includes(p));
const qa = args.includes('--qa');
const exact = args.includes('--exact');
const themeId = opt(args, '--theme');
const themeMode = (() => {
  if (!themeId) return undefined;
  const t = JSON.parse(readFileSync(resolve(root, '..', 'design', 'tokens.json'), 'utf8')).themes?.[themeId];
  if (!t || themeId.startsWith('$')) throw new Error(`--theme ${themeId}: not a built-in theme of design/tokens.json`);
  return /** @type {'dark' | 'light'} */ (t.mode);
})();

const ENTRY = '/';
const SCOPE_PREFIXES = ['svelte-', process.env.FOLO_SCOPE_PREFIX ?? 'fw-'];
const round = positionalArgs(args, VALUED)[0] ?? new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
const outArg = opt(args, '--out');
const outDir = outArg ? resolve(outArg) : resolve(root, 'shots', round);
const jobsArg = opt(args, '--jobs');
const paused = qa || exact;
const started = Date.now();
const FIXED_NOW = new Date('2026-11-08T14:30:00Z');
const VIEWPORTS = {
  desktop: { width: 1440, height: 900 },
  wide: { width: 1280, height: 800 },
  laptop: { width: 1024, height: 768 },
  tablet: { width: 820, height: 1180 },
  mobile: { width: 390, height: 844 },
  small: { width: 320, height: 640 },
};

const given = opt(args, '--base');
const server = given
  ? { base: given.replace(/\/$/, ''), close: async () => {} }
  : await serveVite({
      root,
      port: 5199,
      prod: qa || args.includes('--prod'),
      outDir: resolve(root, qa ? 'node_modules/.qa-dist' : 'node_modules/.shoot-dist'),
    });
const base = server.base;

if (!qa) {
  if (!only) rmSync(outDir, { recursive: true, force: true });
  mkdirSync(outDir, { recursive: true });
}

async function settle(/** @type {import('playwright-core').Page} */ page) {
  for (let i = 0; i < 40; i++) {
    if (!(await page.evaluate(() => [...document.images].filter((im) => !im.complete).length))) break;
    await page.waitForTimeout(100);
  }
  await page.clock.runFor(50);
  await page.waitForTimeout(150);
  if (paused) await quiet(page);
}

/** Makes a paused-clock page wait for real-time work (blobs, decodes, fetches, fonts, DOM mutations) around clock steps. */
async function makeQuiet(/** @type {import('playwright-core').Page} */ page) {
  let inflight = 0;
  page.on('request', () => inflight++);
  page.on('requestfinished', () => inflight--);
  page.on('requestfailed', () => inflight--);
  await page.addInitScript(() => {
    let pending = 0, mutations = 0;
    const track = (/** @type {any} */ obj, /** @type {string} */ key) => {
      const f = obj?.[key];
      if (typeof f !== 'function') return;
      obj[key] = function (/** @type {unknown[]} */ ...a) {
        pending++;
        try {
          return Promise.resolve(f.apply(this, a)).finally(() => pending--);
        } catch (e) {
          pending--;
          throw e;
        }
      };
    };
    track(globalThis.OffscreenCanvas?.prototype, 'convertToBlob');
    track(globalThis, 'createImageBitmap');
    track(HTMLImageElement.prototype, 'decode');
    track(globalThis, 'fetch');
    const toBlob = HTMLCanvasElement.prototype.toBlob;
    HTMLCanvasElement.prototype.toBlob = function (cb, ...rest) {
      pending++;
      return toBlob.call(this, (b) => (pending--, cb(b)), ...rest);
    };
    new MutationObserver(() => mutations++).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
    Object.defineProperty(globalThis, '__foloQuiet', {
      value: () => [pending + [...document.images].filter((im) => !im.complete).length + (document.fonts.status === 'loading' ? 1 : 0), mutations],
    });
  });
  const wait = async () => {
    let last = -1, still = 0;
    for (const end = Date.now() + 3000; Date.now() < end; ) {
      /** @type {[number, number] | null} */
      const s = await page.evaluate(() => /** @type {any} */ (globalThis).__foloQuiet?.() ?? null).catch(() => null);
      still = s && s[0] === 0 && inflight <= 0 && s[1] === last ? still + 1 : 0;
      if (still >= 2) return;
      last = s ? s[1] : -1;
      await page.waitForTimeout(25);
    }
  };
  quietWaits.set(page, wait);
  const runFor = page.clock.runFor.bind(page.clock);
  page.clock.runFor = async (/** @type {number | string} */ ms) => {
    await wait();
    if (typeof ms !== 'number') return runFor(ms).then(wait);
    const part = Math.max(250, Math.ceil(ms / 20));
    for (let left = ms; left > 0; left -= part) {
      await runFor(Math.min(part, left));
      await wait();
    }
  };
}

/** Normalized DOM dump (`<shot>.dom.txt`) for scripts/parity.mjs. */
async function domDump(/** @type {import('playwright-core').Page} */ page) {
  return page.evaluate((prefixes) => {
    /** @type {string[]} */ const out = [];
    const q = (/** @type {string} */ v) => JSON.stringify(v.replace(/blob:[^\s"')]+/g, 'blob:*'));
    const walk = (/** @type {Node} */ node, /** @type {number} */ depth) => {
      const pad = '  '.repeat(depth);
      let text = '';
      const flush = () => {
        const t = text.replace(/\s+/g, ' ').trim();
        if (t) out.push(`${pad}${JSON.stringify(t)}`);
        text = '';
      };
      for (const n of node.childNodes) {
        if (n.nodeType === Node.TEXT_NODE) {
          text += n.textContent ?? '';
          continue;
        }
        if (n.nodeType !== Node.ELEMENT_NODE) continue;
        flush();
        const el = /** @type {Element} */ (n);
        const tag = el.tagName.toLowerCase();
        if (tag === 'script') continue;
        /** @type {[string, string][]} */ const attrs = [];
        for (const a of el.attributes) {
          if (a.name.startsWith('data-svelte')) continue;
          if (a.name === 'class') {
            const cls = [...el.classList].filter((c) => !prefixes.some((p) => c.startsWith(p))).sort();
            if (cls.length) attrs.push(['class', cls.join(' ')]);
          } else if (a.name === 'style') {
            const decl = a.value.split(';').map((d) => d.trim().replace(/\s*:\s*/, ': ')).filter(Boolean).sort();
            if (decl.length) attrs.push(['style', decl.join('; ')]);
          } else attrs.push([a.name, a.value]);
        }
        if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) attrs.push([':value', el.value]);
        if (el instanceof HTMLInputElement && (el.type === 'checkbox' || el.type === 'radio')) attrs.push([':checked', String(el.checked)]);
        attrs.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
        out.push(`${pad}<${tag}${attrs.map(([k, v]) => ` ${k}=${q(v)}`).join('')}>`);
        walk(el, depth + 1);
      }
      flush();
    };
    walk(document.body, 0);
    return out.join('\n') + '\n';
  }, SCOPE_PREFIXES);
}

/**
 * Runs all four layout QA checks (horizontal overflow / cut facts, blank sections / wrapping header actions,
 * covered controls, cut selects) plus phone-picker detection in a single page evaluation.
 * @param {import('playwright-core').Page} page
 */
async function qaChecks(page) {
  return page.evaluate((prefixes) => {
    /** @type {{ selector: string, px: number, text: string }[]} */ const overflow = [];
    /** @type {{ selector: string, text: string }[]} */ const blank = [];
    /** @type {{ selector: string, text: string }[]} */ const cover = [];
    const shown = (/** @type {Element} */ el) => el.checkVisibility({ checkVisibilityCSS: true, checkOpacity: true });
    const labelOf = (/** @type {Element} */ el, lim = 40) =>
      (el.getAttribute('aria-label') ?? (el instanceof HTMLElement ? el.innerText : el.textContent) ?? '').replace(/\s+/g, ' ').trim().slice(0, lim);
    const shortTag = (/** @type {Element} */ e, maxCls = 3, withId = true) => {
      const cls = [...e.classList].filter((c) => !prefixes.some((p) => c.startsWith(p))).slice(0, maxCls);
      return `${e.tagName.toLowerCase()}${withId && e.id ? `#${e.id}` : ''}${cls.length ? `.${cls.join('.')}` : ''}`;
    };
    const describe = (/** @type {Element} */ el) => {
      const parts = [];
      for (let e = /** @type {Element | null} */ (el); e && e !== document.body && parts.length < 3; e = e.parentElement) parts.unshift(shortTag(e));
      return parts.join(' > ');
    };
    const anyAncestor = (/** @type {Element | null} */ start, /** @type {Element | null} */ stop, /** @type {(e: Element) => boolean} */ pred) => {
      for (let e = start; e && e !== stop; e = e.parentElement) if (pred(e)) return true;
      return false;
    };

    // 1. Horizontal overflow & cut facts.
    const doc = document.documentElement;
    if (doc.scrollWidth - doc.clientWidth > 1) overflow.push({ selector: '(page)', px: doc.scrollWidth - doc.clientWidth, text: '' });
    const clipsAway = (/** @type {Element} */ el, /** @type {CSSStyleDeclaration} */ cs) => {
      if ((cs.clipPath === 'none' || cs.clipPath === '') && (cs.clip === 'auto' || cs.clip === '')) return false;
      const r = el.getBoundingClientRect();
      return r.width <= 1 || r.height <= 1 || /inset\(\s*50%|rect\(\s*0(px)?[ ,]+0(px)?[ ,]+0(px)?[ ,]+0/.test(`${cs.clipPath} ${cs.clip}`);
    };
    const hiddenBySelf = (/** @type {Element} */ el) => {
      const cs = getComputedStyle(el);
      return cs.display === 'none' || cs.visibility === 'hidden' || clipsAway(el, cs) || (el.getAttribute('aria-hidden') === 'true' && cs.position === 'absolute');
    };
    const masked = (/** @type {Element | null} */ el) => {
      if (!el) return false;
      const cs = getComputedStyle(el);
      return (cs.maskImage && cs.maskImage !== 'none') || (cs.webkitMaskImage && cs.webkitMaskImage !== 'none');
    };
    const FACT = '.ui-meta, [data-fact]';
    /** @type {{ el: Element, px: number }[]} */ const hits = [];
    /** @type {{ el: Element, px: number }[]} */ const clippedFacts = [];
    for (const el of document.querySelectorAll('body *')) {
      if (!(el instanceof HTMLElement) || el.clientWidth === 0) continue;
      const px = el.scrollWidth - el.clientWidth;
      if (px <= 1) continue;
      const cs = getComputedStyle(el);
      if (cs.textOverflow === 'ellipsis') {
        if ((el.matches(FACT) || el.querySelector(FACT)) && el.checkVisibility({ checkVisibilityCSS: true })) {
          overflow.push({ selector: `cut fact: ${describe(el)}`, px, text: el.innerText.replace(/\s+/g, ' ').trim().slice(0, 40) });
        }
        continue;
      }
      if (el.closest('[data-scrolls]') || (/auto|scroll/.test(cs.overflowX) && (masked(el) || masked(el.parentElement)))) continue;
      if (anyAncestor(el, document.body, hiddenBySelf)) continue;
      if (el.closest(FACT) && el.checkVisibility({ checkVisibilityCSS: true })) clippedFacts.push({ el, px });
      else hits.push({ el, px });
    }
    const culprit = (/** @type {Element} */ el) => {
      const r = el.getBoundingClientRect();
      let worst = 1;
      /** @type {Element | null} */ let found = null;
      for (const d of [...el.querySelectorAll('*')].slice(0, 3000)) {
        const dr = d.getBoundingClientRect();
        if (!dr.width && !dr.height) continue;
        const spill = Math.max(dr.right - r.right, r.left - dr.left);
        if (spill > worst + 0.5) ((worst = spill), (found = d));
      }
      return found;
    };
    const pseudo = (/** @type {Element} */ e) =>
      ['::before', '::after'].some((p) => {
        const ps = getComputedStyle(e, p);
        return ps.position === 'absolute' && ps.content !== 'none';
      });
    for (const h of clippedFacts) {
      if (clippedFacts.some((o) => o !== h && h.el.contains(o.el) && o.px >= h.px - 1)) continue;
      overflow.push({ selector: `cut fact: ${describe(h.el)}`, px: h.px, text: /** @type {HTMLElement} */ (h.el).innerText.replace(/\s+/g, ' ').trim().slice(0, 40) });
    }
    for (const h of hits) {
      if (hits.some((o) => o !== h && h.el.contains(o.el) && o.px >= h.px - 1)) continue;
      const d = culprit(h.el);
      if (d && anyAncestor(d, h.el, (e) => { const cs = getComputedStyle(e); return cs.position === 'absolute' || cs.position === 'fixed' || parseFloat(cs.marginLeft) < 0 || parseFloat(cs.marginRight) < 0; })) continue;
      if (!d && (pseudo(h.el) || [...h.el.querySelectorAll('*')].slice(0, 3000).some(pseudo))) continue;
      const src = d ?? h.el;
      const text = (src instanceof HTMLElement ? src.innerText : src.textContent) ?? '';
      overflow.push({ selector: describe(h.el) + (d ? `  [widest: ${describe(d).split(' > ').pop()}]` : ''), px: h.px, text: text.replace(/\s+/g, ' ').trim().slice(0, 40) });
    }

    // 2. Blank sections & wrapping page header actions.
    const replaced = new Set(['IMG', 'SVG', 'CANVAS', 'VIDEO', 'INPUT', 'SELECT', 'TEXTAREA', 'BUTTON']);
    const contentBoxes = (/** @type {Element} */ scope) => {
      /** @type {{ el: Element, r: DOMRect }[]} */ const rects = [];
      for (const el of scope.querySelectorAll('*')) {
        const r = el.getBoundingClientRect();
        if (r.width < 1 || r.height < 1) continue;
        let seen = replaced.has(el.tagName.toUpperCase()) || [...el.childNodes].some((n) => n.nodeType === Node.TEXT_NODE && n.textContent?.trim());
        if (!seen) {
          const cs = getComputedStyle(el);
          const fill = cs.backgroundColor !== 'rgba(0, 0, 0, 0)' && cs.backgroundColor !== 'transparent';
          const edge = ['top', 'right', 'bottom', 'left'].some((s) => parseFloat(cs.getPropertyValue(`border-${s}-width`)) > 0);
          seen = fill || edge || cs.backgroundImage !== 'none';
        }
        if (seen && shown(el) && !anyAncestor(el, scope, (e) => getComputedStyle(e).position === 'fixed')) rects.push({ el, r });
      }
      return rects;
    };
    const reachBelow = (/** @type {Element} */ scope, /** @type {number} */ y) => {
      let top = Infinity, bottom = -Infinity;
      for (const { r } of contentBoxes(scope)) {
        if (r.top < y - 1) continue;
        top = Math.min(top, r.top);
        bottom = Math.max(bottom, r.bottom);
      }
      return bottom > top ? bottom - Math.max(y, top) : 0;
    };
    const main = document.querySelector('main');
    for (const ctl of [...document.querySelectorAll('[role=tab][aria-selected="true"], [role=radiogroup] [role=radio][aria-checked="true"]')].filter(shown)) {
      const group = ctl.closest('[role=tablist], [role=radiogroup]');
      const groupName = group?.getAttribute('aria-label') ?? '';
      const ids = (ctl.getAttribute('aria-controls') ?? '').split(/\s+/).filter(Boolean);
      if (ids.length) {
        for (const id of ids) {
          const target = document.getElementById(id);
          const h = target ? target.getBoundingClientRect().height : 0;
          if (!target || !shown(target) || h <= 40)
            blank.push({ selector: `${groupName || 'tabs'} › ${labelOf(ctl)}: #${id} ${!target ? 'missing' : !shown(target) ? 'hidden' : `${Math.round(h)}px tall`}`, text: '' });
        }
        continue;
      }
      if (!main || !group || !(groupName === 'Show' || ctl.closest('.phone-pick'))) continue;
      const pickBottom = group.getBoundingClientRect().bottom;
      const reach = reachBelow(main, pickBottom);
      if (reach < 40) blank.push({ selector: `section picker "${groupName}" › ${labelOf(ctl)}: ${Math.round(reach)}px of content under it`, text: '' });
      const first =
        window.scrollY > 0
          ? Infinity
          : Math.min(
              ...contentBoxes(main)
                .filter(({ el, r }) => r.top >= pickBottom - 1 && !anyAncestor(el.parentElement, main, (e) => getComputedStyle(e).overflowY !== 'visible' && r.top < e.getBoundingClientRect().top - 0.5))
                .map(({ r }) => r.top),
            );
      if (Number.isFinite(first) && Math.abs(first - pickBottom - 12) > 1)
        blank.push({ selector: `section picker "${groupName}" › ${labelOf(ctl)}: the section starts ${Math.round(first - pickBottom)}px under it, not 12`, text: '' });
    }
    if (main && shown(main)) {
      const header = main.querySelector('.page > header');
      const reach = reachBelow(main, header && shown(header) ? header.getBoundingClientRect().bottom : main.getBoundingClientRect().top);
      if (reach < 80) blank.push({ selector: `main: ${Math.round(reach)}px of content under the page header`, text: '' });
    }
    for (const acts of document.querySelectorAll('.page > header .actions')) {
      if (!shown(acts)) continue;
      const tops = [...acts.querySelectorAll('.btn, [data-gate-why]')]
        .filter((el) => shown(el) && el.getBoundingClientRect().width > 0 && !anyAncestor(el.parentElement, acts, (e) => e.matches('[role=menu], [role=dialog], dialog') || ['fixed', 'absolute'].includes(getComputedStyle(e).position)))
        .map((el) => el.getBoundingClientRect());
      const rows = tops.filter((r, i) => tops.findIndex((q) => Math.abs(q.top + q.height / 2 - (r.top + r.height / 2)) < 8) === i).length;
      if (rows > 1) blank.push({ selector: `page header: its actions wrap onto ${rows} rows`, text: '' });
    }

    // 3. Covered controls.
    const allowedCover = (/** @type {Element} */ el) =>
      anyAncestor(el, document.body, (e) => {
        if (e.matches('dialog, [popover], [role=menu], [role=dialog], [role=tooltip]')) return true;
        const cs = getComputedStyle(e);
        if (cs.position === 'fixed') return true;
        if (cs.position === 'sticky') {
          const top = parseFloat(cs.top);
          return Number.isFinite(top) && Math.abs(e.getBoundingClientRect().top - top) < 1.5;
        }
        return false;
      });
    for (const el of document.querySelectorAll('main button, main select, main input:not([type=hidden]), main [role=tab], main [role=radio], main [role=radiogroup], main a.btn')) {
      if (!shown(el) || getComputedStyle(el).pointerEvents === 'none') continue;
      const r = el.getBoundingClientRect();
      if (r.width < 8 || r.height < 8) continue;
      const points = [
        [r.left + r.width / 2, r.top + r.height / 2],
        [r.left + r.width / 2, r.top + 3],
        [r.left + r.width / 2, r.bottom - 3],
        [r.left + 3, r.top + r.height / 2],
        [r.right - 3, r.top + r.height / 2],
      ];
      for (const [x, y] of points) {
        if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) continue;
        const hit = document.elementFromPoint(x, y);
        if (!hit || hit === el || el.contains(hit) || hit.contains(el) || allowedCover(hit)) continue;
        cover.push({ selector: `covered: ${shortTag(el, 2, false)} "${labelOf(el, 32)}" under ${shortTag(hit, 2, false)} "${labelOf(hit, 32)}"`, text: '' });
        break;
      }
    }

    // 4. Cut selects.
    const ctx = document.createElement('canvas').getContext('2d');
    if (ctx) {
      for (const el of document.querySelectorAll('main select')) {
        if (!(el instanceof HTMLSelectElement) || !shown(el)) continue;
        const sname = el.getAttribute('aria-label') ?? '';
        const shownEl = el.parentElement?.querySelector('.shown');
        if (shownEl instanceof HTMLElement) {
          if (shownEl.scrollWidth > shownEl.clientWidth + 1) cover.push({ selector: `cut select: "${sname}" shows "${shownEl.textContent?.trim()}"`, text: '' });
          continue;
        }
        const text = el.selectedOptions[0]?.textContent?.trim() ?? '';
        if (!text) continue;
        const cs = getComputedStyle(el);
        ctx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
        if (ctx.measureText(text).width > el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) + 1)
          cover.push({ selector: `cut select: "${sname}" shows "${text}"`, text: '' });
      }
    }

    const picker = [...document.querySelectorAll('.phone-pick, [role=radiogroup][aria-label="Show"]')].some((el) => el.checkVisibility({ checkVisibilityCSS: true }));
    return { overflow, blank, cover, picker };
  }, SCOPE_PREFIXES);
}

const EXACT_ARGS = exact
  ? ['--disable-gpu', '--disable-lcd-text', '--disable-partial-raster', '--disable-accelerated-2d-canvas', '--disable-checker-imaging', '--disable-features=DecodeJpeg420ImagesToYUV,DecodeLossyWebPImagesToYUV', '--force-color-profile=srgb']
  : [];

const browser = await launchBrowser({ args: EXACT_ARGS, logFallback: true });
const yellow = (/** @type {string} */ t) => `\u001b[1;33m${t}\u001b[0m`;
let count = 0;
/** @type {string[]} */ const failures = [];
/** @type {Record<string, string>} */ const failed = {};
/** @type {string[]} */ const shots = [];
/** @type {{ name: string, selector: string, px: number, text: string }[]} */ const overflows = [];
const fail = (/** @type {string} */ name, /** @type {string} */ why) => {
  failures.push(`${name}: ${why}`);
  failed[name] ??= why;
};

async function shot(/** @type {import('playwright-core').Page} */ page, /** @type {import('./scenes.mjs').Scene} */ scene, /** @type {string} */ vp, /** @type {string} */ name) {
  const full = scene.fullPage ?? (vp !== 'mobile' && vp !== 'small');
  await page.evaluate((keep) => {
    if (!keep) window.scrollTo(0, 0);
    const a = document.activeElement;
    if (a instanceof HTMLElement && a.classList.contains('skip')) a.blur();
  }, !!scene.keepScroll && !full);
  const hasFixedBar = await page.evaluate(() =>
    [...document.querySelectorAll('body *')].some((el) => {
      const cs = getComputedStyle(el);
      const r = el.getBoundingClientRect();
      return cs.position === 'fixed' && cs.display !== 'none' && cs.visibility !== 'hidden' && r.height > 24 && r.width > 200;
    }),
  );
  if (full && hasFixedBar) {
    for (let k = 0; k < 2; k++) {
      const h = await page.evaluate(() => document.documentElement.scrollHeight);
      const cur = page.viewportSize();
      if (!cur || cur.height >= h) break;
      await page.setViewportSize({ width: cur.width, height: Math.min(h, 8000) });
      await settle(page);
    }
  }
  if (exact) writeFileSync(resolve(outDir, `${name}.dom.txt`), await domDump(page));
  await page.screenshot({ path: resolve(outDir, `${name}.png`), fullPage: full, ...(exact ? { animations: /** @type {const} */ ('disabled'), caret: /** @type {const} */ ('hide') } : {}) });
  shots.push(name);
}

/**
 * @param {import('./scenes.mjs').Scene} scene
 * @param {'dark' | 'light'} theme
 * @param {import('./scenes.mjs').Viewport} vp
 */
async function shoot(scene, theme, vp, touch = false) {
  const name = `${scene.name}--${themeId ?? theme}--${vp}${touch ? '+touch' : ''}`;
  const context = await browser.newContext({
    viewport: VIEWPORTS[vp],
    hasTouch: touch,
    deviceScaleFactor: vp === 'mobile' || vp === 'small' ? 2 : 1,
    colorScheme: theme === 'light' ? 'light' : 'dark',
    reducedMotion: 'reduce',
  });
  const page = await context.newPage();
  page.on('pageerror', (e) => fail(name, e.message));
  let picker = false;
  try {
    await page.clock.install({ time: paused ? FIXED_NOW.getTime() - 3_600_000 : FIXED_NOW });
    if (paused) await page.clock.pauseAt(FIXED_NOW);
    await page.addInitScript(
      ([t, id]) => {
        localStorage.setItem('folo.theme', t);
        localStorage.setItem('folo.shoot', '1');
        if (id) localStorage.setItem('folo.prefs', JSON.stringify({ theme: t, [`${t}Theme`]: id }));
      },
      [theme, themeId ?? ''],
    );
    if (exact) await page.addInitScript(() => (Math.random = () => 0.5));
    if (paused) await makeQuiet(page);
    const res = await page.goto(`${base}${ENTRY}?mock=1${scene.search ? `&${scene.search}` : ''}#${scene.path}`, { waitUntil: 'networkidle' });
    if (res && !res.ok()) throw new Error(`${ENTRY} answered ${res.status()}`);
    await page.evaluate(() => document.fonts.ready);
    await page.clock.runFor(scene.advance ?? 2000);
    if (scene.setup) await scene.setup(page, { vp, theme });
    await settle(page);
    if (exact) {
      count++;
      await shot(page, scene, vp, name);
      return false;
    }
    const resQa = await qaChecks(page);
    for (const o of resQa.overflow) (overflows.push({ name, ...o }), console.warn(`${yellow('! overflow')} ${name}  ${o.selector}  +${o.px}px`));
    for (const b of resQa.blank) (overflows.push({ name, px: 0, ...b }), console.warn(`${yellow('! blank')} ${name}  ${b.selector}`));
    for (const c of resQa.cover) (overflows.push({ name, px: 0, ...c }), console.warn(`${yellow('! covered')} ${name}  ${c.selector}`));
    picker = resQa.picker;
    count++;
    if (!qa) await shot(page, scene, vp, name);
  } catch (e) {
    fail(name, e instanceof Error ? e.message : String(e));
  } finally {
    await context.close();
  }
  return picker;
}

const qaSizes = (process.env.FOLO_QA_SIZES ?? 'wide,tablet,mobile,small').split(',').map((v) => v.trim());
/** @type {(() => Promise<void>)[]} */ const qaJobs = [];
/** @type {(() => Promise<void>)[]} */ const shotJobs = [];
try {
  for (const scene of scenes) {
    const themes = (scene.themes ?? ['dark', 'light']).filter((m) => !themeMode || m === themeMode);
    if (!themes.length) continue;
    const viewports = scene.viewports ?? ['desktop', 'mobile'];
    if (!qa) {
      for (const theme of themes)
        for (const vp of viewports)
          if (picked(`${scene.name}--${themeId ?? theme}--${vp}`)) shotJobs.push(() => shoot(scene, theme, vp).then(() => {}));
      continue;
    }
    const first = themes.includes('dark') ? 'dark' : themes[0];
    for (const vp of viewports.filter((v) => qaSizes.includes(v))) {
      if (!picked(`${scene.name}--${themeId ?? first}--${vp}`)) continue;
      const touch = (vp === 'mobile' || vp === 'small') && scene.touch !== false;
      qaJobs.push(async () => {
        if ((await shoot(scene, first, vp, touch)) && first === 'dark' && themes.includes('light')) await shoot(scene, 'light', vp, touch);
      });
    }
  }
  const [shard, shards] = (process.env.FOLO_QA_SHARD ?? '1/1').split('/').map(Number);
  if (!(Number.isInteger(shard) && Number.isInteger(shards) && shard >= 1 && shard <= shards)) throw new Error(`FOLO_QA_SHARD=${process.env.FOLO_QA_SHARD}: expected i/n with 1 <= i <= n`);
  const queue = [...qaJobs.filter((_, i) => i % shards === shard - 1), ...shotJobs];
  const jobs = qa || exact ? Math.max(1, Number(jobsArg) || Number(process.env.FOLO_QA_JOBS) || Math.min(8, availableParallelism())) : 1;
  await Promise.all(Array.from({ length: jobs }, async () => { for (let job = queue.shift(); job; job = queue.shift()) await job(); }));
} finally {
  await browser.close();
  await server.close();
}

const secs = Math.round((Date.now() - started) / 1000);
const part = process.env.FOLO_QA_SHARD ? ` (shard ${process.env.FOLO_QA_SHARD})` : '';
console.log(qa ? `QA: ${count} scene states checked in ${secs} s${part}` : `${count} shots -> ${outDir} (${secs} s)`);
if (exact) writeFileSync(resolve(outDir, 'shoot.json'), JSON.stringify({ entry: ENTRY, base, only: only ?? null, missing: null, secs, shots: shots.sort(), failed }, null, 1));

const report = resolve(outDir, only ? `qa-${only.replace(/[^\w-]+/g, '_')}.txt` : 'qa.txt');
const order = (/** @type {string} */ n) => scenes.findIndex((s) => s.name === n.split('--')[0]);
overflows.sort((a, b) => order(a.name) - order(b.name) || a.name.localeCompare(b.name));
if (overflows.length) {
  const shotCount = new Set(overflows.map((o) => o.name)).size;
  const wide = overflows.filter((o) => o.px > 0).length;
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
} else {
  if (!qa) rmSync(report, { force: true });
  console.log('Shoot QA: nothing overflows horizontally, no blank sections, no covered controls.');
}
if (failures.length) {
  console.error(`${failures.length} problem(s):\n  ${failures.join('\n  ')}`);
  process.exitCode = 1;
}
