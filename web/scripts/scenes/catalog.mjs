// Catalog & evaluation scenes: Datasets, Models, Agent labeling, and Vision benchmarks.
import {
  btnClick, clickPark, clickWhen, dlg, imagesDecoded, park, pickOption, sc, scrollTo, tabClick, tabTo, until, untilDrawn,
  VP_ALL, VP_ALL_S, VP_D, VP_DLM, VP_DM, VP_DMS, VP_DTM, VP_DWLT, VP_M, VP_MS, VP_TM, VP_WIDE, wait, waitPark,
} from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */
/** @typedef {import('../scenes.mjs').Viewport} Viewport */

const openAdd = async (/** @type {Page} */ p) => (await p.getByRole('button', { name: 'Add dataset' }).first().click(), dlg(p).waitFor());
const openInspector = async (/** @type {Page} */ p) => (await p.locator('.cell img.loaded').first().waitFor(), await p.locator('.cell').nth(1).click(), dlg(p, '.stage img.loaded').waitFor());
const gridLoaded = async (/** @type {Page} */ p, ms = 400) => (await p.locator('.cell img.loaded').nth(6).waitFor(), p.waitForTimeout(ms));
/** @param {[string, string, (readonly Viewport[])?, Partial<Scene>?][]} rows */
const mapRows = (rows) => rows.map(([name, path, viewports, extra]) => sc(name, path, { ...(viewports ? { viewports } : {}), ...extra }));

// Exercise the mounted Statistics card with counts too long for the four-column layout (QA-only fixture).
async function checkSplitCounts(/** @type {Page} */ page) {
  const label = page.locator('.kpi .splits .wide');
  const errors = await label.evaluateHandle((el) => {
    const errs = /** @type {string[]} */ ([]), vals = ['1,212,100', '102,400', '50,500'];
    window.addEventListener('error', (e) => { if (e.message.includes('ResizeObserver')) errs.push(e.message); });
    const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) n.textContent = (n.textContent ?? '').replace(/\d[\d,]*/g, () => vals.shift() ?? '');
    if (vals.length) throw new Error('Missing split counts');
    return errs;
  });
  for (const width of [1280, 1920, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    const r = await label.evaluate(async (el) => {
      await new Promise((res) => { const ro = new ResizeObserver(() => { ro.disconnect(); res(null); }); ro.observe(el); });
      const [train, rest] = Array.from(el.querySelectorAll('.seg'), (s) => s.getBoundingClientRect());
      const clip = el.closest('.splits'), dot = el.querySelector('.sep')?.getBoundingClientRect();
      if (!clip || !train || !rest || !dot) throw new Error('Missing split groups or separator');
      const box = clip.getBoundingClientRect(), tol = 0.5, wrapped = rest.top > train.top + tol;
      const separator = wrapped ? dot.right <= box.left + tol : dot.left >= train.right - tol && dot.right <= rest.left + tol;
      const clipped = clip.scrollWidth > clip.clientWidth + 1 || clip.scrollHeight > clip.clientHeight + 1 ||
        [train, rest].some((b) => b.left < box.left - tol || b.right > box.right + tol || b.top < box.top - tol || b.bottom > box.bottom + tol);
      return { wrapped, separator, clipped };
    });
    if (r.wrapped !== (width === 1280) || !r.separator || r.clipped) throw new Error(`Dataset split layout at ${width}px: ${JSON.stringify(r)}`);
  }
  const messages = await errors.jsonValue();
  if (messages.length) throw new Error(messages.join(', '));
}

const DS_HARD = '/datasets/ds_shapes_hard', DS_STATS = `${DS_HARD}?tab=stats`, DS_FAST = '/datasets/ds_fasteners';
/** @type {Scene[]} */
export const datasetScenes = [
  sc('datasets', '/datasets', { viewports: VP_DLM }),
  sc('datasets-list', '/datasets', { viewports: VP_DWLT, setup: async (p) => (await clickWhen(p, '[aria-label="Dataset view"] button:last-child'), await until(p, '.dataset-list .split'), park(p)) }),
  sc('datasets-class-balance', '/datasets', { viewports: VP_DM, fullPage: false, setup: async (p) => (await p.locator('.cs-btn:visible').first().waitFor(), await p.locator('.cs-btn:visible').first().click(), park(p)) }),
  sc('datasets-add', '/datasets', { fullPage: false, setup: openAdd }),
  sc('datasets-add-focus', '/datasets', { fullPage: false, viewports: VP_DM, setup: async (p) => (await openAdd(p), await tabClick(p, 'Generate sample set', false), tabTo(p, 'dialog[open] .chips input')) }),
  sc('dataset-stats', DS_STATS, { viewports: VP_ALL, qaViewports: VP_WIDE, setup: async (p, { vp }) => { if (vp === 'wide') await checkSplitCounts(p); } }),
  sc('dataset-stats-box-size', DS_STATS, { fullPage: true, viewports: VP_DM, setup: async (p) => (await clickWhen(p, 'button[aria-label="How box size is measured"]'), await park(p), p.clock.runFor(300)) }),
  sc('dataset-health-open', DS_STATS, { fullPage: false, viewports: VP_ALL, setup: async (p) => { await until(p, '#ds-health summary'); for (const s of await p.locator('#ds-health summary').all()) await s.click(); await park(p); } }),
  sc('dataset-issues', DS_STATS, { fullPage: true, viewports: VP_ALL, setup: async (p) => (await clickWhen(p, '#ds-health summary'), await btnClick(p, 'Show the warnings'), await until(p, '#ds-health .evidence .fix'), p.clock.runFor(500)) }),
  sc('dataset-histogram', DS_STATS, {
    fullPage: true, viewports: VP_DLM,
    setup: async (p, { vp }) => {
      await until(p, '#ds-size svg');
      await p.locator('#ds-size svg[aria-roledescription=chart]').evaluate((el, touch) => {
        const r = el.getBoundingClientRect(), pt = { clientX: r.left + r.width * 0.4, clientY: r.top + r.height * 0.6, bubbles: true };
        for (const type of touch ? ['pointerdown', 'pointerup'] : ['pointermove']) el.dispatchEvent(new PointerEvent(type, { ...pt, pointerType: touch ? 'touch' : 'mouse' }));
      }, vp === 'mobile');
      await p.locator('#ds-size .readout.at').waitFor({ state: 'visible', timeout: 3000 });
      await p.clock.runFor(300);
    },
  }),
  sc('datasets-add-existing', '/datasets', {
    fullPage: false, viewports: VP_DM,
    setup: async (p) => {
      await openAdd(p); await dlg(p, 'input[placeholder="e.g. D:/data/my-dataset"]').fill('D:/data/shapes');
      await dlg(p, 'form').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit());
      await until(p, 'text=Already registered as shapes');
      await p.clock.pauseAt((await p.evaluate(() => Date.now())) + 100);
      for (let t = 0; t < 2500; t += 250) { if (await p.locator('.cell img.loaded').nth(17).isVisible().catch(() => false)) break; await p.clock.runFor(250); await p.waitForTimeout(600); }
    },
  }),
  sc('dataset-images', `${DS_FAST}?class=2`, { fullPage: false, setup: (p) => gridLoaded(p) }),
  sc('dataset-images-unavailable', DS_FAST, { fullPage: false, viewports: VP_DM, setup: async (p) => (await p.locator('.cell img.loaded').nth(6).waitFor(), await p.locator('.cell img').evaluateAll((imgs) => [1, 4].forEach((i) => imgs[i]?.dispatchEvent(new Event('error')))), await until(p, '.cell .failed'), p.waitForTimeout(200)) }),
  sc('dataset-images-pastel', DS_HARD, { fullPage: false, viewports: VP_DM, setup: async (p) => (await p.evaluate(() => localStorage.setItem('folo.datasets.density', 's')), await p.reload({ waitUntil: 'networkidle' }), await p.clock.runFor(2000), gridLoaded(p)) }),
  sc('dataset-plain', DS_FAST, { fullPage: false, setup: (p) => gridLoaded(p) }),
  sc('dataset-display', `${DS_FAST}?class=2`, { fullPage: false, viewports: VP_M, setup: async (p) => (await p.locator('.cell img.loaded').first().waitFor(), await btnClick(p, 'Display options'), p.waitForTimeout(200)) }),
  sc('dataset-class-picker', DS_HARD, {
    fullPage: false, viewports: VP_MS,
    setup: async (p) => {
      await clickWhen(p, '.ds-toolbar .picker .trigger'); await until(p, '.ds-toolbar .picker .list [role="option"]');
      await p.evaluate(() => {
        const r = document.querySelector('.ds-toolbar .picker .list')?.getBoundingClientRect();
        if (!r) throw new Error('Missing class picker listbox');
        if (document.documentElement.scrollWidth > document.documentElement.clientWidth + 1 || r.left < -1 || r.right > window.innerWidth + 1)
          throw new Error(`Class picker listbox overflows viewport (${Math.round(r.left)}..${Math.round(r.right)} in ${window.innerWidth}px)`);
      });
      await p.keyboard.press('Escape'); await park(p);
    },
  }),
  sc('dataset-curate-cli', DS_HARD, { fullPage: false, viewports: VP_MS, setup: async (p) => (await clickWhen(p, '[data-curate-toggle]'), await until(p, '[data-dataset-curate-cli] pre.line'), park(p)) }),
  sc('dataset-inspector', DS_FAST, { viewports: VP_ALL, fullPage: false, setup: async (p) => (await openInspector(p), await park(p), p.waitForTimeout(200)) }),
  sc('dataset-inspector-tooltip', DS_FAST, { viewports: VP_DM, fullPage: false, setup: async (p) => (await openInspector(p), await dlg(p, 'button[aria-label="Zoom in"]:visible').first().hover(), p.clock.runFor(600)) }),
  sc('dataset-inspector-selected', DS_FAST, { viewports: VP_ALL, fullPage: false, setup: async (p) => (await openInspector(p), await dlg(p, '.labels button').first().click(), await park(p), p.waitForTimeout(300)) }),
  sc('datasets-add-invalid', '/datasets', { fullPage: false, viewports: VP_DM, setup: async (p) => (await openAdd(p), await dlg(p, 'input[placeholder="e.g. D:/data/my-dataset"]').fill('D:/data/my dataset'), await dlg(p, 'input[id$="-name"]').fill('my dataset!'), await dlg(p, 'button[type="submit"]').click(), dlg(p, 'input[aria-invalid="true"]').first().focus()) }),
  sc('datasets-nomatch', '/datasets', { themes: ['light'], viewports: VP_D, setup: async (p) => (await until(p, 'input[aria-label="Filter datasets"]'), p.fill('input[aria-label="Filter datasets"]', 'zebra')) }),
  sc('dataset-images-loading', DS_FAST, {
    fullPage: false, viewports: VP_DM,
    setup: async (p) => {
      await p.locator('.cell img.loaded').first().waitFor();
      await p.evaluate(() => {
        Object.defineProperty(HTMLImageElement.prototype, 'src', { set() {}, get: () => '', configurable: true });
        const set = Element.prototype.setAttribute;
        Element.prototype.setAttribute = function (n, v) { if (!(this instanceof HTMLImageElement && n === 'src')) set.call(this, n, v); };
      });
      await p.goto(p.url().replace('ds_fasteners', 'ds_shapes_hard')); await until(p, '.dsimg[aria-busy="true"] .cover');
    },
  }),
];

const waitModel = (/** @type {Page} */ p, /** @type {{ vp: string }} */ { vp }) => until(p, vp === 'mobile' ? '#pr svg' : '#cm .cell');
const openDetailsMobile = async (/** @type {Page} */ p, /** @type {{ vp: string }} */ { vp }) => (await until(p, '#pr svg'), vp === 'mobile' ? tabClick(p, 'Details') : undefined);
const openMatrix = async (/** @type {Page} */ p) => (await until(p, '#pr svg'), await tabClick(p, 'Confusion'), await btnClick(p, 'Explore the matrix'), until(p, '#cm .cell'));
const openExport = async (/** @type {Page} */ p, /** @type {string} */ vp, onnx = false, submit = false) => {
  if (vp === 'mobile') (await clickWhen(p, 'button[aria-label="More model actions"]'), await p.getByRole('menuitem', { name: 'Export' }).click());
  else await clickWhen(p, 'button:has-text("Export")');
  await until(p, 'dialog[open] fieldset');
  if (onnx) (await dlg(p, 'label:has-text("ONNX")').first().click(), await until(p, 'dialog[open] .switches'));
  if (submit) (await dlg(p, 'footer button:has-text("Export")').click(), await until(p, 'dialog[open] .done'));
};
const pickTrace = async (/** @type {Page} */ p, btnSel = '#pr .trace') => (await until(p, '#pr svg'), await p.locator(btnSel).click(), await p.locator('#pr .t-chip').nth(1).click(), await p.locator('#pr .t-chip').nth(3).click(), park(p));
const mFast = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => sc(name, '/models/m_fast_n', extra);

/** @type {Scene[]} */
export const modelScenes = [
  sc('models', '/models', { viewports: VP_ALL_S }),
  sc('models-long-group', '/models', {
    search: 'scenario=long-dataset-name', viewports: ['small', 'mobile'],
    setup: async (p) => {
      await until(p, '.m-group a.g-name:has-text("assembly_line")');
      await p.locator('.m-group').first().evaluate((h) => {
        const row = h.getBoundingClientRect(), label = h.querySelector('.g-head'), metric = h.querySelector('.m-col');
        if (!label || !metric) throw new Error('Missing model group or metric label');
        const box = label.getBoundingClientRect();
        if (box.top < row.top || box.bottom > row.bottom || box.left + label.scrollWidth > metric.getBoundingClientRect().left)
          throw new Error('The dataset label spills outside its group or into the score column');
      });
    },
  }),
  sc('model-compare', '/models/compare?ids=m_shapes_n,m_shapes_s', { viewports: VP_ALL_S, fullPage: true, setup: waitPark('#model-ap table[aria-busy="false"]') }),
  sc('model-compare-history', '/models', {
    viewports: VP_MS, fullPage: true,
    setup: async (p) => {
      await clickWhen(p, 'a[aria-label="Compare models"]');
      await pickOption(p, '#compare-model-add', 'm_hard_s'); await pickOption(p, '#compare-model-add', 'm_shapes_e5');
      await btnClick(p, 'Previous model'); await p.getByRole('radio', { name: 'AP50', exact: true }).click();
      await until(p, '#model-ap table[aria-busy="false"]');
      await p.goBack(); await until(p, 'a[aria-label="Compare models"]');
      await p.goForward(); await until(p, '#model-ap table[aria-busy="false"][aria-label="Per-class AP50"]');
      for (const panel of ['model-scores', 'model-ap', 'model-details'])
        if (await p.locator(`#${panel} thead th:last-child a`).getAttribute('href') !== '#/models/m_hard_s') throw new Error(`Forward restored the wrong model in ${panel}.`);
      await park(p);
    },
  }),
  sc('model-compare-four', '/models/compare?ids=m_shapes_s,m_shapes_n,m_hard_s', {
    viewports: VP_ALL_S, fullPage: true,
    setup: async (p, { vp }) => {
      await pickOption(p, 'select[aria-label="Add model"]', 'm_shapes_e5');
      await until(p, '#compare-model-3'); await until(p, '#model-ap table[aria-busy="false"]');
      if (!await p.locator('#compare-model-3').evaluate((el) => document.activeElement === el)) throw new Error('Adding a model lost focus when the evaluations finished.');
      if (vp === 'tablet') {
        const g = await p.locator('.models .slot').evaluateAll((slots) => {
          const label = slots[0].querySelector('.shown'), a = slots[0].querySelector('select'), b = slots[1].querySelector('select');
          if (!label || !a || !b) throw new Error('Missing comparison pickers');
          const orig = [...label.childNodes];
          try {
            const before = a.getBoundingClientRect().height;
            label.textContent = 'A long checkpoint name that wraps across multiple lines in the comparison picker';
            const r1 = a.getBoundingClientRect(), r2 = b.getBoundingClientRect();
            return { before, first: [r1.top, r1.height], next: [r2.top, r2.height] };
          } finally { label.replaceChildren(...orig); }
        });
        if (g.first[1] <= g.before + 0.5 || g.first.some((n, i) => Math.abs(n - g.next[i]) > 0.5)) throw new Error(`Comparison pickers with a wrapped checkpoint: ${JSON.stringify(g)}`);
      }
      await p.getByRole('button', { name: 'Set baseline for shapes-n-best' }).click();
      await p.getByRole('radio', { name: 'AP50', exact: true }).click();
      await until(p, '#model-ap table[aria-busy="false"]'); await park(p);
    },
  }),
  ...mapRows([
    ['model-compare-missing', '/models/compare?ids=m_gone,m_mini_n,m_fast_n', VP_DM, { fullPage: true, setup: waitPark('#model-ap table[aria-busy="false"]') }],
    ['model-compare-export', '/models', VP_DM, { fullPage: false, setup: async (p) => (await clickWhen(p, 'a[aria-label="Compare models"]'), await clickWhen(p, 'button[aria-label="Export model comparison"]:enabled'), await until(p, '[role="menuitem"]'), park(p, 300)) }],
    ['model-compare-empty', '/models/compare', VP_DM, { search: 'scenario=empty', setup: waitPark('main .empty') }],
    ['model-compare-error', '/models/compare', VP_DM, { search: 'scenario=error', setup: waitPark('main button:has-text("Retry")') }],
    ['model-detail', '/models/m_fast_n', VP_WIDE, { setup: waitModel }],
  ]),
  sc('model-coco-table-scrolled', '/models/m_coco_s', {
    viewports: ['desktop', 'wide'], fullPage: false, keepScroll: true,
    setup: async (p) => {
      await until(p, '#cm .cell'); await p.locator('#pr').scrollIntoViewIfNeeded();
      const classes = p.locator('#pr .scroll button.cls'), scroller = p.locator('#pr .scroll');
      if (await scroller.evaluate((el) => el.scrollHeight > el.clientHeight))
        for (const b of [classes.first(), classes.nth(Math.floor(await classes.count() / 2)), classes.last()]) await b.click({ trial: true, timeout: 4000 });
      await park(p); await scroller.evaluate((el) => (el.scrollTop = el.scrollHeight));
    },
  }),
  ...mapRows([
    ['model-detail-details', '/models/m_fast_n', VP_TM, { fullPage: true, setup: async (p, { vp }) => (vp === 'mobile' ? (await until(p, '#pr svg'), tabClick(p, 'Details')) : until(p, '#cm .cell')) }],
    ['model-o2o', '/models/m_shapes_s', VP_ALL, { fullPage: true, setup: openDetailsMobile }],
    ['model-f16', '/models/m_fast_n_f16', VP_DM, { fullPage: true, setup: openDetailsMobile }],
    ['model-eval-train-fallback', '/models/m_mini_n', VP_DM, { fullPage: true, setup: waitModel }],
    ['model-coco', '/models/m_coco_s', VP_DWLT, { setup: wait('#cm .cell') }],
    ['model-phone', '/models/m_fast_n', VP_M, { fullPage: true, setup: wait('#pr svg') }],
    ['model-phone-classes', '/models/m_fast_n', VP_M, { fullPage: true, setup: async (p) => (await until(p, '#pr svg'), await tabClick(p, 'Classes'), await p.locator('#per-class button.cls').first().click(), p.locator('#per-class button.disc').first().click()) }],
    ['model-phone-curve', '/models/m_fast_n', VP_M, { fullPage: false, setup: async (p) => (await until(p, '#pr svg'), await tabClick(p, 'Classes'), await p.locator('#per-class button.cls').nth(2).click(), await p.locator('#per-class .to-curve').click(), await until(p, '#pr .tools .back'), p.clock.runFor(500)) }],
    ['model-phone-trace', '/models/m_fast_n', VP_M, { fullPage: false, setup: (p) => pickTrace(p) }],
  ]),
  mFast('model-pr-pick', {
    keepScroll: true, viewports: VP_ALL, fullPage: false,
    setup: async (p, { vp }) => {
      await until(p, '#pr svg'); await p.locator('#pr').scrollIntoViewIfNeeded();
      const at = await p.locator('#pr path.line.context').nth(2).evaluate((el) => {
        const path = /** @type {SVGPathElement} */ (el), pt = path.getPointAtLength(path.getTotalLength() * 0.75);
        const r = /** @type {SVGSVGElement} */ (path.ownerSVGElement).getBoundingClientRect();
        return { x: r.left + pt.x, y: r.top + pt.y };
      });
      if (vp !== 'mobile') return void (await p.mouse.move(at.x, at.y));
      await p.locator('#pr svg[aria-roledescription=chart]').evaluate((svg, a) => { for (const type of ['pointerdown', 'pointerup']) svg.dispatchEvent(new PointerEvent(type, { pointerType: 'touch', clientX: a.x, clientY: a.y, bubbles: true })); }, at);
      await p.clock.runFor(100);
    },
  }),
  ...mapRows([
    ['model-trace-wide', '/models/m_fast_n', ['desktop', 'laptop', 'tablet'], { keepScroll: true, fullPage: false, setup: async (p) => (await pickTrace(p, '#pr button.trace'), p.locator('#pr').scrollIntoViewIfNeeded()) }],
    ['model-phone-confusion', '/models/m_fast_n', VP_M, { fullPage: true, setup: async (p) => (await until(p, '#pr svg'), await tabClick(p, 'Confusion'), until(p, '#cm .rk')) }],
    ['model-phone-matrix', '/models/m_fast_n', VP_M, { fullPage: true, setup: openMatrix }],
    ['model-coco-phone', '/models/m_coco_s', VP_M, { fullPage: true, setup: openMatrix }],
    ['model-export', '/models/m_shapes_s', VP_ALL, { fullPage: false, setup: (p, { vp }) => openExport(p, vp) }],
    ['model-export-done', '/models/m_shapes_s', VP_ALL, { fullPage: false, setup: (p, { vp }) => openExport(p, vp, false, true) }],
    ['model-export-onnx-options', '/models/m_shapes_s', VP_DM, { fullPage: false, setup: async (p, { vp }) => (await openExport(p, vp, true), await dlg(p, '.switches label').first().click(), park(p)) }],
    ['model-export-onnx', '/models/m_fast_n', VP_ALL, { fullPage: false, setup: (p, { vp }) => openExport(p, vp, true, true) }],
    ['model-metric-help', '/models/m_fast_n', VP_ALL, { fullPage: false, setup: async (p, { vp }) => (await until(p, '#pr svg'), vp === 'mobile' && (await p.locator('button.meta-line').click(), await p.locator('.kpi-line').click()), await btnClick(p, 'What these metrics mean'), p.clock.runFor(1500)) }],
    ['model-classes-selected', '/models/m_fast_n', ['desktop', 'laptop'], { fullPage: true, setup: async (p) => (await until(p, '#cm .cell'), await p.locator('#pr button.cls').nth(1).click(), await p.locator('#pr button.cls').nth(4).click(), park(p)) }],
    ['models-engine-how', '/models', VP_ALL_S, { fullPage: true, setup: async (p) => (await clickWhen(p, 'details.bench > summary'), await until(p, '#engine-speed'), p.locator('#engine-speed summary', { hasText: 'How this was measured' }).click()) }],
    ['models-train-split', '/models', VP_DM, { search: 'scenario=train-split' }],
    ['models-bench', '/models', VP_DM, { setup: clickPark('details.bench > summary') }],
    ['models-published', '/models', VP_DLM],
    ['model-published', '/models/folo-n', VP_ALL, { fullPage: true }],
    ['bench-nav-models', '/models', VP_M, { setup: wait('nav.sections a') }],
  ]),
];

const tiles = async (/** @type {Page} */ p, /** @type {{ vp: string }} */ { vp }) => (await until(p, '.agent'), vp !== 'mobile' && (await p.locator('.cell').count()) && (await p.locator('.cell img.loaded').nth(3).waitFor()), park(p));
const fillNewJob = async (/** @type {Page} */ p, /** @type {string} */ classes) => (await until(p, 'dialog[open] input[id$="-name"]'), await dlg(p, 'input[id$="-name"]').fill('street-scenes'), await dlg(p, 'input[id$="-classes"]').fill(classes), p.keyboard.press('Enter'));
const scanDemoVideo = async (/** @type {Page} */ p, /** @type {string} */ budget) => {
  await clickWhen(p, 'button[data-load-demo="three-clip"]'); await until(p, '[data-clip-row="court-demo-train.mp4"]');
  await p.locator('input[id$="-budget"]').fill(budget); await p.locator('input[id$="-max-samples"]').fill('12');
  await clickWhen(p, 'button[data-start-scan]'); await until(p, '[data-step-panel="queue"] [data-hard-section] [data-frame-card]', 15000);
};

/** @type {Scene[]} */
export const labelScenes = [
  ...mapRows([
    ['label-jobs', '/datasets/label', VP_ALL],
    ['label-new-dialog', '/datasets/label?new=1', VP_DM, { fullPage: false, setup: async (p) => (await fillNewJob(p, 'car, person, bicycle'), park(p)) }],
    ['label-job-fresh', '/datasets/label?new=1', VP_DTM, { setup: async (p) => (await fillNewJob(p, 'car, person'), await dlg(p, 'button[type="submit"]').click(), await until(p, '.zone'), park(p, 500)) }],
    ['label-job-pending', '/datasets/label/lb_7c21', VP_ALL, { fullPage: false, setup: tiles }],
    ['label-job-running', '/datasets/label/lb_3f9a?show=pending', VP_ALL, { fullPage: false, setup: tiles }],
    ['label-job-class', '/datasets/label/lb_51d0?show=review&class=1', VP_ALL_S, { fullPage: false, setup: tiles }],
    ['label-job-review', '/datasets/label/lb_51d0', VP_ALL, { fullPage: false, setup: tiles }],
    ['label-job-failed', '/datasets/label/lb_9e44', VP_DTM, { fullPage: false, setup: tiles }],
    ['label-editor', '/datasets/label/lb_51d0?image=5', VP_ALL, { fullPage: false, setup: async (p) => (await until(p, 'dialog[open] .boxes button'), await p.clock.runFor(800), await dlg(p, '.boxes button').first().click(), park(p)) }],
  ]),
  sc('label-review-advance', '/datasets/label/lb_51d0?show=review&image=23', {
    viewports: ['small'],
    setup: async (p) => {
      const sheet = p.locator('dialog.label-editor .body');
      await until(p, 'dialog .canvas img.loaded'); await sheet.evaluate((el) => { el.scrollTop = el.scrollHeight; });
      const approve = p.getByRole('button', { name: 'Looks right' });
      if (await p.evaluate(() => navigator.maxTouchPoints)) await approve.tap(); else await approve.click();
      await until(p, 'dialog .canvas img.loaded[alt="line-0624.jpg"]'); await approve.waitFor();
      if (!await sheet.evaluate((el) => { const port = el.getBoundingClientRect(), c = el.querySelector('.canvas-box')?.getBoundingClientRect(); return !!c && Math.min(c.bottom, port.bottom) - Math.max(c.top, port.top) >= c.height - 1; }))
        throw new Error('The next image can be approved with its canvas clipped.');
    },
  }),
  ...mapRows([
    ['label-dataset-dialog', '/datasets/label/lb_51d0', VP_DM, { fullPage: false, setup: async (p) => { await until(p, '.agent'); const h = p.locator('header').getByRole('button', { name: 'Create dataset' }); if (await h.isVisible()) await h.click(); await until(p, 'dialog[open] input[id$="-name"]'); await park(p); } }],
    ['label-video', '/datasets/label/video', VP_DMS],
    ['label-video-demo-loaded', '/datasets/label/video', VP_DM, { setup: async (p) => (await clickWhen(p, 'button[data-load-demo="three-clip"]'), await until(p, '[data-clip-row="court-demo-train.mp4"]'), park(p)) }],
    ['label-video-queue', '/datasets/label/video', VP_DMS, { setup: async (p) => (await scanDemoVideo(p, '6'), park(p)) }],
    ['label-video-uploaded', '/datasets/label/video', ['small'], { setup: async (p) => (await scanDemoVideo(p, '4'), await clickWhen(p, 'button[data-upload-labeling]:enabled'), await until(p, '[data-upload-success]', 15000), park(p)) }],
    ['label-video-finetune', '/datasets/label/video?job=lb_51d0', VP_DMS, { setup: waitPark('[data-split-preview]') }],
    ['label-video-eval', '/datasets/label/video', VP_DMS, { setup: async (p) => (await until(p, '#video-step-eval'), await tabClick(p, '4. Before / after eval'), await clickWhen(p, 'button[data-run-eval]:enabled'), await until(p, '[data-eval-report]', 10000), park(p)) }],
    ['label-unavailable', '/datasets/label', VP_DM, { search: 'scenario=no-labeling' }],
  ]),
];

const askAgent = async (/** @type {Page} */ p, /** @type {string} */ waitBtn, clickFinal = false) => {
  await clickWhen(p, 'button:has-text("Design with an agent")'); await clickWhen(p, 'dialog[open] button:has-text("Ask Claude Code")');
  await until(p, `dialog[open] button:has-text("${waitBtn}")`, 12000);
  if (clickFinal) await dlg(p, `button:has-text("${waitBtn}")`).click();
  await park(p, clickFinal ? 400 : 0);
};
const openNewLoop = async (/** @type {Page} */ p, /** @type {string | null} */ teacher = null) => (await clickWhen(p, 'button:has-text("New loop")'), teacher ? pickOption(p, 'dialog[open] select[id$="-teacher"]', teacher) : undefined);
const waitChart = wait('.top svg[aria-roledescription=chart]'), waitPairChart = wait('.pair svg[aria-roledescription=chart]');
const waitBoard = (/** @type {Page} */ p, /** @type {{ vp: string }} */ { vp }) => until(p, vp === 'mobile' ? 'ul.rows li a' : 'table.board tbody tr');
const B3 = '/benchmarks/bn_3c90', B5 = '/benchmarks/bn_5e12', B7 = '/benchmarks/bn_7a41', B9 = '/benchmarks/bn_9f03';

/** @type {Scene[]} */
export const benchScenes = [
  ...mapRows([
    ['bench-list', '/benchmarks', VP_ALL, { setup: (p, { vp }) => until(p, vp === 'mobile' ? '.rows li a' : 'table.benches tbody tr[data-row]') }],
    ['bench-new-dialog', '/benchmarks?new=1', VP_DM, { fullPage: false, setup: async (p) => (await until(p, 'dialog[open] input[id$="-name"]'), await dlg(p, 'input[id$="-name"]').fill('Warehouse bins'), await dlg(p, 'textarea').fill('A camera over the parts bins at the end of the line: fluorescent light, parts in piles that hide each other.'), park(p, 500)) }],
    ['bench-board', B3, VP_ALL, { setup: waitBoard }],
    ['bench-board-compare', B3, VP_D, { fullPage: false, setup: async (p) => { await until(p, 'table.board tbody tr .check input'); const b = p.locator('table.board tbody tr .check input'); await b.nth(1).check({ force: true }); await b.nth(2).check({ force: true }); await park(p); } }],
    ['bench-board-empty', B9, VP_DM],
    ['bench-add-model', `${B3}?add=model`, VP_DM, { fullPage: false, setup: async (p) => (await pickOption(p, 'dialog[open] select[id$="-model"]', 'm_mini_n'), park(p, 300)) }],
    ['bench-add-agent', `${B3}?add=agent`, VP_DM, { fullPage: false, setup: waitPark('dialog[open] [role=radiogroup][aria-label="Effort"]') }],
    ['bench-add-external', `${B3}?add=external`, VP_DM, { fullPage: false, setup: clickPark('dialog[open] details.how > summary') }],
    ['bench-conditions', `${B9}?tab=conditions`, VP_ALL, { setup: waitPark('.stage img', 800) }],
    ['bench-preview-distance', `${B3}?tab=conditions`, VP_D, { fullPage: false, setup: async (p) => (await until(p, 'select[id$="-cond"]'), await p.selectOption('select[id$="-cond"]', 'distance'), await p.locator('[role=radiogroup][aria-label="Severity"] [role=radio]').nth(4).click(), await until(p, '.stage img'), park(p, 1200)) }],
    ['bench-conditions-frozen', `${B7}?tab=conditions`, VP_DM, { setup: wait('.stage img') }],
    ['bench-design', `${B9}?tab=conditions`, VP_DM, { fullPage: false, setup: (p) => askAgent(p, 'Use this plan') }],
    ['bench-design-used', `${B9}?tab=conditions`, VP_D, { fullPage: false, setup: (p) => askAgent(p, 'Use this plan', true) }],
    ['bench-design-failed', `${B9}?tab=conditions`, VP_D, { search: 'scenario=bench-agent-fails', fullPage: false, setup: (p) => askAgent(p, 'Try again') }],
    ['bench-loops', `${B5}?tab=loops`, VP_DM, { setup: (p, { vp }) => until(p, vp === 'mobile' ? 'ul.rows a.m-row' : 'table.loops tbody tr') }],
    ['bench-loop-new', `${B3}?tab=loops`, VP_DTM, { fullPage: false, setup: async (p) => (await openNewLoop(p), await until(p, 'dialog[open] .s-text'), await dlg(p, '[role=radiogroup][aria-label="Generations"] [role=radio]').nth(2).click(), park(p, 600)) }],
    ['bench-loop-improved', `${B5}/loops/bl_07d1`, VP_ALL, { setup: waitChart }],
    ['bench-loop-held', `${B5}/loops/bl_5h02`, VP_DM, { setup: waitChart }],
    ['bench-loop-running', `${B3}/loops/bl_f3a0`, VP_DM, { setup: wait('.steps li') }],
    ['bench-loop-mobile-full', `${B5}/loops/bl_07d1`, VP_M, { fullPage: true, setup: waitChart }],
    ['bench-loop-gen0', `${B3}/loops/bl_g0a1`, VP_DTM, { search: 'scenario=bench-loop-gen0', setup: wait('.steps li') }],
    ['bench-loop-starved', `${B5}/loops/bl_9e40`, VP_DM, { setup: wait('table.gens tbody tr') }],
    ['bench-loop-new-weak', `${B5}?tab=loops`, VP_DTM, { fullPage: false, setup: async (p) => (await openNewLoop(p, 'm_shapes_e5'), scrollTo(p, 'dialog[open] .fc.warn', 'center', 300)) }],
  ]),
  .../** @type {[string, string][]} */ ([['stops', '0.9'], ['lower', '0.30']]).map(([which, value]) => sc(`bench-loop-new-${which}`, `${B5}?tab=loops`, {
    fullPage: false, viewports: which === 'stops' ? VP_DM : VP_D,
    setup: async (p) => (await openNewLoop(p, 'm_shapes_e5'), await until(p, 'dialog[open] input[id$="-conf"]'), await dlg(p, 'input[id$="-conf"]').fill(value), await p.clock.runFor(300), scrollTo(p, 'dialog[open] .fc', 'center')),
  })),
  sc('bench-entry-error-explorer', `${B3}/entries/be_f101`, { fullPage: false, keepScroll: true, viewports: VP_DM, setup: async (p) => (await until(p, '#images .tile img'), await scrollTo(p, '#images', 'start'), await p.locator('[role="radiogroup"][aria-label="Filter images by error"] [role="radio"]').nth(1).click(), park(p, 500)) }),
  sc('bench-entry-mixed', `${B7}/entries/be_p201`, { fullPage: false, keepScroll: true, viewports: VP_ALL, setup: async (p) => (await until(p, '#images .tile img'), scrollTo(p, '#images', 'start', 800)) }),
  .../** @type {[string, number, number][]} */ ([['portrait', 0, 0.9], ['wide', 2.5, 99]]).map(([which, lo, hi]) => sc(`bench-entry-viewer-${which}`, `${B7}/entries/be_p201`, {
    fullPage: false, viewports: VP_DM,
    setup: async (p) => {
      await until(p, '#images .tile img'); await p.clock.runFor(800);
      let k = -1;
      for (let i = 0; i < 60 && k < 0; i++) {
        await imagesDecoded(p);
        k = await p.evaluate(([a, b]) => [...document.querySelectorAll('#images .tile img')].findIndex((im) => im instanceof HTMLImageElement && im.naturalHeight > 0 && im.naturalWidth / im.naturalHeight > a && im.naturalWidth / im.naturalHeight < b), [lo, hi]);
        if (k < 0) (await p.clock.runFor(250), await p.waitForTimeout(100));
      }
      if (k < 0) throw new Error(`no ${which} photo in the first page`);
      await p.locator('#images .tile').nth(k).click(); await untilDrawn(p, 'dialog[open] .v-img img'); await park(p, 600);
    },
  })),
  sc('bench-preview-mixed', `${B7}?tab=conditions`, {
    fullPage: false, viewports: VP_DM,
    setup: async (p) => {
      await until(p, 'select[id$="-cond"]'); await p.selectOption('select[id$="-cond"]', 'distance');
      await p.locator('.stage').scrollIntoViewIfNeeded();
      await p.locator('[role=radiogroup][aria-label="Severity"] [role=radio]').nth(3).click({ force: true });
      await untilDrawn(p, '.stage img');
      for (let i = 0; i < 24; i++) {
        await p.clock.runFor(400); await imagesDecoded(p);
        if (await p.evaluate(() => [...document.querySelectorAll('.stage img')].some((im) => im instanceof HTMLImageElement && im.naturalHeight > im.naturalWidth))) break;
        await p.locator('button[aria-label="Next image"]').click({ force: true }); await untilDrawn(p, '.stage img');
      }
      await p.clock.runFor(800); await scrollTo(p, '.stage', 'center');
    },
  }),
  sc('bench-add-external-sending', `${B9}?add=external`, {
    fullPage: false, viewports: VP_DM,
    setup: async (p) => {
      await until(p, 'dialog[open] .file button');
      const passes = [[null, null], ...['low_light', 'overexposure', 'low_contrast', 'defocus', 'motion_blur', 'sensor_noise', 'haze', 'color_cast', 'jpeg', 'low_resolution', 'distance', 'occlusion'].flatMap((c) => [1, 3, 5].map((s) => [c, s]))];
      const box = { class: 0, score: 0.62, x1: 120.5, y1: 88.25, x2: 210.75, y2: 160.5 };
      const records = passes.flatMap(([c, s]) => Array.from({ length: 200 }, (_, i) => ({ image: String(i + 1), ...(c ? { condition: c, severity: s } : {}), boxes: Array.from({ length: 12 }, () => box) })));
      await dlg(p, 'input[type="file"]').setInputFiles({ name: 'rtdetr-l-predictions.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ predictions: records })) });
      await until(p, 'dialog[open] .f-state.ok', 20000);
      await dlg(p, 'button[type="submit"]').click(); await until(p, 'dialog[open] .f-send');
      for (let i = 0; i < 12; i++) await p.clock.runFor(300);
      await park(p);
    },
  }),
  ...mapRows([
    ['bench-entry-calibration-mixed', `${B7}/entries/be_p201`, VP_DM, { fullPage: false, keepScroll: true, setup: (p) => scrollTo(p, '#calibration', 'start', 600) }],
    ['bench-entry-calibration-nocal', `${B7}/entries/be_p205`, VP_DM, { fullPage: false, keepScroll: true, setup: (p) => scrollTo(p, '#score', 'start', 600) }],
    ['bench-entry-selflabel-none', `${B5}/entries/be_5a30`, VP_DM, { fullPage: false, keepScroll: true, setup: (p) => scrollTo(p, '#self-labeling', 'start', 600) }],
    ['bench-board-pond', B7, VP_DM, { setup: waitBoard }],
    ['bench-entry-stale', `${B3}/entries/be_f100`, VP_DM, { fullPage: false, setup: wait('#score') }],
    ['bench-compare-stale', `${B3}/compare?entries=be_f101,be_f100`, VP_DM, { fullPage: false, setup: wait('.chips .chip') }],
    ['bench-conditions-failed-only', `${B9}?tab=conditions`, VP_DM, { search: 'scenario=bench-failed-only', setup: wait('.stage img') }],
    ['bench-entry-loop', `${B3}/entries/be_f103`, VP_DM, { fullPage: false, setup: async (p) => (await clickWhen(p, 'button:has-text("Test it: start a loop")'), await until(p, 'dialog[open] .s-text'), park(p, 600)) }],
    ['bench-compare', `${B3}/compare?entries=be_f101,be_f103`, VP_DLM, { setup: waitPairChart }],
    ['bench-compare-4', `${B3}/compare?entries=be_f101,be_f102,be_f104,be_f106`, VP_DTM, { setup: waitPairChart }],
    ['bench-compare-4-full', `${B3}/compare?entries=be_f101,be_f102,be_f104,be_f106`, VP_M, { fullPage: true, setup: waitPairChart }],
    ['bench-compare-one', `${B3}/compare?entries=be_f101,be_gone`, VP_DM],
    ['bench-board-pick', B3, VP_M, { setup: async (p) => { await clickWhen(p, 'button:has-text("Select")'); const b = p.locator('ul.rows .m-check input'); await b.nth(0).check(); await b.nth(2).check(); await park(p); } }],
    ['bench-unavailable', '/benchmarks', VP_DM, { search: 'scenario=no-bench' }],
  ]),
];
