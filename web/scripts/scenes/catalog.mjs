// Catalog & evaluation scenes: Datasets, Models, Agent labeling, and Vision benchmarks.
import {
  btnClick, clickPark, clickWhen, imagesDecoded, park, pickOption, scrollTo, tabClick, tabTo, until, untilDrawn,
  VP_ALL, VP_ALL_S, VP_D, VP_DLM, VP_DM, VP_DTM, VP_M, VP_TM, VP_WIDE, wait, waitPark,
} from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */

const openAdd = async (/** @type {Page} */ page) => (await page.getByRole('button', { name: 'Add dataset' }).first().click(), page.locator('dialog[open]').waitFor());
const openInspector = async (/** @type {Page} */ page) => (await page.locator('.cell img.loaded').first().waitFor(), await page.locator('.cell').nth(1).click(), page.locator('dialog[open] .stage img.loaded').waitFor());
const gridLoaded = async (/** @type {Page} */ page, ms = 400) => (await page.locator('.cell img.loaded').nth(6).waitFor(), page.waitForTimeout(ms));

// Exercise the mounted Statistics card with counts too long for the four-column layout.
// Limit the fixture to QA so screenshots keep their actual dataset values.
async function checkSplitCounts(/** @type {Page} */ page) {
  const label = page.locator('.kpi .splits .wide');
  const errors = await label.evaluateHandle((el) => {
    const errors = /** @type {string[]} */ ([]);
    window.addEventListener('error', (e) => { if (e.message.includes('ResizeObserver')) errors.push(e.message); });
    const values = ['1,212,100', '102,400', '50,500'];
    const texts = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (let node = texts.nextNode(); node; node = texts.nextNode()) {
      node.textContent = (node.textContent ?? '').replace(/\d[\d,]*/g, () => values.shift() ?? '');
    }
    if (values.length) throw new Error('Missing split counts');
    return errors;
  });
  for (const width of [1280, 1920, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    const result = await label.evaluate(async (el) => {
      // The QA clock is paused. Wait for native layout before inspecting painted rows.
      await new Promise((resolve) => {
        const observer = new ResizeObserver(() => { observer.disconnect(); resolve(null); });
        observer.observe(el);
      });
      const [train, rest] = Array.from(el.querySelectorAll('.seg'), (s) => s.getBoundingClientRect());
      const clip = el.closest('.splits'), dot = el.querySelector('.sep')?.getBoundingClientRect();
      if (!clip || !train || !rest || !dot) throw new Error('Missing split groups or separator');
      const box = clip.getBoundingClientRect();
      const tolerance = 0.5, wrapped = rest.top > train.top + tolerance;
      const separator = wrapped ? dot.right <= box.left + tolerance
        : dot.left >= train.right - tolerance && dot.right <= rest.left + tolerance;
      const clipped = clip.scrollWidth > clip.clientWidth + 1 || clip.scrollHeight > clip.clientHeight + 1 ||
        [train, rest].some((r) => r.left < box.left - tolerance || r.right > box.right + tolerance ||
          r.top < box.top - tolerance || r.bottom > box.bottom + tolerance);
      return { wrapped, separator, clipped };
    });
    if (result.wrapped !== (width === 1280) || !result.separator || result.clipped) {
      throw new Error(`Dataset split layout at ${width}px: ${JSON.stringify(result)}`);
    }
  }
  const messages = await errors.jsonValue();
  if (messages.length) throw new Error(messages.join(', '));
}

/** @type {Scene[]} */
export const datasetScenes = [
  { name: 'datasets', path: '/datasets', viewports: VP_DLM },
  {
    name: 'datasets-list', path: '/datasets', viewports: ['desktop', 'wide', 'laptop', 'tablet'],
    setup: async (page) => {
      await clickWhen(page, '[aria-label="Dataset view"] button:last-child');
      await until(page, '.dataset-list .split');
      await park(page);
    },
  },
  { name: 'datasets-class-balance', path: '/datasets', viewports: VP_DM, fullPage: false, setup: async (page) => { const s = page.locator('.cs-btn:visible').first(); await s.waitFor(); await s.click(); await park(page); } },
  { name: 'datasets-add', path: '/datasets', fullPage: false, setup: openAdd },
  { name: 'datasets-add-focus', path: '/datasets', fullPage: false, viewports: VP_DM, setup: async (page) => (await openAdd(page), await tabClick(page, 'Generate sample set', false), tabTo(page, 'dialog[open] .chips input')) },
  {
    name: 'dataset-stats', path: '/datasets/ds_shapes_hard?tab=stats', viewports: VP_ALL, qaViewports: VP_WIDE,
    setup: async (page, { vp }) => { if (vp === 'wide') await checkSplitCounts(page); },
  },
  { name: 'dataset-stats-box-size', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: true, viewports: VP_DM, setup: async (page) => (await clickWhen(page, 'button[aria-label="How box size is measured"]'), await park(page), page.clock.runFor(300)) },
  { name: 'dataset-health-open', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: false, viewports: VP_ALL, setup: async (page) => { await until(page, '#ds-health summary'); for (const s of await page.locator('#ds-health summary').all()) await s.click(); await park(page); } },
  { name: 'dataset-issues', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: true, viewports: VP_ALL, setup: async (page) => (await clickWhen(page, '#ds-health summary'), await btnClick(page, 'Show the warnings'), await until(page, '#ds-health .evidence .fix'), page.clock.runFor(500)) },
  {
    name: 'dataset-histogram', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: true, viewports: VP_DLM,
    setup: async (page, { vp }) => {
      await until(page, '#ds-size svg');
      await page.locator('#ds-size svg[aria-roledescription=chart]').evaluate((el, touch) => {
        const r = el.getBoundingClientRect(), p = { clientX: r.left + r.width * 0.4, clientY: r.top + r.height * 0.6, bubbles: true };
        for (const type of touch ? ['pointerdown', 'pointerup'] : ['pointermove']) el.dispatchEvent(new PointerEvent(type, { ...p, pointerType: touch ? 'touch' : 'mouse' }));
      }, vp === 'mobile');
      await page.locator('#ds-size .readout.at').waitFor({ state: 'visible', timeout: 3000 });
      await page.clock.runFor(300);
    },
  },
  {
    name: 'datasets-add-existing', path: '/datasets', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await openAdd(page);
      await page.locator('dialog[open] input[placeholder="e.g. D:/data/my-dataset"]').fill('D:/data/shapes');
      await page.locator('dialog[open] form').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit());
      await until(page, 'text=Already registered as shapes');
      await page.clock.pauseAt((await page.evaluate(() => Date.now())) + 100);
      for (let t = 0; t < 2500; t += 250) { if (await page.locator('.cell img.loaded').nth(17).isVisible().catch(() => false)) break; await page.clock.runFor(250); await page.waitForTimeout(600); }
    },
  },
  { name: 'dataset-images', path: '/datasets/ds_fasteners?class=2', fullPage: false, setup: (page) => gridLoaded(page) },
  { name: 'dataset-images-unavailable', path: '/datasets/ds_fasteners', fullPage: false, viewports: VP_DM, setup: async (page) => (await page.locator('.cell img.loaded').nth(6).waitFor(), await page.locator('.cell img').evaluateAll((imgs) => [1, 4].forEach((i) => imgs[i]?.dispatchEvent(new Event('error')))), await until(page, '.cell .failed'), page.waitForTimeout(200)) },
  { name: 'dataset-images-pastel', path: '/datasets/ds_shapes_hard', fullPage: false, viewports: VP_DM, setup: async (page) => (await page.evaluate(() => localStorage.setItem('folo.datasets.density', 's')), await page.reload({ waitUntil: 'networkidle' }), await page.clock.runFor(2000), gridLoaded(page)) },
  { name: 'dataset-plain', path: '/datasets/ds_fasteners', fullPage: false, setup: (page) => gridLoaded(page) },
  { name: 'dataset-display', path: '/datasets/ds_fasteners?class=2', fullPage: false, viewports: VP_M, setup: async (page) => (await page.locator('.cell img.loaded').first().waitFor(), await btnClick(page, 'Display options'), page.waitForTimeout(200)) },
  {
    name: 'dataset-class-picker', path: '/datasets/ds_shapes_hard', fullPage: false, viewports: ['mobile', 'small'],
    setup: async (page) => {
      await page.locator('.ds-toolbar .picker .trigger').waitFor();
      await page.locator('.ds-toolbar .picker .trigger').click();
      await until(page, '.ds-toolbar .picker .list [role="option"]');
      await page.evaluate(() => {
        const list = document.querySelector('.ds-toolbar .picker .list');
        if (!list) throw new Error('Missing class picker listbox');
        const r = list.getBoundingClientRect();
        if (document.documentElement.scrollWidth > document.documentElement.clientWidth + 1 || r.left < -1 || r.right > window.innerWidth + 1)
          throw new Error(`Class picker listbox overflows viewport (${Math.round(r.left)}..${Math.round(r.right)} in ${window.innerWidth}px)`);
      });
      await page.keyboard.press('Escape');
      await park(page);
    },
  },
  { name: 'dataset-curate-cli', path: '/datasets/ds_shapes_hard', fullPage: false, viewports: ['mobile', 'small'], setup: async (page) => (await clickWhen(page, '[data-curate-toggle]'), await until(page, '[data-dataset-curate-cli] pre.line'), park(page)) },
  { name: 'dataset-inspector', path: '/datasets/ds_fasteners', viewports: VP_ALL, fullPage: false, setup: async (page) => (await openInspector(page), await park(page), page.waitForTimeout(200)) },
  { name: 'dataset-inspector-tooltip', path: '/datasets/ds_fasteners', viewports: VP_DM, fullPage: false, setup: async (page) => (await openInspector(page), await page.locator('dialog[open] button[aria-label="Zoom in"]:visible').first().hover(), page.clock.runFor(600)) },
  { name: 'dataset-inspector-selected', path: '/datasets/ds_fasteners', viewports: VP_ALL, fullPage: false, setup: async (page) => (await openInspector(page), await page.locator('dialog[open] .labels button').nth(0).click(), await park(page), page.waitForTimeout(300)) },
  { name: 'datasets-add-invalid', path: '/datasets', fullPage: false, viewports: VP_DM, setup: async (page) => (await openAdd(page), await page.locator('dialog[open] input[placeholder="e.g. D:/data/my-dataset"]').fill('D:/data/my dataset'), await page.locator('dialog[open] input[id$="-name"]').fill('my dataset!'), await page.locator('dialog[open] button[type="submit"]').click(), page.locator('dialog[open] input[aria-invalid="true"]').first().focus()) },
  { name: 'datasets-nomatch', path: '/datasets', themes: ['light'], viewports: VP_D, setup: async (page) => (await until(page, 'input[aria-label="Filter datasets"]'), page.fill('input[aria-label="Filter datasets"]', 'zebra')) },
  {
    name: 'dataset-images-loading', path: '/datasets/ds_fasteners', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await page.locator('.cell img.loaded').first().waitFor();
      await page.evaluate(() => {
        Object.defineProperty(HTMLImageElement.prototype, 'src', { set() {}, get: () => '', configurable: true });
        const set = Element.prototype.setAttribute;
        Element.prototype.setAttribute = function (name, value) { if (!(this instanceof HTMLImageElement && name === 'src')) set.call(this, name, value); };
      });
      await page.goto(page.url().replace('ds_fasteners', 'ds_shapes_hard'));
      await until(page, '.dsimg[aria-busy="true"] .cover');
    },
  },
];

const waitModel = (/** @type {Page} */ page, /** @type {{ vp: string }} */ { vp }) => until(page, vp === 'mobile' ? '#pr svg' : '#cm .cell');
const openDetailsMobile = async (/** @type {Page} */ page, /** @type {{ vp: string }} */ { vp }) => (await until(page, '#pr svg'), vp === 'mobile' ? tabClick(page, 'Details') : undefined);
const openMatrix = async (/** @type {Page} */ page) => (await until(page, '#pr svg'), await tabClick(page, 'Confusion'), await btnClick(page, 'Explore the matrix'), until(page, '#cm .cell'));
const openExport = async (/** @type {Page} */ page, /** @type {string} */ vp, onnx = false) => {
  if (vp === 'mobile') (await clickWhen(page, 'button[aria-label="More model actions"]'), await page.getByRole('menuitem', { name: 'Export' }).click());
  else await clickWhen(page, 'button:has-text("Export")');
  await until(page, 'dialog[open] fieldset');
  if (onnx) (await page.locator('dialog[open] label:has-text("ONNX")').first().click(), await until(page, 'dialog[open] .switches'));
};
const pickTrace = async (/** @type {Page} */ page, btnSel = '#pr .trace') => (await until(page, '#pr svg'), await page.locator(btnSel).click(), await page.locator('#pr .t-chip').nth(1).click(), await page.locator('#pr .t-chip').nth(3).click(), park(page));
const mFast = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => /** @type {Scene} */ ({ name, path: '/models/m_fast_n', ...extra });

/** @type {Scene[]} */
export const modelScenes = [
  { name: 'models', path: '/models', viewports: VP_ALL_S },
  {
    name: 'models-long-group', path: '/models', search: 'scenario=long-dataset-name', viewports: ['small', 'mobile'],
    setup: async (page) => {
      await until(page, '.m-group a.g-name:has-text("assembly_line")');
      await page.locator('.m-group').first().evaluate((heading) => {
        const row = heading.getBoundingClientRect();
        const label = heading.querySelector('.g-head');
        const metric = heading.querySelector('.m-col');
        if (!label || !metric) throw new Error('Missing model group or metric label');
        const box = label.getBoundingClientRect();
        if (box.top < row.top || box.bottom > row.bottom || box.left + label.scrollWidth > metric.getBoundingClientRect().left)
          throw new Error('The dataset label spills outside its group or into the score column');
      });
    },
  },
  { name: 'model-compare', path: '/models/compare?ids=m_shapes_n,m_shapes_s', viewports: VP_ALL_S, fullPage: true, setup: waitPark('#model-ap table[aria-busy="false"]') },
  {
    name: 'model-compare-history', path: '/models', viewports: ['mobile', 'small'], fullPage: true,
    setup: async (page) => {
      await clickWhen(page, 'a[aria-label="Compare models"]');
      await pickOption(page, '#compare-model-add', 'm_hard_s');
      await pickOption(page, '#compare-model-add', 'm_shapes_e5');
      await btnClick(page, 'Previous model');
      await page.getByRole('radio', { name: 'AP50', exact: true }).click();
      await until(page, '#model-ap table[aria-busy="false"]');
      await page.goBack();
      await until(page, 'a[aria-label="Compare models"]');
      await page.goForward();
      await until(page, '#model-ap table[aria-busy="false"][aria-label="Per-class AP50"]');
      for (const panel of ['model-scores', 'model-ap', 'model-details']) {
        const peer = page.locator(`#${panel} thead th:last-child a`);
        if (await peer.getAttribute('href') !== '#/models/m_hard_s')
          throw new Error(`Forward restored the wrong model in ${panel}.`);
      }
      await park(page);
    },
  },
  {
    name: 'model-compare-four', path: '/models/compare?ids=m_shapes_s,m_shapes_n,m_hard_s', viewports: VP_ALL_S, fullPage: true,
    setup: async (page, { vp }) => {
      await pickOption(page, 'select[aria-label="Add model"]', 'm_shapes_e5');
      await until(page, '#compare-model-3');
      await until(page, '#model-ap table[aria-busy="false"]');
      if (!await page.locator('#compare-model-3').evaluate((el) => document.activeElement === el))
        throw new Error('Adding a model lost focus when the evaluations finished.');
      if (vp === 'tablet') {
        // Stretch just the first label. Its native hit area and the neighbouring
        // one should have the same edges even when only one name wraps.
        const geometry = await page.locator('.models .slot').evaluateAll((slots) => {
          const label = slots[0].querySelector('.shown');
          const a = slots[0].querySelector('select'), b = slots[1].querySelector('select');
          if (!label || !a || !b) throw new Error('Missing comparison pickers');
          const original = [...label.childNodes];
          try {
            const before = a.getBoundingClientRect().height;
            label.textContent = 'A long checkpoint name that wraps across multiple lines in the comparison picker';
            const first = a.getBoundingClientRect(), next = b.getBoundingClientRect();
            return { before, first: [first.top, first.height], next: [next.top, next.height] };
          } finally { label.replaceChildren(...original); }
        });
        if (geometry.first[1] <= geometry.before + 0.5 || geometry.first.some((n, i) => Math.abs(n - geometry.next[i]) > 0.5))
          throw new Error(`Comparison pickers with a wrapped checkpoint: ${JSON.stringify(geometry)}`);
      }
      await page.getByRole('button', { name: 'Set baseline for shapes-n-best' }).click();
      await page.getByRole('radio', { name: 'AP50', exact: true }).click();
      await until(page, '#model-ap table[aria-busy="false"]');
      await park(page);
    },
  },
  { name: 'model-compare-missing', path: '/models/compare?ids=m_gone,m_mini_n,m_fast_n', viewports: VP_DM, fullPage: true, setup: waitPark('#model-ap table[aria-busy="false"]') },
  {
    name: 'model-compare-export', path: '/models', viewports: VP_DM, fullPage: false,
    setup: async (page) => {
      await clickWhen(page, 'a[aria-label="Compare models"]');
      await clickWhen(page, 'button[aria-label="Export model comparison"]:enabled');
      await until(page, '[role="menuitem"]');
      await park(page, 300);
    },
  },
  { name: 'model-compare-empty', path: '/models/compare', search: 'scenario=empty', viewports: VP_DM, setup: waitPark('main .empty') },
  { name: 'model-compare-error', path: '/models/compare', search: 'scenario=error', viewports: VP_DM, setup: waitPark('main button:has-text("Retry")') },
  mFast('model-detail', { viewports: VP_WIDE, setup: waitModel }),
  {
    name: 'model-coco-table-scrolled', path: '/models/m_coco_s', viewports: ['desktop', 'wide'], fullPage: false, keepScroll: true,
    setup: async (page) => {
      await until(page, '#cm .cell');
      await page.locator('#pr').scrollIntoViewIfNeeded();
      const classes = page.locator('#pr .scroll button.cls');
      // Confirm actual pointer reachability throughout the list, including below its sticky header.
      const scroller = page.locator('#pr .scroll');
      if (await scroller.evaluate((el) => el.scrollHeight > el.clientHeight)) {
        for (const button of [classes.first(), classes.nth(Math.floor(await classes.count() / 2)), classes.last()])
          await button.click({ trial: true, timeout: 4000 });
      }
      await park(page);
      await scroller.evaluate((el) => (el.scrollTop = el.scrollHeight));
    },
  },
  mFast('model-detail-details', { viewports: VP_TM, fullPage: true, setup: async (page, { vp }) => (vp === 'mobile' ? (await until(page, '#pr svg'), tabClick(page, 'Details')) : until(page, '#cm .cell')) }),
  { name: 'model-o2o', path: '/models/m_shapes_s', viewports: VP_ALL, fullPage: true, setup: openDetailsMobile },
  { name: 'model-f16', path: '/models/m_fast_n_f16', viewports: VP_DM, fullPage: true, setup: openDetailsMobile },
  { name: 'model-eval-train-fallback', path: '/models/m_mini_n', viewports: VP_DM, fullPage: true, setup: waitModel },
  { name: 'model-coco', path: '/models/m_coco_s', viewports: ['desktop', 'wide', 'laptop', 'tablet'], setup: wait('#cm .cell') },
  mFast('model-phone', { viewports: VP_M, fullPage: true, setup: wait('#pr svg') }),
  mFast('model-phone-classes', { viewports: VP_M, fullPage: true, setup: async (page) => (await until(page, '#pr svg'), await tabClick(page, 'Classes'), await page.locator('#per-class button.cls').first().click(), page.locator('#per-class button.disc').first().click()) }),
  mFast('model-phone-curve', { viewports: VP_M, fullPage: false, setup: async (page) => (await until(page, '#pr svg'), await tabClick(page, 'Classes'), await page.locator('#per-class button.cls').nth(2).click(), await page.locator('#per-class .to-curve').click(), await until(page, '#pr .tools .back'), page.clock.runFor(500)) }),
  mFast('model-phone-trace', { viewports: VP_M, fullPage: false, setup: (page) => pickTrace(page) }),
  mFast('model-pr-pick', {
    keepScroll: true, viewports: VP_ALL, fullPage: false,
    setup: async (page, { vp }) => {
      await until(page, '#pr svg');
      await page.locator('#pr').scrollIntoViewIfNeeded();
      const at = await page.locator('#pr path.line.context').nth(2).evaluate((p) => {
        const path = /** @type {SVGPathElement} */ (p), pt = path.getPointAtLength(path.getTotalLength() * 0.75);
        const r = /** @type {SVGSVGElement} */ (path.ownerSVGElement).getBoundingClientRect();
        return { x: r.left + pt.x, y: r.top + pt.y };
      });
      if (vp !== 'mobile') return void (await page.mouse.move(at.x, at.y));
      await page.locator('#pr svg[aria-roledescription=chart]').evaluate((svg, a) => { for (const type of ['pointerdown', 'pointerup']) svg.dispatchEvent(new PointerEvent(type, { pointerType: 'touch', clientX: a.x, clientY: a.y, bubbles: true })); }, at);
      await page.clock.runFor(100);
    },
  }),
  mFast('model-trace-wide', { keepScroll: true, viewports: ['desktop', 'laptop', 'tablet'], fullPage: false, setup: async (page) => (await pickTrace(page, '#pr button.trace'), page.locator('#pr').scrollIntoViewIfNeeded()) }),
  mFast('model-phone-confusion', { viewports: VP_M, fullPage: true, setup: async (page) => (await until(page, '#pr svg'), await tabClick(page, 'Confusion'), until(page, '#cm .rk')) }),
  mFast('model-phone-matrix', { viewports: VP_M, fullPage: true, setup: openMatrix }),
  { name: 'model-coco-phone', path: '/models/m_coco_s', viewports: VP_M, fullPage: true, setup: openMatrix },
  { name: 'model-export', path: '/models/m_shapes_s', fullPage: false, viewports: VP_ALL, setup: (page, { vp }) => openExport(page, vp) },
  { name: 'model-export-done', path: '/models/m_shapes_s', fullPage: false, viewports: VP_ALL, setup: async (page, { vp }) => (await openExport(page, vp), await page.locator('dialog[open] footer button:has-text("Export")').click(), until(page, 'dialog[open] .done')) },
  { name: 'model-export-onnx-options', path: '/models/m_shapes_s', fullPage: false, viewports: VP_DM, setup: async (page, { vp }) => (await openExport(page, vp, true), await page.locator('dialog[open] .switches label').first().click(), park(page)) },
  mFast('model-export-onnx', { fullPage: false, viewports: VP_ALL, setup: async (page, { vp }) => (await openExport(page, vp, true), await page.locator('dialog[open] footer button:has-text("Export")').click(), until(page, 'dialog[open] .done')) }),
  mFast('model-metric-help', { fullPage: false, viewports: VP_ALL, setup: async (page, { vp }) => (await until(page, '#pr svg'), vp === 'mobile' && (await page.locator('button.meta-line').click(), await page.locator('.kpi-line').click()), await btnClick(page, 'What these metrics mean'), page.clock.runFor(1500)) }),
  mFast('model-classes-selected', { fullPage: true, viewports: ['desktop', 'laptop'], setup: async (page) => (await until(page, '#cm .cell'), await page.locator('#pr button.cls').nth(1).click(), await page.locator('#pr button.cls').nth(4).click(), park(page)) }),
  { name: 'models-engine-how', path: '/models', fullPage: true, viewports: VP_ALL_S, setup: async (page) => (await clickWhen(page, 'details.bench > summary'), await until(page, '#engine-speed'), page.locator('#engine-speed summary', { hasText: 'How this was measured' }).click()) },
  { name: 'models-train-split', path: '/models', search: 'scenario=train-split', viewports: VP_DM },
  { name: 'models-bench', path: '/models', viewports: VP_DM, setup: clickPark('details.bench > summary') },
  { name: 'models-published', path: '/models', viewports: VP_DLM },
  { name: 'model-published', path: '/models/folo-n', fullPage: true, viewports: VP_ALL },
  { name: 'bench-nav-models', path: '/models', viewports: VP_M, setup: wait('nav.sections a') },
];

const tiles = async (/** @type {Page} */ page, /** @type {{ vp: string }} */ { vp }) => {
  await until(page, '.agent');
  if (vp !== 'mobile' && (await page.locator('.cell').count())) await page.locator('.cell img.loaded').nth(3).waitFor();
  await park(page);
};
const fillNewJob = async (/** @type {Page} */ page, /** @type {string} */ classes) =>
  (await until(page, 'dialog[open] input[id$="-name"]'), await page.locator('dialog[open] input[id$="-name"]').fill('street-scenes'), await page.locator('dialog[open] input[id$="-classes"]').fill(classes), page.keyboard.press('Enter'));

/** @type {Scene[]} */
export const labelScenes = [
  { name: 'label-jobs', path: '/datasets/label', viewports: VP_ALL },
  { name: 'label-new-dialog', path: '/datasets/label?new=1', fullPage: false, viewports: VP_DM, setup: async (page) => (await fillNewJob(page, 'car, person, bicycle'), park(page)) },
  { name: 'label-job-fresh', path: '/datasets/label?new=1', viewports: VP_DTM, setup: async (page) => (await fillNewJob(page, 'car, person'), await page.locator('dialog[open] button[type="submit"]').click(), await until(page, '.zone'), park(page, 500)) },
  .../** @type {[string, string, readonly import('../scenes.mjs').Viewport[]][]} */ ([
    ['label-job-pending', '/datasets/label/lb_7c21', VP_ALL], ['label-job-running', '/datasets/label/lb_3f9a?show=pending', VP_ALL],
    ['label-job-class', '/datasets/label/lb_51d0?show=review&class=1', [...VP_ALL, 'small']],
    ['label-job-review', '/datasets/label/lb_51d0', VP_ALL], ['label-job-failed', '/datasets/label/lb_9e44', VP_DTM],
  ]).map(([name, path, viewports]) => /** @type {Scene} */ ({ name, path, fullPage: false, viewports, setup: tiles })),
  { name: 'label-editor', path: '/datasets/label/lb_51d0?image=5', fullPage: false, viewports: VP_ALL, setup: async (page) => (await until(page, 'dialog[open] .boxes button'), await page.clock.runFor(800), await page.locator('dialog[open] .boxes button').first().click(), park(page)) },
  {
    name: 'label-review-advance', path: '/datasets/label/lb_51d0?show=review&image=23', viewports: ['small'],
    setup: async (page) => {
      const sheet = page.locator('dialog.label-editor .body');
      await until(page, 'dialog .canvas img.loaded');
      await sheet.evaluate((el) => { el.scrollTop = el.scrollHeight; });
      const approve = page.getByRole('button', { name: 'Looks right' });
      if (await page.evaluate(() => navigator.maxTouchPoints)) await approve.tap();
      else await approve.click();
      await until(page, 'dialog .canvas img.loaded[alt="line-0624.jpg"]');
      await approve.waitFor();
      const visible = await sheet.evaluate((el) => {
        const port = el.getBoundingClientRect(), canvas = el.querySelector('.canvas-box')?.getBoundingClientRect();
        return canvas && Math.min(canvas.bottom, port.bottom) - Math.max(canvas.top, port.top) >= canvas.height - 1;
      });
      if (!visible) throw new Error('The next image can be approved with its canvas clipped.');
    },
  },
  { name: 'label-dataset-dialog', path: '/datasets/label/lb_51d0', fullPage: false, viewports: VP_DM, setup: async (page) => { await until(page, '.agent'); const h = page.locator('header').getByRole('button', { name: 'Create dataset' }); if (await h.isVisible()) await h.click(); await until(page, 'dialog[open] input[id$="-name"]'); await park(page); } },
  { name: 'label-video', path: '/datasets/label/video', viewports: [...VP_DM, 'small'] },
  { name: 'label-video-demo-loaded', path: '/datasets/label/video', viewports: VP_DM, setup: async (page) => (await clickWhen(page, 'button[data-load-demo="three-clip"]'), await until(page, '[data-clip-row="court-demo-train.mp4"]'), park(page)) },
  {
    name: 'label-video-queue', path: '/datasets/label/video', viewports: [...VP_DM, 'small'],
    setup: async (page) => {
      await clickWhen(page, 'button[data-load-demo="three-clip"]');
      await until(page, '[data-clip-row="court-demo-train.mp4"]');
      await page.locator('input[id$="-budget"]').fill('6');
      await page.locator('input[id$="-max-samples"]').fill('12');
      await clickWhen(page, 'button[data-start-scan]');
      await until(page, '[data-step-panel="queue"] [data-hard-section] [data-frame-card]', 15000);
      await park(page);
    },
  },
  {
    name: 'label-video-uploaded', path: '/datasets/label/video', viewports: ['small'],
    setup: async (page) => {
      await clickWhen(page, 'button[data-load-demo="three-clip"]');
      await until(page, '[data-clip-row="court-demo-train.mp4"]');
      await page.locator('input[id$="-budget"]').fill('4');
      await page.locator('input[id$="-max-samples"]').fill('12');
      await clickWhen(page, 'button[data-start-scan]');
      await until(page, '[data-step-panel="queue"] [data-hard-section] [data-frame-card]', 15000);
      await clickWhen(page, 'button[data-upload-labeling]:enabled');
      await until(page, '[data-upload-success]', 15000);
      await park(page);
    },
  },
  {
    name: 'label-video-finetune', path: '/datasets/label/video?job=lb_51d0', viewports: [...VP_DM, 'small'],
    setup: async (page) => (await until(page, '[data-split-preview]'), park(page)),
  },
  {
    name: 'label-video-eval', path: '/datasets/label/video', viewports: [...VP_DM, 'small'],
    setup: async (page) => {
      await until(page, '#video-step-eval');
      await tabClick(page, '4. Before / after eval');
      await clickWhen(page, 'button[data-run-eval]:enabled');
      await until(page, '[data-eval-report]', 10000);
      await park(page);
    },
  },
  { name: 'label-unavailable', path: '/datasets/label', search: 'scenario=no-labeling', viewports: VP_DM },
];

const askAgent = async (/** @type {Page} */ page, /** @type {string} */ waitBtn, clickFinal = false) => {
  await clickWhen(page, 'button:has-text("Design with an agent")');
  await clickWhen(page, 'dialog[open] button:has-text("Ask Claude Code")');
  await until(page, `dialog[open] button:has-text("${waitBtn}")`, 12000);
  if (clickFinal) await page.locator(`dialog[open] button:has-text("${waitBtn}")`).click();
  await park(page, clickFinal ? 400 : 0);
};
const openNewLoop = async (/** @type {Page} */ page, /** @type {string | null} */ teacher = null) => (await clickWhen(page, 'button:has-text("New loop")'), teacher ? pickOption(page, 'dialog[open] select[id$="-teacher"]', teacher) : undefined);
const waitChart = wait('.top svg[aria-roledescription=chart]'), waitPairChart = wait('.pair svg[aria-roledescription=chart]');
const waitBoard = (/** @type {Page} */ page, /** @type {{ vp: string }} */ { vp }) => until(page, vp === 'mobile' ? 'ul.rows li a' : 'table.board tbody tr');

/** @type {Scene[]} */
export const benchScenes = [
  { name: 'bench-list', path: '/benchmarks', viewports: VP_ALL, setup: (page, { vp }) => until(page, vp === 'mobile' ? '.rows li a' : 'table.benches tbody tr[data-row]') },
  { name: 'bench-new-dialog', path: '/benchmarks?new=1', fullPage: false, viewports: VP_DM, setup: async (page) => (await until(page, 'dialog[open] input[id$="-name"]'), await page.locator('dialog[open] input[id$="-name"]').fill('Warehouse bins'), await page.locator('dialog[open] textarea').fill('A camera over the parts bins at the end of the line: fluorescent light, parts in piles that hide each other.'), park(page, 500)) },
  { name: 'bench-board', path: '/benchmarks/bn_3c90', viewports: VP_ALL, setup: waitBoard },
  { name: 'bench-board-compare', path: '/benchmarks/bn_3c90', fullPage: false, viewports: VP_D, setup: async (page) => { await until(page, 'table.board tbody tr .check input'); const b = page.locator('table.board tbody tr .check input'); await b.nth(1).check({ force: true }); await b.nth(2).check({ force: true }); await park(page); } },
  { name: 'bench-board-empty', path: '/benchmarks/bn_9f03', viewports: VP_DM },
  { name: 'bench-add-model', path: '/benchmarks/bn_3c90?add=model', fullPage: false, viewports: VP_DM, setup: async (page) => (await pickOption(page, 'dialog[open] select[id$="-model"]', 'm_mini_n'), park(page, 300)) },
  { name: 'bench-add-agent', path: '/benchmarks/bn_3c90?add=agent', fullPage: false, viewports: VP_DM, setup: waitPark('dialog[open] [role=radiogroup][aria-label="Effort"]') },
  { name: 'bench-add-external', path: '/benchmarks/bn_3c90?add=external', fullPage: false, viewports: VP_DM, setup: clickPark('dialog[open] details.how > summary') },
  { name: 'bench-conditions', path: '/benchmarks/bn_9f03?tab=conditions', viewports: VP_ALL, setup: waitPark('.stage img', 800) },
  { name: 'bench-preview-distance', path: '/benchmarks/bn_3c90?tab=conditions', fullPage: false, viewports: VP_D, setup: async (page) => (await until(page, 'select[id$="-cond"]'), await page.selectOption('select[id$="-cond"]', 'distance'), await page.locator('[role=radiogroup][aria-label="Severity"] [role=radio]').nth(4).click(), await until(page, '.stage img'), park(page, 1200)) },
  { name: 'bench-conditions-frozen', path: '/benchmarks/bn_7a41?tab=conditions', viewports: VP_DM, setup: wait('.stage img') },
  { name: 'bench-design', path: '/benchmarks/bn_9f03?tab=conditions', fullPage: false, viewports: VP_DM, setup: (page) => askAgent(page, 'Use this plan') },
  { name: 'bench-design-used', path: '/benchmarks/bn_9f03?tab=conditions', fullPage: false, viewports: VP_D, setup: (page) => askAgent(page, 'Use this plan', true) },
  { name: 'bench-design-failed', path: '/benchmarks/bn_9f03?tab=conditions', search: 'scenario=bench-agent-fails', fullPage: false, viewports: VP_D, setup: (page) => askAgent(page, 'Try again') },
  { name: 'bench-loops', path: '/benchmarks/bn_5e12?tab=loops', viewports: VP_DM, setup: (page, { vp }) => until(page, vp === 'mobile' ? 'ul.rows a.m-row' : 'table.loops tbody tr') },
  { name: 'bench-loop-new', path: '/benchmarks/bn_3c90?tab=loops', fullPage: false, viewports: VP_DTM, setup: async (page) => (await openNewLoop(page), await until(page, 'dialog[open] .s-text'), await page.locator('dialog[open] [role=radiogroup][aria-label="Generations"] [role=radio]').nth(2).click(), park(page, 600)) },
  { name: 'bench-loop-improved', path: '/benchmarks/bn_5e12/loops/bl_07d1', viewports: VP_ALL, setup: waitChart },
  { name: 'bench-loop-held', path: '/benchmarks/bn_5e12/loops/bl_5h02', viewports: VP_DM, setup: waitChart },
  { name: 'bench-loop-running', path: '/benchmarks/bn_3c90/loops/bl_f3a0', viewports: VP_DM, setup: wait('.steps li') },
  { name: 'bench-loop-mobile-full', path: '/benchmarks/bn_5e12/loops/bl_07d1', fullPage: true, viewports: VP_M, setup: waitChart },
  { name: 'bench-loop-gen0', path: '/benchmarks/bn_3c90/loops/bl_g0a1', search: 'scenario=bench-loop-gen0', viewports: VP_DTM, setup: wait('.steps li') },
  { name: 'bench-loop-starved', path: '/benchmarks/bn_5e12/loops/bl_9e40', viewports: VP_DM, setup: wait('table.gens tbody tr') },
  { name: 'bench-loop-new-weak', path: '/benchmarks/bn_5e12?tab=loops', fullPage: false, viewports: VP_DTM, setup: async (page) => (await openNewLoop(page, 'm_shapes_e5'), scrollTo(page, 'dialog[open] .fc.warn', 'center', 300)) },
  .../** @type {[string, string][]} */ ([['stops', '0.9'], ['lower', '0.30']]).map(([which, value]) => /** @type {Scene} */ ({
    name: `bench-loop-new-${which}`, path: '/benchmarks/bn_5e12?tab=loops', fullPage: false, viewports: which === 'stops' ? VP_DM : VP_D,
    setup: async (page) => (await openNewLoop(page, 'm_shapes_e5'), await until(page, 'dialog[open] input[id$="-conf"]'), await page.locator('dialog[open] input[id$="-conf"]').fill(value), await page.clock.runFor(300), scrollTo(page, 'dialog[open] .fc', 'center')),
  })),
  { name: 'bench-entry-error-explorer', path: '/benchmarks/bn_3c90/entries/be_f101', fullPage: false, keepScroll: true, viewports: VP_DM, setup: async (page) => (await scrollTo(page, '#images .tile img', 'start'), await page.evaluate(() => document.getElementById('images')?.scrollIntoView({ block: 'start' })), await page.locator('[role="radiogroup"][aria-label="Filter images by error"] [role="radio"]').nth(1).click(), park(page, 500)) },
  { name: 'bench-entry-mixed', path: '/benchmarks/bn_7a41/entries/be_p201', fullPage: false, keepScroll: true, viewports: VP_ALL, setup: async (page) => (await until(page, '#images .tile img'), await page.evaluate(() => document.getElementById('images')?.scrollIntoView({ block: 'start' })), park(page, 800)) },
  .../** @type {[string, number, number][]} */ ([['portrait', 0, 0.9], ['wide', 2.5, 99]]).map(([which, lo, hi]) => /** @type {Scene} */ ({
    name: `bench-entry-viewer-${which}`, path: '/benchmarks/bn_7a41/entries/be_p201', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, '#images .tile img');
      await page.clock.runFor(800);
      let k = -1;
      for (let i = 0; i < 60 && k < 0; i++) {
        await imagesDecoded(page);
        k = await page.evaluate(([a, b]) => [...document.querySelectorAll('#images .tile img')].findIndex((im) => im instanceof HTMLImageElement && im.naturalHeight > 0 && im.naturalWidth / im.naturalHeight > a && im.naturalWidth / im.naturalHeight < b), [lo, hi]);
        if (k < 0) (await page.clock.runFor(250), await page.waitForTimeout(100));
      }
      if (k < 0) throw new Error(`no ${which} photo in the first page`);
      await page.locator('#images .tile').nth(k).click();
      await untilDrawn(page, 'dialog[open] .v-img img');
      await park(page, 600);
    },
  })),
  {
    name: 'bench-preview-mixed', path: '/benchmarks/bn_7a41?tab=conditions', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, 'select[id$="-cond"]');
      await page.selectOption('select[id$="-cond"]', 'distance');
      await page.locator('.stage').scrollIntoViewIfNeeded();
      await page.locator('[role=radiogroup][aria-label="Severity"] [role=radio]').nth(3).click({ force: true });
      await untilDrawn(page, '.stage img');
      for (let i = 0; i < 24; i++) {
        await page.clock.runFor(400);
        await imagesDecoded(page);
        if (await page.evaluate(() => [...document.querySelectorAll('.stage img')].some((im) => im instanceof HTMLImageElement && im.naturalHeight > im.naturalWidth))) break;
        await page.locator('button[aria-label="Next image"]').click({ force: true });
        await untilDrawn(page, '.stage img');
      }
      await page.clock.runFor(800);
      await scrollTo(page, '.stage', 'center');
    },
  },
  {
    name: 'bench-add-external-sending', path: '/benchmarks/bn_9f03?add=external', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, 'dialog[open] .file button');
      const passes = [[null, null], ...['low_light', 'overexposure', 'low_contrast', 'defocus', 'motion_blur', 'sensor_noise', 'haze', 'color_cast', 'jpeg', 'low_resolution', 'distance', 'occlusion'].flatMap((c) => [1, 3, 5].map((s) => [c, s]))];
      const box = { class: 0, score: 0.62, x1: 120.5, y1: 88.25, x2: 210.75, y2: 160.5 };
      const records = passes.flatMap(([c, s]) => Array.from({ length: 200 }, (_, i) => ({ image: String(i + 1), ...(c ? { condition: c, severity: s } : {}), boxes: Array.from({ length: 12 }, () => box) })));
      await page.locator('dialog[open] input[type="file"]').setInputFiles({ name: 'rtdetr-l-predictions.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ predictions: records })) });
      await until(page, 'dialog[open] .f-state.ok', 20000);
      await page.locator('dialog[open] button[type="submit"]').click();
      await until(page, 'dialog[open] .f-send');
      for (let i = 0; i < 12; i++) await page.clock.runFor(300);
      await park(page);
    },
  },
  .../** @type {[string, string, string][]} */ ([
    ['bench-entry-calibration-mixed', '/benchmarks/bn_7a41/entries/be_p201', '#calibration'],
    ['bench-entry-calibration-nocal', '/benchmarks/bn_7a41/entries/be_p205', '#score'],
    ['bench-entry-selflabel-none', '/benchmarks/bn_5e12/entries/be_5a30', '#self-labeling'],
  ]).map(([name, path, anchor]) => /** @type {Scene} */ ({ name, path, fullPage: false, keepScroll: true, viewports: VP_DM, setup: (page) => scrollTo(page, anchor, 'start', 600) })),
  { name: 'bench-board-pond', path: '/benchmarks/bn_7a41', viewports: VP_DM, setup: waitBoard },
  { name: 'bench-entry-stale', path: '/benchmarks/bn_3c90/entries/be_f100', fullPage: false, viewports: VP_DM, setup: wait('#score') },
  { name: 'bench-compare-stale', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f100', fullPage: false, viewports: VP_DM, setup: wait('.chips .chip') },
  { name: 'bench-conditions-failed-only', path: '/benchmarks/bn_9f03?tab=conditions', search: 'scenario=bench-failed-only', viewports: VP_DM, setup: wait('.stage img') },
  { name: 'bench-entry-loop', path: '/benchmarks/bn_3c90/entries/be_f103', fullPage: false, viewports: VP_DM, setup: async (page) => (await clickWhen(page, 'button:has-text("Test it: start a loop")'), await until(page, 'dialog[open] .s-text'), park(page, 600)) },
  { name: 'bench-compare', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f103', viewports: VP_DLM, setup: waitPairChart },
  { name: 'bench-compare-4', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106', viewports: VP_DTM, setup: waitPairChart },
  { name: 'bench-compare-4-full', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106', fullPage: true, viewports: VP_M, setup: waitPairChart },
  { name: 'bench-compare-one', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_gone', viewports: VP_DM },
  { name: 'bench-board-pick', path: '/benchmarks/bn_3c90', viewports: VP_M, setup: async (page) => { await clickWhen(page, 'button:has-text("Select")'); const b = page.locator('ul.rows .m-check input'); await b.nth(0).check(); await b.nth(2).check(); await park(page); } },
  { name: 'bench-unavailable', path: '/benchmarks', search: 'scenario=no-bench', viewports: VP_DM },
];
