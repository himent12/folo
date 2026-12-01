// Models: inventory, published weights, engine benchmarks, model detail (PR curves, confusion matrix, trace, Export).
import { clickWhen, park, until, VP_ALL, VP_DLM, VP_DM, VP_TM, VP_WIDE } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

const waitModel = (/** @type {import('playwright-core').Page} */ page, /** @type {{ vp: string }} */ { vp }) => until(page, vp === 'mobile' ? '#pr svg' : '#cm .cell');

async function openDetailsMobile(/** @type {import('playwright-core').Page} */ page, /** @type {{ vp: string }} */ { vp }) {
  await until(page, '#pr svg');
  if (vp === 'mobile') await page.getByRole('tab', { name: 'Details', exact: true }).click();
}

async function openMatrix(/** @type {import('playwright-core').Page} */ page) {
  await until(page, '#pr svg');
  await page.getByRole('tab', { name: 'Confusion', exact: true }).click();
  await page.getByRole('button', { name: 'Explore the matrix' }).click();
  await until(page, '#cm .cell');
}

async function openExport(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ vp) {
  if (vp === 'mobile') {
    await clickWhen(page, 'button[aria-label="More model actions"]');
    await page.getByRole('menuitem', { name: 'Export' }).click();
  } else {
    await clickWhen(page, 'button:has-text("Export")');
  }
  await until(page, 'dialog[open] fieldset');
}

/** @type {Scene[]} */
export const modelScenes = [
  { name: 'models', path: '/models', viewports: VP_ALL },
  { name: 'model-detail', path: '/models/m_fast_n', viewports: VP_WIDE, setup: waitModel },
  {
    name: 'model-coco-table-scrolled', path: '/models/m_coco_s', viewports: ['desktop', 'wide'], fullPage: false, keepScroll: true,
    setup: async (page) => {
      await until(page, '#cm .cell');
      await page.locator('#pr').scrollIntoViewIfNeeded();
      await page.locator('#pr .scroll').evaluate((el) => (el.scrollTop = el.scrollHeight));
      await park(page);
    },
  },
  {
    name: 'model-detail-details', path: '/models/m_fast_n', viewports: VP_TM, fullPage: true,
    setup: async (page, { vp }) => {
      if (vp === 'mobile') {
        await until(page, '#pr svg');
        await page.getByRole('tab', { name: 'Details', exact: true }).click();
      } else await until(page, '#cm .cell');
    },
  },
  { name: 'model-o2o', path: '/models/m_shapes_s', viewports: VP_ALL, fullPage: true, setup: openDetailsMobile },
  { name: 'model-f16', path: '/models/m_fast_n_f16', viewports: VP_DM, fullPage: true, setup: openDetailsMobile },
  { name: 'model-eval-train-fallback', path: '/models/m_mini_n', viewports: VP_DM, fullPage: true, setup: waitModel },
  { name: 'model-coco', path: '/models/m_coco_s', viewports: ['desktop', 'wide', 'laptop', 'tablet'], setup: (page) => until(page, '#cm .cell') },
  { name: 'model-phone', path: '/models/m_fast_n', viewports: ['mobile'], fullPage: true, setup: (page) => until(page, '#pr svg') },
  {
    name: 'model-phone-classes', path: '/models/m_fast_n', viewports: ['mobile'], fullPage: true,
    setup: async (page) => {
      await until(page, '#pr svg');
      await page.getByRole('tab', { name: 'Classes', exact: true }).click();
      await page.locator('#per-class button.cls').first().click();
      await page.locator('#per-class button.disc').first().click();
    },
  },
  {
    name: 'model-phone-curve', path: '/models/m_fast_n', viewports: ['mobile'], fullPage: false,
    setup: async (page) => {
      await until(page, '#pr svg');
      await page.getByRole('tab', { name: 'Classes', exact: true }).click();
      await page.locator('#per-class button.cls').nth(2).click();
      await page.locator('#per-class .to-curve').click();
      await until(page, '#pr .tools .back');
      await page.clock.runFor(500);
    },
  },
  {
    name: 'model-phone-trace', path: '/models/m_fast_n', viewports: ['mobile'], fullPage: false,
    setup: async (page) => {
      await until(page, '#pr svg');
      await page.locator('#pr .trace').click();
      await page.locator('#pr .t-chip').nth(1).click();
      await page.locator('#pr .t-chip').nth(3).click();
      await park(page);
    },
  },
  {
    name: 'model-pr-pick', path: '/models/m_fast_n', keepScroll: true, viewports: VP_ALL, fullPage: false,
    setup: async (page, { vp }) => {
      await until(page, '#pr svg');
      await page.locator('#pr').scrollIntoViewIfNeeded();
      const at = await page.locator('#pr path.line.context').nth(2).evaluate((p) => {
        const path = /** @type {SVGPathElement} */ (p);
        const pt = path.getPointAtLength(path.getTotalLength() * 0.75);
        const r = /** @type {SVGSVGElement} */ (path.ownerSVGElement).getBoundingClientRect();
        return { x: r.left + pt.x, y: r.top + pt.y };
      });
      if (vp !== 'mobile') return void (await page.mouse.move(at.x, at.y));
      await page.locator('#pr svg[aria-roledescription=chart]').evaluate((svg, a) => {
        for (const type of ['pointerdown', 'pointerup']) svg.dispatchEvent(new PointerEvent(type, { pointerType: 'touch', clientX: a.x, clientY: a.y, bubbles: true }));
      }, at);
      await page.clock.runFor(100);
    },
  },
  {
    name: 'model-trace-wide', path: '/models/m_fast_n', keepScroll: true, viewports: ['desktop', 'laptop', 'tablet'], fullPage: false,
    setup: async (page) => {
      await until(page, '#pr svg');
      await page.locator('#pr button.trace').click();
      await page.locator('#pr .t-chip').nth(1).click();
      await page.locator('#pr .t-chip').nth(3).click();
      await park(page);
      await page.locator('#pr').scrollIntoViewIfNeeded();
    },
  },
  {
    name: 'model-phone-confusion', path: '/models/m_fast_n', viewports: ['mobile'], fullPage: true,
    setup: async (page) => {
      await until(page, '#pr svg');
      await page.getByRole('tab', { name: 'Confusion', exact: true }).click();
      await until(page, '#cm .rk');
    },
  },
  { name: 'model-phone-matrix', path: '/models/m_fast_n', viewports: ['mobile'], fullPage: true, setup: openMatrix },
  { name: 'model-coco-phone', path: '/models/m_coco_s', viewports: ['mobile'], fullPage: true, setup: openMatrix },
  { name: 'model-export', path: '/models/m_shapes_s', fullPage: false, viewports: VP_ALL, setup: (page, { vp }) => openExport(page, vp) },
  {
    name: 'model-export-done', path: '/models/m_shapes_s', fullPage: false, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      await openExport(page, vp);
      await page.locator('dialog[open] footer button:has-text("Export")').click();
      await until(page, 'dialog[open] .done');
    },
  },
  {
    name: 'model-export-onnx-options', path: '/models/m_shapes_s', fullPage: false, viewports: VP_DM,
    setup: async (page, { vp }) => {
      await openExport(page, vp);
      await page.locator('dialog[open] label:has-text("ONNX")').first().click();
      await until(page, 'dialog[open] .switches');
      await page.locator('dialog[open] .switches label').first().click();
      await park(page);
    },
  },
  {
    name: 'model-export-onnx', path: '/models/m_fast_n', fullPage: false, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      await openExport(page, vp);
      await page.locator('dialog[open] label:has-text("ONNX")').first().click();
      await until(page, 'dialog[open] .switches');
      await page.locator('dialog[open] footer button:has-text("Export")').click();
      await until(page, 'dialog[open] .done');
    },
  },
  {
    name: 'model-metric-help', path: '/models/m_fast_n', fullPage: false, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      await until(page, '#pr svg');
      if (vp === 'mobile') {
        await page.locator('button.meta-line').click();
        await page.locator('.kpi-line').click();
      }
      await page.getByRole('button', { name: 'What these metrics mean' }).click();
      await page.clock.runFor(1500);
    },
  },
  {
    name: 'model-classes-selected', path: '/models/m_fast_n', fullPage: true, viewports: ['desktop', 'laptop'],
    setup: async (page) => {
      await until(page, '#cm .cell');
      await page.locator('#pr button.cls').nth(1).click();
      await page.locator('#pr button.cls').nth(4).click();
      await park(page);
    },
  },
  {
    name: 'models-engine-how', path: '/models', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await clickWhen(page, 'details.bench > summary');
      await until(page, '#engine-speed');
      await page.locator('#engine-speed summary', { hasText: 'How this was measured' }).click();
    },
  },
  { name: 'models-train-split', path: '/models', search: 'scenario=train-split', viewports: VP_DM },
  {
    name: 'models-bench', path: '/models', viewports: VP_DM,
    setup: async (page) => (await clickWhen(page, 'details.bench > summary'), park(page)),
  },
  { name: 'models-published', path: '/models', viewports: VP_DLM },
  { name: 'model-published', path: '/models/folo-n-coco', fullPage: true, viewports: VP_ALL },
  { name: 'bench-nav-models', path: '/models', viewports: ['mobile'], setup: (page) => until(page, 'nav.sections a') },
];
