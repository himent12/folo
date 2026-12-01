// Datasets: list (class balance, Add dataset, errors, filtering) and dataset page (stats, health, histogram, images, inspector).
import { clickWhen, park, tabTo, until, VP_ALL, VP_DLM, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

async function openAdd(/** @type {import('playwright-core').Page} */ page) {
  await page.getByRole('button', { name: 'Add dataset' }).first().click();
  await page.locator('dialog[open]').waitFor();
}

async function openInspector(/** @type {import('playwright-core').Page} */ page) {
  await page.locator('.cell img.loaded').first().waitFor();
  await page.locator('.cell').nth(1).click();
  await page.locator('dialog[open] .stage img.loaded').waitFor();
}

async function gridLoaded(/** @type {import('playwright-core').Page} */ page, ms = 400) {
  await page.locator('.cell img.loaded').nth(6).waitFor();
  await page.waitForTimeout(ms);
}

/** @type {Scene[]} */
export const datasetScenes = [
  { name: 'datasets', path: '/datasets', viewports: VP_DLM },
  {
    name: 'datasets-class-balance', path: '/datasets', viewports: VP_DM, fullPage: false,
    setup: async (page) => {
      const strip = page.locator('.cs-btn:visible').first();
      await strip.waitFor();
      await strip.click();
      await park(page);
    },
  },
  { name: 'datasets-add', path: '/datasets', fullPage: false, setup: openAdd },
  {
    name: 'datasets-add-focus', path: '/datasets', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await openAdd(page);
      await page.getByRole('tab', { name: 'Generate sample set' }).click();
      await tabTo(page, 'dialog[open] .chips input');
    },
  },
  { name: 'dataset-stats', path: '/datasets/ds_shapes_hard?tab=stats', viewports: VP_ALL },
  {
    name: 'dataset-stats-box-size', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: true, viewports: VP_DM,
    setup: async (page) => {
      await clickWhen(page, 'button[aria-label="How box size is measured"]');
      await park(page);
      await page.clock.runFor(300);
    },
  },
  {
    name: 'dataset-health-open', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: false, viewports: VP_ALL,
    setup: async (page) => {
      await until(page, '#ds-health summary');
      for (const s of await page.locator('#ds-health summary').all()) await s.click();
      await park(page);
    },
  },
  {
    name: 'dataset-issues', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await clickWhen(page, '#ds-health summary');
      await page.getByRole('button', { name: 'Show the warnings' }).click();
      await until(page, '#ds-health .evidence .fix');
      await page.clock.runFor(500);
    },
  },
  {
    name: 'dataset-histogram', path: '/datasets/ds_shapes_hard?tab=stats', fullPage: true, viewports: VP_DLM,
    setup: async (page, { vp }) => {
      await until(page, '#ds-size svg');
      await page.locator('#ds-size svg[aria-roledescription=chart]').evaluate((el, touch) => {
        const r = el.getBoundingClientRect();
        const p = { clientX: r.left + r.width * 0.4, clientY: r.top + r.height * 0.6, bubbles: true };
        for (const type of touch ? ['pointerdown', 'pointerup'] : ['pointermove'])
          el.dispatchEvent(new PointerEvent(type, { ...p, pointerType: touch ? 'touch' : 'mouse' }));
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
      for (let t = 0; t < 2500; t += 250) {
        if (await page.locator('.cell img.loaded').nth(17).isVisible().catch(() => false)) break;
        await page.clock.runFor(250);
        await page.waitForTimeout(600);
      }
    },
  },
  { name: 'dataset-images', path: '/datasets/ds_fasteners?class=2', fullPage: false, setup: (page) => gridLoaded(page) },
  {
    name: 'dataset-images-unavailable', path: '/datasets/ds_fasteners', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await page.locator('.cell img.loaded').nth(6).waitFor();
      await page.locator('.cell img').evaluateAll((imgs) => [1, 4].forEach((i) => imgs[i]?.dispatchEvent(new Event('error'))));
      await until(page, '.cell .failed');
      await page.waitForTimeout(200);
    },
  },
  {
    name: 'dataset-images-pastel', path: '/datasets/ds_shapes_hard', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await page.evaluate(() => localStorage.setItem('folo.datasets.density', 's'));
      await page.reload({ waitUntil: 'networkidle' });
      await page.clock.runFor(2000);
      await gridLoaded(page);
    },
  },
  { name: 'dataset-plain', path: '/datasets/ds_fasteners', fullPage: false, setup: (page) => gridLoaded(page) },
  {
    name: 'dataset-display', path: '/datasets/ds_fasteners?class=2', fullPage: false, viewports: ['mobile'],
    setup: async (page) => {
      await page.locator('.cell img.loaded').first().waitFor();
      await page.getByRole('button', { name: 'Display options' }).click();
      await page.waitForTimeout(200);
    },
  },
  {
    name: 'dataset-inspector', path: '/datasets/ds_fasteners', viewports: VP_ALL, fullPage: false,
    setup: async (page) => (await openInspector(page), await park(page), page.waitForTimeout(200)),
  },
  {
    name: 'dataset-inspector-tooltip', path: '/datasets/ds_fasteners', viewports: VP_DM, fullPage: false,
    setup: async (page) => {
      await openInspector(page);
      await page.locator('dialog[open] button[aria-label="Zoom in"]:visible').first().hover();
      await page.clock.runFor(600);
    },
  },
  {
    name: 'dataset-inspector-selected', path: '/datasets/ds_fasteners', viewports: VP_ALL, fullPage: false,
    setup: async (page) => {
      await openInspector(page);
      await page.locator('dialog[open] .labels button').nth(0).click();
      await park(page);
      await page.waitForTimeout(300);
    },
  },
  {
    name: 'datasets-add-invalid', path: '/datasets', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await openAdd(page);
      await page.locator('dialog[open] input[placeholder="e.g. D:/data/my-dataset"]').fill('D:/data/my dataset');
      await page.locator('dialog[open] input[id$="-name"]').fill('my dataset!');
      await page.locator('dialog[open] button[type="submit"]').click();
      await page.locator('dialog[open] input[aria-invalid="true"]').first().focus();
    },
  },
  {
    name: 'datasets-nomatch', path: '/datasets', themes: ['light'], viewports: ['desktop'],
    setup: async (page) => {
      await until(page, 'input[aria-label="Filter datasets"]');
      await page.fill('input[aria-label="Filter datasets"]', 'zebra');
    },
  },
  {
    name: 'dataset-images-loading', path: '/datasets/ds_fasteners', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await page.locator('.cell img.loaded').first().waitFor();
      await page.evaluate(() => {
        Object.defineProperty(HTMLImageElement.prototype, 'src', { set() {}, get: () => '', configurable: true });
        const set = Element.prototype.setAttribute;
        Element.prototype.setAttribute = function (name, value) {
          if (!(this instanceof HTMLImageElement && name === 'src')) set.call(this, name, value);
        };
      });
      await page.goto(page.url().replace('ds_fasteners', 'ds_shapes_hard'));
      await until(page, '.dsimg[aria-busy="true"] .cover');
    },
  },
];
