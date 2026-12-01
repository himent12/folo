// Playground: empty, results, A/B compare, missing WebGPU/WASM, mobile/tablet settings, webcam fallback, and picker.
import { clickWhen, enableTouch, park, until, VP_ALL, VP_DLM, VP_DM, VP_WIDE } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

async function playgroundResult(/** @type {import('playwright-core').Page} */ page) {
  await clickWhen(page, 'button.sample');
  await park(page);
  await until(page, '#pg-panel tbody tr');
  await page.clock.runFor(500);
}

/** @type {Scene[]} */
export const playgroundScenes = [
  {
    name: 'playground-empty', path: '/playground', viewports: VP_ALL,
    setup: async (page, { vp }) => (vp === 'mobile' && (await enableTouch(page)), until(page, 'button.sample')),
  },
  {
    name: 'playground-oom', path: '/playground?model=m_shapes_s', search: 'scenario=oom', viewports: VP_ALL,
    setup: async (page) => {
      await clickWhen(page, 'button.sample');
      await park(page);
      await until(page, '.notice .err');
      await page.clock.runFor(6000);
    },
  },
  { name: 'playground-result', path: '/playground?model=m_hard_s', viewports: VP_WIDE, setup: playgroundResult },
  {
    name: 'playground-compare-side', path: '/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', viewports: VP_ALL,
    setup: async (page) => (await playgroundResult(page), await until(page, '[data-compare-view="side-by-side"]'), page.clock.runFor(500)),
  },
  {
    name: 'playground-compare-split', path: '/playground?model=m_hard_s&compare=1&modelB=m_shapes_n&view=split', viewports: VP_ALL,
    setup: async (page) => (await playgroundResult(page), await until(page, '[data-compare-view="split"] .split-divider'), page.clock.runFor(500)),
  },
  {
    name: 'playground-no-webgpu', path: '/playground?model=m_hard_s', fullPage: false, viewports: VP_ALL,
    setup: async (page) => {
      await page.addInitScript(() => delete (/** @type {any} */ (Navigator.prototype)).gpu);
      await page.reload({ waitUntil: 'networkidle' });
      await page.clock.runFor(2000);
      await until(page, '.vbar-note');
    },
  },
  {
    name: 'playground-no-wasm', path: '/playground?model=m_hard_s', search: 'scenario=no-wasm', fullPage: false, viewports: VP_ALL,
    setup: async (page) => (await until(page, '.model-pick'), await park(page), page.clock.runFor(800)),
  },
  {
    name: 'playground-selected', path: '/playground?model=m_hard_s', viewports: VP_DLM,
    setup: async (page) => {
      await playgroundResult(page);
      await page.locator('#pg-panel tbody tr').nth(2).click();
      await park(page);
      await page.evaluate(() => window.scrollTo(0, 0));
    },
  },
  {
    name: 'playground-thresholds', path: '/playground?model=m_hard_s', viewports: ['mobile'],
    setup: async (page) => (await playgroundResult(page), await page.getByRole('button', { name: 'Thresholds' }).click(), page.locator('#pg-more').waitFor()),
  },
  {
    name: 'playground-more-tablet', path: '/playground?model=m_hard_s', viewports: ['tablet'], fullPage: false,
    setup: async (page) => {
      await playgroundResult(page);
      await page.getByRole('button', { name: 'More settings' }).click();
      await page.locator('#pg-more').waitFor();
      await page.clock.runFor(500);
    },
  },
  {
    name: 'playground-discs', path: '/playground?model=m_hard_s', viewports: ['mobile'], fullPage: true,
    setup: async (page) => {
      await playgroundResult(page);
      for (const s of await page.locator('details.disc > summary').all()) await s.click();
    },
  },
  {
    name: 'playground-json', path: '/playground?model=m_hard_s', viewports: VP_DLM,
    setup: async (page) => (await playgroundResult(page), await page.locator('#pg-json').click(), until(page, '#pg-panel pre')),
  },
  {
    name: 'playground-webcam-fallback', path: '/playground?model=m_hard_s', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await clickWhen(page, 'button:has-text("Live camera")');
      await until(page, '[data-live-media="webcam"] [role="alert"]');
      await park(page, 400);
    },
  },
  {
    name: 'playground-picker', path: '/playground', fullPage: false, themes: ['dark'],
    setup: async (page) => (await clickWhen(page, 'button:has-text("Pick from a dataset")'), await until(page, 'dialog[open] button.thumb'), page.clock.runFor(1000)),
  },
];
