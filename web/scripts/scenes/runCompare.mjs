// Compare runs: axes, legend pinning, touch hint, phone pair table & sticky header, and empty state.
import { clickWhen, enableTouch, park, until, VP_ALL, VP_ALL_S, VP_DLM, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

const COMPARE4 = '/runs/compare?ids=run_7d1e,run_c19a,run_5be3,run_a2f0';

/** @type {Scene[]} */
export const runCompareScenes = [
  { name: 'run-compare', path: COMPARE4, viewports: VP_ALL_S },
  {
    name: 'run-compare-axis-info', path: COMPARE4, fullPage: false, viewports: ['mobile'],
    setup: async (page) => (await until(page, '.chip .key'), await page.getByRole('button', { name: 'About the progress axis' }).click(), park(page)),
  },
  {
    name: 'run-compare-yaxis-phone', path: COMPARE4, viewports: ['mobile'],
    setup: async (page) => {
      await until(page, '.chip .key');
      await page.locator('details.about > summary').click();
      await page.locator('.about-axis').getByRole('radio', { name: 'Fit' }).click();
      await park(page);
    },
  },
  {
    name: 'run-compare-epoch', path: COMPARE4, fullPage: false, viewports: ['desktop', 'tablet', 'mobile'],
    setup: async (page, { vp }) => {
      await until(page, '.chip .key');
      if (vp === 'mobile') await page.getByRole('combobox', { name: 'X axis' }).selectOption('epoch');
      else await page.getByRole('radio', { name: 'By epoch' }).click();
      await park(page);
    },
  },
  {
    name: 'run-compare-pinned', path: COMPARE4, fullPage: false, viewports: VP_DM,
    setup: async (page) => (await until(page, '.chip .key'), await page.locator('.chip .key').nth(3).click(), park(page)),
  },
  {
    name: 'run-compare-edit', path: COMPARE4, fullPage: false, viewports: ['mobile'],
    setup: async (page) => (await clickWhen(page, 'button.manage'), await page.locator('dialog[open]').waitFor(), page.clock.runFor(500)),
  },
  {
    name: 'run-compare-baseline-phone', path: COMPARE4, viewports: ['mobile'], fullPage: true,
    setup: async (page) => {
      await until(page, '#cmp-table .pair');
      await page.getByRole('button', { name: 'Next run' }).click();
      await page.locator('#cmp-table .set-base').click();
      await page.locator('.chip .key').nth(3).click();
      await park(page);
    },
  },
  {
    name: 'run-compare-pair-phone', path: COMPARE4, viewports: ['mobile'], fullPage: true,
    setup: async (page) => (await until(page, '#cmp-table .pair'), await page.getByRole('button', { name: 'Next run' }).click(), park(page)),
  },
  {
    name: 'run-compare-pair-sticky', path: COMPARE4, viewports: ['mobile'], fullPage: false, keepScroll: true,
    setup: async (page) => {
      await until(page, '#cmp-table .pair');
      await page.evaluate(() => {
        const rows = document.querySelectorAll('#cmp-table tbody tr');
        rows[Math.min(6, rows.length - 1)]?.scrollIntoView({ block: 'center' });
      });
      await park(page);
    },
  },
  { name: 'run-compare-empty', path: '/runs/compare', viewports: VP_DLM },
  {
    name: 'run-compare-short-mosaic', path: '/runs/compare?ids=run_f15c,run_c19a', fullPage: true, viewports: VP_ALL,
    setup: async (page) => (await until(page, 'td.cfg'), park(page)),
  },
  {
    name: 'chart-touch-hint', path: COMPARE4, fullPage: false, touch: false, viewports: ['mobile'],
    setup: async (page) => (await enableTouch(page), until(page, '.chips-head .at.hint')),
  },
];
