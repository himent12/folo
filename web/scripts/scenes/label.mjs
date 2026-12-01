// Agent labeling: jobs list, New labeling job, job states, box editor, and Create dataset.
import { park, until, VP_ALL, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

async function tiles(/** @type {import('playwright-core').Page} */ page, /** @type {{ vp: string }} */ { vp }) {
  await until(page, '.agent');
  if (vp !== 'mobile' && (await page.locator('.cell').count())) await page.locator('.cell img.loaded').nth(3).waitFor();
  await park(page);
}

async function fillNewJob(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ classes) {
  await until(page, 'dialog[open] input[id$="-name"]');
  await page.locator('dialog[open] input[id$="-name"]').fill('street-scenes');
  await page.locator('dialog[open] input[id$="-classes"]').fill(classes);
  await page.keyboard.press('Enter');
}

/** @type {Scene[]} */
export const labelScenes = [
  { name: 'label-jobs', path: '/datasets/label', viewports: VP_ALL },
  {
    name: 'label-new-dialog', path: '/datasets/label?new=1', fullPage: false, viewports: VP_DM,
    setup: async (page) => (await fillNewJob(page, 'car, person, bicycle'), park(page)),
  },
  {
    name: 'label-job-fresh', path: '/datasets/label?new=1', viewports: ['desktop', 'tablet', 'mobile'],
    setup: async (page) => {
      await fillNewJob(page, 'car, person');
      await page.locator('dialog[open] button[type="submit"]').click();
      await until(page, '.zone');
      await park(page, 500);
    },
  },
  { name: 'label-job-pending', path: '/datasets/label/lb_7c21', fullPage: false, viewports: VP_ALL, setup: tiles },
  { name: 'label-job-running', path: '/datasets/label/lb_3f9a?show=pending', fullPage: false, viewports: VP_ALL, setup: tiles },
  { name: 'label-job-review', path: '/datasets/label/lb_51d0', fullPage: false, viewports: VP_ALL, setup: tiles },
  { name: 'label-job-failed', path: '/datasets/label/lb_9e44', fullPage: false, viewports: ['desktop', 'tablet', 'mobile'], setup: tiles },
  {
    name: 'label-editor', path: '/datasets/label/lb_51d0?image=5', fullPage: false, viewports: VP_ALL,
    setup: async (page) => {
      await until(page, 'dialog[open] .boxes button');
      await page.clock.runFor(800);
      await page.locator('dialog[open] .boxes button').first().click();
      await park(page);
    },
  },
  {
    name: 'label-dataset-dialog', path: '/datasets/label/lb_51d0', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, '.agent');
      const header = page.locator('header').getByRole('button', { name: 'Create dataset' });
      if (await header.isVisible()) await header.click();
      await until(page, 'dialog[open] input[id$="-name"]');
      await park(page);
    },
  },
  { name: 'label-unavailable', path: '/datasets/label', search: 'scenario=no-labeling', viewports: VP_DM },
];
