// Runs: list (queue menu, hover, selection, keyboard) and run detail in every state (live, failed, completed, queued, cloud).
import { clickWhen, park, until, VP_ALL, VP_ALL_S, VP_DLM, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

async function scrollLoss(/** @type {import('playwright-core').Page} */ page) {
  await page.locator('#chart-loss .legend').waitFor();
  await page.locator('#chart-loss').scrollIntoViewIfNeeded();
}

async function openCloudTab(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ vp, tabSel = '[role="tab"]:has-text("Cloud")') {
  if (vp !== 'mobile' && vp !== 'small') await until(page, '#cloud dd');
  else {
    await until(page, tabSel);
    await page.getByRole('tab', { name: 'Cloud', exact: true }).click();
  }
  await park(page);
}

async function selectPhoneRuns(/** @type {import('playwright-core').Page} */ page, /** @type {number[]} */ idxs) {
  await until(page, '.rows li');
  await page.getByRole('button', { name: 'Select to compare' }).click();
  for (const i of idxs) await page.locator('.rows li .r-check').nth(i).click();
}

/** @type {Scene[]} */
export const runScenes = [
  { name: 'runs', path: '/runs', viewports: VP_DLM },
  { name: 'run-live', path: '/runs/run_7d1e', advance: 4000, viewports: VP_ALL },
  {
    name: 'run-loss', path: '/runs/run_c19a', fullPage: false, viewports: VP_ALL,
    setup: async (page) => (await scrollLoss(page), await park(page), page.clock.runFor(500)),
  },
  {
    name: 'run-loss-terms', path: '/runs/run_c19a', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await scrollLoss(page);
      await page.clock.runFor(500);
      await page.getByRole('button', { name: 'What the loss terms mean' }).click();
      await park(page);
      await page.clock.runFor(300);
    },
  },
  {
    name: 'run-live-phone-classes', path: '/runs/run_7d1e', advance: 4000, viewports: ['mobile'], fullPage: true,
    setup: async (page) => (await page.getByRole('tab', { name: 'Classes', exact: true }).click(), park(page)),
  },
  { name: 'run-failed', path: '/runs/run_a2f0', viewports: VP_ALL },
  {
    name: 'run-failed-report', path: '/runs/run_a2f0', fullPage: false, viewports: VP_DLM,
    setup: async (page) => (await clickWhen(page, 'button.c-more'), park(page)),
  },
  { name: 'run-completed', path: '/runs/run_c19a', viewports: VP_DLM },
  { name: 'run-train-split', path: '/runs/run_m1n1', search: 'scenario=train-split', viewports: VP_DLM },
  { name: 'run-queued', path: '/runs/run_q4n2', viewports: VP_ALL },
  { name: 'run-queued-second', path: '/runs/run_q7c5', viewports: VP_ALL, setup: (page) => until(page, '.callout button') },
  {
    name: 'run-queued-menu', path: '/runs/run_q7c5', fullPage: false, viewports: VP_DM,
    setup: async (page) => (await clickWhen(page, 'button[aria-label="More run actions"]:visible'), park(page)),
  },
  {
    name: 'run-config-resolved', path: '/runs/run_c19a', fullPage: true, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      if (vp !== 'mobile') await until(page, '#config dd');
      else await page.getByRole('tab', { name: 'Config' }).click();
      await page.locator('#config').scrollIntoViewIfNeeded();
      await park(page);
    },
  },
  {
    name: 'run-cli', path: '/runs/run_c19a', fullPage: true, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      if (vp === 'mobile') await page.getByRole('tab', { name: 'Config' }).click();
      await until(page, '#config .cli pre.line');
      await park(page);
    },
  },
  {
    name: 'run-short-mosaic', path: '/runs/run_f15c', fullPage: true, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      if (vp !== 'mobile') await until(page, '#config dd');
      else await page.getByRole('tab', { name: 'Config' }).click();
      const fold = page.locator('#config details > summary');
      if (await fold.isVisible()) await fold.click();
      await park(page);
    },
  },
  {
    name: 'run-header-amp-head', path: '/runs/run_f15c', fullPage: false, viewports: VP_ALL,
    setup: async (page) => (await until(page, '.kpis .tile .value'), park(page)),
  },
  { name: 'run-short-warning', path: '/runs/run_s5q1', search: 'scenario=short-run', viewports: VP_ALL },
  {
    name: 'run-phone-logs', path: '/runs/run_7d1e', advance: 4000, fullPage: false, viewports: ['mobile'],
    setup: async (page) => (await page.getByRole('tab', { name: 'Logs', exact: true }).click(), park(page)),
  },
  {
    name: 'run-phone-pr', path: '/runs/run_c19a', fullPage: false, keepScroll: true, viewports: ['mobile'],
    setup: async (page) => {
      await page.getByRole('tab', { name: 'P / R', exact: true }).click();
      await page.locator('#chart-pr .legend').waitFor();
      await page.locator('.phone-pick').scrollIntoViewIfNeeded();
      await park(page);
    },
  },
  {
    name: 'chart-throughput', path: '/runs/run_7d1e', advance: 4000, fullPage: false, keepScroll: true, viewports: VP_DM,
    setup: async (page, { vp }) => {
      if (vp === 'mobile') await page.getByRole('tab', { name: 'LR', exact: true }).click();
      await page.locator('#chart-lr').getByText('Throughput', { exact: true }).click();
      await page.locator('#chart-lr .legend').waitFor();
      await page.locator(vp === 'mobile' ? '.phone-pick' : '#chart-lr').scrollIntoViewIfNeeded();
      await park(page);
    },
  },
  {
    name: 'chart-key-hint', path: '/runs/run_c19a', fullPage: false, viewports: ['desktop', 'tablet'],
    setup: async (page) => {
      const svg = page.locator('#chart-map svg[aria-roledescription="chart"]').first();
      await svg.scrollIntoViewIfNeeded();
      await page.keyboard.press('Tab');
      await svg.focus();
      await page.locator('#chart-map .legend .note.hint').waitFor({ state: 'visible', timeout: 3000 });
    },
  },
  {
    name: 'run-loss-options', path: '/runs/run_c19a', viewports: VP_DM, fullPage: false,
    setup: async (page) => {
      await scrollLoss(page);
      await page.locator('#chart-loss button.trigger').click();
      await page.clock.runFor(500);
    },
  },
  {
    name: 'runs-queue-menu', path: '/runs', fullPage: false, viewports: VP_ALL,
    setup: async (page) => (await clickWhen(page, 'button[aria-label="Queue actions for fasteners-m"]:visible'), park(page)),
  },
  {
    name: 'runs-hover', path: '/runs', fullPage: false, viewports: ['desktop'],
    setup: async (page) => (await until(page, 'tr[data-row]'), page.locator('tr[data-row]').nth(1).hover()),
  },
  {
    name: 'runs-selected', path: '/runs', fullPage: false, viewports: ['desktop', 'laptop', 'tablet'],
    setup: async (page) => (await clickWhen(page, 'tr[data-row] .check label'), park(page)),
  },
  {
    name: 'runs-keyboard', path: '/runs', fullPage: false, viewports: ['desktop'],
    setup: async (page) => {
      await until(page, 'tr[data-row]');
      for (const k of ['j', 'j', 'x', 'j', 'x']) await page.keyboard.press(k);
    },
  },
  {
    name: 'run-stop-dialog', fullPage: false, path: '/runs/run_7d1e', themes: ['light'], viewports: VP_DM,
    setup: async (page) => page.getByRole('button', { name: 'Stop' }).click(),
  },
  {
    name: 'chart-hover', path: '/runs/run_c19a', themes: ['dark'], viewports: ['desktop'], fullPage: false,
    setup: async (page) => {
      const svg = page.locator('#chart-map svg[aria-roledescription="chart"]').first();
      await svg.scrollIntoViewIfNeeded();
      const box = await svg.boundingBox();
      if (!box) throw new Error('chart-hover: no chart');
      await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.45);
      await page.locator('#chart-map .legend .note.at').waitFor({ state: 'visible', timeout: 3000 });
      await page.locator('#chart-lr .legend .note.at').waitFor({ state: 'visible', timeout: 3000 });
    },
  },
  {
    name: 'runs-selected-phone', path: '/runs', fullPage: false, viewports: ['mobile'],
    setup: async (page) => (await selectPhoneRuns(page, [1]), park(page)),
  },
  {
    name: 'runs-selected-four', path: '/runs', fullPage: false, viewports: VP_DM,
    setup: async (page, { vp }) => {
      if (vp === 'mobile') await selectPhoneRuns(page, [0, 1, 2, 3]);
      else {
        await until(page, 'tr[data-row]');
        for (let i = 0; i < 4; i++) await page.locator('tr[data-row] .check label').nth(i).click();
      }
      await park(page);
    },
  },
  { name: 'runs-compare-phone', path: '/runs', fullPage: false, viewports: ['mobile'], setup: (page) => selectPhoneRuns(page, [1, 2]) },
  {
    name: 'run-cloud-upload', path: '/runs/run_c9e4', search: 'scenario=cloud-upload', fullPage: true, viewports: VP_ALL_S,
    setup: async (page) => (await until(page, '#cloud .xfer:visible'), park(page)),
  },
  {
    name: 'runs-cloud-upload', path: '/runs', search: 'scenario=cloud-upload', fullPage: false, viewports: ['desktop', 'tablet', 'mobile'],
    setup: async (page) => (await until(page, 'a[href$="/runs/run_c9e4"]:visible'), park(page)),
  },
  {
    name: 'run-cloud-training', path: '/runs/run_c7b1', search: 'scenario=cloud-training', fullPage: true, viewports: VP_ALL,
    setup: (page, { vp }) => openCloudTab(page, vp, '[role="tab"][data-value="cloud"], [role="tab"]:has-text("Cloud")'),
  },
  {
    name: 'run-cloud-done', path: '/runs/run_c3d5', fullPage: true, viewports: VP_ALL_S,
    setup: (page, { vp }) => openCloudTab(page, vp),
  },
];
