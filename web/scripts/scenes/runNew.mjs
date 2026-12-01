// New run: form, estimate & Summary, dock, focus rings, cloud GPU, and Start errors.
import { clickWhen, park, pickOption, tabTo, until, VP_ALL, VP_DLM, VP_DM, VP_TM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

async function openEstimate(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ vp, /** @type {boolean} */ served) {
  await until(page, '.summary .est-how > summary');
  if (served) await until(page, '.summary .est-how > summary:has-text("Measured")');
  if (vp === 'mobile' || vp === 'tablet') {
    await page.locator('.dock-est').click();
    await page.locator('dialog[open]').waitFor();
    await page.locator('dialog[open] details.est-how > summary').click();
  } else await page.locator('.summary details.est-how > summary').click();
  await park(page);
}

async function unplugGpu(/** @type {import('playwright-core').Page} */ page) {
  await pickOption(page, 'select#device', 'gpu:1');
  await page.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit());
  await until(page, '#device-error');
  await page.clock.runFor(1000);
}

async function pickArchN(/** @type {import('playwright-core').Page} */ page) {
  if (await page.locator('#arch-pick').isVisible()) await page.locator('#arch-pick button', { hasText: 'N' }).click();
  else await page.locator('input[name="arch"][value="folo-n"]').check({ force: true });
}

async function focusViaTab(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ sel) {
  await until(page, sel);
  await page.locator(sel).focus();
  await page.keyboard.press('Shift+Tab');
  await tabTo(page, sel);
}

/** @type {Scene[]} */
export const runNewScenes = [
  { name: 'run-new', path: '/runs/new', viewports: VP_ALL },
  {
    name: 'run-new-oom-retry', path: '/runs/run_a2f0', viewports: VP_ALL,
    setup: async (page) => {
      await clickWhen(page, 'a.btn.primary:has-text("Retry with")');
      await until(page, '.oom-note');
      await until(page, '.summary .est-how > summary');
      await park(page, 500);
    },
  },
  { name: 'run-new-oom-still-over', path: '/runs/new?from=run_a2f0&batch=16', viewports: VP_DM, setup: (page) => until(page, '.start .btn.primary:has-text("Use batch")') },
  { name: 'run-new-device-not-found', path: '/runs/new', search: 'scenario=gpu-unplugged', fullPage: true, viewports: VP_DLM, setup: unplugGpu },
  {
    name: 'run-new-device-details', path: '/runs/new', search: 'scenario=gpu-unplugged', fullPage: false, viewports: ['laptop'],
    setup: async (page) => {
      await unplugGpu(page);
      await page.locator('.dev-detail summary').click();
      await page.locator('#device').scrollIntoViewIfNeeded();
    },
  },
  {
    name: 'run-new-short', path: '/runs/new?dataset=ds_shapes', fullPage: false, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      await until(page, 'input#epochs');
      if (vp === 'mobile') await page.locator('#arch-pick [role="radio"]', { hasText: 'N' }).click();
      else await page.locator('label.arch', { hasText: 'folo-n' }).click();
      await page.locator('#batch [role="radio"]', { hasText: '32' }).click();
      await page.locator('input#epochs').fill('5');
      await park(page);
      if (vp === 'mobile') (await page.locator('.dock-est').click(), await page.locator('dialog[open]').waitFor());
      else if (vp === 'laptop') (await until(page, '.summary .short'), await page.locator('.summary .short').scrollIntoViewIfNeeded());
      else if (vp === 'desktop') await clickWhen(page, '.summary .short button.more');
      else await until(page, '.dock-warn');
    },
  },
  {
    name: 'run-new-amp', path: '/runs/new', fullPage: true, viewports: VP_ALL,
    setup: async (page) => (await until(page, 'input#amp'), await page.locator('.amp .switch').click(), park(page)),
  },
  {
    name: 'run-new-amp-off', path: '/runs/new', search: 'scenario=no-tensor-cores', fullPage: true, viewports: VP_ALL,
    setup: async (page) => (await until(page, '#amp-why'), park(page)),
  },
  {
    name: 'run-new-cli-finetune', path: '/runs/new', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await until(page, 'input#name');
      await pickArchN(page);
      await pickOption(page, 'select#weights', 'm_fast_n');
      await page.locator('.amp .switch').click();
      await page.locator('.summary details.cli > summary').click();
      await page.locator('.summary details.cli').scrollIntoViewIfNeeded();
      await park(page, 1000);
    },
  },
  {
    name: 'run-new-estimate-updating', path: '/runs/new', viewports: VP_DLM,
    setup: async (page) => {
      await until(page, 'input#name');
      await page.clock.runFor(1000);
      await until(page, '.summary .est-how summary');
      await pickArchN(page);
      await until(page, '.est-how.stale');
      await park(page);
    },
  },
  {
    name: 'run-new-published', path: '/runs/new', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await until(page, 'input#name');
      await pickOption(page, 'select#weights', 'folo-n-coco');
      await until(page, '.a-from');
      if (await page.locator('.summary details.cli > summary').isVisible()) await page.locator('.summary details.cli > summary').click();
      await park(page, 1000);
    },
  },
  {
    name: 'run-new-amp-refused', path: '/runs/new', search: 'scenario=amp-refused', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await until(page, 'input#amp');
      await page.locator('.amp .switch').click();
      await page.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit());
      await until(page, '#amp-why');
      await park(page, 1000);
    },
  },
  {
    name: 'run-new-e2e', path: '/runs/new', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await clickWhen(page, '#sec-train details.advanced > summary');
      await page.locator('.switch:has(#head)').click();
      await page.locator('.summary details.cli > summary').click();
      await park(page);
    },
  },
  {
    name: 'run-new-steps', path: '/runs/new', fullPage: false, viewports: ['desktop', 'laptop'],
    setup: async (page) => (await clickWhen(page, '.summary button.steps'), await park(page), page.clock.runFor(300)),
  },
  {
    name: 'run-new-device-dock', path: '/runs/new', search: 'scenario=gpu-unplugged', fullPage: false, viewports: VP_TM,
    setup: async (page) => (await unplugGpu(page), await page.evaluate(() => window.scrollTo(0, 0)), until(page, '#dock-why')),
  },
  {
    name: 'run-new-focus-mosaic', fullPage: true, path: '/runs/new', themes: ['dark', 'light'], viewports: ['desktop', 'laptop'],
    setup: async (page) => {
      await clickWhen(page, '.aug-toggle');
      await page.locator('#sec-aug input[type="range"]').first().focus();
      await until(page, '.aug-row.focused');
      await page.clock.runFor(500);
    },
  },
  { name: 'run-new-compare-sizes', path: '/runs/new', fullPage: true, viewports: ['mobile'], setup: (page) => clickWhen(page, 'details.a-compare > summary') },
  { name: 'run-new-estimate', path: '/runs/new', fullPage: false, viewports: VP_ALL, setup: (page, { vp }) => openEstimate(page, vp, true) },
  { name: 'run-new-reference', path: '/runs/new', search: 'scenario=no-throughput', fullPage: false, viewports: VP_ALL, setup: (page, { vp }) => openEstimate(page, vp, false) },
  {
    name: 'run-new-summary', fullPage: false, path: '/runs/new', viewports: VP_TM,
    setup: async (page) => (await clickWhen(page, '.dock-est'), page.locator('dialog[open]').waitFor()),
  },
  {
    name: 'run-new-summary-steps', fullPage: false, path: '/runs/new', viewports: VP_TM,
    setup: async (page) => (await clickWhen(page, '.dock-est'), await page.locator('dialog[open] button.steps').click(), page.clock.runFor(300)),
  },
  { name: 'run-new-dock', path: '/runs/new', fullPage: false, viewports: ['tablet'], setup: (page) => until(page, '.dock-est') },
  { name: 'run-new-aug-open', path: '/runs/new', themes: ['dark'], viewports: ['laptop'], setup: (page) => clickWhen(page, '.aug-toggle') },
  { name: 'run-new-focus-field', path: '/runs/new', fullPage: false, viewports: VP_DM, setup: (page) => focusViaTab(page, 'input#name') },
  {
    name: 'run-new-focus-select', path: '/runs/new', fullPage: false, viewports: ['desktop'],
    setup: async (page) => (await focusViaTab(page, 'select#weights'), page.evaluate(() => window.scrollTo(0, 0))),
  },
  {
    name: 'run-new-cloud', path: '/runs/new', fullPage: true, viewports: VP_ALL,
    setup: async (page) => {
      await pickOption(page, 'select#runon', 'cc_4d2a');
      await until(page, '#offer-hint');
      await until(page, '.summary .cost-note');
      await park(page, 1000);
    },
  },
];
