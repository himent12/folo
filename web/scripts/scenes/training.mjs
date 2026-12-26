// Training & overview scenes: Overview, Runs list & detail, New run, and Compare runs.
import {
  btnClick, clickPark, clickWhen, enableTouch, park, pickOption, tabClick, tabTo, until,
  VP_ALL, VP_ALL_S, VP_D, VP_DLM, VP_DM, VP_DTM, VP_M, VP_TM, VP_WIDE, wait, waitPark,
} from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const overviewScenes = [
  { name: 'overview', path: '/', advance: 4000, viewports: VP_WIDE },
  {
    name: 'overview-all-epochs', path: '/', advance: 4000, viewports: VP_DM,
    setup: async (page) => {
      await clickWhen(page, '.live [aria-label="Chart range"] button:last-child');
      await until(page, '.live [aria-label="Chart range"] button:last-child[aria-checked="true"]');
      await park(page);
    },
  },
  {
    name: 'overview-example', path: '/', search: 'scenario=empty', viewports: VP_ALL_S,
    setup: async (page) => {
      await until(page, 'figure [data-box]');
      await clickWhen(page, 'figure .switch');
      await page.locator('figure [data-box]').first().waitFor({ state: 'detached', timeout: 3000 });
      await park(page);
    },
  },
  { name: 'overview-train-split', path: '/', search: 'scenario=train-split', viewports: VP_ALL },
  { name: 'overview-cloud-upload', path: '/', search: 'scenario=cloud-upload', fullPage: false, advance: 4000, viewports: VP_ALL },
];

const scrollLoss = async (/** @type {Page} */ page) => (await page.locator('#chart-loss .legend').waitFor(), page.locator('#chart-loss').scrollIntoViewIfNeeded());
const openCloudTab = async (/** @type {Page} */ page, /** @type {string} */ vp, tabSel = '[role="tab"]:has-text("Cloud")') => {
  if (vp !== 'mobile' && vp !== 'small') await until(page, '#cloud dd');
  else (await until(page, tabSel), await tabClick(page, 'Cloud'));
  await park(page);
};
const selectPhoneRuns = async (/** @type {Page} */ page, /** @type {number[]} */ idxs) => {
  await until(page, '.rows li');
  await btnClick(page, 'Select to compare');
  for (const i of idxs) await page.locator('.rows li .r-check').nth(i).click();
};
const openRunConfig = (/** @type {Page} */ page, /** @type {string} */ vp) =>
  vp !== 'mobile' ? until(page, '#config dd') : tabClick(page, 'Config', false);

/** @type {Scene[]} */
export const runScenes = [
  { name: 'runs', path: '/runs', viewports: VP_DLM },
  { name: 'run-live', path: '/runs/run_7d1e', advance: 4000, viewports: VP_ALL },
  { name: 'run-loss', path: '/runs/run_c19a', fullPage: false, viewports: VP_ALL, setup: async (page) => (await scrollLoss(page), await park(page), page.clock.runFor(500)) },
  { name: 'run-loss-terms', path: '/runs/run_c19a', fullPage: false, viewports: VP_DM, setup: async (page) => (await scrollLoss(page), await page.clock.runFor(500), await btnClick(page, 'What the loss terms mean'), await park(page), page.clock.runFor(300)) },
  { name: 'run-live-phone-classes', path: '/runs/run_7d1e', advance: 4000, viewports: VP_M, fullPage: true, setup: async (page) => (await tabClick(page, 'Classes'), park(page)) },
  { name: 'run-failed', path: '/runs/run_a2f0', viewports: VP_ALL },
  { name: 'run-failed-report', path: '/runs/run_a2f0', fullPage: false, viewports: VP_DLM, setup: clickPark('button.c-more') },
  { name: 'run-samples', path: '/runs/run_c19a', fullPage: false, viewports: VP_ALL, setup: async (page) => {
    await until(page, '#samples .cell');
    await page.getByLabel('Sort samples', { exact: true }).selectOption('worst');
    await page.locator('#samples').scrollIntoViewIfNeeded();
    await park(page);
  } },
  { name: 'run-completed', path: '/runs/run_c19a', viewports: VP_DLM },
  { name: 'run-train-split', path: '/runs/run_m1n1', search: 'scenario=train-split', viewports: VP_DLM },
  { name: 'run-queued', path: '/runs/run_q4n2', viewports: VP_ALL },
  { name: 'run-queued-second', path: '/runs/run_q7c5', viewports: VP_ALL, setup: wait('.callout button') },
  { name: 'run-queued-menu', path: '/runs/run_q7c5', fullPage: false, viewports: VP_DM, setup: clickPark('button[aria-label="More run actions"]:visible') },
  { name: 'run-config-resolved', path: '/runs/run_c19a', fullPage: true, viewports: VP_ALL, setup: async (page, { vp }) => (await openRunConfig(page, vp), await page.locator('#config').scrollIntoViewIfNeeded(), park(page)) },
  { name: 'run-cli', path: '/runs/run_c19a', fullPage: true, viewports: VP_ALL, setup: async (page, { vp }) => (vp === 'mobile' && (await tabClick(page, 'Config', false)), await until(page, '#config .cli pre.line'), park(page)) },
  { name: 'run-short-mosaic', path: '/runs/run_f15c', fullPage: true, viewports: VP_ALL, setup: async (page, { vp }) => { await openRunConfig(page, vp); const f = page.locator('#config details > summary'); if (await f.isVisible()) await f.click(); await park(page); } },
  { name: 'run-header-amp-head', path: '/runs/run_f15c', fullPage: false, viewports: VP_ALL, setup: waitPark('.kpis .tile .value') },
  { name: 'run-short-warning', path: '/runs/run_s5q1', search: 'scenario=short-run', viewports: VP_ALL },
  { name: 'run-phone-logs', path: '/runs/run_7d1e', advance: 4000, fullPage: false, viewports: VP_M, setup: async (page) => (await tabClick(page, 'Logs'), park(page)) },
  { name: 'run-phone-pr', path: '/runs/run_c19a', fullPage: false, keepScroll: true, viewports: VP_M, setup: async (page) => (await tabClick(page, 'P / R'), await page.locator('#chart-pr .legend').waitFor(), await page.locator('.phone-pick').scrollIntoViewIfNeeded(), park(page)) },
  {
    name: 'chart-throughput', path: '/runs/run_7d1e', advance: 4000, fullPage: false, keepScroll: true, viewports: VP_DM,
    setup: async (page, { vp }) => (vp === 'mobile' && (await tabClick(page, 'LR')), await page.locator('#chart-lr').getByText('Throughput', { exact: true }).click(), await page.locator('#chart-lr .legend').waitFor(), await page.locator(vp === 'mobile' ? '.phone-pick' : '#chart-lr').scrollIntoViewIfNeeded(), park(page)),
  },
  { name: 'chart-key-hint', path: '/runs/run_c19a', fullPage: false, viewports: ['desktop', 'tablet'], setup: async (page) => { const svg = page.locator('#chart-map svg[aria-roledescription="chart"]').first(); await svg.scrollIntoViewIfNeeded(); await page.keyboard.press('Tab'); await svg.focus(); await page.locator('#chart-map .legend .note.hint').waitFor({ state: 'visible', timeout: 3000 }); } },
  { name: 'run-loss-options', path: '/runs/run_c19a', viewports: VP_DM, fullPage: false, setup: async (page) => (await scrollLoss(page), await page.locator('#chart-loss button.trigger').click(), page.clock.runFor(500)) },
  { name: 'runs-queue-menu', path: '/runs', fullPage: false, viewports: VP_ALL, setup: clickPark('button[aria-label="Queue actions for fasteners-m"]:visible') },
  { name: 'runs-hover', path: '/runs', fullPage: false, viewports: VP_D, setup: async (page) => (await until(page, 'tr[data-row]'), page.locator('tr[data-row]').nth(1).hover()) },
  { name: 'runs-selected', path: '/runs', fullPage: false, viewports: ['desktop', 'laptop', 'tablet'], setup: clickPark('tr[data-row] .check label') },
  { name: 'runs-keyboard', path: '/runs', fullPage: false, viewports: VP_D, setup: async (page) => { await until(page, 'tr[data-row]'); for (const k of ['j', 'j', 'x', 'j', 'x']) await page.keyboard.press(k); } },
  { name: 'run-stop-dialog', fullPage: false, path: '/runs/run_7d1e', themes: ['light'], viewports: VP_DM, setup: (page) => btnClick(page, 'Stop') },
  {
    name: 'chart-hover', path: '/runs/run_c19a', themes: ['dark'], viewports: VP_D, fullPage: false,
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
  { name: 'runs-selected-phone', path: '/runs', fullPage: false, viewports: VP_M, setup: async (page) => (await selectPhoneRuns(page, [1]), park(page)) },
  {
    name: 'runs-selected-four', path: '/runs', fullPage: false, viewports: VP_DM,
    setup: async (page, { vp }) => {
      if (vp === 'mobile') await selectPhoneRuns(page, [0, 1, 2, 3]);
      else { await until(page, 'tr[data-row]'); for (let i = 0; i < 4; i++) await page.locator('tr[data-row] .check label').nth(i).click(); }
      await park(page);
    },
  },
  { name: 'runs-compare-phone', path: '/runs', fullPage: false, viewports: ['mobile', 'small'], setup: (page) => selectPhoneRuns(page, [1, 2]) },
  { name: 'run-cloud-upload', path: '/runs/run_c9e4', search: 'scenario=cloud-upload', fullPage: true, viewports: VP_ALL_S, setup: waitPark('#cloud .xfer:visible') },
  { name: 'runs-cloud-upload', path: '/runs', search: 'scenario=cloud-upload', fullPage: false, viewports: VP_DTM, setup: waitPark('a[href$="/runs/run_c9e4"]:visible') },
  { name: 'run-cloud-training', path: '/runs/run_c7b1', search: 'scenario=cloud-training', fullPage: true, viewports: VP_ALL, setup: (page, { vp }) => openCloudTab(page, vp, '[role="tab"][data-value="cloud"], [role="tab"]:has-text("Cloud")') },
  { name: 'run-cloud-done', path: '/runs/run_c3d5', fullPage: true, viewports: VP_ALL_S, setup: (page, { vp }) => openCloudTab(page, vp) },
];

const openEstimate = async (/** @type {Page} */ page, /** @type {string} */ vp, /** @type {boolean} */ served) => {
  await until(page, '.summary .est-how > summary');
  if (served) await until(page, '.summary .est-how > summary:has-text("Measured")');
  if (vp === 'mobile' || vp === 'tablet') (await page.locator('.dock-est').click(), await page.locator('dialog[open]').waitFor(), await page.locator('dialog[open] details.est-how > summary').click());
  else await page.locator('.summary details.est-how > summary').click();
  await park(page);
};
const unplugGpu = async (/** @type {Page} */ page) => (await pickOption(page, 'select#device', 'gpu:1'), await page.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit()), await until(page, '#device-error'), page.clock.runFor(1000));
const pickArchN = async (/** @type {Page} */ page) => ((await page.locator('#arch-pick').isVisible()) ? page.locator('#arch-pick button', { hasText: 'N' }).click() : page.locator('input[name="arch"][value="folo-n"]').check({ force: true }));
const focusViaTab = async (/** @type {Page} */ page, /** @type {string} */ sel) => (await until(page, sel), await page.locator(sel).focus(), await page.keyboard.press('Shift+Tab'), tabTo(page, sel));
const rn = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => /** @type {Scene} */ ({ name, path: '/runs/new', ...extra });

/** @type {Scene[]} */
export const runNewScenes = [
  rn('run-new', { viewports: VP_ALL }),
  rn('run-new-oom-retry', { path: '/runs/run_a2f0', viewports: VP_ALL, setup: async (page) => (await clickWhen(page, 'a.btn.primary:has-text("Review with")'), await until(page, '.oom-note'), await until(page, '.summary .est-how > summary'), park(page, 500)) }),
  rn('run-new-oom-still-over', { path: '/runs/new?from=run_a2f0&batch=16', viewports: VP_DM, setup: wait('.start .btn.primary:has-text("Use batch")') }),
  rn('run-new-device-not-found', { search: 'scenario=gpu-unplugged', fullPage: true, viewports: VP_DLM, setup: unplugGpu }),
  rn('run-new-device-details', { search: 'scenario=gpu-unplugged', fullPage: false, viewports: ['laptop'], setup: async (page) => (await unplugGpu(page), await page.locator('.dev-detail summary').click(), page.locator('#device').scrollIntoViewIfNeeded()) }),
  rn('run-new-short', {
    path: '/runs/new?dataset=ds_shapes', fullPage: false, viewports: VP_ALL,
    setup: async (page, { vp }) => {
      await until(page, 'input#epochs');
      await (vp === 'mobile' ? page.locator('#arch-pick [role="radio"]', { hasText: 'N' }) : page.locator('label.arch', { hasText: 'folo-n' })).click();
      await page.locator('#batch [role="radio"]', { hasText: '32' }).click();
      await page.locator('input#epochs').fill('5');
      await park(page);
      if (vp === 'mobile') (await page.locator('.dock-est').click(), await page.locator('dialog[open]').waitFor());
      else if (vp === 'laptop') (await until(page, '.summary .short'), await page.locator('.summary .short').scrollIntoViewIfNeeded());
      else if (vp === 'desktop') await clickWhen(page, '.summary .short button.more');
      else await until(page, '.dock-warn');
    },
  }),
  rn('run-new-amp', { fullPage: true, viewports: VP_ALL, setup: async (page) => (await until(page, 'input#amp'), await page.locator('.amp .switch').click(), park(page)) }),
  rn('run-new-amp-off', { search: 'scenario=no-tensor-cores', fullPage: true, viewports: VP_ALL, setup: waitPark('#amp-why') }),
  rn('run-new-cli-finetune', { fullPage: true, viewports: VP_ALL, setup: async (page) => (await until(page, 'input#name'), await pickArchN(page), await pickOption(page, 'select#weights', 'm_fast_n'), await page.locator('.amp .switch').click(), await page.locator('.summary details.cli > summary').click(), await page.locator('.summary details.cli').scrollIntoViewIfNeeded(), park(page, 1000)) }),
  rn('run-new-estimate-updating', { viewports: VP_DLM, setup: async (page) => (await until(page, 'input#name'), await page.clock.runFor(1000), await until(page, '.summary .est-how summary'), await pickArchN(page), await until(page, '.est-how.stale'), park(page)) }),
  rn('run-new-published', { fullPage: true, viewports: VP_ALL, setup: async (page) => { await until(page, 'input#name'); await pickOption(page, 'select#weights', 'folo-n'); await until(page, '.a-from'); if (await page.locator('.summary details.cli > summary').isVisible()) await page.locator('.summary details.cli > summary').click(); await park(page, 1000); } }),
  rn('run-new-amp-refused', { search: 'scenario=amp-refused', fullPage: true, viewports: VP_ALL, setup: async (page) => (await until(page, 'input#amp'), await page.locator('.amp .switch').click(), await page.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit()), await until(page, '#amp-why'), park(page, 1000)) }),
  rn('run-new-e2e', { fullPage: true, viewports: VP_ALL, setup: async (page) => (await clickWhen(page, '#sec-train details.advanced > summary'), await page.locator('.switch:has(#head)').click(), await page.locator('.summary details.cli > summary').click(), park(page)) }),
  rn('run-new-steps', { fullPage: false, viewports: ['desktop', 'laptop'], setup: async (page) => (await clickWhen(page, '.summary button.steps'), await park(page), page.clock.runFor(300)) }),
  rn('run-new-device-dock', { search: 'scenario=gpu-unplugged', fullPage: false, viewports: VP_TM, setup: async (page) => (await unplugGpu(page), await page.evaluate(() => window.scrollTo(0, 0)), until(page, '#dock-why')) }),
  rn('run-new-focus-mosaic', { fullPage: true, themes: ['dark', 'light'], viewports: ['desktop', 'laptop'], setup: async (page) => (await clickWhen(page, '.aug-toggle'), await page.locator('#sec-aug input[type="range"]').first().focus(), await until(page, '.aug-row.focused'), page.clock.runFor(500)) }),
  rn('run-new-compare-sizes', { fullPage: true, viewports: VP_M, setup: (page) => clickWhen(page, 'details.a-compare > summary') }),
  rn('run-new-estimate', { fullPage: false, viewports: VP_ALL, setup: (page, { vp }) => openEstimate(page, vp, true) }),
  rn('run-new-reference', { search: 'scenario=no-throughput', fullPage: false, viewports: VP_ALL, setup: (page, { vp }) => openEstimate(page, vp, false) }),
  rn('run-new-summary', { fullPage: false, viewports: VP_TM, setup: async (page) => (await clickWhen(page, '.dock-est'), page.locator('dialog[open]').waitFor()) }),
  rn('run-new-summary-steps', { fullPage: false, viewports: VP_TM, setup: async (page) => (await clickWhen(page, '.dock-est'), await page.locator('dialog[open] button.steps').click(), page.clock.runFor(300)) }),
  rn('run-new-dock', { fullPage: false, viewports: ['tablet'], setup: wait('.dock-est') }),
  rn('run-new-aug-open', { themes: ['dark'], viewports: ['laptop'], setup: (page) => clickWhen(page, '.aug-toggle') }),
  rn('run-new-focus-field', { fullPage: false, viewports: VP_DM, setup: (page) => focusViaTab(page, 'input#name') }),
  rn('run-new-focus-select', { fullPage: false, viewports: VP_D, setup: async (page) => (await focusViaTab(page, 'select#weights'), page.evaluate(() => window.scrollTo(0, 0))) }),
  rn('run-new-cloud', { fullPage: true, viewports: VP_ALL, setup: async (page) => (await pickOption(page, 'select#runon', 'cc_4d2a'), await until(page, '#offer-hint'), await until(page, '.summary .cost-note'), park(page, 1000)) }),
];

const COMPARE4 = '/runs/compare?ids=run_7d1e,run_c19a,run_5be3,run_a2f0';
const cmp = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => /** @type {Scene} */ ({ name, path: COMPARE4, ...extra });

/** @type {Scene[]} */
export const runCompareScenes = [
  cmp('run-compare', { viewports: VP_ALL_S }),
  cmp('run-compare-stale', { search: 'scenario=stale-lists', viewports: ['small', 'tablet'], setup: waitPark('.callout button') }),
  cmp('run-compare-axis-info', { fullPage: false, viewports: VP_M, setup: async (page) => (await until(page, '.chip .key'), await btnClick(page, 'About the progress axis'), park(page)) }),
  cmp('run-compare-yaxis-phone', { viewports: VP_M, setup: async (page) => (await until(page, '.chip .key'), await page.locator('details.about > summary').click(), await page.locator('.about-axis').getByRole('radio', { name: 'Fit' }).click(), park(page)) }),
  cmp('run-compare-epoch', { fullPage: false, viewports: VP_DTM, setup: async (page, { vp }) => (await until(page, '.chip .key'), vp === 'mobile' ? await page.getByRole('combobox', { name: 'X axis' }).selectOption('epoch') : await page.getByRole('radio', { name: 'By epoch' }).click(), park(page)) }),
  cmp('run-compare-pinned', { fullPage: false, viewports: VP_DM, setup: async (page) => (await until(page, '.chip .key'), await page.locator('.chip .key').nth(3).click(), park(page)) }),
  cmp('run-compare-edit', { fullPage: false, viewports: VP_M, setup: async (page) => (await clickWhen(page, 'button.manage'), await page.locator('dialog[open]').waitFor(), page.clock.runFor(500)) }),
  cmp('run-compare-baseline-phone', { viewports: VP_M, fullPage: true, setup: async (page) => (await until(page, '#cmp-table .pair'), await btnClick(page, 'Next run'), await page.locator('#cmp-table .set-base').click(), await page.locator('.chip .key').nth(3).click(), park(page)) }),
  cmp('run-compare-pair-phone', { viewports: VP_M, fullPage: true, setup: async (page) => (await until(page, '#cmp-table .pair'), await btnClick(page, 'Next run'), park(page)) }),
  cmp('run-compare-pair-sticky', { viewports: VP_M, fullPage: false, keepScroll: true, setup: async (page) => (await until(page, '#cmp-table .pair'), await page.evaluate(() => { const rows = document.querySelectorAll('#cmp-table tbody tr'); rows[Math.min(6, rows.length - 1)]?.scrollIntoView({ block: 'center' }); }), park(page)) }),
  cmp('run-compare-empty', { path: '/runs/compare', viewports: VP_DLM }),
  cmp('run-compare-short-mosaic', { path: '/runs/compare?ids=run_f15c,run_c19a', fullPage: true, viewports: VP_ALL, setup: waitPark('td.cfg') }),
  cmp('chart-touch-hint', { fullPage: false, touch: false, viewports: VP_M, setup: async (page) => (await enableTouch(page), until(page, '.chips-head .at.hint')) }),
];
