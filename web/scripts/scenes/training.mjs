// Training & overview scenes: Overview, Runs list & detail, New run, and Compare runs.
import {
  btnClick, clickPark, clickWhen, dlg, enableTouch, park, pickOption, sc, tabClick, tabTo, until,
  VP_ALL, VP_ALL_S, VP_D, VP_DLM, VP_DM, VP_DTM, VP_M, VP_MS, VP_TM, VP_WIDE, wait, waitPark,
} from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const overviewScenes = [
  sc('overview', '/', { advance: 4000, viewports: VP_WIDE }),
  sc('overview-all-epochs', '/', { advance: 4000, viewports: VP_DM, setup: async (p) => (await clickWhen(p, '.live [aria-label="Chart range"] button:last-child'), await until(p, '.live [aria-label="Chart range"] button:last-child[aria-checked="true"]'), park(p)) }),
  sc('overview-example', '/', { search: 'scenario=empty', viewports: VP_ALL_S, setup: async (p) => (await until(p, 'figure [data-box]'), await clickWhen(p, 'figure .switch'), await p.locator('figure [data-box]').first().waitFor({ state: 'detached', timeout: 3000 }), park(p)) }),
  sc('overview-train-split', '/', { search: 'scenario=train-split', viewports: VP_ALL }),
  sc('overview-cloud-upload', '/', { search: 'scenario=cloud-upload', fullPage: false, advance: 4000, viewports: VP_ALL }),
];

const scrollLoss = async (/** @type {Page} */ p) => (await p.locator('#chart-loss .legend').waitFor(), p.locator('#chart-loss').scrollIntoViewIfNeeded());
const openCloudTab = async (/** @type {Page} */ p, /** @type {string} */ vp, tabSel = '[role="tab"]:has-text("Cloud")') => {
  if (vp !== 'mobile' && vp !== 'small') await until(p, '#cloud dd');
  else (await until(p, tabSel), await tabClick(p, 'Cloud'));
  await park(p);
};
const selectPhoneRuns = async (/** @type {Page} */ p, /** @type {number[]} */ idxs) => {
  await until(p, '.rows li'); await btnClick(p, 'Select to compare');
  for (const i of idxs) await p.locator('.rows li .r-check').nth(i).click();
};
const openRunConfig = (/** @type {Page} */ p, /** @type {string} */ vp) => (vp !== 'mobile' ? until(p, '#config dd') : tabClick(p, 'Config', false));

/** @type {Scene[]} */
export const runScenes = [
  sc('runs', '/runs', { viewports: VP_DLM }),
  sc('run-live', '/runs/run_7d1e', { advance: 4000, viewports: VP_ALL }),
  sc('run-loss', '/runs/run_c19a', { fullPage: false, viewports: VP_ALL, setup: async (p) => (await scrollLoss(p), await park(p), p.clock.runFor(500)) }),
  sc('run-loss-terms', '/runs/run_c19a', { fullPage: false, viewports: VP_DM, setup: async (p) => (await scrollLoss(p), await p.clock.runFor(500), await btnClick(p, 'What the loss terms mean'), await park(p), p.clock.runFor(300)) }),
  sc('run-live-phone-classes', '/runs/run_7d1e', { advance: 4000, viewports: VP_M, fullPage: true, setup: async (p) => (await tabClick(p, 'Classes'), park(p)) }),
  sc('run-failed', '/runs/run_a2f0', { viewports: VP_ALL }),
  sc('run-failed-report', '/runs/run_a2f0', { fullPage: false, viewports: VP_DLM, setup: clickPark('button.c-more') }),
  sc('run-samples', '/runs/run_c19a', { fullPage: false, viewports: VP_ALL, setup: async (p) => (await until(p, '#samples .cell'), await p.getByLabel('Sort samples', { exact: true }).selectOption('worst'), await p.locator('#samples').scrollIntoViewIfNeeded(), park(p)) }),
  sc('run-completed', '/runs/run_c19a', { viewports: VP_DLM }),
  sc('run-train-split', '/runs/run_m1n1', { search: 'scenario=train-split', viewports: VP_DLM }),
  sc('run-queued', '/runs/run_q4n2', { viewports: VP_ALL }),
  sc('run-queued-second', '/runs/run_q7c5', { viewports: VP_ALL, setup: wait('.callout button') }),
  sc('run-queued-menu', '/runs/run_q7c5', { fullPage: false, viewports: VP_DM, setup: clickPark('button[aria-label="More run actions"]:visible') }),
  sc('run-config-resolved', '/runs/run_c19a', { fullPage: true, viewports: VP_ALL, setup: async (p, { vp }) => (await openRunConfig(p, vp), await p.locator('#config').scrollIntoViewIfNeeded(), park(p)) }),
  sc('run-cli', '/runs/run_c19a', { fullPage: true, viewports: VP_ALL, setup: async (p, { vp }) => (vp === 'mobile' && (await tabClick(p, 'Config', false)), await until(p, '#config .cli pre.line'), park(p)) }),
  sc('run-short-mosaic', '/runs/run_f15c', { fullPage: true, viewports: VP_ALL, setup: async (p, { vp }) => { await openRunConfig(p, vp); const f = p.locator('#config details > summary'); if (await f.isVisible()) await f.click(); await park(p); } }),
  sc('run-header-amp-head', '/runs/run_f15c', { fullPage: false, viewports: VP_ALL, setup: waitPark('.kpis .tile .value') }),
  sc('run-short-warning', '/runs/run_s5q1', { search: 'scenario=short-run', viewports: VP_ALL }),
  sc('run-phone-logs', '/runs/run_7d1e', { advance: 4000, fullPage: false, viewports: VP_M, setup: async (p) => (await tabClick(p, 'Logs'), park(p)) }),
  sc('run-phone-pr', '/runs/run_c19a', { fullPage: false, keepScroll: true, viewports: VP_M, setup: async (p) => (await tabClick(p, 'P / R'), await p.locator('#chart-pr .legend').waitFor(), await p.locator('.phone-pick').scrollIntoViewIfNeeded(), park(p)) }),
  sc('chart-throughput', '/runs/run_7d1e', { advance: 4000, fullPage: false, keepScroll: true, viewports: VP_DM, setup: async (p, { vp }) => (vp === 'mobile' && (await tabClick(p, 'LR')), await p.locator('#chart-lr').getByText('Throughput', { exact: true }).click(), await p.locator('#chart-lr .legend').waitFor(), await p.locator(vp === 'mobile' ? '.phone-pick' : '#chart-lr').scrollIntoViewIfNeeded(), park(p)) }),
  sc('chart-key-hint', '/runs/run_c19a', { fullPage: false, viewports: ['desktop', 'tablet'], setup: async (p) => { const svg = p.locator('#chart-map svg[aria-roledescription="chart"]').first(); await svg.scrollIntoViewIfNeeded(); await p.keyboard.press('Tab'); await svg.focus(); await p.locator('#chart-map .legend .note.hint').waitFor({ state: 'visible', timeout: 3000 }); } }),
  sc('run-loss-options', '/runs/run_c19a', { viewports: VP_DM, fullPage: false, setup: async (p) => (await scrollLoss(p), await p.locator('#chart-loss button.trigger').click(), p.clock.runFor(500)) }),
  sc('runs-queue-menu', '/runs', { fullPage: false, viewports: VP_ALL, setup: clickPark('button[aria-label="Queue actions for fasteners-m"]:visible') }),
  sc('runs-hover', '/runs', { fullPage: false, viewports: VP_D, setup: async (p) => (await until(p, 'tr[data-row]'), p.locator('tr[data-row]').nth(1).hover()) }),
  sc('runs-selected', '/runs', { fullPage: false, viewports: ['desktop', 'laptop', 'tablet'], setup: clickPark('tr[data-row] .check label') }),
  sc('runs-keyboard', '/runs', { fullPage: false, viewports: VP_D, setup: async (p) => { await until(p, 'tr[data-row]'); for (const k of ['j', 'j', 'x', 'j', 'x']) await p.keyboard.press(k); } }),
  sc('run-stop-dialog', '/runs/run_7d1e', { fullPage: false, themes: ['light'], viewports: VP_DM, setup: (p) => btnClick(p, 'Stop') }),
  sc('chart-hover', '/runs/run_c19a', {
    themes: ['dark'], viewports: VP_D, fullPage: false,
    setup: async (p) => {
      const svg = p.locator('#chart-map svg[aria-roledescription="chart"]').first();
      await svg.scrollIntoViewIfNeeded();
      const box = await svg.boundingBox();
      if (!box) throw new Error('chart-hover: no chart');
      await p.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.45);
      for (const id of ['#chart-map', '#chart-lr']) await p.locator(`${id} .legend .note.at`).waitFor({ state: 'visible', timeout: 3000 });
    },
  }),
  sc('runs-selected-phone', '/runs', { fullPage: false, viewports: VP_M, setup: async (p) => (await selectPhoneRuns(p, [1]), park(p)) }),
  sc('runs-selected-four', '/runs', {
    fullPage: false, viewports: VP_DM,
    setup: async (p, { vp }) => {
      if (vp === 'mobile') await selectPhoneRuns(p, [0, 1, 2, 3]);
      else { await until(p, 'tr[data-row]'); for (let i = 0; i < 4; i++) await p.locator('tr[data-row] .check label').nth(i).click(); }
      await park(p);
    },
  }),
  sc('runs-compare-phone', '/runs', { fullPage: false, viewports: VP_MS, setup: (p) => selectPhoneRuns(p, [1, 2]) }),
  sc('run-cloud-upload', '/runs/run_c9e4', { search: 'scenario=cloud-upload', fullPage: true, viewports: VP_ALL_S, setup: waitPark('#cloud .xfer:visible') }),
  sc('runs-cloud-upload', '/runs', { search: 'scenario=cloud-upload', fullPage: false, viewports: VP_DTM, setup: waitPark('a[href$="/runs/run_c9e4"]:visible') }),
  sc('run-cloud-training', '/runs/run_c7b1', { search: 'scenario=cloud-training', fullPage: true, viewports: VP_ALL, setup: (p, { vp }) => openCloudTab(p, vp, '[role="tab"][data-value="cloud"], [role="tab"]:has-text("Cloud")') }),
  sc('run-cloud-done', '/runs/run_c3d5', { fullPage: true, viewports: VP_ALL_S, setup: (p, { vp }) => openCloudTab(p, vp) }),
];

const openEstimate = async (/** @type {Page} */ p, /** @type {string} */ vp, /** @type {boolean} */ served) => {
  await until(p, '.summary .est-how > summary');
  if (served) await until(p, '.summary .est-how > summary:has-text("Measured")');
  if (vp === 'mobile' || vp === 'tablet') (await p.locator('.dock-est').click(), await dlg(p).waitFor(), await dlg(p, 'details.est-how > summary').click());
  else await p.locator('.summary details.est-how > summary').click();
  await park(p);
};
const unplugGpu = async (/** @type {Page} */ p) => (await pickOption(p, 'select#device', 'gpu:1'), await p.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit()), await until(p, '#device-error'), p.clock.runFor(1000));
const pickArchN = async (/** @type {Page} */ p) => ((await p.locator('#arch-pick').isVisible()) ? p.locator('#arch-pick button', { hasText: 'N' }).click() : p.locator('input[name="arch"][value="folo-n"]').check({ force: true }));
const focusViaTab = async (/** @type {Page} */ p, /** @type {string} */ sel) => (await until(p, sel), await p.locator(sel).focus(), await p.keyboard.press('Shift+Tab'), tabTo(p, sel));
const rn = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => sc(name, '/runs/new', extra);

/** @type {Scene[]} */
export const runNewScenes = [
  rn('run-new', { viewports: VP_ALL }),
  rn('run-new-oom-retry', { path: '/runs/run_a2f0', viewports: VP_ALL, setup: async (p) => (await clickWhen(p, 'a.btn.primary:has-text("Review with")'), await until(p, '.oom-note'), await until(p, '.summary .est-how > summary'), park(p, 500)) }),
  rn('run-new-oom-still-over', { path: '/runs/new?from=run_a2f0&batch=16', viewports: VP_DM, setup: wait('.start .btn.primary:has-text("Use batch")') }),
  rn('run-new-device-not-found', { search: 'scenario=gpu-unplugged', fullPage: true, viewports: VP_DLM, setup: unplugGpu }),
  rn('run-new-device-details', { search: 'scenario=gpu-unplugged', fullPage: false, viewports: ['laptop'], setup: async (p) => (await unplugGpu(p), await p.locator('.dev-detail summary').click(), p.locator('#device').scrollIntoViewIfNeeded()) }),
  rn('run-new-short', {
    path: '/runs/new?dataset=ds_shapes', fullPage: false, viewports: VP_ALL,
    setup: async (p, { vp }) => {
      await until(p, 'input#epochs');
      await (vp === 'mobile' ? p.locator('#arch-pick [role="radio"]', { hasText: 'N' }) : p.locator('label.arch', { hasText: 'folo-n' })).click();
      await p.locator('#batch [role="radio"]', { hasText: '32' }).click();
      await p.locator('input#epochs').fill('5'); await park(p);
      if (vp === 'mobile') (await p.locator('.dock-est').click(), await dlg(p).waitFor());
      else if (vp === 'laptop') (await until(p, '.summary .short'), await p.locator('.summary .short').scrollIntoViewIfNeeded());
      else if (vp === 'desktop') await clickWhen(p, '.summary .short button.more');
      else await until(p, '.dock-warn');
    },
  }),
  rn('run-new-amp', { fullPage: true, viewports: VP_ALL, setup: async (p) => (await until(p, 'input#amp'), await p.locator('.amp .switch').click(), park(p)) }),
  rn('run-new-amp-off', { search: 'scenario=no-tensor-cores', fullPage: true, viewports: VP_ALL, setup: waitPark('#amp-why') }),
  rn('run-new-cli-finetune', { fullPage: true, viewports: VP_ALL, setup: async (p) => (await until(p, 'input#name'), await pickArchN(p), await pickOption(p, 'select#weights', 'm_fast_n'), await p.locator('.amp .switch').click(), await p.locator('.summary details.cli > summary').click(), await p.locator('.summary details.cli').scrollIntoViewIfNeeded(), park(p, 1000)) }),
  rn('run-new-estimate-updating', { viewports: VP_DLM, setup: async (p) => (await until(p, 'input#name'), await p.clock.runFor(1000), await until(p, '.summary .est-how summary'), await pickArchN(p), await until(p, '.est-how.stale'), park(p)) }),
  rn('run-new-published', { fullPage: true, viewports: VP_ALL, setup: async (p) => { await until(p, 'input#name'); await pickOption(p, 'select#weights', 'folo-n'); await until(p, '.a-from'); if (await p.locator('.summary details.cli > summary').isVisible()) await p.locator('.summary details.cli > summary').click(); await park(p, 1000); } }),
  rn('run-new-amp-refused', { search: 'scenario=amp-refused', fullPage: true, viewports: VP_ALL, setup: async (p) => (await until(p, 'input#amp'), await p.locator('.amp .switch').click(), await p.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit()), await until(p, '#amp-why'), park(p, 1000)) }),
  rn('run-new-e2e', { fullPage: true, viewports: VP_ALL, setup: async (p) => (await clickWhen(p, '#sec-train details.advanced > summary'), await p.locator('.switch:has(#head)').click(), await p.locator('.summary details.cli > summary').click(), park(p)) }),
  rn('run-new-steps', { fullPage: false, viewports: ['desktop', 'laptop'], setup: async (p) => (await clickWhen(p, '.summary button.steps'), await park(p), p.clock.runFor(300)) }),
  rn('run-new-device-dock', { search: 'scenario=gpu-unplugged', fullPage: false, viewports: VP_TM, setup: async (p) => (await unplugGpu(p), await p.evaluate(() => window.scrollTo(0, 0)), until(p, '#dock-why')) }),
  rn('run-new-focus-mosaic', { fullPage: true, themes: ['dark', 'light'], viewports: ['desktop', 'laptop'], setup: async (p) => (await clickWhen(p, '.aug-toggle'), await p.locator('#sec-aug input[type="range"]').first().focus(), await until(p, '.aug-row.focused'), p.clock.runFor(500)) }),
  rn('run-new-compare-sizes', { fullPage: true, viewports: VP_M, setup: (p) => clickWhen(p, 'details.a-compare > summary') }),
  rn('run-new-estimate', { fullPage: false, viewports: VP_ALL, setup: (p, { vp }) => openEstimate(p, vp, true) }),
  rn('run-new-reference', { search: 'scenario=no-throughput', fullPage: false, viewports: VP_ALL, setup: (p, { vp }) => openEstimate(p, vp, false) }),
  rn('run-new-summary', { fullPage: false, viewports: VP_TM, setup: async (p) => (await clickWhen(p, '.dock-est'), dlg(p).waitFor()) }),
  rn('run-new-summary-steps', { fullPage: false, viewports: VP_TM, setup: async (p) => (await clickWhen(p, '.dock-est'), await dlg(p, 'button.steps').click(), p.clock.runFor(300)) }),
  rn('run-new-dock', { fullPage: false, viewports: ['tablet'], setup: wait('.dock-est') }),
  rn('run-new-aug-open', { themes: ['dark'], viewports: ['laptop'], setup: (p) => clickWhen(p, '.aug-toggle') }),
  rn('run-new-focus-field', { fullPage: false, viewports: VP_DM, setup: (p) => focusViaTab(p, 'input#name') }),
  rn('run-new-focus-select', { fullPage: false, viewports: VP_D, setup: async (p) => (await focusViaTab(p, 'select#weights'), p.evaluate(() => window.scrollTo(0, 0))) }),
  rn('run-new-cloud', { fullPage: true, viewports: VP_ALL, setup: async (p) => (await pickOption(p, 'select#runon', 'cc_4d2a'), await until(p, '#offer-hint'), await until(p, '.summary .cost-note'), park(p, 1000)) }),
];

const cmp = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => sc(name, '/runs/compare?ids=run_7d1e,run_c19a,run_5be3,run_a2f0', extra);
/** @type {Scene[]} */
export const runCompareScenes = [
  cmp('run-compare', { viewports: VP_ALL_S }),
  cmp('run-compare-stale', { search: 'scenario=stale-lists', viewports: ['small', 'tablet'], setup: waitPark('.callout button') }),
  cmp('run-compare-axis-info', { fullPage: false, viewports: VP_M, setup: async (p) => (await until(p, '.chip .key'), await btnClick(p, 'About the progress axis'), park(p)) }),
  cmp('run-compare-yaxis-phone', { viewports: VP_M, setup: async (p) => (await until(p, '.chip .key'), await p.locator('details.about > summary').click(), await p.locator('.about-axis').getByRole('radio', { name: 'Fit' }).click(), park(p)) }),
  cmp('run-compare-epoch', { fullPage: false, viewports: VP_DTM, setup: async (p, { vp }) => (await until(p, '.chip .key'), vp === 'mobile' ? await p.getByRole('combobox', { name: 'X axis' }).selectOption('epoch') : await p.getByRole('radio', { name: 'By epoch' }).click(), park(p)) }),
  cmp('run-compare-pinned', { fullPage: false, viewports: VP_DM, setup: async (p) => (await until(p, '.chip .key'), await p.locator('.chip .key').nth(3).click(), park(p)) }),
  cmp('run-compare-edit', { fullPage: false, viewports: VP_M, setup: async (p) => (await clickWhen(p, 'button.manage'), await dlg(p).waitFor(), p.clock.runFor(500)) }),
  cmp('run-compare-baseline-phone', { viewports: VP_M, fullPage: true, setup: async (p) => (await until(p, '#cmp-table .pair'), await btnClick(p, 'Next run'), await p.locator('#cmp-table .set-base').click(), await p.locator('.chip .key').nth(3).click(), park(p)) }),
  cmp('run-compare-pair-phone', { viewports: VP_M, fullPage: true, setup: async (p) => (await until(p, '#cmp-table .pair'), await btnClick(p, 'Next run'), park(p)) }),
  cmp('run-compare-pair-sticky', { viewports: VP_M, fullPage: false, keepScroll: true, setup: async (p) => (await until(p, '#cmp-table .pair'), await p.evaluate(() => { const rows = document.querySelectorAll('#cmp-table tbody tr'); rows[Math.min(6, rows.length - 1)]?.scrollIntoView({ block: 'center' }); }), park(p)) }),
  cmp('run-compare-empty', { path: '/runs/compare', viewports: VP_DLM }),
  cmp('run-compare-short-mosaic', { path: '/runs/compare?ids=run_f15c,run_c19a', fullPage: true, viewports: VP_ALL, setup: waitPark('td.cfg') }),
  cmp('chart-touch-hint', { fullPage: false, touch: false, viewports: VP_M, setup: async (p) => (await enableTouch(p), until(p, '.chips-head .at.hint')) }),
];
