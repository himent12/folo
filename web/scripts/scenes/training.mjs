// Training & overview scenes: Overview, Runs list & detail, New run, and Compare runs.
import { btnClick, clickPark, clickUntil, clickWhen, dlg, enableTouch, fp, mapRows, nf, park, pickOption, tabClick, tabTo, until, VP, wait, waitPark } from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const overviewScenes = mapRows([
  ['overview', '/', VP.wide, { advance: 4000 }],
  ['overview-all-epochs', '/', VP.dm, { advance: 4000, setup: clickUntil('.live [aria-label="Chart range"] button:last-child', '.live [aria-label="Chart range"] button:last-child[aria-checked="true"]') }],
  ['overview-example', '/', VP.allS, { search: 'scenario=empty', setup: async (p) => (await until(p, 'figure [data-box]'), await clickWhen(p, 'figure .switch'), await p.locator('figure [data-box]').first().waitFor({ state: 'detached', timeout: 3000 }), park(p)) }],
  ['overview-train-split', '/', VP.all, { search: 'scenario=train-split' }], ['overview-cloud-upload', '/', VP.all, nf({ search: 'scenario=cloud-upload', advance: 4000 })],
]);

const scrollLoss = async (/** @type {Page} */ p) => (await p.locator('#chart-loss .legend').waitFor(), p.locator('#chart-loss').scrollIntoViewIfNeeded());
const openCloudTab = async (/** @type {Page} */ p, /** @type {string} */ vp, tabSel = '[role="tab"]:has-text("Cloud")') => {
  if (vp !== 'mobile' && vp !== 'small') await until(p, '#cloud dd'); else (await until(p, tabSel), await tabClick(p, 'Cloud'));
  await park(p);
};
const selectPhoneRuns = async (/** @type {Page} */ p, /** @type {number[]} */ idxs) => {
  await until(p, '.rows li'); await btnClick(p, 'Select to compare');
  for (const i of idxs) await p.locator('.rows li .r-check').nth(i).click();
};
const openRunConfig = (/** @type {Page} */ p, /** @type {string} */ vp) => (vp !== 'mobile' ? until(p, '#config dd') : tabClick(p, 'Config', false));

/** @type {Scene[]} */
export const runScenes = mapRows([
  ['runs', '/runs', VP.dlm], ['run-live', '/runs/run_7d1e', VP.all, { advance: 4000 }],
  ['run-loss', '/runs/run_c19a', VP.all, nf(async (p) => (await scrollLoss(p), await park(p), p.clock.runFor(500)))],
  ['run-loss-terms', '/runs/run_c19a', VP.dm, nf(async (p) => (await scrollLoss(p), await p.clock.runFor(500), await btnClick(p, 'What the loss terms mean'), await park(p), p.clock.runFor(300)))],
  ['run-live-phone-classes', '/runs/run_7d1e', VP.m, fp(async (p) => (await tabClick(p, 'Classes'), park(p)), { advance: 4000 })],
  ['run-failed', '/runs/run_a2f0', VP.all], ['run-failed-report', '/runs/run_a2f0', VP.dlm, nf(clickPark('button.c-more'))],
  ['run-samples', '/runs/run_c19a', VP.all, nf(async (p) => (await until(p, '#samples .cell'), await p.getByLabel('Sort samples', { exact: true }).selectOption('worst'), await p.locator('#samples').scrollIntoViewIfNeeded(), park(p)))],
  ['run-completed', '/runs/run_c19a', VP.dlm], ['run-train-split', '/runs/run_m1n1', VP.dlm, { search: 'scenario=train-split' }],
  ['run-queued', '/runs/run_q4n2', VP.all], ['run-queued-second', '/runs/run_q7c5', VP.all, wait('.callout button')],
  ['run-queued-menu', '/runs/run_q7c5', VP.dm, nf(clickPark('button[aria-label="More run actions"]:visible'))],
  ['run-config-resolved', '/runs/run_c19a', VP.all, fp(async (p, { vp }) => (await openRunConfig(p, vp), await p.locator('#config').scrollIntoViewIfNeeded(), park(p)))],
  ['run-cli', '/runs/run_c19a', VP.all, fp(async (p, { vp }) => (vp === 'mobile' && (await tabClick(p, 'Config', false)), await until(p, '#config .cli pre.line'), park(p)))],
  ['run-short-mosaic', '/runs/run_f15c', VP.all, fp(async (p, { vp }) => { await openRunConfig(p, vp); const f = p.locator('#config details > summary'); if (await f.isVisible()) await f.click(); await park(p); })],
  ['run-header-amp-head', '/runs/run_f15c', VP.all, nf(waitPark('.kpis .tile .value'))], ['run-short-warning', '/runs/run_s5q1', VP.all, { search: 'scenario=short-run' }],
  ['run-phone-logs', '/runs/run_7d1e', VP.m, nf(async (p) => (await tabClick(p, 'Logs'), park(p)), { advance: 4000 })],
  ['run-phone-pr', '/runs/run_c19a', VP.m, nf(async (p) => (await tabClick(p, 'P / R'), await p.locator('#chart-pr .legend').waitFor(), await p.locator('.phone-pick').scrollIntoViewIfNeeded(), park(p)), { keepScroll: true })],
  ['chart-throughput', '/runs/run_7d1e', VP.dm, nf(async (p, { vp }) => (vp === 'mobile' && (await tabClick(p, 'LR')), await p.locator('#chart-lr').getByText('Throughput', { exact: true }).click(), await p.locator('#chart-lr .legend').waitFor(), await p.locator(vp === 'mobile' ? '.phone-pick' : '#chart-lr').scrollIntoViewIfNeeded(), park(p)), { advance: 4000, keepScroll: true })],
  ['chart-key-hint', '/runs/run_c19a', ['desktop', 'tablet'], nf(async (p) => { const svg = p.locator('#chart-map svg[aria-roledescription="chart"]').first(); await svg.scrollIntoViewIfNeeded(); await p.keyboard.press('Tab'); await svg.focus(); await p.locator('#chart-map .legend .note.hint').waitFor({ state: 'visible', timeout: 3000 }); })],
  ['run-loss-options', '/runs/run_c19a', VP.dm, nf(async (p) => (await scrollLoss(p), await p.locator('#chart-loss button.trigger').click(), p.clock.runFor(500)))],
  ['runs-queue-menu', '/runs', VP.all, nf(clickPark('button[aria-label="Queue actions for fasteners-m"]:visible'))],
  ['runs-hover', '/runs', VP.d, nf(async (p) => (await until(p, 'tr[data-row]'), p.locator('tr[data-row]').nth(1).hover()))],
  ['runs-selected', '/runs', ['desktop', 'laptop', 'tablet'], nf(clickPark('tr[data-row] .check label'))],
  ['runs-keyboard', '/runs', VP.d, nf(async (p) => { await until(p, 'tr[data-row]'); for (const k of ['j', 'j', 'x', 'j', 'x']) await p.keyboard.press(k); })],
  ['run-stop-dialog', '/runs/run_7d1e', VP.dm, nf((p) => btnClick(p, 'Stop'), { themes: ['light'] })],
  ['chart-hover', '/runs/run_c19a', VP.d, nf(async (p) => {
    const svg = p.locator('#chart-map svg[aria-roledescription="chart"]').first(); await svg.scrollIntoViewIfNeeded();
    const box = await svg.boundingBox(); if (!box) throw new Error('chart-hover: no chart');
    await p.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.45);
    for (const id of ['#chart-map', '#chart-lr']) await p.locator(`${id} .legend .note.at`).waitFor({ state: 'visible', timeout: 3000 });
  }, { themes: ['dark'] })],
  ['runs-selected-phone', '/runs', VP.m, nf(async (p) => (await selectPhoneRuns(p, [1]), park(p)))],
  ['runs-selected-four', '/runs', VP.dm, nf(async (p, { vp }) => { if (vp === 'mobile') await selectPhoneRuns(p, [0, 1, 2, 3]); else { await until(p, 'tr[data-row]'); for (let i = 0; i < 4; i++) await p.locator('tr[data-row] .check label').nth(i).click(); } await park(p); })],
  ['runs-compare-phone', '/runs', VP.ms, nf((p) => selectPhoneRuns(p, [1, 2]))],
  ['run-cloud-upload', '/runs/run_c9e4', VP.allS, fp(waitPark('#cloud .xfer:visible'), { search: 'scenario=cloud-upload' })],
  ['runs-cloud-upload', '/runs', VP.dtm, nf(waitPark('a[href$="/runs/run_c9e4"]:visible'), { search: 'scenario=cloud-upload' })],
  ['run-cloud-training', '/runs/run_c7b1', VP.all, fp((p, { vp }) => openCloudTab(p, vp, '[role="tab"][data-value="cloud"], [role="tab"]:has-text("Cloud")'), { search: 'scenario=cloud-training' })],
  ['run-cloud-done', '/runs/run_c3d5', VP.allS, fp((p, { vp }) => openCloudTab(p, vp))],
]);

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

/** @type {Scene[]} */
export const runNewScenes = mapRows([
  ['run-new', '', VP.all],
  ['run-new-oom-retry', '/runs/run_a2f0', VP.all, async (p) => (await clickWhen(p, 'a.btn.primary:has-text("Review with")'), await until(p, '.oom-note'), await until(p, '.summary .est-how > summary'), park(p, 500))],
  ['run-new-oom-still-over', '?from=run_a2f0&batch=16', VP.dm, wait('.start .btn.primary:has-text("Use batch")')],
  ['run-new-device-not-found', '', VP.dlm, fp(unplugGpu, { search: 'scenario=gpu-unplugged' })],
  ['run-new-device-details', '', ['laptop'], nf(async (p) => (await unplugGpu(p), await p.locator('.dev-detail summary').click(), p.locator('#device').scrollIntoViewIfNeeded()), { search: 'scenario=gpu-unplugged' })],
  ['run-new-short', '?dataset=ds_shapes', VP.all, nf(async (p, { vp }) => {
    await until(p, 'input#epochs');
    await (vp === 'mobile' ? p.locator('#arch-pick [role="radio"]', { hasText: 'N' }) : p.locator('label.arch', { hasText: 'folo-n' })).click();
    await p.locator('#batch [role="radio"]', { hasText: '32' }).click(); await p.locator('input#epochs').fill('5'); await park(p);
    if (vp === 'mobile') (await p.locator('.dock-est').click(), await dlg(p).waitFor());
    else if (vp === 'laptop') (await until(p, '.summary .short'), await p.locator('.summary .short').scrollIntoViewIfNeeded());
    else if (vp === 'desktop') await clickWhen(p, '.summary .short button.more');
    else await until(p, '.dock-warn');
  })],
  ['run-new-amp', '', VP.all, fp(async (p) => (await until(p, 'input#amp'), await p.locator('.amp .switch').click(), park(p)))],
  ['run-new-amp-off', '', VP.all, fp(waitPark('#amp-why'), { search: 'scenario=no-tensor-cores' })],
  ['run-new-cli-finetune', '', VP.all, fp(async (p) => (await until(p, 'input#name'), await pickArchN(p), await pickOption(p, 'select#weights', 'm_fast_n'), await p.locator('.amp .switch').click(), await p.locator('.summary details.cli > summary').click(), await p.locator('.summary details.cli').scrollIntoViewIfNeeded(), park(p, 1000)))],
  ['run-new-estimate-updating', '', VP.dlm, async (p) => (await until(p, 'input#name'), await p.clock.runFor(1000), await until(p, '.summary .est-how summary'), await pickArchN(p), await until(p, '.est-how.stale'), park(p))],
  ['run-new-published', '', VP.all, fp(async (p) => { await until(p, 'input#name'); await pickOption(p, 'select#weights', 'folo-n'); await until(p, '.a-from'); if (await p.locator('.summary details.cli > summary').isVisible()) await p.locator('.summary details.cli > summary').click(); await park(p, 1000); })],
  ['run-new-amp-refused', '', VP.all, fp(async (p) => (await until(p, 'input#amp'), await p.locator('.amp .switch').click(), await p.locator('form.layout').evaluate((f) => /** @type {HTMLFormElement} */ (f).requestSubmit()), await until(p, '#amp-why'), park(p, 1000)), { search: 'scenario=amp-refused' })],
  ['run-new-e2e', '', VP.all, fp(async (p) => (await clickWhen(p, '#sec-train details.advanced > summary'), await p.locator('.switch:has(#head)').click(), await p.locator('.summary details.cli > summary').click(), park(p)))],
  ['run-new-steps', '', ['desktop', 'laptop'], nf(async (p) => (await clickWhen(p, '.summary button.steps'), await park(p), p.clock.runFor(300)))],
  ['run-new-device-dock', '', VP.tm, nf(async (p) => (await unplugGpu(p), await p.evaluate(() => window.scrollTo(0, 0)), until(p, '#dock-why')), { search: 'scenario=gpu-unplugged' })],
  ['run-new-focus-mosaic', '', ['desktop', 'laptop'], fp(async (p) => (await clickWhen(p, '.aug-toggle'), await p.locator('#sec-aug input[type="range"]').first().focus(), await until(p, '.aug-row.focused'), p.clock.runFor(500)), { themes: ['dark', 'light'] })],
  ['run-new-compare-sizes', '', VP.m, fp((p) => clickWhen(p, 'details.a-compare > summary'))],
  ['run-new-estimate', '', VP.all, nf((p, { vp }) => openEstimate(p, vp, true))], ['run-new-reference', '', VP.all, nf((p, { vp }) => openEstimate(p, vp, false), { search: 'scenario=no-throughput' })],
  ['run-new-summary', '', VP.tm, nf(async (p) => (await clickWhen(p, '.dock-est'), dlg(p).waitFor()))], ['run-new-summary-steps', '', VP.tm, nf(async (p) => (await clickWhen(p, '.dock-est'), await dlg(p, 'button.steps').click(), p.clock.runFor(300)))],
  ['run-new-dock', '', ['tablet'], nf(wait('.dock-est'))], ['run-new-aug-open', '', ['laptop'], { themes: ['dark'], setup: (p) => clickWhen(p, '.aug-toggle') }],
  ['run-new-focus-field', '', VP.dm, nf((p) => focusViaTab(p, 'input#name'))],
  ['run-new-focus-select', '', VP.d, nf(async (p) => (await focusViaTab(p, 'select#weights'), p.evaluate(() => window.scrollTo(0, 0))))],
  ['run-new-cloud', '', VP.all, fp(async (p) => (await pickOption(p, 'select#runon', 'cc_4d2a'), await until(p, '#offer-hint'), await until(p, '.summary .cost-note'), park(p, 1000)))],
], '/runs/new');

/** @type {Scene[]} */
export const runCompareScenes = mapRows([
  ['run-compare', '', VP.allS], ['run-compare-stale', '', ['small', 'tablet'], { search: 'scenario=stale-lists', setup: waitPark('.callout button') }],
  ['run-compare-axis-info', '', VP.m, nf(async (p) => (await until(p, '.chip .key'), await btnClick(p, 'About the progress axis'), park(p)))],
  ['run-compare-yaxis-phone', '', VP.m, async (p) => (await until(p, '.chip .key'), await p.locator('details.about > summary').click(), await p.locator('.about-axis').getByRole('radio', { name: 'Fit' }).click(), park(p))],
  ['run-compare-epoch', '', VP.dtm, nf(async (p, { vp }) => (await until(p, '.chip .key'), vp === 'mobile' ? await p.getByRole('combobox', { name: 'X axis' }).selectOption('epoch') : await p.getByRole('radio', { name: 'By epoch' }).click(), park(p)))],
  ['run-compare-pinned', '', VP.dm, nf(async (p) => (await until(p, '.chip .key'), await p.locator('.chip .key').nth(3).click(), park(p)))],
  ['run-compare-edit', '', VP.m, nf(async (p) => (await clickWhen(p, 'button.manage'), await dlg(p).waitFor(), p.clock.runFor(500)))],
  ['run-compare-baseline-phone', '', VP.m, fp(async (p) => (await until(p, '#cmp-table .pair'), await btnClick(p, 'Next run'), await p.locator('#cmp-table .set-base').click(), await p.locator('.chip .key').nth(3).click(), park(p)))],
  ['run-compare-pair-phone', '', VP.m, fp(async (p) => (await until(p, '#cmp-table .pair'), await btnClick(p, 'Next run'), park(p)))],
  ['run-compare-pair-sticky', '', VP.m, nf(async (p) => (await until(p, '#cmp-table .pair'), await p.evaluate(() => { const rows = document.querySelectorAll('#cmp-table tbody tr'); rows[Math.min(6, rows.length - 1)]?.scrollIntoView({ block: 'center' }); }), park(p)), { keepScroll: true })],
  ['run-compare-empty', '/runs/compare', VP.dlm], ['run-compare-short-mosaic', '/runs/compare?ids=run_f15c,run_c19a', VP.all, fp(waitPark('td.cfg'))],
  ['chart-touch-hint', '', VP.m, nf(async (p) => (await enableTouch(p), until(p, '.chips-head .at.hint')), { touch: false })],
], '/runs/compare?ids=run_7d1e,run_c19a,run_5be3,run_a2f0');
