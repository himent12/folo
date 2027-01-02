// App scenes: Playground, Settings, app chrome (shell), and server scenario states.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { btnClick, clickUntil, clickWhen, dlg, enableTouch, fp, mapRows, nf, park, sc, until, VP, waitPark } from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */

const designDir = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..', '..', 'design');
const pgResult = async (/** @type {Page} */ p) => (await clickWhen(p, 'button.sample'), await park(p), await until(p, '#pg-panel tbody tr'), p.clock.runFor(500));
const openConnect = (/** @type {Page} */ p) => clickWhen(p, '#cloud header .btn');
const jsonFile = (/** @type {string} */ name, /** @type {unknown} */ obj) => ({ name, mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(obj)) });

/** @type {Scene[]} */
export const playgroundScenes = mapRows([
  ['playground-empty', '/playground', VP.all, async (p, { vp }) => (vp === 'mobile' && (await enableTouch(p)), until(p, 'button.sample'))],
  ['playground-oom', '/playground?model=m_shapes_s', VP.all, { search: 'scenario=oom', setup: async (p) => (await clickWhen(p, 'button.sample'), await park(p), await until(p, '.notice .err'), p.clock.runFor(6000)) }],
  ['playground-result', '', VP.wide, pgResult],
  .../** @type {[string, string, string][]} */ ([['side', '', '[data-compare-view="side-by-side"]'], ['split', '&view=split', '[data-compare-view="split"] .split-divider']]).map(
    ([kind, q, sel]) => /** @type {import('./drive.mjs').SceneRow} */ ([`playground-compare-${kind}`, `/playground?model=m_hard_s&compare=1&modelB=m_shapes_n${q}`, VP.all, async (p) => (await pgResult(p), await until(p, sel), p.clock.runFor(500))]),
  ),
  ['playground-no-webgpu', '', VP.all, nf(async (p) => (await p.addInitScript(() => delete (/** @type {any} */ (Navigator.prototype)).gpu), await p.reload({ waitUntil: 'networkidle' }), await p.clock.runFor(2000), until(p, '.vbar-note')))],
  ['playground-no-wasm', '', VP.all, nf(async (p) => (await until(p, '.model-pick'), await park(p), p.clock.runFor(800)), { search: 'scenario=no-wasm' })],
  ['playground-selected', '', VP.dlm, async (p) => (await pgResult(p), await p.locator('#pg-panel tbody tr').nth(2).click(), await park(p), p.evaluate(() => window.scrollTo(0, 0)))],
  ['playground-thresholds', '', VP.m, async (p) => (await pgResult(p), await btnClick(p, 'Thresholds'), p.locator('#pg-more').waitFor())],
  ['playground-more-tablet', '', ['tablet'], nf(async (p) => (await pgResult(p), await btnClick(p, 'More settings'), await p.locator('#pg-more').waitFor(), p.clock.runFor(500)))],
  ['playground-discs', '', VP.m, fp(async (p) => { await pgResult(p); for (const s of await p.locator('details.disc > summary').all()) await s.click(); })],
  ['playground-json', '', VP.dlm, async (p) => (await pgResult(p), await p.locator('#pg-json').click(), until(p, '#pg-panel pre'))],
  ['playground-webcam-fallback', '', VP.dm, nf(clickUntil('button:has-text("Live camera")', '[data-live-media="webcam"] [role="alert"]', 400))],
  ['playground-picker', '/playground', undefined, nf(async (p) => (await clickWhen(p, 'button:has-text("Pick from a dataset")'), await until(p, 'dialog[open] button.thumb'), p.clock.runFor(1000)), { themes: ['dark'] })],
], '/playground?model=m_hard_s');

/** @type {Scene[]} */
export const settingsScenes = mapRows([
  ['settings', '', VP.all],
  ['settings-connection-details', '', VP.dm, nf(async (p) => (await p.locator('details.tech summary').click(), park(p)))],
  .../** @type {[string, string][]} */ ([['settings-system', ''], ['settings-system-tc-off', 'scenario=tensor-cores-off'], ['settings-system-no-tc', 'scenario=no-tensor-cores']]).map(
    ([name, search]) => /** @type {import('./drive.mjs').SceneRow} */ ([name, '?section=system', VP.all, fp(waitPark('#system'), { search })]),
  ),
  ['settings-appearance-custom', '?section=appearance', VP.dm, {
    themes: ['dark'],
    setup: async (p) => (await until(p, '#appearance'), await p.locator('#appearance input[type="file"]').setInputFiles([{ name: 'night-shift.json', mimeType: 'application/json', buffer: readFileSync(resolve(designDir, 'themes', 'night-shift.json')) }, jsonFile('typo.json', { folo_theme: 1, id: 'typo', name: 'Typo', mode: 'dark', color: { bg: { ap: '#000000' } } })]), await until(p, '#appearance ul.themes li'), await p.locator('#appearance-dark').selectOption('night-shift'), park(p)),
  }],
  ['settings-appearance-long-names', '?section=appearance', VP.dms, fp(async (p) => (await until(p, '#appearance'), await p.locator('#appearance input[type="file"]').setInputFiles([jsonFile(`${'w'.repeat(40)}.json`, { folo_theme: 1, id: 'w'.repeat(40), name: 'W'.repeat(40), mode: 'dark' }), jsonFile('emoji.json', { folo_theme: 1, id: 'emoji', name: '🌈'.repeat(40), mode: 'dark' })]), await until(p, '#appearance ul.themes li + li'), park(p)), { themes: ['dark'] })],
  ['settings-gpu-pool', '?section=system', VP.all, fp(waitPark('#system .pool'))],
  ['settings-system-report', '?section=system', VP.dm, fp(async (p) => (await until(p, '#system'), await p.locator('#system details.report summary').click(), park(p)), { search: 'scenario=no-tensor-cores' })],
  ['settings-throughput', '?section=throughput', VP.all, fp(waitPark('.tp-row'))],
  ['settings-throughput-inference', '?section=throughput', VP.dm, fp(async (p) => (await until(p, '.tp-row'), await p.locator('#throughput [role="radio"]', { hasText: 'Inference' }).click(), park(p)))],
  ['settings-measuring', '?section=throughput', VP.dm, fp(async (p) => (await until(p, '.tp-row'), await btnClick(p, 'Measure now'), park(p, 1100)))],
  ['settings-cloud', '?section=cloud', VP.allS, fp(waitPark('#cloud-instances .st:visible'), { search: 'scenario=cloud-training' })],
  ['settings-cloud-empty', '?section=cloud', VP.dm, nf(waitPark('#cloud .empty'), { search: 'scenario=cloud-none' })],
  ['settings-cloud-trouble', '?section=cloud', VP.all, fp(waitPark('#cloud-instances .callout'), { search: 'scenario=cloud-trouble' })],
  .../** @type {[string, string | null][]} */ ([['settings-cloud-connect', null], ['settings-cloud-connect-colab', 'Google Colab'], ['settings-cloud-connect-remote', 'Remote FOLO server']]).map(
    ([name, radio]) => /** @type {import('./drive.mjs').SceneRow} */ ([name, '?section=cloud', VP.dtms, nf(async (p) => (await openConnect(p), radio && (await dlg(p).getByRole('radio', { name: radio }).click()), await dlg(p, 'input[type="password"]').waitFor(), park(p, 300)))]),
  ),
  ['settings-cloud-connect-rejected', '?section=cloud', VP.dm, nf(async (p) => (await openConnect(p), await dlg(p, 'input[type="password"]').fill('rpa_bad_0f3c9a71'), await dlg(p, 'button[type="submit"]').click(), await until(p, 'dialog[open] .msg.error'), park(p)))],
], '/settings');

/** @type {Scene[]} */
export const shellScenes = mapRows([
  ['toast-run-finished', '/models', VP.dm, nf(waitPark('text=finished training', 0, 12000), { search: 'scenario=finishing' })],
  ['palette-open', '/', VP.dm, nf(async (p) => (await p.keyboard.press('Control+k'), await p.keyboard.type('fas'), await until(p, '#palette-list [role=option]'), park(p)))],
  ['shortcuts-open', '/runs', ['desktop', 'laptop'], nf(async (p) => (await p.keyboard.press('Shift+?'), dlg(p).waitFor()))],
  ['not-found', '/nope', VP.dm],
  ['shortcuts-off', '/settings', VP.dm, nf(async (p) => (await p.getByRole('switch', { name: /Single-key shortcuts/ }).click({ force: true }), await btnClick(p, 'Show shortcuts'), dlg(p).waitFor()), { touch: false, themes: ['light'] })],
]);

/** @type {[string, string, string, (readonly import('../scenes.mjs').Viewport[])?, Partial<Scene>?][]} */
const STATE_ROWS = [
  ['datasets-empty', '/datasets', 'empty'], ['models-empty', '/models', 'empty'],
  ['models-error', '/models', 'error', VP.dlm], ['models-loading', '/models', 'loading', VP.dlm],
  ['overview-empty', '/', 'empty', VP.dm], ['overview-loading', '/', 'loading', VP.dlm], ['overview-error', '/', 'error', VP.dlm],
  ['overview-stale', '/', 'stale', VP.all, { advance: 125_000 }], ['overview-stale-lists', '/', 'stale-lists', VP.all, { advance: 125_000 }],
  ['runs-stale', '/runs', 'stale-lists', VP.dm, { advance: 125_000 }],
  ['runs-empty', '/runs', 'empty', VP.dm], ['runs-error', '/runs', 'error', VP.dlm], ['runs-loading', '/runs', 'loading', VP.dtm],
  ['datasets-loading', '/datasets', 'loading', VP.dtm], ['datasets-error', '/datasets', 'error', VP.dlm],
  ['datasets-error-why', '/datasets', 'error', VP.d, nf(async (p) => { await until(p, 'header .gate'); const box = await p.locator('main header .gate').first().boundingBox(); if (!box) throw new Error('datasets-error-why: no Add dataset'); await p.mouse.move(box.x + box.width / 2, box.y + box.height / 2); await p.clock.runFor(600); })],
  ['run-loading', '/runs/run_7d1e', 'loading', ['desktop', 'laptop'], { themes: ['dark'] }],
  ['label-jobs-empty', '/datasets/label', 'empty', VP.dm],
  ['bench-list-empty', '/benchmarks', 'empty', VP.dm], ['bench-list-loading', '/benchmarks', 'loading', VP.dm], ['bench-list-error', '/benchmarks', 'error', VP.dm],
  ['bench-board-loading', '/benchmarks/bn_3c90', 'loading', VP.dm], ['bench-board-error', '/benchmarks/bn_3c90', 'error', VP.dm],
];
/** @type {Scene[]} */
export const stateScenes = STATE_ROWS.map(([name, path, s, viewports, extra]) => sc(name, path, { search: `scenario=${s}`, ...(viewports ? { viewports } : {}), ...extra }));

/** @type {Scene[]} */
export const worldScenes = mapRows([
  ['world-playground', '/world', VP.all, waitPark('[data-world-tab="playground"] canvas', 300)],
  ['world-datasets', '/world?tab=datasets', VP.dm, waitPark('[data-episode-inspector]')],
  ['world-runs', '/world?tab=runs', VP.dm, waitPark('[data-world-run-detail]')],
  ['world-models', '/world?tab=models', VP.dm, waitPark('[data-world-eval-report]')],
  ['world-rl', '/world?tab=rl', VP.all, waitPark('[data-rl-report]')],
  ['world-unsupported', '/world', VP.dm, { search: 'scenario=no-world', setup: waitPark('.empty') }],
  ['rl-studio', '/rl', [...VP.allS, 'wide'], async (p) => (await clickWhen(p, '[data-base-model^="detect:"]'), waitPark('[data-rl-env-id]')(p))],
  ['rl-runs', '/rl?tab=runs', VP.allS, waitPark('[data-rl-tab="runs"] [data-rl-run-monitor] .sparks svg')],
  ['rl-policies', '/rl?tab=policies', VP.allS, waitPark('[data-rl-tab="policies"] tbody tr:not(.state)')],
]);
