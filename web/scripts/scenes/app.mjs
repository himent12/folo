// App scenes: Playground, Settings, app chrome (shell), and server scenario states.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { btnClick, clickWhen, enableTouch, park, until, VP_ALL, VP_ALL_S, VP_D, VP_DLM, VP_DM, VP_DTM, VP_M, VP_WIDE, waitPark } from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */
/** @typedef {import('../scenes.mjs').Viewport} Viewport */

const designDir = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..', 'design');
const pgResult = async (/** @type {Page} */ page) => (await clickWhen(page, 'button.sample'), await park(page), await until(page, '#pg-panel tbody tr'), page.clock.runFor(500));
const openConnect = (/** @type {Page} */ page) => clickWhen(page, '#cloud header .btn');
const pg = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => /** @type {Scene} */ ({ name, path: '/playground?model=m_hard_s', ...extra });
const set = (/** @type {string} */ name, /** @type {string} */ sec, /** @type {Partial<Scene>} */ extra = {}) => /** @type {Scene} */ ({ name, path: sec ? `/settings?section=${sec}` : '/settings', ...extra });

/** @type {Scene[]} */
export const playgroundScenes = [
  pg('playground-empty', { path: '/playground', viewports: VP_ALL, setup: async (page, { vp }) => (vp === 'mobile' && (await enableTouch(page)), until(page, 'button.sample')) }),
  pg('playground-oom', { path: '/playground?model=m_shapes_s', search: 'scenario=oom', viewports: VP_ALL, setup: async (page) => (await clickWhen(page, 'button.sample'), await park(page), await until(page, '.notice .err'), page.clock.runFor(6000)) }),
  pg('playground-result', { viewports: VP_WIDE, setup: pgResult }),
  pg('playground-compare-side', { path: '/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', viewports: VP_ALL, setup: async (page) => (await pgResult(page), await until(page, '[data-compare-view="side-by-side"]'), page.clock.runFor(500)) }),
  pg('playground-compare-split', { path: '/playground?model=m_hard_s&compare=1&modelB=m_shapes_n&view=split', viewports: VP_ALL, setup: async (page) => (await pgResult(page), await until(page, '[data-compare-view="split"] .split-divider'), page.clock.runFor(500)) }),
  pg('playground-no-webgpu', { fullPage: false, viewports: VP_ALL, setup: async (page) => (await page.addInitScript(() => delete (/** @type {any} */ (Navigator.prototype)).gpu), await page.reload({ waitUntil: 'networkidle' }), await page.clock.runFor(2000), until(page, '.vbar-note')) }),
  pg('playground-no-wasm', { search: 'scenario=no-wasm', fullPage: false, viewports: VP_ALL, setup: async (page) => (await until(page, '.model-pick'), await park(page), page.clock.runFor(800)) }),
  pg('playground-selected', { viewports: VP_DLM, setup: async (page) => (await pgResult(page), await page.locator('#pg-panel tbody tr').nth(2).click(), await park(page), page.evaluate(() => window.scrollTo(0, 0))) }),
  pg('playground-thresholds', { viewports: VP_M, setup: async (page) => (await pgResult(page), await btnClick(page, 'Thresholds'), page.locator('#pg-more').waitFor()) }),
  pg('playground-more-tablet', { viewports: ['tablet'], fullPage: false, setup: async (page) => (await pgResult(page), await btnClick(page, 'More settings'), await page.locator('#pg-more').waitFor(), page.clock.runFor(500)) }),
  pg('playground-discs', { viewports: VP_M, fullPage: true, setup: async (page) => { await pgResult(page); for (const s of await page.locator('details.disc > summary').all()) await s.click(); } }),
  pg('playground-json', { viewports: VP_DLM, setup: async (page) => (await pgResult(page), await page.locator('#pg-json').click(), until(page, '#pg-panel pre')) }),
  pg('playground-webcam-fallback', { fullPage: false, viewports: VP_DM, setup: async (page) => (await clickWhen(page, 'button:has-text("Live camera")'), await until(page, '[data-live-media="webcam"] [role="alert"]'), park(page, 400)) }),
  pg('playground-picker', { path: '/playground', fullPage: false, themes: ['dark'], setup: async (page) => (await clickWhen(page, 'button:has-text("Pick from a dataset")'), await until(page, 'dialog[open] button.thumb'), page.clock.runFor(1000)) }),
];

/** @type {Scene[]} */
export const settingsScenes = [
  set('settings', '', { viewports: VP_ALL }),
  set('settings-connection-details', '', { fullPage: false, viewports: VP_DM, setup: async (page) => (await page.locator('details.tech summary').click(), park(page)) }),
  .../** @type {[string, string][]} */ ([['settings-system', ''], ['settings-system-tc-off', 'scenario=tensor-cores-off'], ['settings-system-no-tc', 'scenario=no-tensor-cores']]).map(
    ([name, search]) => set(name, 'system', { search, fullPage: true, viewports: VP_ALL, setup: waitPark('#system') }),
  ),
  set('settings-appearance-custom', 'appearance', {
    themes: ['dark'], viewports: VP_DM,
    setup: async (page) => {
      await until(page, '#appearance');
      await page.locator('#appearance input[type="file"]').setInputFiles([
        { name: 'night-shift.json', mimeType: 'application/json', buffer: readFileSync(resolve(designDir, 'themes', 'night-shift.json')) },
        { name: 'typo.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ folo_theme: 1, id: 'typo', name: 'Typo', mode: 'dark', color: { bg: { ap: '#000000' } } })) },
      ]);
      await until(page, '#appearance ul.themes li');
      await page.locator('#appearance-dark').selectOption('night-shift');
      await park(page);
    },
  }),
  set('settings-appearance-long-names', 'appearance', {
    themes: ['dark'], fullPage: true, viewports: ['desktop', 'mobile', 'small'],
    setup: async (page) => {
      await until(page, '#appearance');
      const file = (/** @type {string} */ id, /** @type {string} */ name) => ({ name: `${id}.json`, mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ folo_theme: 1, id, name, mode: 'dark' })) });
      await page.locator('#appearance input[type="file"]').setInputFiles([file('w'.repeat(40), 'W'.repeat(40)), file('emoji', '🌈'.repeat(40))]);
      await until(page, '#appearance ul.themes li + li');
      await park(page);
    },
  }),
  set('settings-gpu-pool', 'system', { fullPage: true, viewports: VP_ALL, setup: waitPark('#system .pool') }),
  set('settings-system-report', 'system', { search: 'scenario=no-tensor-cores', fullPage: true, viewports: VP_DM, setup: async (page) => (await until(page, '#system'), await page.locator('#system details.report summary').click(), park(page)) }),
  set('settings-throughput', 'throughput', { fullPage: true, viewports: VP_ALL, setup: waitPark('.tp-row') }),
  set('settings-throughput-inference', 'throughput', { fullPage: true, viewports: VP_DM, setup: async (page) => (await until(page, '.tp-row'), await page.locator('#throughput [role="radio"]', { hasText: 'Inference' }).click(), park(page)) }),
  set('settings-measuring', 'throughput', { fullPage: true, viewports: VP_DM, setup: async (page) => (await until(page, '.tp-row'), await btnClick(page, 'Measure now'), park(page, 1100)) }),
  set('settings-cloud', 'cloud', { search: 'scenario=cloud-training', fullPage: true, viewports: VP_ALL_S, setup: waitPark('#cloud-instances .st:visible') }),
  set('settings-cloud-empty', 'cloud', { search: 'scenario=cloud-none', fullPage: false, viewports: VP_DM, setup: waitPark('#cloud .empty') }),
  set('settings-cloud-trouble', 'cloud', { search: 'scenario=cloud-trouble', fullPage: true, viewports: VP_ALL, setup: waitPark('#cloud-instances .callout') }),
  set('settings-cloud-connect', 'cloud', { fullPage: false, viewports: ['desktop', 'tablet', 'mobile', 'small'], setup: async (page) => (await openConnect(page), await page.locator('dialog[open] input[type="password"]').waitFor(), park(page, 300)) }),
  set('settings-cloud-connect-colab', 'cloud', { fullPage: false, viewports: ['desktop', 'tablet', 'mobile', 'small'], setup: async (page) => (await openConnect(page), await page.locator('dialog[open]').getByRole('radio', { name: 'Google Colab' }).click(), await page.locator('dialog[open] input[type="password"]').waitFor(), park(page, 300)) }),
  set('settings-cloud-connect-remote', 'cloud', { fullPage: false, viewports: ['desktop', 'tablet', 'mobile', 'small'], setup: async (page) => (await openConnect(page), await page.locator('dialog[open]').getByRole('radio', { name: 'Remote FOLO server' }).click(), await page.locator('dialog[open] input[type="password"]').waitFor(), park(page, 300)) }),
  set('settings-cloud-connect-rejected', 'cloud', { fullPage: false, viewports: VP_DM, setup: async (page) => (await openConnect(page), await page.locator('dialog[open] input[type="password"]').fill('rpa_bad_0f3c9a71'), await page.locator('dialog[open] button[type="submit"]').click(), await until(page, 'dialog[open] .msg.error'), park(page)) }),
];

/** @type {Scene[]} */
export const shellScenes = [
  { name: 'toast-run-finished', path: '/models', search: 'scenario=finishing', fullPage: false, viewports: VP_DM, setup: waitPark('text=finished training', 0, 12000) },
  { name: 'palette-open', fullPage: false, path: '/', viewports: VP_DM, setup: async (page) => (await page.keyboard.press('Control+k'), await page.keyboard.type('fas'), await until(page, '#palette-list [role=option]'), park(page)) },
  { name: 'shortcuts-open', fullPage: false, path: '/runs', viewports: ['desktop', 'laptop'], setup: async (page) => (await page.keyboard.press('Shift+?'), page.locator('dialog[open]').waitFor()) },
  { name: 'not-found', path: '/nope', viewports: VP_DM },
  { name: 'shortcuts-off', touch: false, path: '/settings', fullPage: false, themes: ['light'], viewports: VP_DM, setup: async (page) => (await page.getByRole('switch', { name: /Single-key shortcuts/ }).click({ force: true }), await btnClick(page, 'Show shortcuts'), page.locator('dialog[open]').waitFor()) },
];

/** @type {[string, string, string, (readonly Viewport[])?, Partial<Scene>?][]} */
const STATE_ROWS = [
  ['datasets-empty', '/datasets', 'empty'], ['models-empty', '/models', 'empty'],
  ['models-error', '/models', 'error', VP_DLM], ['models-loading', '/models', 'loading', VP_DLM],
  ['overview-empty', '/', 'empty', VP_DM], ['overview-loading', '/', 'loading', VP_DLM], ['overview-error', '/', 'error', VP_DLM],
  ['overview-stale', '/', 'stale', VP_ALL, { advance: 125_000 }], ['overview-stale-lists', '/', 'stale-lists', VP_ALL, { advance: 125_000 }],
  ['runs-stale', '/runs', 'stale-lists', VP_DM, { advance: 125_000 }],
  ['runs-empty', '/runs', 'empty', VP_DM], ['runs-error', '/runs', 'error', VP_DLM], ['runs-loading', '/runs', 'loading', VP_DTM],
  ['datasets-loading', '/datasets', 'loading', VP_DTM], ['datasets-error', '/datasets', 'error', VP_DLM],
  ['datasets-error-why', '/datasets', 'error', VP_D, { fullPage: false, setup: async (page) => { await until(page, 'header .gate'); const box = await page.locator('main header .gate').first().boundingBox(); if (!box) throw new Error('datasets-error-why: no Add dataset'); await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2); await page.clock.runFor(600); } }],
  ['run-loading', '/runs/run_7d1e', 'loading', ['desktop', 'laptop'], { themes: ['dark'] }],
  ['label-jobs-empty', '/datasets/label', 'empty', VP_DM],
  ['bench-list-empty', '/benchmarks', 'empty', VP_DM], ['bench-list-loading', '/benchmarks', 'loading', VP_DM], ['bench-list-error', '/benchmarks', 'error', VP_DM],
  ['bench-board-loading', '/benchmarks/bn_3c90', 'loading', VP_DM], ['bench-board-error', '/benchmarks/bn_3c90', 'error', VP_DM],
];

/** @type {Scene[]} */
export const stateScenes = STATE_ROWS.map(([name, path, sc, viewports, extra]) => ({
  name, path, search: `scenario=${sc}`, ...(viewports ? { viewports } : {}), ...extra,
}));
