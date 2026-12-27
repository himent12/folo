// App scenes: Playground, Settings, app chrome (shell), and server scenario states.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { btnClick, clickWhen, dlg, enableTouch, park, sc, until, VP_ALL, VP_ALL_S, VP_D, VP_DLM, VP_DM, VP_DMS, VP_DTM, VP_DTMS, VP_M, VP_WIDE, waitPark } from './drive.mjs';

/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */
/** @typedef {import('../scenes.mjs').Viewport} Viewport */

const designDir = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..', 'design');
const pgResult = async (/** @type {Page} */ p) => (await clickWhen(p, 'button.sample'), await park(p), await until(p, '#pg-panel tbody tr'), p.clock.runFor(500));
const openConnect = (/** @type {Page} */ p) => clickWhen(p, '#cloud header .btn');
const pg = (/** @type {string} */ name, /** @type {Partial<Scene>} */ extra = {}) => sc(name, '/playground?model=m_hard_s', extra);
const set = (/** @type {string} */ name, /** @type {string} */ sec, /** @type {Partial<Scene>} */ extra = {}) => sc(name, sec ? `/settings?section=${sec}` : '/settings', extra);

/** @type {Scene[]} */
export const playgroundScenes = [
  pg('playground-empty', { path: '/playground', viewports: VP_ALL, setup: async (p, { vp }) => (vp === 'mobile' && (await enableTouch(p)), until(p, 'button.sample')) }),
  pg('playground-oom', { path: '/playground?model=m_shapes_s', search: 'scenario=oom', viewports: VP_ALL, setup: async (p) => (await clickWhen(p, 'button.sample'), await park(p), await until(p, '.notice .err'), p.clock.runFor(6000)) }),
  pg('playground-result', { viewports: VP_WIDE, setup: pgResult }),
  .../** @type {[string, string, string][]} */ ([['side', '', '[data-compare-view="side-by-side"]'], ['split', '&view=split', '[data-compare-view="split"] .split-divider']]).map(
    ([kind, q, sel]) => pg(`playground-compare-${kind}`, { path: `/playground?model=m_hard_s&compare=1&modelB=m_shapes_n${q}`, viewports: VP_ALL, setup: async (p) => (await pgResult(p), await until(p, sel), p.clock.runFor(500)) }),
  ),
  pg('playground-no-webgpu', { fullPage: false, viewports: VP_ALL, setup: async (p) => (await p.addInitScript(() => delete (/** @type {any} */ (Navigator.prototype)).gpu), await p.reload({ waitUntil: 'networkidle' }), await p.clock.runFor(2000), until(p, '.vbar-note')) }),
  pg('playground-no-wasm', { search: 'scenario=no-wasm', fullPage: false, viewports: VP_ALL, setup: async (p) => (await until(p, '.model-pick'), await park(p), p.clock.runFor(800)) }),
  pg('playground-selected', { viewports: VP_DLM, setup: async (p) => (await pgResult(p), await p.locator('#pg-panel tbody tr').nth(2).click(), await park(p), p.evaluate(() => window.scrollTo(0, 0))) }),
  pg('playground-thresholds', { viewports: VP_M, setup: async (p) => (await pgResult(p), await btnClick(p, 'Thresholds'), p.locator('#pg-more').waitFor()) }),
  pg('playground-more-tablet', { viewports: ['tablet'], fullPage: false, setup: async (p) => (await pgResult(p), await btnClick(p, 'More settings'), await p.locator('#pg-more').waitFor(), p.clock.runFor(500)) }),
  pg('playground-discs', { viewports: VP_M, fullPage: true, setup: async (p) => { await pgResult(p); for (const s of await p.locator('details.disc > summary').all()) await s.click(); } }),
  pg('playground-json', { viewports: VP_DLM, setup: async (p) => (await pgResult(p), await p.locator('#pg-json').click(), until(p, '#pg-panel pre')) }),
  pg('playground-webcam-fallback', { fullPage: false, viewports: VP_DM, setup: async (p) => (await clickWhen(p, 'button:has-text("Live camera")'), await until(p, '[data-live-media="webcam"] [role="alert"]'), park(p, 400)) }),
  pg('playground-picker', { path: '/playground', fullPage: false, themes: ['dark'], setup: async (p) => (await clickWhen(p, 'button:has-text("Pick from a dataset")'), await until(p, 'dialog[open] button.thumb'), p.clock.runFor(1000)) }),
];

/** @type {Scene[]} */
export const settingsScenes = [
  set('settings', '', { viewports: VP_ALL }),
  set('settings-connection-details', '', { fullPage: false, viewports: VP_DM, setup: async (p) => (await p.locator('details.tech summary').click(), park(p)) }),
  .../** @type {[string, string][]} */ ([['settings-system', ''], ['settings-system-tc-off', 'scenario=tensor-cores-off'], ['settings-system-no-tc', 'scenario=no-tensor-cores']]).map(
    ([name, search]) => set(name, 'system', { search, fullPage: true, viewports: VP_ALL, setup: waitPark('#system') }),
  ),
  set('settings-appearance-custom', 'appearance', {
    themes: ['dark'], viewports: VP_DM,
    setup: async (p) => {
      await until(p, '#appearance');
      await p.locator('#appearance input[type="file"]').setInputFiles([
        { name: 'night-shift.json', mimeType: 'application/json', buffer: readFileSync(resolve(designDir, 'themes', 'night-shift.json')) },
        { name: 'typo.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ folo_theme: 1, id: 'typo', name: 'Typo', mode: 'dark', color: { bg: { ap: '#000000' } } })) },
      ]);
      await until(p, '#appearance ul.themes li'); await p.locator('#appearance-dark').selectOption('night-shift'); await park(p);
    },
  }),
  set('settings-appearance-long-names', 'appearance', {
    themes: ['dark'], fullPage: true, viewports: VP_DMS,
    setup: async (p) => {
      await until(p, '#appearance');
      const file = (/** @type {string} */ id, /** @type {string} */ name) => ({ name: `${id}.json`, mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ folo_theme: 1, id, name, mode: 'dark' })) });
      await p.locator('#appearance input[type="file"]').setInputFiles([file('w'.repeat(40), 'W'.repeat(40)), file('emoji', '🌈'.repeat(40))]);
      await until(p, '#appearance ul.themes li + li'); await park(p);
    },
  }),
  set('settings-gpu-pool', 'system', { fullPage: true, viewports: VP_ALL, setup: waitPark('#system .pool') }),
  set('settings-system-report', 'system', { search: 'scenario=no-tensor-cores', fullPage: true, viewports: VP_DM, setup: async (p) => (await until(p, '#system'), await p.locator('#system details.report summary').click(), park(p)) }),
  set('settings-throughput', 'throughput', { fullPage: true, viewports: VP_ALL, setup: waitPark('.tp-row') }),
  set('settings-throughput-inference', 'throughput', { fullPage: true, viewports: VP_DM, setup: async (p) => (await until(p, '.tp-row'), await p.locator('#throughput [role="radio"]', { hasText: 'Inference' }).click(), park(p)) }),
  set('settings-measuring', 'throughput', { fullPage: true, viewports: VP_DM, setup: async (p) => (await until(p, '.tp-row'), await btnClick(p, 'Measure now'), park(p, 1100)) }),
  set('settings-cloud', 'cloud', { search: 'scenario=cloud-training', fullPage: true, viewports: VP_ALL_S, setup: waitPark('#cloud-instances .st:visible') }),
  set('settings-cloud-empty', 'cloud', { search: 'scenario=cloud-none', fullPage: false, viewports: VP_DM, setup: waitPark('#cloud .empty') }),
  set('settings-cloud-trouble', 'cloud', { search: 'scenario=cloud-trouble', fullPage: true, viewports: VP_ALL, setup: waitPark('#cloud-instances .callout') }),
  .../** @type {[string, string | null][]} */ ([['settings-cloud-connect', null], ['settings-cloud-connect-colab', 'Google Colab'], ['settings-cloud-connect-remote', 'Remote FOLO server']]).map(
    ([name, radio]) => set(name, 'cloud', { fullPage: false, viewports: VP_DTMS, setup: async (p) => (await openConnect(p), radio && (await dlg(p).getByRole('radio', { name: radio }).click()), await dlg(p, 'input[type="password"]').waitFor(), park(p, 300)) }),
  ),
  set('settings-cloud-connect-rejected', 'cloud', { fullPage: false, viewports: VP_DM, setup: async (p) => (await openConnect(p), await dlg(p, 'input[type="password"]').fill('rpa_bad_0f3c9a71'), await dlg(p, 'button[type="submit"]').click(), await until(p, 'dialog[open] .msg.error'), park(p)) }),
];

/** @type {Scene[]} */
export const shellScenes = [
  sc('toast-run-finished', '/models', { search: 'scenario=finishing', fullPage: false, viewports: VP_DM, setup: waitPark('text=finished training', 0, 12000) }),
  sc('palette-open', '/', { fullPage: false, viewports: VP_DM, setup: async (p) => (await p.keyboard.press('Control+k'), await p.keyboard.type('fas'), await until(p, '#palette-list [role=option]'), park(p)) }),
  sc('shortcuts-open', '/runs', { fullPage: false, viewports: ['desktop', 'laptop'], setup: async (p) => (await p.keyboard.press('Shift+?'), dlg(p).waitFor()) }),
  sc('not-found', '/nope', { viewports: VP_DM }),
  sc('shortcuts-off', '/settings', { touch: false, fullPage: false, themes: ['light'], viewports: VP_DM, setup: async (p) => (await p.getByRole('switch', { name: /Single-key shortcuts/ }).click({ force: true }), await btnClick(p, 'Show shortcuts'), dlg(p).waitFor()) }),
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
  ['datasets-error-why', '/datasets', 'error', VP_D, { fullPage: false, setup: async (p) => { await until(p, 'header .gate'); const box = await p.locator('main header .gate').first().boundingBox(); if (!box) throw new Error('datasets-error-why: no Add dataset'); await p.mouse.move(box.x + box.width / 2, box.y + box.height / 2); await p.clock.runFor(600); } }],
  ['run-loading', '/runs/run_7d1e', 'loading', ['desktop', 'laptop'], { themes: ['dark'] }],
  ['label-jobs-empty', '/datasets/label', 'empty', VP_DM],
  ['bench-list-empty', '/benchmarks', 'empty', VP_DM], ['bench-list-loading', '/benchmarks', 'loading', VP_DM], ['bench-list-error', '/benchmarks', 'error', VP_DM],
  ['bench-board-loading', '/benchmarks/bn_3c90', 'loading', VP_DM], ['bench-board-error', '/benchmarks/bn_3c90', 'error', VP_DM],
];
/** @type {Scene[]} */
export const stateScenes = STATE_ROWS.map(([name, path, s, viewports, extra]) => sc(name, path, { search: `scenario=${s}`, ...(viewports ? { viewports } : {}), ...extra }));
