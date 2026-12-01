// Settings: Connection, Appearance (custom themes), System (tensor cores, GPU pool, report), Throughput, and Cloud.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { clickWhen, park, until, VP_ALL, VP_ALL_S, VP_DM } from './drive.mjs';

const designDir = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..', 'design');
const waitAndPark = (/** @type {string} */ sel) => async (/** @type {import('playwright-core').Page} */ page) => (await until(page, sel), park(page));
const openConnect = (/** @type {import('playwright-core').Page} */ page) => clickWhen(page, '#cloud header .btn');

/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const settingsScenes = [
  { name: 'settings', path: '/settings', viewports: VP_ALL },
  {
    name: 'settings-connection-details', path: '/settings', fullPage: false, viewports: VP_DM,
    setup: async (page) => (await page.locator('details.tech summary').click(), park(page)),
  },
  .../** @type {[string, string][]} */ ([
    ['settings-system', ''],
    ['settings-system-tc-off', 'scenario=tensor-cores-off'],
    ['settings-system-no-tc', 'scenario=no-tensor-cores'],
  ]).map(([name, search]) => /** @type {Scene} */ ({
    name, path: '/settings?section=system', search, fullPage: true, viewports: VP_ALL, setup: waitAndPark('#system'),
  })),
  {
    name: 'settings-appearance-custom', path: '/settings?section=appearance', themes: ['dark'], viewports: VP_DM,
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
  },
  {
    name: 'settings-appearance-long-names', path: '/settings?section=appearance', themes: ['dark'], fullPage: true, viewports: ['desktop', 'mobile', 'small'],
    setup: async (page) => {
      await until(page, '#appearance');
      const file = (/** @type {string} */ id, /** @type {string} */ name) => ({ name: `${id}.json`, mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ folo_theme: 1, id, name, mode: 'dark' })) });
      await page.locator('#appearance input[type="file"]').setInputFiles([file('w'.repeat(40), 'W'.repeat(40)), file('emoji', '🌈'.repeat(40))]);
      await until(page, '#appearance ul.themes li + li');
      await park(page);
    },
  },
  { name: 'settings-gpu-pool', path: '/settings?section=system', fullPage: true, viewports: VP_ALL, setup: waitAndPark('#system .pool') },
  {
    name: 'settings-system-report', path: '/settings?section=system', search: 'scenario=no-tensor-cores', fullPage: true, viewports: VP_DM,
    setup: async (page) => (await until(page, '#system'), await page.locator('#system details.report summary').click(), park(page)),
  },
  { name: 'settings-throughput', path: '/settings?section=throughput', fullPage: true, viewports: VP_ALL, setup: waitAndPark('.tp-row') },
  {
    name: 'settings-throughput-inference', path: '/settings?section=throughput', fullPage: true, viewports: VP_DM,
    setup: async (page) => (await until(page, '.tp-row'), await page.locator('#throughput [role="radio"]', { hasText: 'Inference' }).click(), park(page)),
  },
  {
    name: 'settings-measuring', path: '/settings?section=throughput', fullPage: true, viewports: VP_DM,
    setup: async (page) => (await until(page, '.tp-row'), await page.getByRole('button', { name: 'Measure now' }).click(), park(page, 1100)),
  },
  { name: 'settings-cloud', path: '/settings?section=cloud', search: 'scenario=cloud-training', fullPage: true, viewports: VP_ALL_S, setup: waitAndPark('#cloud-instances .st:visible') },
  { name: 'settings-cloud-empty', path: '/settings?section=cloud', search: 'scenario=cloud-none', fullPage: false, viewports: VP_DM, setup: waitAndPark('#cloud .empty') },
  { name: 'settings-cloud-trouble', path: '/settings?section=cloud', search: 'scenario=cloud-trouble', fullPage: true, viewports: VP_ALL, setup: waitAndPark('#cloud-instances .callout') },
  {
    name: 'settings-cloud-connect', path: '/settings?section=cloud', fullPage: false, viewports: ['desktop', 'tablet', 'mobile', 'small'],
    setup: async (page) => (await openConnect(page), await page.locator('dialog[open] input[type="password"]').waitFor(), park(page, 300)),
  },
  {
    name: 'settings-cloud-connect-remote', path: '/settings?section=cloud', fullPage: false, viewports: ['desktop', 'tablet', 'mobile', 'small'],
    setup: async (page) => {
      await openConnect(page);
      await page.locator('dialog[open]').getByRole('radio', { name: 'Remote FOLO server' }).click();
      await page.locator('dialog[open] input[type="password"]').waitFor();
      await park(page, 300);
    },
  },
  {
    name: 'settings-cloud-connect-rejected', path: '/settings?section=cloud', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await openConnect(page);
      await page.locator('dialog[open] input[type="password"]').fill('rpa_bad_0f3c9a71');
      await page.locator('dialog[open] button[type="submit"]').click();
      await until(page, 'dialog[open] .msg.error');
      await park(page);
    },
  },
];
