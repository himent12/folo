// App chrome: run-finished toast, command palette, shortcuts reference, and Not found.
import { park, until, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const shellScenes = [
  {
    name: 'toast-run-finished', path: '/models', search: 'scenario=finishing', fullPage: false, viewports: VP_DM,
    setup: async (page) => (await until(page, 'text=finished training', 12000), park(page)),
  },
  {
    name: 'palette-open', fullPage: false, path: '/', viewports: VP_DM,
    setup: async (page) => (await page.keyboard.press('Control+k'), page.keyboard.type('fas')),
  },
  {
    name: 'shortcuts-open', fullPage: false, path: '/runs', viewports: ['desktop', 'laptop'],
    setup: async (page) => (await page.keyboard.press('Shift+?'), page.locator('dialog[open]').waitFor()),
  },
  { name: 'not-found', path: '/nope', viewports: VP_DM },
  {
    name: 'shortcuts-off', touch: false, path: '/settings', fullPage: false, themes: ['light'], viewports: VP_DM,
    setup: async (page) => {
      await page.getByRole('switch', { name: /Single-key shortcuts/ }).click({ force: true });
      await page.getByRole('button', { name: 'Show shortcuts' }).click();
      await page.locator('dialog[open]').waitFor();
    },
  },
];
