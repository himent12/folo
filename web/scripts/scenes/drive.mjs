// Shared scene-driving helpers: fake-clock waits, option selection, pointer parking, scrolling, touch emulation, and viewport presets.
/** @typedef {import('playwright-core').Page} Page */
/** @typedef {import('../scenes.mjs').Scene} Scene */
/** @typedef {import('../scenes.mjs').Viewport} Viewport */
/** @type {readonly Viewport[]} */ export const VP_ALL = ['desktop', 'laptop', 'tablet', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_ALL_S = ['desktop', 'laptop', 'tablet', 'mobile', 'small'];
/** @type {readonly Viewport[]} */ export const VP_WIDE = ['desktop', 'wide', 'laptop', 'tablet', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_DLM = ['desktop', 'laptop', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_DTM = ['desktop', 'tablet', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_DM = ['desktop', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_TM = ['tablet', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_D = ['desktop'];
/** @type {readonly Viewport[]} */ export const VP_M = ['mobile'];
/** @type {readonly Viewport[]} */ export const VP_MS = ['mobile', 'small'];
/** @type {readonly Viewport[]} */ export const VP_DMS = ['desktop', 'mobile', 'small'];
/** @type {readonly Viewport[]} */ export const VP_DTMS = ['desktop', 'tablet', 'mobile', 'small'];
/** @type {readonly Viewport[]} */ export const VP_DWLT = ['desktop', 'wide', 'laptop', 'tablet'];

/** @type {WeakMap<Page, () => Promise<void>>} */ export const quietWaits = new WeakMap();
export const quiet = async (/** @type {Page} */ page) => { await quietWaits.get(page)?.(); };

async function poll(/** @type {Page} */ page, /** @type {() => Promise<boolean>} */ check, what, steps = 32, realMs = 0) {
  for (let i = 0; i < steps; i++) {
    await quiet(page);
    if (await check()) return;
    await page.clock.runFor(250);
    if (realMs) await page.waitForTimeout(realMs);
  }
  throw new Error(`timed out waiting for ${what}`);
}

export const until = (/** @type {Page} */ page, /** @type {string} */ sel, ms = 8000) => poll(page, () => page.locator(sel).first().isVisible().catch(() => false), sel, Math.ceil(ms / 250));
export const pickOption = async (/** @type {Page} */ page, /** @type {string} */ sel, /** @type {string} */ val, ms = 8000) => (await poll(page, async () => (await page.locator(`${sel} option[value="${val}"]`).count()) > 0, `${val} in ${sel}`, Math.ceil(ms / 250)), page.selectOption(sel, val));
export const clickWhen = async (/** @type {Page} */ page, /** @type {string} */ sel, ms = 8000) => (await until(page, sel, ms), page.locator(sel).first().click());
export const park = async (/** @type {Page} */ page, ms = 0) => { if (ms) await page.clock.runFor(ms); await page.mouse.move(0, 0); };
export const wait = (/** @type {string} */ sel, ms = 8000) => (/** @type {Page} */ page) => until(page, sel, ms);
export const waitPark = (/** @type {string} */ sel, ms = 0, timeout = 8000) => async (/** @type {Page} */ page) => (await until(page, sel, timeout), park(page, ms));
export const clickPark = (/** @type {string} */ sel, ms = 0) => async (/** @type {Page} */ page) => (await clickWhen(page, sel), park(page, ms));
export const tabClick = (/** @type {Page} */ page, /** @type {string} */ name, exact = true) => page.getByRole('tab', { name, exact }).click();
export const btnClick = (/** @type {Page} */ page, /** @type {string} */ name) => page.getByRole('button', { name }).click();
export const dlg = (/** @type {Page} */ page, sel = '') => page.locator(sel ? `dialog[open] ${sel}` : 'dialog[open]');
export const scrollTo = async (/** @type {Page} */ page, /** @type {string} */ sel, /** @type {ScrollLogicalPosition} */ block = 'start', ms = 0) => (await until(page, sel), await page.evaluate(([s, b]) => document.querySelector(s)?.scrollIntoView({ block: /** @type {ScrollLogicalPosition} */ (b) }), [sel, block]), park(page, ms));
export const enableTouch = async (/** @type {Page} */ page) => (await (await page.context().newCDPSession(page)).send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 }), await page.reload({ waitUntil: 'networkidle' }), page.clock.runFor(2000));
export const untilDrawn = (/** @type {Page} */ page, /** @type {string} */ sel, rounds = 80) => poll(page, () => page.locator(sel).first().isVisible().catch(() => false), sel, rounds, 100);
export const imagesDecoded = async (/** @type {Page} */ page) => { for (let i = 0; i < 50; i++) { if (!(await page.evaluate(() => [...document.images].some((im) => !im.complete)))) return; await page.waitForTimeout(100); } };
export const tabTo = async (/** @type {Page} */ page, /** @type {string} */ sel, max = 60) => {
  await until(page, sel);
  for (let i = 0; i < max; i++) { if (await page.evaluate((s) => !!document.activeElement?.matches(s), sel)) return; await page.keyboard.press('Tab'); }
  throw new Error(`Tab never reached ${sel}`);
};
export const sc = (/** @type {string} */ name, /** @type {string} */ path, /** @type {Partial<Scene>} */ extra = {}) => /** @type {Scene} */ ({ name, path, ...extra });
