// Shared scene-driving helpers: fake-clock waits, option selection, pointer parking, scrolling, touch emulation, and viewport presets.

/** @typedef {import('playwright-core').Page} Page */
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

/** @type {WeakMap<Page, () => Promise<void>>} */
export const quietWaits = new WeakMap();

/** Waits for the page's real-time work, when the page has such a wait (--exact, --qa). */
export const quiet = async (/** @type {Page} */ page) => { await quietWaits.get(page)?.(); };

/** Polls `check` with fake-clock 250 ms steps (plus optional real-time wait) until truthy. */
async function poll(/** @type {Page} */ page, /** @type {() => Promise<boolean>} */ check, what, steps = 32, realMs = 0) {
  for (let i = 0; i < steps; i++) {
    await quiet(page);
    if (await check()) return;
    await page.clock.runFor(250);
    if (realMs) await page.waitForTimeout(realMs);
  }
  throw new Error(`timed out waiting for ${what}`);
}

/** Advances the page's fake clock until `selector` is visible. */
export const until = (/** @type {Page} */ page, /** @type {string} */ selector, ms = 8000) =>
  poll(page, () => page.locator(selector).first().isVisible().catch(() => false), selector, Math.ceil(ms / 250));

/** Advances the page's clock until `select` holds an option of `value`. */
export const optionIn = (/** @type {Page} */ page, /** @type {string} */ select, /** @type {string} */ value, ms = 8000) =>
  poll(page, async () => (await page.locator(`${select} option[value="${value}"]`).count()) > 0, `${value} in ${select}`, Math.ceil(ms / 250));

/** Waits for `value` in `select` and selects it. */
export const pickOption = async (/** @type {Page} */ page, /** @type {string} */ select, /** @type {string} */ value, ms = 8000) => {
  await optionIn(page, select, value, ms);
  await page.selectOption(select, value);
};

/** Waits for `selector` to appear and clicks its first match. */
export const clickWhen = async (/** @type {Page} */ page, /** @type {string} */ selector, ms = 8000) => {
  await until(page, selector, ms);
  await page.locator(selector).first().click();
};

/** Optional fake-clock advance followed by parking the pointer at (0, 0) to clear hover states. */
export const park = async (/** @type {Page} */ page, ms = 0) => {
  if (ms) await page.clock.runFor(ms);
  await page.mouse.move(0, 0);
};

/** Setup builders for common wait/click/park patterns. */
export const wait = (/** @type {string} */ sel, ms = 8000) => (/** @type {Page} */ page) => until(page, sel, ms);
export const waitPark = (/** @type {string} */ sel, ms = 0, timeout = 8000) => async (/** @type {Page} */ page) => (await until(page, sel, timeout), park(page, ms));
export const clickPark = (/** @type {string} */ sel, ms = 0) => async (/** @type {Page} */ page) => (await clickWhen(page, sel), park(page, ms));
export const tabClick = (/** @type {Page} */ page, /** @type {string} */ name, exact = true) => page.getByRole('tab', { name, exact }).click();
export const btnClick = (/** @type {Page} */ page, /** @type {string} */ name) => page.getByRole('button', { name }).click();

/** Waits for `selector`, scrolls it into view, and optionally advances clock + parks the pointer. */
export const scrollTo = async (/** @type {Page} */ page, /** @type {string} */ selector, /** @type {ScrollLogicalPosition} */ block = 'start', ms = 0) => {
  await until(page, selector);
  await page.evaluate(([s, b]) => document.querySelector(s)?.scrollIntoView({ block: /** @type {ScrollLogicalPosition} */ (b) }), [selector, block]);
  await park(page, ms);
};

/** Enables CDP touch emulation, reloads, and advances the clock 2 s. */
export const enableTouch = async (/** @type {Page} */ page) => {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
  await page.reload({ waitUntil: 'networkidle' });
  await page.clock.runFor(2000);
};

/** As `until`, also letting real time pass (for canvas-rendered images). */
export const untilDrawn = (/** @type {Page} */ page, /** @type {string} */ selector, rounds = 80) =>
  poll(page, () => page.locator(selector).first().isVisible().catch(() => false), selector, rounds, 100);

/** Waits in real time for the page's images to decode. */
export const imagesDecoded = async (/** @type {Page} */ page) => {
  for (let i = 0; i < 50; i++) {
    if (!(await page.evaluate(() => [...document.images].some((im) => !im.complete)))) return;
    await page.waitForTimeout(100);
  }
};

/** Presses Tab until `selector` holds focus, as a keyboard user reaches it. */
export const tabTo = async (/** @type {Page} */ page, /** @type {string} */ selector, max = 60) => {
  await until(page, selector);
  for (let i = 0; i < max; i++) {
    if (await page.evaluate((sel) => !!document.activeElement?.matches(sel), selector)) return;
    await page.keyboard.press('Tab');
  }
  throw new Error(`Tab never reached ${selector}`);
};
