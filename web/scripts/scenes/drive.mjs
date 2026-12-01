// Shared scene-driving helpers: fake-clock waits, option selection, pointer parking, scrolling, touch emulation, and viewport presets.

/** @typedef {import('../scenes.mjs').Viewport} Viewport */
/** @type {readonly Viewport[]} */ export const VP_ALL = ['desktop', 'laptop', 'tablet', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_ALL_S = ['desktop', 'laptop', 'tablet', 'mobile', 'small'];
/** @type {readonly Viewport[]} */ export const VP_WIDE = ['desktop', 'wide', 'laptop', 'tablet', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_DLM = ['desktop', 'laptop', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_DM = ['desktop', 'mobile'];
/** @type {readonly Viewport[]} */ export const VP_TM = ['tablet', 'mobile'];

/**
 * Pages shot with `shoot.mjs --exact` or `--qa` (a paused clock), each with its wait for real-time work to finish.
 * @type {WeakMap<import('playwright-core').Page, () => Promise<void>>}
 */
export const quietWaits = new WeakMap();

/** Waits for the page's real-time work, when the page has such a wait (--exact, --qa). */
export async function quiet(/** @type {import('playwright-core').Page} */ page) {
  await quietWaits.get(page)?.();
}

/** Advances the page's fake clock until `selector` is visible. */
export async function until(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ selector, ms = 8000) {
  for (let t = 0; t < ms; t += 250) {
    await quiet(page);
    if (await page.locator(selector).first().isVisible().catch(() => false)) return;
    await page.clock.runFor(250);
  }
  throw new Error(`timed out waiting for ${selector}`);
}

/** Advances the page's clock until `select` holds an option of `value` (options are never "visible"). */
export async function optionIn(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ select, /** @type {string} */ value, ms = 8000) {
  for (let t = 0; t < ms; t += 250) {
    await quiet(page);
    if (await page.locator(`${select} option[value="${value}"]`).count()) return;
    await page.clock.runFor(250);
  }
  throw new Error(`timed out waiting for ${value} in ${select}`);
}

/** Waits for `value` in `select` and selects it. */
export async function pickOption(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ select, /** @type {string} */ value, ms = 8000) {
  await optionIn(page, select, value, ms);
  await page.selectOption(select, value);
}

/** Waits for `selector` to appear and clicks its first match. */
export async function clickWhen(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ selector, ms = 8000) {
  await until(page, selector, ms);
  await page.locator(selector).first().click();
}

/** Optional fake-clock advance followed by parking the pointer at (0, 0) to clear hover states. */
export async function park(/** @type {import('playwright-core').Page} */ page, ms = 0) {
  if (ms) await page.clock.runFor(ms);
  await page.mouse.move(0, 0);
}

/** Waits for `selector`, scrolls it into view, and optionally advances clock + parks the pointer. */
export async function scrollTo(
  /** @type {import('playwright-core').Page} */ page,
  /** @type {string} */ selector,
  /** @type {ScrollLogicalPosition} */ block = 'start',
  ms = 0,
) {
  await until(page, selector);
  await page.evaluate(([s, b]) => document.querySelector(s)?.scrollIntoView({ block: /** @type {ScrollLogicalPosition} */ (b) }), [selector, block]);
  await park(page, ms);
}

/** Enables CDP touch emulation, reloads, and advances the clock 2 s. */
export async function enableTouch(/** @type {import('playwright-core').Page} */ page) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
  await page.reload({ waitUntil: 'networkidle' });
  await page.clock.runFor(2000);
}

/** As `until`, also letting real time pass (for canvas-rendered images). */
export async function untilDrawn(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ selector, rounds = 80) {
  for (let i = 0; i < rounds; i++) {
    await quiet(page);
    if (await page.locator(selector).first().isVisible().catch(() => false)) return;
    await page.clock.runFor(250);
    await page.waitForTimeout(100);
  }
  throw new Error(`timed out waiting for ${selector}`);
}

/** Waits in real time for the page's images to decode. */
export async function imagesDecoded(/** @type {import('playwright-core').Page} */ page) {
  for (let i = 0; i < 50; i++) {
    if (!(await page.evaluate(() => [...document.images].some((im) => !im.complete)))) return;
    await page.waitForTimeout(100);
  }
}

/** Presses Tab until `selector` holds focus, as a keyboard user reaches it. */
export async function tabTo(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ selector, max = 60) {
  await until(page, selector);
  for (let i = 0; i < max; i++) {
    if (await page.evaluate((sel) => !!document.activeElement?.matches(sel), selector)) return;
    await page.keyboard.press('Tab');
  }
  throw new Error(`Tab never reached ${selector}`);
}
