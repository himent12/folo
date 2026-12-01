// Vision benchmarks: list, leaderboard, New entry, conditions/plan, loops, entry results, Compare.
import { clickWhen, imagesDecoded, park, pickOption, scrollTo, until, untilDrawn, VP_ALL, VP_DLM, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

async function askAgent(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ waitBtn, clickFinal = false) {
  await clickWhen(page, 'button:has-text("Design with an agent")');
  await clickWhen(page, 'dialog[open] button:has-text("Ask Claude Code")');
  await until(page, `dialog[open] button:has-text("${waitBtn}")`, 12000);
  if (clickFinal) await page.locator(`dialog[open] button:has-text("${waitBtn}")`).click();
  await park(page, clickFinal ? 400 : 0);
}

async function openNewLoop(/** @type {import('playwright-core').Page} */ page, /** @type {string | null} */ teacher = null) {
  await clickWhen(page, 'button:has-text("New loop")');
  if (teacher) await pickOption(page, 'dialog[open] select[id$="-teacher"]', teacher);
}

const waitChart = (/** @type {import('playwright-core').Page} */ page) => until(page, '.top svg[aria-roledescription=chart]');
const waitPairChart = (/** @type {import('playwright-core').Page} */ page) => until(page, '.pair svg[aria-roledescription=chart]');
const waitBoard = (/** @type {import('playwright-core').Page} */ page, /** @type {{ vp: string }} */ { vp }) => until(page, vp === 'mobile' ? 'ul.rows li a' : 'table.board tbody tr');

/** @type {Scene[]} */
export const benchScenes = [
  { name: 'bench-list', path: '/benchmarks', viewports: VP_ALL, setup: (page, { vp }) => until(page, vp === 'mobile' ? '.rows li a' : 'table.benches tbody tr[data-row]') },
  {
    name: 'bench-new-dialog', path: '/benchmarks?new=1', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, 'dialog[open] input[id$="-name"]');
      await page.locator('dialog[open] input[id$="-name"]').fill('Warehouse bins');
      await page.locator('dialog[open] textarea').fill('A camera over the parts bins at the end of the line: fluorescent light, parts in piles that hide each other.');
      await park(page, 500);
    },
  },
  { name: 'bench-board', path: '/benchmarks/bn_3c90', viewports: VP_ALL, setup: waitBoard },
  {
    name: 'bench-board-compare', path: '/benchmarks/bn_3c90', fullPage: false, viewports: ['desktop'],
    setup: async (page) => {
      await until(page, 'table.board tbody tr .check input');
      const boxes = page.locator('table.board tbody tr .check input');
      await boxes.nth(1).check({ force: true });
      await boxes.nth(2).check({ force: true });
      await park(page);
    },
  },
  { name: 'bench-board-empty', path: '/benchmarks/bn_9f03', viewports: VP_DM },
  {
    name: 'bench-add-model', path: '/benchmarks/bn_3c90?add=model', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await pickOption(page, 'dialog[open] select[id$="-model"]', 'm_mini_n');
      await park(page, 300);
    },
  },
  {
    name: 'bench-add-agent', path: '/benchmarks/bn_3c90?add=agent', fullPage: false, viewports: VP_DM,
    setup: async (page) => (await until(page, 'dialog[open] [role=radiogroup][aria-label="Effort"]'), park(page)),
  },
  {
    name: 'bench-add-external', path: '/benchmarks/bn_3c90?add=external', fullPage: false, viewports: VP_DM,
    setup: async (page) => (await clickWhen(page, 'dialog[open] details.how > summary'), park(page)),
  },
  {
    name: 'bench-conditions', path: '/benchmarks/bn_9f03?tab=conditions', viewports: VP_ALL,
    setup: async (page) => (await until(page, '.stage img'), park(page, 800)),
  },
  {
    name: 'bench-preview-distance', path: '/benchmarks/bn_3c90?tab=conditions', fullPage: false, viewports: ['desktop'],
    setup: async (page) => {
      await until(page, 'select[id$="-cond"]');
      await page.selectOption('select[id$="-cond"]', 'distance');
      await page.locator('[role=radiogroup][aria-label="Severity"] [role=radio]').nth(4).click();
      await until(page, '.stage img');
      await park(page, 1200);
    },
  },
  { name: 'bench-conditions-frozen', path: '/benchmarks/bn_7a41?tab=conditions', viewports: VP_DM, setup: (page) => until(page, '.stage img') },
  { name: 'bench-design', path: '/benchmarks/bn_9f03?tab=conditions', fullPage: false, viewports: VP_DM, setup: (page) => askAgent(page, 'Use this plan') },
  { name: 'bench-design-used', path: '/benchmarks/bn_9f03?tab=conditions', fullPage: false, viewports: ['desktop'], setup: (page) => askAgent(page, 'Use this plan', true) },
  { name: 'bench-design-failed', path: '/benchmarks/bn_9f03?tab=conditions', search: 'scenario=bench-agent-fails', fullPage: false, viewports: ['desktop'], setup: (page) => askAgent(page, 'Try again') },
  { name: 'bench-loops', path: '/benchmarks/bn_5e12?tab=loops', viewports: VP_DM, setup: (page, { vp }) => until(page, vp === 'mobile' ? 'ul.rows a.m-row' : 'table.loops tbody tr') },
  {
    name: 'bench-loop-new', path: '/benchmarks/bn_3c90?tab=loops', fullPage: false, viewports: ['desktop', 'tablet', 'mobile'],
    setup: async (page) => {
      await openNewLoop(page);
      await until(page, 'dialog[open] .s-text');
      await page.locator('dialog[open] [role=radiogroup][aria-label="Generations"] [role=radio]').nth(2).click();
      await park(page, 600);
    },
  },
  { name: 'bench-loop-improved', path: '/benchmarks/bn_5e12/loops/bl_07d1', viewports: VP_ALL, setup: waitChart },
  { name: 'bench-loop-held', path: '/benchmarks/bn_5e12/loops/bl_5h02', viewports: VP_DM, setup: waitChart },
  { name: 'bench-loop-running', path: '/benchmarks/bn_3c90/loops/bl_f3a0', viewports: VP_DM, setup: (page) => until(page, '.steps li') },
  { name: 'bench-loop-mobile-full', path: '/benchmarks/bn_5e12/loops/bl_07d1', fullPage: true, viewports: ['mobile'], setup: waitChart },
  { name: 'bench-loop-gen0', path: '/benchmarks/bn_3c90/loops/bl_g0a1', search: 'scenario=bench-loop-gen0', viewports: ['desktop', 'tablet', 'mobile'], setup: (page) => until(page, '.steps li') },
  { name: 'bench-loop-starved', path: '/benchmarks/bn_5e12/loops/bl_9e40', viewports: VP_DM, setup: (page) => until(page, 'table.gens tbody tr') },
  {
    name: 'bench-loop-new-weak', path: '/benchmarks/bn_5e12?tab=loops', fullPage: false, viewports: ['desktop', 'tablet', 'mobile'],
    setup: async (page) => {
      await openNewLoop(page, 'm_shapes_e5');
      await scrollTo(page, 'dialog[open] .fc.warn', 'center', 300);
    },
  },
  .../** @type {[string, string][]} */ ([['stops', '0.9'], ['lower', '0.30']]).map(([which, value]) => /** @type {Scene} */ ({
    name: `bench-loop-new-${which}`, path: '/benchmarks/bn_5e12?tab=loops', fullPage: false, viewports: which === 'stops' ? VP_DM : ['desktop'],
    setup: async (page) => {
      await openNewLoop(page, 'm_shapes_e5');
      await until(page, 'dialog[open] input[id$="-conf"]');
      await page.locator('dialog[open] input[id$="-conf"]').fill(value);
      await page.clock.runFor(300);
      await scrollTo(page, 'dialog[open] .fc', 'center');
    },
  })),
  {
    name: 'bench-entry-error-explorer', path: '/benchmarks/bn_3c90/entries/be_f101', fullPage: false, keepScroll: true, viewports: VP_DM,
    setup: async (page) => {
      await scrollTo(page, '#images .tile img', 'start');
      await page.evaluate(() => document.getElementById('images')?.scrollIntoView({ block: 'start' }));
      await page.locator('[role="radiogroup"][aria-label="Filter images by error"] [role="radio"]').nth(1).click();
      await park(page, 500);
    },
  },
  {
    name: 'bench-entry-mixed', path: '/benchmarks/bn_7a41/entries/be_p201', fullPage: false, keepScroll: true, viewports: VP_ALL,
    setup: async (page) => {
      await until(page, '#images .tile img');
      await page.evaluate(() => document.getElementById('images')?.scrollIntoView({ block: 'start' }));
      await park(page, 800);
    },
  },
  .../** @type {[string, number, number][]} */ ([['portrait', 0, 0.9], ['wide', 2.5, 99]]).map(([which, lo, hi]) => /** @type {Scene} */ ({
    name: `bench-entry-viewer-${which}`, path: '/benchmarks/bn_7a41/entries/be_p201', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, '#images .tile img');
      await page.clock.runFor(800);
      let k = -1;
      for (let i = 0; i < 60 && k < 0; i++) {
        await imagesDecoded(page);
        k = await page.evaluate(
          ([a, b]) => [...document.querySelectorAll('#images .tile img')].findIndex((im) => im instanceof HTMLImageElement && im.naturalHeight > 0 && im.naturalWidth / im.naturalHeight > a && im.naturalWidth / im.naturalHeight < b),
          [lo, hi],
        );
        if (k < 0) (await page.clock.runFor(250), await page.waitForTimeout(100));
      }
      if (k < 0) throw new Error(`no ${which} photo in the first page`);
      await page.locator('#images .tile').nth(k).click();
      await untilDrawn(page, 'dialog[open] .v-img img');
      await park(page, 600);
    },
  })),
  {
    name: 'bench-preview-mixed', path: '/benchmarks/bn_7a41?tab=conditions', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, 'select[id$="-cond"]');
      await page.selectOption('select[id$="-cond"]', 'distance');
      await page.locator('.stage').scrollIntoViewIfNeeded();
      await page.locator('[role=radiogroup][aria-label="Severity"] [role=radio]').nth(3).click({ force: true });
      await untilDrawn(page, '.stage img');
      for (let i = 0; i < 24; i++) {
        await page.clock.runFor(400);
        await imagesDecoded(page);
        if (await page.evaluate(() => [...document.querySelectorAll('.stage img')].some((im) => im instanceof HTMLImageElement && im.naturalHeight > im.naturalWidth))) break;
        await page.locator('button[aria-label="Next image"]').click({ force: true });
        await untilDrawn(page, '.stage img');
      }
      await page.clock.runFor(800);
      await scrollTo(page, '.stage', 'center');
    },
  },
  {
    name: 'bench-add-external-sending', path: '/benchmarks/bn_9f03?add=external', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await until(page, 'dialog[open] .file button');
      const passes = [[null, null], ...['low_light', 'overexposure', 'low_contrast', 'defocus', 'motion_blur', 'sensor_noise', 'haze', 'color_cast', 'jpeg', 'low_resolution', 'distance', 'occlusion'].flatMap((c) => [1, 3, 5].map((s) => [c, s]))];
      const box = { class: 0, score: 0.62, x1: 120.5, y1: 88.25, x2: 210.75, y2: 160.5 };
      const records = passes.flatMap(([c, s]) => Array.from({ length: 200 }, (_, i) => ({ image: String(i + 1), ...(c ? { condition: c, severity: s } : {}), boxes: Array.from({ length: 12 }, () => box) })));
      await page.locator('dialog[open] input[type="file"]').setInputFiles({ name: 'rtdetr-l-predictions.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ predictions: records })) });
      await until(page, 'dialog[open] .f-state.ok', 20000);
      await page.locator('dialog[open] button[type="submit"]').click();
      await until(page, 'dialog[open] .f-send');
      for (let i = 0; i < 12; i++) await page.clock.runFor(300);
      await park(page);
    },
  },
  .../** @type {[string, string, string][]} */ ([
    ['bench-entry-calibration-mixed', '/benchmarks/bn_7a41/entries/be_p201', '#calibration'],
    ['bench-entry-calibration-nocal', '/benchmarks/bn_7a41/entries/be_p205', '#score'],
    ['bench-entry-selflabel-none', '/benchmarks/bn_5e12/entries/be_5a30', '#self-labeling'],
  ]).map(([name, path, anchor]) => /** @type {Scene} */ ({
    name, path, fullPage: false, keepScroll: true, viewports: VP_DM,
    setup: (page) => scrollTo(page, anchor, 'start', 600),
  })),
  { name: 'bench-board-pond', path: '/benchmarks/bn_7a41', viewports: VP_DM, setup: waitBoard },
  { name: 'bench-entry-stale', path: '/benchmarks/bn_3c90/entries/be_f100', fullPage: false, viewports: VP_DM, setup: (page) => until(page, '#score') },
  { name: 'bench-compare-stale', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f100', fullPage: false, viewports: VP_DM, setup: (page) => until(page, '.chips .chip') },
  { name: 'bench-conditions-failed-only', path: '/benchmarks/bn_9f03?tab=conditions', search: 'scenario=bench-failed-only', viewports: VP_DM, setup: (page) => until(page, '.stage img') },
  {
    name: 'bench-entry-loop', path: '/benchmarks/bn_3c90/entries/be_f103', fullPage: false, viewports: VP_DM,
    setup: async (page) => {
      await clickWhen(page, 'button:has-text("Test it: start a loop")');
      await until(page, 'dialog[open] .s-text');
      await park(page, 600);
    },
  },
  { name: 'bench-compare', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f103', viewports: VP_DLM, setup: waitPairChart },
  { name: 'bench-compare-4', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106', viewports: ['desktop', 'tablet', 'mobile'], setup: waitPairChart },
  { name: 'bench-compare-4-full', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106', fullPage: true, viewports: ['mobile'], setup: waitPairChart },
  { name: 'bench-compare-one', path: '/benchmarks/bn_3c90/compare?entries=be_f101,be_gone', viewports: VP_DM },
  {
    name: 'bench-board-pick', path: '/benchmarks/bn_3c90', viewports: ['mobile'],
    setup: async (page) => {
      await clickWhen(page, 'button:has-text("Select")');
      const boxes = page.locator('ul.rows .m-check input');
      await boxes.nth(0).check();
      await boxes.nth(2).check();
      await park(page);
    },
  },
  { name: 'bench-unavailable', path: '/benchmarks', search: 'scenario=no-bench', viewports: VP_DM },
];
