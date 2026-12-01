// Server states by scenario: empty, loading, error, and stale/stale-lists across every screen.
import { until, VP_ALL, VP_DLM, VP_DM } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const stateScenes = [
  { name: 'datasets-empty', path: '/datasets', search: 'scenario=empty' },
  { name: 'models-empty', path: '/models', search: 'scenario=empty' },
  { name: 'models-error', path: '/models', search: 'scenario=error', viewports: VP_DLM },
  { name: 'models-loading', path: '/models', search: 'scenario=loading', viewports: VP_DLM },
  { name: 'overview-empty', path: '/', search: 'scenario=empty', viewports: VP_DM },
  { name: 'overview-loading', path: '/', search: 'scenario=loading', viewports: VP_DLM },
  { name: 'overview-error', path: '/', search: 'scenario=error', viewports: VP_DLM },
  { name: 'overview-stale', path: '/', search: 'scenario=stale', advance: 125_000, viewports: VP_ALL },
  { name: 'overview-stale-lists', path: '/', search: 'scenario=stale-lists', advance: 125_000, viewports: VP_ALL },
  { name: 'runs-empty', path: '/runs', search: 'scenario=empty', viewports: VP_DM },
  { name: 'runs-error', path: '/runs', search: 'scenario=error', viewports: VP_DLM },
  { name: 'runs-loading', path: '/runs', search: 'scenario=loading', viewports: ['desktop', 'tablet', 'mobile'] },
  { name: 'datasets-loading', path: '/datasets', search: 'scenario=loading', viewports: ['desktop', 'tablet', 'mobile'] },
  { name: 'datasets-error', path: '/datasets', search: 'scenario=error', viewports: VP_DLM },
  {
    name: 'datasets-error-why', path: '/datasets', search: 'scenario=error', fullPage: false, viewports: ['desktop'],
    setup: async (page) => {
      await until(page, 'header .gate');
      const box = await page.locator('main header .gate').first().boundingBox();
      if (!box) throw new Error('datasets-error-why: no Add dataset');
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.clock.runFor(600);
    },
  },
  { name: 'run-loading', path: '/runs/run_7d1e', search: 'scenario=loading', themes: ['dark'], viewports: ['desktop', 'laptop'] },
  { name: 'label-jobs-empty', path: '/datasets/label', search: 'scenario=empty', viewports: VP_DM },
  { name: 'bench-list-empty', path: '/benchmarks', search: 'scenario=empty', viewports: VP_DM },
  { name: 'bench-list-loading', path: '/benchmarks', search: 'scenario=loading', viewports: VP_DM },
  { name: 'bench-list-error', path: '/benchmarks', search: 'scenario=error', viewports: VP_DM },
  { name: 'bench-board-loading', path: '/benchmarks/bn_3c90', search: 'scenario=loading', viewports: VP_DM },
  { name: 'bench-board-error', path: '/benchmarks/bn_3c90', search: 'scenario=error', viewports: VP_DM },
];
