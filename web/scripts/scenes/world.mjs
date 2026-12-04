// World Models scenes (`#/world`): Playground, Datasets, Runs, Models, and unsupported feature gate.
import { park, until, VP_ALL, VP_DM, waitPark } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const worldScenes = [
  {
    name: 'world-playground',
    path: '/world',
    viewports: VP_ALL,
    setup: async (page) => {
      await until(page, '[data-world-tab="playground"] canvas');
      await park(page, 300);
    },
  },
  {
    name: 'world-datasets',
    path: '/world?tab=datasets',
    viewports: VP_DM,
    setup: waitPark('[data-episode-inspector]'),
  },
  {
    name: 'world-runs',
    path: '/world?tab=runs',
    viewports: VP_DM,
    setup: waitPark('[data-world-run-detail]'),
  },
  {
    name: 'world-models',
    path: '/world?tab=models',
    viewports: VP_DM,
    setup: waitPark('[data-world-eval-report]'),
  },
  {
    name: 'world-unsupported',
    path: '/world',
    search: 'scenario=no-world',
    viewports: VP_DM,
    setup: waitPark('.empty'),
  },
];
