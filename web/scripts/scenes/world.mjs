// World Models scenes (`#/world`): Playground, Datasets, Runs, Models, RL Lab, and unsupported feature gate.
import { VP_ALL, VP_DM, waitPark } from './drive.mjs';

/** @type {import('../scenes.mjs').Scene[]} */
export const worldScenes = [
  { name: 'world-playground', path: '/world', viewports: VP_ALL, setup: waitPark('[data-world-tab="playground"] canvas', 300) },
  { name: 'world-datasets', path: '/world?tab=datasets', viewports: VP_DM, setup: waitPark('[data-episode-inspector]') },
  { name: 'world-runs', path: '/world?tab=runs', viewports: VP_DM, setup: waitPark('[data-world-run-detail]') },
  { name: 'world-models', path: '/world?tab=models', viewports: VP_DM, setup: waitPark('[data-world-eval-report]') },
  { name: 'world-rl', path: '/world?tab=rl', viewports: VP_ALL, setup: waitPark('[data-rl-report]') },
  { name: 'world-unsupported', path: '/world', search: 'scenario=no-world', viewports: VP_DM, setup: waitPark('.empty') },
];
