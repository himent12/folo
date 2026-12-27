// World Models scenes (`#/world`) and the RL Studio trainer (`#/rl`).
import { clickWhen, sc, VP_ALL, VP_ALL_S, VP_DM, waitPark } from './drive.mjs';

/** @type {import('../scenes.mjs').Scene[]} */
export const worldScenes = [
  sc('world-playground', '/world', { viewports: VP_ALL, setup: waitPark('[data-world-tab="playground"] canvas', 300) }),
  sc('world-datasets', '/world?tab=datasets', { viewports: VP_DM, setup: waitPark('[data-episode-inspector]') }),
  sc('world-runs', '/world?tab=runs', { viewports: VP_DM, setup: waitPark('[data-world-run-detail]') }),
  sc('world-models', '/world?tab=models', { viewports: VP_DM, setup: waitPark('[data-world-eval-report]') }),
  sc('world-rl', '/world?tab=rl', { viewports: VP_ALL, setup: waitPark('[data-rl-report]') }),
  sc('world-unsupported', '/world', { search: 'scenario=no-world', viewports: VP_DM, setup: waitPark('.empty') }),
  sc('rl-studio', '/rl', { viewports: [...VP_ALL_S, 'wide'], setup: async (p) => (await clickWhen(p, '[data-base-model^="detect:"]'), waitPark('[data-rl-env-id]')(p)) }),
  sc('rl-runs', '/rl?tab=runs', { viewports: VP_ALL_S, setup: waitPark('[data-rl-tab="runs"] [data-rl-run-monitor] .sparks svg') }),
  sc('rl-policies', '/rl?tab=policies', { viewports: VP_ALL_S, setup: waitPark('[data-rl-tab="policies"] tbody tr:not(.state)') }),
];
