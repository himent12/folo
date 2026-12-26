// World Models scenes (`#/world`) and the RL Studio trainer (`#/rl`).
import { VP_ALL, VP_ALL_S, VP_DM, clickWhen, waitPark } from './drive.mjs';

/** @type {import('../scenes.mjs').Scene[]} */
export const worldScenes = [
  { name: 'world-playground', path: '/world', viewports: VP_ALL, setup: waitPark('[data-world-tab="playground"] canvas', 300) },
  { name: 'world-datasets', path: '/world?tab=datasets', viewports: VP_DM, setup: waitPark('[data-episode-inspector]') },
  { name: 'world-runs', path: '/world?tab=runs', viewports: VP_DM, setup: waitPark('[data-world-run-detail]') },
  { name: 'world-models', path: '/world?tab=models', viewports: VP_DM, setup: waitPark('[data-world-eval-report]') },
  { name: 'world-rl', path: '/world?tab=rl', viewports: VP_ALL, setup: waitPark('[data-rl-report]') },
  { name: 'world-unsupported', path: '/world', search: 'scenario=no-world', viewports: VP_DM, setup: waitPark('.empty') },
  {
    name: 'rl-studio', path: '/rl', viewports: [...VP_ALL_S, 'wide'],
    setup: async (page) => {
      await clickWhen(page, '[data-base-model^="detect:"]');
      await waitPark('[data-rl-env-id]')(page);
    },
  },
  { name: 'rl-runs', path: '/rl?tab=runs', viewports: VP_ALL_S, setup: waitPark('[data-rl-tab="runs"] [data-rl-run-monitor] .sparks svg') },
  { name: 'rl-policies', path: '/rl?tab=policies', viewports: VP_ALL_S, setup: waitPark('[data-rl-tab="policies"] tbody tr:not(.state)') },
];
