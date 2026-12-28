// World Models scenes (`#/world`) and the RL Studio trainer (`#/rl`).
import { clickWhen, mapRows, VP, waitPark } from './drive.mjs';

/** @type {import('../scenes.mjs').Scene[]} */
export const worldScenes = mapRows([
  ['world-playground', '/world', VP.all, waitPark('[data-world-tab="playground"] canvas', 300)],
  ['world-datasets', '/world?tab=datasets', VP.dm, waitPark('[data-episode-inspector]')],
  ['world-runs', '/world?tab=runs', VP.dm, waitPark('[data-world-run-detail]')],
  ['world-models', '/world?tab=models', VP.dm, waitPark('[data-world-eval-report]')],
  ['world-rl', '/world?tab=rl', VP.all, waitPark('[data-rl-report]')],
  ['world-unsupported', '/world', VP.dm, { search: 'scenario=no-world', setup: waitPark('.empty') }],
  ['rl-studio', '/rl', [...VP.allS, 'wide'], async (p) => (await clickWhen(p, '[data-base-model^="detect:"]'), waitPark('[data-rl-env-id]')(p))],
  ['rl-runs', '/rl?tab=runs', VP.allS, waitPark('[data-rl-tab="runs"] [data-rl-run-monitor] .sparks svg')],
  ['rl-policies', '/rl?tab=policies', VP.allS, waitPark('[data-rl-tab="policies"] tbody tr:not(.state)')],
]);
