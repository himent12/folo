// The screens and states `npm run shoot` captures (default: dark + light, desktop + mobile).
/**
 * @typedef {'desktop' | 'wide' | 'laptop' | 'tablet' | 'mobile' | 'small'} Viewport
 * @typedef {{ name: string, path: string, themes?: readonly ('dark' | 'light')[], viewports?: readonly Viewport[], advance?: number, search?: string,
 *   fullPage?: boolean, keepScroll?: boolean, touch?: false, setup?: (page: import('playwright-core').Page, ctx: { vp: string, theme: string }) => Promise<void> }} Scene
 */

import { overviewScenes } from './scenes/overview.mjs';
import { datasetScenes } from './scenes/datasets.mjs';
import { runScenes } from './scenes/runs.mjs';
import { runNewScenes } from './scenes/runNew.mjs';
import { runCompareScenes } from './scenes/runCompare.mjs';
import { modelScenes } from './scenes/models.mjs';
import { playgroundScenes } from './scenes/playground.mjs';
import { settingsScenes } from './scenes/settings.mjs';
import { labelScenes } from './scenes/label.mjs';
import { benchScenes } from './scenes/bench.mjs';
import { shellScenes } from './scenes/shell.mjs';
import { stateScenes } from './scenes/states.mjs';

/** @type {Scene[]} */
export const scenes = [
  ...overviewScenes,
  ...datasetScenes,
  ...runScenes,
  ...runNewScenes,
  ...runCompareScenes,
  ...modelScenes,
  ...playgroundScenes,
  ...settingsScenes,
  ...labelScenes,
  ...benchScenes,
  ...shellScenes,
  ...stateScenes,
];
