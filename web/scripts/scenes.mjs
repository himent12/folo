// The screens and states `npm run shoot` captures (default: dark + light, desktop + mobile).
/** @typedef {'desktop' | 'wide' | 'laptop' | 'tablet' | 'mobile' | 'small'} Viewport
 * @typedef {{ name: string, path: string, themes?: readonly ('dark' | 'light')[], viewports?: readonly Viewport[], advance?: number, search?: string,
 *   fullPage?: boolean, keepScroll?: boolean, touch?: false, qaViewports?: readonly Viewport[],
 *   setup?: (page: import('playwright-core').Page, ctx: { vp: string, theme: string }) => Promise<void> }} Scene */

import { overviewScenes, runCompareScenes, runNewScenes, runScenes } from './scenes/training.mjs';
import { benchScenes, datasetScenes, labelScenes, modelScenes } from './scenes/catalog.mjs';
import { playgroundScenes, settingsScenes, shellScenes, stateScenes } from './scenes/app.mjs';
import { worldScenes } from './scenes/world.mjs';

/** @type {Scene[]} */
export const scenes = [...overviewScenes, ...datasetScenes, ...runScenes, ...runNewScenes, ...runCompareScenes, ...modelScenes, ...playgroundScenes, ...worldScenes, ...settingsScenes, ...labelScenes, ...benchScenes, ...shellScenes, ...stateScenes];
