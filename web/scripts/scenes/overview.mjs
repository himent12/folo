// Overview: the page, a model scored on its training split, and a cloud run uploading its dataset.
import { VP_ALL, VP_WIDE } from './drive.mjs';

/** @typedef {import('../scenes.mjs').Scene} Scene */

/** @type {Scene[]} */
export const overviewScenes = [
  { name: 'overview', path: '/', advance: 4000, viewports: VP_WIDE },
  { name: 'overview-train-split', path: '/', search: 'scenario=train-split', viewports: VP_ALL },
  { name: 'overview-cloud-upload', path: '/', search: 'scenario=cloud-upload', fullPage: false, advance: 4000, viewports: VP_ALL },
];
