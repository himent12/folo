// Site navigation, paths, and URL slug mapping.
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const SITE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const REPO_DIR = resolve(SITE_DIR, '..');
export const GEN_DIR = resolve(SITE_DIR, '.gen');
export const DIST_DIR = resolve(SITE_DIR, 'dist');
export const REPO_URL = 'https://github.com/himent12/folo';
export const BLOB_URL = `${REPO_URL}/blob/main`;
export const TREE_URL = `${REPO_URL}/tree/main`;
export const LANDING_SRC = 'README.md';
export const LLMS_SRC = 'llms.txt';

export interface NavPage { src: string; label: string }
export interface NavGroup { title: string; pages: NavPage[] }

const group = (title: string, pages: [string, string][]): NavGroup => ({
  title, pages: pages.map(([src, label]) => ({ src, label })),
});

export const NAV: NavGroup[] = [
  group('Get started', [
    ['docs/QUICKSTART.md', 'Quickstart'], ['docs/CLI.md', 'CLI'], ['docs/AGENT_COOKBOOK.md', 'Agent cookbook'],
  ]),
  group('Guides', [
    ['docs/LABELING.md', 'Labeling with agents'], ['docs/CLOUD.md', 'Cloud compute'], ['docs/BENCH.md', 'Vision benchmarks'],
    ['examples/shapes/README.md', 'Shapes: the convergence gate'], ['examples/world-arena/README.md', 'World Arena: flow world model'],
    ['examples/omni-arena/README.md', 'Omni Arena: 6-axis Vision + World showdown'],
    ['examples/omni-dashcam/README.md', 'Omni Dashcam: real-video world model & RL'],
    ['examples/omni-poe2/README.md', 'Omni PoE2: Path of Exile 2 ARPG bot & sim'],
    ['examples/world-game-player/README.md', 'World Game Player: 2D & 3D MPC'], ['examples/coco/README.md', 'COCO: pretraining'],
    ['examples/colab/README.md', 'Google Colab worker'],
  ]),
  group('Reference', [
    ['docs/API.md', 'HTTP API'], ['docs/MCP.md', 'MCP server'], ['docs/SERVER.md', 'Server internals'],
    ['docs/FORMAT.md', '.folo file format'], ['docs/MODEL.md', 'Detector spec'], ['docs/VISION.md', 'Vision: the implementation'],
    ['docs/WORLD.md', 'World models'], ['docs/OMNI.md', 'FOLO-Omni: Unified Vision + World'],
    ['docs/NN.md', 'NN: layers and optimizers'], ['docs/DATA.md', 'Data'], ['docs/METRICS.md', 'Metrics'],
    ['docs/CORE.md', 'Core: tensors and autograd'], ['docs/GPU.md', 'GPU'], ['docs/WASM.md', 'In the browser'],
  ]),
  group('Project', [
    ['docs/README.md', 'All docs by task'], ['docs/ARCHITECTURE.md', 'Architecture'], ['docs/BENCHMARKS.md', 'Speed benchmarks'],
    ['docs/ROADMAP.md', 'Roadmap'], ['docs/RELEASE.md', 'Releasing'], ['docs/CI.md', 'CI'],
  ]),
];

export function slugFor(src: string): string {
  if (src === LANDING_SRC) return '';
  const ex = /^examples\/([^/]+)\/README\.md$/.exec(src);
  if (ex) return `examples/${ex[1]}/`;
  const doc = /^docs\/([^/]+)\.md$/.exec(src);
  if (doc) return `${doc[1].toLowerCase().replace(/_/g, '-')}/`;
  throw new Error(`no URL scheme for ${src}`);
}
