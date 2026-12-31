// Site navigation, paths, and URL slug mapping.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const SITE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const REPO_DIR = resolve(SITE_DIR, '..');
export const GEN_DIR = resolve(SITE_DIR, '.gen');
export const DIST_DIR = resolve(SITE_DIR, 'dist');
export const REPO_URL = 'https://github.com/himent12/folo';
export const BLOB_URL = `${REPO_URL}/blob/main`;
export const TREE_URL = `${REPO_URL}/tree/main`;
export const LANDING_SRC = 'docs/HOME.md';
export const LLMS_SRC = 'llms.txt';

export interface NavPage { src: string; label: string }
export interface NavGroup { title: string; pages: NavPage[] }

const nav = (title: string, pages: [string, string][]): NavGroup => ({ title, pages: pages.map(([src, label]) => ({ src, label })) });

export const NAV: NavGroup[] = [
  nav('Get started', [['README.md', 'Overview'], ['docs/QUICKSTART.md', 'Quickstart'], ['docs/CLI.md', 'CLI'], ['docs/AGENT_COOKBOOK.md', 'Agent cookbook']]),
  nav('Guides', [['docs/LABELING.md', 'Labeling with agents'], ['docs/CLOUD.md', 'Cloud compute'], ['docs/BENCH.md', 'Vision benchmarks'], ['docs/DOCKER.md', 'Docker']]),
  nav('Reference', [
    ['docs/API.md', 'HTTP API'], ['docs/MCP.md', 'MCP server'], ['docs/SERVER.md', 'Server internals'],
    ['docs/FORMAT.md', '.folo file format'], ['docs/MODEL.md', 'Detector spec'], ['docs/VISION.md', 'Vision: tasks and internals'],
    ['docs/WORLD.md', 'World models'], ['docs/OMNI.md', 'FOLO-Omni: Unified Vision + World'],
    ['docs/NN.md', 'NN: layers and optimizers'], ['docs/DATA.md', 'Data'], ['docs/METRICS.md', 'Metrics'],
    ['docs/CORE.md', 'Core: tensors and autograd'], ['docs/GPU.md', 'GPU'], ['docs/WASM.md', 'In the browser'],
    ['docs/FFI.md', 'Native C ABI'], ['docs/PYTHON.md', 'Python SDK'],
  ]),
  nav('Project', [
    ['docs/README.md', 'All docs by task'], ['docs/ARCHITECTURE.md', 'Architecture'], ['docs/BENCHMARKS.md', 'Detector benchmarks'],
    ['docs/ROADMAP.md', 'Roadmap'], ['docs/RELEASE.md', 'Releasing'], ['docs/CI.md', 'CI'],
  ]),
];

export function slugFor(src: string): string {
  if (src === LANDING_SRC) return '';
  if (src === 'README.md') return 'overview/';
  const doc = /^docs\/([^/]+)\.md$/.exec(src);
  if (doc) return `${doc[1].toLowerCase().replace(/_/g, '-')}/`;
  throw new Error(`no URL scheme for ${src}`);
}

export const readRepoText = (rel: string): string => readFileSync(resolve(REPO_DIR, rel), 'utf8').replace(/\r\n/g, '\n');
export const readRepoJson = <T = unknown>(rel: string): T => JSON.parse(readFileSync(resolve(REPO_DIR, rel), 'utf8')) as T;
export const chartDataUri = (suffix: string): string => 'data:image/svg+xml;base64,' + readFileSync(resolve(REPO_DIR, `docs/img/charts/models-v2-${suffix}.svg`)).toString('base64');
export const browserOptions = () => (process.env.FOLO_SHOOT_BROWSER === 'chromium' ? {} : { channel: 'chrome' as const });
