// App navigation sections shared by Sidebar, TabBar, CommandPalette, and G-chord shortcuts.
import Settings from '$icons/settings';
import { createIcon } from 'fw/icon';
import Sparkles from '$icons/sparkles';
import { navigation } from '../../../../../design/artwork.json';
import type { IconType } from '$lib/ui/types';

export interface NavItem { id: string; label: string; path: string; icon: IconType; keys: string; tabUnder?: string }

const icon = (id: keyof typeof navigation) => createIcon({ name: `folo-${id}`, node: [['path', { d: navigation[id] }]] });

export const mainNav: NavItem[] = [
  { id: 'overview', label: 'Overview', path: '/', icon: icon('overview'), keys: 'G O' },
  { id: 'datasets', label: 'Datasets', path: '/datasets', icon: icon('datasets'), keys: 'G D' },
  { id: 'runs', label: 'Runs', path: '/runs', icon: icon('runs'), keys: 'G R' },
  { id: 'models', label: 'Models', path: '/models', icon: icon('models'), keys: 'G M' },
  { id: 'benchmarks', label: 'Benchmarks', path: '/benchmarks', icon: icon('benchmarks'), keys: 'G B', tabUnder: 'models' },
  { id: 'playground', label: 'Playground', path: '/playground', icon: icon('playground'), keys: 'G P' },
  { id: 'label-jobs', label: 'Labeling', path: '/datasets/label', icon: icon('labeling'), keys: 'G L', tabUnder: 'datasets' },
  { id: 'world', label: 'World Models', path: '/world', icon: icon('world'), keys: 'G W', tabUnder: 'playground' },
  { id: 'rl', label: 'RL', path: '/rl', icon: Sparkles, keys: 'G E', tabUnder: 'playground' },
];
export const tabNav: NavItem[] = mainNav.filter((n) => !n.tabUnder);
export const tabOf = (section: string): string => mainNav.find((n) => n.id === section)?.tabUnder ?? section;
export const settingsNav: NavItem = { id: 'settings', label: 'Settings', path: '/settings', icon: Settings, keys: 'G S' };
