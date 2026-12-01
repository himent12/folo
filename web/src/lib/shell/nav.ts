// App navigation sections shared by Sidebar, TabBar, CommandPalette, and G-chord shortcuts.
import Activity from '$icons/activity';
import Box from '$icons/box';
import Images from '$icons/images';
import LayoutDashboard from '$icons/layout-dashboard';
import ScanEye from '$icons/scan-eye';
import Settings from '$icons/settings';
import Target from '$icons/target';
import type { IconType } from '$lib/ui/types';

export interface NavItem {
  id: string;
  label: string;
  path: string;
  icon: IconType;
  /** Two-key "go to" shortcut, e.g. "G R". */
  keys: string;
  /** Parent phone tab id when this section shares a tab in the 5-slot phone bar. */
  tabUnder?: string;
}

export const mainNav: NavItem[] = [
  { id: 'overview', label: 'Overview', path: '/', icon: LayoutDashboard, keys: 'G O' },
  { id: 'datasets', label: 'Datasets', path: '/datasets', icon: Images, keys: 'G D' },
  { id: 'runs', label: 'Runs', path: '/runs', icon: Activity, keys: 'G R' },
  { id: 'models', label: 'Models', path: '/models', icon: Box, keys: 'G M' },
  { id: 'benchmarks', label: 'Benchmarks', path: '/benchmarks', icon: Target, keys: 'G B', tabUnder: 'models' },
  { id: 'playground', label: 'Playground', path: '/playground', icon: ScanEye, keys: 'G P' },
];

/** Top-level phone tab bar items. */
export const tabNav: NavItem[] = mainNav.filter((n) => !n.tabUnder);

/** Phone tab id that hosts `section` (either itself or its `tabUnder` parent). */
export const tabOf = (section: string): string => mainNav.find((n) => n.id === section)?.tabUnder ?? section;

export const settingsNav: NavItem = { id: 'settings', label: 'Settings', path: '/settings', icon: Settings, keys: 'G S' };
