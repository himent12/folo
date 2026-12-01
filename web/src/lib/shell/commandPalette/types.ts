// Shared types and static Settings section index for the command palette (`./index.tsx`).
import type { RunStatus } from '$lib/api/types';
import type { IconType } from '$lib/ui/types';

export interface Item {
  id: string;
  group: string;
  label: string;
  /** Facts about the entity; `{ ident }` renders in monospace via `ui/Ident`. */
  hint?: string | (string | { ident: string })[];
  /** True when `hint` describes an action rather than entity facts (omitted on phones). */
  describes?: boolean;
  keys?: string;
  icon: IconType;
  match?: string[];
  entityId?: string;
  scoped?: boolean;
  origin?: string;
  status?: RunStatus;
  run: () => void;
}

export interface PaletteGroup {
  group: string;
  items: { item: Item; n: number }[];
}

export interface CommandPaletteProps {
  open?: boolean;
  onshortcuts: () => void;
  /** Consumes query text typed while the palette chunk was lazy-loading on first open. */
  takeInitialQuery?: () => string;
}

/** Settings sections (`#/settings?section=`) indexed for palette search. */
export const SETTINGS_SECTIONS: { id: string; label: string; match: string[] }[] = [
  { id: 'connection', label: 'Connection', match: ['Server URL', 'Server address', 'folo serve'] },
  { id: 'cloud', label: 'Cloud', match: ['Cloud compute', 'Connect a cloud', 'RunPod', 'Rented GPU'] },
  { id: 'appearance', label: 'Appearance', match: ['Theme', 'Dark theme', 'Light theme'] },
  { id: 'units', label: 'Units', match: ['Memory units', 'GiB', 'GB'] },
  { id: 'shortcuts', label: 'Keyboard shortcuts', match: ['Single-key shortcuts'] },
  { id: 'system', label: 'System', match: ['GPU', 'Device', 'Driver', 'Throughput'] },
  { id: 'about', label: 'About', match: ['Version'] },
];
