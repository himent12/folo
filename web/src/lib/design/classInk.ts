// Class colours for UI marks on page surfaces (raw hue for fills, darkened ink on light surfaces for thin strokes).
import { prefs } from '$lib/prefs';
import { classColor } from './tokens';

export const classInk = (i: number): string => classColor(i);
export const classStroke = (i: number): string =>
  prefs.resolvedTheme === 'light' ? `color-mix(in oklab, ${classColor(i)} 66%, #000)` : classColor(i);
