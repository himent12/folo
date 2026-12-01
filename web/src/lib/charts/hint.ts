// One-line chart reading hints ("← → to inspect" on keyboard focus; "Tap to pin a value" once per touch session).
import { computed, MediaQuery, signal, type Signal } from 'fw';
import { media } from '$lib/design/tokens';

export const KEY_HINT = '← → to inspect';
export const TAP_HINT = 'Tap to pin a value';
export const TAP_HINT_KEY = 'folo.chart-tap-hint';

/** True the first time `key` is claimed in this session; false afterwards or when storage is unavailable. */
export function claimOnce(key: string, store: () => Storage = () => sessionStorage): boolean {
  try {
    const s = store();
    if (s.getItem(key)) return false;
    s.setItem(key, '1');
    return true;
  } catch {
    return false;
  }
}

/** The hint to show when not actively reading a value, or null. */
export function chartHint(o: { reading: boolean; keyFocus: boolean; tap: boolean }): string | null {
  if (o.reading) return null;
  return o.keyFocus ? KEY_HINT : o.tap ? TAP_HINT : null;
}

/** Shared reactive keyboard/touch hint state for interactive SVG charts (LineChart, XYChart). */
export function useReadingHint(svgEl: Signal<SVGSVGElement | undefined>, enabled: () => boolean, reading: () => boolean) {
  const keyFocus = signal(false);
  const keyless = new MediaQuery(`${media.phone}, (hover: none) and (pointer: coarse)`, false);
  const tapHint = signal(typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches && claimOnce(TAP_HINT_KEY));
  const text = computed(() => (enabled() ? chartHint({ reading: reading(), keyFocus: keyFocus.get() && !keyless.current, tap: tapHint.get() }) : null));
  return {
    text,
    onfocus() {
      try {
        keyFocus.set(!!svgEl.peek()?.matches(':focus-visible'));
      } catch {
        keyFocus.set(false);
      }
    },
    clearFocus: () => keyFocus.set(false),
    clearTap: () => tapHint.set(false),
  };
}
