// Reduced-motion helper for JS-driven transitions.
export const reducedMotion = (): boolean => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;
export const motion = (ms: number): number => (reducedMotion() ? 0 : ms);
