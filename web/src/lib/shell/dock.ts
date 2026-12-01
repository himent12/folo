// Coordinates bottom-docked page action bars with the phone tab bar (`<html data-dock>` and `--dock-h`).
let holds = 0;

function sync() {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  root.toggleAttribute('data-dock', holds > 0);
  if (holds === 0) root.style.removeProperty('--dock-h');
}

/** Hides the phone tab bar until the returned idempotent release callback is called. Holds nest. */
export function holdDock(): () => void {
  holds++;
  sync();
  let released = false;
  return () => { if (!released) ((released = true), holds--, sync()); };
}

/** `use:dock` action: hides the phone tab bar while mounted and publishes `--dock-h` on resize. */
export function dock(node: HTMLElement) {
  const release = holdDock();
  const publish = () => document.documentElement.style.setProperty('--dock-h', `${node.offsetHeight}px`);
  publish();
  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(publish);
  ro?.observe(node);
  return { destroy() { ro?.disconnect(); release(); } };
}
