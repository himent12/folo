// Route-change focus management: focuses the landing section, page heading, or `<main>`, holding across loading swaps.
import { restoringScroll } from './entryMemory';

/** True when `next` is a different page path than `prev` (query changes stay on the same page). */
export const isNewPage = (prev: string, next: string) => prev !== next;

/** Target element for focus on route entry: `[data-route-landing]`, else `[data-route-focus]`, else `main`. */
export const routeFocusTarget = (main: HTMLElement): HTMLElement =>
  main.querySelector<HTMLElement>('[data-route-landing]') ?? main.querySelector<HTMLElement>('[data-route-focus]') ?? main;

/** Marks `el` as the sole in-document route landing heading so route focus lands on it without scrolling to top. */
export function landOn(el: HTMLElement) {
  for (const old of document.querySelectorAll('[data-route-landing]')) if (old !== el) old.removeAttribute('data-route-landing');
  el.setAttribute('data-route-landing', '');
}

function focusTarget(target: HTMLElement): boolean {
  const landing = target.hasAttribute('data-route-landing');
  target.focus({ preventScroll: true, ...(landing ? { focusVisible: false } : {}) } as FocusOptions);
  return landing;
}

/** Moves focus to the new page target and scrolls to top unless restoring history scroll or landing on a section. */
export function focusRoute(main: HTMLElement): HTMLElement {
  const target = routeFocusTarget(main);
  if (!focusTarget(target) && typeof window !== 'undefined' && !restoringScroll()) window.scrollTo?.(0, 0);
  return target;
}

/** Focuses the route and tracks DOM swaps while loading until the user moves focus, `ms` elapses, or cleanup runs. */
export function holdRouteFocus(main: HTMLElement, ms = 15000): () => void {
  let target = focusRoute(main);
  const lost = () => {
    const a = document.activeElement;
    if (a !== null && a !== document.body && a !== main) return false;
    return !target.isConnected || (target === main && routeFocusTarget(main) !== main);
  };
  const observer = new MutationObserver(() => { if (lost()) focusTarget((target = routeFocusTarget(main))); });
  observer.observe(main, { childList: true, subtree: true });
  const onFocus = (e: FocusEvent) => { if (e.target !== target && e.target !== main) stop(); };
  document.addEventListener('focusin', onFocus);
  const timer = setTimeout(() => stop(), ms);
  function stop() {
    observer.disconnect();
    document.removeEventListener('focusin', onFocus);
    clearTimeout(timer);
  }
  return stop;
}
