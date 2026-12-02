// Test helpers for fw components (vitest + happy-dom).
import { flush, render as mount, tick } from 'fw';

export interface Rendered {
  /** The element the component rendered into (appended to `document.body`). */
  container: HTMLElement;
  /** Disposes everything the component created and removes `container`. */
  unmount(): void;
}

/** Renders `code()` into a fresh `<div>` in `document.body` (or into `target`); render effects have run. */
export function render(code: () => JSX.Element, target?: HTMLElement): Rendered {
  const container = target ?? document.body.appendChild(document.createElement('div'));
  const dispose = mount(code, container);
  return {
    container,
    unmount() {
      dispose();
      if (target === undefined) container.remove();
    },
  };
}

export { flush, tick };

/** Renders an HTML string's first child node (port of `createRawSnippet`). */
export function fromHTML(html: string): Node {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstChild!;
}
