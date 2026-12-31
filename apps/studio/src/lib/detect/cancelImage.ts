// Stops an image's download without keeping the image in memory.
import { onCleanup } from 'fw';

/**
 * Stops loading `el`. In the page, its `src` is taken off. Outside it, `src` is emptied instead: Chrome keeps an image
 * whose `src` is taken off out there, and every node around it, for as long as the tab is open. Emptying `src` fires
 * `error` on the image, so take its handlers off first (`onerror` in JSX goes with its owner).
 */
export function cancelImage(el: HTMLImageElement): void { if (el.isConnected) el.removeAttribute('src'); else el.src = ''; }

/** A `ref` for an `<img>`: cancels it when its owner goes, which can be after its node left the page. */
export function cancelOnRemove(el: HTMLImageElement): void { onCleanup(() => cancelImage(el)); }
