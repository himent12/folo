// Settings' scroll-spy: which section the rail and phone strip mark as current.

/** Last section whose top has reached `line`, else the first section (never snaps to the last on bottom-out). */
export function sectionAt(tops: readonly { id: string; top: number }[], line: number): string | undefined {
  let id = tops[0]?.id;
  for (const t of tops) if (t.top <= line) id = t.id;
  return id;
}

/** Keys that scroll the page, releasing a section pinned by click or URL. */
export const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);
