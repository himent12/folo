// Names shared by the compiler (Node) and runtime. No imports.
/** Event types handled by delegation (Svelte's list). */
export const DELEGATED = new Set('beforeinput click change dblclick contextmenu focusin focusout input keydown keyup mousedown mousemove mouseout mouseover mouseup pointerdown pointermove pointerout pointerover pointerup touchend touchmove touchstart'.split(' '));
/** Event type and capture flag for `on<name>` (excluding `got/lostpointercapture`). */
export function eventOf(name: string): { type: string; capture: boolean } {
  const capture = name.endsWith('capture') && name !== 'gotpointercapture' && name !== 'lostpointercapture';
  return { type: capture ? name.slice(0, -7) : name, capture };
}
