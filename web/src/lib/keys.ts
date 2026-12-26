// Keyboard helpers shared by the shortcut registry, the palette and <Kbd>.
export const isApple = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
/** The IME confirmation key can arrive just after compositionend with only the legacy 229 marker. */
export const isCompositionKey = (e: KeyboardEvent): boolean => e.isComposing || e.keyCode === 229;
const glyphs: Record<string, string> = {
  Mod: isApple ? '⌘' : 'Ctrl', Shift: isApple ? '⇧' : 'Shift', Alt: isApple ? '⌥' : 'Alt',
  Enter: '↵', Escape: 'Esc', ArrowUp: '↑', ArrowDown: '↓', ArrowLeft: '←', ArrowRight: '→',
};

export const formatKeys = (keys: string): string[] =>
  keys.split(' ').flatMap((t) => (t === '+' ? [t] : t.split('+'))).filter(Boolean).map((k) => glyphs[k] ?? (k.length === 1 ? k.toUpperCase() : k));
export const isTyping = (e: KeyboardEvent): boolean => {
  const el = e.target as HTMLElement | null;
  return !!el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName));
};
