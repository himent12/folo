// Focus capture and restoration for transient overlays (dialogs, sheets, command palette).
const isFocusableTarget = (el: HTMLElement | null): el is HTMLElement =>
  !!el && el !== document.body && el.isConnected && !('disabled' in el && Boolean((el as HTMLButtonElement).disabled)) && !el.closest('[hidden], [inert], fieldset:disabled, dialog:not([open])');

export function rememberFocus(fallback?: () => HTMLElement | null): () => void {
  const opener = typeof document === 'undefined' ? null : (document.activeElement as HTMLElement | null);
  return () => {
    const now = document.activeElement;
    if (now && now !== document.body && now.isConnected && !now.closest('dialog:not([open])')) return;
    if (isFocusableTarget(opener) && (opener.focus({ preventScroll: true }), document.activeElement === opener)) return;
    const fb = fallback?.() ?? null;
    if (isFocusableTarget(fb)) fb.focus({ preventScroll: true });
  };
}
