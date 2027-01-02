/** Native modal `<dialog>` with backdrop dismiss, focus return, dialog status region, and phone bottom-sheet drag. */
import X from '$icons/x';
import { bindable, createUniqueId, css, defaults, effect, onCleanup, signal, untrack } from 'fw';
import Button, { type ButtonProps } from './Button';
import DialogStatusRegion from './DialogStatus';
import { DialogStatus, provideStatus } from './feedback';
import { rememberFocus } from './focus';
import Gate from './Gate';
import { usePhone } from './internal';
import { sheetDrag } from './sheetDrag';
import SheetHandle from './SheetHandle';

export const OPEN_GRACE_MS = 500, DOUBLE_CLICK_SLOP_PX = 16;
let lastPtr: { x: number; y: number; up: number } | null = null, ptrBound = false;
/** Modal `<dialog>` backdrop close handler that ignores drags starting inside and double-click opener spillovers. */
export function backdropClose(dialog: () => HTMLDialogElement, close: () => void) {
  if (!ptrBound && typeof document !== 'undefined') {
    ptrBound = true;
    const opts = { capture: true, passive: true };
    document.addEventListener('pointerdown', (e) => (lastPtr = { x: e.clientX, y: e.clientY, up: Number.POSITIVE_INFINITY }), opts);
    document.addEventListener('pointerup', () => lastPtr && (lastPtr.up = performance.now()), opts);
  }
  let opener: { x: number; y: number; at: number } | null = null, down = false, continuing = false;
  return {
    opened() { const now = performance.now(); opener = lastPtr && now - Math.min(lastPtr.up, now) < 250 ? { x: lastPtr.x, y: lastPtr.y, at: now } : null; },
    onpointerdown(e: PointerEvent) {
      const o = opener; opener = null;
      continuing = !!o && performance.now() - o.at < OPEN_GRACE_MS && Math.hypot(e.clientX - o.x, e.clientY - o.y) <= DOUBLE_CLICK_SLOP_PX;
      down = e.target === dialog() && !continuing;
    },
    onmousedown(e: MouseEvent) { if (continuing) e.preventDefault(); continuing = false; },
    onclick(e: MouseEvent) { if (e.target === dialog() && down) close(); down = false; },
  };
}

/** Standard dialog footer with optional hint/custom left slot, Cancel button, and gated primary action. */
export function DialogFooter(props: {
  why?: string | null; reason?: string | null; busy?: boolean; cancelDisabled?: boolean; cancelLabel?: string;
  onCancel: () => void; form?: string; onSubmit?: () => void; icon?: ButtonProps['icon']; submitLabel?: string | null; left?: () => unknown;
}) {
  return (
    <>
      {props.left ? props.left() : props.why ? <p class="why" data-gate-why>{props.why}</p> : null}
      <Button variant="ghost" disabled={props.cancelDisabled} onclick={props.onCancel}>{props.cancelLabel ?? 'Cancel'}</Button>
      {props.submitLabel ? (
        <Gate reason={props.reason ?? null}>{(why) => (
          <Button variant="primary" type={props.form ? 'submit' : 'button'} form={props.form} icon={props.icon} loading={props.busy} disabled={!!why()} aria-describedby={why()} onclick={props.onSubmit}>{props.submitLabel}</Button>
        )}</Gate>
      ) : null}
    </>
  );
}

/** Small destructive confirmation dialog with optional busy-close guard and gate reason. */
export function ConfirmDialog(props: {
  open: boolean; busy: boolean; title: string; description?: string; status: DialogStatus;
  cancelLabel?: string; confirmLabel: string; icon?: ButtonProps['icon'];
  reason?: string | null; confirmDisabled?: boolean; cancelSafe?: boolean; guardClose?: boolean;
  onClose: () => void; onConfirm: () => void; children?: JSX.Element;
}) {
  const locked = () => props.guardClose !== false && props.busy;
  const footer = () => (
    <>
      {props.reason ? <p class="why" data-gate-why>{props.reason}</p> : null}
      <Button data-safe={props.cancelSafe ? '' : undefined} disabled={locked()} onclick={() => !locked() && props.onClose()}>{props.cancelLabel ?? 'Cancel'}</Button>
      {props.reason !== undefined ? (
        <Gate reason={props.reason}>{(why) => <Button variant="destructive" icon={props.icon} loading={props.busy} disabled={!!why() || !!props.confirmDisabled} aria-describedby={why()} onclick={props.onConfirm}>{props.confirmLabel}</Button>}</Gate>
      ) : <Button variant="destructive" icon={props.icon} loading={props.busy} disabled={!!props.confirmDisabled} onclick={props.onConfirm}>{props.confirmLabel}</Button>}
    </>
  );
  return props.children ? (
    <Dialog open={props.open} onclose={props.onClose} onbeforeclose={() => !locked()} size="sm" title={props.title} description={props.description} status={props.status} footer={footer}>{props.children}</Dialog>
  ) : (
    <Dialog open={props.open} onclose={props.onClose} onbeforeclose={() => !locked()} size="sm" title={props.title} description={props.description} status={props.status} footer={footer} />
  );
}

/** Props for the modal `Dialog` component. */
export interface DialogProps { focusableBody?: boolean; open?: boolean; title: string; description?: string; children?: JSX.Element; footer?: JSX.Element; size?: 'sm' | 'md' | 'lg'; onclose?: () => void; onbeforeclose?: () => boolean; status?: DialogStatus; class?: string; }

/** Native modal `<dialog>` with backdrop dismiss, focus return, status region, and phone bottom-sheet drag. */
export default function Dialog(props: DialogProps) {
  const p = defaults(props, { size: 'md', class: '' }), open = bindable(props, 'open', false);
  const status = props.status ?? new DialogStatus(), uid = createUniqueId(), sheet = usePhone();
  provideStatus(status);
  let el!: HTMLDialogElement, restore: (() => void) | null = null, alive = true, shown = false;
  const closedTick = signal(0);
  const finishFocus = () => { const r = restore; restore = null; r?.(); };

  effect(() => {
    void closedTick.get();
    if (open.get() && !el.open) {
      restore = rememberFocus(); shown = true;
      el.showModal(); backdrop.opened(); el.focus();
    } else if (!open.get() && el.open) (el.close(), untrack(onDialogClose));
  });

  onCleanup(() => { alive = shown = false; if (el?.open) el.close(); finishFocus(); });

  function onDialogClose() {
    if (!alive || el?.open || !shown) return;
    shown = false; closedTick.set((n) => n + 1); open.set(false); status.clear(); p.onclose?.();
    void open.peek(); finishFocus();
  }
  const dismiss = () => { if (!p.onbeforeclose || p.onbeforeclose()) (el.close(), onDialogClose()); };
  const backdrop = backdropClose(() => el, dismiss);

  return (
    <dialog ref={(e) => (el = e)} tabindex={-1} class={`${p.size} ${p.class}`} aria-labelledby={`${uid}-title`} aria-describedby={p.description ? `${uid}-desc` : undefined} onclose={onDialogClose} oncancel={(e) => (e.preventDefault(), dismiss())} onpointerdown={backdrop.onpointerdown} onmousedown={backdrop.onmousedown} onclick={backdrop.onclick}>
      <div class="frame">
        <header use:sheetDrag={{ sheet: () => el, close: dismiss, enabled: () => sheet.current }}>
          {sheet.current ? <SheetHandle /> : null}
          <div class="titles"><h2 id={`${uid}-title`}>{p.title}</h2>{p.description ? <p id={`${uid}-desc`}>{p.description}</p> : null}</div>
          <Button variant="ghost" size="sm" icon={X} aria-label="Close" onclick={dismiss} />
        </header>
        {p.children ? <div class="body scroll-shade" tabindex={p.focusableBody ? 0 : undefined}>{p.children}</div> : null}
        <DialogStatusRegion status={status} class="status" />
        {p.footer ? <footer>{p.footer}</footer> : null}
      </div>
    </dialog>
  );
}

css`
  dialog { --control-md: var(--control-lg); --measure: var(--measure-dialog); width: min(480px, calc(100vw - 32px)); max-height: min(720px, calc(100dvh - 48px)); margin: auto; padding: 0; border: 0; border-radius: var(--radius-xl); background: var(--bg-overlay); color: var(--text-primary); box-shadow: 0 0 0 1px var(--line-default), var(--shadow-lg); overflow: hidden; }
  dialog.lg { width: min(720px, calc(100vw - 32px)); }
  dialog:focus, dialog:focus-visible { outline: none; }
  dialog[open] { animation: enter var(--dur-slow) var(--ease-out); }
  dialog::backdrop { background: var(--bg-scrim); backdrop-filter: blur(4px); }
  dialog[open]::backdrop { animation: fade var(--dur-slow) var(--ease-out); }
  .frame { display: flex; flex-direction: column; max-height: inherit; }
  header { position: relative; display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-5) var(--space-4) var(--space-3) var(--space-5); }
  .titles { flex: 1; min-width: 0; display: grid; gap: var(--space-1); overflow-wrap: anywhere; }
  h2 { font-size: var(--type-xl-size); line-height: var(--type-xl-line); letter-spacing: var(--type-xl-tracking); font-weight: var(--weight-semibold); }
  header p { font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-secondary); }
  .body { padding: var(--space-2) var(--space-5) var(--space-5); font-size: var(--type-base-size); line-height: var(--type-base-line); }
  .frame > :global(.status.on) { padding: 0 var(--space-5) var(--space-4); }
  footer { display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: var(--space-2); padding: var(--space-4) var(--space-5); border-top: 1px solid var(--line-subtle); background: color-mix(in srgb, var(--bg-overlay), var(--bg-app) 30%); }
  footer > :global(.why) { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-secondary); }
  @keyframes enter { from { opacity: 0; transform: translateY(6px) scale(0.98); } }
  @keyframes fade { from { opacity: 0; } }
  @media (max-width: 767px) {
    dialog, dialog.lg { width: 100%; max-width: 100%; margin: auto 0 0; max-height: calc(100dvh - 24px); border-radius: var(--radius-xl) var(--radius-xl) 0 0; transition: transform var(--dur-fast) var(--ease-standard); }
    dialog[open] { animation: sheet var(--dur-slow) var(--ease-out); }
    header { touch-action: none; }
    footer { flex-wrap: wrap; padding-bottom: calc(var(--space-3) + env(safe-area-inset-bottom)); }
    footer > :global(*), footer > :global(.gate) > :global(*) { flex: 1; }
    footer > :global(.why) { flex-basis: 100%; }
    .body:last-child { padding-bottom: calc(var(--space-5) + env(safe-area-inset-bottom)); }
  }
  @keyframes sheet { from { transform: translateY(24px); opacity: 0; } }
`;
