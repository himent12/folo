/** Native modal `<dialog>` with backdrop dismiss, focus return, dialog status region, and phone bottom-sheet drag. */
import X from '$icons/x';
import { bindable, createUniqueId, css, defaults, effect, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { media } from '$lib/design/tokens';
import { backdropClose } from './backdrop';
import Button from './Button';
import DialogStatusRegion from './DialogStatus';
import { DialogStatus, provideStatus } from './feedback';
import { rememberFocus } from './focus';
import { sheetDrag } from './sheetDrag';
import SheetHandle from './SheetHandle';

export interface DialogProps {
  open?: boolean;
  title: string;
  description?: string;
  children?: JSX.Element;
  footer?: JSX.Element;
  size?: 'sm' | 'md' | 'lg';
  onclose?: () => void;
  /** Guard called before user-initiated close (Escape, backdrop, drag, Close); false keeps it open. */
  onbeforeclose?: () => boolean;
  /** Dialog status region instance; created internally when omitted. */
  status?: DialogStatus;
  /** Extra classes on the `<dialog>`. */
  class?: string;
}

export default function Dialog(props: DialogProps) {
  const p = defaults(props, { size: 'md', class: '' });
  const open = bindable(props, 'open', false);
  const status = props.status ?? new DialogStatus();
  const uid = createUniqueId();
  let el!: HTMLDialogElement;
  const sheet = new MediaQuery(media.phone, false);
  provideStatus(status);

  let restore: (() => void) | null = null;
  let alive = true;
  let shown = false;
  const closedTick = signal(0);
  effect(() => {
    void closedTick.get();
    if (open.get() && !el.open) {
      restore = rememberFocus();
      shown = true;
      el.showModal();
      backdrop.opened();
      el.focus();
    } else if (!open.get() && el.open) {
      el.close();
      untrack(onDialogClose);
    }
  });

  onCleanup(() => {
    alive = false;
    shown = false;
    const r = restore;
    restore = null;
    if (el?.open) el.close();
    r?.();
  });

  function onDialogClose() {
    if (!alive || el?.open || !shown) return;
    shown = false;
    closedTick.set((n) => n + 1);
    open.set(false);
    status.clear();
    p.onclose?.();
    void open.peek();
    const r = restore;
    restore = null;
    r?.();
  }

  function dismiss() {
    if (!p.onbeforeclose || p.onbeforeclose()) {
      el.close();
      onDialogClose();
    }
  }

  const backdrop = backdropClose(() => el, dismiss);

  return (
    <dialog
      ref={(e) => (el = e)}
      tabindex={-1}
      class={`${p.size} ${p.class}`}
      aria-labelledby={`${uid}-title`}
      aria-describedby={p.description ? `${uid}-desc` : undefined}
      onclose={onDialogClose}
      oncancel={(e) => {
        e.preventDefault();
        dismiss();
      }}
      onpointerdown={backdrop.onpointerdown}
      onmousedown={backdrop.onmousedown}
      onclick={backdrop.onclick}
    >
      <div class="frame">
        <header use:sheetDrag={{ sheet: () => el, close: dismiss, enabled: () => sheet.current }}>
          {sheet.current ? <SheetHandle /> : null}
          <div class="titles">
            <h2 id={`${uid}-title`}>{p.title}</h2>
            {p.description ? <p id={`${uid}-desc`}>{p.description}</p> : null}
          </div>
          <Button variant="ghost" size="sm" icon={X} aria-label="Close" onclick={dismiss} />
        </header>
        {p.children ? <div class="body scroll-shade">{p.children}</div> : null}
        <DialogStatusRegion status={status} class="status" />
        {p.footer ? <footer>{p.footer}</footer> : null}
      </div>
    </dialog>
  );
}

css`
  dialog {
    --measure: var(--measure-dialog); width: min(480px, calc(100vw - 32px)); max-height: min(720px, calc(100dvh - 48px));
    margin: auto; padding: 0; border: 0; border-radius: var(--radius-xl);
    background: var(--bg-overlay); color: var(--text-primary); box-shadow: var(--shadow-lg); overflow: hidden;
  }
  dialog.lg { width: min(720px, calc(100vw - 32px)); }
  dialog:focus, dialog:focus-visible { outline: none; }
  dialog[open] { animation: enter var(--dur-slow) var(--ease-out); }
  dialog::backdrop { background: var(--bg-scrim); backdrop-filter: blur(2px); }
  dialog[open]::backdrop { animation: fade var(--dur-slow) var(--ease-out); }
  .frame { display: flex; flex-direction: column; max-height: inherit; }
  header { position: relative; display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-4) var(--space-3) var(--space-3) var(--space-5); }
  .titles { flex: 1; display: grid; gap: 2px; padding-top: 2px; }
  h2 { font-size: var(--type-lg-size); line-height: var(--type-lg-line); letter-spacing: var(--type-lg-tracking); font-weight: var(--weight-semibold); }
  header p { font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-secondary); }
  .body { padding: var(--space-2) var(--space-5) var(--space-5); font-size: var(--type-base-size); line-height: var(--type-base-line); }
  .frame > :global(.status.on) { padding: 0 var(--space-5) var(--space-4); }
  footer {
    display: flex; justify-content: flex-end; gap: var(--space-2); padding: var(--space-3) var(--space-4);
    border-top: 1px solid var(--line-subtle); background: color-mix(in srgb, var(--bg-overlay), var(--bg-app) 30%);
  }
  @keyframes enter { from { opacity: 0; transform: translateY(6px) scale(0.98); } }
  @keyframes fade { from { opacity: 0; } }
  @media (max-width: 767px) {
    dialog, dialog.lg {
      width: 100%; max-width: 100%; margin: auto 0 0; max-height: calc(100dvh - 24px);
      border-radius: var(--radius-xl) var(--radius-xl) 0 0; transition: transform var(--dur-fast) var(--ease-standard);
    }
    dialog[open] { animation: sheet var(--dur-slow) var(--ease-out); }
    header { touch-action: none; }
    footer { flex-wrap: wrap; padding-bottom: calc(var(--space-3) + env(safe-area-inset-bottom)); }
    footer > :global(*), footer > :global(.gate) > :global(*) { flex: 1; }
    .body:last-child { padding-bottom: calc(var(--space-5) + env(safe-area-inset-bottom)); }
  }
  @keyframes sheet { from { transform: translateY(24px); opacity: 0; } }
`;
