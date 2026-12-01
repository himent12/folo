/** Dialog-local status and alert live region reporting results of actions inside a modal dialog. */
import X from '$icons/x';
import { css, Dynamic, Show } from 'fw';
import Button from './Button';
import CodeText from './CodeText';
import type { DialogStatus, Notice } from './feedback';
import { TONE_ICONS } from './internal';

export default function DialogStatusRegion(props: { status: DialogStatus; class?: string }) {
  let el!: HTMLElement;
  let from: HTMLElement | null = null;

  function onfocusin(e: FocusEvent) {
    if (e.relatedTarget instanceof HTMLElement && !el.contains(e.relatedTarget)) from = e.relatedTarget;
  }

  function dismiss() {
    const inside = el.contains(document.activeElement);
    props.status.clear();
    if (!inside) return;
    const back = from?.isConnected ? from : el.closest('dialog')?.querySelector<HTMLElement>('button:not([disabled]), [tabindex="0"]');
    back?.focus({ preventScroll: true });
    from = null;
  }

  const notice = (n: Notice) => (
    <div class={`notice ${n.tone}`} data-notice>
      <span class="icon"><Dynamic component={TONE_ICONS[n.tone]} size={16} strokeWidth={1.75} aria-hidden="true" /></span>
      <div class="text">
        <p class="title">{n.title}</p>
        {n.detail ? <p class="detail"><CodeText text={n.detail} /></p> : null}
      </div>
      <Button variant="ghost" size="sm" icon={X} aria-label="Dismiss" onclick={dismiss} />
    </div>
  );
  const shown = (error: boolean) => {
    const n = props.status.notice;
    return n && (n.tone === 'error') === error ? n : null;
  };

  return (
    <div class={`dialog-status ${props.class ?? ''}`} class:on={!!props.status.notice} ref={(e) => (el = e)} onfocusin={onfocusin}>
      <div role="status"><Show when={shown(false)} keyed>{(n) => notice(n())}</Show></div>
      <div role="alert"><Show when={shown(true)} keyed>{(n) => notice(n())}</Show></div>
    </div>
  );
}

css`
  .notice {
    display: flex; align-items: flex-start; gap: var(--space-2); padding: var(--space-2) var(--space-1) var(--space-2) var(--space-3);
    border: 1px solid var(--line-panel); border-radius: var(--radius-md); background: var(--bg-panel);
    font-size: var(--type-base-size); line-height: var(--type-base-line);
  }
  .icon { display: flex; padding-top: 4px; color: var(--text-secondary); }
  .success .icon { color: var(--success-text); }
  .error .icon { color: var(--danger-text); }
  .info .icon { color: var(--info-text); }
  .text { flex: 1; min-width: 0; display: grid; gap: 2px; padding-top: 2px; }
  .title { font-weight: var(--weight-medium); }
  .detail { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); overflow-wrap: anywhere; }
`;
