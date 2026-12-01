/** Page-level toast stack: live-region announcements without stealing focus, pause-on-hover/focus, and `--toast-h` sync. */
import X from '$icons/x';
import { css, cubicOut, Dynamic, effect, fly, For, onCleanup } from 'fw';
import { TONE_ICONS } from './internal';
import Meta from './Meta';
import { motion } from './motion';
import { toast } from './toast';

export default function Toaster() {
  let el!: HTMLElement;
  let hovered = false;
  let focused = false;
  let from: HTMLElement | null = null;
  const hold = () => toast.hold(hovered || focused);

  // Release hold and return focus immediately when a focused toast leaves `toast.items` programmatically.
  effect(() => {
    const items = toast.items;
    if (!focused) return;
    const active = document.activeElement;
    const host = active instanceof Element && el?.contains(active) ? active.closest<HTMLElement>('[data-toast]') : null;
    const activeId = host ? Number(host.dataset.toast) : NaN;
    if (host && items.some((t) => t.id === activeId)) return;
    focused = false;
    hold();
    if (from?.isConnected && (host !== null || !active || active === document.body)) from.focus({ preventScroll: true });
    from = null;
  });

  let ro: ResizeObserver | null = null;
  let mo: MutationObserver | null = null;
  let mounted = true;
  const syncToastHeight = () => {
    if (typeof document === 'undefined') return;
    const h = mounted && el?.querySelector('[data-toast]') ? el.offsetHeight : 0;
    if (h > 0) document.documentElement.style.setProperty('--toast-h', `${h + 16}px`);
    else document.documentElement.style.removeProperty('--toast-h');
  };

  effect(() => {
    void toast.items.length;
    syncToastHeight();
    queueMicrotask(syncToastHeight);
  });

  const bindHost = (node: HTMLElement) => {
    el = node;
    ro?.disconnect();
    mo?.disconnect();
    ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(syncToastHeight);
    ro?.observe(node);
    mo = typeof MutationObserver === 'undefined' ? null : new MutationObserver(syncToastHeight);
    mo?.observe(node, { childList: true, subtree: true });
    syncToastHeight();
  };

  onCleanup(() => {
    mounted = false;
    ro?.disconnect();
    mo?.disconnect();
    ro = mo = null;
    if (typeof document !== 'undefined') document.documentElement.style.removeProperty('--toast-h');
    from = null;
    if (hovered || focused) {
      hovered = focused = false;
      hold();
    }
  });

  function onfocusin(e: FocusEvent) {
    if (e.relatedTarget instanceof HTMLElement && !el.contains(e.relatedTarget)) from = e.relatedTarget;
    focused = true;
    hold();
  }
  function onfocusout(e: FocusEvent) {
    if (e.relatedTarget instanceof Node && el.contains(e.relatedTarget)) return;
    focused = false;
    hold();
  }

  function close(id: number, run?: () => void) {
    run?.();
    const inside = !!el.querySelector(`[data-toast="${id}"]`)?.contains(document.activeElement);
    toast.dismiss(id);
    if (!inside) return;
    focused = false;
    hold();
    if (from?.isConnected) from.focus({ preventScroll: true });
    from = null;
  }

  const keepFocus = (e: MouseEvent) => e.preventDefault();

  return (
    <section
      class="toaster"
      aria-label="Notifications"
      ref={bindHost}
      onpointerenter={() => ((hovered = true), hold())}
      onpointerleave={() => ((hovered = false), hold())}
      onfocusin={onfocusin}
      onfocusout={onfocusout}
    >
      <ol>
        <For each={toast.items} key={(t) => t.id}>
          {(t) => (
            <li
              class={`toast ${t().tone}`}
              data-toast={t().id}
              role={t().tone === 'error' ? 'alert' : 'status'}
              transition:fly={{ y: 8, duration: motion(160), easing: cubicOut }}
            >
              <span class="icon">
                <Dynamic component={TONE_ICONS[t().tone]} size={16} strokeWidth={1.75} />
              </span>
              <p class="title">{t().title}</p>
              {t().detail ? (
                <p class="detail">
                  {typeof t().detail === 'string' ? (
                    t().detail
                  ) : (
                    <Meta>
                      <For each={t().detail as string[]} key={(d) => d}>
                        {(d) => <span>{d()}</span>}
                      </For>
                    </Meta>
                  )}
                </p>
              ) : null}
              {t().action ? (
                <button type="button" class="action" onmousedown={keepFocus} onclick={() => close(t().id, t().action!.run)}>
                  {t().action!.label}
                </button>
              ) : null}
              <button type="button" class="close" aria-label="Dismiss" onmousedown={keepFocus} onclick={() => close(t().id)}>
                <X size={14} />
              </button>
            </li>
          )}
        </For>
      </ol>
    </section>
  );
}

css`
  .toaster {
    position: fixed; right: var(--space-4); bottom: var(--space-4); z-index: var(--z-toast);
    width: auto; max-width: min(440px, calc(100vw - 32px)); pointer-events: none;
  }
  ol { display: flex; flex-direction: column; align-items: flex-end; gap: var(--space-2); }
  .toast {
    pointer-events: auto; width: min(440px, calc(100vw - 32px)); display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto auto; align-items: center; column-gap: 12px; row-gap: 2px;
    padding: var(--space-3) var(--space-2) var(--space-3) var(--space-3);
    border-radius: var(--radius-lg); background: var(--bg-overlay); box-shadow: var(--shadow-lg);
  }
  .toast:not(:has(.action)) {
    grid-template-columns: auto minmax(0, 1fr) auto; width: fit-content;
    min-width: min(240px, calc(100vw - 32px)); max-width: min(328px, calc(100vw - 32px));
  }
  .icon { grid-row: 1; display: flex; color: var(--text-secondary); }
  .success .icon { color: var(--success-text); }
  .error .icon { color: var(--danger-text); }
  .info .icon { color: var(--info-text); }
  .title { grid-row: 1; grid-column: 2; min-width: 0; font-weight: var(--weight-medium); }
  .detail {
    grid-row: 2; grid-column: 2 / -1; font-size: var(--type-sm-size); line-height: var(--type-sm-line);
    color: var(--text-secondary); text-wrap: pretty; overflow-wrap: anywhere;
  }
  .action {
    grid-row: 1; grid-column: 3; flex-shrink: 0; height: var(--control-sm); padding: 0 var(--space-2);
    border-radius: var(--radius-sm); border: 1px solid var(--line-default); background: var(--bg-raised);
    font-weight: var(--weight-medium); color: var(--text-primary);
  }
  .action:hover { border-color: var(--line-strong); background: color-mix(in srgb, var(--bg-raised), var(--text-primary) 4%); }
  .close {
    grid-row: 1; grid-column: -2; position: relative; display: grid; place-items: center;
    width: var(--control-sm); height: var(--control-sm); border-radius: var(--radius-sm); color: var(--text-tertiary);
  }
  .close::after { content: ''; position: absolute; inset: min(0px, calc((var(--control-sm) - 44px) / 2)); }
  .close:hover { background: var(--bg-hover); color: var(--text-primary); }
  @media (pointer: coarse) {
    .action, .close { height: 44px; margin: calc(-1 * var(--space-2)) 0; }
    .action { padding: 0 var(--space-3); }
    .close { width: 44px; }
    .close::after { content: none; }
  }
  @media (max-width: 767px) {
    .toaster {
      right: var(--space-4); left: var(--space-4); width: auto; max-width: none;
      bottom: calc(var(--tabbar-h) + var(--dock-h) + var(--space-4) + env(safe-area-inset-bottom));
    }
    ol { align-items: stretch; }
    .toast, .toast:not(:has(.action)) { width: 100%; min-width: 0; max-width: none; }
  }
`;
