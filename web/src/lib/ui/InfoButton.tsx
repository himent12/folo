/** Help disclosure button (ⓘ): top-layer popover by default, inline region via `controls`, or in-place chart region on phones. */
import Info from '$icons/info';
import { bindable, computed, createUniqueId, css, defaults, effect, Key, MediaQuery, signal, untrack } from 'fw';
import { media } from '$lib/design/tokens';
import { infoSlot } from './infoSlot';
import { isOccludedByDialog, on } from './internal';
import { boundsFor, placeTip, popovers, type Side } from './tooltip';

/** Maximum characters for a short help definition (two lines at 13 px in a 320 px popover). */
export const HELP_MAX = 100;

export interface InfoButtonProps {
  /** Accessible name describing what the button explains. */
  label: string;
  text?: string;
  children?: JSX.Element;
  trigger?: JSX.Element;
  /** Id of an inline region controlled by `open` (disclosure mode: no popover). */
  controls?: string;
  /** Over a chart: opens in place under the chart's heading on phones instead of over the plot. */
  chart?: boolean;
  open?: boolean;
  side?: Side;
  class?: string;
  /** Folded detail behind the short definition (formula, method, or provenance). */
  how?: string | (() => JSX.Element);
  howLabel?: string;
}

export default function InfoButton(props: InfoButtonProps) {
  const p = defaults(props, { chart: false, side: 'bottom', class: '', howLabel: "How it's computed" });
  const open = bindable(props, 'open', false);
  const popId = `${createUniqueId()}-info`;
  const slot = infoSlot();
  const phone = new MediaQuery(media.phone, false);
  const inPlace = computed(() => p.chart && !!slot && phone.current);
  const controls = computed(() => (inPlace.get() ? slot!.id : p.controls));
  const me = {};
  effect(() => {
    if (!slot) return;
    const release = () => untrack(() => slot.content?.owner === me && (slot.content = null));
    if (inPlace.get() && open.get()) slot.content = { owner: me, children: help };
    else release();
    return release;
  });

  let btn!: HTMLButtonElement;
  const pop = signal<HTMLElement | undefined>(undefined);
  const native = popovers();

  function place() {
    const el = pop.peek();
    if (!el || !open.peek()) return;
    const scrolled = el.scrollTop;
    el.style.maxHeight = '';
    const t = el.getBoundingClientRect();
    const b = boundsFor(btn, t.width + 24);
    const at = placeTip(btn.getBoundingClientRect(), t, p.side, { ...b, left: b.left + 12, right: b.right - 12 });
    const over = Math.max(0, at.y + t.height - b.bottom, b.top - at.y);
    if (over > 0) {
      el.style.maxHeight = `${Math.floor(t.height - over)}px`;
      if (at.side === 'top') at.y += over;
    }
    el.scrollTop = scrolled;
    el.style.translate = `${at.x}px ${at.y}px`;
  }

  const show = () => {
    const el = pop.peek();
    if (!controls.peek() && native && el && !el.matches(':popover-open')) el.showPopover();
    open.set(true);
    place();
  };
  const hide = () => {
    const el = pop.peek();
    if (!controls.peek() && native && el?.matches(':popover-open')) el.hidePopover();
    open.set(false);
  };

  effect(() => {
    const el = pop.get();
    if (!open.get() || controls.get() || !native || !el) return;
    untrack(() => {
      if (el.matches(':popover-open')) return;
      el.showPopover();
      place();
    });
  });

  let pressedOpen: boolean | null = null;
  const onclick = () => {
    const was = pressedOpen ?? open.peek();
    pressedOpen = null;
    if (was) hide();
    else show();
  };

  effect(() => {
    if (!open.get()) return;
    const ctl = controls.get();
    const region = () => (controls.peek() ? document.getElementById(controls.peek()!) : pop.peek());
    const off: (() => void)[] = [];
    if (!ctl) off.push(on(window, 'scroll', place, true), on(window, 'resize', place));
    if (ctl || !native) {
      off.push(
        on<KeyboardEvent>(document, 'keydown', (e) => {
          if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing || isOccludedByDialog(btn)) return;
          const inside = btn.contains(document.activeElement) || !!region()?.contains(document.activeElement);
          hide();
          if (inside) btn.focus();
          e.stopPropagation();
        }, true),
        on<PointerEvent>(document, 'pointerdown', (e) => {
          if (isOccludedByDialog(btn)) return;
          if (e.target instanceof Node && (btn.contains(e.target) || region()?.contains(e.target))) return;
          hide();
        }, true),
      );
    }
    return () => off.forEach((f) => f());
  });

  function help() {
    return (
      <>
        <span class="info-text">{props.children ? props.children : props.text}</span>{' '}
        {props.how ? (
          <Key when={open.get()}>
            <details class="info-how" ontoggle={place}>
              <summary>{p.howLabel}</summary>
              <span class="info-how-body">{typeof props.how === 'string' ? props.how : props.how}</span>
            </details>
          </Key>
        ) : null}
      </>
    );
  }

  return (
    <>
      <button
        ref={(el) => (btn = el)}
        type="button"
        class={`info-btn ${p.class}`}
        class:words={!!props.trigger}
        aria-label={props.trigger ? undefined : p.label}
        aria-expanded={open.get()}
        aria-controls={controls.get() ?? popId}
        onpointerdown={() => (pressedOpen = open.peek())}
        onclick={onclick}
      >
        {props.trigger ? <>{props.trigger}<span class="sr-only">{`. ${p.label}`}</span></> : <Info size={14} aria-hidden="true" />}
      </button>{' '}
      {!controls.get() ? (
        <span ref={pop} id={popId} class="info-pop" class:open={open.get() && !native} popover={native ? 'auto' : undefined} ontoggle={(e: Event) => open.set((e as ToggleEvent).newState === 'open')}>
          {help()}
        </span>
      ) : null}
    </>
  );
}

css`
  .info-btn { position: relative; flex-shrink: 0; display: inline-grid; place-items: center; width: var(--control-sm); height: var(--control-sm); border-radius: var(--radius-sm); color: var(--text-tertiary); }
  .info-btn:hover, .info-btn[aria-expanded='true'] { background: var(--bg-hover); color: var(--text-primary); }
  .info-btn.words { display: inline; width: auto; height: auto; padding: 0; border-radius: 2px; color: inherit; font: inherit; text-decoration: underline dotted var(--text-tertiary); text-underline-offset: 3px; cursor: help; }
  .info-btn.words:hover, .info-btn.words[aria-expanded='true'] { background: none; text-decoration-color: var(--text-primary); }
  @media (pointer: coarse) {
    .info-btn::after { content: ''; position: absolute; inset: calc((var(--control-sm) - 44px) / 2); }
    .info-btn.words::after { inset: -12px -4px; }
  }
  .info-pop {
    position: fixed; inset: 0 auto auto 0; margin: 0; width: max-content; max-width: min(320px, calc(100vw - 32px));
    padding: var(--space-3); border: 1px solid var(--line-default); border-radius: var(--radius-lg);
    background: var(--bg-overlay); color: var(--text-secondary); box-shadow: var(--shadow-md);
    font-size: var(--type-base-size); line-height: var(--type-base-line); font-weight: var(--weight-regular);
    text-align: left; white-space: normal; overflow-y: auto; overscroll-behavior: contain; z-index: var(--z-tooltip);
  }
  .info-text { display: block; max-inline-size: var(--measure); }
  .info-how { margin-top: var(--space-2); }
  .info-how summary { display: inline-flex; align-items: center; min-height: 24px; color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; cursor: pointer; list-style: none; }
  .info-how summary::-webkit-details-marker { display: none; }
  .info-how summary::after { content: ' ›'; white-space: pre; }
  .info-how[open] summary::after { content: ' ⌄'; }
  .info-how-body { display: block; margin-top: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  @media (pointer: coarse) { .info-how summary { min-height: 44px; } }
  .info-pop:not(:popover-open):not(.open) { display: none; }
  .info-pop:popover-open, .info-pop.open { animation: pop-in var(--dur-fast) var(--ease-out); }
  @keyframes pop-in { from { opacity: 0; } }
  .info-pop :global(b), .info-pop :global(dt) { color: var(--text-primary); font-weight: var(--weight-medium); }
`;
