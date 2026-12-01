/** Overflow menu ("⋯"): WAI-ARIA menu button on desktop and shared bottom sheet (`ui/Dialog`) on phones. */
import Ellipsis from '$icons/ellipsis';
import { computed, createUniqueId, css, defaults, Dynamic, effect, For, MediaQuery, onCleanup, signal, tick } from 'fw';
import { media } from '$lib/design/tokens';
import Button from './Button';
import Dialog from './Dialog';
import { isOccludedByDialog, on } from './internal';
import type { IconType } from './types';

export interface MenuItem {
  label: string;
  icon?: IconType;
  href?: string;
  onclick?: () => void;
  danger?: boolean;
}

export interface MenuProps {
  label: string;
  items: MenuItem[];
  variant?: 'secondary' | 'ghost';
  /** Custom trigger icon; defaults to the overflow ellipsis. */
  icon?: IconType;
  /** Optional visible button text beside the icon (keep `label` starting with this word per WCAG 2.5.3). */
  text?: string;
  disabled?: boolean;
  /** Place the list on the viewport so clipping ancestors (scrolling tables) never cut it off. */
  fixed?: boolean;
}

export default function Menu(props: MenuProps) {
  const p = defaults(props, { variant: 'secondary', icon: Ellipsis, disabled: false, fixed: false });
  const listId = `${createUniqueId()}-list`;
  const open = signal(false);
  const shown = computed(() => [...p.items.filter((i) => !i.danger), ...p.items.filter((i) => i.danger)]);
  const root = signal<HTMLElement>();
  const list = signal<HTMLElement>();
  const active = signal(0);
  const phone = new MediaQuery(media.phone, false);
  const at = signal<{ top: number; right: number; max: number | null } | null>(null);
  let alive = true;
  let typed = '';
  let typedAt = 0;
  onCleanup(() => { alive = false; });

  const entries = () => [...(list.get()?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [])];
  const focusTrigger = () => root.get()?.querySelector<HTMLElement>('button')?.focus();

  function place() {
    const r = root.get()?.getBoundingClientRect();
    if (!r) return;
    const el = list.get();
    const h = el ? el.scrollHeight + el.offsetHeight - el.clientHeight : 0;
    const below = r.bottom + 6;
    const roomBelow = window.innerHeight - 8 - below;
    const roomAbove = r.top - 14;
    let top = below;
    let max: number | null = null;
    if (h > roomBelow) {
      if (h <= roomAbove) top = r.top - 6 - h;
      else if (roomAbove > roomBelow) (top = 8), (max = Math.max(roomAbove, 44));
      else max = Math.max(roomBelow, 44);
    }
    at.set({ top, right: Math.max(8, window.innerWidth - r.right), max });
  }

  async function show(where: 'first' | 'last' = 'first') {
    if (p.disabled || !shown.get().length) return;
    if (p.fixed) place();
    active.set(where === 'first' ? 0 : shown.get().length - 1);
    open.set(true);
    await tick();
    if (!alive || !open.peek()) return;
    if (p.fixed) place();
    const all = entries();
    (where === 'first' ? all[0] : all.at(-1))?.focus();
  }

  const ontrigger = (e: KeyboardEvent) => {
    if (!p.disabled && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      e.preventDefault();
      void show(e.key === 'ArrowDown' ? 'first' : 'last');
    }
  };

  function hide(refocus = true) {
    open.set(false);
    if (refocus) focusTrigger();
  }

  async function choose(it: MenuItem) {
    if (!open.peek()) return;
    hide(true);
    if (phone.current) {
      await tick();
      if (!alive) return;
      focusTrigger();
    }
    it.onclick?.();
  }

  const onfocusin = (e: FocusEvent) => {
    const i = entries().indexOf(e.target as HTMLElement);
    if (i >= 0) active.set(i);
  };

  function onkeydown(e: KeyboardEvent) {
    const all = entries();
    const i = all.indexOf(document.activeElement as HTMLElement);
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      hide();
    } else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && all.length) {
      e.preventDefault();
      const d = e.key === 'ArrowDown' ? 1 : -1;
      all[i < 0 ? (d > 0 ? 0 : all.length - 1) : (i + d + all.length) % all.length]?.focus();
    } else if ((e.key === 'Home' || e.key === 'End') && all.length) {
      e.preventDefault();
      (e.key === 'Home' ? all[0] : all.at(-1))?.focus();
    } else if (e.key === 'Tab') {
      if (!phone.current) hide(false);
    } else if (e.key.length === 1 && e.key !== ' ' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      const now = Date.now();
      const k = e.key.toLowerCase();
      typed = now - typedAt < 500 && typed !== k ? typed + k : k;
      typedAt = now;
      const start = typed.length > 1 ? Math.max(0, i) : i + 1;
      [...all.slice(start), ...all.slice(0, start)].find((el) => el.textContent?.trim().toLowerCase().startsWith(typed))?.focus();
    }
  }

  effect(() => { if (p.disabled && open.peek()) open.set(false); });

  effect(() => {
    const isOpen = open.get();
    const items = shown.get();
    void phone.current;
    if (!isOpen) return;
    if (!items.length) return hide(true);
    const clamped = Math.min(active.peek(), items.length - 1);
    if (clamped !== active.peek()) active.set(clamped);
    void tick().then(() => {
      if (!alive || !open.peek()) return;
      const menuEl = list.peek();
      if (!menuEl || (document.activeElement && menuEl.contains(document.activeElement))) return;
      const all = entries();
      all[Math.min(active.peek(), all.length - 1)]?.focus();
    });
  });

  effect(() => {
    if (!open.get() || phone.current) return;
    if (p.fixed) {
      place();
      void tick().then(() => alive && open.peek() && !phone.current && p.fixed && place());
    }
    const off = [
      on<PointerEvent>(document, 'pointerdown', (e) => { const r = root.get(); if (r && !r.contains(e.target as Node)) hide(false); }),
      on<KeyboardEvent>(document, 'keydown', (e) => {
        if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing || isOccludedByDialog(root.get())) return;
        e.preventDefault();
        e.stopPropagation();
        hide(true);
      }),
      ...(p.fixed
        ? [
            on(window, 'scroll', (e) => !list.get()?.contains(e.target as Node) && hide(false), true),
            on(window, 'resize', (e) => !list.get()?.contains(e.target as Node) && hide(false)),
          ]
        : []),
    ];
    return () => off.forEach((f) => f());
  });

  const entriesList = () => (
    <For each={shown.get()} key={(it) => it.label}>
      {(it, i) => {
        const tabindex = () => (i() === Math.min(active.get(), shown.get().length - 1) ? 0 : -1);
        const icon = () => (it().icon ? <Dynamic component={it().icon} size={16} strokeWidth={1.75} aria-hidden="true" /> : null);
        return (
          <>
            {it().danger && i() > 0 && !shown.get()[i() - 1]!.danger ? <div class="sep" role="separator"></div> : null}
            {it().href ? (
              <a role="menuitem" tabindex={tabindex()} href={it().href} class:danger={!!it().danger} onclick={() => hide(false)}>{icon()}{it().label}</a>
            ) : (
              <button role="menuitem" tabindex={tabindex()} class:danger={!!it().danger} onclick={() => choose(it())}>{icon()}{it().label}</button>
            )}
          </>
        );
      }}
    </For>
  );

  const toggle = () => (open.get() ? hide() : show());

  return (
    <>
      <div class="menu" ref={root}>
        {p.text ? (
          <Button variant={p.variant} size={p.variant === 'ghost' ? 'sm' : undefined} icon={p.icon} disabled={p.disabled} aria-label={p.label} aria-haspopup="menu" aria-expanded={open.get()} aria-controls={listId} onclick={toggle} onkeydown={ontrigger}>{p.text}</Button>
        ) : (
          <Button variant={p.variant} size={p.variant === 'ghost' ? 'sm' : undefined} icon={p.icon} disabled={p.disabled} aria-label={p.label} title={p.label} aria-haspopup="menu" aria-expanded={open.get()} aria-controls={listId} onclick={toggle} onkeydown={ontrigger} />
        )}
        {open.get() && !phone.current ? (
          <div class="list" class:fixed={p.fixed} id={listId} role="menu" aria-label={p.label} ref={list} style:top={p.fixed && at.get() ? `${at.get()!.top}px` : undefined} style:right={p.fixed && at.get() ? `${at.get()!.right}px` : undefined} style:max-height={p.fixed && at.get()?.max != null ? `${at.get()!.max}px` : undefined} onkeydown={onkeydown} onfocusin={onfocusin}>
            {entriesList()}
          </div>
        ) : null}
      </div>
      {phone.current ? (
        <Dialog bind:open={open} title={p.label} size="sm">
          {open.get() ? <div class="sheet" id={listId} role="menu" aria-label={p.label} ref={list} onkeydown={onkeydown} onfocusin={onfocusin}>{entriesList()}</div> : null}
        </Dialog>
      ) : null}
    </>
  );
}

css`
  .menu { position: relative; display: inline-flex; }
  .list {
    position: absolute; top: calc(100% + 6px); right: 0; z-index: var(--z-overlay); min-width: 200px;
    padding: var(--space-1); background: var(--bg-overlay); border: 1px solid var(--line-default);
    border-radius: var(--radius-lg); box-shadow: var(--shadow-md); display: grid; animation: in var(--dur-fast) var(--ease-out);
  }
  .list.fixed { position: fixed; overflow-y: auto; overscroll-behavior: contain; }
  [role='menuitem'] { display: flex; align-items: center; gap: var(--space-2); height: 36px; padding: 0 var(--space-3); border-radius: var(--radius-md); color: var(--text-primary); text-align: left; white-space: nowrap; }
  [role='menuitem'] :global(svg) { color: var(--text-tertiary); }
  [role='menuitem']:hover { background: var(--bg-hover); }
  [role='menuitem']:focus-visible { background: var(--bg-hover); outline: var(--size-focus-ring) solid var(--focus); outline-offset: -2px; }
  [role='menuitem'].danger:is(:hover, :focus-visible) :global(svg) { color: var(--danger-text); }
  .sep { height: 1px; margin: var(--space-1) 0; background: var(--line-subtle); }
  .sheet .sep { margin: var(--space-1) var(--space-3); }
  @media (pointer: coarse) { [role='menuitem'] { height: 44px; } }
  @keyframes in { from { opacity: 0; transform: translateY(-2px); } }
  .sheet { display: grid; margin: 0 calc(-1 * var(--space-3)); }
  .sheet [role='menuitem'] { height: 44px; }
`;
