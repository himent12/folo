// @vitest-environment happy-dom
import { flush, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import Menu, { type MenuItem, type MenuProps } from './Menu';
import { fireKey, hostEl, makeRect, mountUi, onTeardown, setViewportWidth, stubMatchMedia, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

const settle = async () => { flush(); await tick(); };
function setupMenu(props: MenuProps) {
  const { target, unmount } = mountUi(() => <Menu {...props} />);
  const trigger = target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
  return { target, trigger, unmount, openMenu: async () => { trigger.click(); await settle(); } };
}
function stubFixedLayout(top: number, h: number) {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => makeRect({ left: 900, top, width: 36, height: 36 }));
  for (const k of ['offsetHeight', 'scrollHeight', 'clientHeight'] as const) {
    vi.spyOn(HTMLElement.prototype, k, 'get').mockImplementation(function (this: HTMLElement) { return this.getAttribute('role') === 'menu' ? h : 0; });
  }
}

describe('Menu', () => {
  it('opens from the keyboard and returns focus to its trigger when an action runs', async () => {
    const run = vi.fn();
    const { target, trigger, openMenu } = setupMenu({ label: 'More actions', items: [{ label: 'Delete', onclick: run }] });
    await openMenu();
    const item = target.querySelector<HTMLElement>('[role="menuitem"]')!;
    expect(document.activeElement).toBe(item);
    item.click();
    flush();
    expect(run).toHaveBeenCalledOnce();
    expect(target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('closes on Escape and refocuses the trigger', async () => {
    const { target, trigger, openMenu } = setupMenu({ label: 'More actions', items: [{ label: 'Open', href: '#/x' }] });
    await openMenu();
    fireKey(target.querySelector('[role="menu"]')!, 'Escape');
    flush();
    expect(target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('supports visible trigger text, blocks opening when disabled, and closes if disabled while open', async () => {
    const disabled = signal(true);
    const { target } = mountUi(() => <Menu label="Export benchmarks" text="Export" disabled={disabled.get()} items={[{ label: 'Export CSV', onclick: vi.fn() }]} />);
    const trigger = target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    expect(trigger.textContent?.trim()).toBe('Export');
    expect(trigger.classList.contains('square')).toBe(false);
    expect(trigger.disabled).toBe(true);
    fireKey(trigger, 'ArrowDown');
    flush();
    expect(target.querySelector('[role="menu"]')).toBeNull();

    disabled.set(false);
    flush();
    trigger.click();
    await settle();
    expect(target.querySelector('[role="menu"]')).not.toBeNull();

    disabled.set(true);
    flush();
    expect(target.querySelector('[role="menu"]')).toBeNull();
  });

  it('recovers keyboard focus when focused items disappear while open, and closes back to trigger if emptied', async () => {
    const items = signal(['Edit', 'Export CSV', 'Export JSON'].map((label) => ({ label, onclick: () => {} })));
    const { target } = mountUi(() => <Menu label="More benchmark actions" items={items.get()} />);
    const trigger = target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    trigger.click();
    await settle();
    const menuItems = () => [...target.querySelectorAll<HTMLElement>('[role="menuitem"]')];
    menuItems()[2]!.focus();
    expect(document.activeElement).toBe(menuItems()[2]);

    items.set([{ label: 'Edit', onclick: () => {} }]);
    await settle();
    expect(target.querySelector('[role="menu"]')).not.toBeNull();
    expect(document.activeElement).toBe(menuItems()[0]);

    items.set([]);
    await settle();
    expect(target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('unmounting an open menu while focus recovery is pending does not throw or steal focus', async () => {
    const outside = hostEl('button');
    outside.textContent = 'Outside';
    const items = signal([{ label: 'One', onclick: () => {} }, { label: 'Two', onclick: () => {} }]);
    const { target, unmount } = mountUi(() => <Menu label="More actions" items={items.get()} />);
    target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!.click();
    await settle();
    items.set([{ label: 'One', onclick: () => {} }]);
    flush();
    unmount();
    outside.focus();
    await tick();
    expect(document.activeElement).toBe(outside);
  });
});

describe('Menu order', () => {
  it('puts a destructive item last, under a separator, whatever order it was given in', () => {
    const items: MenuItem[] = [{ label: 'Delete run', danger: true, onclick: () => {} }, { label: 'Open model', onclick: () => {} }, { label: 'Try model', onclick: () => {} }];
    const { target, trigger } = setupMenu({ label: 'More run actions', items });
    trigger.click();
    flush();
    const list = target.querySelector('[role="menu"]')!;
    expect([...list.querySelectorAll('[role="menuitem"]')].map((e) => e.textContent?.trim())).toEqual(['Open model', 'Try model', 'Delete run']);
    expect(list.querySelector('[role="separator"] + [role="menuitem"]')?.textContent?.trim()).toBe('Delete run');
  });
});

describe('Menu keyboard', () => {
  const items = ['Compare', 'Delete run', 'Duplicate', 'Open model'].map((label) => ({ label, onclick: () => {} }));
  const setup = () => {
    const m = setupMenu({ label: 'More actions', items });
    return { ...m, key: (k: string, el: Element = m.target.querySelector('[role="menu"]')!) => fireKey(el, k), focused: () => (document.activeElement as HTMLElement | null)?.textContent?.trim() };
  };

  it('ArrowDown on the button opens on the first item, ArrowUp on the last', async () => {
    const { trigger, key, focused } = setup();
    trigger.focus();
    key('ArrowDown', trigger);
    await settle();
    expect(focused()).toBe('Compare');
    key('Escape');
    flush();
    key('ArrowUp', trigger);
    await settle();
    expect(focused()).toBe('Open model');
  });

  it('Home and End go to the ends; a letter moves to the next item starting with it', async () => {
    const { openMenu, key, focused } = setup();
    await openMenu();
    key('End'); expect(focused()).toBe('Open model');
    key('Home'); expect(focused()).toBe('Compare');
    key('d'); expect(focused()).toBe('Delete run');
    key('d'); expect(focused()).toBe('Duplicate');
  });

  it('ArrowUp from unfocused menu lands on last item, and Escape stops propagation to document', async () => {
    const { trigger, openMenu, key, focused } = setup();
    const docEsc = vi.fn();
    const onDoc = (e: KeyboardEvent) => e.key === 'Escape' && docEsc(e);
    document.addEventListener('keydown', onDoc);
    onTeardown(() => document.removeEventListener('keydown', onDoc));
    await openMenu();
    (document.activeElement as HTMLElement | null)?.blur();
    key('ArrowUp');
    expect(focused()).toBe('Open model');
    key('Escape');
    flush();
    expect(docEsc).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(trigger);
  });

  it('closes on Escape even when focus is on the trigger or outside the menu, unless occluded by a modal dialog', async () => {
    const { target, trigger, openMenu } = setup();
    const winEsc = vi.fn();
    const onWin = (e: KeyboardEvent) => e.key === 'Escape' && winEsc(e);
    window.addEventListener('keydown', onWin);
    onTeardown(() => window.removeEventListener('keydown', onWin));
    await openMenu();
    trigger.focus();
    fireKey(trigger, 'Escape');
    flush();
    expect(target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(trigger);
    expect(winEsc).not.toHaveBeenCalled();

    await openMenu();
    const dialog = hostEl('dialog');
    dialog.open = true;
    fireKey(dialog, 'Escape');
    flush();
    expect(target.querySelector('[role="menu"]')).not.toBeNull();
  });
});

describe('Menu on a phone', () => {
  it('opens as the shared sheet, never a popover, and runs the action', async () => {
    setViewportWidth(390);
    const run = vi.fn();
    const { target, openMenu } = setupMenu({ label: 'More run actions', items: [{ label: 'Remove from queue', onclick: run }] });
    expect(target.querySelector('[role="menu"]')).toBeNull();
    await openMenu();
    expect(target.querySelector('.list')).toBeNull();
    const menu = target.querySelector('dialog [role="menu"]')!;
    expect(menu).not.toBeNull();
    expect(menu.closest('dialog')?.querySelector('h2')?.textContent).toBe('More run actions');
    menu.querySelector<HTMLElement>('[role="menuitem"]')!.click();
    await tick();
    flush();
    expect(run).toHaveBeenCalledOnce();
  });

  it('Tab from the sheet’s Close comes back to the actions', async () => {
    setViewportWidth(390);
    const { target, openMenu } = setupMenu({ label: 'More run actions', items: ['Start next', 'Remove from queue', 'Duplicate'].map((label) => ({ label, onclick: () => {} })) });
    await openMenu();
    const dialog = target.querySelector('dialog')!;
    const menu = dialog.querySelector('[role="menu"]')!;
    const text = (el: Element | null) => el?.textContent?.trim() || el?.getAttribute('aria-label');
    const sequence = () => [...dialog.querySelectorAll<HTMLElement>('button, a[href]')].filter((el) => el.tabIndex >= 0).map(text);
    expect(text(document.activeElement)).toBe('Start next');
    expect(sequence()).toEqual(['Close', 'Start next']);
    fireKey(menu, 'ArrowDown');
    flush();
    expect(text(document.activeElement)).toBe('Remove from queue');
    expect(sequence()).toEqual(['Close', 'Remove from queue']);
    dialog.querySelector<HTMLElement>('button[aria-label="Close"]')!.focus();
    flush();
    expect(sequence()).toEqual(['Close', 'Remove from queue']);
  });
});

describe('Menu placed on the viewport (fixed)', () => {
  async function openAt(top: number, h = 120) {
    stubFixedLayout(top, h);
    const items = [{ label: 'Open model', href: '#/m' }, { label: 'Try in Playground', href: '#/p' }, { label: 'Delete run', danger: true, onclick: () => {} }];
    const { target, openMenu, unmount } = setupMenu({ label: 'Actions for r', items, fixed: true });
    await openMenu();
    flush();
    const { top: placed, maxHeight } = target.querySelector<HTMLElement>('[role="menu"]')!.style;
    unmount();
    vi.restoreAllMocks();
    return { top: placed, max: maxHeight };
  }

  it('opens under its button where the list fits there', async () => {
    expect(await openAt(100)).toEqual({ top: `${100 + 36 + 6}px`, max: '' });
  });

  it('opens above its button near the window bottom, so its last item (Delete) stays reachable', async () => {
    const top = window.innerHeight - 40;
    expect(await openAt(top)).toEqual({ top: `${top - 6 - 120}px`, max: '' });
  });

  it('fits on neither side of a short window: takes the larger one, capped at the edge, and scrolls inside', async () => {
    const tall = window.innerHeight;
    expect(await openAt(100, tall)).toEqual({ top: `${100 + 36 + 6}px`, max: `${window.innerHeight - 8 - (100 + 36 + 6)}px` });
    const low = window.innerHeight - 140;
    expect(await openAt(low, tall)).toEqual({ top: '8px', max: `${low - 6 - 8}px` });
  });

  it('positions a fixed menu when media query switches from phone sheet to desktop popover while open', async () => {
    let isPhone = true;
    const mm = stubMatchMedia(() => isPhone);
    stubFixedLayout(120, 100);
    const { target, openMenu } = setupMenu({ label: 'Actions', items: [{ label: 'Open model', href: '#/m' }, { label: 'Delete', danger: true, onclick: () => {} }], fixed: true });
    await openMenu();
    expect(target.querySelector('dialog [role="menu"]')).not.toBeNull();

    isPhone = false;
    mm.notify();
    await tick();
    flush();
    const desktopMenu = target.querySelector<HTMLElement>('.list.fixed[role="menu"]')!;
    expect(desktopMenu).not.toBeNull();
    expect(desktopMenu.style.top).toBe(`${120 + 36 + 6}px`);
    expect(desktopMenu.contains(document.activeElement)).toBe(true);
    expect((document.activeElement as HTMLElement | null)?.getAttribute('role')).toBe('menuitem');
  });
});
