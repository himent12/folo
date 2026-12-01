// @vitest-environment happy-dom
// Consolidated overlay & disclosure suites: Dialog, DialogStatus, backdropClose, sheetDrag, Menu, and InfoButton (desktop, phone, breakpoint).
import { flush, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { backdropClose, OPEN_GRACE_MS } from './backdrop';
import Dialog from './Dialog';
import DialogStatusRegion from './DialogStatus';
import { DialogStatus } from './feedback';
import InfoButton, { type InfoButtonProps } from './InfoButton';
import Menu, { type MenuItem, type MenuProps } from './Menu';
import { SHEET_CLOSE_PX, sheetDrag } from './sheetDrag';
import { fireKey, firePointer, hostEl, InfoPanel, makeRect, mountUi, onTeardown, setViewportWidth, stubDescriptor, stubDialogPolyfill, stubMatchMedia, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);
const settle = async () => { flush(); await tick(); };

describe('Dialog, DialogStatus, backdropClose, and sheetDrag', () => {
  const setupDialog = (oncloseImpl?: () => void) => {
    stubDialogPolyfill();
    if (!window.matchMedia) stubMatchMedia(() => false);
    const opener = hostEl('button');
    opener.textContent = 'Open'; opener.focus();
    expect(document.activeElement).toBe(opener);
    const open = signal(true), onclose = vi.fn(oncloseImpl);
    const { target, unmount } = mountUi(() => <Dialog open={open.get()} title="Confirm" onclose={onclose} />);
    return { opener, open, onclose, dialog: target.querySelector<HTMLDialogElement>('dialog')!, unmount };
  };

  it('returns focus on normal close, unmount while open, and synchronous cancel/Close before native close event', () => {
    const a = setupDialog();
    expect(a.dialog.open).toBe(true); expect(document.activeElement).toBe(a.dialog);
    a.dialog.open = false; a.dialog.dispatchEvent(new Event('close')); flush();
    expect(a.onclose).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(a.opener);
    teardownUi();

    const b = setupDialog();
    expect(b.dialog.open).toBe(true); expect(document.activeElement).toBe(b.dialog);
    b.unmount();
    expect(b.onclose).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(b.opener);
    teardownUi();

    const c = setupDialog(() => c.open.set(false));
    expect(c.dialog.open).toBe(true);
    vi.spyOn(c.dialog, 'close').mockImplementation(() => { c.dialog.open = false; });
    const cancel = new Event('cancel', { cancelable: true });
    c.dialog.dispatchEvent(cancel);
    expect(cancel.defaultPrevented).toBe(true);
    expect(c.dialog.open).toBe(false);
    expect(c.onclose).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(c.opener);
    c.dialog.dispatchEvent(new Event('close'));
    expect(c.onclose).toHaveBeenCalledTimes(1);
    c.open.set(true); flush();
    expect(c.dialog.open).toBe(true);
    c.dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!.click();
    expect(c.dialog.open).toBe(false);
    expect(c.onclose).toHaveBeenCalledTimes(2);
    expect(document.activeElement).toBe(c.opener);
    c.dialog.dispatchEvent(new Event('close'));
    expect(c.onclose).toHaveBeenCalledTimes(2);
  });

  it('DialogStatus clears replaced-tone notices cleanly and formats backticked code in detail', () => {
    const errors: unknown[] = [];
    vi.spyOn(console, 'error').mockImplementation((...a) => void errors.push(a));
    const status = new DialogStatus();
    const { target } = mountUi(() => <DialogStatusRegion status={status} />);
    for (const show of [() => status.error(new Error('disk on fire'), 'Could not remove'), () => status.success('Done')]) {
      show(); flush();
      status.error(new Error('again'), 'Could not remove'); flush();
      expect(target.querySelector('[role=alert] [data-notice]')?.textContent).toContain('again');
      expect(() => { status.clear(); flush(); }).not.toThrow();
      expect(target.querySelector('[data-notice]')).toBeNull();
    }
    expect(errors).toEqual([]);
    status.error(new Error('unused'), 'Claude Code could not label it again');
    status.show('error', 'Claude Code could not label it again', '`claude` printed no result. Run `claude -p hi` in a terminal.');
    flush();
    const detail = target.querySelector('.detail')!;
    expect(detail.textContent).toBe('claude printed no result. Run claude -p hi in a terminal.');
    expect([...detail.querySelectorAll('code')].map((x) => x.textContent)).toEqual(['claude', 'claude -p hi']);
  });

  it('backdropClose ignores opening double-click spillover, prevents selection, and closes on deliberate backdrop presses', () => {
    vi.useFakeTimers();
    const dialog = document.createElement('dialog'), inside = dialog.appendChild(document.createElement('button'));
    let closed = 0;
    const b = backdropClose(() => dialog, () => closed++);
    const pagePress = (x: number, y: number) => {
      document.dispatchEvent(new PointerEvent('pointerdown', { clientX: x, clientY: y }));
      document.dispatchEvent(new PointerEvent('pointerup', { clientX: x, clientY: y }));
    };
    const press = (down: Element, up: Element, x = 100, y = 100) => {
      b.onpointerdown({ target: down, clientX: x, clientY: y } as unknown as PointerEvent);
      b.onclick({ target: up } as unknown as MouseEvent);
    };
    pagePress(100, 100); b.opened(); vi.advanceTimersByTime(120); press(dialog, dialog, 101, 99);
    expect(closed).toBe(0);
    vi.advanceTimersByTime(OPEN_GRACE_MS); press(inside, dialog);
    expect(closed).toBe(0);
    press(dialog, dialog);
    expect(closed).toBe(1);

    const mousedown = () => { const e = new MouseEvent('mousedown', { cancelable: true, detail: 2 }); b.onmousedown(e); return e.defaultPrevented; };
    pagePress(100, 100); b.opened(); vi.advanceTimersByTime(120);
    b.onpointerdown({ target: inside, clientX: 102, clientY: 101 } as unknown as PointerEvent);
    expect(mousedown()).toBe(true);
    vi.advanceTimersByTime(OPEN_GRACE_MS);
    b.onpointerdown({ target: inside, clientX: 102, clientY: 101 } as unknown as PointerEvent);
    expect(mousedown()).toBe(false);

    pagePress(100, 100); vi.advanceTimersByTime(2000); b.opened(); vi.advanceTimersByTime(50); press(dialog, dialog);
    expect(closed).toBe(2);
    pagePress(100, 100); b.opened(); vi.advanceTimersByTime(450); press(dialog, dialog, 600, 400);
    expect(closed).toBe(3);
    pagePress(100, 100); b.opened(); vi.advanceTimersByTime(100); press(inside, inside, 100, 100); vi.advanceTimersByTime(100); press(dialog, dialog, 100, 100);
    expect(closed).toBe(4);
  });

  it('sheetDrag closes past threshold, springs back on short/cancelled pulls, manages pointer capture, and keeps inner button clicks', () => {
    const pointer = (type: string, y: number, target: Element) => {
      const e = new MouseEvent(type, { bubbles: true, clientY: y, button: 0 }) as MouseEvent & { pointerId: number };
      Object.defineProperty(e, 'pointerId', { value: 1 });
      target.dispatchEvent(e);
    };
    const makeSheet = () => {
      const sheet = hostEl('div'), head = hostEl('div', sheet), close = vi.fn();
      const a = sheetDrag(head, { sheet: () => sheet, close });
      onTeardown(() => a.destroy());
      return { sheet, head, close };
    };

    const s1 = makeSheet();
    pointer('pointerdown', 100, s1.head); pointer('pointermove', 120, s1.head);
    expect(s1.sheet.style.transform).toBe('translateY(20px)');
    pointer('pointerup', 120, s1.head);
    expect(s1.close).not.toHaveBeenCalled(); expect(s1.sheet.style.transform).toBe('');
    pointer('pointerdown', 100, s1.head); pointer('pointermove', 100 + SHEET_CLOSE_PX + 8, s1.head); pointer('pointerup', 100 + SHEET_CLOSE_PX + 8, s1.head);
    expect(s1.close).toHaveBeenCalledOnce();
    teardownUi();

    const s2 = makeSheet();
    for (const type of ['pointercancel', 'lostpointercapture']) {
      pointer('pointerdown', 100, s2.head); pointer('pointermove', 100 + SHEET_CLOSE_PX * 3, s2.head);
      expect(s2.sheet.style.transform).toBe(`translateY(${SHEET_CLOSE_PX * 3}px)`);
      pointer(type, 100 + SHEET_CLOSE_PX * 3, s2.head);
      expect(s2.close, type).not.toHaveBeenCalled();
      expect([s2.sheet.style.transform, s2.sheet.style.transition], type).toEqual(['', '']);
      pointer('pointermove', 100 + SHEET_CLOSE_PX * 4, s2.head);
      expect(s2.sheet.style.transform, type).toBe('');
      pointer('pointerup', 100 + SHEET_CLOSE_PX * 4, s2.head);
      expect(s2.close, type).not.toHaveBeenCalled();
    }
    pointer('pointerdown', 100, s2.head); pointer('pointermove', 100 + SHEET_CLOSE_PX + 8, s2.head); pointer('pointerup', 100 + SHEET_CLOSE_PX + 8, s2.head);
    expect(s2.close).toHaveBeenCalledOnce();
    teardownUi();

    const s3 = makeSheet();
    let captured: number | null = null;
    const set = vi.fn((id: number) => (captured = id)), release = vi.fn((id: number) => { if (captured === id) captured = null; });
    Object.assign(s3.head, { setPointerCapture: set, releasePointerCapture: release, hasPointerCapture: (id: number) => captured === id });
    for (const type of ['pointerup', 'pointercancel']) {
      pointer('pointerdown', 100, s3.head);
      expect(set, type).toHaveBeenLastCalledWith(1); expect(captured, type).toBe(1);
      pointer('pointermove', 110, s3.head); pointer(type, 110, s3.head);
      expect(release, type).toHaveBeenLastCalledWith(1); expect(captured, type).toBeNull();
    }
    expect(set).toHaveBeenCalledTimes(2); expect(s3.close).not.toHaveBeenCalled();
    teardownUi();

    const s4 = makeSheet(), btn = hostEl('button', s4.head);
    pointer('pointerdown', 100, btn); pointer('pointermove', 200, s4.head); pointer('pointerup', 200, s4.head);
    expect(s4.close).not.toHaveBeenCalled(); expect(s4.sheet.style.transform).toBe('');
  });
});

describe('Menu', () => {
  const setupMenu = (props: MenuProps) => {
    const { target, unmount } = mountUi(() => <Menu {...props} />);
    const trigger = target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    return { target, trigger, unmount, openMenu: async () => { trigger.click(); await settle(); } };
  };
  const stubFixedLayout = (top: number, h: number) => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => makeRect({ left: 900, top, width: 36, height: 36 }));
    for (const k of ['offsetHeight', 'scrollHeight', 'clientHeight'] as const)
      vi.spyOn(HTMLElement.prototype, k, 'get').mockImplementation(function (this: HTMLElement) { return this.getAttribute('role') === 'menu' ? h : 0; });
  };

  it('opens, runs actions, handles disabled/item removal/unmount focus recovery, and orders destructive items under separator', async () => {
    const run = vi.fn();
    const a = setupMenu({ label: 'More actions', items: [{ label: 'Delete', onclick: run }] });
    await a.openMenu();
    const item = a.target.querySelector<HTMLElement>('[role="menuitem"]')!;
    expect(document.activeElement).toBe(item);
    item.click(); flush();
    expect(run).toHaveBeenCalledOnce();
    expect(a.target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(a.trigger);
    teardownUi();

    const b = setupMenu({ label: 'More actions', items: [{ label: 'Open', href: '#/x' }] });
    await b.openMenu();
    fireKey(b.target.querySelector('[role="menu"]')!, 'Escape'); flush();
    expect(b.target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(b.trigger);
    teardownUi();

    const disabled = signal(true);
    const c = mountUi(() => <Menu label="Export benchmarks" text="Export" disabled={disabled.get()} items={[{ label: 'Export CSV', onclick: vi.fn() }]} />);
    const cTrig = c.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    expect([cTrig.textContent?.trim(), cTrig.classList.contains('square'), cTrig.disabled]).toEqual(['Export', false, true]);
    fireKey(cTrig, 'ArrowDown'); flush(); expect(c.target.querySelector('[role="menu"]')).toBeNull();
    disabled.set(false); flush(); cTrig.click(); await settle(); expect(c.target.querySelector('[role="menu"]')).not.toBeNull();
    disabled.set(true); flush(); expect(c.target.querySelector('[role="menu"]')).toBeNull();
    teardownUi();

    const items = signal(['Edit', 'Export CSV', 'Export JSON'].map((label) => ({ label, onclick: () => {} })));
    const d = mountUi(() => <Menu label="More benchmark actions" items={items.get()} />);
    const dTrig = d.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    dTrig.click(); await settle();
    const menuItems = () => [...d.target.querySelectorAll<HTMLElement>('[role="menuitem"]')];
    menuItems()[2]!.focus(); expect(document.activeElement).toBe(menuItems()[2]);
    items.set([{ label: 'Edit', onclick: () => {} }]); await settle();
    expect(d.target.querySelector('[role="menu"]')).not.toBeNull();
    expect(document.activeElement).toBe(menuItems()[0]);
    items.set([]); await settle();
    expect(d.target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(dTrig);
    teardownUi();

    const outside = hostEl('button'); outside.textContent = 'Outside';
    const items2 = signal([{ label: 'One', onclick: () => {} }, { label: 'Two', onclick: () => {} }]);
    const e = mountUi(() => <Menu label="More actions" items={items2.get()} />);
    e.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!.click(); await settle();
    items2.set([{ label: 'One', onclick: () => {} }]); flush();
    e.unmount(); outside.focus(); await tick();
    expect(document.activeElement).toBe(outside);
    teardownUi();

    const orderItems: MenuItem[] = [{ label: 'Delete run', danger: true, onclick: () => {} }, { label: 'Open model', onclick: () => {} }, { label: 'Try model', onclick: () => {} }];
    const f = setupMenu({ label: 'More run actions', items: orderItems });
    f.trigger.click(); flush();
    const list = f.target.querySelector('[role="menu"]')!;
    expect([...list.querySelectorAll('[role="menuitem"]')].map((el) => el.textContent?.trim())).toEqual(['Open model', 'Try model', 'Delete run']);
    expect(list.querySelector('[role="separator"] + [role="menuitem"]')?.textContent?.trim()).toBe('Delete run');
  });

  it('supports keyboard arrows, Home/End, typeahead, Escape propagation/occlusion, phone sheet, and fixed viewport placement', async () => {
    const kItems = ['Compare', 'Delete run', 'Duplicate', 'Open model'].map((label) => ({ label, onclick: () => {} }));
    const m = setupMenu({ label: 'More actions', items: kItems });
    const key = (k: string, el: Element = m.target.querySelector('[role="menu"]')!) => fireKey(el, k);
    const focused = () => (document.activeElement as HTMLElement | null)?.textContent?.trim();
    m.trigger.focus(); key('ArrowDown', m.trigger); await settle(); expect(focused()).toBe('Compare');
    key('Escape'); flush(); key('ArrowUp', m.trigger); await settle(); expect(focused()).toBe('Open model');
    key('Home'); expect(focused()).toBe('Compare');
    key('End'); expect(focused()).toBe('Open model');
    key('Home'); key('d'); expect(focused()).toBe('Delete run');
    key('d'); expect(focused()).toBe('Duplicate');

    const docEsc = vi.fn(), winEsc = vi.fn();
    const onDoc = (e: KeyboardEvent) => e.key === 'Escape' && docEsc(e), onWin = (e: KeyboardEvent) => e.key === 'Escape' && winEsc(e);
    document.addEventListener('keydown', onDoc); window.addEventListener('keydown', onWin);
    onTeardown(() => { document.removeEventListener('keydown', onDoc); window.removeEventListener('keydown', onWin); });
    (document.activeElement as HTMLElement | null)?.blur();
    key('ArrowUp'); expect(focused()).toBe('Open model');
    key('Escape'); flush();
    expect(docEsc).not.toHaveBeenCalled(); expect(document.activeElement).toBe(m.trigger);

    await m.openMenu(); m.trigger.focus(); fireKey(m.trigger, 'Escape'); flush();
    expect(m.target.querySelector('[role="menu"]')).toBeNull();
    expect(document.activeElement).toBe(m.trigger); expect(winEsc).not.toHaveBeenCalled();
    await m.openMenu();
    const dlg = hostEl('dialog'); dlg.open = true; fireKey(dlg, 'Escape'); flush();
    expect(m.target.querySelector('[role="menu"]')).not.toBeNull();
    teardownUi();

    setViewportWidth(390);
    const run = vi.fn();
    const ph1 = setupMenu({ label: 'More run actions', items: [{ label: 'Remove from queue', onclick: run }] });
    expect(ph1.target.querySelector('[role="menu"]')).toBeNull();
    await ph1.openMenu();
    expect(ph1.target.querySelector('.list')).toBeNull();
    const phMenu = ph1.target.querySelector('dialog [role="menu"]')!;
    expect(phMenu).not.toBeNull();
    expect(phMenu.closest('dialog')?.querySelector('h2')?.textContent).toBe('More run actions');
    phMenu.querySelector<HTMLElement>('[role="menuitem"]')!.click(); await tick(); flush();
    expect(run).toHaveBeenCalledOnce();
    teardownUi();

    setViewportWidth(390);
    const ph2 = setupMenu({ label: 'More run actions', items: ['Start next', 'Remove from queue', 'Duplicate'].map((label) => ({ label, onclick: () => {} })) });
    await ph2.openMenu();
    const dialog = ph2.target.querySelector('dialog')!, menu2 = dialog.querySelector('[role="menu"]')!;
    const text = (el: Element | null) => el?.textContent?.trim() || el?.getAttribute('aria-label');
    const sequence = () => [...dialog.querySelectorAll<HTMLElement>('button, a[href]')].filter((el) => el.tabIndex >= 0).map(text);
    expect(text(document.activeElement)).toBe('Start next');
    expect(sequence()).toEqual(['Close', 'Start next']);
    fireKey(menu2, 'ArrowDown'); flush();
    expect(text(document.activeElement)).toBe('Remove from queue');
    expect(sequence()).toEqual(['Close', 'Remove from queue']);
    dialog.querySelector<HTMLElement>('button[aria-label="Close"]')!.focus(); flush();
    expect(sequence()).toEqual(['Close', 'Remove from queue']);
    teardownUi();

    const openAt = async (top: number, h = 120) => {
      stubFixedLayout(top, h);
      const res = setupMenu({ label: 'Actions for r', items: [{ label: 'Open model', href: '#/m' }, { label: 'Try in Playground', href: '#/p' }, { label: 'Delete run', danger: true, onclick: () => {} }], fixed: true });
      await res.openMenu(); flush();
      const { top: placed, maxHeight } = res.target.querySelector<HTMLElement>('[role="menu"]')!.style;
      res.unmount(); vi.restoreAllMocks();
      return { top: placed, max: maxHeight };
    };
    const tall = window.innerHeight, low = window.innerHeight - 140;
    expect(await openAt(100)).toEqual({ top: `${100 + 36 + 6}px`, max: '' });
    expect(await openAt(window.innerHeight - 40)).toEqual({ top: `${window.innerHeight - 40 - 6 - 120}px`, max: '' });
    expect(await openAt(100, tall)).toEqual({ top: `${100 + 36 + 6}px`, max: `${window.innerHeight - 8 - (100 + 36 + 6)}px` });
    expect(await openAt(low, tall)).toEqual({ top: '8px', max: `${low - 6 - 8}px` });

    let isPhone = true;
    const mm = stubMatchMedia(() => isPhone);
    stubFixedLayout(120, 100);
    const sw = setupMenu({ label: 'Actions', items: [{ label: 'Open model', href: '#/m' }, { label: 'Delete', danger: true, onclick: () => {} }], fixed: true });
    await sw.openMenu();
    expect(sw.target.querySelector('dialog [role="menu"]')).not.toBeNull();
    isPhone = false; mm.notify(); await tick(); flush();
    const desktopMenu = sw.target.querySelector<HTMLElement>('.list.fixed[role="menu"]')!;
    expect(desktopMenu).not.toBeNull();
    expect(desktopMenu.style.top).toBe(`${120 + 36 + 6}px`);
    expect(desktopMenu.contains(document.activeElement)).toBe(true);
    expect((document.activeElement as HTMLElement | null)?.getAttribute('role')).toBe('menuitem');
  });
});

describe('InfoButton', () => {
  const setup = (props: Partial<InfoButtonProps>) => {
    const { target } = mountUi(() => <InfoButton label="What the loss terms mean" {...props} />);
    return { target, button: target.querySelector<HTMLButtonElement>('button')! };
  };

  it('toggles popover, closes on Escape/outside, clamps expanded fold, drives inline controls, respects modal occlusion, and switches cleanly on phone/breakpoint', () => {
    const a = setup({ text: 'Box: how far predicted boxes are from the true ones.' });
    const pop = document.getElementById(a.button.getAttribute('aria-controls')!)!;
    expect([a.button.getAttribute('aria-label'), a.button.getAttribute('aria-expanded'), a.target.contains(pop)]).toEqual(['What the loss terms mean', 'false', true]);
    expect(pop.textContent).toContain('how far predicted boxes');
    firePointer(a.button, 'pointerdown'); a.button.click(); flush();
    expect([a.button.getAttribute('aria-expanded'), pop.classList.contains('open')]).toEqual(['true', true]);
    firePointer(a.button, 'pointerdown'); a.button.click(); flush();
    expect(a.button.getAttribute('aria-expanded')).toBe('false');
    teardownUi();

    const b = setup({ text: 'Size = √(box area ÷ image area).' });
    b.button.focus(); b.button.click(); flush(); expect(b.button.getAttribute('aria-expanded')).toBe('true');
    fireKey(document, 'Escape'); flush();
    expect(b.button.getAttribute('aria-expanded')).toBe('false'); expect(document.activeElement).toBe(b.button);
    b.button.click(); flush(); firePointer(document.body, 'pointerdown'); flush();
    expect(b.button.getAttribute('aria-expanded')).toBe('false');
    teardownUi();

    const c = setup({ text: 'Loss: how wrong the model is.', how: 'A long method.' });
    const cPop = document.getElementById(c.button.getAttribute('aria-controls')!)!;
    stubDescriptor(window, 'innerHeight', { value: 600 });
    let natural = 120;
    c.button.getBoundingClientRect = () => makeRect({ x: 300, y: 400, width: 24, height: 24 });
    cPop.getBoundingClientRect = () => makeRect({ x: 0, y: 0, width: 320, height: cPop.style.maxHeight ? parseFloat(cPop.style.maxHeight) : natural });
    flush(); c.button.click(); flush();
    const y = () => Number(cPop.style.translate.split(' ')[1]!.replace('px', ''));
    expect(y()).toBeGreaterThanOrEqual(424); expect(cPop.style.maxHeight).toBe('');
    natural = 500;
    const fold = cPop.querySelector<HTMLDetailsElement>('details.info-how')!;
    expect(fold.open).toBe(false); expect(fold.textContent).toContain('A long method.');
    fold.open = true; fold.dispatchEvent(new Event('toggle'));
    const h = parseFloat(cPop.style.maxHeight);
    expect(h).toBeLessThan(500); expect(y()).toBeGreaterThanOrEqual(0); expect(y() + h).toBeLessThanOrEqual(400);
    teardownUi();

    const region = hostEl('dl'); region.id = 'metric-help';
    const d = setup({ label: 'What these metrics mean', controls: 'metric-help' });
    expect([d.button.getAttribute('aria-controls'), d.target.querySelector('[popover], .info-pop')]).toEqual(['metric-help', null]);
    d.button.click(); flush(); expect(d.button.getAttribute('aria-expanded')).toBe('true');
    firePointer(region, 'pointerdown'); flush(); expect(d.button.getAttribute('aria-expanded')).toBe('true');
    fireKey(document, 'Escape'); flush(); expect(d.button.getAttribute('aria-expanded')).toBe('false');
    teardownUi();

    const e = setup({ text: 'Background help.' });
    e.button.click(); flush(); expect(e.button.getAttribute('aria-expanded')).toBe('true');
    const dlg = hostEl('dialog'); dlg.open = true;
    const inner = hostEl('button', dlg);
    let dialogSawEsc = false;
    const onDialogKey = (ev: KeyboardEvent) => { if (ev.key === 'Escape') dialogSawEsc = true; };
    dlg.addEventListener('keydown', onDialogKey); onTeardown(() => dlg.removeEventListener('keydown', onDialogKey));
    firePointer(inner, 'pointerdown'); flush(); expect(e.button.getAttribute('aria-expanded')).toBe('true');
    fireKey(inner, 'Escape'); flush(); expect([dialogSawEsc, e.button.getAttribute('aria-expanded')]).toEqual([true, 'true']);
    teardownUi();

    stubMatchMedia((q) => q.includes('max-width: 767px'));
    const ph = mountUi(() => <InfoPanel />);
    const phBtn = ph.target.querySelector<HTMLButtonElement>('button.info-btn')!;
    const phReg = document.getElementById(phBtn.getAttribute('aria-controls')!)!;
    expect([phReg.classList.contains('info-region'), phReg.previousElementSibling?.tagName, ph.target.querySelector('.info-pop'), phReg.hidden]).toEqual([true, 'HEADER', null, true]);
    phBtn.click(); flush();
    expect([phBtn.getAttribute('aria-expanded'), phReg.hidden]).toEqual(['true', false]);
    expect(phReg.textContent).toContain('Size = √(box area');
    phBtn.click(); flush();
    expect([phBtn.getAttribute('aria-expanded'), phReg.hidden]).toEqual(['false', true]);
    teardownUi();

    const shown = new WeakSet<Element>(), realMatches = Element.prototype.matches;
    stubDescriptor(HTMLElement.prototype as unknown as Record<string, unknown>, 'showPopover', { value(this: HTMLElement) { shown.add(this); }, writable: true });
    stubDescriptor(HTMLElement.prototype as unknown as Record<string, unknown>, 'hidePopover', { value(this: HTMLElement) { shown.delete(this); }, writable: true });
    stubDescriptor(Element.prototype, 'matches', { value(this: Element, q: string) { return q === ':popover-open' ? shown.has(this) : realMatches.call(this, q); }, writable: true });
    let phone = true;
    const mm = stubMatchMedia((q) => q.includes('max-width: 767px') && phone);
    const bp = mountUi(() => <InfoPanel />), bpBtn = bp.target.querySelector<HTMLButtonElement>('button.info-btn')!;
    bpBtn.click(); flush();
    const bpReg = document.getElementById(bpBtn.getAttribute('aria-controls')!)!;
    expect([bpReg.classList.contains('info-region'), bpReg.hidden]).toEqual([true, false]);
    phone = false; mm.notify();
    const bpPop = bp.target.querySelector<HTMLElement>('.info-pop')!;
    expect(bpPop).not.toBeNull();
    expect([bpBtn.getAttribute('aria-controls'), shown.has(bpPop), bpBtn.getAttribute('aria-expanded'), bpReg.hidden]).toEqual([bpPop.id, true, 'true', true]);
    phone = true; mm.notify();
    expect([bp.target.querySelector('.info-pop'), bpBtn.getAttribute('aria-expanded'), bpReg.hidden]).toEqual([null, 'true', false]);
    expect(bpReg.textContent).toContain('Size = √(box area');
  });
});
