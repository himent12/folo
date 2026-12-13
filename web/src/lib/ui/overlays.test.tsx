// @vitest-environment happy-dom
import { flush, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { backdropClose, OPEN_GRACE_MS } from './backdrop';
import Dialog from './Dialog';
import DialogStatusRegion from './DialogStatus';
import { DialogStatus } from './feedback';
import InfoButton, { type InfoButtonProps } from './InfoButton';
import Menu, { type MenuProps } from './Menu';
import { SHEET_CLOSE_PX, sheetDrag } from './sheetDrag';
import { fireKey, firePointer, hostEl, InfoPanel, makeRect, mountUi, onTeardown, setViewportWidth, stubDescriptor, stubDialogPolyfill, stubMatchMedia, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);
const settle = async () => { flush(); await tick(); };

describe('Dialog, DialogStatus, backdropClose, and sheetDrag', () => {
  const setupDialog = (oncloseImpl?: () => void) => {
    stubDialogPolyfill();
    if (!window.matchMedia) stubMatchMedia(() => false);
    const opener = hostEl('button'); opener.textContent = 'Open'; opener.focus();
    const open = signal(true), onclose = vi.fn(oncloseImpl);
    const { target, unmount } = mountUi(() => <Dialog open={open.get()} title="Confirm" onclose={onclose} />);
    return { opener, open, onclose, dialog: target.querySelector<HTMLDialogElement>('dialog')!, unmount };
  };

  it('returns focus on close/unmount/cancel, clears DialogStatus, and handles backdropClose + sheetDrag', () => {
    const a = setupDialog();
    a.dialog.open = false; a.dialog.dispatchEvent(new Event('close')); flush();
    expect([a.onclose.mock.calls.length, document.activeElement === a.opener]).toEqual([1, true]);
    teardownUi();

    const b = setupDialog(); b.unmount();
    expect([b.onclose.mock.calls.length, document.activeElement === b.opener]).toEqual([0, true]);
    teardownUi();

    const c = setupDialog(() => c.open.set(false));
    vi.spyOn(c.dialog, 'close').mockImplementation(() => { c.dialog.open = false; });
    const cancel = new Event('cancel', { cancelable: true }); c.dialog.dispatchEvent(cancel);
    expect([cancel.defaultPrevented, c.dialog.open, c.onclose.mock.calls.length, document.activeElement === c.opener]).toEqual([true, false, 1, true]);
    c.dialog.dispatchEvent(new Event('close')); expect(c.onclose).toHaveBeenCalledTimes(1);
    c.open.set(true); flush();
    c.dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!.click();
    expect([c.dialog.open, c.onclose.mock.calls.length, document.activeElement === c.opener]).toEqual([false, 2, true]);
    teardownUi();

    const status = new DialogStatus(), { target } = mountUi(() => <DialogStatusRegion status={status} />);
    status.success('Done'); flush(); status.error(new Error('again'), 'Could not remove'); flush();
    expect(target.querySelector('[role=alert] [data-notice]')?.textContent).toContain('again');
    status.clear(); flush(); expect(target.querySelector('[data-notice]')).toBeNull();
    status.show('error', 'Failed', 'Run `claude -p hi` in a terminal.'); flush();
    expect([...target.querySelectorAll('.detail code')].map((x) => x.textContent)).toEqual(['claude -p hi']);
    teardownUi();

    vi.useFakeTimers();
    const dialog = document.createElement('dialog'), inside = dialog.appendChild(document.createElement('button'));
    let closed = 0;
    const bc = backdropClose(() => dialog, () => closed++);
    const press = (down: Element, up: Element, x = 100, y = 100) => {
      bc.onpointerdown({ target: down, clientX: x, clientY: y } as unknown as PointerEvent);
      bc.onclick({ target: up } as unknown as MouseEvent);
    };
    const pagePress = () => {
      document.dispatchEvent(new PointerEvent('pointerdown', { clientX: 100, clientY: 100 }));
      document.dispatchEvent(new PointerEvent('pointerup', { clientX: 100, clientY: 100 }));
    };
    pagePress(); bc.opened(); vi.advanceTimersByTime(120); press(dialog, dialog, 101, 99);
    pagePress(); bc.opened(); vi.advanceTimersByTime(120);
    const md = new MouseEvent('mousedown', { cancelable: true, detail: 2 });
    bc.onpointerdown({ target: inside, clientX: 102, clientY: 101 } as unknown as PointerEvent);
    bc.onmousedown(md);
    expect([closed, md.defaultPrevented]).toEqual([0, true]);
    vi.advanceTimersByTime(OPEN_GRACE_MS); press(inside, dialog); press(dialog, dialog);
    expect(closed).toBe(1);
    teardownUi();

    const sheet = hostEl('div'), head = hostEl('div', sheet), close = vi.fn();
    const aDrag = sheetDrag(head, { sheet: () => sheet, close }); onTeardown(() => aDrag.destroy());
    const ptr = (type: string, y: number, t: Element = head) => {
      const e = new MouseEvent(type, { bubbles: true, clientY: y, button: 0 });
      Object.defineProperty(e, 'pointerId', { value: 1 }); t.dispatchEvent(e);
    };
    ptr('pointerdown', 100); ptr('pointermove', 120); expect(sheet.style.transform).toBe('translateY(20px)');
    ptr('pointerup', 120); expect([close.mock.calls.length, sheet.style.transform]).toEqual([0, '']);
    ptr('pointerdown', 100); ptr('pointermove', 100 + SHEET_CLOSE_PX * 2); ptr('pointercancel', 100 + SHEET_CLOSE_PX * 2);
    expect([close.mock.calls.length, sheet.style.transform]).toEqual([0, '']);
    const btn = hostEl('button', head); ptr('pointerdown', 100, btn); ptr('pointermove', 200); ptr('pointerup', 200);
    expect(close).not.toHaveBeenCalled();
    ptr('pointerdown', 100); ptr('pointermove', 100 + SHEET_CLOSE_PX + 8); ptr('pointerup', 100 + SHEET_CLOSE_PX + 8);
    expect(close).toHaveBeenCalledOnce();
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

  it('handles actions, danger ordering, reactive item/disabled changes, keyboard navigation, phone sheet, and fixed placement', async () => {
    const run = vi.fn(), items = signal([{ label: 'Delete run', danger: true, onclick: run }, { label: 'Compare', onclick: () => {} }, { label: 'Duplicate', onclick: () => {} }]);
    const disabled = signal(true);
    const v = mountUi(() => <Menu label="More actions" text="Actions" disabled={disabled.get()} items={items.get()} />);
    const trig = v.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    fireKey(trig, 'ArrowDown'); flush(); expect(v.target.querySelector('[role="menu"]')).toBeNull();
    disabled.set(false); flush(); trig.focus(); fireKey(trig, 'ArrowDown'); await settle();
    const list = v.target.querySelector('[role="menu"]')!;
    expect([...list.querySelectorAll('[role="menuitem"]')].map((e) => e.textContent?.trim())).toEqual(['Compare', 'Duplicate', 'Delete run']);
    expect(list.querySelector('[role="separator"] + [role="menuitem"]')?.textContent?.trim()).toBe('Delete run');
    const focused = () => (document.activeElement as HTMLElement | null)?.textContent?.trim();
    fireKey(list, 'End'); expect(focused()).toBe('Delete run');
    fireKey(list, 'Home'); fireKey(list, 'd'); expect(focused()).toBe('Duplicate');
    fireKey(list, 'd'); expect(focused()).toBe('Delete run');
    (document.activeElement as HTMLElement).click(); flush();
    expect([run.mock.calls.length, v.target.querySelector('[role="menu"]'), document.activeElement === trig]).toEqual([1, null, true]);
    trig.click(); await settle();
    items.set([]); await settle(); expect([v.target.querySelector('[role="menu"]'), document.activeElement === trig]).toEqual([null, true]);
    teardownUi();

    const m = setupMenu({ label: 'More', items: [{ label: 'One', onclick: () => {} }] });
    const docEsc = vi.fn(); const onDoc = (e: KeyboardEvent) => e.key === 'Escape' && docEsc(e);
    document.addEventListener('keydown', onDoc); onTeardown(() => document.removeEventListener('keydown', onDoc));
    await m.openMenu();
    const dlg = hostEl('dialog'); dlg.open = true; fireKey(dlg, 'Escape'); flush();
    expect(m.target.querySelector('[role="menu"]')).not.toBeNull();
    dlg.remove(); docEsc.mockClear(); fireKey(m.target.querySelector('[role="menu"]')!, 'Escape'); flush();
    expect([docEsc.mock.calls.length, m.target.querySelector('[role="menu"]'), document.activeElement === m.trigger]).toEqual([0, null, true]);
    teardownUi();

    setViewportWidth(390);
    const phRun = vi.fn();
    const ph = setupMenu({ label: 'More run actions', items: [{ label: 'Start next', onclick: phRun }, { label: 'Duplicate', onclick: () => {} }] });
    await ph.openMenu();
    const phMenu = ph.target.querySelector('dialog [role="menu"]')!;
    expect(phMenu.closest('dialog')?.querySelector('h2')?.textContent).toBe('More run actions');
    phMenu.querySelector<HTMLElement>('[role="menuitem"]')!.click(); await settle();
    expect(phRun).toHaveBeenCalledOnce();
    teardownUi();

    let isPhone = true;
    const mm = stubMatchMedia(() => isPhone);
    stubFixedLayout(window.innerHeight - 40, 120);
    const sw = setupMenu({ label: 'Actions', items: [{ label: 'Open', href: '#/m' }, { label: 'Delete', danger: true, onclick: () => {} }], fixed: true });
    await sw.openMenu(); expect(sw.target.querySelector('dialog [role="menu"]')).not.toBeNull();
    isPhone = false; mm.notify(); await settle();
    const dm = sw.target.querySelector<HTMLElement>('.list.fixed[role="menu"]')!;
    expect([dm.style.top, dm.contains(document.activeElement)]).toEqual([`${window.innerHeight - 40 - 6 - 120}px`, true]);
  });
});

describe('InfoButton', () => {
  const setup = (props: Partial<InfoButtonProps>) => {
    const { target } = mountUi(() => <InfoButton label="What the loss terms mean" {...props} />);
    return { target, button: target.querySelector<HTMLButtonElement>('button')! };
  };

  it('toggles popover, clamps expanded fold, handles inline controls/occlusion, and switches phone/desktop breakpoints', () => {
    const a = setup({ text: 'Loss: how wrong.', how: 'A long method.' }), pop = document.getElementById(a.button.getAttribute('aria-controls')!)!;
    stubDescriptor(window, 'innerHeight', { value: 600 });
    let natural = 120;
    a.button.getBoundingClientRect = () => makeRect({ x: 300, y: 400, width: 24, height: 24 });
    pop.getBoundingClientRect = () => makeRect({ x: 0, y: 0, width: 320, height: pop.style.maxHeight ? parseFloat(pop.style.maxHeight) : natural });
    firePointer(a.button, 'pointerdown'); a.button.click(); flush();
    expect([a.button.getAttribute('aria-expanded'), pop.classList.contains('open')]).toEqual(['true', true]);
    natural = 500; const fold = pop.querySelector<HTMLDetailsElement>('details.info-how')!;
    fold.open = true; fold.dispatchEvent(new Event('toggle'));
    expect(parseFloat(pop.style.maxHeight)).toBeLessThan(500);
    const dlg = hostEl('dialog'); dlg.open = true; fireKey(hostEl('button', dlg), 'Escape'); flush();
    expect(a.button.getAttribute('aria-expanded')).toBe('true');
    dlg.remove(); a.button.focus(); fireKey(document, 'Escape'); flush();
    expect([a.button.getAttribute('aria-expanded'), document.activeElement === a.button]).toEqual(['false', true]);
    teardownUi();

    const region = hostEl('dl'); region.id = 'metric-help';
    const d = setup({ label: 'Metrics', controls: 'metric-help' });
    d.button.click(); flush(); firePointer(region, 'pointerdown'); flush();
    expect(d.button.getAttribute('aria-expanded')).toBe('true');
    fireKey(document, 'Escape'); flush(); expect(d.button.getAttribute('aria-expanded')).toBe('false');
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
    expect([shown.has(bpPop), bpBtn.getAttribute('aria-expanded'), bpReg.hidden]).toEqual([true, 'true', true]);
    phone = true; mm.notify();
    expect([bp.target.querySelector('.info-pop'), bpReg.hidden]).toEqual([null, false]);
  });
});
