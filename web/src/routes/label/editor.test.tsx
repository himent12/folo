// @vitest-environment happy-dom
// Consolidated labeling editor tests: EditCanvas gestures/guards, saving/leave prompts, keys/focus/scroll/hover/undo/redo, ask-again/review/races, external-change conflicts (#318/#334), history, R11 locked drafts, and 1–9/U/D/P shortcuts.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Box, LabelImage } from '$lib/api/types';
import { boxRevision } from '$lib/label';
import { parse, router } from '$lib/router';
import { tabHistory } from '$lib/tabHistory.testing';
import { toast } from '$lib/ui/toast';
import LabelJobPage from '../LabelJob';
import { stubMatchMedia } from '../routeTestHarness.testing';
import EditCanvas, { duplicateBox, EditorHints, tidy } from './EditCanvas';
import {
  addBox, asking, boxBtn, boxCount, button, byAria, captureLabelStream, click, deferred, editor,
  editorStatus, firstSize, footer, holdApiMethod, inEditor, loadEditorImage, makeLabelImage, mockSoleImage,
  noteInput, openEditor, pressKey, q, qa, removeDialog, selectedSize, settle, stubClientSize, tick, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const hash = () => decodeURIComponent(location.hash);
const chips = () => qa<HTMLButtonElement>('.class-keys button.ck', editor()!);
const askBtn = () => until(() => { const b = inEditor('Ask Claude Code'); return b && !b.disabled ? b : null; }, 'agents loading');
const statusLine = () => editor()!.querySelector('.dialog-status')?.textContent ?? '';
const waitImage = async (id: string) => { await vi.waitFor(() => expect(router.route.query.get('image')).toBe(id)); await loadEditorImage(); };
const firstImage = async (job = 'lb_7c21') => (await hub.api.labelImages(job, { limit: 1 })).images[0]!;
const openModalOver = (html = '') => {
  const over = document.body.appendChild(document.createElement('dialog'));
  env.onCleanup(() => over.remove());
  if (html) over.innerHTML = html;
  over.showModal();
  return over;
};
const startPendingRemove = () => {
  const del = deferred(), spy = vi.spyOn(hub.api, 'deleteLabelImage').mockReturnValue(del.promise);
  click(inEditor('Remove image'));
  return { del, spy, confirm: () => click(button('Remove image', removeDialog()!)) };
};
const hoverTip = (el: Element) => {
  el.dispatchEvent(new PointerEvent('pointerenter', { bubbles: true })); vi.advanceTimersByTime(500);
  const text = document.getElementById('folo-tooltip')?.textContent ?? '';
  el.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true })); vi.advanceTimersByTime(200);
  return text;
};
const holdLoad = () => {
  const gate = deferred<boolean>(), list = hub.api.labelImages.bind(hub.api);
  const spy = vi.spyOn(hub.api, 'labelImages').mockImplementation((...a) => a[1]?.ids ? gate.promise.then((ok) => (ok ? list(...a) : Promise.reject(new Error('down')))) : list(...a));
  return { spy, go: () => gate.resolve(true), fail: () => gate.resolve(false) };
};
async function openFromGrid(job = 'lb_7c21') {
  const at = `#/datasets/label/${job}`;
  history.replaceState(history.state, '', at); router.route = parse(at); env.open(LabelJobPage);
  const cell = await until(() => env.target.querySelector<HTMLElement>('[data-i="0"]'), 'grid tile'), depth = history.length;
  cell.click(); await until(() => hash().includes('image=') && editor()?.open, 'editor open'); await loadEditorImage();
  return { depth };
}

describe('EditCanvas pointer gestures and cancel guards', () => {
  const img = makeLabelImage({ id: '1', file: 'a.jpg', width: 400, height: 300, status: 'labeled', source: 'agent' });
  const start: Box[] = [{ class: 0, x1: 32, y1: 187.68, x2: 160, y2: 207.68 }, { class: 1, x1: 224, y1: 141.12, x2: 352, y2: 261.12 }];
  const mountCanvas = (selected: number | null, boxes = signal<Box[]>(start), touchEdit?: boolean) => {
    stubClientSize(env, 400, 300); vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
    const sel = signal<number | null>(selected), onchange = vi.fn<(b: Box[]) => void>();
    env.mount(() => <EditCanvas touchEdit={touchEdit} jobId="lb_1" img={img} classes={['a', 'b']} boxes={boxes.get()} bind:selected={sel} hovered={null} cls={0} disabled={false} onchange={onchange} />);
    return { sel, onchange, canvas: q<HTMLElement>('.canvas', env.target) };
  };
  const selectedBox = (canvas: HTMLElement) =>
    until(() => { const im = canvas.querySelector('img'); if (!im) return false; im.dispatchEvent(new Event('load')); flushSync(); return canvas.querySelector('.box.selected'); }, 'selected box');
  const ptr = (on: EventTarget, type: string, [x, y]: [number, number], opts: PointerEventInit = {}) => {
    on.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, button: 0, pointerId: 1, bubbles: true, cancelable: true, ...opts })); flushSync();
  };
  const gesture = (on: Element, from: [number, number], to: [number, number] = from) => {
    ptr(on, 'pointerdown', from);
    for (let i = 1; i <= 4; i++) ptr(on, 'pointermove', [from[0] + ((to[0] - from[0]) * i) / 4, from[1] + ((to[1] - from[1]) * i) / 4]);
    ptr(on, 'pointerup', to);
  };

  it.each(['mouse', 'touch'] as const)('moves the selected duplicate when dragging its centre with %s', (pointerType) => {
    const original = { class: 0, x1: 100, y1: 100, x2: 180, y2: 180 };
    const copy = { class: 1, x1: 108, y1: 108, x2: 188, y2: 188 };
    const { canvas, sel, onchange } = mountCanvas(1, signal([original, copy]), pointerType === 'touch' ? true : undefined);
    ptr(canvas, 'pointerdown', [148, 148], { pointerType, buttons: 1 });
    ptr(canvas, 'pointermove', [248, 148], { pointerType, buttons: 1 });
    ptr(canvas, 'pointerup', [248, 148], { pointerType });
    expect(onchange).toHaveBeenCalledWith([original, { ...copy, x1: 208, x2: 288 }]);
    expect(sel.peek()).toBe(1);
  });

  it('moves the selected duplicate after save rounds a nearly full-width box', () => {
    const original = { class: 0, x1: 2.06, y1: 100, x2: 397.94, y2: 180 };
    const saved = [original, duplicateBox(original, 400, 300)].map(tidy);
    expect(saved[1]).toMatchObject({ x1: 4.1, x2: 399.9 });
    const { canvas, sel, onchange } = mountCanvas(1, signal(saved));
    gesture(canvas, [202, 148], [202, 168]);
    expect(sel.peek()).toBe(1);
    expect(onchange).toHaveBeenCalledWith([saved[0], { ...saved[1], y1: 128, y2: 208 }]);
  });

  it('selects a smaller box inside the selected centre without editing either box', () => {
    const outer = { class: 0, x1: 100, y1: 100, x2: 300, y2: 300 };
    const inner = { class: 1, x1: 155, y1: 155, x2: 200, y2: 200 };
    const { canvas, sel, onchange } = mountCanvas(0, signal([outer, inner]));
    gesture(canvas, [175, 175]);
    expect(sel.peek()).toBe(1);
    expect(onchange).not.toHaveBeenCalled();
  });

  it('handles touch browse/edit, mouse resize/move/select/draw/stale/focus, and drag cancellations', async () => {
    const { sel, onchange, canvas } = mountCanvas(null, undefined, false), touch = { pointerType: 'touch' }, hit = q('.hit', canvas);
    await Promise.resolve(); expect(canvas.classList.contains('browse')).toBe(true);
    for (const x of [50, 300]) {
      ptr(hit, 'pointerdown', [x, 220], touch); expect(sel.peek(), 'down').toBeNull();
      ptr(hit, 'pointermove', [x, 130], touch); ptr(hit, 'pointerup', [x, 220], touch); expect(sel.peek(), 'swipe').toBeNull();
    }
    ptr(hit, 'pointerdown', [300, 200], touch); ptr(hit, 'pointercancel', [300, 200], touch); ptr(hit, 'pointerup', [300, 200], touch); expect(sel.peek()).toBeNull();
    ptr(hit, 'pointerdown', [300, 200], touch); ptr(hit, 'pointerup', [300, 200], touch); expect([sel.peek(), onchange.mock.calls.length, canvas.querySelector('.grip')]).toEqual([1, 0, null]);
    ptr(canvas, 'pointermove', [300, 200], { pointerType: 'mouse' }); expect(canvas.querySelectorAll('.grip')).toHaveLength(8);
    ptr(canvas, 'pointerdown', [300, 200], touch); ptr(canvas, 'pointerup', [300, 200], touch); expect(canvas.querySelector('.grip')).toBeNull();

    env.resetSubcase(); const edit = mountCanvas(null, undefined, true);
    ptr(edit.canvas, 'pointerdown', [20, 20], touch); ptr(edit.canvas, 'pointermove', [70, 80], touch); ptr(edit.canvas, 'pointerup', [70, 80], touch);
    expect(edit.onchange.mock.calls[0]?.[0].at(-1)).toMatchObject({ x1: 20, y1: 20, x2: 70, y2: 80 });

    const first = mountCanvas(1); gesture(await selectedBox(first.canvas), [352, 261.12], [392, 291.12]);
    expect([first.onchange.mock.calls.length, first.onchange.mock.calls[0]![0][1]]).toEqual([1, { class: 1, x1: 224, y1: 141.12, x2: 392, y2: 291.12 }]);
    const second = mountCanvas(1); gesture(await selectedBox(second.canvas), [300, 200], [320, 210]);
    expect(second.onchange.mock.calls[0]![0][1]).toMatchObject({ x1: 244, x2: 372 });
    const selClick = mountCanvas(null); gesture(q('.hit', selClick.canvas), [96, 200], [98, 201]); expect([selClick.sel.peek(), selClick.onchange.mock.calls.length]).toEqual([0, 0]);
    const clearDraw = mountCanvas(1);
    gesture(q('.hit', clearDraw.canvas), [380, 20], [383, 23]); expect([clearDraw.sel.peek(), clearDraw.onchange.mock.calls.length]).toEqual([null, 0]);
    gesture(q('.hit', clearDraw.canvas), [360, 10], [390, 40]); expect(clearDraw.onchange.mock.calls[0]![0]).toHaveLength(3);
    const boxes = signal<Box[]>(start), stale = mountCanvas(1, boxes), on = await selectedBox(stale.canvas);
    ptr(on, 'pointerdown', [300, 200]); ptr(on, 'pointermove', [330, 220]); boxes.set([start[1]!, start[0]!]); flushSync(); ptr(on, 'pointerup', [330, 220]); expect(stale.onchange).not.toHaveBeenCalled();

    const dialog = document.body.appendChild(document.createElement('dialog')); env.onCleanup(() => dialog.remove());
    dialog.tabIndex = -1; const note = dialog.appendChild(document.createElement('input')), next = mountCanvas(null);
    dialog.append(env.target); note.focus(); gesture(q('.hit', next.canvas), [96, 200]); expect(document.activeElement).toBe(dialog);

    env.resetSubcase();
    const b2 = signal<Box[]>(start), c2 = mountCanvas(1, b2), on2 = await selectedBox(c2.canvas), hit2a = q('.hit', c2.canvas);
    ptr(on2, 'pointerdown', [300, 200], { pointerId: 1 }); ptr(on2, 'pointermove', [320, 210], { pointerId: 1 });
    ptr(on2, 'pointermove', [50, 50], { pointerId: 2 }); ptr(on2, 'pointerup', [50, 50], { pointerId: 2 }); expect(c2.onchange).not.toHaveBeenCalled();
    ptr(on2, 'pointerup', [320, 210], { pointerId: 1 }); expect([c2.onchange.mock.calls.length, c2.onchange.mock.calls[0]![0][1]]).toEqual([1, expect.objectContaining({ x1: 244, x2: 372 })]);
    ptr(hit2a, 'pointerdown', [360, 10], { pointerId: 3 }); ptr(hit2a, 'pointermove', [390, 40], { pointerId: 3 }); expect(c2.canvas.querySelectorAll('.box').length).toBe(3);
    c2.canvas.dispatchEvent(new PointerEvent('lostpointercapture', { pointerId: 3, bubbles: true })); flushSync(); expect([c2.canvas.querySelectorAll('.box').length, c2.onchange.mock.calls.length]).toEqual([2, 1]);
    ptr(hit2a, 'pointerdown', [360, 10], { pointerId: 4 }); ptr(hit2a, 'pointermove', [390, 40], { pointerId: 4 }); b2.set([start[0]!]); flushSync(); expect(c2.canvas.querySelectorAll('.box').length).toBe(1);

    env.resetSubcase(); const c3 = mountCanvas(1); await selectedBox(c3.canvas);
    const hit3 = q('.hit', c3.canvas), mouse = (id: number, buttons = 1) => ({ pointerId: id, buttons, pointerType: 'mouse' as const });
    ptr(hit3, 'pointerdown', [360, 10], mouse(7)); ptr(hit3, 'pointermove', [390, 40], mouse(7)); ptr(hit3, 'pointermove', [395, 45], mouse(7, 0));
    expect([c3.canvas.querySelectorAll('.box').length, c3.onchange.mock.calls.length]).toEqual([2, 0]);
    ptr(hit3, 'pointerdown', [360, 10], mouse(8)); ptr(hit3, 'pointermove', [390, 40], mouse(8)); window.dispatchEvent(new Event('blur')); flushSync();
    expect([c3.canvas.querySelectorAll('.box').length, c3.onchange.mock.calls.length]).toEqual([2, 0]);
    gesture(hit3, [360, 10], [390, 40]); expect(c3.onchange).toHaveBeenCalledTimes(1);

    let bubbled = 0; const onBubble = (e: KeyboardEvent) => { if (e.key === 'Escape') bubbled++; };
    window.addEventListener('keydown', onBubble); env.onCleanup(() => window.removeEventListener('keydown', onBubble));
    ptr(hit3, 'pointerdown', [360, 10], mouse(11)); ptr(hit3, 'pointermove', [390, 40], mouse(11));
    const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    window.dispatchEvent(esc); flushSync(); expect([esc.defaultPrevented, bubbled, c3.canvas.querySelectorAll('.box').length, c3.onchange.mock.calls.length]).toEqual([true, 0, 2, 1]);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })); expect(bubbled).toBe(1);
    gesture(hit3, [360, 10], [390, 40]); expect(c3.onchange).toHaveBeenCalledTimes(2);
  });
});

describe('Editor saving, unsaved leave prompts, keys, focus, scroll, hover, and undo/redo', () => {
  it('scopes late saves, preserves mid-save/external edits, saves empty backgrounds, and guards leave/beforeunload', async () => {
    await openEditor(env, '1');
    const answer = deferred<LabelImage>(), update = vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(answer.promise);
    addBox(); expect(boxCount()).toBe(1); click(inEditor('Save'));
    const [, , sent] = update.mock.calls[0]!;
    pressKey('j'); click(button(/Discard/, asking()!)); await waitImage('2'); flushSync(); expect(boxCount()).toBe(0);
    addBox(); addBox(); answer.resolve({ ...(await firstImage()), status: 'labeled', source: 'manual', boxes: sent }); await settle();
    expect([boxCount(), footer(), /Saved/.test(editorStatus())]).toEqual([2, expect.stringMatching(/Unsaved changes/), false]);

    env.resetSubcase(); await openEditor(env, '1');
    const mid = deferred(), real = hub.api.updateLabelImage.bind(hub.api);
    vi.spyOn(hub.api, 'updateLabelImage').mockImplementation((job, id, boxes) => mid.promise.then(() => real(job, id, boxes)));
    addBox(); click(inEditor('Save')); addBox(); expect(boxCount()).toBe(2);
    mid.resolve(); await until(() => /Saved/.test(editorStatus() || document.body.textContent || ''), 'saved status');
    expect([boxCount(), footer()]).toEqual([2, expect.stringMatching(/Unsaved changes/)]);

    env.resetSubcase(); await openEditor(env, '1'); addBox();
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }, { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 }]);
    await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere'); expect([boxCount(), footer()]).toEqual([1, expect.stringMatching(/Unsaved changes/)]);
    click(inEditor('Discard')); expect(boxCount()).toBe(2);
    addBox(); pressKey('j'); expect(asking()?.textContent).not.toMatch(/another tab/);
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }]);
    await until(() => /also saved from another tab or window while you edited/.test(asking()!.textContent ?? ''), 'leave elsewhere note');
    click(button('Discard changes', asking()!)); expect(asking()).toBeUndefined();

    env.resetSubcase(); await openEditor(env, '3');
    expect([boxCount(), footer(), inEditor('Save')!.disabled]).toEqual([0, expect.stringMatching(/Save keeps it as labeled by hand, with no boxes/), false]);
    click(inEditor('Save'));
    await vi.waitFor(async () => expect((await hub.api.labelImages('lb_7c21', { limit: 3 })).images[2]).toMatchObject({ id: '3', status: 'labeled', source: 'manual', boxes: [] }));
    await until(() => inEditor('Save')!.disabled, 'save disabled'); expect(footer()).toMatch(/No changes yet/);

    env.resetSubcase(); await openEditor(env, '1');
    const unload = () => { const e = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(e); return e.defaultPrevented; };
    expect(unload()).toBe(false); addBox(); expect(unload()).toBe(true);
    router.go('/datasets/label/lb_7c21?image=5', { replace: true }); flushSync(); click(byAria('Close', asking()!));
    expect([asking(), router.route.query.get('image'), boxCount(), footer()]).toEqual([undefined, '1', 1, expect.stringMatching(/Unsaved changes/)]);
    click(inEditor('Discard')); expect(unload()).toBe(false);
    addBox(); router.go('/datasets'); flushSync(); expect([router.route.path, !!asking()]).toEqual(['/datasets/label/lb_7c21', true]);
    click(button(/Discard/, asking()!)); expect(router.route.path).toBe('/datasets');

    env.resetSubcase(); await openEditor(env, '1'); addBox();
    const tab = tabHistory(); tab.follow('#/runs'); await tab.settle(); flushSync();
    expect([router.route.path, location.hash]).toEqual(['/datasets/label/lb_7c21', '#/datasets/label/lb_7c21?image=1']);
    click(button('Save', asking()!)); await vi.waitFor(() => expect(router.route.path).toBe('/runs'));
    expect([tab.hashes(), (await firstImage()).boxes.length]).toEqual([['#/datasets/label/lb_7c21?image=1', '#/runs'], 1]);
  });

  it('gates topmost keys, moves/resizes with arrows, restores focus/scroll, clears hover, and handles undo/redo coalescing', async () => {
    await openEditor(env, '1'); expect(pressKey('ArrowRight').defaultPrevented).toBe(false); addBox();
    const over = openModalOver('<button type="button">Close</button>'), close = over.querySelector('button')!;
    expect([pressKey('Delete', {}, close).defaultPrevented, pressKey('j', {}, close).defaultPrevented, boxCount(), router.route.query.get('image')]).toEqual([false, false, 1, '1']);
    over.remove();
    expect([pressKey('Delete', {}, q('input', editor()!)).defaultPrevented, pressKey('Delete', { ctrlKey: true }).defaultPrevented, pressKey('Escape').defaultPrevented]).toEqual([false, false, true]);
    expect([selectedSize(), editor()!.open, pressKey('Escape').defaultPrevented]).toEqual([undefined, true, false]);
    click(boxBtn()); expect([pressKey('Delete').defaultPrevented, boxCount()]).toEqual([true, 0]);

    env.resetSubcase(); await openEditor(env, '1');
    const sent = vi.spyOn(hub.api, 'updateLabelImage'); q<HTMLButtonElement>('[data-add-box]', editor()!).focus(); addBox();
    const { width, height } = await firstImage(), side = Math.round(Math.min(width, height) / 4);
    expect([document.activeElement === q('.canvas-box', editor()!), editor()!.textContent?.includes('1 box · unsaved draft'), selectedSize()]).toEqual([true, true, `bolt ${side}×${side} pixels`]);
    pressKey('ArrowRight'); pressKey('ArrowDown', { shiftKey: true }); pressKey('ArrowRight', { altKey: true }); pressKey('ArrowDown', { altKey: true, shiftKey: true });
    expect(selectedSize()).toBe(`bolt ${side + 1}×${side + 10} pixels`);
    inEditor('Save')!.focus(); click(inEditor('Save')); await vi.waitFor(() => expect(sent).toHaveBeenCalled());
    const x1 = Math.round((width - side) / 2) + 1, y1 = Math.round((height - side) / 2) + 10;
    expect(sent.mock.calls[0]![2]).toEqual([{ class: 0, x1, y1, x2: x1 + side + 1, y2: y1 + side + 10 } satisfies Box]);
    await until(() => /No changes yet/.test(footer()), 'saved footer'); expect(document.activeElement).toBe(q('.canvas-box', editor()!));
    (document.activeElement as HTMLElement | null)?.blur(); expect(pressKey('j', {}, document.body).defaultPrevented).toBe(true); await waitImage('2'); expect(document.activeElement).toBe(editor());
    openModalOver(); (document.activeElement as HTMLElement | null)?.blur(); expect(pressKey('k', {}, document.body).defaultPrevented).toBe(false);

    env.resetSubcase(); await openEditor(env, '1'); addBox();
    const list = q<HTMLElement>('.boxes', editor()!), dialogBody = q<HTMLElement>('.body', editor()!);
    vi.spyOn(list, 'getBoundingClientRect').mockReturnValue({ top: 100, bottom: 200, left: 0, right: 200, width: 200, height: 100, x: 0, y: 100, toJSON: () => ({}) } as DOMRect);
    addBox(); const secondBtn = list.querySelectorAll<HTMLButtonElement>('button')[1]!;
    vi.spyOn(secondBtn, 'getBoundingClientRect').mockReturnValue({ top: 230, bottom: 258, left: 0, right: 200, width: 200, height: 28, x: 0, y: 230, toJSON: () => ({}) } as DOMRect);
    await Promise.resolve(); expect([list.scrollTop, dialogBody.scrollTop, boxCount()]).toEqual([58, 0, 2]);
    const delBtn = inEditor('Delete box')!; delBtn.focus(); click(delBtn); await Promise.resolve();
    const remaining = boxBtn(); expect([boxCount(), document.activeElement === remaining]).toEqual([1, true]);
    click(remaining); remaining.focus(); pressKey('Delete', {}, remaining); await Promise.resolve();
    expect([boxCount(), document.activeElement === q<HTMLButtonElement>('[data-add-box]', editor()!)]).toEqual([0, true]);

    env.resetSubcase(); stubClientSize(env, 400, 300); vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
    await openEditor(env, '1', 'lb_51d0');
    const loadCanvasImg = () => until(() => { const im = editor()!.querySelector('.canvas img'); if (!im) return false; im.dispatchEvent(new Event('load')); flushSync(); return editor()!.querySelector('.canvas .box'); }, 'canvas boxes');
    await loadCanvasImg();
    boxBtn().dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse', bubbles: true })); flushSync(); expect(editor()!.querySelector('.canvas .box.active')).not.toBeNull();
    pressKey('j'); await waitImage('2'); await loadCanvasImg(); expect(editor()!.querySelector('.canvas .box.active')).toBeNull();

    env.resetSubcase(); await openEditor(env, '1'); expect(byAria('Undo').disabled).toBe(true); addBox();
    const added = firstSize(); pressKey('ArrowRight'); pressKey('ArrowRight'); pressKey('ArrowRight');
    expect([pressKey('z', { ctrlKey: true }).defaultPrevented, firstSize(), boxCount()]).toEqual([true, added, 1]);
    pressKey('z', { metaKey: true }); expect([boxCount(), /Unsaved changes/.test(footer())]).toEqual([0, false]);
    pressKey('z', { ctrlKey: true, shiftKey: true }); pressKey('y', { ctrlKey: true }); expect(boxCount()).toBe(1);
    click(inEditor('Discard')); expect(boxCount()).toBe(0);
    click(byAria('Undo')); expect([boxCount(), /Unsaved changes/.test(footer()), pressKey('z', { ctrlKey: true }, q('input', editor()!)).defaultPrevented]).toEqual([1, true, false]);
    click(inEditor('Discard')); click(byAria('Next image')); await waitImage('2'); flushSync();
    expect([byAria('Undo').disabled, pressKey('z', { ctrlKey: true }).defaultPrevented, router.route.query.get('image')]).toEqual([true, true, '2']);

    env.resetSubcase(); await openEditor(env, '1'); addBox(); pressKey('ArrowRight', { altKey: true }); const one = firstSize();
    window.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowRight' }));
    pressKey('ArrowRight', { altKey: true }); pressKey('z', { ctrlKey: true }); expect(firstSize()).toBe(one);
    click(boxBtn()); pressKey('ArrowDown', { altKey: true }); const saved = firstSize();
    pressKey('s', { ctrlKey: true }); await until(() => /Reviewed|No changes yet/.test(footer()), 'saved');
    pressKey('ArrowDown', { altKey: true }); expect(firstSize()).not.toBe(saved);
    pressKey('z', { ctrlKey: true }); expect([firstSize(), /Unsaved changes/.test(footer())]).toEqual([saved, false]);

    env.resetSubcase(); await openEditor(env, '1'); addBox(); addBox(); pressKey('Delete'); click(boxBtn()); expect(selectedSize()).toBeTruthy();
    pressKey('z', { ctrlKey: true }); expect([boxCount(), selectedSize(), pressKey('Delete').defaultPrevented, boxCount()]).toEqual([2, undefined, true, 2]);
    click(inEditor('Discard')); addBox(); pressKey('ArrowRight', { altKey: true, shiftKey: true }); click(inEditor('Save'));
    await until(() => !/Unsaved changes/.test(footer()), 'saved');
    const savedSel = selectedSize(); pressKey('Delete'); addBox(); click(inEditor('Discard')); click(boxBtn()); expect(selectedSize()).toBe(savedSel);
    pressKey('z', { ctrlKey: true }); expect([boxCount(), selectedSize()]).toEqual([1, undefined]); pressKey('Delete'); expect(boxCount()).toBe(1);
  });
});

describe('Editor ask again, reviewing, async races, and external-change conflicts (#318/#334)', () => {
  function scrolledEditor() {
    const sheet = q('.body', editor()!), canvas = q('.canvas-box', sheet);
    sheet.getBoundingClientRect = () => new DOMRect(0, 108, 320, 439);
    canvas.getBoundingClientRect = () => new DOMRect(20, 168 - sheet.scrollTop, 280, 210);
    sheet.scrollTop = 275;
    return { sheet, canvas };
  }

  it('reveals the image opened by Enter after a hand edit, without moving focus', async () => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0', '&show=review');
    addBox();
    const { sheet, canvas } = scrolledEditor();
    pressKey('Enter', {}, canvas); await waitImage('24');
    expect(document.activeElement).toBe(canvas);
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
  });

  it.each(['reviewLabelImage', 'updateLabelImage'] as const)('keeps a deliberate scroll during %s through the next decode', async (method) => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0', '&show=review');
    const { sheet, canvas } = scrolledEditor(), pending = holdApiMethod(method);
    sheet.scrollTop = 0;
    if (method === 'reviewLabelImage') click(inEditor('Looks right'));
    else { addBox(); pressKey('Enter', {}, canvas); }
    expect(pending.spy).toHaveBeenCalledOnce();
    sheet.dispatchEvent(new Event('touchmove', { bubbles: true }));
    sheet.scrollTop = 220;
    pending.go(); await waitImage('24');
    expect(sheet.scrollTop).toBe(220);
    sheet.scrollTop = 275;
    pressKey('j'); await waitImage('25');
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
  });

  it('allows J to reveal the photo while Next retains its original focus', async () => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0');
    const next = byAria('Next image');
    next.focus(); click(next); await waitImage('24');
    const { sheet, canvas } = scrolledEditor();
    pressKey('j', {}, next); await waitImage('25');
    expect(document.activeElement).toBe(next);
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
  });

  it.each(['Discard changes', 'Save'])('reveals a hidden photo after %s restores focus to the opener', async (decision) => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0');
    addBox();
    const { sheet, canvas } = scrolledEditor(), remove = inEditor('Remove image')!;
    remove.focus();
    pressKey('j', {}, remove); click(byAria('Close', asking()!));
    expect(document.activeElement).toBe(remove);
    expect([router.route.query.get('image'), sheet.scrollTop]).toEqual(['23', 275]);

    pressKey('j', {}, remove); click(button(decision, asking()!)); await waitImage('24');
    expect(document.activeElement).toBe(remove);
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
  });

  it('respects deliberate focus changes while a confirmed save is pending', async () => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0');
    addBox();
    const { sheet } = scrolledEditor(), pending = holdApiMethod('updateLabelImage');
    pressKey('j'); click(button('Save', asking()!));
    byAria('Close', asking()!).focus();
    pending.go(); await waitImage('24');
    expect(sheet.scrollTop).toBe(275);
  });

  it('distinguishes a visible strip of the photo from its empty letterbox margin', async () => {
    stubMatchMedia(true);
    const list = hub.api.labelImages.bind(hub.api);
    vi.spyOn(hub.api, 'labelImages').mockImplementation(async (...args) => {
      const page = await list(...args);
      return { ...page, images: page.images.map((image) => ({ ...image, width: 1600, height: 200 })) };
    });
    await openEditor(env, '1');
    const { sheet, canvas } = scrolledEditor();
    // The 280×210 frame has 87.5 pixels of padding above and below the 280×35 photo.
    sheet.scrollTop = 182;
    pressKey('j'); await waitImage('2');
    expect(sheet.scrollTop).toBe(182); // half a pixel of the photo remains
    sheet.scrollTop = 183;
    pressKey('u'); await waitImage('3');
    expect(canvas.getBoundingClientRect().bottom - 87.5).toBeGreaterThan(sheet.getBoundingClientRect().top);
  });

  it('yields to a focused control or deliberate scroll while the next image decodes', async () => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0', '&show=review');
    const { sheet } = scrolledEditor();
    click(inEditor('Looks right'));
    await until(() => router.route.query.get('image') === '24', 'advance');
    const note = noteInput();
    note.focus(); note.value = 'check bolt'; note.dispatchEvent(new Event('input', { bubbles: true }));
    await loadEditorImage();
    expect([document.activeElement === note, note.value, sheet.scrollTop]).toEqual([true, 'check bolt', 275]);
    note.blur();
    pressKey('j'); byAria('Previous image').focus(); await waitImage('25');
    expect(sheet.scrollTop).toBe(275);
    byAria('Previous image').blur();
    pressKey('j'); sheet.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 12 }));
    sheet.scrollTop = 287; await waitImage('26');
    expect(sheet.scrollTop).toBe(287);
  });

  it('applies a late approval without advancing a second visit to the same image', async () => {
    stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0');
    const review = holdApiMethod('reviewLabelImage');
    click(inEditor('Looks right'));
    pressKey('j'); await waitImage('24'); pressKey('k'); await waitImage('23');
    const { sheet } = scrolledEditor();
    review.go(); await review.spy.mock.results[0]!.value; flushSync();
    expect([router.route.query.get('image'), !!inEditor('Mark not reviewed'), sheet.scrollTop]).toEqual(['23', true, 275]);
  });

  it('drops the phone reveal when the next image fails, even if it automatically retries', async () => {
    stubMatchMedia(true);
    const retry = deferred<boolean>();
    vi.spyOn(hub, 'suspect').mockReturnValue(retry.promise);
    await openEditor(env, '23', 'lb_51d0');
    const { sheet } = scrolledEditor();
    pressKey('j');
    const image = await until(() => editor()?.querySelector('.canvas img[src="data:,24"]'), 'next image');
    image.dispatchEvent(new Event('error')); flushSync();
    expect(inEditor('Retry')).toBeDefined();
    retry.resolve(true); await loadEditorImage();
    expect([!!inEditor('Looks right'), sheet.scrollTop]).toEqual([true, 275]);
  });

  it('reveals only fully hidden images on manual phone steps and confirmed jumps', async () => {
    const viewport = stubMatchMedia(true);
    await openEditor(env, '1');
    const { sheet, canvas } = scrolledEditor();
    pressKey('j'); await waitImage('2');
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
    sheet.scrollTop = 200; // 70 pixels still visible
    pressKey('k'); await waitImage('1');
    expect(sheet.scrollTop).toBe(200);

    addBox(); sheet.scrollTop = 275;
    pressKey('u'); click(byAria('Close', asking()!));
    expect([router.route.query.get('image'), sheet.scrollTop]).toEqual(['1', 275]);
    pressKey('u'); click(button('Discard changes', asking()!)); await waitImage('2');
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
    viewport.setPhone(false); sheet.scrollTop = 275;
    click(byAria('Previous image')); await waitImage('1');
    expect(sheet.scrollTop).toBe(275);
  });

  it('reveals only the loaded phone review destination, leaving failed reviews and deep links alone', async () => {
    const viewport = stubMatchMedia(true);
    await openEditor(env, '23', 'lb_51d0', '&show=review');
    const { sheet, canvas } = scrolledEditor();
    vi.spyOn(hub.api, 'reviewLabelImage').mockRejectedValueOnce(new Error('offline'));
    click(inEditor('Looks right'));
    await until(() => statusLine().includes('Could not mark'), 'review failed');
    expect(sheet.scrollTop).toBe(275);

    click(inEditor('Looks right'));
    await until(() => router.route.query.get('image') === '24', 'advance');
    expect(sheet.scrollTop).toBe(275);
    // Skip before decode and return through a deep link to the same image.
    click(byAria('Next image'));
    router.go('/datasets/label/lb_51d0?show=review&image=24', { replace: true }); await waitImage('24');
    expect(sheet.scrollTop).toBe(275);

    click(inEditor('Looks right')); await waitImage('25');
    expect(canvas.getBoundingClientRect().top).toBeGreaterThanOrEqual(sheet.getBoundingClientRect().top);
    sheet.scrollTop = 275;
    viewport.setPhone(false);
    click(inEditor('Looks right')); await waitImage('26');
    expect(sheet.scrollTop).toBe(275);
  });

  it('follows Ask again, scopes after leaving, handles Enter review/unmark, last-ask-failed copy, and close/reopen reset', async () => {
    await openEditor(env, '2'); click(await askBtn()); await until(() => /is labeling this image again/.test(statusLine()), 'labeling again');
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
    await until(() => /New boxes/.test(statusLine()), 'new boxes'); expect(statusLine()).not.toMatch(/is labeling this image again/);

    for (const leave of [() => void pressKey('j'), () => (router.go('/datasets/label/lb_7c21'), router.go('/datasets/label/lb_7c21?image=3'))]) {
      env.resetSubcase(); await openEditor(env, '2');
      const ask = await askBtn(), answer = deferred(), start = hub.api.startLabeling.bind(hub.api);
      const started = vi.spyOn(hub.api, 'startLabeling').mockImplementation(async (...a) => (await answer.promise, start(...a)));
      click(ask); expect(started).toHaveBeenCalledWith('lb_7c21', expect.objectContaining({ image_ids: ['2'] }));
      leave(); await until(() => router.route.query.get('image') === '3' && editor()?.open && editor()?.querySelector('.ed'), 'image 3');
      answer.resolve(); await started.mock.results[0]!.value; await settle(); expect(statusLine()).not.toMatch(/again/);
      vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
      await vi.waitFor(async () => { flushSync(); expect((await hub.api.labelImages('lb_7c21', { limit: 5 })).images.find((i) => i.id === '2')?.status).toBe('labeled'); });
      await settle(50); expect([router.route.query.get('image'), /again|New boxes/.test(statusLine())]).toEqual(['3', false]);
    }

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0');
    expect([footer(), inEditor('Save'), pressKey('Enter').defaultPrevented]).toEqual([expect.stringMatching(/Labels right\?/), undefined, true]);
    await waitImage('24');
    const page = await hub.api.labelImages('lb_51d0', { limit: 24 });
    expect([page.images[22], page.images[23]!.reviewed]).toEqual([expect.objectContaining({ id: '23', source: 'agent', reviewed: true }), false]);

    await openEditor(env, '5', 'lb_51d0');
    expect([footer(), inEditor('Looks right'), pressKey('Enter').defaultPrevented]).toEqual([expect.stringMatching(/^Reviewed\./), undefined, false]);
    click(inEditor('Mark not reviewed')); await until(() => inEditor('Looks right'), 'Looks right');
    expect([pressKey('Enter', {}, inEditor('Discard')!).defaultPrevented, router.route.query.get('image')]).toEqual([false, '5']);

    env.resetSubcase(); const list = hub.api.labelImages.bind(hub.api);
    vi.spyOn(hub.api, 'labelImages').mockImplementation(async (...a) => { const p = await list(...a); return { ...p, images: p.images.map((i) => (i.id === '5' ? { ...i, error: 'the reply has no JSON object' } : i)) }; });
    const desc = () => editor()!.querySelector('header p')?.textContent ?? '';
    await openEditor(env, '5', 'lb_51d0');
    expect([desc(), footer()]).toEqual([expect.stringMatching(/reviewed\. Last ask failed: the reply has no JSON object$/), expect.stringMatching(/^Reviewed\./)]);
    pressKey('j'); await until(() => router.route.query.get('image') === '6' && /reviewed$/.test(desc()), 'image 6'); expect(desc()).not.toMatch(/Last ask failed/);

    env.resetSubcase(); await openEditor(env, '1'); addBox();
    const note = noteInput(); note.value = 'catch small bolts'; note.dispatchEvent(new Event('input', { bubbles: true })); flushSync();
    click(inEditor('Save')); await until(() => /Saved/.test(statusLine()), 'saved');
    router.go('/datasets/label/lb_7c21', { replace: true }); await until(() => editor()?.open === false, 'editor closed');
    router.go('/datasets/label/lb_7c21?image=1', { replace: true }); await until(() => editor()?.open && editor()?.querySelector('.ed'), 'reopened');
    expect([selectedSize(), noteInput().value, statusLine().trim(), byAria('Undo').disabled]).toEqual([undefined, '', '', true]);
  });

  it('guards in-flight Save/Remove/Ask/Review races, Escape+J confirm reopen, and hub.epoch changes', async () => {
    await openEditor(env, '1');
    const answer1 = deferred<LabelImage>(); vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(answer1.promise);
    addBox(); pressKey('j'); click(button('Save', asking()!)); click(byAria('Close', asking()!)); expect(asking()).toBeUndefined();
    const one = await firstImage();
    answer1.resolve({ ...one, status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] }); await settle(); expect(router.route.query.get('image')).toBe('1');

    const answer2 = deferred<LabelImage>(); vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(answer2.promise);
    addBox(); pressKey('j'); const discard = button('Discard changes', asking()!)!;
    expect(discard.disabled).toBe(false); click(button('Save', asking()!)); expect(discard.disabled).toBe(true);
    click(discard); expect(router.route.query.get('image')).toBe('1');
    answer2.resolve({ ...one, status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] }); await waitImage('2');

    env.resetSubcase(); await openEditor(env, '1');
    const failSave = deferred<LabelImage>(); vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(failSave.promise);
    addBox(); expect(inEditor('Discard')!.disabled).toBe(false); click(inEditor('Save')); expect(inEditor('Discard')!.disabled).toBe(true);
    pressKey('j'); click(button('Discard changes', asking()!)); await waitImage('2'); failSave.reject(new Error('network blip')); await settle(); expect(statusLine().trim()).toBe('');

    const rem = startPendingRemove(); rem.confirm(); rem.confirm();
    expect([rem.spy.mock.calls.length, button('Keep it', removeDialog()!)!.disabled]).toEqual([1, true]);
    click(byAria('Close', removeDialog()!)); expect(removeDialog()).toBeDefined(); rem.del.resolve(); await settle(); expect(removeDialog()).toBeUndefined();

    env.resetSubcase(); await openEditor(env, '1');
    const r1 = startPendingRemove(); expect(removeDialog()?.querySelector('h2')?.textContent).toContain('0901');
    r1.confirm(); router.go('/datasets/label/lb_7c21?image=3', { replace: true }); await waitImage('3'); flushSync(); expect(removeDialog()).toBeUndefined();
    r1.del.resolve(); await settle(); expect([router.route.query.get('image'), removeDialog()]).toEqual(['3', undefined]);

    const r2 = startPendingRemove(); r2.confirm();
    const release = router.holdWhile((to) => to.name === 'runs'); env.onCleanup(release);
    router.go('/runs', { replace: true }); flushSync(); expect([router.location.path, router.route.name]).toEqual(['/runs', 'label-job']);
    r2.del.resolve(); await settle(); expect(router.location.path).toBe('/runs'); release();

    await openEditor(env, '1'); const r3 = startPendingRemove(); r3.confirm();
    router.go('/runs', { replace: true }); env.unmount(); flushSync(); r3.del.resolve(); await settle(); expect(router.route.path).toBe('/runs');

    env.resetSubcase(); await openEditor(env, '1');
    const pendingAsk = deferred<Awaited<ReturnType<typeof hub.api.startLabeling>>>(), startSpy = vi.spyOn(hub.api, 'startLabeling').mockReturnValue(pendingAsk.promise);
    const ask = button(/Ask /, editor()!)!; ask.click(); ask.click(); flushSync(); expect(startSpy).toHaveBeenCalledTimes(1);
    env.unmount(); pendingAsk.reject(new Error('network down')); await settle();

    env.resetSubcase(); await openEditor(env, '1'); addBox(); pressKey('j');
    const confirmDlg = asking()!; vi.spyOn(confirmDlg, 'close').mockImplementation(() => { confirmDlg.open = false; });
    confirmDlg.dispatchEvent(new Event('cancel', { cancelable: true })); expect(confirmDlg.open).toBe(false);
    pressKey('j'); expect([!!asking(), confirmDlg.open]).toEqual([true, true]);
    confirmDlg.dispatchEvent(new Event('close')); flushSync(); expect([!!asking(), confirmDlg.open]).toEqual([true, true]);

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0');
    const reviewGate = deferred<LabelImage>(), reviewSpy = vi.spyOn(hub.api, 'reviewLabelImage').mockReturnValue(reviewGate.promise), saveSpy = vi.spyOn(hub.api, 'updateLabelImage');
    pressKey('Enter'); addBox(); pressKey('s', { ctrlKey: true }); expect([reviewSpy.mock.calls.length, saveSpy.mock.calls.length]).toEqual([1, 0]);
    reviewGate.resolve({ ...(await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!, reviewed: true }); await tick(10);

    env.resetSubcase(); await openEditor(env, '1', 'lb_51d0');
    const img1 = (await hub.api.labelImages('lb_51d0', { ids: ['1'] })).images[0]!, saveGate = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(saveGate.promise);
    addBox(); pressKey('j'); click(button('Save', asking()!)); hub.epoch++; flushSync();
    saveGate.resolve({ ...img1, status: 'labeled', source: 'manual', reviewed: true }); await settle(10); expect(router.route.query.get('image')).toBe('1');
  });

  async function clearedUntold() {
    const events = captureLabelStream(); await openEditor(env, '23', 'lb_51d0'); await events.ready();
    const shown = boxCount(); expect(shown).toBeGreaterThan(0); events.hold();
    await hub.api.updateLabelImage('lb_51d0', '23', []); await hub.api.reviewLabelImage('lb_51d0', '23', false);
    return { events, shown };
  }

  it('requires decoded image, fresh Enter after approval, guards stale conflicts/-0 revisions, and handles Ctrl+S/Enter/stale ?image=', async () => {
    vi.spyOn(hub, 'suspect').mockResolvedValue(false);
    const review = vi.spyOn(hub.api, 'reviewLabelImage'), save = vi.spyOn(hub.api, 'updateLabelImage');
    await openEditor(env, '23', 'lb_51d0');
    const fail = () => {
      q('.canvas img', editor()!).dispatchEvent(new Event('error')); flushSync();
      expect([!!inEditor('Retry'), inEditor('Add box')?.disabled, inEditor('Looks right'), byAria('Next image').disabled]).toEqual([true, true, undefined, false]);
    };
    const count = boxCount(); expect(inEditor('Looks right')).toBeDefined(); fail();
    pressKey('Enter'); pressKey('p'); pressKey('d'); pressKey('s', { ctrlKey: true }); expect([review.mock.calls.length, save.mock.calls.length, boxCount()]).toEqual([0, 0, count]);
    const retry = inEditor('Retry')!; retry.focus(); click(retry); expect(inEditor('Add box')?.disabled).toBe(true); await loadEditorImage();
    expect([document.activeElement, pressKey('Enter', { repeat: true }, document.activeElement!).defaultPrevented, review.mock.calls.length]).toEqual([q('.canvas-box', editor()!), true, 0]);
    addBox(); expect(boxCount()).toBe(count + 1); fail(); expect(inEditor('Save')?.disabled).toBe(true);
    pressKey('Delete'); pressKey('z', { ctrlKey: true }); pressKey('Enter'); expect(save).not.toHaveBeenCalled();
    inEditor('Retry')!.focus(); click(inEditor('Retry')); byAria('Next image').focus(); await loadEditorImage();
    expect([document.activeElement, pressKey('Enter', { repeat: true }, document.body).defaultPrevented, save.mock.calls.length, boxCount(), inEditor('Save')?.disabled, footer()]).toEqual([byAria('Next image'), true, 0, count + 1, false, expect.stringMatching(/Unsaved changes/)]);

    env.resetSubcase();
    const rev2 = vi.spyOn(hub.api, 'reviewLabelImage'), sav2 = vi.spyOn(hub.api, 'updateLabelImage');
    await openEditor(env, '23', 'lb_51d0'); const canvas = () => q('.canvas-box', editor()!);
    expect(pressKey('Enter', {}, canvas()).defaultPrevented).toBe(true); await waitImage('24');
    expect([pressKey('Enter', { repeat: true }, canvas()).defaultPrevented, pressKey('Enter', { repeat: true }, inEditor('Looks right')!).defaultPrevented]).toEqual([true, true]);
    addBox(); expect([pressKey('Enter', { repeat: true }, canvas()).defaultPrevented, rev2.mock.calls.length, sav2.mock.calls.length, router.route.query.get('image')]).toEqual([true, 1, 0, '24']);
    expect(pressKey('Enter', {}, canvas()).defaultPrevented).toBe(true); await vi.waitFor(() => expect(router.route.query.get('image')).toBe('25')); expect(sav2).toHaveBeenCalledTimes(1);

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0'); const shown = boxCount(); expect(shown).toBeGreaterThan(0);
    const revHold = holdApiMethod('reviewLabelImage'); click(inEditor('Looks right'));
    await hub.api.updateLabelImage('lb_51d0', '23', []); await revHold.real('lb_51d0', '23', false); await until(() => boxCount() === 0, 'boxes cleared');
    revHold.go(); await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere');
    expect([revHold.spy.mock.calls[0]![3], router.route.query.get('image'), !!inEditor('Looks right')]).toEqual([expect.stringMatching(new RegExp(`^${shown}-`)), '23', true]);
    expect((await hub.api.labelImages('lb_51d0', { limit: 23 })).images[22]).toMatchObject({ id: '23', boxes: [], reviewed: false });

    env.resetSubcase(); await openEditor(env, '1');
    const saveHold = holdApiMethod('updateLabelImage'); addBox(); click(inEditor('Save'));
    const theirs = [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }, { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 }];
    await saveHold.real('lb_7c21', '1', theirs); saveHold.go(); await until(() => /Changed elsewhere while you edited/.test(editorStatus()), 'conflict status');
    expect([(await hub.api.labelImages('lb_7c21', { limit: 1 })).images[0]!.boxes, boxCount(), footer()]).toEqual([theirs, 1, expect.stringMatching(/Unsaved changes/)]);
    click(inEditor('Discard')); expect(boxCount()).toBe(2);

    env.resetSubcase(); const untold = await clearedUntold(), load = holdLoad(); click(inEditor('Looks right'));
    await vi.waitFor(() => expect(load.spy).toHaveBeenCalledWith('lb_51d0', { ids: ['23'] }));
    flushSync(); expect([/Changed elsewhere/.test(editorStatus()), boxCount()]).toEqual([false, untold.shown]);
    load.go(); await until(() => /Changed elsewhere.*Check the labels shown now/.test(editorStatus()), 'reloaded status');
    expect([boxCount(), router.route.query.get('image')]).toEqual([0, '23']);
    untold.events.release(); flushSync(); expect([boxCount(), !!inEditor('Looks right')]).toEqual([0, true]);

    env.resetSubcase(); const failed = await clearedUntold(); holdLoad().fail(); click(inEditor('Looks right'));
    await until(() => /Changed elsewhere.*could not be loaded/.test(editor()!.querySelector('[role="alert"]')?.textContent ?? ''), 'load failed');
    expect([/shown now/.test(editor()!.textContent ?? ''), boxCount()]).toEqual([false, failed.shown]);

    env.resetSubcase(); const events = captureLabelStream(); await openEditor(env, '23', 'lb_51d0'); await events.ready();
    const img = (await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!;
    const zero = { ...img, boxes: img.boxes.map((b, i) => (i ? b : { ...b, x1: 0 })) }, negZero = { ...zero, boxes: zero.boxes.map((b, i) => (i ? b : { ...b, x1: -0 })) };
    expect(boxRevision(negZero.boxes)).not.toBe(boxRevision(zero.boxes));
    for (const next of [zero, negZero]) { events.send(next); await new Promise((r) => requestAnimationFrame(r)); flushSync(); }
    const revSpy = vi.spyOn(hub.api, 'reviewLabelImage').mockImplementation(async (_job, _id, reviewed, exp) => { if (exp !== boxRevision(negZero.boxes)) throw new ApiError(409, 'label_boxes_changed', 'other boxes'); return { ...negZero, reviewed }; });
    click(inEditor('Looks right')); await until(() => router.route.query.get('image') !== '23', 'advanced image'); expect(revSpy).toHaveBeenCalledTimes(1);

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0'); const sent = vi.spyOn(hub.api, 'updateLabelImage');
    expect([pressKey('s', { ctrlKey: true }).defaultPrevented, sent.mock.calls.length]).toEqual([true, 0]);
    addBox(); expect([footer(), pressKey('s', { metaKey: true }).defaultPrevented]).toEqual([expect.stringMatching(/Unsaved changes\. .* saves them and opens the next image to review\./), true]);
    await vi.waitFor(() => expect(sent).toHaveBeenCalledTimes(1)); await until(() => /^Reviewed\./.test(footer()), 'reviewed footer'); expect(router.route.query.get('image')).toBe('23');

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0'); addBox(); expect(pressKey('Enter').defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('24'));
    const img23 = (await hub.api.labelImages('lb_51d0', { limit: 24 })).images[22]!;
    expect([img23.id, img23.source, img23.reviewed, img23.boxes.length > 0]).toEqual(['23', 'manual', true, true]);

    env.resetSubcase(); const at = '#/datasets/label/lb_7c21?image=img_gone'; history.replaceState(null, '', at); router.route = parse(at);
    const info = vi.spyOn(toast, 'info'); env.open(LabelJobPage);
    await until(() => document.querySelector('.grid, [role=grid], .tile, .empty, .tiles') && router.route.query.get('image') === null, 'stale image dropped');
    expect([!!editor()?.open, info.mock.calls.length > 0]).toEqual([false, true]);
  });
});

describe('Editor history, locked-draft R11, and keyboard ergonomics (1–9, Undo tooltips, EditorHints, U, D, P)', () => {
  it('manages browser history, sole-image removal, and locked-draft protection (R11)', async () => {
    const { depth } = await openFromGrid(); expect(history.length).toBe(depth + 1);
    pressKey('j'); await until(() => router.route.query.get('image') === '2', 'image 2'); expect(history.length).toBe(depth + 1);
    const back1 = vi.spyOn(history, 'back'); byAria('Close').click(); expect(back1).toHaveBeenCalledOnce();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to job'); expect(editor()?.open).toBeFalsy();

    env.resetSubcase(); await openFromGrid(); history.back(); await until(() => hash() === '#/datasets/label/lb_7c21', 'closed on back'); expect(editor()?.open).toBeFalsy();
    history.forward(); await until(() => hash().includes('image=') && editor()?.open, 'reopened on forward');
    const back2 = vi.spyOn(history, 'back'), replace = vi.spyOn(history, 'replaceState');
    byAria('Close').click(); expect([back2.mock.calls.length, replace.mock.calls.length]).toEqual([1, 0]); await until(() => hash() === '#/datasets/label/lb_7c21', 'closed via back');

    env.resetSubcase(); await openEditor(env, '1'); const back3 = vi.spyOn(history, 'back'); byAria('Close').click(); expect(back3).not.toHaveBeenCalled(); await until(() => hash() === '#/datasets/label/lb_7c21', 'replaced in place');

    for (const dirty of [false, true]) {
      env.resetSubcase(); mockSoleImage(); await openFromGrid();
      if (dirty) { addBox(); expect(footer()).toMatch(/Unsaved changes/); }
      const back = vi.spyOn(history, 'back'), info = vi.spyOn(toast, 'info');
      click(inEditor('Remove image')); (await until(() => removeDialog() && button('Remove image', removeDialog()!), 'remove confirm')).click();
      await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to grid');
      expect([asking(), !!editor()?.open, back.mock.calls.length, info.mock.calls.length]).toEqual([undefined, false, 1, 0]);
      if (!dirty) { back.mockClear(); history.forward(); await vi.waitFor(() => expect(info).toHaveBeenCalledWith('Image not in this job', '1 has been removed from it.')); await until(() => hash() === '#/datasets/label/lb_7c21', 'scrubbed forward'); expect(back).not.toHaveBeenCalled(); }
    }

    const lockDirtyImage5 = async () => {
      const sse = captureLabelStream(); await openEditor(env, '5', 'lb_51d0'); await sse.ready();
      const orig = (await hub.api.labelImages('lb_51d0', { ids: ['5'] })).images[0]!, before = boxCount(); expect(before).toBeGreaterThan(0);
      click(boxBtn()); pressKey('Delete'); expect(boxCount()).toBe(before - 1);
      sse.send({ ...orig, status: 'labeling' }); await until(() => editor()!.textContent?.includes('The agent is labeling this image'), 'locked');
      return { sse, orig, before };
    };
    env.resetSubcase(); const { sse, orig, before } = await lockDirtyImage5();
    expect([boxCount(), inEditor('Save')!.disabled, footer().includes('saves them')]).toEqual([before - 1, true, false]);
    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage'); pressKey('s', { ctrlKey: true }); pressKey('Enter'); expect(saveSpy).not.toHaveBeenCalled();
    for (const [trigger, checkCopy] of [
      [() => click(q<HTMLButtonElement>('header button[aria-label="Close"]', editor()!)), true],
      [() => (editor()!.dispatchEvent(new Event('cancel', { cancelable: true })), flushSync()), false],
      [() => pressKey('j'), false], [() => pressKey('k'), false], [() => (router.go('/datasets/label/lb_51d0'), flushSync()), false],
    ] as Array<[() => void, boolean]>) {
      trigger(); expect(asking()).toBeDefined(); if (checkCopy) expect(asking()!.textContent).toContain('The agent is labeling this image right now');
      expect([button('Save', asking()!)!.disabled, button('Discard changes', asking()!)!.disabled]).toEqual([true, false]);
      click(byAria('Close', asking()!)); expect([asking(), router.route.query.get('image'), boxCount()]).toEqual([undefined, '5', before - 1]);
    }
    const unload = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(unload); expect(unload.defaultPrevented).toBe(true);
    sse.send({ ...orig, status: 'labeled' }); await until(() => !inEditor('Save')!.disabled, 'unlocked');
    click(inEditor('Save')); await until(() => saveSpy.mock.calls.length === 1 && !footer().includes('Unsaved changes'), 'saved after unlock'); expect(saveSpy.mock.calls[0]![2]).toHaveLength(before - 1);

    env.resetSubcase(); await lockDirtyImage5(); const saveSpy2 = vi.spyOn(hub.api, 'updateLabelImage');
    click(q<HTMLButtonElement>('header button[aria-label="Close"]', editor()!)); click(button('Discard changes', asking()!));
    await until(() => router.route.query.get('image') === null, 'editor closed'); expect([asking(), saveSpy2.mock.calls.length]).toEqual([undefined, 0]);
  });

  it('supports 1–9 class keys, Undo tooltips, EditorHints scroll/touch, U next-unlabeled, Duplicate (D), and Copy prev (P)', async () => {
    await openEditor(env, '1');
    expect([chips().length >= 2, editor()!.querySelector('.class-keys')?.hasAttribute('data-scrolls'), editor()!.querySelector('.key-strip')?.textContent?.includes('Undo'), chips()[0]!.getAttribute('aria-pressed')]).toEqual([true, true, true, 'true']);
    pressKey('2'); expect(chips()[1]!.getAttribute('aria-pressed')).toBe('true'); addBox();
    const firstBoxLabel = () => editor()!.querySelector('.boxes button.on')?.getAttribute('aria-label') ?? '';
    const [firstClass, secondClass] = [0, 1].map((i) => chips()[i]!.querySelector('.cname')!.textContent!.trim());
    expect(firstBoxLabel()).toContain(secondClass); pressKey('1'); expect([firstBoxLabel().includes(firstClass!), chips()[0]!.getAttribute('aria-pressed')]).toEqual([true, 'true']);
    click(chips()[1]); expect(firstBoxLabel()).toContain(secondClass);
    const note = noteInput(); note.focus(); expect([pressKey('1', {}, note).defaultPrevented, firstBoxLabel().includes(secondClass!)]).toEqual([false, true]);

    env.resetSubcase(); vi.useFakeTimers(); await openEditor(env, '1');
    const undoBtn = byAria('Undo'), redoBtn = byAria('Redo'), depth = () => editor()!.querySelector('.hist-depth')?.textContent?.trim();
    expect([undoBtn.disabled, redoBtn.disabled, undoBtn.parentElement!.classList.contains('off'), redoBtn.parentElement!.classList.contains('off'), depth(), hoverTip(undoBtn.parentElement!)]).toEqual([true, true, true, true, undefined, expect.stringContaining('Nothing to undo')]);
    addBox(); pressKey('2'); expect([undoBtn.parentElement!.classList.contains('off'), redoBtn.parentElement!.classList.contains('off'), depth()]).toEqual([false, true, 'History: 2 undo · 0 redo']);
    click(undoBtn); expect([depth(), hoverTip(undoBtn.parentElement!)]).toEqual(['History: 1 undo · 1 redo', expect.stringContaining('Undo (1 step)')]);
    click(undoBtn); expect([depth(), redoBtn.parentElement!.classList.contains('off'), hoverTip(redoBtn.parentElement!)]).toEqual(['History: 0 undo · 2 redo', false, expect.stringContaining('Redo (2 steps)')]);
    addBox(); expect([depth(), redoBtn.parentElement!.classList.contains('off')]).toEqual(['History: 1 undo · 0 redo', true]);

    env.resetSubcase(); vi.useFakeTimers();
    const orig = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => { const page = await orig(jobId, query); return { ...page, images: page.images.map((im) => (im.id === '1' ? { ...im, status: 'labeling' as const } : im)) }; });
    await openEditor(env, '1'); pressKey('2'); const undoWrap = byAria('Undo').parentElement!;
    expect([chips()[0]!.disabled, chips()[0]!.getAttribute('aria-pressed'), undoWrap.classList.contains('off'), hoverTip(undoWrap)]).toEqual([true, 'true', true, expect.stringContaining('Undo unavailable while the agent is labeling')]);

    env.resetSubcase(); const active = signal(0);
    env.mount(() => <EditorHints classes={Array.from({ length: 10 }, (_, i) => `c${i + 1}`)} activeClass={active.get()} hasSelection={false} disabled={false} touch={false} onselectclass={() => {}} />);
    const strip = q<HTMLDivElement>('.class-keys', env.target), allChips = qa<HTMLButtonElement>('button.ck', strip);
    expect([allChips.length, env.target.querySelector('.key-strip')?.getAttribute('role')]).toEqual([9, 'group']);
    Object.defineProperty(strip, 'clientWidth', { configurable: true, value: 300 }); Object.defineProperty(strip, 'scrollWidth', { configurable: true, value: 900 });
    strip.scrollLeft = 0; strip.getBoundingClientRect = () => new DOMRect(0, 0, 300, 32);
    allChips.forEach((chip, i) => { chip.getBoundingClientRect = () => new DOMRect(i * 100 - strip.scrollLeft, 0, 90, 28); });
    active.set(8); flushSync(); expect(strip.scrollLeft >= 590 && strip.scrollLeft <= 600).toBe(true);
    active.set(0); flushSync(); expect(strip.scrollLeft).toBe(0);
    env.mount(() => <EditorHints classes={[]} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect([env.target.querySelector('.class-keys'), env.target.querySelector('.key-strip')]).toEqual([null, null]);
    env.mount(() => <EditorHints classes={['A', 'B']} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect([qa('.class-keys button.ck', env.target).length, env.target.querySelector('.class-keys .kbd'), env.target.querySelector('.key-strip')]).toEqual([2, null, null]);

    env.resetSubcase(); const statuses = ['pending', 'labeled', 'labeling', 'failed', 'labeled'] as const, origU = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => { const page = await origU(jobId, query); return { ...page, total: 5, images: page.images.slice(0, 5).map((im, i) => ({ ...im, status: statuses[i]! })) }; });
    await openEditor(env, '1'); expect([editor()!.querySelector('.key-strip')?.textContent?.includes('Next unlabeled'), pressKey('u').defaultPrevented]).toEqual([true, true]);
    await until(() => router.route.query.get('image') === '4', 'jumped to 4'); expect(pressKey('U').defaultPrevented).toBe(true);
    await until(() => router.route.query.get('image') === '1', 'wrapped to 1');

    env.resetSubcase(); await openEditor(env, '1'); const noteU = noteInput(); noteU.focus();
    expect([pressKey('u', {}, noteU).defaultPrevented, router.route.query.get('image')]).toEqual([false, '1']);
    addBox(); expect([pressKey('u').defaultPrevented, !!asking(), router.route.query.get('image')]).toEqual([true, true, '1']);
    env.resetSubcase(); await openEditor(env, '1', 'lb_51d0');
    expect([pressKey('u').defaultPrevented, router.route.query.get('image'), editor()!.querySelector('[role="status"]')?.textContent]).toEqual([true, '1', expect.stringContaining('No more unlabeled images')]);

    env.resetSubcase(); await openEditor(env, '1');
    expect(editor()!.querySelector('.key-strip')?.textContent).toMatch(/Duplicate.*Copy prev/);
    pressKey('d'); expect(boxCount()).toBe(0); addBox(); click(q<HTMLButtonElement>('[data-duplicate-box]', editor()!));
    expect([boxCount(), footer().includes('Unsaved changes')]).toEqual([2, true]);
    expect([pressKey('d').defaultPrevented, boxCount(), pressKey('d', { repeat: true }).defaultPrevented, boxCount()]).toEqual([true, 3, true, 3]);
    const noteD = noteInput(); noteD.focus(); expect([pressKey('d', {}, noteD).defaultPrevented, boxCount()]).toEqual([false, 3]);
    noteD.blur(); pressKey('z', { ctrlKey: true }); expect(boxCount()).toBe(2); pressKey('z', { ctrlKey: true, shiftKey: true }); expect(boxCount()).toBe(3);

    env.resetSubcase(); await openEditor(env, '1'); expect(q<HTMLButtonElement>('[data-copy-prev]', editor()!).disabled).toBe(true);
    addBox(); pressKey('d'); click(inEditor('Save')); await until(() => !footer().includes('Unsaved changes'), 'saved');
    pressKey('j'); await waitImage('2');
    const copyBtn2 = q<HTMLButtonElement>('[data-copy-prev]', editor()!); expect([boxCount(), copyBtn2.disabled, copyBtn2.textContent?.includes('(2)')]).toEqual([0, false, true]);
    click(copyBtn2); expect([boxCount(), footer().includes('Unsaved changes'), editorStatus().includes('Copied 2 boxes')]).toEqual([2, true, true]);
    pressKey('p'); expect([boxCount(), editorStatus().includes('Already copied')]).toEqual([2, true]);
    pressKey('z', { ctrlKey: true }); expect([boxCount(), footer().includes('Unsaved changes'), editorStatus().includes('Already copied')]).toEqual([0, false, false]);
    expect([pressKey('P').defaultPrevented, boxCount()]).toEqual([true, 2]);

    env.resetSubcase(); await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 120 }]);
    await openEditor(env, '2', 'lb_7c21', '&show=pending'); const copyBtn = q<HTMLButtonElement>('[data-copy-prev]', editor()!);
    expect([copyBtn.disabled, copyBtn.textContent?.includes('(1)')]).toEqual([false, true]); click(copyBtn); expect(boxCount()).toBe(1);

    env.resetSubcase(); await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 120 }]);
    await openEditor(env, '2', 'lb_7c21'); const fail = deferred<never>(); vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(fail.promise);
    addBox(); click(inEditor('Save')); pressKey('p'); fail.reject(new Error('disk full'));
    await until(() => editor()!.querySelector('[role="alert"]')?.textContent?.includes('Could not save the boxes'), 'save error');
    pressKey('z', { ctrlKey: true }); expect(editor()!.querySelector('[role="alert"]')?.textContent ?? '').toContain('Could not save the boxes');
  });
});
