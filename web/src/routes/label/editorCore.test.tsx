// @vitest-environment happy-dom
// Labeling editor core tests: EditCanvas pointer gestures/guards, saving, unsaved leave prompts, keys/focus/scroll/hover, undo/redo, ask again, review, and removal async guards.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Box, LabelImage } from '$lib/api/types';
import { router } from '$lib/router';
import { tabHistory } from '$lib/tabHistory.testing';
import EditCanvas from './EditCanvas';
import {
  addBox, asking, boxBtn, boxCount, button, byAria, click, deferred, editor, editorStatus, firstSize, footer,
  inEditor, loadEditorImage, makeLabelImage, noteInput, openEditor, pressKey, q, removeDialog, selectedSize, settle,
  stubClientSize, tick, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const askBtn = () => until(() => { const b = inEditor('Ask Claude Code'); return b && !b.disabled ? b : null; }, 'agents loading');
const statusLine = () => editor()!.querySelector('.dialog-status')?.textContent ?? '';
const waitImage = async (id: string) => {
  await vi.waitFor(() => expect(router.route.query.get('image')).toBe(id));
  await loadEditorImage();
};
const firstImage = async (job = 'lb_7c21') => (await hub.api.labelImages(job, { limit: 1 })).images[0]!;
const openModalOver = (html = '') => {
  const over = document.body.appendChild(document.createElement('dialog'));
  env.onCleanup(() => over.remove());
  if (html) over.innerHTML = html;
  over.showModal();
  return over;
};
function startPendingRemove() {
  const del = deferred();
  const spy = vi.spyOn(hub.api, 'deleteLabelImage').mockReturnValue(del.promise);
  click(inEditor('Remove image'));
  return { del, spy, confirm: () => click(button('Remove image', removeDialog()!)) };
}

describe('EditCanvas pointer gestures and cancel guards', () => {
  const img = makeLabelImage({ id: '1', file: 'a.jpg', width: 400, height: 300, status: 'labeled', source: 'agent' });
  const start: Box[] = [
    { class: 0, x1: 32, y1: 187.68, x2: 160, y2: 207.68 },
    { class: 1, x1: 224, y1: 141.12, x2: 352, y2: 261.12 },
  ];
  const mountCanvas = (selected: number | null, boxes = signal<Box[]>(start), touchEdit?: boolean) => {
    stubClientSize(env, 400, 300);
    vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
    const sel = signal<number | null>(selected);
    const onchange = vi.fn<(b: Box[]) => void>();
    env.mount(() => <EditCanvas touchEdit={touchEdit} jobId="lb_1" img={img} classes={['a', 'b']} boxes={boxes.get()} bind:selected={sel} hovered={null} cls={0} disabled={false} onchange={onchange} />);
    return { sel, onchange, canvas: q<HTMLElement>('.canvas', env.target) };
  };
  const selectedBox = (canvas: HTMLElement) =>
    until(() => { const im = canvas.querySelector('img'); if (!im) return false; im.dispatchEvent(new Event('load')); flushSync(); return canvas.querySelector('.box.selected'); }, 'selected box');
  const ptr = (on: EventTarget, type: string, [x, y]: [number, number], opts: PointerEventInit = {}) => {
    on.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, button: 0, pointerId: 1, bubbles: true, cancelable: true, ...opts }));
    flushSync();
  };
  const gesture = (on: Element, from: [number, number], to: [number, number] = from) => {
    ptr(on, 'pointerdown', from);
    for (let i = 1; i <= 4; i++) ptr(on, 'pointermove', [from[0] + ((to[0] - from[0]) * i) / 4, from[1] + ((to[1] - from[1]) * i) / 4]);
    ptr(on, 'pointerup', to);
  };

  it('browses by touch without moving, adding or selecting boxes on swipes and canceled taps', async () => {
    const { sel, onchange, canvas } = mountCanvas(null, undefined, false);
    await Promise.resolve(); // fw installs the direct pointercancel listener on the next microtask.
    const touch = { pointerType: 'touch' };
    const hit = q('.hit', canvas);
    expect(canvas.classList.contains('browse')).toBe(true);
    for (const x of [50, 300]) {
      ptr(hit, 'pointerdown', [x, 220], touch);
      expect(sel.peek(), 'down').toBeNull();
      ptr(hit, 'pointermove', [x, 130], touch);
      ptr(hit, 'pointerup', [x, 220], touch);
      expect(sel.peek(), 'swipe').toBeNull();
    }
    ptr(hit, 'pointerdown', [300, 200], touch);
    ptr(hit, 'pointercancel', [300, 200], touch);
    ptr(hit, 'pointerup', [300, 200], touch);
    expect(sel.peek()).toBeNull();
    ptr(hit, 'pointerdown', [300, 200], touch);
    ptr(hit, 'pointerup', [300, 200], touch);
    expect(sel.peek()).toBe(1);
    expect(onchange).not.toHaveBeenCalled();
    expect(canvas.querySelector('.grip')).toBeNull();
    ptr(canvas, 'pointermove', [300, 200], { pointerType: 'mouse' });
    expect(canvas.querySelectorAll('.grip')).toHaveLength(8);
    ptr(canvas, 'pointerdown', [300, 200], touch);
    ptr(canvas, 'pointerup', [300, 200], touch);
    expect(canvas.querySelector('.grip')).toBeNull();
    env.resetSubcase();
    const edit = mountCanvas(null, undefined, true);
    ptr(edit.canvas, 'pointerdown', [20, 20], touch);
    ptr(edit.canvas, 'pointermove', [70, 80], touch);
    ptr(edit.canvas, 'pointerup', [70, 80], touch);
    expect(edit.onchange.mock.calls[0]?.[0].at(-1)).toMatchObject({ x1: 20, y1: 20, x2: 70, y2: 80 });
  });

  it('resizes, moves, clicks to select/deselect, draws, drops stale gestures, and transfers dialog focus', async () => {
    const first = mountCanvas(1);
    gesture(await selectedBox(first.canvas), [352, 261.12], [392, 291.12]);
    expect(first.onchange).toHaveBeenCalledTimes(1);
    expect(first.onchange.mock.calls[0]![0][1]).toEqual({ class: 1, x1: 224, y1: 141.12, x2: 392, y2: 291.12 });

    const second = mountCanvas(1);
    gesture(await selectedBox(second.canvas), [300, 200], [320, 210]);
    expect(second.onchange.mock.calls[0]![0][1]).toMatchObject({ x1: 244, x2: 372 });

    const selClick = mountCanvas(null);
    gesture(q('.hit', selClick.canvas), [96, 200], [98, 201]);
    expect([selClick.sel.peek(), selClick.onchange.mock.calls.length]).toEqual([0, 0]);

    const clearDraw = mountCanvas(1);
    gesture(q('.hit', clearDraw.canvas), [380, 20], [383, 23]);
    expect([clearDraw.sel.peek(), clearDraw.onchange.mock.calls.length]).toEqual([null, 0]);
    gesture(q('.hit', clearDraw.canvas), [360, 10], [390, 40]);
    expect(clearDraw.onchange.mock.calls[0]![0]).toHaveLength(3);

    const boxes = signal<Box[]>(start);
    const stale = mountCanvas(1, boxes);
    const on = await selectedBox(stale.canvas);
    ptr(on, 'pointerdown', [300, 200]); ptr(on, 'pointermove', [330, 220]);
    boxes.set([start[1]!, start[0]!]); flushSync();
    ptr(on, 'pointerup', [330, 220]);
    expect(stale.onchange).not.toHaveBeenCalled();

    const dialog = document.body.appendChild(document.createElement('dialog'));
    env.onCleanup(() => dialog.remove());
    dialog.tabIndex = -1;
    const note = dialog.appendChild(document.createElement('input'));
    const next = mountCanvas(null);
    dialog.append(env.target); note.focus();
    gesture(q('.hit', next.canvas), [96, 200]);
    expect(document.activeElement).toBe(dialog);
  });

  it('ignores secondary pointers and cancels drags on lostpointercapture, boxes change, buttons=0, blur, and Escape', async () => {
    const boxes = signal<Box[]>(start);
    const { onchange, canvas } = mountCanvas(1, boxes);
    const on = await selectedBox(canvas);
    ptr(on, 'pointerdown', [300, 200], { pointerId: 1 }); ptr(on, 'pointermove', [320, 210], { pointerId: 1 });
    ptr(on, 'pointermove', [50, 50], { pointerId: 2 }); ptr(on, 'pointerup', [50, 50], { pointerId: 2 });
    expect(onchange).not.toHaveBeenCalled();
    ptr(on, 'pointerup', [320, 210], { pointerId: 1 });
    expect(onchange).toHaveBeenCalledTimes(1);
    expect(onchange.mock.calls[0]![0][1]).toMatchObject({ x1: 244, x2: 372 });

    const hit = q('.hit', canvas);
    ptr(hit, 'pointerdown', [360, 10], { pointerId: 3 }); ptr(hit, 'pointermove', [390, 40], { pointerId: 3 });
    expect(canvas.querySelectorAll('.box').length).toBe(3);
    canvas.dispatchEvent(new PointerEvent('lostpointercapture', { pointerId: 3, bubbles: true })); flushSync();
    expect([canvas.querySelectorAll('.box').length, onchange.mock.calls.length]).toEqual([2, 1]);

    ptr(hit, 'pointerdown', [360, 10], { pointerId: 4 }); ptr(hit, 'pointermove', [390, 40], { pointerId: 4 });
    boxes.set([start[0]!]); flushSync();
    expect(canvas.querySelectorAll('.box').length).toBe(1);

    env.resetSubcase();
    const second = mountCanvas(1);
    await selectedBox(second.canvas);
    const hit2 = q('.hit', second.canvas);
    const mouse = (id: number, buttons = 1) => ({ pointerId: id, buttons, pointerType: 'mouse' as const });

    ptr(hit2, 'pointerdown', [360, 10], mouse(7)); ptr(hit2, 'pointermove', [390, 40], mouse(7)); ptr(hit2, 'pointermove', [395, 45], mouse(7, 0));
    expect([second.canvas.querySelectorAll('.box').length, second.onchange.mock.calls.length]).toEqual([2, 0]);

    ptr(hit2, 'pointerdown', [360, 10], mouse(8)); ptr(hit2, 'pointermove', [390, 40], mouse(8));
    window.dispatchEvent(new Event('blur')); flushSync();
    expect([second.canvas.querySelectorAll('.box').length, second.onchange.mock.calls.length]).toEqual([2, 0]);

    gesture(hit2, [360, 10], [390, 40]);
    expect(second.onchange).toHaveBeenCalledTimes(1);

    let bubbled = 0;
    const onBubble = (e: KeyboardEvent) => { if (e.key === 'Escape') bubbled++; };
    window.addEventListener('keydown', onBubble);
    env.onCleanup(() => window.removeEventListener('keydown', onBubble));
    ptr(hit2, 'pointerdown', [360, 10], mouse(11)); ptr(hit2, 'pointermove', [390, 40], mouse(11));
    const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    window.dispatchEvent(esc); flushSync();
    expect([esc.defaultPrevented, bubbled, second.canvas.querySelectorAll('.box').length, second.onchange.mock.calls.length]).toEqual([true, 0, 2, 1]);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    expect(bubbled).toBe(1);
    gesture(hit2, [360, 10], [390, 40]);
    expect(second.onchange).toHaveBeenCalledTimes(2);
  });
});

describe('Editor saving and unsaved leave prompts', () => {
  it('scopes late save answers, preserves mid-save edits, tracks external updates, and saves background images', async () => {
    await openEditor(env, '1');
    const answer = deferred<LabelImage>();
    const update = vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(answer.promise);
    addBox(); expect(boxCount()).toBe(1);
    click(inEditor('Save'));
    const [, , sent] = update.mock.calls[0]!;
    pressKey('j'); click(button(/Discard/, asking()!));
    await waitImage('2'); flushSync();
    expect(boxCount()).toBe(0);
    addBox(); addBox();
    answer.resolve({ ...(await firstImage()), status: 'labeled', source: 'manual', boxes: sent });
    await settle();
    expect([boxCount(), footer(), /Saved/.test(editorStatus())]).toEqual([2, expect.stringMatching(/Unsaved changes/), false]);

    env.resetSubcase();
    await openEditor(env, '1');
    const mid = deferred();
    const real = hub.api.updateLabelImage.bind(hub.api);
    vi.spyOn(hub.api, 'updateLabelImage').mockImplementation((job, id, boxes) => mid.promise.then(() => real(job, id, boxes)));
    addBox(); click(inEditor('Save')); addBox();
    expect(boxCount()).toBe(2);
    mid.resolve();
    await until(() => /Saved/.test(editorStatus() || document.body.textContent || ''), 'saved status');
    expect([boxCount(), footer()]).toEqual([2, expect.stringMatching(/Unsaved changes/)]);

    env.resetSubcase();
    await openEditor(env, '1');
    addBox();
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }, { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 }]);
    await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere');
    expect([boxCount(), footer()]).toEqual([1, expect.stringMatching(/Unsaved changes/)]);
    click(inEditor('Discard')); expect(boxCount()).toBe(2);
    addBox(); pressKey('j');
    expect(asking()?.textContent).not.toMatch(/another tab/);
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }]);
    await until(() => /also saved from another tab or window while you edited/.test(asking()!.textContent ?? ''), 'leave elsewhere note');
    click(button('Discard changes', asking()!)); expect(asking()).toBeUndefined();

    env.resetSubcase();
    await openEditor(env, '3');
    expect([boxCount(), footer(), inEditor('Save')!.disabled]).toEqual([0, expect.stringMatching(/Save keeps it as labeled by hand, with no boxes/), false]);
    click(inEditor('Save'));
    await vi.waitFor(async () => expect((await hub.api.labelImages('lb_7c21', { limit: 3 })).images[2]).toMatchObject({ id: '3', status: 'labeled', source: 'manual', boxes: [] }));
    await until(() => inEditor('Save')!.disabled, 'save disabled');
    expect(footer()).toMatch(/No changes yet/);
  });

  it('guards route/link/beforeunload leaves with unsaved changes (Close cancels, Discard drops, Save saves and continues)', async () => {
    await openEditor(env, '1');
    const unload = () => { const e = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(e); return e.defaultPrevented; };
    expect(unload()).toBe(false);
    addBox(); expect(unload()).toBe(true);

    router.go('/datasets/label/lb_7c21?image=5', { replace: true }); flushSync();
    click(byAria('Close', asking()!));
    expect([asking(), router.route.query.get('image'), boxCount(), footer()]).toEqual([undefined, '1', 1, expect.stringMatching(/Unsaved changes/)]);

    click(inEditor('Discard')); expect(unload()).toBe(false);
    addBox(); router.go('/datasets'); flushSync();
    expect([router.route.path, !!asking()]).toEqual(['/datasets/label/lb_7c21', true]);
    click(button(/Discard/, asking()!)); expect(router.route.path).toBe('/datasets');

    env.resetSubcase();
    await openEditor(env, '1');
    addBox();
    const tab = tabHistory();
    tab.follow('#/runs'); await tab.settle(); flushSync();
    expect([router.route.path, location.hash]).toEqual(['/datasets/label/lb_7c21', '#/datasets/label/lb_7c21?image=1']);
    click(button('Save', asking()!));
    await vi.waitFor(() => expect(router.route.path).toBe('/runs'));
    expect(tab.hashes()).toEqual(['#/datasets/label/lb_7c21?image=1', '#/runs']);
    expect((await firstImage()).boxes).toHaveLength(1);
  });
});

describe('Editor keys, focus, scroll, hover, and undo/redo', () => {
  it('gates topmost dialog keys, moves/resizes with arrows, restores focus/scroll on delete, and clears hover on step', async () => {
    await openEditor(env, '1');
    expect(pressKey('ArrowRight').defaultPrevented).toBe(false);
    addBox();
    const over = openModalOver('<button type="button">Close</button>');
    const close = over.querySelector('button')!;
    expect([pressKey('Delete', {}, close).defaultPrevented, pressKey('j', {}, close).defaultPrevented, boxCount(), router.route.query.get('image')]).toEqual([false, false, 1, '1']);
    over.remove();

    expect([pressKey('Delete', {}, q('input', editor()!)).defaultPrevented, pressKey('Delete', { ctrlKey: true }).defaultPrevented, pressKey('Escape').defaultPrevented]).toEqual([false, false, true]);
    expect([selectedSize(), editor()!.open, pressKey('Escape').defaultPrevented]).toEqual([undefined, true, false]);
    click(boxBtn());
    expect([pressKey('Delete').defaultPrevented, boxCount()]).toEqual([true, 0]);

    env.resetSubcase();
    await openEditor(env, '1');
    const sent = vi.spyOn(hub.api, 'updateLabelImage');
    q<HTMLButtonElement>('[data-add-box]', editor()!).focus();
    addBox();
    expect(document.activeElement).toBe(q('.canvas-box', editor()!));
    expect(editor()!.textContent).toContain('1 box · unsaved draft');
    const { width, height } = await firstImage();
    const side = Math.round(Math.min(width, height) / 4);
    expect(selectedSize()).toBe(`bolt ${side}×${side} pixels`);
    pressKey('ArrowRight'); pressKey('ArrowDown', { shiftKey: true }); pressKey('ArrowRight', { altKey: true }); pressKey('ArrowDown', { altKey: true, shiftKey: true });
    expect(selectedSize()).toBe(`bolt ${side + 1}×${side + 10} pixels`);
    inEditor('Save')!.focus();
    click(inEditor('Save'));
    await vi.waitFor(() => expect(sent).toHaveBeenCalled());
    const x1 = Math.round((width - side) / 2) + 1, y1 = Math.round((height - side) / 2) + 10;
    expect(sent.mock.calls[0]![2]).toEqual([{ class: 0, x1, y1, x2: x1 + side + 1, y2: y1 + side + 10 } satisfies Box]);
    await until(() => /No changes yet/.test(footer()), 'saved footer');
    expect(document.activeElement).toBe(q('.canvas-box', editor()!));
    (document.activeElement as HTMLElement | null)?.blur();
    expect(pressKey('j', {}, document.body).defaultPrevented).toBe(true);
    await waitImage('2');
    expect(document.activeElement).toBe(editor());
    openModalOver(); (document.activeElement as HTMLElement | null)?.blur();
    expect(pressKey('k', {}, document.body).defaultPrevented).toBe(false);

    env.resetSubcase();
    await openEditor(env, '1');
    addBox();
    const list = q<HTMLElement>('.boxes', editor()!), dialogBody = q<HTMLElement>('.body', editor()!);
    vi.spyOn(list, 'getBoundingClientRect').mockReturnValue({ top: 100, bottom: 200, left: 0, right: 200, width: 200, height: 100, x: 0, y: 100, toJSON: () => ({}) } as DOMRect);
    addBox();
    const secondBtn = list.querySelectorAll<HTMLButtonElement>('button')[1]!;
    vi.spyOn(secondBtn, 'getBoundingClientRect').mockReturnValue({ top: 230, bottom: 258, left: 0, right: 200, width: 200, height: 28, x: 0, y: 230, toJSON: () => ({}) } as DOMRect);
    await Promise.resolve();
    expect([list.scrollTop, dialogBody.scrollTop, boxCount()]).toEqual([58, 0, 2]);
    const delBtn = inEditor('Delete box')!; delBtn.focus(); click(delBtn);
    await Promise.resolve();
    const remaining = boxBtn();
    expect(boxCount()).toBe(1);
    expect(document.activeElement).toBe(remaining);
    click(remaining); remaining.focus(); pressKey('Delete', {}, remaining);
    await Promise.resolve();
    expect(boxCount()).toBe(0);
    expect(document.activeElement).toBe(q<HTMLButtonElement>('[data-add-box]', editor()!));

    env.resetSubcase();
    stubClientSize(env, 400, 300);
    vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
    await openEditor(env, '1', 'lb_51d0');
    const loadCanvasImg = () => until(() => { const im = editor()!.querySelector('.canvas img'); if (!im) return false; im.dispatchEvent(new Event('load')); flushSync(); return editor()!.querySelector('.canvas .box'); }, 'canvas boxes');
    await loadCanvasImg();
    boxBtn().dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse', bubbles: true })); flushSync();
    expect(editor()!.querySelector('.canvas .box.active')).not.toBeNull();
    pressKey('j'); await waitImage('2'); await loadCanvasImg();
    expect(editor()!.querySelector('.canvas .box.active')).toBeNull();
  });

  it('coalesces arrow runs, splits across keyup/save, undoes Discard, resets on next image, and drops selection on undo', async () => {
    await openEditor(env, '1');
    expect(byAria('Undo').disabled).toBe(true);
    addBox();
    const added = firstSize();
    pressKey('ArrowRight'); pressKey('ArrowRight'); pressKey('ArrowRight');
    expect([pressKey('z', { ctrlKey: true }).defaultPrevented, firstSize(), boxCount()]).toEqual([true, added, 1]);
    pressKey('z', { metaKey: true });
    expect([boxCount(), /Unsaved changes/.test(footer())]).toEqual([0, false]);
    pressKey('z', { ctrlKey: true, shiftKey: true }); pressKey('y', { ctrlKey: true });
    expect(boxCount()).toBe(1);
    click(inEditor('Discard')); expect(boxCount()).toBe(0);
    click(byAria('Undo'));
    expect([boxCount(), /Unsaved changes/.test(footer()), pressKey('z', { ctrlKey: true }, q('input', editor()!)).defaultPrevented]).toEqual([1, true, false]);
    click(inEditor('Discard')); click(byAria('Next image'));
    await waitImage('2'); flushSync();
    expect([byAria('Undo').disabled, pressKey('z', { ctrlKey: true }).defaultPrevented, router.route.query.get('image')]).toEqual([true, true, '2']);

    env.resetSubcase();
    await openEditor(env, '1');
    addBox(); pressKey('ArrowRight', { altKey: true });
    const one = firstSize();
    window.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowRight' }));
    pressKey('ArrowRight', { altKey: true }); pressKey('z', { ctrlKey: true });
    expect(firstSize()).toBe(one);
    click(boxBtn()); pressKey('ArrowDown', { altKey: true });
    const saved = firstSize();
    pressKey('s', { ctrlKey: true });
    await until(() => /Reviewed|No changes yet/.test(footer()), 'saved');
    pressKey('ArrowDown', { altKey: true }); expect(firstSize()).not.toBe(saved);
    pressKey('z', { ctrlKey: true });
    expect([firstSize(), /Unsaved changes/.test(footer())]).toEqual([saved, false]);

    env.resetSubcase();
    await openEditor(env, '1');
    addBox(); addBox(); pressKey('Delete'); click(boxBtn());
    expect(selectedSize()).toBeTruthy();
    pressKey('z', { ctrlKey: true });
    expect([boxCount(), selectedSize(), pressKey('Delete').defaultPrevented, boxCount()]).toEqual([2, undefined, true, 2]);
    click(inEditor('Discard')); addBox(); pressKey('ArrowRight', { altKey: true, shiftKey: true }); click(inEditor('Save'));
    await until(() => !/Unsaved changes/.test(footer()), 'saved');
    const savedSel = selectedSize();
    pressKey('Delete'); addBox(); click(inEditor('Discard')); click(boxBtn());
    expect(selectedSize()).toBe(savedSel);
    pressKey('z', { ctrlKey: true });
    expect([boxCount(), selectedSize()]).toEqual([1, undefined]);
    pressKey('Delete'); expect(boxCount()).toBe(1);
  });
});

describe('Editor ask again, reviewing, and async guards', () => {
  it('follows Ask again to completion and scopes status/outcome to the asking image after leaving', async () => {
    await openEditor(env, '2');
    click(await askBtn());
    await until(() => /is labeling this image again/.test(statusLine()), 'labeling again');
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
    await until(() => /New boxes/.test(statusLine()), 'new boxes');
    expect(statusLine()).not.toMatch(/is labeling this image again/);

    for (const leave of [() => void pressKey('j'), () => (router.go('/datasets/label/lb_7c21'), router.go('/datasets/label/lb_7c21?image=3'))]) {
      env.resetSubcase();
      await openEditor(env, '2');
      const ask = await askBtn(), answer = deferred();
      const start = hub.api.startLabeling.bind(hub.api);
      const started = vi.spyOn(hub.api, 'startLabeling').mockImplementation(async (...a) => (await answer.promise, start(...a)));
      click(ask);
      expect(started).toHaveBeenCalledWith('lb_7c21', expect.objectContaining({ image_ids: ['2'] }));
      leave();
      await until(() => router.route.query.get('image') === '3' && editor()?.open && editor()?.querySelector('.ed'), 'image 3');
      answer.resolve(); await started.mock.results[0]!.value; await settle();
      expect(statusLine()).not.toMatch(/again/);
      vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
      await vi.waitFor(async () => { flushSync(); expect((await hub.api.labelImages('lb_7c21', { limit: 5 })).images.find((i) => i.id === '2')?.status).toBe('labeled'); });
      await settle(50);
      expect([router.route.query.get('image'), /again|New boxes/.test(statusLine())]).toEqual(['3', false]);
    }
  });

  it('handles Enter review/unmark, last-ask-failed header copy, and full reset on close/reopen', async () => {
    await openEditor(env, '23', 'lb_51d0');
    expect([footer(), inEditor('Save'), pressKey('Enter').defaultPrevented]).toEqual([expect.stringMatching(/Labels right\?/), undefined, true]);
    await waitImage('24');
    const page = await hub.api.labelImages('lb_51d0', { limit: 24 });
    expect([page.images[22], page.images[23]!.reviewed]).toEqual([expect.objectContaining({ id: '23', source: 'agent', reviewed: true }), false]);

    await openEditor(env, '5', 'lb_51d0');
    expect([footer(), inEditor('Looks right'), pressKey('Enter').defaultPrevented]).toEqual([expect.stringMatching(/^Reviewed\./), undefined, false]);
    click(inEditor('Mark not reviewed'));
    await until(() => inEditor('Looks right'), 'Looks right');
    expect([pressKey('Enter', {}, inEditor('Discard')!).defaultPrevented, router.route.query.get('image')]).toEqual([false, '5']);

    env.resetSubcase();
    const list = hub.api.labelImages.bind(hub.api);
    vi.spyOn(hub.api, 'labelImages').mockImplementation(async (...a) => {
      const p = await list(...a);
      return { ...p, images: p.images.map((i) => (i.id === '5' ? { ...i, error: 'the reply has no JSON object' } : i)) };
    });
    const desc = () => editor()!.querySelector('header p')?.textContent ?? '';
    await openEditor(env, '5', 'lb_51d0');
    expect([desc(), footer()]).toEqual([expect.stringMatching(/reviewed\. Last ask failed: the reply has no JSON object$/), expect.stringMatching(/^Reviewed\./)]);
    pressKey('j');
    await until(() => router.route.query.get('image') === '6' && /reviewed$/.test(desc()), 'image 6');
    expect(desc()).not.toMatch(/Last ask failed/);

    env.resetSubcase();
    await openEditor(env, '1');
    addBox();
    const note = noteInput(); note.value = 'catch small bolts'; note.dispatchEvent(new Event('input', { bubbles: true })); flushSync();
    click(inEditor('Save'));
    await until(() => /Saved/.test(statusLine()), 'saved');
    router.go('/datasets/label/lb_7c21', { replace: true });
    await until(() => editor()?.open === false, 'editor closed');
    router.go('/datasets/label/lb_7c21?image=1', { replace: true });
    await until(() => editor()?.open && editor()?.querySelector('.ed'), 'reopened');
    expect([selectedSize(), noteInput().value, statusLine().trim(), byAria('Undo').disabled]).toEqual([undefined, '', '', true]);
  });

  it('guards in-flight Save/Remove/Ask/Review races, Escape+J confirm reopen, and hub.epoch changes', async () => {
    await openEditor(env, '1');
    const answer1 = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(answer1.promise);
    addBox(); pressKey('j'); click(button('Save', asking()!)); click(byAria('Close', asking()!));
    expect(asking()).toBeUndefined();
    const one = await firstImage();
    answer1.resolve({ ...one, status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] });
    await settle(); expect(router.route.query.get('image')).toBe('1');

    const answer2 = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(answer2.promise);
    addBox(); pressKey('j');
    const discard = button('Discard changes', asking()!)!;
    expect(discard.disabled).toBe(false);
    click(button('Save', asking()!));
    expect(discard.disabled).toBe(true);
    click(discard); expect(router.route.query.get('image')).toBe('1');
    answer2.resolve({ ...one, status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] });
    await waitImage('2');

    env.resetSubcase();
    await openEditor(env, '1');
    const failSave = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(failSave.promise);
    addBox(); expect(inEditor('Discard')!.disabled).toBe(false);
    click(inEditor('Save')); expect(inEditor('Discard')!.disabled).toBe(true);
    pressKey('j'); click(button('Discard changes', asking()!));
    await waitImage('2');
    failSave.reject(new Error('network blip')); await settle();
    expect(statusLine().trim()).toBe('');

    const rem = startPendingRemove(); rem.confirm(); rem.confirm();
    expect([rem.spy.mock.calls.length, button('Keep it', removeDialog()!)!.disabled]).toEqual([1, true]);
    click(byAria('Close', removeDialog()!)); expect(removeDialog()).toBeDefined();
    rem.del.resolve(); await settle(); expect(removeDialog()).toBeUndefined();

    env.resetSubcase();
    await openEditor(env, '1');
    const r1 = startPendingRemove();
    expect(removeDialog()?.querySelector('h2')?.textContent).toContain('0901');
    r1.confirm(); router.go('/datasets/label/lb_7c21?image=3', { replace: true });
    await waitImage('3'); flushSync(); expect(removeDialog()).toBeUndefined();
    r1.del.resolve(); await settle();
    expect([router.route.query.get('image'), removeDialog()]).toEqual(['3', undefined]);

    const r2 = startPendingRemove(); r2.confirm();
    const release = router.holdWhile((to) => to.name === 'runs'); env.onCleanup(release);
    router.go('/runs', { replace: true }); flushSync();
    expect([router.location.path, router.route.name]).toEqual(['/runs', 'label-job']);
    r2.del.resolve(); await settle();
    expect(router.location.path).toBe('/runs'); release();

    await openEditor(env, '1');
    const r3 = startPendingRemove(); r3.confirm();
    router.go('/runs', { replace: true }); env.unmount(); flushSync();
    r3.del.resolve(); await settle();
    expect(router.route.path).toBe('/runs');

    env.resetSubcase();
    await openEditor(env, '1');
    const pendingAsk = deferred<Awaited<ReturnType<typeof hub.api.startLabeling>>>();
    const startSpy = vi.spyOn(hub.api, 'startLabeling').mockReturnValue(pendingAsk.promise);
    const ask = button(/Ask /, editor()!)!; ask.click(); ask.click(); flushSync();
    expect(startSpy).toHaveBeenCalledTimes(1);
    env.unmount(); pendingAsk.reject(new Error('network down')); await settle();

    env.resetSubcase();
    await openEditor(env, '1');
    addBox(); pressKey('j');
    const confirmDlg = asking()!;
    vi.spyOn(confirmDlg, 'close').mockImplementation(() => { confirmDlg.open = false; });
    confirmDlg.dispatchEvent(new Event('cancel', { cancelable: true }));
    expect(confirmDlg.open).toBe(false);
    pressKey('j'); expect([!!asking(), confirmDlg.open]).toEqual([true, true]);
    confirmDlg.dispatchEvent(new Event('close')); flushSync();
    expect([!!asking(), confirmDlg.open]).toEqual([true, true]);

    env.resetSubcase();
    await openEditor(env, '23', 'lb_51d0');
    const reviewGate = deferred<LabelImage>();
    const reviewSpy = vi.spyOn(hub.api, 'reviewLabelImage').mockReturnValue(reviewGate.promise);
    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage');
    pressKey('Enter'); addBox(); pressKey('s', { ctrlKey: true });
    expect([reviewSpy.mock.calls.length, saveSpy.mock.calls.length]).toEqual([1, 0]);
    const img23 = (await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!;
    reviewGate.resolve({ ...img23, reviewed: true }); await tick(10);

    env.resetSubcase();
    await openEditor(env, '1', 'lb_51d0');
    const img1 = (await hub.api.labelImages('lb_51d0', { ids: ['1'] })).images[0]!;
    const saveGate = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(saveGate.promise);
    addBox(); pressKey('j'); click(button('Save', asking()!));
    hub.epoch++; flushSync();
    saveGate.resolve({ ...img1, status: 'labeled', source: 'manual', reviewed: true });
    await settle(10);
    expect(router.route.query.get('image')).toBe('1');
  });
});
