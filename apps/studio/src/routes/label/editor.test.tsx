// @vitest-environment happy-dom
// Consolidated labeling editor tests: EditCanvas gestures/guards, saving/leave prompts, keys/focus/undo/redo, ask-again/review/races, conflicts, history, locked drafts, and 1–9/U/D/P shortcuts.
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
  editorStatus, firstSize, footer, holdApiMethod, hoverTooltip as hoverTip, inEditor, loadEditorImage, makeLabelImage, mockSoleImage,
  noteInput, openEditor, pressKey, q, qa, removeDialog, selectedSize, settle, stubClientSize, tick, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const hash = () => decodeURIComponent(location.hash);
const chips = () => qa<HTMLButtonElement>('.class-keys button.ck', editor()!);
const askBtn = () => until(() => { const b = inEditor('Ask Claude Code'); return b && !b.disabled ? b : null; }, 'agents loading');
const statusLine = () => editor()!.querySelector('.dialog-status')?.textContent ?? '';
const waitImage = async (id: string) => { await vi.waitFor(() => expect(router.route.query.get('image')).toBe(id)); await loadEditorImage(); };
const firstImage = async (job = 'lb_7c21') => (await hub.api.labelImages(job, { limit: 1 })).images[0]!;
const startPendingRemove = () => {
  const del = deferred(), spy = vi.spyOn(hub.api, 'deleteLabelImage').mockReturnValue(del.promise);
  click(inEditor('Remove image')); return { del, spy, confirm: () => click(button('Remove image', removeDialog()!)) };
};
async function openFromGrid(job = 'lb_7c21') {
  const at = `#/datasets/label/${job}`; history.replaceState(history.state, '', at); router.route = parse(at); env.open(LabelJobPage);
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
  const selectedBox = (canvas: HTMLElement) => until(() => { const im = canvas.querySelector('img'); if (!im) return false; im.dispatchEvent(new Event('load')); flushSync(); return canvas.querySelector('.box.selected'); }, 'selected box');
  const ptr = (on: EventTarget, type: string, [x, y]: [number, number], opts: PointerEventInit = {}) => { on.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, button: 0, pointerId: 1, bubbles: true, cancelable: true, ...opts })); flushSync(); };
  const gesture = (on: Element, from: [number, number], to: [number, number] = from) => {
    ptr(on, 'pointerdown', from);
    for (let i = 1; i <= 4; i++) ptr(on, 'pointermove', [from[0] + ((to[0] - from[0]) * i) / 4, from[1] + ((to[1] - from[1]) * i) / 4]);
    ptr(on, 'pointerup', to);
  };

  it('handles duplicate drag, inner selection, touch browse/edit, mouse resize/move/draw, and drag cancellations', async () => {
    const orig = { class: 0, x1: 2.06, y1: 100, x2: 397.94, y2: 180 }, saved = [orig, duplicateBox(orig, 400, 300)].map(tidy);
    const c1 = mountCanvas(1, signal(saved)); gesture(c1.canvas, [202, 148], [202, 168]);
    expect([c1.sel.peek(), c1.onchange.mock.calls[0]?.[0][1]]).toEqual([1, { ...saved[1], y1: 128, y2: 208 }]);

    env.resetSubcase();
    const { sel, onchange, canvas } = mountCanvas(null, undefined, false), touch = { pointerType: 'touch' }, hit = q('.hit', canvas);
    await Promise.resolve(); expect(canvas.classList.contains('browse')).toBe(true);
    ptr(hit, 'pointerdown', [300, 220], touch); ptr(hit, 'pointermove', [300, 130], touch); ptr(hit, 'pointerup', [300, 220], touch); expect(sel.peek()).toBeNull();
    ptr(hit, 'pointerdown', [300, 200], touch); ptr(hit, 'pointerup', [300, 200], touch); expect([sel.peek(), onchange.mock.calls.length, canvas.querySelector('.grip')]).toEqual([1, 0, null]);
    ptr(canvas, 'pointermove', [300, 200], { pointerType: 'mouse' }); expect(canvas.querySelectorAll('.grip')).toHaveLength(8);

    env.resetSubcase(); const edit = mountCanvas(null, undefined, true);
    ptr(edit.canvas, 'pointerdown', [20, 20], touch); ptr(edit.canvas, 'pointermove', [70, 80], touch); ptr(edit.canvas, 'pointerup', [70, 80], touch);
    expect(edit.onchange.mock.calls[0]?.[0].at(-1)).toMatchObject({ x1: 20, y1: 20, x2: 70, y2: 80 });

    const first = mountCanvas(1); gesture(await selectedBox(first.canvas), [352, 261.12], [392, 291.12]);
    expect(first.onchange.mock.calls[0]![0][1]).toEqual({ class: 1, x1: 224, y1: 141.12, x2: 392, y2: 291.12 });
    const clearDraw = mountCanvas(1);
    gesture(q('.hit', clearDraw.canvas), [380, 20], [383, 23]); expect([clearDraw.sel.peek(), clearDraw.onchange.mock.calls.length]).toEqual([null, 0]);
    gesture(q('.hit', clearDraw.canvas), [360, 10], [390, 40]); expect(clearDraw.onchange.mock.calls[0]![0]).toHaveLength(3);

    env.resetSubcase();
    const b2 = signal<Box[]>(start), c2 = mountCanvas(1, b2), on2 = await selectedBox(c2.canvas), hit2 = q('.hit', c2.canvas);
    ptr(on2, 'pointerdown', [300, 200], { pointerId: 1 }); ptr(on2, 'pointermove', [320, 210], { pointerId: 1 });
    ptr(on2, 'pointermove', [50, 50], { pointerId: 2 }); ptr(on2, 'pointerup', [50, 50], { pointerId: 2 }); expect(c2.onchange).not.toHaveBeenCalled();
    ptr(on2, 'pointerup', [320, 210], { pointerId: 1 }); expect(c2.onchange).toHaveBeenCalledTimes(1);
    ptr(hit2, 'pointerdown', [360, 10], { pointerId: 3, pointerType: 'mouse', buttons: 1 }); ptr(hit2, 'pointermove', [390, 40], { pointerId: 3, pointerType: 'mouse', buttons: 1 });
    const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }); window.dispatchEvent(esc); flushSync();
    expect([esc.defaultPrevented, c2.canvas.querySelectorAll('.box').length, c2.onchange.mock.calls.length]).toEqual([true, 2, 1]);
    ptr(hit2, 'pointerdown', [360, 10], { pointerId: 4, pointerType: 'mouse', buttons: 1 }); ptr(hit2, 'pointermove', [390, 40], { pointerId: 4, pointerType: 'mouse', buttons: 1 });
    window.dispatchEvent(new Event('blur')); flushSync(); expect(c2.canvas.querySelectorAll('.box').length).toBe(2);
  });
});

describe('Editor saving, unsaved leave prompts, keys, focus, and undo/redo', () => {
  it('scopes late saves, preserves mid-save/external edits, saves empty backgrounds, and guards leave/beforeunload', async () => {
    await openEditor(env, '1');
    const answer = deferred<LabelImage>(), update = vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(answer.promise);
    addBox(); click(inEditor('Save'));
    const [, , sent] = update.mock.calls[0]!;
    pressKey('j'); click(button(/Discard/, asking()!)); await waitImage('2'); flushSync();
    addBox(); addBox(); answer.resolve({ ...(await firstImage()), status: 'labeled', source: 'manual', boxes: sent }); await settle();
    expect([boxCount(), footer(), /Saved/.test(editorStatus())]).toEqual([2, expect.stringMatching(/Unsaved changes/), false]);

    env.resetSubcase(); await openEditor(env, '1'); addBox();
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }, { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 }]);
    await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere');
    click(inEditor('Discard')); expect(boxCount()).toBe(2);

    env.resetSubcase(); await openEditor(env, '3');
    expect(inEditor('Save')!.disabled).toBe(false); click(inEditor('Save'));
    await vi.waitFor(async () => expect((await hub.api.labelImages('lb_7c21', { limit: 3 })).images[2]).toMatchObject({ id: '3', status: 'labeled', source: 'manual', boxes: [] }));
  });

  it('guards unsaved leave and beforeunload prompts', async () => {
    await openEditor(env, '1');
    const unload = () => { const e = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(e); return e.defaultPrevented; };
    expect(unload()).toBe(false); addBox(); expect(unload()).toBe(true);
    const tab = tabHistory(); tab.follow('#/runs'); await tab.settle(); flushSync();
    expect([router.route.path, !!asking()]).toEqual(['/datasets/label/lb_7c21', true]);
    click(button('Save', asking()!)); await vi.waitFor(() => expect(router.route.path).toBe('/runs'));
    expect([tab.hashes(), (await firstImage()).boxes.length]).toEqual([['#/datasets/label/lb_7c21?image=1', '#/runs'], 1]);
  });

  it('moves/resizes with arrows, restores focus, clears hover on step, and coalesces undo/redo', async () => {
    await openEditor(env, '1');
    const sent = vi.spyOn(hub.api, 'updateLabelImage'); q<HTMLButtonElement>('[data-add-box]', editor()!).focus(); addBox();
    const { width, height } = await firstImage(), side = Math.round(Math.min(width, height) / 4);
    pressKey('ArrowRight'); pressKey('ArrowDown', { shiftKey: true }); pressKey('ArrowRight', { altKey: true }); pressKey('ArrowDown', { altKey: true, shiftKey: true });
    expect(selectedSize()).toBe(`bolt ${side + 1}×${side + 10} pixels`);
    click(inEditor('Save')); await vi.waitFor(() => expect(sent).toHaveBeenCalled());
    const x1 = Math.round((width - side) / 2) + 1, y1 = Math.round((height - side) / 2) + 10;
    expect(sent.mock.calls[0]![2]).toEqual([{ class: 0, x1, y1, x2: x1 + side + 1, y2: y1 + side + 10 } satisfies Box]);
    await until(() => /No changes yet/.test(footer()), 'saved'); expect(document.activeElement).toBe(q('.canvas-box', editor()!));
    expect(pressKey('Escape').defaultPrevented).toBe(true); expect(selectedSize()).toBeUndefined();

    env.resetSubcase(); stubClientSize(env, 400, 300); vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
    await openEditor(env, '1', 'lb_51d0');
    const loadCanvas = () => until(() => { const im = editor()!.querySelector('.canvas img'); if (!im) return false; im.dispatchEvent(new Event('load')); flushSync(); return editor()!.querySelector('.canvas .box'); }, 'canvas boxes');
    await loadCanvas();
    boxBtn().dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse', bubbles: true })); flushSync(); expect(editor()!.querySelector('.canvas .box.active')).not.toBeNull();
    pressKey('j'); await waitImage('2'); await loadCanvas(); expect(editor()!.querySelector('.canvas .box.active')).toBeNull();

    env.resetSubcase(); await openEditor(env, '1'); expect(byAria('Undo').disabled).toBe(true); addBox();
    const added = firstSize(); pressKey('ArrowRight'); pressKey('ArrowRight');
    expect([pressKey('z', { ctrlKey: true }).defaultPrevented, firstSize(), boxCount()]).toEqual([true, added, 1]);
    pressKey('z', { metaKey: true }); expect([boxCount(), /Unsaved changes/.test(footer())]).toEqual([0, false]);
    pressKey('z', { ctrlKey: true, shiftKey: true }); expect(boxCount()).toBe(1);
    click(inEditor('Discard')); expect(boxCount()).toBe(0);
    click(byAria('Undo')); expect([boxCount(), /Unsaved changes/.test(footer())]).toEqual([1, true]);
    click(inEditor('Discard')); click(byAria('Next image')); await waitImage('2'); flushSync();
    expect(byAria('Undo').disabled).toBe(true);
  });
});

describe('Editor phone reveal, ask again, reviewing, async races, conflicts, history, locked drafts, and shortcuts', () => {
  async function openScrolled(id = '23', job = 'lb_51d0', extra = '') {
    const viewport = stubMatchMedia(true); await openEditor(env, id, job, extra);
    const sheet = q('.body', editor()!), canvas = q('.canvas-box', sheet);
    sheet.getBoundingClientRect = () => new DOMRect(0, 108, 320, 439);
    canvas.getBoundingClientRect = () => new DOMRect(20, 168 - sheet.scrollTop, 280, 210);
    sheet.scrollTop = 275;
    return { sheet, canvas, viewport, revealed: () => canvas.getBoundingClientRect().top >= sheet.getBoundingClientRect().top };
  }

  it('reveals hidden phone images on review/step while yielding to deliberate scroll, focus, and desktop', async () => {
    const { sheet, canvas, viewport, revealed } = await openScrolled('23', 'lb_51d0', '&show=review');
    addBox(); pressKey('Enter', {}, canvas); await waitImage('24'); expect([document.activeElement, revealed()]).toEqual([canvas, true]);
    sheet.scrollTop = 275; click(inEditor('Looks right')); await waitImage('25'); expect(revealed()).toBe(true);
    sheet.scrollTop = 275; viewport.setPhone(false); click(inEditor('Looks right')); await waitImage('26'); expect(sheet.scrollTop).toBe(275);

    env.resetSubcase(); const s2 = await openScrolled('23', 'lb_51d0', '&show=review'), pending = holdApiMethod('reviewLabelImage');
    s2.sheet.scrollTop = 0; click(inEditor('Looks right'));
    s2.sheet.dispatchEvent(new Event('touchmove', { bubbles: true })); s2.sheet.scrollTop = 220;
    pending.go(); await waitImage('24'); expect(s2.sheet.scrollTop).toBe(220);
    s2.sheet.scrollTop = 275; pressKey('j'); byAria('Previous image').focus(); await waitImage('25'); expect(s2.sheet.scrollTop).toBe(275);
  });

  it('follows Ask again, handles Enter review/unmark, and guards remove/epoch races', async () => {
    await openEditor(env, '2'); click(await askBtn()); await until(() => /is labeling this image again/.test(statusLine()), 'labeling again');
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
    await until(() => /New boxes/.test(statusLine()), 'new boxes');

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0');
    expect(pressKey('Enter').defaultPrevented).toBe(true); await waitImage('24');
    expect((await hub.api.labelImages('lb_51d0', { limit: 24 })).images[22]).toMatchObject({ id: '23', source: 'agent', reviewed: true });
    await openEditor(env, '5', 'lb_51d0'); click(inEditor('Mark not reviewed')); await until(() => inEditor('Looks right'), 'unmarked');
  });

  it('guards pending remove and connection epoch save races', async () => {
    await openEditor(env, '1');
    const rem = startPendingRemove(); rem.confirm(); rem.confirm();
    expect([rem.spy.mock.calls.length, button('Keep it', removeDialog()!)!.disabled]).toEqual([1, true]);
    rem.del.resolve(); await settle(); expect(removeDialog()).toBeUndefined();

    env.resetSubcase(); await openEditor(env, '1', 'lb_51d0');
    const img1 = (await hub.api.labelImages('lb_51d0', { ids: ['1'] })).images[0]!, saveGate = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(saveGate.promise);
    addBox(); pressKey('j'); click(button('Save', asking()!)); hub.epoch++; flushSync();
    saveGate.resolve({ ...img1, status: 'labeled', source: 'manual', reviewed: true }); await settle(10); expect(router.route.query.get('image')).toBe('1');
  });

  it('guards decode errors, review conflicts, -0 revisions, and stale ?image= params', async () => {
    vi.spyOn(hub, 'suspect').mockResolvedValue(false);
    const rev = vi.spyOn(hub.api, 'reviewLabelImage'); await openEditor(env, '23', 'lb_51d0');
    q('.canvas img', editor()!).dispatchEvent(new Event('error')); flushSync();
    pressKey('Enter'); expect([!!inEditor('Retry'), inEditor('Add box')?.disabled, rev.mock.calls.length]).toEqual([true, true, 0]);
    click(inEditor('Retry')); await loadEditorImage(); expect(inEditor('Add box')?.disabled).toBe(false);

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0'); const shown = boxCount();
    const revHold = holdApiMethod('reviewLabelImage'); click(inEditor('Looks right'));
    await hub.api.updateLabelImage('lb_51d0', '23', []); await revHold.real('lb_51d0', '23', false); await until(() => boxCount() === 0, 'cleared');
    revHold.go(); await until(() => /Changed elsewhere/.test(editorStatus()), 'conflict');
    expect([revHold.spy.mock.calls[0]![3], router.route.query.get('image')]).toEqual([expect.stringMatching(new RegExp(`^${shown}-`)), '23']);

    env.resetSubcase(); const events = captureLabelStream(); await openEditor(env, '23', 'lb_51d0'); await events.ready();
    const img = (await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!;
    const zero = { ...img, boxes: img.boxes.map((b, i) => (i ? b : { ...b, x1: 0 })) }, negZero = { ...zero, boxes: zero.boxes.map((b, i) => (i ? b : { ...b, x1: -0 })) };
    for (const next of [zero, negZero]) { events.send(next); await new Promise((r) => requestAnimationFrame(r)); flushSync(); }
    const revSpy = vi.spyOn(hub.api, 'reviewLabelImage').mockImplementation(async (_j, _id, reviewed, exp) => { if (exp !== boxRevision(negZero.boxes)) throw new ApiError(409, 'label_boxes_changed', 'other'); return { ...negZero, reviewed }; });
    click(inEditor('Looks right')); await until(() => router.route.query.get('image') !== '23', 'advanced'); expect(revSpy).toHaveBeenCalledTimes(1);

    env.resetSubcase(); const at = '#/datasets/label/lb_7c21?image=img_gone'; history.replaceState(null, '', at); router.route = parse(at);
    const info = vi.spyOn(toast, 'info'); env.open(LabelJobPage);
    await until(() => document.querySelector('.grid, .tile, .empty') && router.route.query.get('image') === null, 'stale image dropped');
    expect([!!editor()?.open, info.mock.calls.length > 0]).toEqual([false, true]);
  });

  it('manages history, sole-image removal, locked-draft R11 protection, and 1–9/Undo/U/D/P shortcuts', async () => {
    const { depth } = await openFromGrid(); expect(history.length).toBe(depth + 1);
    pressKey('j'); await until(() => router.route.query.get('image') === '2', 'image 2'); expect(history.length).toBe(depth + 1);
    const back1 = vi.spyOn(history, 'back'); byAria('Close').click(); expect(back1).toHaveBeenCalledOnce();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'returned');

    env.resetSubcase(); mockSoleImage(); await openFromGrid(); addBox();
    click(inEditor('Remove image')); (await until(() => removeDialog() && button('Remove image', removeDialog()!), 'remove')).click();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to grid'); expect([asking(), !!editor()?.open]).toEqual([undefined, false]);

    env.resetSubcase(); const sse = captureLabelStream(); await openEditor(env, '5', 'lb_51d0'); await sse.ready();
    const orig = (await hub.api.labelImages('lb_51d0', { ids: ['5'] })).images[0]!, before = boxCount();
    click(boxBtn()); pressKey('Delete'); sse.send({ ...orig, status: 'labeling' });
    await until(() => editor()!.textContent?.includes('The agent is labeling this image'), 'locked');
    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage'); pressKey('s', { ctrlKey: true }); expect([inEditor('Save')!.disabled, saveSpy.mock.calls.length]).toEqual([true, 0]);
    pressKey('j'); expect([button('Save', asking()!)!.disabled, button('Discard changes', asking()!)!.disabled]).toEqual([true, false]);
    click(byAria('Close', asking()!)); sse.send({ ...orig, status: 'labeled' });
    await until(() => !inEditor('Save')!.disabled, 'unlocked'); click(inEditor('Save'));
    await until(() => saveSpy.mock.calls.length === 1 && !footer().includes('Unsaved changes'), 'saved after unlock');

    env.resetSubcase(); vi.useFakeTimers(); await openEditor(env, '1');
    const undoBtn = byAria('Undo'), depthEl = () => editor()!.querySelector('.hist-depth')?.textContent?.trim();
    expect([undoBtn.disabled, hoverTip(undoBtn.parentElement!)]).toEqual([true, expect.stringContaining('Nothing to undo')]);
    pressKey('2'); addBox(); expect([chips()[1]!.getAttribute('aria-pressed'), depthEl()]).toEqual(['true', 'History: 1 undo · 0 redo']);
    pressKey('1'); expect(chips()[0]!.getAttribute('aria-pressed')).toBe('true');
    pressKey('d'); expect(boxCount()).toBe(2); click(inEditor('Save')); await until(() => !footer().includes('Unsaved changes'), 'saved');
    pressKey('j'); await waitImage('2');
    const copyBtn = q<HTMLButtonElement>('[data-copy-prev]', editor()!); expect([boxCount(), copyBtn.disabled, copyBtn.textContent?.includes('(2)')]).toEqual([0, false, true]);
    click(copyBtn); expect([boxCount(), editorStatus().includes('Copied 2 boxes')]).toEqual([2, true]);
    pressKey('p'); expect(editorStatus()).toContain('Already copied');
    vi.useRealTimers();

    env.resetSubcase(); const statuses = ['pending', 'labeled', 'labeling', 'failed', 'labeled'] as const, origU = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => { const page = await origU(jobId, query); return { ...page, total: 5, images: page.images.slice(0, 5).map((im, i) => ({ ...im, status: statuses[i]! })) }; });
    await openEditor(env, '1'); expect(pressKey('u').defaultPrevented).toBe(true); await until(() => router.route.query.get('image') === '4', 'jumped to 4');
    pressKey('U'); await until(() => router.route.query.get('image') === '1', 'wrapped to 1');

    env.resetSubcase();
    env.mount(() => <EditorHints classes={Array.from({ length: 10 }, (_, i) => `c${i + 1}`)} activeClass={0} hasSelection={false} disabled={false} touch={false} onselectclass={() => {}} />);
    expect([qa('button.ck', env.target).length, env.target.querySelector('.key-strip')?.getAttribute('role')]).toEqual([9, 'group']);
    env.mount(() => <EditorHints classes={['A', 'B']} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect([qa('button.ck', env.target).length, env.target.querySelector('.key-strip')]).toEqual([2, null]);
  });
});
