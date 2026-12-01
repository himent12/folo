// @vitest-environment happy-dom
// EditCanvas pointer gestures: resize, move, click-to-select, draw, focus transfer, multi-pointer/abort/blur/Escape guards.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Box } from '$lib/api/types';
import EditCanvas from './EditCanvas';
import { makeLabelImage, q, stubClientSize, until, useLabelDom } from './testHelpers';

const env = useLabelDom();
const img = makeLabelImage({ id: '1', file: 'a.jpg', width: 400, height: 300, status: 'labeled', source: 'agent' });
const start: Box[] = [
  { class: 0, x1: 32, y1: 187.68, x2: 160, y2: 307.68 - 100 },
  { class: 1, x1: 224, y1: 141.12, x2: 352, y2: 261.12 },
];

function mountCanvas(selected: number | null, boxes = signal<Box[]>(start)) {
  stubClientSize(env, 400, 300);
  vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
  const sel = signal<number | null>(selected);
  const onchange = vi.fn<(b: Box[]) => void>();
  env.mount(() => (
    <EditCanvas jobId="lb_1" img={img} classes={['a', 'b']} boxes={boxes.get()} bind:selected={sel} hovered={null} cls={0} disabled={false} onchange={onchange} />
  ));
  return { sel, onchange, canvas: q<HTMLElement>('.canvas', env.target) };
}

const selectedBox = (canvas: HTMLElement) =>
  until(() => {
    const im = canvas.querySelector('img');
    if (!im) return false;
    im.dispatchEvent(new Event('load'));
    flushSync();
    return canvas.querySelector('.box.selected');
  }, 'selected box');

const ptr = (on: EventTarget, type: string, [x, y]: [number, number], opts: PointerEventInit = {}) => {
  on.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, button: 0, pointerId: 1, bubbles: true, cancelable: true, ...opts }));
  flushSync();
};

function gesture(on: Element, from: [number, number], to: [number, number] = from) {
  ptr(on, 'pointerdown', from);
  for (let i = 1; i <= 4; i++) ptr(on, 'pointermove', [from[0] + ((to[0] - from[0]) * i) / 4, from[1] + ((to[1] - from[1]) * i) / 4]);
  ptr(on, 'pointerup', to);
}

describe('the editor canvas', () => {
  it("resizes and moves the selected box via presses on the box's own element", async () => {
    const { onchange, canvas } = mountCanvas(1);
    gesture(await selectedBox(canvas), [352, 261.12], [392, 291.12]);
    expect(onchange).toHaveBeenCalledTimes(1);
    expect(onchange.mock.calls[0]![0][1]).toEqual({ class: 1, x1: 224, y1: 141.12, x2: 392, y2: 291.12 });

    const second = mountCanvas(1);
    gesture(await selectedBox(second.canvas), [300, 200], [320, 210]);
    expect(second.onchange.mock.calls[0]![0][1]).toMatchObject({ x1: 244, x2: 372 });
  });

  it('selects on click without changing boxes, and clears selection on tiny empty click before drawing', () => {
    const first = mountCanvas(null);
    gesture(q('.hit', first.canvas), [96, 200], [98, 201]);
    expect(first.sel.peek()).toBe(0);
    expect(first.onchange).not.toHaveBeenCalled();

    const second = mountCanvas(1);
    gesture(q('.hit', second.canvas), [380, 20], [383, 23]);
    expect(second.onchange).not.toHaveBeenCalled();
    expect(second.sel.peek()).toBeNull();
    gesture(q('.hit', second.canvas), [360, 10], [390, 40]);
    expect(second.onchange.mock.calls[0]![0]).toHaveLength(3);
  });

  it('drops a gesture whose boxes changed under it, and takes focus from a dialog field', async () => {
    const boxes = signal<Box[]>(start);
    const { onchange, canvas } = mountCanvas(1, boxes);
    const on = await selectedBox(canvas);
    ptr(on, 'pointerdown', [300, 200]);
    ptr(on, 'pointermove', [330, 220]);
    boxes.set([start[1]!, start[0]!]);
    flushSync();
    ptr(on, 'pointerup', [330, 220]);
    expect(onchange).not.toHaveBeenCalled();

    const dialog = document.body.appendChild(document.createElement('dialog'));
    env.onCleanup(() => dialog.remove());
    dialog.tabIndex = -1;
    const note = dialog.appendChild(document.createElement('input'));
    const next = mountCanvas(null);
    dialog.append(env.target);
    note.focus();
    gesture(q('.hit', next.canvas), [96, 200]);
    expect(document.activeElement).toBe(dialog);
  });

  it('ignores secondary pointers during an active drag and cancels cleanly on lostpointercapture or mid-drag boxes change', async () => {
    const boxes = signal<Box[]>(start);
    const { onchange, canvas } = mountCanvas(1, boxes);
    const on = await selectedBox(canvas);
    ptr(on, 'pointerdown', [300, 200], { pointerId: 1 });
    ptr(on, 'pointermove', [320, 210], { pointerId: 1 });
    ptr(on, 'pointermove', [50, 50], { pointerId: 2 });
    ptr(on, 'pointerup', [50, 50], { pointerId: 2 });
    expect(onchange).not.toHaveBeenCalled();

    ptr(on, 'pointerup', [320, 210], { pointerId: 1 });
    expect(onchange).toHaveBeenCalledTimes(1);
    expect(onchange.mock.calls[0]![0][1]).toMatchObject({ x1: 244, x2: 372 });

    const hit = q('.hit', canvas);
    ptr(hit, 'pointerdown', [360, 10], { pointerId: 3 });
    ptr(hit, 'pointermove', [390, 40], { pointerId: 3 });
    expect(canvas.querySelectorAll('.box').length).toBe(3);
    canvas.dispatchEvent(new PointerEvent('lostpointercapture', { pointerId: 3, bubbles: true }));
    flushSync();
    expect(canvas.querySelectorAll('.box').length).toBe(2);
    expect(onchange).toHaveBeenCalledTimes(1);

    ptr(hit, 'pointerdown', [360, 10], { pointerId: 4 });
    ptr(hit, 'pointermove', [390, 40], { pointerId: 4 });
    expect(canvas.querySelectorAll('.box').length).toBe(3);
    boxes.set([start[0]!]);
    flushSync();
    expect(canvas.querySelectorAll('.box').length).toBe(1);
  });

  it('cancels a stuck mouse drag on buttons=0 or window blur, and cancels active drag on Escape without bubbling', async () => {
    const { onchange, canvas } = mountCanvas(1);
    await selectedBox(canvas);
    const hit = q('.hit', canvas);
    const mouse = (id: number, buttons = 1) => ({ pointerId: id, buttons, pointerType: 'mouse' as const });

    ptr(hit, 'pointerdown', [360, 10], mouse(7));
    ptr(hit, 'pointermove', [390, 40], mouse(7));
    expect(canvas.querySelectorAll('.box').length).toBe(3);
    ptr(hit, 'pointermove', [395, 45], mouse(7, 0));
    expect(canvas.querySelectorAll('.box').length).toBe(2);
    expect(onchange).not.toHaveBeenCalled();

    ptr(hit, 'pointerdown', [360, 10], mouse(8));
    ptr(hit, 'pointermove', [390, 40], mouse(8));
    expect(canvas.querySelectorAll('.box').length).toBe(3);
    window.dispatchEvent(new Event('blur'));
    flushSync();
    expect(canvas.querySelectorAll('.box').length).toBe(2);
    expect(onchange).not.toHaveBeenCalled();

    gesture(hit, [360, 10], [390, 40]);
    expect(onchange).toHaveBeenCalledTimes(1);

    let bubbled = 0;
    const onBubble = (e: KeyboardEvent) => { if (e.key === 'Escape') bubbled++; };
    window.addEventListener('keydown', onBubble);
    env.onCleanup(() => window.removeEventListener('keydown', onBubble));
    ptr(hit, 'pointerdown', [360, 10], mouse(11));
    ptr(hit, 'pointermove', [390, 40], mouse(11));
    expect(canvas.querySelectorAll('.box').length).toBe(3);
    const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    window.dispatchEvent(esc);
    flushSync();
    expect([esc.defaultPrevented, bubbled, canvas.querySelectorAll('.box').length]).toEqual([true, 0, 2]);
    expect(onchange).toHaveBeenCalledTimes(1);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    expect(bubbled).toBe(1);

    gesture(hit, [360, 10], [390, 40]);
    expect(onchange).toHaveBeenCalledTimes(2);
  });
});
