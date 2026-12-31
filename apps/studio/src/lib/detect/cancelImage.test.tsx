// @vitest-environment happy-dom
// Cancelling images: how `src` goes in and outside the page, and that a cancelled image reports nothing.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { createTestScope } from '../../../framework/testing';
import { drawUrlToCanvas } from '../../routes/world/worldCanvas';
import { cancelImage, cancelOnRemove } from './cancelImage';
import DetectionView from './DetectionView';

const { hostEl, mount: mountIn } = createTestScope({ autoAfterEach: true, autoFlush: true, restoreMocks: true, afterMocks: () => { document.body.innerHTML = ''; } });
const mount = (code: () => JSX.Element) => { const host = hostEl('div'), m = mountIn(code, host); return { img: host.querySelector('img')!, unmount: m.unmount }; };

describe('cancelImage', () => {
  it('takes src off an image in the page and empties it on one outside', () => {
    const inside = document.body.appendChild(document.createElement('img')), outside = document.createElement('img');
    for (const el of [inside, outside]) { el.src = '/a.png'; cancelImage(el); }
    expect([inside.getAttribute('src'), outside.getAttribute('src')]).toEqual([null, '']);
  });

  it('cancels when the owner goes, whether the node left the page before or not', () => {
    const view = () => <figure><img ref={cancelOnRemove} src="/a.png" alt="" /></figure>, stays = mount(view), left = mount(view);
    left.img.parentElement!.remove();
    expect([stays.img.getAttribute('src'), left.img.getAttribute('src')]).toEqual(['/a.png', '/a.png']);
    stays.unmount(); left.unmount();
    expect([stays.img.getAttribute('src'), left.img.getAttribute('src')]).toEqual([null, '']);
  });

  it('reports a failed image, but nothing once it is cancelled outside the page, where emptying src fires an error', async () => {
    vi.spyOn(HTMLImageElement.prototype, 'naturalWidth', 'get').mockReturnValue(640);
    let reject!: (e: Error) => void;
    vi.spyOn(HTMLImageElement.prototype, 'decode').mockImplementation(() => new Promise<void>((_, no) => (reject = no)));
    const reported: boolean[] = [], view = () => <DetectionView src="/a.png" width={640} height={480} classes={['a']} onload={(ok) => reported.push(ok)} />;
    const failed = mount(view); failed.img.dispatchEvent(new Event('error')); expect(reported).toEqual([false]);

    const gone = mount(view); gone.img.dispatchEvent(new Event('load')); gone.img.closest('.view')!.remove(); gone.unmount();
    gone.img.dispatchEvent(new Event('error')); reject(new Error('src changed')); await Promise.resolve(); flushSync();
    expect([gone.img.getAttribute('src'), reported]).toEqual(['', [false]]);

    // The view stays and only its image goes.
    const src = signal<string | null>('/a.png'), kept = mount(() => <DetectionView src={src.get()} width={640} height={480} classes={['a']} onload={(ok) => reported.push(ok)} />);
    kept.img.remove(); src.set(null); flushSync(); kept.img.dispatchEvent(new Event('error'));
    expect([kept.img.getAttribute('src'), reported]).toEqual(['', [false]]);
  });

  it('empties the src of a world frame that is no longer wanted, without drawing it', async () => {
    const Original = globalThis.Image, made: HTMLImageElement[] = [];
    vi.stubGlobal('Image', class extends Original { constructor() { super(); made.push(this); } });
    const request = new AbortController(), canvas = document.createElement('canvas'), drawn = drawUrlToCanvas(canvas, '/frame.png', 8, 8, request.signal);
    expect(made.map((im) => im.getAttribute('src'))).toEqual(['/frame.png']);
    request.abort(); made[0]!.dispatchEvent(new Event('error'));
    expect([await drawn, made[0]!.getAttribute('src'), canvas.width]).toEqual([false, '', document.createElement('canvas').width]);
    vi.unstubAllGlobals();
  });
});
