// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { PROBE_DELAYS, Reach } from '$lib/api/reach';
import { createTestScope, until } from '../../../framework/testing';
import { drawUrlToCanvas } from '../../routes/world/worldCanvas';
import { cancelImage, cancelOnRemove } from './cancelImage';
import ClassStrip from './ClassStrip';
import DatasetImage from './DatasetImage';
import DetectionView, { type ViewBox } from './DetectionView';
import { BELOW_GAP, CHIP_H, placeChips, type ChipBox, type ChipBounds } from './chips';
import { effectiveMinConf, filterDetections, iou, nms, thresholdForClass, type NmsBox } from './nms';

const { defer, hostEl, mount: mountIn } = createTestScope({ autoAfterEach: true, autoFlush: true, restoreMocks: true, afterMocks: () => { document.body.innerHTML = ''; } });
const mount = (code: () => JSX.Element, tag: keyof HTMLElementTagNameMap = 'div') => { const host = hostEl(tag); const m = mountIn(code, host); return { host, container: host, unmount: m.unmount }; };
const stubClientSize = (w: number, h: number, onlyView = false) => {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) { return !onlyView || this.classList.contains('view') ? w : 0; });
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockImplementation(function (this: HTMLElement) { return !onlyView || this.classList.contains('view') ? h : 0; });
};

describe('ClassStrip, DetectionView, DatasetImage, placeChips & nms', () => {
  const BOXES: ViewBox[] = [{ class: 0, x1: 10, y1: 10, x2: 120, y2: 120, score: 0.91 }, { class: 1, x1: 180, y1: 40, x2: 300, y2: 180, score: 0.77 }];

  it('handles ClassStrip, DetectionView labels/events/decode, and DatasetImage load/outage/rev/button retry', async () => {
    const cs = mount(() => <ClassStrip dataset="Fasteners" counts={[300, 0, 100, 600]} classes={['bolt', 'nut', 'washer', 'screw']} />), btn = cs.host.querySelector('button')!;
    expect([btn.getAttribute('aria-label'), cs.host.querySelector('[title]')]).toEqual(['Class balance for Fasteners', null]);
    btn.click(); flushSync();
    expect([...document.getElementById(btn.getAttribute('aria-controls')!)!.querySelectorAll('[role=listitem]')].map((r) => r.textContent!.replace(/\s+/g, ' ').trim())).toEqual(['screw 600 60%', 'bolt 300 30%', 'washer 100 10%']);
    cs.unmount();

    stubClientSize(640, 480, true);
    const slice = signal<[number, number, number?, number?]>([0, 30]), hovered: Array<number | null> = [], selected: number[] = [];
    const dv = mount(() => <DetectionView src="data:image/png;base64,AA==" width={640} height={480} boxes={BOXES} classes={['cat', 'dog']} selected={1} labelSlice={slice.get()} onhover={(i) => hovered.push(i)} onselect={(i) => selected.push(i)} />);
    const img = dv.container.querySelector<HTMLElement>('img')!, box0 = dv.container.querySelector<HTMLElement>('[data-box="0"]')!, box1 = dv.container.querySelector<HTMLElement>('[data-box="1"]')!;
    const ptr = (el: HTMLElement, type: string, relatedTarget: HTMLElement) => el.dispatchEvent(new PointerEvent(type, { bubbles: true, relatedTarget }));
    expect([img.getAttribute('decoding'), 180 + parseFloat(box1.querySelector<HTMLElement>('.chip')!.style.left) + 64 <= 192]).toEqual(['async', true]);
    slice.set([30, 35]); flushSync(); expect(box1.querySelector('.chip')).toBeNull();
    slice.set([0, 100, 25, 75]); flushSync(); expect(40 + parseFloat(box1.querySelector<HTMLElement>('.chip')!.style.top)).toBeGreaterThanOrEqual(120);
    ptr(box0, 'pointerover', img); ptr(box0, 'pointerout', box1); ptr(box1, 'pointerover', box0); ptr(box1, 'pointerout', img); box1.click();
    expect([hovered, selected]).toEqual([[0, 1, null], [1]]); dv.unmount();

    const resolvers: Array<{ res: () => void; rej: (e: Error) => void }> = [];
    vi.spyOn(HTMLImageElement.prototype, 'naturalWidth', 'get').mockReturnValue(640);
    vi.spyOn(HTMLImageElement.prototype, 'decode').mockImplementation(() => new Promise<void>((res, rej) => void resolvers.push({ res, rej })));
    const src = signal<string | null>('/img/a.png'), outcomes: boolean[] = [];
    const dec = mount(() => <DetectionView src={src.get()} priority="low" width={640} height={480} boxes={BOXES} classes={['cat', 'dog']} onload={(ok) => outcomes.push(ok)} />);
    const dImg = dec.container.querySelector<HTMLImageElement>('img')!, settle = async (fn: () => void) => { fn(); await Promise.resolve(); flushSync(); };
    dImg.dispatchEvent(new Event('load')); flushSync(); expect([dImg.getAttribute('fetchpriority'), dImg.classList.contains('loaded')]).toEqual(['low', false]);
    await settle(() => resolvers[0]!.res()); expect([dImg.classList.contains('loaded'), outcomes]).toEqual([true, [true]]);
    src.set('/img/b.png'); flushSync(); dImg.dispatchEvent(new Event('load')); src.set('/img/c.png'); flushSync();
    await settle(() => resolvers[1]!.res()); expect(outcomes).toEqual([true]);
    dImg.dispatchEvent(new Event('load')); await settle(() => resolvers[2]!.rej(new Error('corrupt'))); expect(outcomes).toEqual([true, false]);
    src.set('/img/e.png'); flushSync(); dImg.dispatchEvent(new Event('load')); dec.unmount();
    await settle(() => resolvers[3]!.res()); expect(outcomes).toEqual([true, false]);
  });

  it('handles DatasetImage load/retry, outage probing & recovery, rev refetch, src stripping, and button-hosted retry', async () => {
    const mountImage = (imageUrl: () => Promise<string>, inside: keyof HTMLElementTagNameMap = 'div', rev?: () => number) => {
      stubClientSize(200, 200);
      const prevApi = hub.api; defer(() => { hub.api = prevApi; });
      const api = new MockApi('normal', 0); api.imageUrl = vi.fn(imageUrl); hub.api = api;
      const { host, unmount } = mount(() => <DatasetImage datasetId="ds" imageId="img" rev={rev?.()} width={100} height={100} classes={['a']} boxes={[{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }]} />, inside);
      return { host, url: api.imageUrl as ReturnType<typeof vi.fn>, unmount, waitImg: () => until(() => host.querySelector('img'), 'img'), waitFail: () => until(() => host.querySelector('.failed'), 'fail'), waitBox: () => until(() => host.querySelector('.box'), 'box') };
    };
    let fail = true; const m1 = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,a'; });
    const failed = await m1.waitFail(); fail = false; failed.querySelector<HTMLButtonElement>('button.retry')!.click();
    const img1 = await m1.waitImg(); img1.dispatchEvent(new Event('load')); await m1.waitBox();
    expect([m1.url.mock.calls.length, m1.host.querySelector('.dsimg')?.getAttribute('aria-busy')]).toEqual([2, 'false']); m1.unmount();

    let up = false; const reach = new Reach(); reach.reset(vi.fn(async () => { if (!up) throw new Error('down'); }));
    vi.spyOn(hub, 'suspect').mockImplementation(() => reach.suspect()); vi.spyOn(hub, 'back', 'get').mockImplementation(() => reach.back);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const m2 = mountImage(async () => '/api/datasets/ds/images/img?thumb=256'), first = await m2.waitImg();
    first.dispatchEvent(new Event('error')); await m2.waitFail(); expect([first.hasAttribute('src'), reach.offline]).toEqual([false, true]);
    up = true; await vi.advanceTimersByTimeAsync(PROBE_DELAYS[0]!);
    const second = await m2.waitImg(); expect(second).not.toBe(first); m2.unmount(); expect(second.hasAttribute('src')).toBe(false); vi.useRealTimers();

    const rev = signal(0), m3 = mountImage(async () => '/api/datasets/ds/images/0?thumb=256', 'div', () => rev.get());
    await m3.waitImg(); rev.set(2); await until(() => m3.host.querySelector('img')?.getAttribute('src')?.endsWith('&rev=2'), 'rev 2'); m3.unmount();

    fail = true; const mBtn = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,a'; }, 'button'), onclick = vi.fn();
    document.body.addEventListener('click', onclick); defer(() => document.body.removeEventListener('click', onclick));
    mBtn.host.setAttribute('aria-label', 'Use img.jpg'); expect((await mBtn.waitFail()).querySelector('button')).toBeNull();
    fail = false; mBtn.host.click(); await until(() => !mBtn.host.querySelector('.failed'), 'recovery');
    expect([onclick.mock.calls.length, mBtn.host.getAttribute('aria-label')]).toEqual([0, 'Use img.jpg']);
  });

  it('leaves the boxes a drag cannot reach untouched, and ends up as a view opened on the dragged boxes would', () => {
    stubClientSize(640, 480, true);
    const grid = (dx: number): ViewBox[] => far.map((b, i) => (i === 7 ? { ...b, x1: b.x1 + dx, x2: b.x2 + dx } : b));
    const far: ViewBox[] = Array.from({ length: 24 }, (_, i) => ({ class: i % 2, x1: 10 + (i % 6) * 104, y1: 40 + Math.floor(i / 6) * 110, x2: 70 + (i % 6) * 104, y2: 100 + Math.floor(i / 6) * 110 }));
    const boxes = signal(far), view = (list: () => ViewBox[]) => mount(() => <DetectionView src={null} width={640} height={480} boxes={list()} classes={['cat', 'dog']} selected={7} />).container;
    const live = view(() => boxes.get()), touched = new Set<string>(), watch = new MutationObserver(() => {});
    watch.observe(live, { subtree: true, childList: true, attributes: true, characterData: true });
    for (const dx of [3, 30, 55, 90, -20]) {
      boxes.set(grid(dx)); flushSync();
      for (const m of watch.takeRecords()) touched.add((m.target as Element).closest<HTMLElement>('[data-box]')?.dataset.box ?? 'none');
      expect(live.innerHTML).toBe(view(() => grid(dx)).innerHTML);
    }
    watch.disconnect();
    expect([touched.has('7'), [...touched].filter((i) => Math.abs(Number(i) % 6 - 1) > 2 || i === 'none')]).toEqual([true, []]);
    boxes.set(far.slice(0, 5)); flushSync(); expect(live.innerHTML).toBe(view(() => far.slice(0, 5)).innerHTML);
  });

  it('places chips within bounds without overlap and runs class-aware greedy NMS + per-class confidence filters', () => {
    type Rect = { x: number; y: number; w: number };
    const bounds = { minX: 4, maxX: 196, minY: 2, maxY: 98 }, rect = (box: ChipBox, p: { dx: number; dy: number }): Rect => ({ x: box.x + p.dx, y: box.y + p.dy, w: box.w });
    const chipsOverlap = (a: Rect, b: Rect, h: number) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + h && a.y + h > b.y;
    const scene = (seed: number, n: number, b: ChipBounds): ChipBox[] => {
      const r = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
      return Array.from({ length: n }, () => { const bw = 12 + Math.round(r() * 140), bh = 12 + Math.round(r() * 140); return { x: b.minX + Math.round(r() * (b.maxX - b.minX - bw)), y: b.minY + Math.round(r() * (b.maxY - b.minY - bh)), w: 40 + Math.round(r() * 50), bw, bh }; });
    };
    const [p0] = placeChips([{ x: 180, y: 50, w: 60 }], bounds);
    expect([p0!.side, 180 + p0!.dx + 60 <= 196, placeChips([{ x: 20, y: 4, w: 50 }], bounds)[0]!.inside]).toEqual(['above', true, true]);
    expect(placeChips([{ x: 60, y: 10, w: 40, bw: 30, bh: 40 }, { x: 30, y: 52, w: 60, bw: 20, bh: 20 }], { minX: 4, maxX: 196, minY: 2, maxY: 198 })[1]).toMatchObject({ side: 'below', dy: 20 + BELOW_GAP, leader: BELOW_GAP, hidden: false });
    expect(placeChips([{ x: 20, y: 90, w: 50 }, { x: 22, y: 90, w: 50 }], bounds).map((p) => p!.hidden)).toEqual([false, true]);
    const bCrowded = { minX: 4, maxX: 636, minY: 2, maxY: 478 }, bPhone = { minX: 4, maxX: 354, minY: 2, maxY: 460 };
    let shown = 0, total = 0;
    for (let seed = 1; seed <= 15; seed++) {
      const boxes = scene(seed, 12, bCrowded), ps = placeChips(boxes, bCrowded), rects: Rect[] = [];
      ps.forEach((p, i) => {
        total++; if (p!.hidden) return; shown++;
        const r = rect(boxes[i]!, p!);
        expect(r.x >= bCrowded.minX && r.x + r.w <= bCrowded.maxX && r.y >= bCrowded.minY && r.y + CHIP_H <= bCrowded.maxY).toBe(true);
        for (const q of rects) expect(chipsOverlap(r, q, CHIP_H)).toBe(false);
        rects.push(r);
      });
    }
    const [big, narrow] = placeChips([{ x: 60, y: 60, w: 70, bw: 120, bh: 110 }, { x: 220, y: 200, w: 70, bw: 40, bh: 90 }], bPhone, 14, { small: true });
    expect([shown / total > 0.7, big!.side, narrow!.side !== 'inside']).toEqual([true, 'inside', true]);

    const b = (cls: number, score: number, x1: number, y1: number, x2: number, y2: number): NmsBox => ({ class: cls, score, x1, y1, x2, y2 }), a = b(0, 1, 0, 0, 10, 10);
    const [n1, n2, n3, d2] = [b(0, 0.9, 0, 0, 10, 10), b(0, 0.8, 1, 0, 11, 10), b(0, 0.7, 50, 50, 60, 60), b(1, 0.8, 0, 0, 10, 10)];
    const xs = [b(0, 0.95, 0, 0, 100, 100), b(0, 0.6, 5, 5, 105, 105), b(1, 0.4, 200, 200, 260, 260), b(2, 0.05, 300, 0, 340, 40)];
    expect([
      iou(a, a), iou(a, b(0, 1, 20, 20, 30, 30)), iou(a, b(0, 1, 5, 0, 15, 10)),
      nms([n2, n3, n1, d2], 0.5), nms([n1, d2, n3], 0.5, 2), nms([n1], 0.5, 0),
      filterDetections(xs, { conf: 0.5, iou: 0.7, maxDet: 300 }), filterDetections(xs, { conf: 0.5, iou: 0.9, maxDet: 300 }),
      filterDetections(xs, { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 1: 0.5, 2: 0.05 } }),
      filterDetections(xs, { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 1: 0.5, 2: 0.05 }, confInclusive: false }),
      thresholdForClass(1, 0.25, { 1: 0.5 }), effectiveMinConf(0.25, { 0: 0.6, 2: 0.04 }),
    ]).toEqual([1, 0, expect.closeTo(1 / 3, 10), [n1, d2, n3], [n1, d2], [], [xs[0]], [xs[0], xs[1]], [xs[0], xs[3]], [xs[0]], 0.5, 0.04]);
  });
});

describe('cancelImage', () => {
  const mountImg = (code: () => JSX.Element) => { const m = mount(code); return { img: m.host.querySelector('img')!, unmount: m.unmount }; };

  it('takes src off an image in the page and empties it on one outside', () => {
    const inside = document.body.appendChild(document.createElement('img')), outside = document.createElement('img');
    for (const el of [inside, outside]) { el.src = '/a.png'; cancelImage(el); }
    expect([inside.getAttribute('src'), outside.getAttribute('src')]).toEqual([null, '']);
  });

  it('cancels when the owner goes, whether the node left the page before or not', () => {
    const view = () => <figure><img ref={cancelOnRemove} src="/a.png" alt="" /></figure>, stays = mountImg(view), left = mountImg(view);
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
    const failed = mountImg(view); failed.img.dispatchEvent(new Event('error')); expect(reported).toEqual([false]);

    const gone = mountImg(view); gone.img.dispatchEvent(new Event('load')); gone.img.closest('.view')!.remove(); gone.unmount();
    gone.img.dispatchEvent(new Event('error')); reject(new Error('src changed')); await Promise.resolve(); flushSync();
    expect([gone.img.getAttribute('src'), reported]).toEqual(['', [false]]);

    const src = signal<string | null>('/a.png'), kept = mountImg(() => <DetectionView src={src.get()} width={640} height={480} classes={['a']} onload={(ok) => reported.push(ok)} />);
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
