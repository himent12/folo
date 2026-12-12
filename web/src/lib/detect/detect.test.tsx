// @vitest-environment happy-dom
// Consolidated detect tests: ClassStrip, DatasetImage, DetectionView, chip placement, and class-aware NMS.
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { PROBE_DELAYS, Reach } from '$lib/api/reach';
import { render as fwRender } from '../../../framework/testing';
import ClassStrip from './ClassStrip';
import DatasetImage from './DatasetImage';
import DetectionView, { type ViewBox } from './DetectionView';
import { BELOW_GAP, CHIP_H, placeChips, type ChipBox, type ChipBounds, type Placement } from './chips';
import { effectiveMinConf, filterDetections, iou, nms, thresholdForClass, type NmsBox } from './nms';

const cleanups: (() => void)[] = [];
afterEach(() => {
  let firstErr: unknown;
  while (cleanups.length) { try { cleanups.pop()!(); } catch (err) { firstErr ??= err; } }
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
  document.body.innerHTML = '';
  if (firstErr !== undefined) throw firstErr;
});

function mount(code: Parameters<typeof fwRender>[0], tag: keyof HTMLElementTagNameMap = 'div') {
  const host = document.createElement(tag);
  document.body.appendChild(host);
  cleanups.push(() => host.remove());
  const view = fwRender(code, host);
  let alive = true;
  const unmount = () => { if (alive) ((alive = false), view.unmount()); };
  cleanups.push(unmount);
  flushSync();
  return { host, container: host, unmount };
}

function stubClientSize(w: number, h: number, onlyView = false) {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) { return !onlyView || this.classList.contains('view') ? w : 0; });
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockImplementation(function (this: HTMLElement) { return !onlyView || this.classList.contains('view') ? h : 0; });
}

async function until<T>(get: () => T | null | undefined | false, what = 'condition'): Promise<T> {
  let v: T | null | undefined | false;
  await vi.waitFor(() => { flushSync(); v = get(); if (!v) throw new Error(`waiting for ${what}`); }, { timeout: 2000, interval: 5 });
  return v as T;
}

describe('ClassStrip', () => {
  it('is one disclosure that opens a name / count / share breakdown, with no native titles', () => {
    const { host } = mount(() => <ClassStrip dataset="Fasteners" counts={[300, 0, 100, 600]} classes={['bolt', 'nut', 'washer', 'screw']} />);
    expect(host.querySelector('button')!.getAttribute('aria-label')).toBe('Class balance for Fasteners');
    const buttons = host.querySelectorAll('button');
    expect(buttons).toHaveLength(1);
    const b = buttons[0]!;
    expect([b.getAttribute('aria-expanded'), host.querySelector('[title]')]).toEqual(['false', null]);
    b.click(); flushSync();
    expect(b.getAttribute('aria-expanded')).toBe('true');
    const pop = document.getElementById(b.getAttribute('aria-controls')!)!;
    expect([...pop.querySelectorAll('[role=listitem]')].map((r) => r.textContent!.replace(/\s+/g, ' ').trim())).toEqual(['screw 600 60%', 'bolt 300 30%', 'washer 100 10%']);
  });
});

describe('DetectionView', () => {
  const BOXES: ViewBox[] = [
    { class: 0, x1: 10, y1: 10, x2: 120, y2: 120, score: 0.91 },
    { class: 1, x1: 180, y1: 40, x2: 300, y2: 180, score: 0.77 },
  ];

  it('keeps split-view labels on their own side and leaves narrow detections selectable', () => {
    stubClientSize(640, 480, true);
    const slice = signal<[number, number, number?, number?]>([0, 30]);
    const selected: number[] = [];
    const { container } = mount(() => (
      <DetectionView src="data:image/png;base64,AA==" width={640} height={480} boxes={BOXES} classes={['cat', 'dog']}
        selected={1} labelSlice={slice.get()} onselect={(i) => selected.push(i)} />
    ));
    const box = container.querySelector<HTMLElement>('[data-box="1"]')!;
    const chip = () => box.querySelector<HTMLElement>('.chip');
    expect(180 + parseFloat(chip()!.style.left) + 64).toBeLessThanOrEqual(192);
    slice.set([30, 35]); flushSync();
    expect(chip()).toBeNull();
    box.click();
    expect(selected).toEqual([1]);
    slice.set([30, 100]); flushSync();
    expect(180 + parseFloat(chip()!.style.left)).toBeGreaterThanOrEqual(192);
    expect(container.querySelector('[data-box="0"] .chip')).toBeNull();
    slice.set([0, 100, 25, 75]); flushSync();
    expect(40 + parseFloat(chip()!.style.top)).toBeGreaterThanOrEqual(120);
    slice.set([0, 100, 50, 100]); flushSync();
    expect(chip()).toBeNull();
  });

  it('sets decoding="async" and delegates hover/click on .layer without flickering across box children', () => {
    stubClientSize(640, 480, true);
    const hovered: Array<number | null> = [], selected: number[] = [];
    const { container } = mount(() => (
      <DetectionView src="data:image/png;base64,AA==" width={640} height={480} boxes={BOXES} classes={['cat', 'dog']} onhover={(i) => hovered.push(i)} onselect={(i) => selected.push(i)} />
    ));
    const img = container.querySelector<HTMLElement>('img')!;
    expect(img.getAttribute('decoding')).toBe('async');
    const box0 = container.querySelector<HTMLElement>('.box[data-box="0"]')!, box1 = container.querySelector<HTMLElement>('.box[data-box="1"]')!, chip0 = box0.querySelector<HTMLElement>('.chip')!;
    const ptr = (el: HTMLElement, type: string, relatedTarget: HTMLElement) => el.dispatchEvent(new PointerEvent(type, { bubbles: true, relatedTarget }));
    ptr(box0, 'pointerover', img); expect(hovered).toEqual([0]);
    ptr(box0, 'pointerout', chip0); ptr(chip0, 'pointerover', box0); expect(hovered).toEqual([0]);
    ptr(box0, 'pointerout', box1); ptr(box1, 'pointerover', box0); expect(hovered).toEqual([0, 1]);
    ptr(box1, 'pointerout', img); expect(hovered).toEqual([0, 1, null]);
    chip0.click(); box1.click(); expect(selected).toEqual([0, 1]);
  });

  it('awaits async img.decode(), cancels stale decodes on src swap/error/unmount, and forwards fetchpriority', async () => {
    stubClientSize(640, 480, true);
    const resolvers: Array<{ res: () => void; rej: (e: Error) => void }> = [];
    vi.spyOn(HTMLImageElement.prototype, 'naturalWidth', 'get').mockReturnValue(640);
    vi.spyOn(HTMLImageElement.prototype, 'decode').mockImplementation(() => new Promise<void>((res, rej) => { resolvers.push({ res, rej }); }));
    const src = signal<string | null>('/img/a.png'), outcomes: boolean[] = [];
    const { container, unmount } = mount(() => <DetectionView src={src.get()} priority="low" width={640} height={480} boxes={BOXES} classes={['cat', 'dog']} onload={(ok) => outcomes.push(ok)} />);
    const img = container.querySelector<HTMLImageElement>('img')!;
    const settle = async (fn: () => void) => { fn(); await Promise.resolve(); flushSync(); };
    expect([img.getAttribute('fetchpriority'), resolvers.length]).toEqual(['low', 0]);

    img.dispatchEvent(new Event('load')); flushSync();
    expect([resolvers.length, img.classList.contains('loaded'), outcomes]).toEqual([1, false, []]);
    await settle(() => resolvers[0]!.res());
    expect([img.classList.contains('loaded'), outcomes]).toEqual([true, [true]]);

    src.set('/img/b.png'); flushSync(); img.dispatchEvent(new Event('load')); src.set('/img/c.png'); flushSync();
    await settle(() => resolvers[1]!.res());
    expect([img.classList.contains('loaded'), outcomes]).toEqual([false, [true]]);

    img.dispatchEvent(new Event('load')); img.dispatchEvent(new Event('error')); flushSync();
    expect(outcomes).toEqual([true, false]);
    await settle(() => resolvers[2]!.res());
    expect([img.classList.contains('loaded'), outcomes]).toEqual([false, [true, false]]);

    src.set('/img/d.png'); flushSync(); img.dispatchEvent(new Event('load'));
    await settle(() => resolvers[3]!.rej(new Error('corrupt')));
    expect(outcomes).toEqual([true, false, false]);

    src.set('/img/e.png'); flushSync(); img.dispatchEvent(new Event('load')); unmount();
    await settle(() => resolvers[4]!.res());
    expect(outcomes).toEqual([true, false, false]);
  });
});

describe('DatasetImage', () => {
  function mountImage(imageUrl: () => Promise<string>, inside: keyof HTMLElementTagNameMap = 'div') {
    stubClientSize(200, 200);
    const prevApi = hub.api;
    cleanups.push(() => { hub.api = prevApi; });
    const api = new MockApi('normal', 0);
    api.imageUrl = vi.fn(imageUrl);
    hub.api = api;
    const { host, unmount } = mount(() => <DatasetImage datasetId="ds" imageId="img" width={100} height={100} classes={['a']} boxes={[{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }]} />, inside);
    return {
      host, url: api.imageUrl as ReturnType<typeof vi.fn>, unmount,
      waitImg: () => until(() => host.querySelector('img'), 'image'),
      waitFail: () => until(() => host.querySelector('.failed'), 'failure'),
      waitBox: () => until(() => host.querySelector('.box'), 'boxes'),
    };
  }
  const spyBack = () => { const back = signal(0); vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get()); return back; };
  const reachOver = (probe: () => Promise<void>) => {
    const reach = new Reach(); reach.reset(probe);
    vi.spyOn(hub, 'suspect').mockImplementation(() => reach.suspect());
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => reach.back);
    return reach;
  };

  it('handles skeleton/load/error, URL failure + manual retry, server recovery auto-retry, and in-flight post-recovery retry', async () => {
    const m1 = mountImage(async () => 'data:,a');
    const img1 = await m1.waitImg();
    expect([m1.host.querySelector('.cover .sk') !== null, m1.host.querySelector('.box'), m1.host.querySelector('.dsimg')?.getAttribute('aria-busy')]).toEqual([true, null, 'true']);
    img1.dispatchEvent(new Event('load')); await m1.waitBox();
    expect([m1.host.querySelector('.cover'), m1.host.querySelector('.dsimg')?.getAttribute('aria-busy')]).toEqual([null, 'false']);
    img1.dispatchEvent(new Event('error')); await m1.waitFail();
    expect([m1.host.querySelector('img'), m1.host.querySelector('.box')]).toEqual([null, null]);
    m1.unmount();

    let fail = true;
    const m2 = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,b'; });
    const failed = await m2.waitFail();
    expect([failed.textContent?.includes('Image unavailable'), m2.host.querySelector('.box')]).toEqual([true, null]);
    fail = false;
    const retryBtn = failed.querySelector<HTMLButtonElement>('button.retry')!;
    expect(retryBtn.textContent).toBe('Retry');
    retryBtn.click();
    const img2 = await m2.waitImg();
    expect([m2.url.mock.calls.length, m2.host.querySelector('.failed')]).toEqual([2, null]);
    img2.dispatchEvent(new Event('load')); await m2.waitBox();
    m2.unmount();

    const back = spyBack(); fail = true;
    const m3 = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,c'; });
    await m3.waitFail(); fail = false; back.set(1);
    const img3 = await m3.waitImg(); expect(m3.url).toHaveBeenCalledTimes(2);
    img3.dispatchEvent(new Event('load')); await m3.waitBox();
    back.set(2); flushSync(); expect(m3.url).toHaveBeenCalledTimes(2);
    m3.unmount();

    const back4 = spyBack();
    const m4 = mountImage(async () => 'data:,d');
    const first = await m4.waitImg();
    back4.set(1); flushSync(); expect(m4.url).toHaveBeenCalledTimes(1);
    first.dispatchEvent(new Event('error'));
    const second = await until(() => { const im = m4.host.querySelector('img'); return im !== first && im; }, 'retry image');
    expect([m4.url.mock.calls.length, m4.host.querySelector('.failed')]).toEqual([2, null]);
    second.dispatchEvent(new Event('error')); await m4.waitFail();
    expect(m4.url).toHaveBeenCalledTimes(2);
  });

  it('probes server on failure, retries once when outage clears or ended early, and stops on broken files', async () => {
    let up = false;
    const probe1 = vi.fn(async () => { if (!up) throw new Error('nothing answered'); });
    const reach1 = reachOver(probe1);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const m1 = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    const first = await m1.waitImg();
    first.dispatchEvent(new Event('error')); await m1.waitFail();
    expect([probe1.mock.calls.length, reach1.offline]).toEqual([1, true]);
    up = true; await vi.advanceTimersByTimeAsync(PROBE_DELAYS[0]!);
    const again = await m1.waitImg();
    expect(again).not.toBe(first);
    expect([m1.url.mock.calls.length, m1.host.querySelector('.failed')]).toEqual([2, null]);
    m1.unmount(); vi.useRealTimers();

    const probe2 = vi.fn(async () => {}), reach2 = reachOver(probe2);
    const m2 = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    (await m2.waitImg()).dispatchEvent(new Event('error'));
    const retryImg = await until(() => m2.url.mock.calls.length === 2 && m2.host.querySelector('img'), 'retry');
    expect([probe2.mock.calls.length, reach2.back, m2.host.querySelector('.failed')]).toEqual([1, 0, null]);
    retryImg.dispatchEvent(new Event('load')); await m2.waitBox();
    m2.unmount();

    const probe3 = vi.fn(async () => {}), reach3 = reachOver(probe3);
    const m3 = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    (await m3.waitImg()).dispatchEvent(new Event('error'));
    const second3 = await until(() => m3.url.mock.calls.length === 2 && m3.host.querySelector('img'), 'retry');
    second3.dispatchEvent(new Event('error')); await m3.waitFail();
    await until(() => probe3.mock.calls.length === 2 && !reach3.offline, 'second check');
    await new Promise((r) => setTimeout(r, 20)); flushSync();
    expect([reach3.back, m3.url.mock.calls.length, m3.host.querySelector('.failed') !== null]).toEqual([0, 2, true]);
  });

  it('refetches on revision change, strips src on retry/unmount, and handles button-hosted retries without nesting buttons', async () => {
    stubClientSize(200, 200);
    const prevApi = hub.api; cleanups.push(() => { hub.api = prevApi; });
    const api = new MockApi('normal', 0);
    api.imageUrl = vi.fn(async () => '/api/datasets/ds/images/0?thumb=256');
    hub.api = api;
    const rev = signal(0);
    const rRev = mount(() => <DatasetImage datasetId="ds" imageId="0" rev={rev.get()} width={100} height={100} classes={['a']} />);
    const src = () => rRev.host.querySelector('img')?.getAttribute('src');
    expect(await until(src, 'img')).toBe('/api/datasets/ds/images/0?thumb=256');
    rev.set(2); await until(() => src()?.endsWith('&rev=2'), 'rev 2');
    expect(api.imageUrl).toHaveBeenCalledTimes(2);
    rRev.unmount();

    const mDetach = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    const first = await mDetach.waitImg();
    first.dispatchEvent(new Event('error')); await mDetach.waitFail();
    expect([first.isConnected, first.hasAttribute('src')]).toEqual([false, false]);
    mDetach.host.querySelector<HTMLButtonElement>('button.retry')!.click();
    const second = await mDetach.waitImg();
    expect(second).not.toBe(first);
    mDetach.unmount(); expect(second.hasAttribute('src')).toBe(false);

    let fail = true;
    const mBtn = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,a'; }, 'button');
    const onclick = vi.fn();
    document.body.addEventListener('click', onclick);
    cleanups.push(() => document.body.removeEventListener('click', onclick));
    mBtn.host.setAttribute('aria-label', 'Use img_0004.jpg');
    const failed = await mBtn.waitFail();
    expect([failed.querySelector('button'), failed.querySelector('[aria-hidden="true"].retry'), mBtn.host.textContent?.includes('Image unavailable'), mBtn.host.textContent?.includes('Retry')]).toEqual([null, null, true, true]);
    mBtn.host.click(); expect(onclick).not.toHaveBeenCalled();
    await until(() => mBtn.url.mock.calls.length === 2 && mBtn.host.querySelector('.failed'), 'attempt 2');
    expect(mBtn.host.getAttribute('aria-label')).toBe('Use img_0004.jpg: image unavailable, activate to retry');
    mBtn.host.querySelector<HTMLElement>('.retry')!.click(); expect(onclick).not.toHaveBeenCalled();
    await until(() => mBtn.url.mock.calls.length === 3 && mBtn.host.querySelector('.failed'), 'attempt 3');
    fail = false; mBtn.host.click();
    await until(() => !mBtn.host.querySelector('.failed'), 'recovery');
    expect(mBtn.host.getAttribute('aria-label')).toBe('Use img_0004.jpg');
  });
});

describe('placeChips & nms', () => {
  type Rect = { x: number; y: number; w: number };
  const bounds = { minX: 4, maxX: 196, minY: 2, maxY: 98 };
  const rect = (box: ChipBox, p: { dx: number; dy: number }): Rect => ({ x: box.x + p.dx, y: box.y + p.dy, w: box.w });
  const contains = (o: ChipBox, own: ChipBox) => o.x <= own.x && o.y <= own.y && o.x + o.bw! >= own.x + own.bw! && o.y + o.bh! >= own.y + own.bh!;
  const chipsOverlap = (a: Rect, b: Rect, h: number) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + h && a.y + h > b.y;
  const coversBox = (r: Rect, o: ChipBox, h = CHIP_H) => r.x < o.x + o.bw! - 2 && r.x + r.w > o.x + 2 && r.y < o.y + o.bh! - 2 && r.y + h > o.y + 2;
  const expectInBounds = (r: Rect, b: ChipBounds, h = CHIP_H) => {
    expect(r.x).toBeGreaterThanOrEqual(b.minX); expect(r.x + r.w).toBeLessThanOrEqual(b.maxX);
    expect(r.y).toBeGreaterThanOrEqual(b.minY); expect(r.y + h).toBeLessThanOrEqual(b.maxY);
  };
  const gap = (box: ChipBox, p: Placement) => Math.max(0, box.y - (box.y + p.dy + CHIP_H), box.y + p.dy - (box.y + (box.bh ?? 0)));
  const scene = (seed: number, n: number, b: ChipBounds): ChipBox[] => {
    const r = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return Array.from({ length: n }, () => { const bw = 12 + Math.round(r() * 140), bh = 12 + Math.round(r() * 140); return { x: b.minX + Math.round(r() * (b.maxX - b.minX - bw)), y: b.minY + Math.round(r() * (b.maxY - b.minY - bh)), w: 40 + Math.round(r() * 50), bw, bh }; });
  };

  it('places, clamps, nudges, hangs below with leader, hides crowded chips, and preserves crowded/small-view invariants', () => {
    const [p0] = placeChips([{ x: 180, y: 50, w: 60 }], bounds);
    expect(p0).toMatchObject({ side: 'above', dy: -CHIP_H - 1, leader: 0 });
    expect(180 + p0!.dx + 60).toBeLessThanOrEqual(196);
    expect(placeChips([{ x: 20, y: 4, w: 50 }], bounds)[0]).toMatchObject({ inside: true, dy: 0 });

    const bot = placeChips([{ x: 20, y: 90, w: 50 }, { x: 22, y: 90, w: 50 }], bounds);
    for (const p of bot) expect(90 + p!.dy + CHIP_H).toBeLessThanOrEqual(98);
    expect(bot.map((p) => p!.hidden)).toEqual([false, true]);

    const tight = placeChips([{ x: 5, y: 20, w: 50 }, { x: 6, y: 20, w: 50 }, { x: 7, y: 20, w: 50 }], { minX: 4, maxX: 60, minY: 2, maxY: 40 });
    expect([tight[0]!.hidden, tight.some((p) => p!.hidden)]).toEqual([false, true]);
    expect(placeChips([{ x: 60, y: 10, w: 40, bw: 30, bh: 40 }, { x: 30, y: 52, w: 60, bw: 20, bh: 20 }], { minX: 4, maxX: 196, minY: 2, maxY: 198 })[1]).toMatchObject({ side: 'below', dy: 20 + BELOW_GAP, leader: BELOW_GAP, hidden: false });

    const tallBoxes = [{ x: 30, y: 20, w: 50, bw: 60, bh: 38 }, { x: 50, y: 60, w: 60, bw: 80, bh: 60 }];
    const tallPs = placeChips(tallBoxes, { minX: 4, maxX: 196, minY: 2, maxY: 198 });
    expect([tallPs[1]!.side, coversBox(rect(tallBoxes[1]!, tallPs[1]!), tallBoxes[0]!)]).toEqual(['inside', false]);

    const slideBoxes = [{ x: 20, y: 20, w: 50, bw: 60, bh: 60 }, { x: 70, y: 70, w: 50, bw: 120, bh: 60 }];
    const slidePs = placeChips(slideBoxes, { minX: 4, maxX: 296, minY: 2, maxY: 198 });
    expect([slidePs[1]!.side, 70 + slidePs[1]!.dx >= 80, coversBox(rect(slideBoxes[1]!, slidePs[1]!), slideBoxes[0]!)]).toEqual(['above', true, false]);

    const nudgePs = placeChips([{ x: 20, y: 50, w: 60, bw: 100, bh: 40 }, { x: 60, y: 50, w: 60, bw: 100, bh: 40 }], { minX: 4, maxX: 296, minY: 2, maxY: 198 });
    expect(nudgePs[1]).toMatchObject({ side: 'above', hidden: false });
    expect(60 + nudgePs[1]!.dx).toBe(18 + 60 + 2);
    expect(placeChips([{ x: 10, y: 10, w: 50, bw: 180, bh: 180 }, { x: 50, y: 80, w: 50, bw: 40, bh: 40 }], { minX: 4, maxX: 196, minY: 2, maxY: 198 })[1]).toMatchObject({ side: 'above', dx: -2 });

    const bNr = { minX: 4, maxX: 796, minY: 2, maxY: 398 };
    expect(placeChips([{ x: 10, y: 0, w: 60, bw: 15, bh: 15, reserve: false }], bNr)[0]!.dy).toBeGreaterThanOrEqual(2);
    expect(790 + placeChips([{ x: 790, y: 100, w: 60, bw: 6, bh: 6, reserve: false }], bNr)[0]!.dx + 60).toBeLessThanOrEqual(796);
    const nrPs = placeChips([{ x: 50, y: 50, w: 60, reserve: false }, { x: 50, y: 50, w: 60 }], bNr);
    expect(nrPs[1]!.dy).toBe(nrPs[0]!.dy);

    // Property checks over 40 crowded desktop & phone scenes + dense 80-box sparse scene.
    const bCrowded = { minX: 4, maxX: 636, minY: 2, maxY: 478 }, bPhone = { minX: 4, maxX: 354, minY: 2, maxY: 460 }, H = 14;
    let shown8 = 0, total8 = 0;
    for (let seed = 1; seed <= 40; seed++) {
      const boxes14 = scene(seed, 14, bCrowded), ps14 = placeChips(boxes14, bCrowded);
      const rects: Rect[] = [];
      ps14.forEach((p, i) => {
        const box = boxes14[i]!, x = box.x + p!.dx;
        expect(gap(box, p!), `seed ${seed}`).toBeLessThanOrEqual(BELOW_GAP);
        expect(Math.min(x + box.w, box.x + box.bw!) - Math.max(x, box.x)).toBeGreaterThan(0);
        expect(p!.leader).toBe(p!.side === 'below' ? BELOW_GAP : 0);
        if (!p!.hidden) { const r = rect(box, p!); expectInBounds(r, bCrowded); for (const q of rects) expect(chipsOverlap(r, q, CHIP_H)).toBe(false); rects.push(r); }
      });
      const boxes6 = scene(seed, 6, bCrowded), ps6 = placeChips(boxes6, bCrowded);
      ps6.forEach((p, i) => {
        if (p!.hidden) return;
        const own = boxes6[i]!;
        if (!boxes6.some((o, j) => j !== i && !contains(o, own) && coversBox(rect(own, p!), o))) return;
        const solo = placeChips(boxes6.map((o, j) => (j === i ? o : { ...o, reserve: false })), bCrowded)[i]!, soloR = rect(own, solo);
        if (boxes6.some((o, j) => j !== i && !contains(o, own) && coversBox(soloR, o))) return;
        expect(ps6.some((q, j) => j < i && !q!.hidden && chipsOverlap(soloR, rect(boxes6[j]!, q!), CHIP_H))).toBe(true);
      });
      const ps8 = placeChips(scene(seed, 8, bCrowded), bCrowded);
      total8 += ps8.length; shown8 += ps8.filter((p) => !p!.hidden).length;

      const phoneBoxes = scene(seed, 10, bPhone);
      const phoneShown = placeChips(phoneBoxes, bPhone, H, { small: true }).flatMap((p, i) => (p!.hidden ? [] : [{ i, r: rect(phoneBoxes[i]!, p!) }]));
      for (const { i, r } of phoneShown) {
        expect(r.x).toBeGreaterThanOrEqual(bPhone.minX); expect(r.x + r.w).toBeLessThanOrEqual(bPhone.maxX);
        phoneBoxes.forEach((o, j) => { if (j !== i && !contains(o, phoneBoxes[i]!)) expect(coversBox(r, o, H)).toBe(false); });
        for (const q of phoneShown) if (q.i !== i) expect(chipsOverlap(r, q.r, H)).toBe(false);
      }
    }
    expect(shown8 / total8).toBeGreaterThan(0.8);

    const [big, narrow] = placeChips([{ x: 60, y: 60, w: 70, bw: 120, bh: 110 }, { x: 220, y: 200, w: 70, bw: 40, bh: 90 }], bPhone, H, { small: true });
    expect([big!.side, narrow!.side !== 'inside']).toEqual(['inside', true]);
    const r26: ChipBox[] = [{ x: 57, y: 215, w: 66, bw: 114, bh: 115 }, { x: 71, y: 352, w: 66, bw: 83, bh: 80 }, { x: 29, y: 281, w: 79, bw: 54, bh: 61 }];
    placeChips(r26, bPhone, H, { small: true }).forEach((p, i) => {
      if (!p!.hidden) r26.forEach((o, j) => { if (j !== i && !contains(o, r26[i]!)) expect(coversBox(rect(r26[i]!, p!), o, H)).toBe(false); });
    });

    const bigBounds = { minX: 4, maxX: 956, minY: 2, maxY: 638 };
    const dense = scene(77, 80, bigBounds).map((box, i) => (i % 7 === 0 ? null : i % 11 === 0 ? { x: box.x, y: box.y, w: box.w } : box));
    const densePs = placeChips(dense, bigBounds);
    expect(densePs).toHaveLength(dense.length);
    const denseShown: Rect[] = [];
    dense.forEach((box, i) => {
      const p = densePs[i];
      if (!box) return void expect(p).toBeNull();
      expect(p).not.toBeNull();
      const r = rect(box, p!); expectInBounds(r, bigBounds);
      if (!p!.hidden) { for (const q of denseShown) expect(chipsOverlap(r, q, CHIP_H)).toBe(false); denseShown.push(r); }
    });
    expect(denseShown.length).toBeGreaterThan(20);
  });

  it('computes IoU, class-aware greedy NMS, maxDet cap, and per-class confidence filtering', () => {
    const b = (cls: number, score: number, x1: number, y1: number, x2: number, y2: number): NmsBox => ({ class: cls, score, x1, y1, x2, y2 });
    const a = b(0, 1, 0, 0, 10, 10);
    expect([iou(a, a), iou(a, b(0, 1, 20, 20, 30, 30)), iou(a, b(0, 1, 10, 0, 20, 10)), iou(b(0, 1, 0, 0, 0, 0), b(0, 1, 0, 0, 0, 0))]).toEqual([1, 0, 0, 0]);
    expect(iou(a, b(0, 1, 5, 0, 15, 10))).toBeCloseTo(1 / 3, 10);

    const [n1, n2, n3] = [b(0, 0.9, 0, 0, 10, 10), b(0, 0.8, 1, 0, 11, 10), b(0, 0.7, 50, 50, 60, 60)];
    expect(nms([n2, n3, n1], 0.5)).toEqual([n1, n3]);
    const [d1, d2] = [b(0, 0.9, 0, 0, 10, 10), b(1, 0.8, 0, 0, 10, 10)];
    expect(nms([d1, d2], 0.5)).toEqual([d1, d2]);
    const [e1, e2] = [b(0, 0.9, 0, 0, 10, 10), b(0, 0.8, 5, 0, 15, 10)];
    expect([nms([e1, e2], 1 / 3).length, nms([e1, e2], 0.3)]).toEqual([2, [e1]]);
    const [c1, c2, c3] = [b(0, 0.9, 0, 0, 10, 10), b(0, 0.8, 4, 0, 14, 10), b(0, 0.7, 8, 0, 18, 10)];
    expect(nms([c1, c2, c3], 0.3)).toEqual([c1, c3]);

    const ties = [b(0, 0.5, 0, 0, 1, 1), b(1, 0.5, 0, 0, 1, 1), b(2, 0.9, 0, 0, 1, 1)], copy = [...ties];
    expect([nms(ties, 0.5), nms(ties, 0.5, 2), nms(ties, 0.5, 0), ties]).toEqual([[ties[2], ties[0], ties[1]], [ties[2], ties[0]], [], copy]);

    const xs = [b(0, 0.95, 0, 0, 100, 100), b(0, 0.6, 5, 5, 105, 105), b(1, 0.4, 200, 200, 260, 260), b(2, 0.05, 300, 0, 340, 40)];
    expect(filterDetections(xs, { conf: 0.5, iou: 0.7, maxDet: 300 })).toEqual([xs[0]]);
    expect(filterDetections(xs, { conf: 0.01, iou: 0.7, maxDet: 300 })).toEqual([xs[0], xs[2], xs[3]]);
    expect(filterDetections(xs, { conf: 0.5, iou: 0.9, maxDet: 300 })).toEqual([xs[0], xs[1]]);
    expect(filterDetections(xs, { conf: 0, iou: 0.7, maxDet: 1 })).toEqual([xs[0]]);
    expect([thresholdForClass(1, 0.25, { 1: 0.5 }), thresholdForClass(0, 0.25, { 1: 0.5 }), effectiveMinConf(0.25, { 0: 0.6, 2: 0.04 }), effectiveMinConf(0.25, { 0: 0.6 })]).toEqual([0.5, 0.25, 0.04, 0.25]);
    expect(filterDetections(xs, { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 1: 0.5, 2: 0.05 } })).toEqual([xs[0], xs[3]]);
    expect(filterDetections(xs, { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 1: 0.5, 2: 0.05 }, confInclusive: false })).toEqual([xs[0]]);
  });
});
