// @vitest-environment happy-dom
// Component tests for ImageGrid (visible-over-overscan priority, async open cancellation) and Inspector (boxes, zoom/pan, stepping, focus).
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from '../../../framework/testing';
import { hub } from '$lib/api/index';
import ImageGrid, { ImagePager } from './ImageGrid';
import Inspector from './Inspector';
import { click, deferred, makePagedApi, pressKey, q, qa, stubClientSize, until, useDatasetDom } from './testHelpers';

describe('ImageGrid visible-over-overscan thumbnail priority', () => {
  const saved = hub.api;
  let gridTop = 0;

  beforeEach(() => {
    vi.useFakeTimers();
    gridTop = 0;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('grid') ? 800 : 0; });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const top = this.classList.contains('grid') ? gridTop : 0;
      return { top, bottom: top, left: 0, right: 0, width: 800, height: 0, x: 0, y: top, toJSON: () => ({}) } as DOMRect;
    });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(460);
  });

  afterEach(() => { hub.api = saved; vi.restoreAllMocks(); vi.useRealTimers(); document.body.innerHTML = ''; });

  const idxOf = (id: string) => Number(id.replace('img_', ''));
  async function mountGrid(pager: ImagePager, onopen: (i: number, id: string) => void = () => {}) {
    const view = render(() => <ImageGrid pager={pager} classes={['car']} density="m" boxes={false} only={null} onopen={onopen} />);
    flushSync(); await vi.advanceTimersByTimeAsync(40); flushSync();
    return view;
  }

  it('requests visible row thumbnails immediately, defers overscan, sets fetchpriority, and avoids deep page-0 reloads', async () => {
    const requested: string[] = [], pageLoads: number[] = [];
    const gate = deferred(); let gateOff = -1;
    hub.api = makePagedApi({
      total: 400,
      onRead: async (q) => { pageLoads.push(q.offset ?? 0); if ((q.offset ?? 0) === gateOff) await gate.promise; },
      onImageUrl: (id) => void requested.push(id),
    });

    const pager = new ImagePager('ds_1', undefined, undefined);
    await pager.at(0); await pager.at(100);
    const { container, unmount } = await mountGrid(pager);
    try {
      requested.length = 0;
      gridTop = -10 * 154; window.dispatchEvent(new Event('scroll'));
      await vi.advanceTimersByTimeAsync(16); flushSync();
      const immediate = [...requested];
      expect(immediate.length).toBeGreaterThan(0);
      expect(immediate.every((id) => idxOf(id) >= 40 && idxOf(id) < 52)).toBe(true);
      await vi.advanceTimersByTimeAsync(20); flushSync();
      expect([requested.length > immediate.length, requested.some((id) => idxOf(id) < 40), requested.some((id) => idxOf(id) >= 52)]).toEqual([true, true, true]);

      requested.length = 0; gateOff = 200;
      gridTop = -55 * 154; window.dispatchEvent(new Event('scroll'));
      await vi.advanceTimersByTimeAsync(64); flushSync();
      expect(requested).toEqual([]);
      gate.resolve(); await vi.advanceTimersByTimeAsync(0); flushSync();
      expect(requested.length).toBeGreaterThan(0);
      expect(requested.every((id) => idxOf(id) >= 220 && idxOf(id) < 232)).toBe(true);
      await vi.advanceTimersByTimeAsync(20); flushSync();
      expect(requested.some((id) => idxOf(id) < 220)).toBe(true);

      // Rapid scroll defers overscan, sets fetchpriority, and reload skips page 0 while deep.
      requested.length = 0; gateOff = -1;
      const allowed = new Set([20, 26, 32].flatMap((r) => Array.from({ length: 12 }, (_, k) => r * 4 + k)));
      for (const row of [20, 26, 32]) { gridTop = -row * 154; window.dispatchEvent(new Event('scroll')); await vi.advanceTimersByTimeAsync(16); flushSync(); }
      expect([requested.length > 0, requested.every((id) => allowed.has(idxOf(id))), requested.some((id) => idxOf(id) >= 140)]).toEqual([true, true, false]);
      await vi.advanceTimersByTimeAsync(0); flushSync();
      expect(container.querySelector<HTMLImageElement>('[data-i="128"] img')?.getAttribute('fetchpriority')).toBe('high');
      await vi.advanceTimersByTimeAsync(20); flushSync();
      await vi.advanceTimersByTimeAsync(0); flushSync();
      expect(container.querySelector<HTMLImageElement>('[data-i="140"] img')?.getAttribute('fetchpriority')).toBe('low');
      pageLoads.length = 0; pager.reload(); flushSync(); await vi.advanceTimersByTimeAsync(0);
      expect(pageLoads).not.toContain(0);
    } finally { unmount(); }
  });

  it('ignores stale async tile open if unmounted or superseded by a newer activation', async () => {
    let gate = deferred();
    hub.api = makePagedApi({ total: 400, onRead: async (q) => { if ((q.offset ?? 0) === 100) await gate.promise; } });
    const opened: Array<[number, string]> = [];
    const p1 = new ImagePager('ds_1', undefined, undefined);
    await p1.at(0);
    gridTop = -24 * 154;
    const v1 = render(() => <ImageGrid pager={p1} classes={['car']} density="m" boxes={false} only={null} onopen={(i, id) => opened.push([i, id])} />);
    flushSync();
    v1.container.querySelector<HTMLElement>('[data-i="100"]')!.click();
    v1.unmount(); gate.resolve(); await vi.advanceTimersByTimeAsync(0); flushSync();
    expect(opened).toEqual([]);

    gate = deferred();
    const p2 = new ImagePager('ds_2', undefined, undefined);
    await p2.at(0);
    const v2 = render(() => <ImageGrid pager={p2} classes={['car']} density="m" boxes={false} only={null} onopen={(i, id) => opened.push([i, id])} />);
    try {
      flushSync();
      v2.container.querySelector<HTMLElement>('[data-i="100"]')!.click();
      v2.container.querySelector<HTMLElement>('[data-i="99"]')!.click();
      gate.resolve(); await vi.advanceTimersByTimeAsync(0); flushSync();
      expect(opened).toEqual([[99, 'img_99']]);
    } finally { v2.unmount(); }
  });
});

describe('Inspector', () => {
  const env = useDatasetDom();

  async function setup(opts: { index?: number; classes?: string[]; onnavigate?: (id: string) => void; withStageImg?: boolean } = {}) {
    if (opts.withStageImg) { stubClientSize(800, 600); env.api.imageUrl = () => Promise.resolve('data:image/png;base64,'); }
    const dataset = await env.api.dataset('ds_fasteners');
    const pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose());
    const img = (await pager.at(opts.index ?? 0))!;
    env.open(Inspector, { pager, classes: opts.classes ?? dataset.classes, imageId: img.id, only: null, onnavigate: opts.onnavigate ?? (() => {}), onclose: () => {}, onmissing: () => {} });
    if (opts.withStageImg) {
      const el = await until(() => q<HTMLImageElement>('.stage img', env.target), 'stage img');
      el.dispatchEvent(new Event('load')); flushSync();
    } else await until(() => q('.viewport', env.target), 'inspector viewport');
    return { dataset, pager, img };
  }

  it('trims large legends, separates hover/selection/touch/Shift+pan, drops prefetches on unmount, and toggles boxes', async () => {
    const ds = await env.api.dataset('ds_fasteners');
    const many = [...ds.classes, ...Array.from({ length: 80 - ds.classes.length }, (_, i) => `extra ${i}`)];
    const { img } = await setup({ classes: many });
    await until(() => q('.legend li', env.target), 'legend');
    const here = new Set(img.boxes.map((b) => b.class));
    expect(qa('.legend li', env.target)).toHaveLength(here.size);
    expect(q('.others', env.target)?.textContent).toBe(`${80 - here.size} other classes, none in this image`);

    const onnavigate = vi.fn();
    const s2 = await setup({ onnavigate });
    const labels = () => qa<HTMLButtonElement>('.labels button', env.target);
    await until(() => labels().length >= 2, 'labels');
    const [a, b] = labels();
    b!.dispatchEvent(new PointerEvent('pointerenter')); flushSync();
    expect([b!.classList.contains('hot'), b!.classList.contains('on'), b!.getAttribute('aria-current')]).toEqual([true, false, null]);
    click(a!); expect([a!.classList.contains('on'), a!.getAttribute('aria-current'), qa('.labels [aria-current]', env.target).length]).toEqual([true, 'true', 1]);
    click(a!); expect(a!.getAttribute('aria-current')).toBeNull();
    b!.dispatchEvent(new PointerEvent('pointerleave')); b!.dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'touch' })); flushSync();
    expect(b!.classList.contains('hot')).toBe(false);

    const canvas = q<HTMLElement>('.viewport', env.target);
    expect([canvas.tabIndex, q('.hint', env.target).classList.contains('touched'), q('.split .split-word', env.target)?.textContent]).toEqual([0, false, ' split']);
    pressKey(canvas, 'ArrowRight', { shiftKey: true });
    await new Promise((r) => setTimeout(r, 20));
    expect(onnavigate).not.toHaveBeenCalled();
    pressKey(canvas, '+'); expect(q('.hint', env.target).classList.contains('touched')).toBe(true);
    pressKey(canvas, 'ArrowRight'); await vi.waitFor(() => expect(onnavigate).toHaveBeenCalled());
    expect(q('dd.path button.copy', env.target)?.getAttribute('aria-label')).toBe(`Copy the path ${s2.img.file}`);

    // Unfinished neighbour prefetches dropped on unmount
    env.resetSubcase();
    const Original = globalThis.Image, made: HTMLImageElement[] = [];
    globalThis.Image = class extends Original { constructor() { super(); made.push(this); } override get complete() { return false; } } as typeof Image;
    env.onCleanup(() => void (globalThis.Image = Original));
    env.api.imageUrl = (_d, id) => Promise.resolve(`/api/datasets/ds_fasteners/images/${id}`);
    const dataset = await env.api.dataset('ds_fasteners');
    const pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose());
    const second = (await pager.at(1))!; await pager.at(2);
    env.open(Inspector, { pager, classes: dataset.classes, imageId: second.id, only: null, onnavigate: () => {}, onclose: () => {}, onmissing: () => {} });
    await until(() => made.filter((im) => im.getAttribute('src')).length >= 2, 'prefetches');
    env.unmount();
    expect(made.filter((im) => im.hasAttribute('src'))).toHaveLength(0);

    // Box selection/hover styling + B toggle + restoring boxes when picking a label
    env.resetSubcase();
    const s3 = await setup({ withStageImg: true });
    const box = (i: number) => q<HTMLElement>(`.stage .box[data-box="${i}"]`, env.target);
    const lbls = qa<HTMLButtonElement>('.labels button', env.target);
    click(lbls[0]!);
    expect(box(0).classList.contains('selected')).toBe(true);
    for (let i = 1; i < s3.img.boxes.length; i++) expect(box(i).classList.contains('recede')).toBe(true);
    lbls[0]!.dispatchEvent(new FocusEvent('blur')); lbls[2]!.dispatchEvent(new PointerEvent('pointerenter')); flushSync();
    expect([
      box(2).classList.contains('active'),
      box(2).classList.contains('selected'),
      box(2).classList.contains('recede'),
      box(0).classList.contains('selected'),
      box(0).classList.contains('dim'),
      box(1).classList.contains('recede'),
    ]).toEqual([true, false, false, true, false, true]);
    click(lbls[0]!); lbls[0]!.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true })); q('.labels', env.target).dispatchEvent(new PointerEvent('pointerleave')); flushSync();
    expect(qa('.stage .box.selected, .stage .box.recede', env.target)).toHaveLength(0);
    const bBtn = () => q<HTMLButtonElement>('.head-zoom button[aria-keyshortcuts="B"]', env.target);
    pressKey(q('.viewport', env.target), 'b');
    expect([bBtn().getAttribute('aria-pressed'), qa('.stage .box', env.target).length, q('.viewport', env.target).getAttribute('aria-label')?.includes('(boxes hidden)')]).toEqual(['false', 0, true]);
    click(bBtn()); expect(qa('.stage .box', env.target).length).toBeGreaterThan(0);
    click(lbls[0]!); click(bBtn()); expect(qa('.stage .box', env.target)).toHaveLength(0);
    click(lbls[0]!); expect([bBtn().getAttribute('aria-pressed'), lbls[0]!.getAttribute('aria-current'), qa('.stage .box', env.target).length > 0]).toEqual(['true', 'true', true]);
  });

  it('handles single-click zoom vs drag/dblclick, rapid J/K stepping, live announcements, and focus restoration', async () => {
    await setup();
    await until(() => q('.stage', env.target), 'stage');
    const vp = q<HTMLElement>('.viewport', env.target);
    const zoomBtn = () => q<HTMLButtonElement>('.head-zoom button.zoom', env.target);
    const ptr = (type: string, pointerId: number, x: number, y: number, pointerType = 'mouse') =>
      vp.dispatchEvent(new PointerEvent(type, { pointerId, button: 0, pointerType, clientX: x, clientY: y, bubbles: true }));
    const mouse = (type: string, detail: number, x = 121, y = 81) => vp.dispatchEvent(new MouseEvent(type, { detail, clientX: x, clientY: y, bubbles: true }));

    expect(zoomBtn().textContent).toBe('Fit');
    ptr('pointerdown', 1, 100, 100); ptr('pointermove', 1, 120, 100); ptr('pointerup', 1, 120, 100); flushSync();
    ptr('pointerdown', 2, 100, 100); ptr('pointerup', 2, 112, 100); flushSync();
    ptr('pointerdown', 3, 100, 100, 'touch'); ptr('pointerup', 3, 100, 100, 'touch'); flushSync();
    expect(zoomBtn().textContent).toBe('Fit');
    ptr('pointerdown', 4, 120, 80); ptr('pointerup', 4, 121, 81); mouse('click', 1); flushSync();
    const zoomedOnce = zoomBtn().textContent;
    expect([vp.classList.contains('zoomed'), zoomedOnce !== 'Fit']).toEqual([true, true]);
    mouse('click', 2); mouse('dblclick', 2); flushSync();
    expect(zoomBtn().textContent).toBe(zoomedOnce);
    mouse('click', 1); mouse('click', 2); mouse('dblclick', 2); flushSync();
    expect([zoomBtn().textContent !== zoomedOnce, zoomBtn().textContent !== 'Fit']).toEqual([true, true]);
    pressKey(vp, '0');
    expect([zoomBtn().textContent, vp.classList.contains('zoomed')]).toEqual(['Fit', false]);

    // Rapid J/K stepping, stale discard, live status, and focus restore
    env.resetSubcase();
    const dataset = await env.api.dataset('ds_fasteners');
    const pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose());
    const img0 = (await pager.at(0))!, img1 = (await pager.at(1))!, img2 = (await pager.at(2))!;
    const resolvers = new Map<number, (v: typeof img0) => void>();
    const atSpy = vi.spyOn(pager, 'at').mockImplementation((i: number) => new Promise((r) => void resolvers.set(i, r)));
    const imageId = signal<string | null>(img0.id);
    const onnavigate = vi.fn((nextId: string) => imageId.set(nextId)), onclose = vi.fn();
    env.mount(() => <Inspector pager={pager} classes={dataset.classes} imageId={imageId.get()} only={null} onnavigate={onnavigate} onclose={onclose} onmissing={() => {}} />);
    await until(() => q('.viewport', env.target), 'inspector');
    const dialog = q<HTMLDialogElement>('dialog', env.target);

    pressKey(dialog, 'j'); pressKey(dialog, 'j');
    resolvers.get(2)!(img2); await Promise.resolve(); flushSync();
    resolvers.get(1)!(img1); await Promise.resolve(); flushSync();
    expect([onnavigate.mock.calls.length, onnavigate.mock.calls.at(-1)?.[0]]).toEqual([1, img2.id]);

    onnavigate.mockClear(); resolvers.clear();
    pressKey(dialog, 'k'); pressKey(dialog, 'j');
    resolvers.get(1)!(img1); await Promise.resolve(); flushSync();
    expect(onnavigate).not.toHaveBeenCalled();

    resolvers.clear(); pressKey(dialog, 'k'); dialog.open = false; dialog.dispatchEvent(new Event('close')); flushSync();
    resolvers.get(1)!(img1); await Promise.resolve(); flushSync();
    expect([onclose.mock.calls.length, onnavigate.mock.calls.length]).toEqual([1, 0]);

    dialog.open = true; resolvers.clear(); pressKey(dialog, 'k'); imageId.set(null); flushSync();
    resolvers.get(1)!(img1); await Promise.resolve(); flushSync();
    expect(onnavigate).not.toHaveBeenCalled();

    atSpy.mockRestore();
    const opener = document.body.appendChild(document.createElement('button'));
    env.onCleanup(() => opener.remove());
    opener.focus();
    const liveId = signal<string | null>(img0.id);
    env.mount(() => <Inspector pager={pager} classes={dataset.classes} imageId={liveId.get()} only={null} onnavigate={(n) => liveId.set(n)} onclose={() => liveId.set(null)} onmissing={() => {}} />);
    await until(() => q('.viewport', env.target), 'live inspector');
    const dlg = q<HTMLDialogElement>('dialog', env.target), status = () => q('[data-inspector-status]', env.target);
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);
    pressKey(dlg, 'b'); expect(status().textContent).toBe('Boxes hidden.');
    pressKey(dlg, 'j');
    await until(() => liveId.peek() === img1.id && status().textContent?.includes('image 2 of'), 'stepped announcement');
    expect(status().textContent).toContain('boxes hidden');
    dlg.open = false; dlg.dispatchEvent(new Event('close')); flushSync();
    expect(document.activeElement).toBe(opener);
  });
});
