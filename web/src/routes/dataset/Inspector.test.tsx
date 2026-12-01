// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import Inspector from './Inspector';
import { ImagePager } from './pager';
import { click, pressKey, q, qa, stubClientSize, until, useDatasetDom } from './testHelpers';

describe('Inspector', () => {
  const env = useDatasetDom();

  async function setup(opts: { index?: number; classes?: string[]; onnavigate?: (id: string) => void; withStageImg?: boolean } = {}) {
    if (opts.withStageImg) {
      stubClientSize(800, 600);
      env.api.imageUrl = () => Promise.resolve('data:image/png;base64,');
    }
    const dataset = await env.api.dataset('ds_fasteners');
    const pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose());
    const img = (await pager.at(opts.index ?? 0))!;
    env.open(Inspector, {
      pager,
      classes: opts.classes ?? dataset.classes,
      imageId: img.id,
      only: null,
      onnavigate: opts.onnavigate ?? (() => {}),
      onclose: () => {},
      onmissing: () => {},
    });
    if (opts.withStageImg) {
      const el = await until(() => q<HTMLImageElement>('.stage img', env.target), 'stage img');
      el.dispatchEvent(new Event('load'));
      flushSync();
    } else {
      await until(() => q('.viewport', env.target), 'inspector viewport');
    }
    return { dataset, pager, img };
  }

  it('trims 80-class legends to present classes, fades key hint, and separates hover/selection/touch/Shift+pan', async () => {
    const ds = await env.api.dataset('ds_fasteners');
    const many = [...ds.classes, ...Array.from({ length: 80 - ds.classes.length }, (_, i) => `extra ${i}`)];
    const { img } = await setup({ classes: many });
    await until(() => q('.legend li', env.target), 'legend');
    const here = new Set(img.boxes.map((b) => b.class));
    expect(qa('.legend li', env.target)).toHaveLength(here.size);
    expect(q('.others', env.target)?.textContent).toBe(`${80 - here.size} other classes, none in this image`);

    // Hover vs selection, touch tap ignores hover, Shift+Arrow pans instead of stepping, copyable path, hint fades.
    const onnavigate = vi.fn();
    const s2 = await setup({ onnavigate });
    expect(s2.img.boxes.length).toBeGreaterThan(1);
    const labels = () => qa<HTMLButtonElement>('.labels button', env.target);
    await until(() => labels().length >= 2, 'labels');
    const [a, b] = labels();

    b!.dispatchEvent(new PointerEvent('pointerenter'));
    flushSync();
    expect([b!.classList.contains('hot'), b!.classList.contains('on'), b!.getAttribute('aria-current')]).toEqual([true, false, null]);
    click(a!);
    expect([a!.classList.contains('on'), a!.getAttribute('aria-current'), qa('.labels [aria-current]', env.target).length]).toEqual([true, 'true', 1]);
    click(a!);
    expect(a!.getAttribute('aria-current')).toBeNull();

    b!.dispatchEvent(new PointerEvent('pointerleave'));
    b!.dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'touch' }));
    flushSync();
    expect(b!.classList.contains('hot')).toBe(false);

    const canvas = q<HTMLElement>('.viewport', env.target);
    expect([canvas.tabIndex, q('.hint', env.target).classList.contains('touched'), q('.split .split-word', env.target)?.textContent]).toEqual([0, false, ' split']);
    expect(document.getElementById(canvas.getAttribute('aria-describedby')!)?.textContent).toMatch(/Shift and arrows: pan/);
    pressKey(canvas, 'ArrowRight', { shiftKey: true });
    await new Promise((r) => setTimeout(r, 20));
    expect(onnavigate).not.toHaveBeenCalled();
    pressKey(canvas, '+');
    expect(q('.hint', env.target).classList.contains('touched')).toBe(true);
    pressKey(canvas, 'ArrowRight');
    await vi.waitFor(() => expect(onnavigate).toHaveBeenCalled());
    expect(q('dd.path button.copy', env.target)?.getAttribute('aria-label')).toBe(`Copy the path ${s2.img.file}`);
  });

  it('drops unfinished neighbour prefetches on unmount', async () => {
    const Original = globalThis.Image;
    const made: HTMLImageElement[] = [];
    globalThis.Image = class extends Original {
      constructor() {
        super();
        made.push(this);
      }
      override get complete() {
        return false;
      }
    } as typeof Image;
    env.onCleanup(() => void (globalThis.Image = Original));

    env.api.imageUrl = (_ds, id) => Promise.resolve(`/api/datasets/ds_fasteners/images/${id}`);
    const dataset = await env.api.dataset('ds_fasteners');
    const pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose());
    const second = (await pager.at(1))!;
    await pager.at(2);
    env.open(Inspector, { pager, classes: dataset.classes, imageId: second.id, only: null, onnavigate: () => {}, onclose: () => {}, onmissing: () => {} });
    await until(() => made.filter((im) => im.getAttribute('src')).length >= 2, 'neighbour prefetches');
    env.unmount();
    expect(made.filter((im) => im.hasAttribute('src'))).toHaveLength(0);
  });

  it('draws selected/hovered boxes, toggles boxes with B and toolbar button, and restores them when picking a label', async () => {
    const { img } = await setup({ withStageImg: true });
    expect(img.boxes.length).toBeGreaterThan(2);
    const box = (i: number) => q<HTMLElement>(`.stage .box[data-box="${i}"]`, env.target);
    const labels = qa<HTMLButtonElement>('.labels button', env.target);
    expect(box(0)).not.toBeNull();

    click(labels[0]!);
    expect(box(0).classList.contains('selected')).toBe(true);
    for (let i = 1; i < img.boxes.length; i++) expect(box(i).classList.contains('recede')).toBe(true);

    labels[0]!.dispatchEvent(new FocusEvent('blur'));
    labels[2]!.dispatchEvent(new PointerEvent('pointerenter'));
    flushSync();
    expect([box(2).classList.contains('active'), box(2).classList.contains('selected'), box(2).classList.contains('recede'), box(0).classList.contains('selected'), box(0).classList.contains('dim'), box(1).classList.contains('recede')]).toEqual([true, false, false, true, false, true]);

    click(labels[0]!);
    labels[0]!.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true }));
    q('.labels', env.target).dispatchEvent(new PointerEvent('pointerleave'));
    flushSync();
    expect(qa('.stage .box.selected, .stage .box.recede', env.target)).toHaveLength(0);

    // Box toggle via B key, toolbar button, and re-picking selected label while hidden.
    const btn = () => q<HTMLButtonElement>('.head-zoom button[aria-keyshortcuts="B"]', env.target);
    expect([btn().getAttribute('aria-pressed'), btn().getAttribute('aria-label'), qa('.stage .box', env.target).length > 0]).toEqual(['true', 'Show boxes', true]);
    pressKey(q('.viewport', env.target), 'b');
    expect([btn().getAttribute('aria-pressed'), btn().getAttribute('aria-label'), qa('.stage .box', env.target).length, q('.viewport', env.target).getAttribute('aria-label')?.includes('(boxes hidden)')]).toEqual(['false', 'Show boxes', 0, true]);
    click(btn());
    expect([btn().getAttribute('aria-pressed'), qa('.stage .box', env.target).length > 0]).toEqual(['true', true]);

    click(labels[0]!);
    expect(labels[0]!.getAttribute('aria-current')).toBe('true');
    click(btn());
    expect(qa('.stage .box', env.target)).toHaveLength(0);
    click(labels[0]!);
    expect([btn().getAttribute('aria-pressed'), labels[0]!.getAttribute('aria-current'), qa('.stage .box', env.target).length > 0]).toEqual(['true', 'true', true]);
  });

  it('zooms on a clean single click at Fit without breaking drags, touch taps, or deliberate double-clicks', async () => {
    await setup();
    await until(() => q('.stage', env.target), 'stage');
    const vp = q<HTMLElement>('.viewport', env.target);
    const zoomBtn = () => q<HTMLButtonElement>('.head-zoom button.zoom', env.target);
    const ptr = (type: string, pointerId: number, x: number, y: number, pointerType = 'mouse') =>
      vp.dispatchEvent(new PointerEvent(type, { pointerId, button: 0, pointerType, clientX: x, clientY: y, bubbles: true }));
    const mouse = (type: string, detail: number, x = 121, y = 81) =>
      vp.dispatchEvent(new MouseEvent(type, { detail, clientX: x, clientY: y, bubbles: true }));

    expect(zoomBtn().textContent).toBe('Fit');
    // Drag > 4px, teleport pointerup > 4px, and touch tap all stay at Fit.
    ptr('pointerdown', 1, 100, 100); ptr('pointermove', 1, 120, 100); ptr('pointerup', 1, 120, 100); flushSync();
    expect(zoomBtn().textContent).toBe('Fit');
    ptr('pointerdown', 2, 100, 100); ptr('pointerup', 2, 112, 100); flushSync();
    expect(zoomBtn().textContent).toBe('Fit');
    ptr('pointerdown', 3, 100, 100, 'touch'); ptr('pointerup', 3, 100, 100, 'touch'); flushSync();
    expect(zoomBtn().textContent).toBe('Fit');

    // Clean click zooms in immediately; native dblclick on same sequence does not double-zoom.
    ptr('pointerdown', 4, 120, 80); ptr('pointerup', 4, 121, 81); mouse('click', 1); flushSync();
    const zoomedOnce = zoomBtn().textContent;
    expect([vp.classList.contains('zoomed'), zoomedOnce !== 'Fit']).toEqual([true, true]);
    mouse('click', 2); mouse('dblclick', 2); flushSync();
    expect(zoomBtn().textContent).toBe(zoomedOnce);

    // Subsequent deliberate double-click zooms further; 0 resets to Fit.
    mouse('click', 1); mouse('click', 2); mouse('dblclick', 2); flushSync();
    expect([zoomBtn().textContent !== zoomedOnce, zoomBtn().textContent !== 'Fit']).toEqual([true, true]);
    pressKey(vp, '0');
    expect([zoomBtn().textContent, vp.classList.contains('zoomed')]).toEqual(['Fit', false]);
  });

  it('accumulates rapid J/K steps, discards stale/post-close resolutions, announces steps, and restores focus on close', async () => {
    const dataset = await env.api.dataset('ds_fasteners');
    const pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose());
    const img0 = (await pager.at(0))!;
    const img1 = (await pager.at(1))!;
    const img2 = (await pager.at(2))!;

    const resolvers = new Map<number, (v: typeof img0) => void>();
    const atSpy = vi.spyOn(pager, 'at').mockImplementation((i: number) => new Promise((r) => void resolvers.set(i, r)));

    const imageId = signal<string | null>(img0.id);
    const onnavigate = vi.fn((nextId: string) => imageId.set(nextId));
    const onclose = vi.fn();
    env.mount(() => <Inspector pager={pager} classes={dataset.classes} imageId={imageId.get()} only={null} onnavigate={onnavigate} onclose={onclose} onmissing={() => {}} />);
    await until(() => q('.viewport', env.target), 'inspector');
    const dialog = q<HTMLDialogElement>('dialog', env.target);

    // Rapid J+J accumulates 0->1->2; resolving 2 first ignores stale 1.
    pressKey(dialog, 'j');
    pressKey(dialog, 'j');
    expect([resolvers.has(1), resolvers.has(2)]).toEqual([true, true]);
    resolvers.get(2)!(img2);
    await Promise.resolve();
    flushSync();
    expect([onnavigate.mock.calls.length, onnavigate.mock.calls.at(-1)?.[0]]).toEqual([1, img2.id]);
    resolvers.get(1)!(img1);
    await Promise.resolve();
    flushSync();
    expect(onnavigate).toHaveBeenCalledTimes(1);

    // K then J back to img2 cancels pending img1; native close and imageId->null discard late resolutions.
    onnavigate.mockClear();
    resolvers.clear();
    pressKey(dialog, 'k');
    pressKey(dialog, 'j');
    expect(resolvers.has(1)).toBe(true);
    resolvers.get(1)!(img1);
    await Promise.resolve();
    flushSync();
    expect(onnavigate).not.toHaveBeenCalled();

    resolvers.clear();
    pressKey(dialog, 'k');
    dialog.open = false;
    dialog.dispatchEvent(new Event('close'));
    flushSync();
    expect([onclose.mock.calls.length, imageId.peek()]).toEqual([1, img2.id]);
    resolvers.get(1)!(img1);
    await Promise.resolve();
    flushSync();
    expect(onnavigate).not.toHaveBeenCalled();

    dialog.open = true;
    resolvers.clear();
    pressKey(dialog, 'k');
    imageId.set(null);
    flushSync();
    resolvers.get(1)!(img1);
    await Promise.resolve();
    flushSync();
    expect(onnavigate).not.toHaveBeenCalled();

    // Live region announcements & focus return to opener.
    atSpy.mockRestore();
    const opener = document.body.appendChild(document.createElement('button'));
    env.onCleanup(() => opener.remove());
    opener.focus();
    const liveId = signal<string | null>(img0.id);
    env.mount(() => <Inspector pager={pager} classes={dataset.classes} imageId={liveId.get()} only={null} onnavigate={(n) => liveId.set(n)} onclose={() => liveId.set(null)} onmissing={() => {}} />);
    await until(() => q('.viewport', env.target), 'live inspector');
    const dlg = q<HTMLDialogElement>('dialog', env.target);
    const status = () => q('[data-inspector-status]', env.target);
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);

    pressKey(dlg, 'b');
    expect(status().textContent).toBe('Boxes hidden.');
    pressKey(dlg, 'j');
    await until(() => liveId.peek() === img1.id && status().textContent?.includes('image 2 of'), 'stepped announcement');
    expect(status().textContent).toContain('boxes hidden');

    dlg.open = false;
    dlg.dispatchEvent(new Event('close'));
    flushSync();
    expect(document.activeElement).toBe(opener);
  });
});
