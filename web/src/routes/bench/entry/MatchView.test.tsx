// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest';
import { makeBox, stubClientSize, useBenchDom } from '../testHelpers';
import MatchView from './MatchView';

const env = useBenchDom();
const px = (v: string) => parseFloat(v);

function shown(w: number, h: number, view: () => JSX.Element) {
  stubClientSize(w, h);
  env.mount(view);
  return env.target;
}

const chipPositions = (root: HTMLElement) =>
  [...root.querySelectorAll<HTMLElement>('.box')].map((b) => {
    const chip = b.querySelector<HTMLElement>('.chip')!;
    return { x: px(b.style.left) + px(chip.style.left), y: px(b.style.top) + px(chip.style.top) };
  });

describe('MatchView', () => {
  it('stops loading its image when the gallery takes it down (a new sort, a page change; stress s1-datasets-2)', () => {
    env.mount(() => <MatchView src="/api/bench/b/images/0" width={100} height={100} truth={[]} detections={[]} classes={['a']} />);
    const img = env.target.querySelector('img')!;
    expect(img.getAttribute('src')).toBe('/api/bench/b/images/0');
    env.unmount();
    expect(img.hasAttribute('src')).toBe(false);
  });

  it('draws a whole-image box inside a tile the image fills, where its line is not clipped (issue #382)', () => {
    const root = shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[makeBox(0, 0, 0, 640, 480)]} detections={[]} classes={['a']} />);
    const box = root.querySelector<HTMLElement>('.box.missed')!;
    const [l, t, w, h] = [box.style.left, box.style.top, box.style.width, box.style.height].map(px) as [number, number, number, number];
    expect(l).toBeGreaterThanOrEqual(2);
    expect(t).toBeGreaterThanOrEqual(2);
    expect(l + w).toBeLessThanOrEqual(214);
    expect(t + h).toBeLessThanOrEqual(160);
    expect(root.querySelector<HTMLElement>('img')!.style.inset).toBe('2.5px');
  });

  it('keeps a sliver box at the edge whole, and moves nothing for a box off the image, the large view, or a strip', () => {
    const inset = () => env.target.querySelector<HTMLElement>('img')!.style.inset;
    shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[makeBox(0, 638, 100, 640, 200)]} detections={[]} classes={['a']} />);
    const box = env.target.querySelector<HTMLElement>('.box')!;
    expect(px(box.style.width)).toBe(1);
    expect(px(box.style.left) + 3).toBeLessThanOrEqual(216);

    shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[]} detections={[makeBox(0, 656, 100, 690, 200, 0.9)]} classes={['a']} />);
    expect(inset()).toBe('0px');

    shown(640, 480, () => <MatchView src="/x.jpg" width={640} height={480} truth={[makeBox(0, 0, 0, 640, 480)]} detections={[]} classes={['a']} full />);
    expect(inset()).toBe('0px');

    shown(320, 10, () => <MatchView src="/x.jpg" width={4096} height={128} truth={[makeBox(0, 0, 0, 50, 128)]} detections={[]} classes={['a']} />);
    expect(inset()).toBe('0px');
    expect(env.target.querySelector('.box')).not.toBeNull();
  });

  it('never pulls an off-image detection into view when another one moves the image in (review of #385, round 3)', () => {
    const dets = [makeBox(0, 0, 0, 640, 480, 0.9), makeBox(0, -16, 100, -12, 200, 0.9)];
    const root = shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[]} detections={dets} classes={['a']} />);
    expect(root.querySelector<HTMLElement>('img')!.style.inset).not.toBe('0px');
    const [, off] = [...root.querySelectorAll<HTMLElement>('.box')];
    expect(px(off!.style.left)).toBeCloseTo(-16 * 0.3375, 6);
    expect(px(off!.style.width)).toBeCloseTo(4 * 0.3375, 6);
  });

  it('places full-size chips against the boxes as drawn, never one over another', () => {
    const truth = [makeBox(0, 40, 0, 130, 9), makeBox(0, 40, 16, 190, 60)];
    const at = chipPositions(shown(216, 162, () => <MatchView src={null} width={216} height={162} truth={truth} detections={[]} classes={['a']} full />));
    expect(at).toHaveLength(2);
    if (Math.abs(at[0]!.x - at[1]!.x) < 1) expect(Math.abs(at[0]!.y - at[1]!.y)).toBeGreaterThanOrEqual(14);
  });

  it('keeps a sub-pixel box at its corner in the large view, so its chip stays a row from the next (review of #385, round 3)', () => {
    const truth = [makeBox(0, 40, 0, 50, 4), makeBox(0, 40, 43, 50, 43.2)];
    const root = shown(216, 162, () => <MatchView src={null} width={216} height={162} truth={truth} detections={[]} classes={['a']} full />);
    const at = chipPositions(root);
    expect(px(root.querySelectorAll<HTMLElement>('.box')[1]!.style.top)).toBe(43);
    if (Math.abs(at[0]!.x - at[1]!.x) < 1) expect(Math.abs(at[0]!.y - at[1]!.y)).toBeGreaterThanOrEqual(14);
  });
});
