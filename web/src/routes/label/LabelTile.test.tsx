// @vitest-environment happy-dom
// LabelTile state chips ("Edited", "Reviewed", live dot) and compositor-only pulse animation rules.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { LabelImage } from '$lib/api/types';
import LabelTile from './LabelTile';
import { makeLabelImage, qa, useLabelDom } from './testHelpers';

const env = useLabelDom();
const img = (o: Partial<LabelImage>) =>
  makeLabelImage({ status: 'labeled', boxes: [{ class: 0, x1: 1, y1: 1, x2: 9, y2: 9 }], source: 'agent', ...o });

describe('LabelTile', () => {
  it.each<[string, Partial<LabelImage>, string[]]>([
    ['the agent labels, unchecked', {}, []],
    ['the agent labels, marked right', { reviewed: true }, ['Reviewed']],
    ['edited by hand (which reviews it)', { source: 'manual', reviewed: true }, ['Edited', 'Reviewed']],
    ['edited, then marked not reviewed', { source: 'manual', reviewed: false }, ['Edited']],
  ])('%s', (_, o, marks) => {
    hub.api = { labelImageUrl: async () => 'data:,' } as unknown as Api;
    env.mount(() => <LabelTile img={img(o)} jobId="lb_1" classes={['bolt']} boxes density="m" />);
    expect(qa('.mark', env.target).map((m) => m.textContent?.trim())).toEqual(marks);
  });

  it('animates the live labeling dot with a compositor-only pseudo-element pulse and removes box-shadow live-pulse', () => {
    hub.api = { labelImageUrl: async () => 'data:,' } as unknown as Api;
    env.mount(() => <LabelTile img={img({ status: 'labeling' })} jobId="lb_1" classes={['bolt']} boxes density="m" />);
    expect(env.target.querySelector('.mark.live .dot')).not.toBeNull();

    const strip = (p: string) => readFileSync(resolve(import.meta.dirname, p), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    const tileCss = strip('LabelTile.tsx');
    expect(tileCss).not.toContain('live-pulse');
    expect(tileCss).toContain('.dot::after');
    expect(tileCss).toContain('@keyframes label-tile-pulse');
    expect(tileCss).toContain('will-change: transform, opacity');
    expect(tileCss).toMatch(/@media \(prefers-reduced-motion: reduce\)[\s\S]*content: none/);
    expect(strip('../../lib/design/base.css')).not.toContain('@keyframes live-pulse');
  });
});
