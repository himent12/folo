// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from 'vitest';
import type { Epoch } from '$lib/api/types';
import PerClass from './PerClass';
import { createDomEnv, makeEpoch, normText } from './testHelpers';

const env = createDomEnv();
afterEach(() => env.teardown());

const emptyEpoch: Epoch = makeEpoch(1, 0, { val: { map50: 0, map50_95: 0, precision: 0, recall: 0, per_class: [] }, duration_s: 1 });

describe('PerClass', () => {
  it.each([
    ['ended before validation', [], true, 'No per-class results: it ended before its first validation.'],
    ['still training', [], false, 'Per-class metrics appear after the first validation pass.'],
    ['validated empty split', [emptyEpoch], true, 'No per-class results: no class has a box in the validation images.'],
  ])('empty state message (%s)', (_label, epochs, ended, expected) => {
    env.mount(() => <PerClass classes={['circle']} epochs={epochs} version={0} loading={false} ended={ended} />);
    expect(normText(env.target.querySelector('.none'))).toBe(expected);
  });

  it('truncates long class names with tooltip and formats tiny AP values and near-zero bar scales accurately', () => {
    const long = 'platelet_cluster_with_overlapping_red_blood_cells_partially';
    const e1: Epoch = { ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [{ class: 0, map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5 }] } };
    env.mount(() => <PerClass classes={[long]} epochs={[e1]} version={0} loading={false} />);
    const name = env.target.querySelector<HTMLElement>('td.c-name .truncate')!;
    expect(normText(name)).toBe(long);
    expect(name.getAttribute('title')).toBe(long);

    const eTiny: Epoch = { ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [{ class: 0, map50: 0.0009, map50_95: 0.00042, precision: 0.0002, recall: 0.4 }] } };
    env.mount(() => <PerClass classes={['cell']} epochs={[eTiny]} version={0} loading={false} />);
    expect([...env.target.querySelectorAll('td.num')].map(normText)).toEqual(['0.00042', '·', '0.001', '0.00020', '0.400']);

    const eNearZero: Epoch = { ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [{ class: 0, map50: 0.0001, map50_95: 0.00004, precision: 0.0001, recall: 0.01 }] } };
    env.mount(() => <PerClass classes={['circle']} epochs={[eNearZero]} version={0} loading={false} />);
    expect(normText(env.target.querySelector('#per-class .meta'))).toBe('epoch 1 · bars 0–0.000042');
    expect(normText(env.target.querySelector('th.bar-col .sr-only'))).toBe('AP50-95 bar, scaled to 0–0.000042');
  });
});
