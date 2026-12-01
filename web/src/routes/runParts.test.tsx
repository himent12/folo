import { describe, expect, it } from 'vitest';
import { startFrom } from './RunCompare';
import { epochsDone, lrParts, mosaicOffText, stepEpoch } from './run/readings';

describe('Run metrics: mosaicOffText, lrParts, stepEpoch, and Compare startFrom', () => {
  it('computes mosaicOffText across live, failed, stopped, partial-epoch, and early-stopped runs', () => {
    const ended = (s: string) => (s === 'stopped' || s === 'failed' ? s : null);
    const say = (s: string, ep: number, live: boolean, n = 1, eps = 3) => mosaicOffText(n, eps, epochsDone(s, ep), live, false, ended(s)).cap;
    const part = (s: string, ep: number) => mosaicOffText(1, 3, epochsDone(s, ep), false, false, ended(s), 2.25);

    expect([say('running', 2, true), say('stopping', 2, true), say('running', 3, true)]).toEqual([
      'Mosaic off after epoch 2', 'Mosaic off after epoch 2', 'Mosaic off · final epoch',
    ]);
    expect([say('failed', 2, false), say('failed', 3, false)]).toEqual(['Failed before mosaic off', 'Failed before mosaic off']);
    expect(part('failed', 3)).toEqual({ cap: 'Mosaic off from epoch 3', full: 'Mosaic off from epoch 3 until the run failed part-way through epoch 3' });
    expect([part('stopped', 2).cap, mosaicOffText(1, 3, 2, false, false, 'stopped', 2).cap]).toEqual(['Mosaic off from epoch 3', 'Stopped before mosaic off']);
    expect([say('completed', 3, false), say('stopped', 1, false), say('stopped', 2, false), say('stopped', 3, false), say('stopped', 3, false, 2, 4)]).toEqual([
      'Last 1 epoch: mosaic off', 'Stopped before mosaic off', 'Stopped before mosaic off', 'Last 1 epoch: mosaic off', 'Mosaic off from epoch 3',
    ]);
    expect(mosaicOffText(2, 4, 3, false, false, 'stopped').full).toBe('Mosaic off from epoch 3 until the run stopped after epoch 3');
    expect(epochsDone('queued', 0)).toBe(0);

    expect([
      mosaicOffText(10, 100, 38, true).cap,
      mosaicOffText(10, 100, 38, false).cap,
      mosaicOffText(10, 100, 93, true).cap,
      mosaicOffText(1, 20, 19, true).cap,
      mosaicOffText(7, 15, 15, false).cap,
      mosaicOffText(1, 20, 20, false).full,
      mosaicOffText(10, 2000, 256, false, true).cap,
      mosaicOffText(10, 100, 95, false, true).cap,
    ]).toEqual([
      'Mosaic off after epoch 90',
      'Mosaic off after epoch 90',
      'Mosaic off · final 10 epochs',
      'Mosaic off · final epoch',
      'Last 7 epochs: mosaic off',
      'Last 1 epoch: mosaic off',
      'Stopped early, before mosaic off',
      'Mosaic off from epoch 91',
    ]);
  });

  it('formats startFrom, lrParts, and stepEpoch', () => {
    const models = [{ id: 'm_shapes_n', name: 'shapes-n' }];
    expect([
      startFrom('m_shapes_n', models),
      startFrom(null, models),
      startFrom('', models),
      startFrom('D:/runs/shapes-n/best.folo', models),
      startFrom('C:\\runs\\x\\last.folo', models),
      startFrom('m_gone', undefined),
    ]).toEqual(['shapes-n', null, null, 'best.folo', 'last.folo', 'm_gone']);

    expect([lrParts(3.42e-4), lrParts(0.01), lrParts(25), lrParts(null), lrParts(0)]).toEqual([
      { value: '3.42', unit: '× 10⁻⁴', exp: '−4' },
      { value: '1.00', unit: '× 10⁻²', exp: '−2' },
      { value: '2.50', unit: '× 10¹', exp: '1' },
      { value: '—' },
      { value: '0' },
    ]);

    expect([
      stepEpoch('running', 23.4, 23),
      stepEpoch('failed', 23.4, 23),
      stepEpoch('stopped', 23.4, 23),
      stepEpoch('completed', 100, 100),
      stepEpoch('failed', 0.2, 0),
    ]).toEqual(['ep 24', 'ep 24 (partial)', 'ep 24 (partial)', 'ep 100', 'ep 1 (partial)']);
  });
});
