import { describe, expect, it } from 'vitest';
import { finishedEpochs, trainedFor, weightsEpoch } from './weightsEpoch';

const run = (best: number | null, epochs = 5) => ({ id: 'run_a', epochs, best: best === null ? null : { epoch: best, map50_95: 0.4 } });
const best = { id: 'm_a', run_id: 'run_a' };
const last = { id: 'm_a-last', run_id: 'run_a' };
const hist = (n: number) => Array.from({ length: n }, (_, i) => ({ epoch: i + 1 }));
const tw = (epochs: number, run_id: string | null = 'run_a') => ({ run_id, trained_with: { amp: false, imgsz: 320, epochs } });

describe('weightsEpoch', () => {
  it.each([
    [best, run(1), 5, 'best epoch 1 of 5'],
    [last, run(1), 5, 'last epoch, 5 of 5'],
    [best, run(5), 5, 'best epoch 5 of 5, same weights as last'],
    [last, run(5), 5, 'last epoch, 5 of 5, same weights as best'],
    [last, run(1, 50), 1, 'last finished epoch, 1 of 50, same weights as best'],
    [last, run(1, 50), 2, 'last finished epoch, 2 of 50'],
    [best, run(1, 50), 2, 'best epoch 1 of 50'],
    [last, run(1, 200), 101, 'last finished epoch, 101 of 200'],
    [best, run(1, 200), 101, 'best epoch 1 of 200'],
    [best, null, 5, null],
    [best, { ...run(1), id: 'run_b' }, 5, null],
    [best, run(null), 5, null],
    [last, run(null, 50), null, 'last finished epoch'],
    [best, run(5), null, 'best epoch 5 of 5'],
  ] as const)('formats %o with done=%s -> %s', (m, r, done, want) => {
    expect(weightsEpoch(m, r, done)).toBe(want);
  });
});

describe('finishedEpochs', () => {
  it.each([
    ['stopped', 3, hist(2), 3],
    ['stopped', 3, null, 3],
    ['completed', 101, hist(101), 101],
    ['stopped', 0, [], null],
    ['failed', 2, hist(2), 2],
    ['queued', 3, hist(3), 3],
    ['running', 2, hist(2), 2],
    ['failed', 3, hist(2), null],
    ['queued', 3, hist(2), null],
    ['running', 3, hist(2), null],
    ['failed', 2, null, null],
    ['queued', 0, [], null],
  ] as const)('status=%s epoch=%i -> %s', (status, epoch, epochs, want) => {
    expect(finishedEpochs({ status, epoch }, epochs)).toBe(want);
  });
});

describe('trainedFor', () => {
  it.each([
    [tw(50), run(1, 50), 1, '1 of 50 epochs at 320 px'],
    [tw(50), run(2, 50), 2, '2 of 50 epochs at 320 px'],
    [tw(200), run(1, 200), 101, '101 of 200 epochs at 320 px'],
    [tw(50), run(50, 50), 50, '50 epochs at 320 px'],
    [tw(1), run(1, 1), 1, '1 epoch at 320 px'],
    [tw(50), run(1, 50), null, '50 epochs planned at 320 px'],
    [tw(50), null, null, '50 epochs planned at 320 px'],
    [tw(50, null), null, null, '50 epochs planned at 320 px'],
    [tw(50, 'run_b'), run(1, 50), 1, '50 epochs planned at 320 px'],
    [{ run_id: null, trained_with: null }, null, null, null],
  ] as const)('formats trainedFor -> %s', (m, r, done, want) => {
    expect(trainedFor(m, r, done)).toBe(want);
  });
});
