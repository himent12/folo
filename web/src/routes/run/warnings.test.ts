// Schedule warning detection, epoch suggestions, plain-language rewrites, and incremental `WarningsLog`.
import { describe, expect, it } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import type { LogLine } from '$lib/api/types';
import { makeLog, SHORT_WARN, WARMUP_WARN } from './testHelpers';
import { minimumEpochs, plain, scheduleTitle, scheduleWarnings, sentences, shortCause, suggestedEpochs, WarningsLog } from './warnings';

describe('warnings', () => {
  it('finds deduplicated schedule warnings at warn level only and formats sentences/plain text', () => {
    expect(scheduleWarnings([makeLog('FOLO 0.1.0'), makeLog(SHORT_WARN, 'warn'), makeLog(WARMUP_WARN, 'warn'), makeLog('epoch 1/5'), makeLog(SHORT_WARN, 'warn')])).toEqual([SHORT_WARN, WARMUP_WARN]);
    expect(scheduleWarnings([makeLog('data loader stalled 140 ms', 'warn'), makeLog(SHORT_WARN, 'info')])).toEqual([]);

    expect(sentences(WARMUP_WARN)).toBe("Warmup takes 75 of the run's 125 optimizer steps, so the learning rate reaches lr0 only in the second half of the run. Lower warmup_epochs (now 3) or train for more epochs.");
    expect(sentences(SHORT_WARN)).toMatch(/^This run takes only 125 optimizer steps \(5 epochs × 25: 800 training images, batch 32\)\. A detector .* pretrained weights\.$/);
    expect(sentences('')).toBe('');

    expect(plain(SHORT_WARN)).toMatch(/^This run takes only 125 optimizer steps \(25 per epoch: 800 training images, batch 32\)\. A detector /);
    for (const w of [SHORT_WARN, WARMUP_WARN]) expect(plain(w)).not.toMatch(/lr0|warmup_epochs/);
  });

  it('computes minimumEpochs and suggestedEpochs according to the 200-step rule and 2x round floor', () => {
    expect(minimumEpochs([SHORT_WARN])).toBe(8);
    expect(minimumEpochs(['this run takes only 90 optimizer steps (3 epochs × 30: 480 training images, batch 16); …'])).toBe(7);
    expect(minimumEpochs(['this run takes only 125 optimizer steps (5 epochs × 25: …); … Train for at least 8 epochs, add images, or start from pretrained weights'])).toBe(8);
    expect(minimumEpochs(["warmup takes 70 of the run's 125 optimizer steps, …; lower warmup_epochs (now 3) or train for more epochs"])).toBeNull();

    expect(suggestedEpochs(['this run takes only 195 optimizer steps (15 epochs × 13: 200 training images, batch 16); …'], 15)).toBe(30);
    expect(suggestedEpochs(['this run takes only 180 optimizer steps (60 epochs × 3: 40 training images, batch 16); …'], 60)).toBe(150);
    expect(suggestedEpochs([SHORT_WARN], 5)).toBe(10);
    expect(suggestedEpochs([WARMUP_WARN], 5)).toBeNull();
  });

  it('formats titles, causes, singular/plural optimizer steps, and learned-run rewrites', () => {
    expect(shortCause([SHORT_WARN, WARMUP_WARN])).toBe('125 optimizer steps');
    expect(shortCause([WARMUP_WARN])).toBe('warmup takes 75 of 125 optimizer steps');
    expect(shortCause([])).toBe('');
    expect(scheduleTitle([SHORT_WARN, WARMUP_WARN])).toBe('Too short to learn:');
    expect(scheduleTitle([WARMUP_WARN])).toBe('Mostly warmup:');

    const zero = 'this run takes only 0 optimizer steps (0 epochs × 0: 0 training images, batch 16); Train for at least 1 epochs';
    const oneP = 'this run takes only 1 optimizer steps (1 epochs × 1: 4 training images, batch 16); Train for at least 200 epochs';
    const oneS = 'this run takes only 1 optimizer step (1 epoch × 1: 4 training images, batch 16); Train for at least 200 epochs';
    const two = 'this run takes only 2 optimizer steps (2 epochs × 1: 4 training images, batch 16); Train for at least 200 epochs';

    expect(scheduleWarnings([makeLog(oneP, 'warn'), makeLog(oneS, 'warn')])).toEqual([oneP, oneS]);
    expect([shortCause([zero]), shortCause([oneP]), shortCause([oneS]), shortCause([two])]).toEqual(['0 optimizer steps', '1 optimizer step', '1 optimizer step', '2 optimizer steps']);
    expect(shortCause(["warmup takes 1 of the run's 1 optimizer steps"])).toBe('warmup takes 1 of 1 optimizer step');
    expect(shortCause(["warmup takes 1 of the run's 2 optimizer steps"])).toBe('warmup takes 1 of 2 optimizer steps');
    expect(plain(oneP)).toMatch(/^This run takes only 1 optimizer step \(1 per epoch: 4 training images, batch 16\)\./);
    expect(plain(oneS)).toMatch(/^This run takes only 1 optimizer step \(1 per epoch: 4 training images, batch 16\)\./);
    expect(minimumEpochs([oneS])).toBe(200);

    expect(scheduleTitle([SHORT_WARN], true)).toBe('More epochs would likely improve this:');
    expect(scheduleTitle([WARMUP_WARN], true)).toBe('Mostly warmup:');
    expect(plain(SHORT_WARN, true)).not.toMatch(/mAP near 0|learn anything/);
    expect(plain(SHORT_WARN, true)).toContain('usually needs a few hundred steps before it stops improving');
  });

  it('WarningsLog matches scheduleWarnings across appends, trims, and replaces while preserving array identity', () => {
    let seed = 9;
    const rnd = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
    const log = new AppendLog<LogLine>();
    const w = new WarningsLog();
    let n = 0;
    const nextLine = (): LogLine => {
      const u = rnd();
      const t = `t${n++}`;
      if (u < 0.01) return makeLog(SHORT_WARN, 'warn', t);
      if (u < 0.02) return makeLog(WARMUP_WARN, 'warn', t);
      if (u < 0.03) return makeLog(SHORT_WARN, 'info', t);
      return makeLog(`line ${n}`, u < 0.1 ? 'warn' : 'info', t);
    };
    let last: string[] | undefined;
    for (let round = 0; round < 400; round++) {
      for (let k = Math.floor(rnd() * 30); k >= 0; k--) log.push(nextLine());
      if (log.length > 300) log.trimFront(log.length - 300);
      if (round % 97 === 96) log.replace(log.items.slice(50));
      const got = w.sync(log);
      expect(got).toEqual(scheduleWarnings(log.items));
      if (last && JSON.stringify(last) === JSON.stringify(got)) expect(got).toBe(last);
      last = got;
    }
  });
});
