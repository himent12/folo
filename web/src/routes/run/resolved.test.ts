// Trainer config resolution and Config/Compare setting wording (`./resolved`).
import { describe, expect, it } from 'vitest';
import { resolveTrain } from '$lib/api/mock/runs';
import type { ResolvedTrain, TrainConfig } from '$lib/api/types';
import {
  accumulationText,
  batchSetting,
  closeMosaicSetting,
  decaySetting,
  effectiveBatchSetting,
  effectiveCloseMosaic,
  emaSetting,
  lrSetting,
  momentumSetting,
  optimizerSetting,
  resolvedRows,
  settingText,
  warmupSetting,
} from './resolved';

const config = { optimizer: 'auto', lr0: 0.01, batch: 8, epochs: 30, augment: { close_mosaic: 10 } } as TrainConfig;

describe('resolveTrain and Run › Config wording', () => {
  const r = resolveTrain({ ...config, imgsz: 640 } as TrainConfig, 1000, 3, 16);

  it('resolves auto (rule 6 MuSGD), named optimizers, and close_mosaic cap', () => {
    expect(r).toMatchObject({ optimizer: 'musgd', lr0: 0.01, momentum: 0.937, betas: null, warmup_bias_lr: 0.1, batch: 8, accumulate: 8, nbs: 64, optimizer_steps_per_epoch: 16, warmup_iters: 48, lrf: 0.01, cos_lr: false, close_mosaic: 10 });
    expect(r.weight_decay).toBeCloseTo(0.0005, 12);

    const short = { ...config, epochs: 15 } as TrainConfig;
    const rs = resolveTrain(short, 1000, 3, 16);
    expect(rs.close_mosaic).toBe(7);
    expect(effectiveCloseMosaic({ config: short, resolved: rs })).toBe(7);

    expect(resolveTrain({ ...config, optimizer: 'sgd', lr0: 0.02 } as TrainConfig, 1000, 3, 16)).toMatchObject({ optimizer: 'sgd', lr0: 0.02, momentum: 0.937, betas: null });
  });

  it('resolves folo2-* runs with rule-6 scratch lr0 0.012 and v2 cautious base weight decay 0.004', () => {
    const scratch = resolveTrain({ ...config, arch: 'folo2-n' } as TrainConfig, 1000, 3, 16);
    expect(scratch).toMatchObject({ optimizer: 'musgd', lr0: 0.012, musgd: { muon: 0.5, sgd: 0.5, cls_lr: 3 } });
    expect(scratch.weight_decay).toBeCloseTo(0.004, 12);

    const transfer = resolveTrain({ ...config, arch: 'folo2-n', weights: 'm_v2' } as TrainConfig, 1000, 3, 16);
    expect(transfer).toMatchObject({ optimizer: 'musgd', lr0: 0.01, musgd: { muon: 0.2, sgd: 1, cls_lr: 3 } });
    expect(transfer.weight_decay).toBeCloseTo(0.004, 12);

    const adamw = resolveTrain({ ...config, arch: 'folo2-n', optimizer: 'adamw' } as TrainConfig, 1000, 3, 16);
    expect(adamw).toMatchObject({ optimizer: 'adamw', lr0: 0.01 });
    expect(adamw.weight_decay).toBeCloseTo(0.0005, 12);
  });

  it('formats resolved, requested, and unresolved settings cleanly', () => {
    expect(optimizerSetting(config, r)).toEqual({ value: 'MuSGD', note: '(auto)' });
    expect(settingText(lrSetting(config, r))).toBe('0.01');
    expect(settingText(lrSetting({ ...config, lr0: 0.002 } as TrainConfig, r))).toBe('0.01 (requested 0.002)');
    expect(batchSetting(config, r).value).toBe('8');
    expect(settingText(effectiveBatchSetting(r))).toBe('64 (8 × 8)');
    expect(accumulationText(4, 16)).toBe('4 batches per optimizer step · effective batch 64');
    expect(settingText(warmupSetting(r))).toBe('48 optimizer steps (3 epochs)');
    expect(settingText(warmupSetting({ ...r, warmup_iters: 1, optimizer_steps_per_epoch: 1 }))).toBe('1 optimizer step (1 epoch)');
    expect(settingText(warmupSetting({ ...r, warmup_iters: 100 }))).toBe('100 optimizer steps (6.3 epochs)');
    expect(decaySetting(r).value).toBe('Linear to 1%');
    expect(momentumSetting(r)).toEqual(['Momentum', { value: '0.937' }]);
    expect(momentumSetting(resolveTrain({ ...config, optimizer: 'adamw' } as TrainConfig, 1000, 3, 16))).toEqual(['Betas', { value: '0.937 · 0.999' }]);

    const sgd = { ...config, optimizer: 'sgd' } as TrainConfig;
    const rSgd = resolveTrain(sgd, 1000, 3, 16);
    expect(optimizerSetting(sgd, rSgd)).toEqual({ value: 'SGD', note: undefined });
    expect(lrSetting(sgd, rSgd)).toEqual({ value: '0.01' });
    expect(momentumSetting(rSgd)).toEqual(['Momentum', { value: '0.937' }]);

    expect(optimizerSetting(config, null)).toEqual({ value: 'Auto', about: 'MuSGD for every run' });
    expect(lrSetting(config, undefined)).toEqual({ value: '0.01' });
    expect(batchSetting(config, null)).toEqual({ value: '8' });
  });

  it.each([
    [15, 10, null, 7, 'last 7 epochs (requested 10)'],
    [100, 10, null, 10, 'last 10 epochs'],
    [2, 1, null, 1, 'last 1 epoch'],
    [1, 10, null, 0, 'never (requested 10)'],
    [1, 1, null, 0, 'never (requested 1)'],
    [20, 0, null, 0, 'never'],
    [15, 10, { close_mosaic: 6 }, 6, 'last 6 epochs (requested 10)'],
    [15, 10, {}, 7, 'last 7 epochs (requested 10)'],
  ] as const)('close mosaic (%i ep, asked %i)', (epochs, close, res, expectedN, expectedText) => {
    const run = { config: { epochs, augment: { close_mosaic: close } } as TrainConfig, resolved: res as ResolvedTrain | null };
    expect(effectiveCloseMosaic(run)).toBe(expectedN);
    expect(settingText(closeMosaicSetting(run))).toBe(expectedText);
  });

  it('formats EMA window (round-half-to-even) and MuSGD step weights', () => {
    const tune = { ...config, epochs: 100, weights: 'folo-s.folo' } as TrainConfig;
    expect(resolveTrain(tune, 205, 3, 4)).toMatchObject({ ema_tau: 20 });
    expect(resolveTrain(tune, 205, 3, 4).ema_decay).toBeCloseTo(0.99, 12);
    expect(resolveTrain({ ...tune, weights: null }, 205, 3, 4)).toMatchObject({ ema_decay: 0.9999, ema_tau: 2000 });
    expect(resolveTrain(tune, 205, 3, 400)).toMatchObject({ ema_decay: 0.9999, ema_tau: 2000 });

    for (const [decay, expected] of [[r.ema_decay, 'window 10000 steps'], [0.99, 'window 100 steps'], [1 - 1 / 350, 'window 350 steps'], [0, 'window 1 step'], [0.6, 'window 2 steps'], [1 - 1 / 4.5, 'window 4 steps'], [1 - 1 / 3.5, 'window 4 steps']] as const) {
      expect(emaSetting({ ...r, ema_decay: decay })).toEqual({ value: expected });
    }
    const { ema_decay: _, ema_tau: __, ...noEma } = r;
    expect(emaSetting(noEma)).toBeNull();
    expect(emaSetting({ ...r, ema_decay: null as unknown as number })).toBeNull();

    expect(r.musgd).toEqual({ muon: 0.5, sgd: 0.5, cls_lr: 3 });
    expect(resolveTrain(tune, 1000, 3, 16).musgd).toEqual({ muon: 0.2, sgd: 1, cls_lr: 3 });
    expect(resolveTrain({ ...config, optimizer: 'musgd' } as TrainConfig, 1000, 3, 16).musgd).toEqual({ muon: 0.2, sgd: 1, cls_lr: 3 });
    expect(resolveTrain({ ...config, optimizer: 'sgd' } as TrainConfig, 1000, 3, 16).musgd).toBeUndefined();
    const musgdRow = (x: ResolvedTrain) => resolvedRows(x).find(([label]) => label === 'MuSGD steps')?.[1].value;
    expect(musgdRow(r)).toBe('muon 0.5 · sgd 0.5');
    const { musgd: ___, ...noMusgd } = r;
    expect(musgdRow(noMusgd)).toBeUndefined();
  });
});
