// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Run, SystemInfo, TrainConfig } from '$lib/api/types';
import { fromHTML } from '../../../framework/testing';
import Outcome, { type OutcomeProps } from './Outcome';
import { createDomEnv, makeRun, normText, SHORT_WARN, until, WARMUP_WARN } from './testHelpers';

const env = createDomEnv();
afterEach(() => env.teardown());

const OOM = 'the GPU ran out of memory (wgpu backend: Out of Memory)';
const SYSTEM = {
  cpu: { name: 'cpu', threads: 8, util: 0 },
  memory: { used_bytes: 0, total_bytes: 1 },
  gpus: [{ ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 16 * 2 ** 30, util: 0 }],
  features: [],
} as unknown as SystemInfo;

const failed = (error: string, c: Partial<TrainConfig> = {}): Run => makeRun({ error, config: c });
const shortRun = (status: Run['status']): Run =>
  makeRun({ status, error: status === 'failed' ? 'dataset folder is gone' : null, epochs: 5, config: { epochs: 5 }, model_id: 'm_1', best: { epoch: 5, map50_95: 0.012 } });

function show(run: Run, extra: Partial<OutcomeProps> = {}) {
  env.mount(() => <Outcome run={run} elapsed={960} onresume={vi.fn()} warnings={[]} system={null} {...extra} />);
  const inside = (sel: string) => [...env.target.querySelectorAll<HTMLElement>('a, button')].filter((b) => b.closest(sel));
  const buttons = inside('.c-acts');
  return {
    buttons,
    labels: buttons.map(normText),
    acts: () => inside('.c-acts'),
    more: () => inside('.c-detail').map(normText),
  };
}

describe('Outcome', () => {
  it('forecasts OOM fixes with VRAM cost and shows fitting alternatives behind More fixes', async () => {
    const r = show(failed(OOM), { system: SYSTEM });
    expect(normText(r.acts()[0])).toBe('Retry with smaller settings');
    await until(() => !r.acts()[0]?.getAttribute('aria-busy'), 'forecast');
    expect(normText(r.acts()[0])).toMatch(/^Retry with batch 8 · ~13\.6 GiB$/);
    expect(r.acts()[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&batch=8');
    expect(r.more()).toEqual([expect.stringMatching(/^Retry at 640 px, batch 19 · ~\d+\.\d GiB$/), expect.stringMatching(/^Retry with folo-s, batch 16 · ~\d+\.\d GiB$/)]);
  });

  it('handles unforecast OOM fixes, older OOM wording, step-derived failed epoch, and small-batch fallback', () => {
    const r = show(failed(OOM));
    expect(env.target.querySelector('.c-title')?.textContent).toBe('Ran out of GPU memory');
    expect(env.target.querySelector('.c-msg')?.textContent).toContain('Batch 32 at 960 px');
    expect(env.target.querySelector('.c-msg')?.textContent).toContain('did not fit, at epoch 23.');
    expect(r.labels).toEqual(['Retry with batch 16', 'More fixes']);
    expect(r.buttons[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&batch=16');
    expect(r.more()).toEqual(['Retry at 640 px', 'Retry with folo-s']);
    const detail = env.target.querySelector<HTMLElement>('.c-detail')!;
    expect(detail.hidden).toBe(true);
    r.buttons[1]!.click();
    flushSync();
    expect(detail.hidden).toBe(false);
    expect(r.buttons[1]!.getAttribute('aria-expanded')).toBe('true');
    expect(detail.querySelector('a')?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&imgsz=640');
    expect(r.labels).not.toContain('Resume');
    expect(env.target.querySelector('.c-detail code')?.textContent).toBe('wgpu backend: Out of Memory');
    expect(env.target.querySelector('.c-msg')?.textContent).not.toContain('wgpu');

    show({ ...failed(OOM), step: 2900 });
    expect(env.target.querySelector('.c-msg')?.textContent).toContain('did not fit, at epoch 24.');

    const small = show(failed(OOM, { batch: 2 }));
    expect(small.labels).toEqual(['Retry at 640 px', 'More fixes']);
    expect(small.more()).toEqual(['Retry with folo-s', 'Retry with batch 1']);
    expect(small.buttons[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&imgsz=640');

    show(failed('gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use)'));
    expect(env.target.querySelector('.c-title')?.textContent).toBe('Ran out of GPU memory');
    expect(env.target.querySelector('.c-detail code')?.textContent).toContain('tried to allocate 2.25 GiB');
  });

  it('handles non-OOM failures, Resume availability on mock/real servers, and Check dataset visibility', () => {
    const onresume = vi.fn();
    const r = show(failed('dataset folder D:/data/shapes-hard is gone'), { onresume });
    expect(env.target.querySelector('.c-title')?.textContent).toBe('Failed in epoch 23');
    expect(normText(env.target.querySelector('.c-msg'))).toBe('dataset folder D:/data/shapes-hard is gone');
    expect(r.labels).toEqual(['Resume', 'Details']);
    expect(r.more()).toEqual(['New run like this']);
    r.buttons[0]?.click();
    expect(onresume).toHaveBeenCalledOnce();

    const mode = hub.mode;
    try {
      for (const [mock, labels] of [[true, ['Details']], [false, ['Resume', 'Details']], [null, ['Resume', 'Details']]] as const) {
        hub.serverMock = mock;
        hub.features = ['queue_control', 'run_cursors'];
        expect(show(failed('gone')).labels).toEqual(labels);
      }
      hub.serverMock = null;
      hub.mode = 'mock';
      expect(show(failed('gone')).labels).toEqual(['Details']);
    } finally {
      hub.mode = mode;
      hub.serverMock = null;
      hub.features = null;
    }

    const err = 'io error at D:/data/bccd copy/images/train/BloodImage_00307.jpg: The system cannot find the path specified. (os error 3)';
    const dataErr = { ...failed(err), error_code: 'data_error', epoch: 1, step: 25, steps_per_epoch: 13, best: null };
    const d1 = show(dataErr, { elapsed: 30, datasetName: 'bccd-copy' });
    expect(env.target.querySelector('.c-title')?.textContent).toBe('Failed in epoch 2');
    expect(normText(env.target.querySelector('.c-msg'))).toBe('Files of dataset bccd-copy went missing or changed during training.');
    expect(d1.labels).toEqual(['Check dataset', 'Start again', 'Details']);
    expect(d1.buttons[0]!.getAttribute('href')).toBe('#/datasets/ds_shapes_hard');
    expect(env.target.querySelector('.c-detail code')?.textContent).toBe(err);

    const d2 = show(dataErr, { elapsed: 30, datasetName: 'bccd-copy', datasetRemoved: true });
    expect(d2.labels).toEqual(['Start again', 'Details']);
    expect(env.target.querySelector('a[href^="#/datasets/"]')).toBeNull();
  });

  it('merges schedule warnings into completed/stopped/failed callouts, adjusts for learned runs, and handles early stops', () => {
    const r = show(shortRun('completed'), { warnings: [SHORT_WARN, WARMUP_WARN] });
    expect(env.target.querySelectorAll('.callout')).toHaveLength(1);
    expect([...env.target.querySelectorAll('.c-title')].map((t) => t.textContent)).toEqual(['Completed in 16m 00s', 'Too short to learn:']);
    expect(normText(env.target.querySelector('.c-also .c-msg'))).toBe('125 optimizer steps');
    expect(r.labels).toEqual(['Train 10 epochs', 'Why?']);
    expect(r.buttons[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&epochs=10');
    expect(env.target.querySelector('.c-detail')?.textContent ?? '').not.toMatch(/lr0|warmup_epochs/);

    const fifteen = SHORT_WARN.replace('125 optimizer steps (5 epochs × 25', '195 optimizer steps (15 epochs × 13').replace('at least 8 epochs', 'at least 16 epochs');
    const learned = show({ ...shortRun('completed'), epochs: 15, config: makeRun().config && { ...shortRun('completed').config, epochs: 15 }, best: { epoch: 15, map50_95: 0.545 } }, { warnings: [fifteen] });
    expect(env.target.querySelector('.c-also .c-title')?.textContent).toBe('More epochs would likely improve this:');
    expect(learned.labels[0]).toBe('Train 30 epochs');
    expect(env.target.querySelector('.c-detail')?.textContent ?? '').not.toMatch(/mAP near 0|learn anything/);

    for (const [status, labels] of [['stopped', ['Train 10 epochs', 'Resume', 'Open model', 'Try in Playground', 'Why?']], ['failed', ['Resume', 'Details']]] as const) {
      const s = show(shortRun(status), { warnings: [SHORT_WARN] });
      expect(env.target.querySelectorAll('.callout')).toHaveLength(1);
      expect(env.target.querySelector('.c-also .c-title')?.textContent).toBe('Too short to learn:');
      expect(s.labels).toEqual(labels);
    }

    show({ ...shortRun('failed'), error_code: 'data_error', error: 'io error at D:/x.jpg: not found' }, { warnings: [SHORT_WARN] });
    const detail = env.target.querySelector('.c-detail')!;
    expect([...detail.querySelectorAll('.d-head')].map((h) => h.textContent)).toEqual(['Error message', 'Too short to learn']);
    expect(detail.querySelector('.d-head + code.raw')?.textContent).toBe('io error at D:/x.jpg: not found');
    expect(detail.querySelector('.d-head + code.raw + .alts + .d-head + .why')).not.toBeNull();

    for (const map50_95 of [0.073, 0]) {
      show({ ...shortRun('completed'), best: { epoch: 5, map50_95 } });
      expect(env.target.querySelector('.callout')).toBeNull();
    }

    const early = { ...shortRun('completed'), epoch: 4, epochs: 5, best: { epoch: 2, map50_95: 0.01 } };
    show(early, { warnings: [SHORT_WARN] });
    expect(env.target.querySelector('.c-text')?.textContent).toContain('stopped early at epoch 4 of 5: no better score after epoch 2');
    show({ ...early, epoch: 5 }, { warnings: [SHORT_WARN] });
    expect(env.target.querySelector('.c-text')?.textContent).not.toContain('stopped early');

    const liveWarn = show(shortRun('running'), { warnings: [SHORT_WARN, WARMUP_WARN] });
    const note = env.target.querySelector<HTMLElement>('[aria-label="Schedule warning"]')!;
    expect(env.target.querySelectorAll('.callout')).toHaveLength(1);
    expect(note.querySelector('.c-title')?.textContent).toBe('Too short to learn:');
    expect(normText(note.querySelector('.c-msg'))).toBe('125 optimizer steps');
    expect(liveWarn.labels).toEqual(['Train 10 epochs', 'Why?']);
  });

  it.each([
    ['stopped first epoch', { status: 'stopped' as const, error: null, started: '2026-11-07T06:00:03Z', epoch: 0, best: null, model_id: null }, 'Stopped during its first epoch', 'No epoch had finished, so nothing was saved.', ['Start again']],
    ['stopped before start', { status: 'stopped' as const, error: null, started: null, epoch: 0, best: null, model_id: null }, 'Stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
    ['stopped with checkpoint', { status: 'stopped' as const, error: null, epoch: 3, best: null, model_id: 'm_1' }, 'Stopped at epoch 3', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
    ['interrupted server', { status: 'stopped' as const, error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1' }, 'Interrupted: the server stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
    ['interrupted before start', { status: 'stopped' as const, error: null, error_code: 'interrupted', started: null, epoch: 0, best: null, model_id: null }, 'Interrupted: the server stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
    ['interrupted cloud worker', { status: 'stopped' as const, error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1', cloud: { provider: 'remote', phase: 'released' } as Run['cloud'] }, 'Interrupted: the worker stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
  ])('renders stopped/interrupted state (%s)', (_label, over, title, msg, labels) => {
    const r = show(makeRun(over));
    expect(env.target.querySelector('.c-title')?.textContent).toBe(title);
    expect(normText(env.target.querySelector('.c-msg'))).toBe(msg);
    expect(r.labels).toEqual(labels);
  });

  it('renders queued run with or without queue-control title and action', () => {
    const queued = makeRun({ status: 'queued', started: null, finished: null, epoch: 0, step: 0, best: null, error: null, queue_position: 2 });
    const snippet = (html: string) => () => fromHTML(html);

    show(queued, { elapsed: null, waiting: snippet('<span>Starts after shapes-hard-l.</span>'), waitingTitle: '2nd in queue', waitingActions: snippet('<button>Start next</button>') });
    expect(env.target.querySelector('.c-title')?.textContent).toBe('2nd in queue');
    expect([...env.target.querySelectorAll('.c-acts button')].map(normText)).toEqual(['Start next']);

    show(queued, { elapsed: null, waiting: snippet('<span>Starts after shapes-hard-l.</span>') });
    expect(env.target.querySelector('.c-title')?.textContent).toBe('Waiting to start');
    expect([...env.target.querySelectorAll('.c-acts button')]).toHaveLength(0);
  });
});
