// @vitest-environment happy-dom
// Run panels & dialogs: ConfigPanel, PerClass, Outcome callouts, DeleteRun confirmation, and queueState seed hygiene.
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import { resolveTrain } from '$lib/api/mock/runs';
import { Resource } from '$lib/api/resource';
import type { Epoch, Model, ResolvedTrain, Run, SystemInfo, TrainConfig } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import { fromHTML } from '../../../framework/testing';
import { Outcome, type OutcomeProps } from './Callout';
import ConfigPanel, { PerClass, type ConfigPanelProps } from './ConfigPanel';
import { queueState } from './queueState';
import { DeleteRun, deleteWords } from './StopRun';
import {
  findControl, makeConfig, makeEpoch, makeRun, mountRunView, qa, resetSubcase, setupHub,
  SHORT_WARN, stubClipboard, teardownRoute, textOf, until, WARMUP_WARN,
} from './testHelpers';

afterEach(teardownRoute);

describe('ConfigPanel & PerClass', () => {
  const config = makeConfig();
  const mountCfg = (props: Partial<ConfigPanelProps> = {}) => mountRunView(() => <ConfigPanel config={config} {...props} />).target;
  const cfgRows = (resolved: ResolvedTrain | null, cfg: TrainConfig = config) => {
    const t = mountCfg({ config: cfg, resolved, compact: true });
    return { t, rows: Object.fromEntries(qa('dt', t).map((dt) => [dt.firstChild?.textContent?.trim(), dt.nextElementSibling as HTMLElement])) };
  };

  it('formats seeds, omits oversized seeds from Copy JSON, renders resolved/unresolved settings, and shows CLI + phone fold', async () => {
    expect(cfgRows(null, { ...config, seed: 4294967296 }).rows['Seed']?.textContent).toBe('4294967296');
    expect(cfgRows(null, { ...config, seed: 2 ** 53 }).rows['Seed']?.textContent).toBe('Over 9,007,199,254,740,991');

    const { t: tSeed } = cfgRows(null, { ...config, seed: 18446744073709551615 });
    const write = stubClipboard();
    const show = vi.spyOn(toast, 'success');
    findControl(tSeed, 'Copy JSON').click();
    await vi.waitFor(() => expect(show).toHaveBeenCalled());
    const copied = JSON.parse(write.mock.calls[0]![0]!) as Record<string, unknown>;
    expect('seed' in copied).toBe(false);
    expect(copied.epochs).toBe(100);
    expect(show.mock.calls[0]![1]).toContain('Its seed is left out: it is over 9,007,199,254,740,991, more than Studio can copy exactly.');

    resetSubcase();
    const full = resolveTrain(config, 1920, 8, 120);
    const r = cfgRows(full).rows;
    expect(r['Optimizer']?.textContent).toBe('MuSGD (auto)');
    expect(r['Initial LR']?.textContent).toBe('0.01');
    expect(r['Batch']?.textContent).toBe('16');
    expect(r['Effective batch']?.textContent).toBe('64 (4 × 16)');
    expect(r['Warmup']?.textContent).toBe('360 optimizer steps (3 epochs)');
    expect(r['LR decay']?.textContent).toBe('Linear to 1%');
    expect(r['Momentum']?.textContent).toBe('0.937');
    expect(r['Weight decay']?.textContent).toBe('0.0005');
    expect(r['EMA']?.textContent).toBe('window 10000 steps');

    const { ema_decay: _, ema_tau: __, ...older } = full;
    expect(cfgRows(older).rows['EMA']).toBeUndefined();
    expect(cfgRows(null).rows['EMA']).toBeUndefined();

    const sans = cfgRows(null, { ...config, weights: 'D:/runs/shapes/best.folo' }).rows;
    expect([sans['Model']?.textContent, sans['Device']?.textContent]).toEqual(['folo-s', 'gpu:0']);
    expect(['Model', 'Device', 'Dataset'].map((k) => !!sans[k]?.querySelector('.mono'))).toEqual([false, false, false]);

    const unres = cfgRows(null).rows;
    expect(unres['Optimizer']?.textContent).toBe('Auto');
    expect(unres['Optimizer']?.previousElementSibling?.querySelector('.sub')).not.toBeNull();
    expect([unres['Initial LR']?.textContent, unres['Batch']?.textContent, unres['Warmup']]).toEqual(['0.01', '16', undefined]);

    const short = { ...config, epochs: 15, amp: true, head: 'o2o' as const };
    const rShort = cfgRows(resolveTrain(short, 1920, 8, 120), short).rows;
    expect(rShort['Close mosaic']?.textContent).toBe('last 7 epochs (requested 10)');
    expect(rShort['Close mosaic']?.querySelector('.ui-note')?.textContent).toBe('(requested 10)');
    expect(rShort['Precision']?.textContent).toBe('Mixed precision (f16)');
    expect(rShort['Head']?.textContent).toBe('End-to-end (no NMS)');
    const d = cfgRows(null).rows;
    expect([d['Close mosaic']?.textContent, d['Precision']?.textContent, d['Head']?.textContent]).toEqual(['last 10 epochs', 'f32', 'NMS (one-to-many)']);

    resetSubcase();
    const line = "folo train --data D:/data/fasteners --model folo-s --name 'Bob''s run'";
    for (const layout of [{}, { compact: true }, { essential: true }]) {
      const t = mountCfg({ cli: line, ...layout });
      expect(t.querySelector('.cli pre.line')?.textContent).toBe(line);
      expect(t.querySelector('.cli pre.line')?.getAttribute('aria-label')).toBe('PowerShell command');
    }
    const writeCli = stubClipboard();
    const tCli = mountCfg({ cli: line, runId: 'run_7d1e' });
    findControl(tCli.querySelector('.cli')!, 'Copy command').click();
    await Promise.resolve();
    expect(writeCli).toHaveBeenCalledWith(line);

    const header = tCli.querySelector('#config header')!;
    expect(header.querySelector('.run-id')?.textContent).toBe('run_7d1e');
    const buttons = qa<HTMLButtonElement>('button', header);
    expect(buttons).toHaveLength(2);
    const svgs = buttons.map((b) => b.querySelector('svg')?.innerHTML ?? '');
    expect(svgs[0]).toBeTruthy(); expect(svgs[1]).toBeTruthy(); expect(svgs[0]).not.toBe(svgs[1]);
    expect(tCli.querySelector('.cli .shell')?.textContent).toBe("In PowerShell (for the server's machine):");

    const ok = vi.spyOn(toast, 'success');
    findControl(header, 'Copy command').click();
    await vi.waitFor(() => expect(ok).toHaveBeenCalledWith('PowerShell command copied', "The run's folo train command, for the server's machine."));
    expect(writeCli).toHaveBeenCalledWith(line);

    const tNoCli = mountCfg({ cli: null, runId: 'run_7d1e' });
    expect(tNoCli.querySelector('.cli')).toBeNull();
    expect(qa('#config header button', tNoCli).map((b) => b.getAttribute('aria-label') ?? b.textContent?.trim())).toEqual(['Copy JSON']);

    const tPhone = mountCfg({ essential: true, resolved: null });
    const lists = qa('dl', tPhone).map((dl) => ({
      fold: dl.closest('details')?.querySelector('summary')?.textContent ?? null,
      group: dl.querySelector('.group')?.textContent ?? null,
      keys: qa('dt', dl).map((dt) => dt.firstChild?.textContent?.trim()),
    }));
    expect(lists[0]).toEqual({ fold: null, group: null, keys: ['Dataset', 'Model', 'Epochs', 'Batch', 'Image size', 'Device'] });
    expect(lists.slice(1).map((l) => l.fold)).toEqual(['More training settings', 'Augmentation']);
    expect(tPhone.querySelectorAll('details[open]')).toHaveLength(0);
  });

  it('renders PerClass empty states, truncates long names, and formats tiny AP values and near-zero bar scales', () => {
    const emptyEpoch: Epoch = makeEpoch(1, 0, { val: { map50: 0, map50_95: 0, precision: 0, recall: 0, per_class: [] }, duration_s: 1 });
    for (const [epochs, ended, expected] of [
      [[], true, 'No per-class results: it ended before its first validation.'],
      [[], false, 'Per-class metrics appear after the first validation pass.'],
      [[emptyEpoch], true, 'No per-class results: no class has a box in the validation images.'],
    ] as const) {
      const { target } = mountRunView(() => <PerClass classes={['circle']} epochs={[...epochs]} version={0} loading={false} ended={ended} />);
      expect(textOf(target.querySelector('.none'))).toBe(expected);
    }

    const long = 'platelet_cluster_with_overlapping_red_blood_cells_partially';
    const e1: Epoch = { ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [{ class: 0, map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5 }] } };
    let { target } = mountRunView(() => <PerClass classes={[long]} epochs={[e1]} version={0} loading={false} />);
    const name = target.querySelector<HTMLElement>('td.c-name .truncate')!;
    expect([textOf(name), name.getAttribute('title')]).toEqual([long, long]);

    const eTiny: Epoch = { ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [{ class: 0, map50: 0.0009, map50_95: 0.00042, precision: 0.0002, recall: 0.4 }] } };
    ({ target } = mountRunView(() => <PerClass classes={['cell']} epochs={[eTiny]} version={0} loading={false} />));
    expect(qa('td.num', target).map(textOf)).toEqual(['0.00042', '·', '0.001', '0.00020', '0.400']);

    const eNearZero: Epoch = { ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [{ class: 0, map50: 0.0001, map50_95: 0.00004, precision: 0.0001, recall: 0.01 }] } };
    ({ target } = mountRunView(() => <PerClass classes={['circle']} epochs={[eNearZero]} version={0} loading={false} />));
    expect(textOf(target.querySelector('#per-class .meta'))).toBe('epoch 1 · bars 0–0.000042');
    expect(textOf(target.querySelector('th.bar-col .sr-only'))).toBe('AP50-95 bar, scaled to 0–0.000042');
  });
});

describe('Outcome callouts', () => {
  const OOM = 'the GPU ran out of memory (wgpu backend: Out of Memory)';
  const SYSTEM = { cpu: { name: 'cpu', threads: 8, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [{ ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 16 * 2 ** 30, util: 0 }], features: [] } as unknown as SystemInfo;
  const failed = (error: string, c: Partial<TrainConfig> = {}): Run => makeRun({ error, config: c });
  const shortRun = (status: Run['status']): Run => makeRun({ status, error: status === 'failed' ? 'dataset folder is gone' : null, epochs: 5, config: { epochs: 5 }, model_id: 'm_1', best: { epoch: 5, map50_95: 0.012 } });

  function show(run: Run, extra: Partial<OutcomeProps> = {}) {
    const { target } = mountRunView(() => <Outcome run={run} elapsed={960} onresume={vi.fn()} warnings={[]} system={null} {...extra} />);
    const inside = (sel: string) => qa<HTMLElement>('a, button', target).filter((b) => b.closest(sel));
    const buttons = inside('.c-acts');
    return { target, buttons, labels: buttons.map(textOf), acts: () => inside('.c-acts'), more: () => inside('.c-detail').map(textOf) };
  }

  it('forecasts OOM fixes, falls back when unforecast, and handles non-OOM failures + Resume/Check dataset visibility', async () => {
    const rF = show(failed(OOM), { system: SYSTEM });
    expect(textOf(rF.acts()[0])).toBe('Review with smaller settings');
    await until(() => !rF.acts()[0]?.getAttribute('aria-busy'), 'forecast');
    expect(textOf(rF.acts()[0])).toMatch(/^Review with batch 8 · ~13\.6 GiB$/);
    expect(rF.acts()[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&batch=8');
    expect(rF.more()).toEqual([expect.stringMatching(/^Review at 640 px, batch 19 · ~\d+\.\d GiB$/), expect.stringMatching(/^Review with folo-s, batch 16 · ~\d+\.\d GiB$/)]);

    resetSubcase();
    const r = show(failed(OOM));
    expect(r.target.querySelector('.c-title')?.textContent).toBe('Ran out of GPU memory');
    expect(r.target.querySelector('.c-msg')?.textContent).toContain('Batch 32 at 960 px');
    expect(r.target.querySelector('.c-msg')?.textContent).toContain('did not fit, at epoch 23.');
    expect(r.labels).toEqual(['Review with batch 16', 'More fixes']);
    expect(r.buttons[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&batch=16');
    expect(r.more()).toEqual(['Review at 640 px', 'Review with folo-s']);
    const detail = r.target.querySelector<HTMLElement>('.c-detail')!;
    expect(detail.hidden).toBe(true);
    r.buttons[1]!.click(); flushSync();
    expect([detail.hidden, r.buttons[1]!.getAttribute('aria-expanded'), detail.querySelector('a')?.getAttribute('href')]).toEqual([false, 'true', '#/runs/new?from=run_a2f0&imgsz=640']);
    expect(r.labels).not.toContain('Resume');
    expect(r.target.querySelector('.c-detail code')?.textContent).toBe('wgpu backend: Out of Memory');
    expect(r.target.querySelector('.c-msg')?.textContent).not.toContain('wgpu');

    expect(show({ ...failed(OOM), step: 2900 }).target.querySelector('.c-msg')?.textContent).toContain('did not fit, at epoch 24.');
    const small = show(failed(OOM, { batch: 2 }));
    expect([small.labels, small.more(), small.buttons[0]?.getAttribute('href')]).toEqual([['Review at 640 px', 'More fixes'], ['Review with folo-s', 'Review with batch 1'], '#/runs/new?from=run_a2f0&imgsz=640']);
    const oldOom = show(failed('gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use)'));
    expect(oldOom.target.querySelector('.c-title')?.textContent).toBe('Ran out of GPU memory');
    expect(oldOom.target.querySelector('.c-detail code')?.textContent).toContain('tried to allocate 2.25 GiB');

    const onresume = vi.fn();
    const rNon = show(failed('dataset folder D:/data/shapes-hard is gone'), { onresume });
    expect([rNon.target.querySelector('.c-title')?.textContent, textOf(rNon.target.querySelector('.c-msg')), rNon.labels, rNon.more()]).toEqual([
      'Failed in epoch 23', 'dataset folder D:/data/shapes-hard is gone', ['Resume', 'Details'], ['New run like this'],
    ]);
    rNon.buttons[0]?.click();
    expect(onresume).toHaveBeenCalledOnce();

    for (const [mock, labels] of [[true, ['Details']], [false, ['Resume', 'Details']], [null, ['Resume', 'Details']]] as const) {
      hub.serverMock = mock; hub.features = ['queue_control', 'run_cursors'];
      expect(show(failed('gone')).labels).toEqual(labels);
    }
    hub.serverMock = null; hub.mode = 'mock';
    expect(show(failed('gone')).labels).toEqual(['Details']);
    teardownRoute();

    const err = 'io error at D:/data/bccd copy/images/train/BloodImage_00307.jpg: The system cannot find the path specified. (os error 3)';
    const dataErr = { ...failed(err), error_code: 'data_error', epoch: 1, step: 25, steps_per_epoch: 13, best: null };
    const d1 = show(dataErr, { elapsed: 30, datasetName: 'bccd-copy' });
    expect([d1.target.querySelector('.c-title')?.textContent, textOf(d1.target.querySelector('.c-msg')), d1.labels, d1.buttons[0]!.getAttribute('href'), d1.target.querySelector('.c-detail code')?.textContent]).toEqual([
      'Failed in epoch 2', 'Files of dataset bccd-copy went missing or changed during training.', ['Check dataset', 'Start again', 'Details'], '#/datasets/ds_shapes_hard', err,
    ]);
    const d2 = show(dataErr, { elapsed: 30, datasetName: 'bccd-copy', datasetRemoved: true });
    expect(d2.labels).toEqual(['Start again', 'Details']);
    expect(d2.target.querySelector('a[href^="#/datasets/"]')).toBeNull();
  });

  it('merges schedule warnings, handles stopped/interrupted variants, and renders queued waiting titles/actions', () => {
    const r = show(shortRun('completed'), { warnings: [SHORT_WARN, WARMUP_WARN] });
    expect(r.target.querySelectorAll('.callout')).toHaveLength(1);
    expect(qa('.c-title', r.target).map((t) => t.textContent)).toEqual(['Completed in 16m 00s', 'Too short to learn:']);
    expect(textOf(r.target.querySelector('.c-also .c-msg'))).toBe('125 optimizer steps');
    expect([r.labels, r.buttons[0]?.getAttribute('href')]).toEqual([['Train 10 epochs', 'Why?'], '#/runs/new?from=run_a2f0&epochs=10']);
    expect(r.target.querySelector('.c-detail')?.textContent ?? '').not.toMatch(/lr0|warmup_epochs/);

    const fifteen = SHORT_WARN.replace('125 optimizer steps (5 epochs × 25', '195 optimizer steps (15 epochs × 13').replace('at least 8 epochs', 'at least 16 epochs');
    const learned = show({ ...shortRun('completed'), epochs: 15, config: { ...shortRun('completed').config, epochs: 15 }, best: { epoch: 15, map50_95: 0.545 } }, { warnings: [fifteen] });
    expect([learned.target.querySelector('.c-also .c-title')?.textContent, learned.labels[0]]).toEqual(['More epochs would likely improve this:', 'Train 30 epochs']);
    expect(learned.target.querySelector('.c-detail')?.textContent ?? '').not.toMatch(/mAP near 0|learn anything/);

    for (const [status, labels] of [['stopped', ['Train 10 epochs', 'Resume', 'Open model', 'Try in Playground', 'Why?']], ['failed', ['Resume', 'Details']]] as const) {
      const s = show(shortRun(status), { warnings: [SHORT_WARN] });
      expect([s.target.querySelectorAll('.callout').length, s.target.querySelector('.c-also .c-title')?.textContent, s.labels]).toEqual([1, 'Too short to learn:', labels]);
    }

    const rDetail = show({ ...shortRun('failed'), error_code: 'data_error', error: 'io error at D:/x.jpg: not found' }, { warnings: [SHORT_WARN] });
    const detail = rDetail.target.querySelector('.c-detail')!;
    expect(qa('.d-head', detail).map((h) => h.textContent)).toEqual(['Error message', 'Too short to learn']);
    expect(detail.querySelector('.d-head + code.raw')?.textContent).toBe('io error at D:/x.jpg: not found');
    expect(detail.querySelector('.d-head + code.raw + .alts + .d-head + .why')).not.toBeNull();

    for (const map50_95 of [0.073, 0]) expect(show({ ...shortRun('completed'), best: { epoch: 5, map50_95 } }).target.querySelector('.callout')).toBeNull();

    const early = { ...shortRun('completed'), epoch: 4, epochs: 5, best: { epoch: 2, map50_95: 0.01 } };
    expect(show(early, { warnings: [SHORT_WARN] }).target.querySelector('.c-text')?.textContent).toContain('stopped early at epoch 4 of 5: no better score after epoch 2');
    expect(show({ ...early, epoch: 5 }, { warnings: [SHORT_WARN] }).target.querySelector('.c-text')?.textContent).not.toContain('stopped early');

    const liveWarn = show(shortRun('running'), { warnings: [SHORT_WARN, WARMUP_WARN] });
    const note = liveWarn.target.querySelector<HTMLElement>('[aria-label="Schedule warning"]')!;
    expect([liveWarn.target.querySelectorAll('.callout').length, note.querySelector('.c-title')?.textContent, textOf(note.querySelector('.c-msg')), liveWarn.labels]).toEqual([
      1, 'Too short to learn:', '125 optimizer steps', ['Train 10 epochs', 'Why?'],
    ]);

    for (const [over, title, msg, labels] of [
      [{ status: 'stopped', error: null, started: '2026-11-07T06:00:03Z', epoch: 0, best: null, model_id: null }, 'Stopped during its first epoch', 'No epoch had finished, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, started: null, epoch: 0, best: null, model_id: null }, 'Stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, epoch: 3, best: null, model_id: 'm_1' }, 'Stopped at epoch 3', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1' }, 'Interrupted: the server stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', started: null, epoch: 0, best: null, model_id: null }, 'Interrupted: the server stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1', cloud: { provider: 'remote', phase: 'released' } as Run['cloud'] }, 'Interrupted: the worker stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
    ] as const) {
      const s = show(makeRun(over));
      expect([s.target.querySelector('.c-title')?.textContent, textOf(s.target.querySelector('.c-msg')), s.labels]).toEqual([title, msg, labels]);
    }

    const queued = makeRun({ status: 'queued', started: null, finished: null, epoch: 0, step: 0, best: null, error: null, queue_position: 2 });
    const snippet = (html: string) => () => fromHTML(html);
    const q1 = show(queued, { elapsed: null, waiting: snippet('<span>Starts after shapes-hard-l.</span>'), waitingTitle: '2nd in queue', waitingActions: snippet('<button>Start next</button>') });
    expect([q1.target.querySelector('.c-title')?.textContent, qa('.c-acts button', q1.target).map(textOf)]).toEqual(['2nd in queue', ['Start next']]);
    const q2 = show(queued, { elapsed: null, waiting: snippet('<span>Starts after shapes-hard-l.</span>') });
    expect([q2.target.querySelector('.c-title')?.textContent, qa('.c-acts button', q2.target).length]).toEqual(['Waiting to start', 0]);
  });
});

describe('DeleteRun & queueState', () => {
  const model = (id: string, name: string, run_id: string | null, bytes = 2 ** 20, source: Model['source'] = 'run') => ({ id, name, run_id, bytes, source }) as Model;

  it('formats deleteWords, fetches models fresh on open, locks dismissal in flight, and omits inexact seeds in queueState', async () => {
    expect(deleteWords({ id: 'run_f6f1' }, [model('m_f6f1', 'shapes-n-best', 'run_f6f1', 6 * 2 ** 20), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1', 6 * 2 ** 20), model('m_other', 'other-best', 'run_0000', 2 ** 20)])).toEqual({
      description: "Deletes the run, its metric history and its weights on disk: 2 models (shapes-n-best, shapes-n-last), 12.0 MiB. This can't be undone.",
      button: 'Delete run and 2 models',
    });
    expect(deleteWords({ id: 'run_f6f1' }, [model('copy', 'copy', 'run_f6f1', 10, 'file')])).toEqual({
      description: "Deletes the run and its metric history. It has no saved weights. This can't be undone.",
      button: 'Delete run',
    });
    expect(deleteWords({ id: 'run_f6f1' }, [model('m_f6f1', 'n-best', 'run_f6f1', 1000)], 'metric').button).toBe('Delete run and 1 model');
    expect(deleteWords({ id: 'run_f6f1' }, undefined)).toEqual({
      description: "Deletes the run and its metric history. Its weights and models are deleted too. This can't be undone.",
      button: 'Delete run',
    });

    const api = setupHub('normal');
    let answer!: (m: Model[]) => void;
    const models = vi.spyOn(api, 'models').mockImplementation(() => new Promise((r) => (answer = r)));
    const run = signal<{ id: string; name: string } | null>(null);
    mountRunView(() => <DeleteRun run={run.get()} onclose={() => run.set(null)} />);
    expect(models).not.toHaveBeenCalled();

    run.set({ id: 'run_f6f1', name: 'shapes-n' }); flushSync();
    expect(models).toHaveBeenCalledTimes(1);
    const text = () => document.querySelector('dialog')!.textContent!;
    expect(text()).toContain('Its weights and models are deleted too.');
    expect(text()).not.toContain('no saved weights');

    answer([model('m_f6f1', 'shapes-n-best', 'run_f6f1'), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1')]);
    await until(() => text().includes('2 models (shapes-n-best, shapes-n-last)'), 'models loaded');
    expect(text()).toContain('Delete run and 2 models');

    run.set(null); flushSync();
    run.set({ id: 'run_f6f1', name: 'shapes-n' }); flushSync();
    expect(models).toHaveBeenCalledTimes(2);
    expect(text()).toContain('Its weights and models are deleted too.');
    answer([]);
    await until(() => text().includes('It has no saved weights.'), 'empty models');

    models.mockRejectedValue(new Error('offline'));
    mountRunView(() => <DeleteRun run={{ id: 'run_f6f1', name: 'shapes-n' }} onclose={() => {}} />);
    await Promise.resolve(); await Promise.resolve(); flushSync();
    expect(document.querySelector('dialog')!.textContent).toContain('Its weights and models are deleted too.');

    resetSubcase();
    const api2 = setupHub('normal');
    let finishDelete!: () => void;
    const del = vi.spyOn(api2, 'deleteRun').mockImplementation(() => new Promise<void>((r) => (finishDelete = r)));
    vi.spyOn(api2, 'models').mockResolvedValue([]);
    const run2 = signal<{ id: string; name: string } | null>({ id: 'run_f6f1', name: 'shapes-n' });
    const onclose = vi.fn(() => run2.set(null)), ondeleted = vi.fn();
    mountRunView(() => <DeleteRun run={run2.get()} onclose={onclose} ondeleted={ondeleted} />);
    const dialog = document.querySelector<HTMLDialogElement>('dialog')!;
    const cancelBtn = findControl(dialog, 'Cancel', 'footer button');
    const confirmBtn = findControl(dialog, /Delete/, 'footer button');
    confirmBtn.click(); flushSync();
    expect(del).toHaveBeenCalledTimes(1);
    expect([cancelBtn.disabled, confirmBtn.disabled]).toEqual([true, true]);
    const cancelEvent = new Event('cancel', { cancelable: true });
    dialog.dispatchEvent(cancelEvent);
    expect(cancelEvent.defaultPrevented).toBe(true);
    cancelBtn.click(); flushSync();
    expect(onclose).not.toHaveBeenCalled();
    finishDelete();
    await until(() => run2.get() === null && !dialog.open && ondeleted.mock.calls.length === 1, 'delete done');
    expect(onclose).toHaveBeenCalled();

    resetSubcase();
    const api3 = new MockApi('normal', 0);
    const estimate = vi.spyOn(api3, 'estimateRun');
    setupHub(api3);
    const queued = (id: string, place: number, seed: number) =>
      ({ id, name: id, status: 'queued', queue_position: place, config: makeConfig({ name: 'a', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 30, device: 'auto', seed }) }) as unknown as Run;
    const qRuns = [queued('run_front', 1, 18446744073709551615), queued('run_exact', 2, 9007199254740991), queued('run_me', 3, 0)];
    mountRunView(() => {
      const others = new Resource(async () => qRuns);
      const system = new Resource(async () => ({ features: ['queue_control', 'run_estimate'] }) as unknown as SystemInfo);
      queueState({ run: () => qRuns[2], live: new LiveRun(() => null), others, system });
      return <span />;
    });
    await until(() => estimate.mock.calls.length === 2, '2 estimates');
    const sent = estimate.mock.calls.map((c) => c[0]);
    expect(sent.map((b) => b.name)).toEqual(['run_front', 'run_exact']);
    expect('seed' in sent[0]!).toBe(false);
    expect(sent[1]!.seed).toBe(9007199254740991);
  });
});
