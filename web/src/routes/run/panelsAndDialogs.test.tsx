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
    expect([cfgRows(null, { ...config, seed: 4294967296 }).rows['Seed']?.textContent, cfgRows(null, { ...config, seed: 2 ** 53 }).rows['Seed']?.textContent]).toEqual(['4294967296', 'Over 9,007,199,254,740,991']);

    const { t: tSeed } = cfgRows(null, { ...config, seed: 18446744073709551615 });
    const write = stubClipboard(), show = vi.spyOn(toast, 'success');
    findControl(tSeed, 'Copy JSON').click();
    await vi.waitFor(() => expect(show).toHaveBeenCalled());
    const copied = JSON.parse(write.mock.calls[0]![0]!) as Record<string, unknown>;
    expect(['seed' in copied, copied.epochs]).toEqual([false, 100]);
    expect(show.mock.calls[0]![1]).toContain('Its seed is left out: it is over 9,007,199,254,740,991, more than Studio can copy exactly.');

    resetSubcase();
    const full = resolveTrain(config, 1920, 8, 120), r = cfgRows(full).rows;
    const expectedFull: [string, string][] = [
      ['Optimizer', 'MuSGD (auto)'], ['Initial LR', '0.01'], ['Batch', '16'], ['Effective batch', '64 (4 × 16)'],
      ['Warmup', '360 optimizer steps (3 epochs)'], ['LR decay', 'Linear to 1%'], ['Momentum', '0.937'], ['Weight decay', '0.0005'], ['EMA', 'window 10000 steps'],
    ];
    expect(expectedFull.map(([k]) => r[k]?.textContent)).toEqual(expectedFull.map(([, v]) => v));

    const { ema_decay: _, ema_tau: __, ...older } = full;
    expect([cfgRows(older).rows['EMA'], cfgRows(null).rows['EMA']]).toEqual([undefined, undefined]);

    const sans = cfgRows(null, { ...config, weights: 'D:/runs/shapes/best.folo' }).rows;
    expect([sans['Model']?.textContent, sans['Device']?.textContent, ...['Model', 'Device', 'Dataset'].map((k) => !!sans[k]?.querySelector('.mono'))]).toEqual(['folo-s', 'gpu:0', false, false, false]);

    const unres = cfgRows(null).rows;
    expect([unres['Optimizer']?.textContent, !!unres['Optimizer']?.previousElementSibling?.querySelector('.sub'), unres['Initial LR']?.textContent, unres['Batch']?.textContent, unres['Warmup']]).toEqual(['Auto', true, '0.01', '16', undefined]);

    const short = { ...config, epochs: 15, amp: true, head: 'o2o' as const };
    const rShort = cfgRows(resolveTrain(short, 1920, 8, 120), short).rows;
    expect([
      rShort['Close mosaic']?.textContent, rShort['Close mosaic']?.querySelector('.ui-note')?.textContent, rShort['Precision']?.textContent, rShort['Head']?.textContent,
      unres['Close mosaic']?.textContent, unres['Precision']?.textContent, unres['Head']?.textContent,
    ]).toEqual(['last 7 epochs (requested 10)', '(requested 10)', 'Mixed precision (f16)', 'End-to-end (no NMS)', 'last 10 epochs', 'f32', 'NMS (one-to-many)']);

    resetSubcase();
    const line = "folo train --data D:/data/fasteners --model folo-s --name 'Bob''s run'";
    for (const layout of [{}, { compact: true }, { essential: true }]) {
      const t = mountCfg({ cli: line, ...layout });
      expect([t.querySelector('.cli pre.line')?.textContent, t.querySelector('.cli pre.line')?.getAttribute('aria-label')]).toEqual([line, 'PowerShell command']);
    }
    const writeCli = stubClipboard(), tCli = mountCfg({ cli: line, runId: 'run_7d1e' });
    findControl(tCli.querySelector('.cli')!, 'Copy command').click();
    await Promise.resolve();
    expect(writeCli).toHaveBeenCalledWith(line);

    const header = tCli.querySelector('#config header')!, buttons = qa<HTMLButtonElement>('button', header), svgs = buttons.map((b) => b.querySelector('svg')?.innerHTML ?? '');
    expect([header.querySelector('.run-id')?.textContent, buttons.length, Boolean(svgs[0]), Boolean(svgs[1]), svgs[0] !== svgs[1], tCli.querySelector('.cli .shell')?.textContent]).toEqual([
      'run_7d1e', 2, true, true, true, "In PowerShell (for the server's machine):",
    ]);

    const ok = vi.spyOn(toast, 'success');
    findControl(header, 'Copy command').click();
    await vi.waitFor(() => expect(ok).toHaveBeenCalledWith('PowerShell command copied', "The run's folo train command, for the server's machine."));
    expect(writeCli).toHaveBeenCalledWith(line);

    const tNoCli = mountCfg({ cli: null, runId: 'run_7d1e' });
    expect([tNoCli.querySelector('.cli'), qa('#config header button', tNoCli).map((b) => b.getAttribute('aria-label') ?? b.textContent?.trim())]).toEqual([null, ['Copy JSON']]);

    const tPhone = mountCfg({ essential: true, resolved: null });
    const lists = qa('dl', tPhone).map((dl) => ({
      fold: dl.closest('details')?.querySelector('summary')?.textContent ?? null,
      group: dl.querySelector('.group')?.textContent ?? null,
      keys: qa('dt', dl).map((dt) => dt.firstChild?.textContent?.trim()),
    }));
    expect([lists[0], lists.slice(1).map((l) => l.fold), tPhone.querySelectorAll('details[open]').length]).toEqual([
      { fold: null, group: null, keys: ['Dataset', 'Model', 'Epochs', 'Batch', 'Image size', 'Device'] }, ['More training settings', 'Augmentation'], 0,
    ]);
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

    const withRow = (cls: string, row: Epoch['val']['per_class'][number]) => mountRunView(() => <PerClass classes={[cls]} epochs={[{ ...emptyEpoch, val: { ...emptyEpoch.val, per_class: [row] } }]} version={0} loading={false} />).target;
    const long = 'platelet_cluster_with_overlapping_red_blood_cells_partially';
    const nameEl = withRow(long, { class: 0, map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5 }).querySelector<HTMLElement>('td.c-name .truncate')!;
    expect([textOf(nameEl), nameEl.getAttribute('title')]).toEqual([long, long]);
    expect(qa('td.num', withRow('cell', { class: 0, map50: 0.0009, map50_95: 0.00042, precision: 0.0002, recall: 0.4 })).map(textOf)).toEqual(['0.00042', '·', '0.001', '0.00020', '0.400']);
    const nearZero = withRow('circle', { class: 0, map50: 0.0001, map50_95: 0.00004, precision: 0.0001, recall: 0.01 });
    expect([textOf(nearZero.querySelector('#per-class .meta')), textOf(nearZero.querySelector('th.bar-col .sr-only'))]).toEqual(['epoch 1 · bars 0–0.000042', 'AP50-95 bar, scaled to 0–0.000042']);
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
    return {
      target, buttons, labels: buttons.map(textOf), acts: () => inside('.c-acts'), more: () => inside('.c-detail').map(textOf),
      title: () => target.querySelector('.c-title')?.textContent, msg: () => textOf(target.querySelector('.c-msg')), raw: () => target.querySelector('.c-detail code')?.textContent,
    };
  }

  it('forecasts OOM fixes, falls back when unforecast, and handles non-OOM failures + Resume/Check dataset visibility', async () => {
    const rF = show(failed(OOM), { system: SYSTEM });
    expect(textOf(rF.acts()[0])).toBe('Review with smaller settings');
    await until(() => !rF.acts()[0]?.getAttribute('aria-busy'), 'forecast');
    expect(textOf(rF.acts()[0])).toMatch(/^Review with batch 8 · ~13\.6 GiB$/);
    expect(rF.acts()[0]?.getAttribute('href')).toBe('#/runs/new?from=run_a2f0&batch=8');
    expect(rF.more()).toEqual([expect.stringMatching(/^Review at 640 px, batch 19 · ~\d+\.\d GiB$/), expect.stringMatching(/^Review with folo-s, batch 16 · ~\d+\.\d GiB$/)]);

    resetSubcase();
    const r = show(failed(OOM)), detail = r.target.querySelector<HTMLElement>('.c-detail')!;
    expect([
      r.title(), r.msg().includes('Batch 32 at 960 px'), r.msg().includes('did not fit, at epoch 23.'), r.msg().includes('wgpu'),
      r.labels, r.buttons[0]?.getAttribute('href'), r.more(), detail.hidden, r.raw(),
    ]).toEqual(['Ran out of GPU memory', true, true, false, ['Review with batch 16', 'More fixes'], '#/runs/new?from=run_a2f0&batch=16', ['Review at 640 px', 'Review with folo-s'], true, 'wgpu backend: Out of Memory']);
    r.buttons[1]!.click(); flushSync();
    expect([detail.hidden, r.buttons[1]!.getAttribute('aria-expanded'), detail.querySelector('a')?.getAttribute('href'), r.labels.includes('Resume'), r.msg().includes('wgpu')]).toEqual([false, 'true', '#/runs/new?from=run_a2f0&imgsz=640', false, false]);

    expect(show({ ...failed(OOM), step: 2900 }).msg()).toContain('did not fit, at epoch 24.');
    const small = show(failed(OOM, { batch: 2 }));
    expect([small.labels, small.more(), small.buttons[0]?.getAttribute('href')]).toEqual([['Review at 640 px', 'More fixes'], ['Review with folo-s', 'Review with batch 1'], '#/runs/new?from=run_a2f0&imgsz=640']);
    const oldOom = show(failed('gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use)'));
    expect([oldOom.title(), oldOom.raw()?.includes('tried to allocate 2.25 GiB')]).toEqual(['Ran out of GPU memory', true]);

    const onresume = vi.fn(), rNon = show(failed('dataset folder D:/data/shapes-hard is gone'), { onresume });
    expect([rNon.title(), rNon.msg(), rNon.labels, rNon.more()]).toEqual(['Failed in epoch 23', 'dataset folder D:/data/shapes-hard is gone', ['Resume', 'Details'], ['New run like this']]);
    rNon.buttons[0]?.click();
    expect(onresume).toHaveBeenCalledOnce();

    for (const [mock, mode, labels] of [[true, 'live', ['Details']], [false, 'live', ['Resume', 'Details']], [null, 'live', ['Resume', 'Details']], [null, 'mock', ['Details']]] as const) {
      hub.serverMock = mock; hub.mode = mode; hub.features = ['queue_control', 'run_cursors'];
      expect(show(failed('gone')).labels).toEqual([...labels]);
    }
    teardownRoute();

    const err = 'io error at D:/data/bccd copy/images/train/BloodImage_00307.jpg: The system cannot find the path specified. (os error 3)';
    const dataErr = { ...failed(err), error_code: 'data_error', epoch: 1, step: 25, steps_per_epoch: 13, best: null };
    const d1 = show(dataErr, { elapsed: 30, datasetName: 'bccd-copy' });
    expect([d1.title(), d1.msg(), d1.labels, d1.buttons[0]!.getAttribute('href'), d1.raw()]).toEqual([
      'Failed in epoch 2', 'Files of dataset bccd-copy went missing or changed during training.', ['Check dataset', 'Start again', 'Details'], '#/datasets/ds_shapes_hard', err,
    ]);
    const d2 = show(dataErr, { elapsed: 30, datasetName: 'bccd-copy', datasetRemoved: true });
    expect([d2.labels, d2.target.querySelector('a[href^="#/datasets/"]')]).toEqual([['Start again', 'Details'], null]);
  });

  it('merges schedule warnings, handles stopped/interrupted variants, and renders queued waiting titles/actions', () => {
    const r = show(shortRun('completed'), { warnings: [SHORT_WARN, WARMUP_WARN] });
    expect([r.target.querySelectorAll('.callout').length, qa('.c-title', r.target).map((t) => t.textContent), textOf(r.target.querySelector('.c-also .c-msg')), r.labels, r.buttons[0]?.getAttribute('href')]).toEqual([
      1, ['Completed in 16m 00s', 'Too short to learn:'], '125 optimizer steps', ['Train 10 epochs', 'Why?'], '#/runs/new?from=run_a2f0&epochs=10',
    ]);
    expect(r.target.querySelector('.c-detail')?.textContent ?? '').not.toMatch(/lr0|warmup_epochs/);

    const fifteen = SHORT_WARN.replace('125 optimizer steps (5 epochs × 25', '195 optimizer steps (15 epochs × 13').replace('at least 8 epochs', 'at least 16 epochs');
    const learned = show({ ...shortRun('completed'), epochs: 15, config: { ...shortRun('completed').config, epochs: 15 }, best: { epoch: 15, map50_95: 0.545 } }, { warnings: [fifteen] });
    expect([learned.target.querySelector('.c-also .c-title')?.textContent, learned.labels[0]]).toEqual(['More epochs would likely improve this:', 'Train 30 epochs']);
    expect(learned.target.querySelector('.c-detail')?.textContent ?? '').not.toMatch(/mAP near 0|learn anything/);

    for (const [status, labels] of [['stopped', ['Train 10 epochs', 'Resume', 'Open model', 'Try in Playground', 'Why?']], ['failed', ['Resume', 'Details']]] as const) {
      const s = show(shortRun(status), { warnings: [SHORT_WARN] });
      expect([s.target.querySelectorAll('.callout').length, s.target.querySelector('.c-also .c-title')?.textContent, s.labels]).toEqual([1, 'Too short to learn:', [...labels]]);
    }

    const detail = show({ ...shortRun('failed'), error_code: 'data_error', error: 'io error at D:/x.jpg: not found' }, { warnings: [SHORT_WARN] }).target.querySelector('.c-detail')!;
    expect([qa('.d-head', detail).map((h) => h.textContent), detail.querySelector('.d-head + code.raw')?.textContent, detail.querySelector('.d-head + code.raw + .alts + .d-head + .why') !== null]).toEqual([
      ['Error message', 'Too short to learn'], 'io error at D:/x.jpg: not found', true,
    ]);

    for (const map50_95 of [0.073, 0]) expect(show({ ...shortRun('completed'), best: { epoch: 5, map50_95 } }).target.querySelector('.callout')).toBeNull();

    const early = { ...shortRun('completed'), epoch: 4, epochs: 5, best: { epoch: 2, map50_95: 0.01 } };
    expect(show(early, { warnings: [SHORT_WARN] }).target.querySelector('.c-text')?.textContent).toContain('stopped early at epoch 4 of 5: no better score after epoch 2');
    expect(show({ ...early, epoch: 5 }, { warnings: [SHORT_WARN] }).target.querySelector('.c-text')?.textContent).not.toContain('stopped early');

    const liveWarn = show(shortRun('running'), { warnings: [SHORT_WARN, WARMUP_WARN] }), note = liveWarn.target.querySelector<HTMLElement>('[aria-label="Schedule warning"]')!;
    expect([liveWarn.target.querySelectorAll('.callout').length, note.querySelector('.c-title')?.textContent, textOf(note.querySelector('.c-msg')), liveWarn.labels]).toEqual([1, 'Too short to learn:', '125 optimizer steps', ['Train 10 epochs', 'Why?']]);

    for (const [over, title, msg, labels] of [
      [{ status: 'stopped', error: null, started: '2026-11-07T06:00:03Z', epoch: 0, best: null, model_id: null }, 'Stopped during its first epoch', 'No epoch had finished, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, started: null, epoch: 0, best: null, model_id: null }, 'Stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, epoch: 3, best: null, model_id: 'm_1' }, 'Stopped at epoch 3', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1' }, 'Interrupted: the server stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', started: null, epoch: 0, best: null, model_id: null }, 'Interrupted: the server stopped before it started', 'It never trained, so nothing was saved.', ['Start again']],
      [{ status: 'stopped', error: null, error_code: 'interrupted', epoch: 2, model_id: 'm_1', cloud: { provider: 'remote', phase: 'released' } as Run['cloud'] }, 'Interrupted: the worker stopped during training', 'The last checkpoint was kept and saved as a model.', ['Resume', 'Open model', 'Try in Playground']],
    ] as const) {
      const s = show(makeRun(over));
      expect([s.title(), s.msg(), s.labels]).toEqual([title, msg, [...labels]]);
    }

    const queued = makeRun({ status: 'queued', started: null, finished: null, epoch: 0, step: 0, best: null, error: null, queue_position: 2 });
    const snippet = (html: string) => () => fromHTML(html);
    for (const [extra, title, acts] of [
      [{ waitingTitle: '2nd in queue', waitingActions: snippet('<button>Start next</button>') }, '2nd in queue', ['Start next']],
      [{}, 'Waiting to start', []],
    ] as const) {
      const q = show(queued, { elapsed: null, waiting: snippet('<span>Starts after shapes-hard-l.</span>'), ...extra });
      expect([q.title(), qa('.c-acts button', q.target).map(textOf)]).toEqual([title, [...acts]]);
    }
  });
});

describe('DeleteRun & queueState', () => {
  const model = (id: string, name: string, run_id: string | null, bytes = 2 ** 20, source: Model['source'] = 'run') => ({ id, name, run_id, bytes, source }) as Model;

  it('formats deleteWords, fetches models fresh on open, locks dismissal in flight, and omits inexact seeds in queueState', async () => {
    for (const [list, unit, expected] of [
      [[model('m_f6f1', 'shapes-n-best', 'run_f6f1', 6 * 2 ** 20), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1', 6 * 2 ** 20), model('m_other', 'other-best', 'run_0000', 2 ** 20)], undefined, { description: "Deletes the run, its metric history and its weights on disk: 2 models (shapes-n-best, shapes-n-last), 12.0 MiB. This can't be undone.", button: 'Delete run and 2 models' }],
      [[model('copy', 'copy', 'run_f6f1', 10, 'file')], undefined, { description: "Deletes the run and its metric history. It has no saved weights. This can't be undone.", button: 'Delete run' }],
      [[model('m_f6f1', 'n-best', 'run_f6f1', 1000)], 'metric' as const, { button: 'Delete run and 1 model' }],
      [undefined, undefined, { description: "Deletes the run and its metric history. Its weights and models are deleted too. This can't be undone.", button: 'Delete run' }],
    ] as const) expect(deleteWords({ id: 'run_f6f1' }, list ? [...list] : undefined, unit)).toMatchObject(expected);

    const api = setupHub('normal');
    let answer!: (m: Model[]) => void;
    const models = vi.spyOn(api, 'models').mockImplementation(() => new Promise((r) => (answer = r)));
    const run = signal<{ id: string; name: string } | null>(null);
    mountRunView(() => <DeleteRun run={run.get()} onclose={() => run.set(null)} />);
    expect(models).not.toHaveBeenCalled();

    run.set({ id: 'run_f6f1', name: 'shapes-n' }); flushSync();
    const text = () => document.querySelector('dialog')!.textContent!;
    expect([models.mock.calls.length, text().includes('Its weights and models are deleted too.'), text().includes('no saved weights')]).toEqual([1, true, false]);

    answer([model('m_f6f1', 'shapes-n-best', 'run_f6f1'), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1')]);
    await until(() => text().includes('2 models (shapes-n-best, shapes-n-last)'), 'models loaded');
    expect(text()).toContain('Delete run and 2 models');

    run.set(null); flushSync(); run.set({ id: 'run_f6f1', name: 'shapes-n' }); flushSync();
    expect([models.mock.calls.length, text().includes('Its weights and models are deleted too.')]).toEqual([2, true]);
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
    const run2 = signal<{ id: string; name: string } | null>({ id: 'run_f6f1', name: 'shapes-n' }), onclose = vi.fn(() => run2.set(null)), ondeleted = vi.fn();
    mountRunView(() => <DeleteRun run={run2.get()} onclose={onclose} ondeleted={ondeleted} />);
    const dialog = document.querySelector<HTMLDialogElement>('dialog')!, cancelBtn = findControl(dialog, 'Cancel', 'footer button'), confirmBtn = findControl(dialog, /Delete/, 'footer button');
    confirmBtn.click(); flushSync();
    const cancelEvent = new Event('cancel', { cancelable: true });
    dialog.dispatchEvent(cancelEvent);
    cancelBtn.click(); flushSync();
    expect([del.mock.calls.length, cancelBtn.disabled, confirmBtn.disabled, cancelEvent.defaultPrevented, onclose.mock.calls.length]).toEqual([1, true, true, true, 0]);
    finishDelete();
    await until(() => run2.get() === null && !dialog.open && ondeleted.mock.calls.length === 1, 'delete done');
    expect(onclose).toHaveBeenCalled();

    resetSubcase();
    const api3 = new MockApi('normal', 0), estimate = vi.spyOn(api3, 'estimateRun');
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
    expect([sent.map((b) => b.name), 'seed' in sent[0]!, sent[1]!.seed]).toEqual([['run_front', 'run_exact'], false, 9007199254740991]);
  });
});
