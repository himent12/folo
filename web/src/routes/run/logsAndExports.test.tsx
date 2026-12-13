// @vitest-environment happy-dom
// Streaming Logs (tokenizer, announcements, streaming, truncation, search, pin, focus), runExport/CheckpointCli, and Compare CSV/Markdown export.
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { MockApi } from '$lib/api/mock';
import type { Epoch, LogLine, Run } from '$lib/api/types';
import { router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { buildRunCompareCsv, buildRunCompareMarkdown, orderedRunsForExport, runExportLabel } from '../compare/CompareTable';
import RunPage from '../Run';
import RunCompare from '../RunCompare';
import { CheckpointCli } from './ConfigPanel';
import Logs, { logPieces } from './Logs';
import {
  buildCheckpointCli, buildLatestPerClass, buildRunMetricsCsvRows, buildRunMetricsJson,
  downloadRunMetricsCsv, downloadRunMetricsJson, downloadRunPerClassCsv,
} from './runExport';
import {
  click, findControl, makeDataset, makeLog, makeModel, makeRun, mockDownloads, mountRunView,
  openRoute, q, qa, resetSubcase, setupHub, stubClipboard, teardownRoute, textOf, typeIn, until,
} from './testHelpers';

afterEach(teardownRoute);

const line = (n: number, level: LogLine['level'] = 'info'): LogLine => makeLog(`epoch ${n} done`, level, `2026-11-09T10:00:${String(n).padStart(2, '0')}Z`);

function mountLogs(lines: LogLine[], opts: { live?: boolean; earlier?: number } = {}) {
  const log = new AppendLog<LogLine>();
  log.push(...lines);
  const version = signal(0);
  const { target } = mountRunView(() => <Logs log={log} version={version.get()} live={opts.live ?? false} earlier={opts.earlier} />);
  const push = (...more: LogLine[]) => { log.push(...more); version.set(version.peek() + 1); flushSync(); };
  return { log, version, push, target };
}

describe('Logs', () => {
  it('tokenizes wrap-safe logPieces and batches live announcements when toggled', async () => {
    const words = (m: string) => logPieces(m).filter((p) => !p.space).map((p) => p.text);
    expect(words('epoch 141/150  loss 2.221  mAP50 0.781  mAP50-95 0.588  21.4s')).toEqual(['epoch 141/150', 'loss 2.221', 'mAP50 0.781', 'mAP50-95 0.588', '21.4s']);
    expect(words('consider --workers 12')).toEqual(['consider', '--workers 12']);
    expect(words('run with --amp --batch 16')).toEqual(['run', 'with', '--amp', '--batch 16']);
    const msg = 'data loader stalled 140 ms waiting for decode workers (8 threads); consider --workers 12';
    expect(logPieces(msg).map((p) => p.text).join('')).toBe(msg);
    expect(logPieces('a  b').map((p) => p.text)).toEqual(['a', '  ', 'b']);
    const path = 'D:/folo/runs/fasteners-n/weights/best-epoch-150.folo';
    expect(logPieces(`saved ${path}`).find((p) => p.text === path)?.long).toBe(true);
    expect(logPieces('mAP50-95 0.588').every((p) => !p.long)).toBe(true);

    vi.useFakeTimers();
    const { push, target } = mountLogs([line(1)], { live: true });
    expect(target.querySelector('[role="log"]')!.getAttribute('aria-live')).toBe('off');
    const status = () => (flushSync(), target.querySelector('[role="status"]')!.textContent);
    const toggle = findControl(target, 'Announce new lines');
    expect(toggle.getAttribute('aria-pressed')).toBe('false');

    push(line(2));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(status()).toBe('');

    toggle.click(); flushSync();
    expect(toggle.getAttribute('aria-pressed')).toBe('true');
    push(line(3), line(4), line(5, 'warn'));
    await vi.advanceTimersByTimeAsync(9_000); expect(status()).toBe('');
    await vi.advanceTimersByTimeAsync(1_000); expect(status()).toBe('3 new log lines. Latest: warn: epoch 5 done');
    push(line(6)); await vi.advanceTimersByTimeAsync(10_000); expect(status()).toBe('epoch 6 done');
    toggle.click(); flushSync();
    push(line(7)); await vi.advanceTimersByTimeAsync(10_000); expect(status()).toBe('');

    const { target: tDone } = mountLogs([line(1)]);
    expect(tDone.querySelector('button[aria-label="Announce new lines"]')).toBeNull();
    expect(tDone.querySelector('[role="log"]')?.getAttribute('aria-live')).toBe('off');
  });

  it('preserves row nodes across streaming trims and handles truncation notices', () => {
    const initial = Array.from({ length: 600 }, (_, i) => makeLog(`line ${i}`, 'info', `t${i}`));
    const { log, version, target } = mountLogs(initial, { live: true });
    const rows = () => qa<HTMLElement>('.line', target);
    expect(rows().length).toBe(500);
    const kept = rows().slice(1);
    log.push(makeLog('line 600', 'info', 't600'));
    log.trimFront(1);
    version.set(1); flushSync();
    const now = rows();
    expect(now.length).toBe(500);
    expect(now.slice(0, 499).every((el, i) => el === kept[i])).toBe(true);
    expect(now.at(-1)?.querySelector('.m')?.textContent).toBe('line 600');

    resetSubcase();
    const open = (cnt: number, earlier = 0) => mountLogs(Array.from({ length: cnt }, (_, i) => makeLog(`epoch ${i + 1}`)), { earlier }).target;
    const head = (t: ParentNode) => (t.querySelector('.earlier') ? textOf(t.querySelector('.earlier')) : undefined);
    let t = open(704);
    expect([t.textContent?.includes('704'), t.querySelectorAll('.line').length, head(t)]).toEqual([true, 500, '204 lines earlier Show them']);
    t.querySelector<HTMLButtonElement>('.earlier button')!.click(); flushSync();
    expect([t.querySelectorAll('.line').length, t.querySelector('.line')?.textContent?.includes('epoch 1'), head(t)]).toEqual([704, true, undefined]);

    t = open(2000, 704);
    expect([(t.querySelector('header, .head')?.textContent ?? t.textContent)?.includes('2704'), head(t)]).toEqual([true, '2,204 lines earlier Show 1,500 lines']);
    t.querySelector<HTMLButtonElement>('.earlier button')!.click(); flushSync();
    expect(head(t)).toBe("704 lines earlier are in the run folder's log.jsonl.");
    expect(head(open(30))).toBeUndefined();

    const tWarn = mountLogs(Array.from({ length: 550 }, (_, i) => makeLog(`w ${i}`, i % 5 === 0 ? 'error' : 'warn'))).target;
    findControl(tWarn, /^Warn/).click(); flushSync();
    expect([tWarn.querySelectorAll('.line').length, head(tWarn)]).toEqual([500, '50 lines earlier Show them']);
  });

  it('matches full level scan across streaming fuzz rounds', () => {
    let seed = 3, n = 0;
    const rnd = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
    const LEVELS: LogLine['level'][] = ['debug', 'info', 'info', 'info', 'warn', 'error'];
    const order = { debug: 0, info: 1, warn: 2, error: 3 } as const;
    const fz = mountLogs([], { live: true });
    let level: 'all' | 'warn' | 'error' = 'all';
    const option = (name: string) => findControl(fz.target, new RegExp(`^${name}`), '[aria-label="Log level"] button, [aria-label="Log level"] [role="radio"]');
    for (let round = 0; round < 120; round++) {
      const add = 1 + Math.floor(rnd() * 60);
      for (let k = 0; k < add; k++, n++) fz.log.push(makeLog(`line ${n}`, LEVELS[Math.floor(rnd() * LEVELS.length)]!, `t${n}`));
      if (fz.log.length > 2000) fz.log.trimFront(fz.log.length - 2000);
      if (round === 80) fz.log.replace(fz.log.items.slice(100));
      fz.version.set(round + 1); flushSync();
      if (round % 17 === 16) {
        level = (['warn', 'error', 'all'] as const)[Math.floor(round / 17) % 3]!;
        option(level === 'all' ? 'All' : level === 'warn' ? 'Warn' : 'Error').click(); flushSync();
      }
      const min = level === 'all' ? 0 : order[level];
      expect(qa('.line .m', fz.target).map((el) => el.textContent)).toEqual(fz.log.items.filter((l) => order[l.level] >= min).slice(-500).map((l) => l.message));
      const warns = fz.log.items.filter((l) => l.level === 'warn').length;
      const errors = fz.log.items.filter((l) => l.level === 'error').length;
      expect(option('Warn').textContent?.replace('Warn', '').trim()).toBe(warns ? String(warns) : '');
      expect(option('Error').textContent?.replace('Error', '').trim()).toBe(errors ? String(errors) : '');
    }
  });

  it('searches, copies visible lines, pins without double layout reads, restores focus, and switches AppendLog instances', async () => {
    let { target } = mountLogs([
      makeLog('epoch 1 loss=0.42', 'info', '2026-11-12T10:00:01Z'),
      makeLog('NaN gradient skipped', 'warn', '2026-11-12T10:00:02Z'),
      makeLog('CUDA out of memory', 'error', '2026-11-12T10:00:03Z'),
      makeLog('checkpoint saved to /very/long/path/that/exceeds/thirty/six/characters/checkpoint.folo', 'info', '2026-11-12T10:00:04Z'),
    ]);
    const searchEl = () => target.querySelector<HTMLInputElement>('input[aria-label="Search logs"]')!;
    const words = qa<HTMLElement>('.line .w', target);
    expect(words.some((w) => w.classList.contains('long') && w.textContent?.includes('checkpoint.folo'))).toBe(true);
    expect(words.some((w) => !w.classList.contains('long') && w.textContent === 'saved')).toBe(true);

    typeIn(searchEl(), 'MEMORY');
    expect(qa('.line .m', target).map((el) => el.textContent)).toEqual(['CUDA out of memory']);
    expect(textOf(target.querySelector('.matches'))).toBe('1 line');
    const liveStatus = target.querySelector<HTMLElement>('p[aria-live="polite"]')!;
    expect(liveStatus.textContent).toBe('1 line matches "MEMORY".');

    typeIn(searchEl(), 'nonexistent-token');
    expect(target.querySelector('.empty')?.textContent).toContain('No log lines match "nonexistent-token"');
    expect(liveStatus.textContent).toBe('No log lines match "nonexistent-token".');
    const copyBtn = findControl(target, /Copy visible/);
    expect(copyBtn.disabled).toBe(true);
    typeIn(searchEl(), '');
    expect([target.querySelectorAll('.line').length, copyBtn.disabled, liveStatus.textContent]).toEqual([4, false, '']);

    ({ target } = mountLogs([makeLog('epoch 10 done', 'info'), makeLog('lr drop', 'warn')], { earlier: 350 }));
    typeIn(searchEl(), 'lr');
    expect(target.querySelector('.earlier')?.textContent).toContain("350 lines earlier are in the run folder's log.jsonl");
    typeIn(searchEl(), 'epoch 1');
    expect(target.querySelector('.earlier')?.textContent).toContain('Search covers the latest 2 lines');
    typeIn(searchEl(), 'missing');
    expect(target.querySelector('.empty')?.textContent).toContain("350 lines earlier are in the run folder's log.jsonl");

    resetSubcase();
    const sLive = mountLogs([line(1)], { live: true });
    target = sLive.target;
    typeIn(searchEl(), 'oom');
    expect(target.querySelector('p[aria-live="polite"]')?.textContent).toBe('No log lines match "oom".');
    sLive.push(makeLog('CUDA OOM on step 4', 'error'));
    expect(target.querySelector('p[aria-live="polite"]')?.textContent).toBe('1 line matches "oom".');

    const writeText = stubClipboard();
    ({ target } = mountLogs([makeLog('epoch 1 done', 'info'), makeLog('slow loader', 'warn'), makeLog('loader failed', 'error')]));
    typeIn(searchEl(), 'loader');
    findControl(target, /Copy visible/).click();
    await Promise.resolve();
    expect(writeText).toHaveBeenCalledTimes(1);
    const copied = (writeText.mock.calls[0]![0] as string).split('\n');
    expect([copied.length, copied[0]?.includes('warn slow loader'), copied[1]?.includes('error loader failed')]).toEqual([2, true, true]);

    resetSubcase();
    const pLive = mountLogs(Array.from({ length: 20 }, (_, i) => line(i)), { live: true });
    const boxEl = pLive.target.querySelector<HTMLDivElement>('.log')!;
    const rows = qa<HTMLElement>('.line', boxEl);
    rows.forEach((row, idx) => Object.defineProperty(row, 'offsetTop', { value: 8 + idx * 20, configurable: true }));
    let scrollHeightReads = 0, tail = 0;
    Object.defineProperty(boxEl, 'clientHeight', { value: 110, configurable: true });
    Object.defineProperty(boxEl, 'scrollHeight', { get: () => (scrollHeightReads++, 8 + rows.length * 20 + 8 + tail), configurable: true });
    const origSetProp = boxEl.style.setProperty.bind(boxEl.style);
    vi.spyOn(boxEl.style, 'setProperty').mockImplementation((prop, val) => { if (prop === '--tail') tail = parseFloat(val ?? '0') || 0; origSetProp(prop, val); });
    const qsaSpy = vi.spyOn(boxEl, 'querySelectorAll');
    pLive.push(line(20));
    Object.defineProperty(boxEl.querySelectorAll<HTMLElement>('.line')[20]!, 'offsetTop', { value: 8 + 20 * 20, configurable: true });
    qsaSpy.mockClear(); scrollHeightReads = 0;
    pLive.push(line(21));
    expect(qsaSpy).not.toHaveBeenCalled();
    expect([scrollHeightReads, tail, boxEl.scrollTop]).toEqual([1, 14, 320]);

    resetSubcase();
    ({ target } = mountLogs([line(1, 'info'), line(2, 'warn')]));
    findControl(target, /^Error/, '[aria-label="Log level"] [role="radio"]').click();
    typeIn(searchEl(), 'missing');
    findControl(target, 'Clear filters', '.empty button').click(); flushSync();
    const logContainer1 = target.querySelector('.log');
    expect([searchEl().value, target.querySelector('.empty'), target.querySelectorAll('.line').length]).toEqual(['', null, 2]);
    expect(logContainer1).not.toBeNull();
    expect(document.activeElement).toBe(logContainer1);

    const fLive = mountLogs([line(1, 'info')], { live: true });
    findControl(fLive.target, /^Error/, '[aria-label="Log level"] [role="radio"]').click(); flushSync();
    const clearBtn = findControl(fLive.target, 'Clear filters', '.empty button');
    clearBtn.focus(); clearBtn.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(document.activeElement).toBe(clearBtn);
    fLive.push(line(2, 'error'));
    const logContainer2 = fLive.target.querySelector('.log');
    expect(fLive.target.querySelector('.empty')).toBeNull();
    expect(logContainer2).not.toBeNull();
    expect(document.activeElement).toBe(logContainer2);

    resetSubcase();
    const mockScroll = (el: HTMLElement) => {
      const s = { scrollH: 800, clientH: 200 };
      Object.defineProperty(el, 'scrollHeight', { get: () => s.scrollH, configurable: true });
      Object.defineProperty(el, 'clientHeight', { get: () => s.clientH, configurable: true });
      return { s, pause: () => { el.scrollTop = 0; el.dispatchEvent(new Event('scroll')); flushSync(); } };
    };
    const lines40 = Array.from({ length: 40 }, (_, i) => line(i + 1));
    ({ target } = mountLogs([...lines40, makeLog('unique-needle', 'error')]));
    const box2 = target.querySelector<HTMLDivElement>('.log')!;
    const { s, pause } = mockScroll(box2);
    pause();
    const followBtn = target.querySelector<HTMLButtonElement>('.jump button')!;
    followBtn.focus(); followBtn.click(); flushSync();
    expect(target.querySelector('.jump')).toBeNull();
    expect(document.activeElement).toBe(box2);

    pause(); expect(target.querySelector('.jump button')).not.toBeNull();
    s.scrollH = 180; typeIn(searchEl(), 'unique-needle');
    expect(target.querySelector('.jump')).toBeNull();

    const hLive = mountLogs(lines40, { live: true });
    const hScroll = mockScroll(hLive.target.querySelector<HTMLDivElement>('.log')!);
    hScroll.pause(); hScroll.s.clientH = hScroll.s.scrollH = 0;
    hLive.push(line(41));
    expect(hLive.target.querySelector('.jump button')).not.toBeNull();

    const logA = new AppendLog<LogLine>(), logB = new AppendLog<LogLine>();
    logA.push(makeLog('run A info', 'info')); logB.push(makeLog('run B crash', 'error'));
    const active = signal(logA);
    ({ target } = mountRunView(() => <Logs log={active.get()} version={0} live={false} />));
    expect(target.querySelector('.line .m')?.textContent).toBe('run A info');
    active.set(logB); flushSync();
    expect(target.querySelector('.line .m')?.textContent).toBe('run B crash');
    expect(findControl(target, /^Error/, '[aria-label="Log level"] [role="radio"]').textContent).toContain('1');
  });
});

describe('runExport, CheckpointCli & Compare export', () => {
  const SAMPLE_RUN: Run = makeRun({
    id: 'run_exp1', name: 'fasteners-s', status: 'completed',
    config: { name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 2, batch: 16, imgsz: 640, seed: 42, augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 1 } },
    created: '2026-11-20T00:00:00Z', started: '2026-11-20T00:00:05Z', finished: '2026-11-20T00:05:00Z',
    epoch: 2, epochs: 2, step: 20, steps_per_epoch: 10, eta_s: 0, best: { epoch: 2, map50_95: 0.512 }, device: 'gpu:0', model_id: 'm_fast_s', error: null,
  });
  const SAMPLE_EPOCHS: Epoch[] = [
    { epoch: 1, duration_s: 12.4, train_loss: { box: 1.2, cls: 0.8, dfl: 1.0, total: 3.0 }, val: { map50: 0.55, map50_95: 0.31, precision: 0.62, recall: 0.58, best_f1_conf: 0.35, per_class: [{ class: 0, map50: 0.6, map50_95: 0.35, precision: 0.7, recall: 0.6 }, { class: 1, map50: 0.5, map50_95: 0.27, precision: 0.54, recall: 0.56 }] } },
    { epoch: 2, duration_s: 11.8, train_loss: { box: 0.9, cls: 0.5, dfl: 0.8, total: 2.2 }, val: { map50: 0.78, map50_95: 0.512, precision: 0.81, recall: 0.74, best_f1_conf: 0.42, per_class: [{ class: 0, map50: 0.75, map50_95: 0.48, precision: 0.79, recall: 0.71 }, { class: 1, map50: 0.81, map50_95: 0.544, precision: 0.83, recall: 0.77 }] } },
  ];
  const SAMPLE_MODEL = makeModel(), SAMPLE_DATASET = makeDataset();

  it('builds CSV/JSON/CLI exports, revokes Blob URLs cleanly, and drives CheckpointCli & Run page export integration', async () => {
    const rows = buildRunMetricsCsvRows(SAMPLE_EPOCHS);
    expect(rows).toHaveLength(2);
    expect(rows[0]).toEqual([1, 12.4, 1.2, 0.8, 1.0, 3.0, 0.55, 0.31, 0.62, 0.58, 0.35]);
    const perClass = buildLatestPerClass(SAMPLE_EPOCHS, ['bolt', '=nut']);
    expect(perClass.map((r) => r.name)).toEqual(['=nut', 'bolt']);
    expect(perClass[0]!.delta_prev).toBeCloseTo(0.274, 5);
    expect(perClass[1]!.delta_prev).toBeCloseTo(0.13, 5);

    const payload = buildRunMetricsJson({ ...SAMPLE_RUN, config: { ...SAMPLE_RUN.config, seed: 2 ** 53 } }, SAMPLE_EPOCHS, ['bolt', '=nut'], 'fasteners', '2026-11-27T00:00:00.000Z');
    expect([payload.exported_at, 'seed' in payload.config, payload.epochs.length, payload.latest_per_class.length, payload.run.dataset_name]).toEqual(['2026-11-27T00:00:00.000Z', false, 2, 2, 'fasteners']);

    vi.useFakeTimers();
    const dl = mockDownloads('blob:run-export/');
    expect([downloadRunMetricsCsv(SAMPLE_RUN, SAMPLE_EPOCHS), downloadRunPerClassCsv(SAMPLE_RUN, SAMPLE_EPOCHS, ['bolt', '=nut']), downloadRunMetricsJson(SAMPLE_RUN, SAMPLE_EPOCHS, ['bolt', '=nut'], 'fasteners')]).toEqual([true, true, true]);
    expect(dl.clicked.map((c) => c.download)).toEqual(['fasteners-s-metrics.csv', 'fasteners-s-per-class.csv', 'fasteners-s-metrics.json']);
    const csvText = await dl.textOf('fasteners-s-metrics.csv');
    expect(csvText).toContain('epoch,duration_s,train_box_loss');
    expect(csvText).toContain('2,11.8,0.9,0.5,0.8,2.2,0.78,0.512');
    expect(await dl.textOf('fasteners-s-per-class.csv')).toContain("1,'=nut,0.544");
    const jsonObj = JSON.parse(await dl.textOf('fasteners-s-metrics.json')) as { run: { id: string }; epochs: unknown[] };
    expect([jsonObj.run.id, jsonObj.epochs.length]).toEqual(['run_exp1', 2]);
    expect(dl.revoked).toEqual([]);
    vi.advanceTimersByTime(1000);
    expect(dl.revoked).toEqual(['blob:run-export/0', 'blob:run-export/1', 'blob:run-export/2']);
    expect(vi.getTimerCount()).toBe(0);

    expect(buildCheckpointCli({ ...SAMPLE_RUN, model_id: null }, undefined, SAMPLE_DATASET)).toBeNull();
    const withPaths = buildCheckpointCli(SAMPLE_RUN, SAMPLE_MODEL, SAMPLE_DATASET, null)!;
    expect(withPaths.val).toBe("folo val --model 'D:/O''Brien/models/fasteners-s best.folo' --data 'D:/my data/fasteners'");
    expect(withPaths.predict).toBe("folo predict --model 'D:/O''Brien/models/fasteners-s best.folo' <images>");
    expect([withPaths.modelPlaceholder, withPaths.dataPlaceholder]).toEqual([null, null]);
    const dashPaths = buildCheckpointCli(SAMPLE_RUN, { ...SAMPLE_MODEL, path: '-weird.folo' }, { ...SAMPLE_DATASET, path: '-data dir' }, { datasetId: 'ds_fasteners', datasetName: 'fasteners', split: 'train', fallback: null })!;
    expect(dashPaths.val).toBe("folo val --model=-weird.folo '--data=-data dir' --split train");
    const noPaths = buildCheckpointCli(SAMPLE_RUN, undefined, undefined, null)!;
    expect(noPaths.val).toContain('--model <path to fasteners-s-best.folo>');
    expect(noPaths.val).toContain('--data <path to ds_fasteners>');
    expect(noPaths.val).not.toContain('m_fast_s');
    expect([noPaths.modelPlaceholder, noPaths.dataPlaceholder]).toEqual(['fasteners-s-best.folo', 'ds_fasteners']);

    resetSubcase();
    let { target } = mountRunView(() => <CheckpointCli bundle={withPaths} />);
    const toggle = target.querySelector<HTMLButtonElement>('.ckpt-toggle')!;
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    toggle.click(); flushSync();
    expect([toggle.getAttribute('aria-expanded'), target.querySelector('pre.line')?.textContent]).toEqual(['true', withPaths.val]);
    const write = stubClipboard();
    findControl(target, 'Copy command').click(); await Promise.resolve();
    expect(write).toHaveBeenCalledWith(withPaths.val);
    findControl(target, 'Predict').click(); flushSync();
    expect(target.querySelector('pre.line')?.textContent).toBe(withPaths.predict);

    ({ target } = mountRunView(() => <CheckpointCli bundle={noPaths} />));
    target.querySelector<HTMLButtonElement>('.ckpt-toggle')!.click(); flushSync();
    findControl(target, 'Predict').click(); flushSync();
    const hint = target.querySelector('.ckpt-hint')?.textContent ?? '';
    expect([hint.includes('<path to fasteners-s-best.folo>'), hint.includes('<images>')]).toEqual([true, true]);

    resetSubcase();
    const api = new MockApi('normal', 0);
    const done = (await api.runs()).find((r) => r.status === 'completed' && r.model_id)!;
    ({ target } = openRoute(`/runs/${done.id}`, () => <RunPage />, { api, syncHistory: false }));
    await until(() => target.querySelector('#per-class table') && target.querySelector('[data-checkpoint-cli]'), 'completed run');
    findControl(target.querySelector('#per-class')!, 'Export run metrics').click(); flushSync();
    expect(qa('#per-class [role="menuitem"]', target).map(textOf)).toEqual(['Export metrics (CSV)', 'Export per-class AP (CSV)', 'Export metrics (JSON)']);
    target.querySelector<HTMLButtonElement>('[data-checkpoint-cli] .ckpt-toggle')!.click(); flushSync();
    expect(target.querySelector('[data-checkpoint-cli] pre.line')?.textContent).toContain('folo val --model');

    resetSubcase();
    const api2 = new MockApi('normal', 0);
    const baseRun = (await api2.runs()).find((r) => r.status === 'running')!;
    let currentRun: Run = { ...baseRun, status: 'running', epoch: 1, finished: null, model_id: null };
    let emitStatus: ((ev: { status: Run['status']; error: string | null }) => void) | undefined;
    const realRun = api2.run.bind(api2), realEvents = api2.runEvents.bind(api2);
    vi.spyOn(api2, 'run').mockImplementation(async (id) => (id === baseRun.id ? { ...currentRun } : realRun(id)));
    vi.spyOn(api2, 'runEvents').mockImplementation((id, h) => { if (id === baseRun.id) emitStatus = h.status; return realEvents(id, h); });
    const dlLive = mockDownloads('blob:live-transition/');
    ({ target } = openRoute(`/runs/${baseRun.id}`, () => <RunPage />, { api: api2, syncHistory: false }));
    await until(() => target.querySelector('#per-class button[aria-label="Export run metrics"]'), 'live export button');
    currentRun = { ...currentRun, status: 'completed', epoch: 2, finished: '2026-11-27T01:00:00Z', model_id: 'm_completed_best', best: { epoch: 2, map50_95: 0.654 } };
    emitStatus?.({ status: 'completed', error: null });
    await until(() => target.querySelector('a[href="#/models/m_completed_best"]'), 'completed run refresh');
    findControl(target.querySelector('#per-class')!, 'Export run metrics').click(); flushSync();
    findControl(target.querySelector('#per-class')!, 'Export metrics (JSON)').click();
    expect(dlLive.created).toHaveLength(1);
    const exported = JSON.parse(await dlLive.textOf(`${currentRun.name}-metrics.json`)) as { run: { status: string; finished: string | null; model_id: string | null; best: { map50_95: number } | null } };
    expect(exported.run).toMatchObject({ status: 'completed', finished: '2026-11-27T01:00:00Z', model_id: 'm_completed_best', best: { map50_95: 0.654 } });
  });

  it('builds Compare CSV/Markdown reports and wires CompareTable export actions preserving header Menu identity', async () => {
    const api = setupHub('normal');
    const allRuns = (await api.runs()).filter((r) => r.status === 'completed');
    const datasets = await api.datasets();
    const rA: Run = { ...allRuns[0]!, id: 'run_aaaa', name: '=run|alpha' };
    const rB: Run = { ...allRuns[1]!, id: 'run_bbbb', name: '=run|alpha' };
    const metrics = new Map([[rA.id, await api.runMetrics(allRuns[0]!.id)], [rB.id, await api.runMetrics(allRuns[1]!.id)]]);

    expect(orderedRunsForExport([rA, rB], rB.id).map((r) => r.id)).toEqual(['run_bbbb', 'run_aaaa']);
    expect(runExportLabel(rA, [rA, rB])).toBe('=run|alpha (aaaa)');
    const sameData = rA.config.dataset_id === rB.config.dataset_id;
    const input = { chosen: [rA, rB], baselineId: rB.id, datasets, metrics, sameData, startOf: () => null };
    const csvObj = buildRunCompareCsv(input);
    expect(csvObj.headers).toEqual(['section', 'measure', 'differs', '=run|alpha (bbbb) (baseline)', '=run|alpha (aaaa)']);
    const csvText = toCsv(csvObj.headers, csvObj.rows);
    expect(csvText).toContain("'=run|alpha (bbbb) (baseline)");
    expect(csvText).toContain('result,Best mAP50-95,');
    expect(csvText).toContain('setting,Model,');
    expect(csvText).toContain('setting,Seed,');
    expect(csvText).toContain('result,Epochs,');
    expect(csvText).toContain('result,Duration,');
    const queued = input.chosen.map((r) => ({ ...r, started: null }));
    expect(buildRunCompareCsv({ ...input, chosen: queued }).rows.find((row) => row[1] === 'Duration')?.slice(3)).toEqual(queued.map(() => null));

    const md = buildRunCompareMarkdown(input);
    expect(md).toContain('# Run comparison');
    expect(md).toContain('baseline: **=run\\|alpha (bbbb)**');
    expect(md).toContain('## Results');
    expect(md).toContain('| Best mAP50-95 |');
    if (!sameData) expect(md).toContain('> ');

    const closeA: Run = { ...rA, id: 'run_c1', name: 'close-a', best: { epoch: 10, map50_95: 0.50001 } };
    const closeB: Run = { ...rB, id: 'run_c2', name: 'close-b', best: { epoch: 10, map50_95: 0.50002 } };
    expect(buildRunCompareCsv({ ...input, chosen: [closeA, closeB], baselineId: closeA.id }).rows.find((row) => row[1] === 'Best mAP50-95')).toEqual(['result', 'Best mAP50-95', 'yes', 0.50001, 0.50002]);

    resetSubcase();
    const api2 = setupHub('normal');
    const runs = (await api2.runs()).filter((r) => r.status === 'completed').slice(0, 3);
    const { target } = openRoute(`/runs/compare?ids=${runs.slice(0, 2).map((r) => r.id).join(',')}`, () => <RunCompare />, { api: api2, syncHistory: false });
    const copyBtn = await until(() => target.querySelector<HTMLButtonElement>('[data-run-compare-copy-md]'), 'export actions');
    const csvBtn = q<HTMLButtonElement>('[data-run-compare-download-csv]', target)!;
    const headerMenuBtn = q<HTMLButtonElement>('button[aria-label="Export run comparison"]', target);
    expect(headerMenuBtn).not.toBeNull();

    router.go(`/runs/compare?ids=${runs.map((r) => r.id).join(',')}`, { replace: true }); flushSync();
    await until(() => qa('.chip', target).length === 3, 'three runs');
    expect(target.querySelector('button[aria-label="Export run comparison"]')).toBe(headerMenuBtn);

    const writeText = stubClipboard();
    const dl = mockDownloads('blob:compare-export/');
    click(copyBtn);
    await until(() => copyBtn.textContent?.includes('Copied'), 'Copied button state');
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText.mock.calls[0]![0]).toContain(`baseline: **${runs[0]!.name}**`);

    click(q<HTMLButtonElement>(`#cmp-table button[aria-label="Swap baseline to ${runs[1]!.name}"]`, target)!);
    click(csvBtn);
    expect(dl.clicked).toHaveLength(1);
    expect(dl.created).toHaveLength(1);
    expect(pendingBlobRevokeCount()).toBe(1);
    expect(await dl.clicked[0]!.blob.text()).toContain(`${runs[1]!.name} (baseline)`);
    revokePendingBlobUrls();

    router.go(`/runs/compare?ids=${runs[0]!.id}`, { replace: true }); flushSync();
    await until(() => qa('.chip', target).length === 1, 'one run');
    expect(target.querySelector('button[aria-label="Export run comparison"]')).toBeNull();
  });
});
