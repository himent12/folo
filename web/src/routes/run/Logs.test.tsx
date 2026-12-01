// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import type { LogLine } from '$lib/api/types';
import Logs, { logPieces } from './Logs';
import { createDomEnv, findControl, makeLog, mockClipboard, normText, setInput } from './testHelpers';

const env = createDomEnv();
const line = (n: number, level: LogLine['level'] = 'info'): LogLine =>
  makeLog(`epoch ${n} done`, level, `2026-11-09T10:00:${String(n).padStart(2, '0')}Z`);

function mountLogs(lines: LogLine[], opts: { live?: boolean; earlier?: number } = {}) {
  const log = new AppendLog<LogLine>();
  log.push(...lines);
  const version = signal(0);
  env.mount(() => <Logs log={log} version={version.get()} live={opts.live ?? false} earlier={opts.earlier} />);
  const push = (...more: LogLine[]) => {
    log.push(...more);
    version.set(version.peek() + 1);
    flushSync();
  };
  return { log, version, push };
}

beforeEach(() => env.setup({ fakeTimers: true }));
afterEach(() => env.teardown());

describe('logPieces', () => {
  const words = (m: string) => logPieces(m).filter((p) => !p.space).map((p) => p.text);

  it('keeps metrics with values, flags with args, exact spacing, and marks only long pieces breakable', () => {
    expect(words('epoch 141/150  loss 2.221  mAP50 0.781  mAP50-95 0.588  21.4s')).toEqual(['epoch 141/150', 'loss 2.221', 'mAP50 0.781', 'mAP50-95 0.588', '21.4s']);
    expect(words('consider --workers 12')).toEqual(['consider', '--workers 12']);
    expect(words('run with --amp --batch 16')).toEqual(['run', 'with', '--amp', '--batch 16']);
    const msg = 'data loader stalled 140 ms waiting for decode workers (8 threads); consider --workers 12';
    expect(logPieces(msg).map((p) => p.text).join('')).toBe(msg);
    expect(logPieces('a  b').map((p) => p.text)).toEqual(['a', '  ', 'b']);
    const path = 'D:/folo/runs/fasteners-n/weights/best-epoch-150.folo';
    expect(logPieces(`saved ${path}`).find((p) => p.text === path)?.long).toBe(true);
    expect(logPieces('mAP50-95 0.588').every((p) => !p.long)).toBe(true);
  });
});

describe('Logs: announcements', () => {
  it('is silent by default, and announces new lines in batches once asked', async () => {
    const { push } = mountLogs([line(1)], { live: true });
    expect(env.target.querySelector('[role="log"]')!.getAttribute('aria-live')).toBe('off');
    const status = () => (flushSync(), env.target.querySelector('[role="status"]')!.textContent);
    const toggle = findControl(env.target, 'Announce new lines');
    expect(toggle.getAttribute('aria-pressed')).toBe('false');

    push(line(2));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(status()).toBe('');

    toggle.click();
    flushSync();
    expect(toggle.getAttribute('aria-pressed')).toBe('true');
    push(line(3), line(4), line(5, 'warn'));
    await vi.advanceTimersByTimeAsync(9_000);
    expect(status()).toBe('');
    await vi.advanceTimersByTimeAsync(1_000);
    expect(status()).toBe('3 new log lines. Latest: warn: epoch 5 done');

    push(line(6));
    await vi.advanceTimersByTimeAsync(10_000);
    expect(status()).toBe('epoch 6 done');

    toggle.click();
    flushSync();
    push(line(7));
    await vi.advanceTimersByTimeAsync(10_000);
    expect(status()).toBe('');
  });

  it('offers no toggle once the run is over', () => {
    mountLogs([line(1)]);
    expect(env.target.querySelector('button[aria-label="Announce new lines"]')).toBeNull();
    expect(env.target.querySelector('[role="log"]')?.getAttribute('aria-live')).toBe('off');
  });
});

describe('Logs: streaming', () => {
  const rows = () => [...env.target.querySelectorAll<HTMLElement>('.line')];
  const texts = () => rows().map((p) => p.querySelector('.m')!.textContent);
  const LEVELS: LogLine['level'][] = ['debug', 'info', 'info', 'info', 'warn', 'error'];
  const order = { debug: 0, info: 1, warn: 2, error: 3 } as const;

  it('adds one row per new line and drops one per trimmed line, preserving existing row nodes', () => {
    const initial = Array.from({ length: 600 }, (_, i) => makeLog(`line ${i}`, 'info', `t${i}`));
    const { log, version } = mountLogs(initial, { live: true });
    expect(rows().length).toBe(500);
    const kept = rows().slice(1);
    log.push(makeLog('line 600', 'info', 't600'));
    log.trimFront(1);
    version.set(1);
    flushSync();
    const now = rows();
    expect(now.length).toBe(500);
    expect(now.slice(0, 499)).toEqual(kept);
    expect(texts().at(-1)).toBe('line 600');
  });

  it('counts and filters by level identically to full scan through appends, trims and a replace', () => {
    let seed = 3;
    const rnd = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
    const { log, version } = mountLogs([], { live: true });
    let level: 'all' | 'warn' | 'error' = 'all';
    let n = 0;
    const option = (name: string) => findControl(env.target, new RegExp(`^${name}`), '[aria-label="Log level"] button, [aria-label="Log level"] [role="radio"]');
    for (let round = 0; round < 120; round++) {
      const add = 1 + Math.floor(rnd() * 60);
      for (let k = 0; k < add; k++, n++) log.push(makeLog(`line ${n}`, LEVELS[Math.floor(rnd() * LEVELS.length)]!, `t${n}`));
      if (log.length > 2000) log.trimFront(log.length - 2000);
      if (round === 80) log.replace(log.items.slice(100));
      version.set(round + 1);
      flushSync();
      if (round % 17 === 16) {
        level = (['warn', 'error', 'all'] as const)[Math.floor(round / 17) % 3]!;
        option(level === 'all' ? 'All' : level === 'warn' ? 'Warn' : 'Error').click();
        flushSync();
      }
      const min = level === 'all' ? 0 : order[level];
      expect(texts()).toEqual(log.items.filter((l) => order[l.level] >= min).slice(-500).map((l) => l.message));
      const warns = log.items.filter((l) => l.level === 'warn').length;
      const errors = log.items.filter((l) => l.level === 'error').length;
      expect(option('Warn').textContent?.replace('Warn', '').trim()).toBe(warns ? String(warns) : '');
      expect(option('Error').textContent?.replace('Error', '').trim()).toBe(errors ? String(errors) : '');
    }
  });
});

describe('Logs: truncation and earlier notice', () => {
  const open = (n: number, earlier = 0) => mountLogs(Array.from({ length: n }, (_, i) => makeLog(`epoch ${i + 1}`)), { earlier });
  const head = () => (env.target.querySelector('.earlier') ? normText(env.target.querySelector('.earlier')) : undefined);
  const count = () => env.target.querySelectorAll('.line').length;

  it('counts every line, reveals hidden held lines on click, and reports older lines in log.jsonl', () => {
    open(704);
    expect(env.target.textContent).toContain('704');
    expect(count()).toBe(500);
    expect(head()).toBe('204 lines earlier Show them');
    env.target.querySelector<HTMLButtonElement>('.earlier button')!.click();
    flushSync();
    expect(count()).toBe(704);
    expect(env.target.querySelector('.line')?.textContent).toContain('epoch 1');
    expect(head()).toBeUndefined();

    open(2000, 704);
    expect(env.target.querySelector('header, .head')?.textContent ?? env.target.textContent).toContain('2704');
    expect(head()).toBe('2,204 lines earlier Show 1,500 lines');
    env.target.querySelector<HTMLButtonElement>('.earlier button')!.click();
    flushSync();
    expect(head()).toBe("704 lines earlier are in the run folder's log.jsonl.");

    open(30);
    expect(head()).toBeUndefined();
  });

  it('counts errors among the lines Warn shows', () => {
    mountLogs(Array.from({ length: 550 }, (_, i) => makeLog(`w ${i}`, i % 5 === 0 ? 'error' : 'warn')));
    findControl(env.target, /^Warn/).click();
    flushSync();
    expect(count()).toBe(500);
    expect(head()).toBe('50 lines earlier Show them');
  });
});

describe('Logs: search, copy visible, static tokens, focus, and pin', () => {
  const searchEl = () => env.target.querySelector<HTMLInputElement>('input[aria-label="Search logs"]')!;

  it('filters by keyword, renders static long/short tokens, updates polite status, and handles truncated logs', () => {
    mountLogs([
      makeLog('epoch 1 loss=0.42', 'info', '2026-11-12T10:00:01Z'),
      makeLog('NaN gradient skipped', 'warn', '2026-11-12T10:00:02Z'),
      makeLog('CUDA out of memory', 'error', '2026-11-12T10:00:03Z'),
      makeLog('checkpoint saved to /very/long/path/that/exceeds/thirty/six/characters/checkpoint.folo', 'info', '2026-11-12T10:00:04Z'),
    ]);
    const words = [...env.target.querySelectorAll<HTMLElement>('.line .w')];
    expect(words.some((w) => w.classList.contains('long') && w.textContent?.includes('checkpoint.folo'))).toBe(true);
    expect(words.some((w) => !w.classList.contains('long') && w.textContent === 'saved')).toBe(true);

    setInput(searchEl(), 'MEMORY');
    expect([...env.target.querySelectorAll('.line .m')].map((el) => el.textContent)).toEqual(['CUDA out of memory']);
    expect(normText(env.target.querySelector('.matches'))).toBe('1 line');
    const liveStatus = env.target.querySelector<HTMLElement>('p[aria-live="polite"]')!;
    expect(liveStatus.textContent).toBe('1 line matches "MEMORY".');

    setInput(searchEl(), 'nonexistent-token');
    expect(env.target.querySelector('.empty')?.textContent).toContain('No log lines match "nonexistent-token"');
    expect(liveStatus.textContent).toBe('No log lines match "nonexistent-token".');
    const copyBtn = findControl(env.target, /Copy visible/);
    expect(copyBtn.disabled).toBe(true);

    setInput(searchEl(), '');
    expect(env.target.querySelectorAll('.line')).toHaveLength(4);
    expect(copyBtn.disabled).toBe(false);
    expect(liveStatus.textContent).toBe('');

    mountLogs([makeLog('epoch 10 done', 'info'), makeLog('lr drop', 'warn')], { earlier: 350 });
    setInput(searchEl(), 'lr');
    expect(env.target.querySelector('.earlier')?.textContent).toContain("350 lines earlier are in the run folder's log.jsonl");
    setInput(searchEl(), 'epoch 1');
    expect(env.target.querySelector('.earlier')?.textContent).toContain('Search covers the latest 2 lines');
    setInput(searchEl(), 'missing');
    expect(env.target.querySelector('.empty')?.textContent).toContain("350 lines earlier are in the run folder's log.jsonl");
  });

  it('updates polite search status when a matching line streams in and copies only visible filtered lines', async () => {
    const { push } = mountLogs([line(1)], { live: true });
    setInput(searchEl(), 'oom');
    const liveStatus = env.target.querySelector<HTMLElement>('p[aria-live="polite"]')!;
    expect(liveStatus.textContent).toBe('No log lines match "oom".');
    push(makeLog('CUDA OOM on step 4', 'error'));
    expect(liveStatus.textContent).toBe('1 line matches "oom".');

    const writeText = mockClipboard();
    mountLogs([makeLog('epoch 1 done', 'info'), makeLog('slow loader', 'warn'), makeLog('loader failed', 'error')]);
    setInput(searchEl(), 'loader');
    findControl(env.target, /Copy visible/).click();
    await Promise.resolve();
    expect(writeText).toHaveBeenCalledTimes(1);
    const copied = (writeText.mock.calls[0]![0] as string).split('\n');
    expect(copied).toHaveLength(2);
    expect(copied[0]).toContain('warn slow loader');
    expect(copied[1]).toContain('error loader failed');
  });

  it('pins to whole top line using inner.children without reading scrollHeight twice or calling querySelectorAll', () => {
    const { push } = mountLogs(Array.from({ length: 20 }, (_, i) => line(i)), { live: true });
    const boxEl = env.target.querySelector<HTMLDivElement>('.log')!;
    const rows = [...boxEl.querySelectorAll<HTMLElement>('.line')];
    rows.forEach((row, idx) => Object.defineProperty(row, 'offsetTop', { value: 8 + idx * 20, configurable: true }));

    let scrollHeightReads = 0;
    let tail = 0;
    Object.defineProperty(boxEl, 'clientHeight', { value: 110, configurable: true });
    Object.defineProperty(boxEl, 'scrollHeight', { get: () => (scrollHeightReads++, 8 + rows.length * 20 + 8 + tail), configurable: true });
    const origSetProp = boxEl.style.setProperty.bind(boxEl.style);
    vi.spyOn(boxEl.style, 'setProperty').mockImplementation((prop, val) => {
      if (prop === '--tail') tail = parseFloat(val ?? '0') || 0;
      origSetProp(prop, val);
    });
    const qsaSpy = vi.spyOn(boxEl, 'querySelectorAll');

    push(line(20));
    Object.defineProperty(boxEl.querySelectorAll<HTMLElement>('.line')[20]!, 'offsetTop', { value: 8 + 20 * 20, configurable: true });
    qsaSpy.mockClear();
    scrollHeightReads = 0;

    push(line(21));
    expect(qsaSpy).not.toHaveBeenCalled();
    expect(scrollHeightReads).toBe(1);
    expect(tail).toBe(14);
    expect(boxEl.scrollTop).toBe(320);
  });

  it('restores focus to log container on Clear filters click or when a live matching line unmounts it', () => {
    mountLogs([line(1, 'info'), line(2, 'warn')]);
    findControl(env.target, /^Error/, '[aria-label="Log level"] [role="radio"]').click();
    setInput(searchEl(), 'missing');
    findControl(env.target, 'Clear filters', '.empty button').click();
    flushSync();
    expect(searchEl().value).toBe('');
    expect(env.target.querySelector('.empty')).toBeNull();
    expect(env.target.querySelectorAll('.line')).toHaveLength(2);
    expect(document.activeElement).toBe(env.target.querySelector('.log'));

    const { push } = mountLogs([line(1, 'info')], { live: true });
    findControl(env.target, /^Error/, '[aria-label="Log level"] [role="radio"]').click();
    flushSync();
    const clearBtn = findControl(env.target, 'Clear filters', '.empty button');
    clearBtn.focus();
    clearBtn.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(document.activeElement).toBe(clearBtn);
    push(line(2, 'error'));
    expect(env.target.querySelector('.empty')).toBeNull();
    expect(document.activeElement).toBe(env.target.querySelector('.log'));
  });

  it('manages Follow button focus, search-narrowing resume, hidden clientHeight pause, and AppendLog switching', () => {
    const mockScroll = (boxEl: HTMLElement) => {
      const s = { scrollH: 800, clientH: 200 };
      Object.defineProperty(boxEl, 'scrollHeight', { get: () => s.scrollH, configurable: true });
      Object.defineProperty(boxEl, 'clientHeight', { get: () => s.clientH, configurable: true });
      const pause = () => {
        boxEl.scrollTop = 0;
        boxEl.dispatchEvent(new Event('scroll'));
        flushSync();
      };
      return { s, pause };
    };
    const lines40 = Array.from({ length: 40 }, (_, i) => line(i + 1));
    mountLogs([...lines40, makeLog('unique-needle', 'error')]);
    const boxEl = env.target.querySelector<HTMLDivElement>('.log')!;
    const { s, pause } = mockScroll(boxEl);
    pause();

    const followBtn = env.target.querySelector<HTMLButtonElement>('.jump button')!;
    followBtn.focus();
    followBtn.click();
    flushSync();
    expect(env.target.querySelector('.jump')).toBeNull();
    expect(document.activeElement).toBe(boxEl);

    pause();
    expect(env.target.querySelector('.jump button')).not.toBeNull();
    s.scrollH = 180;
    setInput(searchEl(), 'unique-needle');
    expect(env.target.querySelector('.jump')).toBeNull();

    const { push } = mountLogs(lines40, { live: true });
    const live = mockScroll(env.target.querySelector<HTMLDivElement>('.log')!);
    live.pause();
    live.s.clientH = live.s.scrollH = 0;
    push(line(41));
    expect(env.target.querySelector('.jump button')).not.toBeNull();

    const logA = new AppendLog<LogLine>();
    logA.push(makeLog('run A info', 'info'));
    const logB = new AppendLog<LogLine>();
    logB.push(makeLog('run B crash', 'error'));
    const active = signal(logA);
    env.mount(() => <Logs log={active.get()} version={0} live={false} />);
    expect(env.target.querySelector('.line .m')?.textContent).toBe('run A info');
    active.set(logB);
    flushSync();
    expect(env.target.querySelector('.line .m')?.textContent).toBe('run B crash');
    expect(findControl(env.target, /^Error/, '[aria-label="Log level"] [role="radio"]').textContent).toContain('1');
  });
});
