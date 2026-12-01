// @vitest-environment happy-dom
// Tests for `folo bench compare` CLI regression-gate builder (`cli.ts`) and collapsible `CompareCli` inside `BenchCompare`.
import { flush as flushSync } from 'fw';
import { describe, expect, it } from 'vitest';
import { hub } from '$lib/api/index';
import { prefs } from '$lib/prefs';
import BenchCompare from '../../BenchCompare';
import { pickOption, radio, settle, stubClipboard, typeInput, useBenchDom } from '../testHelpers';
import { buildBenchCompareCli, parseMinDelta } from './cli';

const env = useBenchDom();

describe('buildBenchCompareCli & parseMinDelta', () => {
  const BASE = { benchId: 'bn_3c90', baselineId: 'be_a1', candidateId: 'be_b2' };

  it.each<[string, Parameters<typeof buildBenchCompareCli>[0], { line: string; argv?: string[]; error?: RegExp | null }]>([
    ['default table', BASE, { argv: ['bench', 'compare', 'bn_3c90', 'be_a1', 'be_b2'], line: 'folo bench compare bn_3c90 be_a1 be_b2' }],
    [
      'markdown + failOnRegression',
      { ...BASE, format: 'markdown', failOnRegression: true },
      { argv: ['bench', 'compare', 'bn_3c90', 'be_a1', 'be_b2', '--format', 'markdown', '--fail-on-regression'], line: 'folo bench compare bn_3c90 be_a1 be_b2 --format markdown --fail-on-regression' },
    ],
    [
      'csv + negative minDelta with =',
      { ...BASE, format: 'csv', failOnRegression: true, minDelta: '-0.5' },
      {
        argv: ['bench', 'compare', 'bn_3c90', 'be_a1', 'be_b2', '--format', 'csv', '--fail-on-regression', '--min-delta=-0.5'],
        line: 'folo bench compare bn_3c90 be_a1 be_b2 --format csv --fail-on-regression --min-delta=-0.5',
      },
    ],
    ['positive minDelta as two tokens', { ...BASE, failOnRegression: true, minDelta: '1.25' }, { line: 'folo bench compare bn_3c90 be_a1 be_b2 --fail-on-regression --min-delta 1.25' }],
    [
      'quotes unsafe chars for PowerShell',
      { benchId: "bn O'Brien", baselineId: 'be$1', candidateId: 'be;2', failOnRegression: true, minDelta: '0.25' },
      { line: "folo bench compare 'bn O''Brien' 'be$1' 'be;2' --fail-on-regression --min-delta 0.25" },
    ],
    [
      'guards dash-prefixed positionals with --',
      { benchId: '-bn', baselineId: 'be_1', candidateId: 'be_2', format: 'markdown', serverUrl: 'http://gpu-box:7878' },
      {
        argv: ['bench', 'compare', '--format', 'markdown', '--server', 'http://gpu-box:7878', '--', '-bn', 'be_1', 'be_2'],
        line: 'folo bench compare --format markdown --server http://gpu-box:7878 -- -bn be_1 be_2',
      },
    ],
    ['rejects non-finite minDelta', { benchId: 'bn_1', baselineId: 'be_1', candidateId: 'be_2', failOnRegression: true, minDelta: 'nope' }, { line: '', error: /finite/i }],
    ['ignores stale minDelta when gate is off', { benchId: 'bn_1', baselineId: 'be_1', candidateId: 'be_2', failOnRegression: false, minDelta: 'nope' }, { line: 'folo bench compare bn_1 be_1 be_2' }],
  ])('builds CLI command: %s', (_label, input, expected) => {
    const out = buildBenchCompareCli(input);
    if (expected.error) expect(out.minDeltaError).toMatch(expected.error);
    else {
      expect(out.minDeltaError).toBeNull();
      expect(out.line).toBe(expected.line);
      if (expected.argv) expect(out.argv).toEqual(expected.argv);
    }
  });

  it('normalizes -0 in parseMinDelta', () => {
    expect(parseMinDelta('-0')).toEqual({ value: 0, error: null });
  });
});

describe('CompareCli inside BenchCompare', () => {
  it('supports candidate selection for >2 entries, baseline swap sync, format/gate toggles, validation, and copy', async () => {
    const [e0, e1, e2] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await env.page(BenchCompare, `/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 20);

    const toggle = env.target.querySelector<HTMLButtonElement>('[data-compare-cli-toggle]')!;
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    toggle.click();
    flushSync();
    expect(toggle.getAttribute('aria-expanded')).toBe('true');

    const root = env.target.querySelector<HTMLElement>('[data-bench-compare-cli]')!;
    const cmdText = () => root.querySelector('code')?.textContent?.trim() ?? '';
    expect(cmdText()).toBe(`folo bench compare bn_3c90 ${e0!.id} ${e1!.id} --fail-on-regression`);

    pickOption(root.querySelector<HTMLSelectElement>('select')!, e2!.id);
    expect(cmdText()).toBe(`folo bench compare bn_3c90 ${e0!.id} ${e2!.id} --fail-on-regression`);

    radio(/^Markdown$/, root)!.click();
    flushSync();
    const deltaInput = root.querySelector<HTMLInputElement>('[data-compare-cli-min-delta]')!;
    typeInput(deltaInput, '-0.5');
    const expectedMd = `folo bench compare bn_3c90 ${e0!.id} ${e2!.id} --format markdown --fail-on-regression --min-delta=-0.5`;
    expect(cmdText()).toBe(expectedMd);

    const { writeText } = stubClipboard(env);
    root.querySelector<HTMLButtonElement>('button[aria-label="Copy command"]')!.click();
    await Promise.resolve();
    expect(writeText).toHaveBeenCalledWith(expectedMd);

    typeInput(deltaInput, 'abc');
    expect(root.querySelector('[role="alert"]')?.textContent).toMatch(/finite/i);
    expect(root.querySelector('code')).toBeNull();

    const failBox = root.querySelector<HTMLInputElement>('[data-compare-cli-fail]')!;
    failBox.checked = false;
    failBox.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(root.querySelector('[role="alert"]')).toBeNull();
    expect(cmdText()).toBe(`folo bench compare bn_3c90 ${e0!.id} ${e2!.id} --format markdown`);

    const swapButtons = [...env.target.querySelectorAll<HTMLButtonElement>('button.swap')];
    (swapButtons.find((b) => b.getAttribute('aria-label')?.includes(e2!.name)) ?? swapButtons.at(-1)!).click();
    flushSync();
    expect(cmdText()).not.toContain(`${e2!.id} ${e2!.id}`);
    expect(cmdText()).toMatch(/^folo bench compare bn_3c90 be_\w+ be_\w+ --format markdown$/);

    const prevServer = prefs.serverUrl;
    env.onCleanup(() => (prefs.serverUrl = prevServer));
    prefs.serverUrl = 'http://gpu-box:7878';
    flushSync();
    await settle(1);
    expect(cmdText()).toContain('--server http://gpu-box:7878');
    expect(root.textContent).toContain('FOLO_TOKEN');
  });
});
