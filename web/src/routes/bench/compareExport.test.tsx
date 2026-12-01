// @vitest-environment happy-dom
// Tests for BenchCompare side-by-side CSV & Markdown export (overall score + axis deltas + per-stress-condition rows,
// strict GFM table/label escaping, disambiguated colliding headers, and SideBySide panel action buttons).
import { describe, expect, it } from 'vitest';
import { hub } from '$lib/api/index';
import type { Bench, BenchEntry } from '$lib/api/types';
import BenchCompare from '../BenchCompare';
import { entryLabels } from './compare/state';
import { compareExport, compareMarkdown } from './export';
import { captureDownloads, stubClipboard, useBenchDom, waitUntil } from './testHelpers';

const env = useBenchDom();

/** Splits a GFM table row into unescaped cell strings respecting backslash escapes. */
function splitGfmCells(line: string): string[] {
  const inner = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells: string[] = [];
  let cur = '';
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i]!;
    if (ch === '\\' && i + 1 < inner.length) cur += inner[++i]!;
    else if (ch === '|') {
      cells.push(cur.trim());
      cur = '';
    } else cur += ch;
  }
  return [...cells, cur.trim()];
}

describe('compareExport & compareMarkdown with stress conditions', () => {
  it('builds Markdown and CSV with overall score, axis deltas, per-stress-condition rows, stale delta suppression, and strict GFM escaping', async () => {
    const bench = (await hub.api.bench('bn_3c90')) as Bench;
    const done = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    const e0: BenchEntry = { ...done[0]!, name: 'foo\\|bar \\' };
    const e1: BenchEntry = { ...done[1]!, name: '`cand` A &amp; B [v2](https://x) *b*' };
    const rows = [
      { key: 'score', label: 'Score', values: [72.4, 78.9], fmt: (v: number) => v.toFixed(1), d: 1 },
      { key: 'accuracy', label: 'Accuracy · mAP50-95', values: [0.612, 0.654], fmt: (v: number) => v.toFixed(3), d: 3 },
      { key: 'robustness', label: 'Robustness', values: [0.8, Number.NaN], fmt: (v: number) => v.toFixed(2), d: 2 },
    ];
    const conditions = [
      { key: 'blur', name: 'Motion blur', values: [0.78, 0.86] },
      { key: 'low_light', name: 'Low light', values: [0.82, null] },
    ];
    const bestFn = (_k: string, vals: (number | null)[]) => (vals[1]! > vals[0]! ? new Set([1]) : new Set<number>());

    const payload = compareExport(bench, [e0, e1], rows, [false, false], bestFn, [{ text: 'cand ran 1 of 2 conditions.' }], [undefined, undefined], conditions);
    expect(payload.rows).toHaveLength(5);
    expect(payload.rows[0]).toEqual(['Score', 72.4, 78.9, 6.5]);
    expect(payload.rows[3]).toEqual(['Condition · Motion blur', 0.78, 0.86, 0.08]);
    expect(payload.rows[4]).toEqual(['Condition · Low light', 0.82, null, null]);
    const json = payload.json as { conditions: Array<{ values: Array<{ delta_printed: string | null }> }> };
    expect(json.conditions).toHaveLength(2);
    expect(json.conditions[0]!.values[1]!.delta_printed).toBe('+8 pp');
    expect(json.conditions[1]!.values[1]!.delta_printed).toBeNull();

    const md = compareMarkdown(bench, [e0, e1], rows, [false, false], bestFn, [{ text: 'cand ran 1 of 2 conditions.' }], conditions);
    expect(md).toContain(`# Benchmark comparison: ${bench.name}`);
    const tableLines = md.split('\n').filter((l) => l.startsWith('|'));
    expect(tableLines.length).toBeGreaterThanOrEqual(8);
    for (const line of tableLines) expect(splitGfmCells(line)).toHaveLength(4);
    const headerCells = splitGfmCells(tableLines[0]!);
    expect(headerCells[1]).toBe('foo\\|bar \\ (baseline)');
    expect(headerCells[2]).toBe('`cand` A &amp; B [v2](https://x) *b*');
    expect(tableLines[0]).toContain('foo\\\\\\|bar \\\\ (baseline)');
    expect(tableLines[0]).toContain('\\`cand\\` A \\&amp; B \\[v2\\](https://x) \\*b\\*');
    expect(md).toContain('| Score | 72.4 | **78.9** | +6.5 |');
    expect(md).toContain('| Robustness | 0.80 | — | — |');
    expect(md).toContain('## Stress conditions (accuracy kept)');
    expect(md).toContain('| Motion blur | 78% | 86% | +8 pp |');
    expect(md).toContain('| Low light | 82% | — | — |');

    const staleMd = compareMarkdown(bench, [e0, e1], rows, [false, true], () => new Set(), [], conditions);
    expect(staleMd).toContain('| Score | 72.4 | 78.9 | — |');
    expect(staleMd).toContain('| Motion blur | 78% | 86% | — |');
  });

  it('wires Copy Markdown and Download CSV buttons in SideBySide panel header on BenchCompare with disambiguated colliding headers', async () => {
    const dl = captureDownloads();
    const { written } = stubClipboard(env);
    const bench = await hub.api.bench('bn_3c90');
    const [e0, e1, e2] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await env.page(BenchCompare, `/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 20);

    const copyBtn = env.target.querySelector<HTMLButtonElement>('[data-compare-copy-md]')!;
    const csvBtn = env.target.querySelector<HTMLButtonElement>('[data-compare-download-csv]')!;
    copyBtn.click();
    await waitUntil(() => written.length > 0 && copyBtn.textContent?.trim() === 'Copied', 'clipboard write');
    expect(written[0]).toContain('## Score & axes');
    expect(written[0]).toContain('## Stress conditions (accuracy kept)');

    csvBtn.click();
    await waitUntil(() => dl.raw.length > 0, 'CSV download');
    const [csv] = await dl.read();
    expect(csv!.filename).toBe('benchmark-fasteners-val-compare.csv');
    expect(csv!.text).toContain('Score,');
    expect(csv!.text).toContain('Condition · ');
    const labels = entryLabels([e0!, e1!, e2!], [e0!, e1!, e2!].map((e) => e.fingerprint !== bench.fingerprint));
    expect(csv!.text).toContain(`${labels.get(e0!.id)!} (baseline)`);
    expect(csv!.text).toContain(labels.get(e1!.id)!);
  });
});
