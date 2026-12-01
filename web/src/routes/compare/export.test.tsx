// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { describe, expect, it } from 'vitest';
import type { Run } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { captureDownloads, click, q, qa, stubClipboard, until, useModelDom } from '../model/testHelpers';
import RunCompare from '../RunCompare';
import { buildRunCompareCsv, buildRunCompareMarkdown, orderedRunsForExport, runExportLabel } from './export';

const env = useModelDom();

describe('compare/export (RunCompare CSV & Markdown)', () => {
  it('builds formula-safe RFC-4180 CSV and escaped GFM Markdown respecting baseline ordering, duplicate names, and dataset caveat', async () => {
    const allRuns = (await env.api.runs()).filter((r) => r.status === 'completed');
    const datasets = await env.api.datasets();
    const rA: Run = { ...allRuns[0]!, id: 'run_aaaa', name: '=run|alpha' };
    const rB: Run = { ...allRuns[1]!, id: 'run_bbbb', name: '=run|alpha' };
    const metrics = new Map([[rA.id, await env.api.runMetrics(allRuns[0]!.id)], [rB.id, await env.api.runMetrics(allRuns[1]!.id)]]);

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

    const md = buildRunCompareMarkdown(input);
    expect(md).toContain('# Run comparison');
    expect(md).toContain('baseline: **=run\\|alpha (bbbb)**');
    expect(md).toContain('## Results');
    expect(md).toContain('| Best mAP50-95 |');
    if (!sameData) expect(md).toContain('> ');

    const closeA: Run = { ...rA, id: 'run_c1', name: 'close-a', best: { epoch: 10, map50_95: 0.50001 } };
    const closeB: Run = { ...rB, id: 'run_c2', name: 'close-b', best: { epoch: 10, map50_95: 0.50002 } };
    const closeCsv = buildRunCompareCsv({ ...input, chosen: [closeA, closeB], baselineId: closeA.id });
    expect(closeCsv.rows.find((row) => row[1] === 'Best mAP50-95')).toEqual(['result', 'Best mAP50-95', 'yes', 0.50001, 0.50002]);
  });

  it('wires Copy Markdown and Download CSV in CompareTable, preserves header Menu DOM across refreshes, and updates when baseline swaps', async () => {
    const runs = (await env.api.runs()).filter((r) => r.status === 'completed').slice(0, 3);
    router.route = parse(`#/runs/compare?ids=${runs.slice(0, 2).map((r) => r.id).join(',')}`);
    env.mount(() => <RunCompare />);

    const copyBtn = await until(() => env.target.querySelector<HTMLButtonElement>('[data-run-compare-copy-md]'), 'export actions');
    const csvBtn = q<HTMLButtonElement>('[data-run-compare-download-csv]', env.target);
    const headerMenuBtn = q<HTMLButtonElement>('button[aria-label="Export run comparison"]', env.target);
    expect(headerMenuBtn).not.toBeNull();

    // Adding a 3rd run while staying >= 2 must NOT remount the header Export menu button.
    router.go(`/runs/compare?ids=${runs.map((r) => r.id).join(',')}`, { replace: true });
    flushSync();
    await until(() => qa('.chip', env.target).length === 3, 'three runs');
    expect(env.target.querySelector('button[aria-label="Export run comparison"]')).toBe(headerMenuBtn);

    const writeText = stubClipboard(env);
    const dl = captureDownloads(env);

    click(copyBtn);
    await until(() => copyBtn.textContent?.includes('Copied'), 'Copied button state');
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText.mock.calls[0]![0]).toContain(`baseline: **${runs[0]!.name}**`);

    click(q<HTMLButtonElement>(`#cmp-table button[aria-label="Make ${runs[1]!.name} the baseline"]`, env.target));
    click(csvBtn);
    expect(dl.files).toHaveLength(1);
    expect(pendingBlobRevokeCount()).toBe(1);
    expect(await dl.files[0]!.blob.text()).toContain(`${runs[1]!.name} (baseline)`);
    revokePendingBlobUrls();

    router.go(`/runs/compare?ids=${runs[0]!.id}`, { replace: true });
    flushSync();
    await until(() => qa('.chip', env.target).length === 1, 'one run');
    expect(env.target.querySelector('button[aria-label="Export run comparison"]')).toBeNull();
  });
});
