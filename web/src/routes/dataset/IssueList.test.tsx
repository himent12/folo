// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import type { DatasetIssue, DatasetIssuesQuery } from '$lib/api/types';
import IssueList, { issueAuditTag, issueCaption, kindLabel, loadIssues, loadKinds } from './IssueList';
import { click, q, qa, until, useDatasetDom } from './testHelpers';

describe('issues helpers', () => {
  const all: DatasetIssue[] = [
    ...Array.from({ length: 1500 }, (_, i): DatasetIssue => ({ kind: 'empty_image', severity: 'info', file: `images/train/${String(i).padStart(6, '0')}.png`, line: null, message: 'no boxes' })),
    { kind: 'broken_label', severity: 'error', file: 'labels/val/000002.txt', line: 3, message: 'bad' },
    { kind: 'class_overflow', severity: 'error', file: 'labels/val/000001.txt', line: 1, message: 'bad' },
  ];
  const oldApi = {
    async datasetIssues(_id: string, q: DatasetIssuesQuery) {
      const m = all.filter((i) => !q.kind || i.kind === q.kind);
      const off = q.offset ?? 0;
      return { total: m.length, issues: m.slice(off, off + Math.min(1000, q.limit ?? 100)) };
    },
  };

  it('pages through legacy servers, caps results, and merges selected kinds in dataset order', async () => {
    const err = await loadIssues(oldApi, 'ds', 'error');
    expect([err.total, err.counts, err.byKind, err.list.map((i) => i.file)]).toEqual([
      2, undefined, { broken_label: 1, class_overflow: 1 }, ['labels/val/000001.txt', 'labels/val/000002.txt'],
    ]);
    const capped = await loadIssues(oldApi, 'ds', 'info', 1200);
    expect([capped.total, capped.list.length]).toEqual([1500, 1200]);

    const withImage = {
      async datasetIssues(id: string, q: DatasetIssuesQuery) {
        return q.kind === 'corrupt_image'
          ? { total: 1, issues: [{ kind: 'corrupt_image' as const, severity: 'error' as const, file: 'images/fake.jpg', line: null, message: 'cannot decode' }] }
          : oldApi.datasetIssues(id, q);
      },
    };
    const sub = await loadKinds(withImage, 'ds', 'error', ['broken_label', 'class_overflow']);
    expect([sub.total, sub.list.map((i) => i.kind), sub.byKind]).toEqual([2, ['class_overflow', 'broken_label'], { broken_label: 1, class_overflow: 1 }]);
  });

  it('queries modern servers with ?severity= and ?kind= and passes counts through', async () => {
    const issues: DatasetIssue[] = [
      { kind: 'broken_label', severity: 'error', file: 'labels/a.txt', line: 3, message: 'bad', fix: 'delete line 3' },
      { kind: 'clipped_box', severity: 'warning', file: 'labels/b.txt', line: 1, message: 'clipped', fix: 'clip the box on line 1 to the image' },
      { kind: 'duplicate_image', severity: 'warning', file: 'images/c.png', line: null, message: 'same bytes as images/a.png', fix: 'remove this copy' },
      { kind: 'empty_image', severity: 'info', file: 'images/d.png', line: null, message: 'no boxes' },
    ];
    const counts = { error: 1, warning: 2, info: 1, by_kind: { broken_label: 1, clipped_box: 1, duplicate_image: 1, empty_image: 1 } };
    const queries: DatasetIssuesQuery[] = [];
    const server = {
      async datasetIssues(_id: string, q: DatasetIssuesQuery) {
        queries.push(q);
        const m = issues.filter((i) => (!q.kind || i.kind === q.kind) && (!q.severity || i.severity === q.severity));
        return { total: m.length, issues: m.slice(q.offset ?? 0), counts };
      },
    };

    const w = await loadIssues(server, 'ds', 'warning');
    expect([queries, w.total, w.list.map((i) => i.fix), w.counts, w.byKind]).toEqual([
      [{ severity: 'warning', offset: 0, limit: 1000 }], 2, ['remove this copy', 'clip the box on line 1 to the image'], counts, { clipped_box: 1, duplicate_image: 1 },
    ]);
    queries.length = 0;
    const clipped = await loadIssues(server, 'ds', 'warning', 2000, undefined, 'clipped_box');
    expect([queries, clipped.list.length, clipped.byKind]).toEqual([[{ kind: 'clipped_box', offset: 0, limit: 1000 }], 1, { clipped_box: 1, duplicate_image: 1 }]);
  });

  it('formats captions, audit tags, and known/unknown kind labels', () => {
    expect(issueCaption('error', 3)).toBe('3 errors: these files are left out of training until fixed.');
    expect(issueCaption('warning', 1)).toBe('1 warning: training still uses these files.');
    expect(issueCaption('warning', 2, 'clipped_box')).toBe('2 clipped box warnings: training still uses these files.');
    expect(issueCaption('info', 1200)).toBe('1,200 notes: nothing to fix.');
    expect(issueCaption('error', 0)).toBeNull();

    for (const [issue, want] of [
      [{ kind: 'duplicate_image', message: 'perceptual split leakage (train, val, dHash max distance 4): near-duplicate of images/train/01.jpg' }, 'Perceptual leakage'],
      [{ kind: 'duplicate_image', message: 'split leakage (train, val): same bytes as images/train/01.jpg' }, 'Split leakage'],
      [{ kind: 'duplicate_image', message: 'perceptual near-duplicate of images/train/01.jpg (dHash max distance 2)' }, 'Near-duplicate'],
      [{ kind: 'duplicate_image', message: 'same bytes as images/train/01.jpg' }, null],
      [{ kind: 'duplicate_image', message: 'same bytes as images/train/split leakage/perceptual_dhash.jpg' }, null],
      [{ kind: 'clipped_box', message: 'split leakage (train, val): comment' }, null],
    ] as const) {
      expect(issueAuditTag(issue as Pick<DatasetIssue, 'kind' | 'message'>)).toBe(want);
    }
    expect([kindLabel('duplicate_image'), kindLabel('near_duplicate_image'), kindLabel('toString')]).toEqual(['Duplicate image', 'Near duplicate image', 'ToString']);
  });
});

describe('IssueList component', () => {
  const env = useDatasetDom();
  const rows = () => qa('li', env.target);
  const radios = () => qa<HTMLButtonElement>('[role="radio"]', env.target);

  it('lists issues with fixes, filters by severity, falls back on legacy servers, and quotes PowerShell CLI paths', async () => {
    env.open(IssueList, { datasetId: 'ds_shapes_hard', path: 'D:/data/shapes-hard', severity: 'error' });
    await until(() => rows().length === 3, 'three errors');
    for (const li of rows()) expect(li.querySelector('.fix')?.textContent).toMatch(/delete line \d+$/);
    const sevCounts = await until(() => (radios()[0]?.querySelector('.meta') ? radios().map((b) => b.textContent?.replace(/\s+/g, '')) : null), 'counts');
    expect([sevCounts[0], sevCounts[1]]).toEqual(['Errors3', 'Warnings3']);
    expect(sevCounts[2]).toMatch(/^Notes\d+$/);
    expect(qa('select option', env.target).map((o) => o.textContent).slice(1)).toEqual(['Broken label · 1', 'Class out of range · 1', 'Box out of range · 1']);

    const read = vi.spyOn(env.api, 'datasetIssues');
    click(radios()[1]!);
    await until(() => rows().length === 3 && rows().every((li) => /clip|remove this copy/.test(li.querySelector('.fix')?.textContent ?? '')), 'warnings');
    expect(read.mock.calls[0]?.[1]).toEqual({ severity: 'warning', offset: 0, limit: 1000 });
    expect(q('.caption', env.target)?.textContent).toMatch(/^3 warnings/);

    click(radios()[2]!);
    await until(() => rows().length > 0 && rows()[0]?.querySelector('.msg')?.textContent === 'no boxes (a background image)', 'notes');
    expect(q('.fix', env.target)).toBeNull();

    // Legacy server without counts falls back to kind-by-kind reads.
    read.mockRestore();
    const real = env.api.datasetIssues.bind(env.api);
    const legacy = vi.spyOn(env.api, 'datasetIssues').mockImplementation(async (id, qObj) => {
      const { counts: _, ...older } = await real(id, qObj);
      return qObj.severity && !qObj.kind ? (({ counts: _c, ...o }) => o)(await real(id, {})) : older;
    });
    env.open(IssueList, { datasetId: 'ds_shapes_hard', path: 'D:/data/shapes-hard', severity: 'error' });
    await until(() => rows().length === 3, 'legacy errors');
    expect(legacy.mock.calls.some(([, qObj]) => qObj.kind === 'broken_label')).toBe(true);
    expect(radios()[0]?.querySelector('.meta')).toBeNull();
    expect(qa('select option', env.target)).toHaveLength(4);

    // PowerShell command quoting
    for (const [path, want] of [
      ["D:/O'Brien/data", "folo dataset check 'D:/O''Brien/data' --fix-dry-run --json"],
      ['D:/My Datasets/$shapes', "folo dataset check 'D:/My Datasets/$shapes' --fix-dry-run --json"],
      ['D:/data/shapes-hard', 'folo dataset check D:/data/shapes-hard --fix-dry-run --json'],
    ] as const) {
      env.open(IssueList, { datasetId: 'ds_shapes_hard', path, severity: 'error' });
      expect(q('pre code', env.target)?.textContent).toBe(want);
    }
  });
});
