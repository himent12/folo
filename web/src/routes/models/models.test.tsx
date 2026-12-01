// @vitest-environment happy-dom
// Tests for Models list URL state and the Engine speed (`Versus`) comparison table + Markdown/CSV export.
import { tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { comparable, unlike, unlikeCondition, versusYolo26n } from '$lib/benchmarks';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import {
  btn, click, mountView, onTeardown, q, qa, setupHub, stubClipboard, stubDialogEnv, stubMatchMedia, teardownRoute, unmountViews, until,
} from '../routeTestHarness.testing';
import { DEFAULT_STATE, emptyFilterSummary, leftForModel, readState, returnQuery, writeState } from './state';
import Versus, { versusCsv, versusMarkdown } from './Versus';

afterEach(teardownRoute);

function captureDownloads() {
  const blobs = new Map<string, Blob>();
  const files: Array<{ filename: string; blob: Blob }> = [];
  const revoked: string[] = [];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => {
    const url = `blob:test/${blobs.size + 1}`;
    blobs.set(url, b as Blob);
    return url;
  });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => void revoked.push(u));
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    if (!this.hasAttribute('download')) return;
    const href = this.getAttribute('href') ?? '';
    const blob = blobs.get(href);
    if (!blob) throw new Error(`Missing blob for download href: ${href}`);
    files.push({ filename: this.download, blob });
  });
  onTeardown(() => {
    try { revokePendingBlobUrls(); } finally { createSpy.mockRestore(); revokeSpy.mockRestore(); clickSpy.mockRestore(); }
  });
  return { files, revoked, clickSpy };
}

describe('Models list URL state', () => {
  it('round-trips with defaults omitted, summarizes empty filters, and restores return query once', () => {
    const s = { group: '~published', sort: 'bytes', dir: 'asc', q: 'folo-n' } as const;
    const qs = writeState(s);
    expect(qs).toBe('group=%7Epublished&q=folo-n&sort=bytes&dir=asc');
    expect(readState(new URLSearchParams(qs))).toEqual(s);
    expect(writeState(DEFAULT_STATE)).toBe('');
    expect(readState(new URLSearchParams('sort=name'))).toEqual({ ...DEFAULT_STATE, sort: 'name', dir: 'asc' });
    expect(readState(new URLSearchParams('sort=bytes'))).toEqual({ ...DEFAULT_STATE, sort: 'bytes', dir: 'desc' });
    expect(readState(new URLSearchParams('group=%20%20&sort=unknown&dir=sideways'))).toEqual(DEFAULT_STATE);
    expect(readState(new URLSearchParams('group=%20~published%20&q=fo%0Alo'))).toEqual({ ...DEFAULT_STATE, group: '~published', q: 'folo' });

    for (const [state, label, want] of [
      [{ group: '~published', q: 'zebra' }, 'Published weights', 'No models in Published weights match "zebra".'],
      [{ group: 'ds_missing:val', q: 'zebra' }, null, 'No models match the selected group filter and "zebra".'],
      [{ group: '~imported', q: '' }, 'Imported', 'No models in Imported right now.'],
      [{ group: 'ds_missing:val', q: '' }, null, 'No models match the selected group filter.'],
      [{ group: 'all', q: 'zebra' }, undefined, 'No models match "zebra".'],
      [{ group: 'all', q: '' }, undefined, 'Try another dataset or search term.'],
    ] as const) expect(emptyFilterSummary(state, label)).toBe(want);

    leftForModel(7, 'group=~published&q=coco');
    expect(returnQuery(8, new URLSearchParams())).toBe('group=~published&q=coco');
    expect(returnQuery(8, new URLSearchParams())).toBeNull();
    leftForModel(7, 'q=coco');
    expect(returnQuery(9, new URLSearchParams())).toBeNull();
  });
});

describe('Engine speed table (Versus)', () => {
  it('ties headers to metrics, states winners only on like-for-like rows, opens methodology, and renders server measurements', async () => {
    stubDialogEnv();
    stubMatchMedia(false);
    const api = setupHub('normal');
    const { target } = mountView(() => <Versus />);
    const rows = qa('tbody tr', target);
    expect(rows).toHaveLength(versusYolo26n.length);
    rows.forEach((tr, i) => {
      const th = q('th[scope="row"]', tr)!;
      expect(th.textContent).toContain(versusYolo26n[i]!.metric);
      const cells = qa('td', tr);
      expect(cells.map((td) => target.querySelector(`#${(td.getAttribute('headers') ?? '').split(' ')[1]}`)?.textContent)).toEqual(['folo-n', 'YOLO26n', 'folo-n vs YOLO26n']);
      for (const td of cells) {
        const [rowId, colId] = (td.getAttribute('headers') ?? '').split(' ');
        expect([rowId, target.querySelector(`#${colId}`)?.getAttribute('scope')]).toEqual([th.id, 'col']);
      }
    });

    const leads = qa('tbody td.lead', target).map((td) => [...td.childNodes].map((n) => n.textContent?.replace(/\u00a0/g, ' ').trim()).filter(Boolean).join(' | '));
    versusYolo26n.forEach((v, i) => {
      if (!comparable(v)) expect(leads[i]).toBe(`— | ${unlike[v.metric]!.differs} | — ${unlikeCondition(unlike[v.metric]!)}`);
      else if (v.unit === 'MiB') expect(leads[i]).toMatch(/^\d+% (less|more) memory$/);
      else expect(leads[i]).toMatch(/^\d+\.\d\d× (faster|slower)$/);
    });
    qa('tbody tr.unlike', target).forEach((tr) => expect(tr.textContent).not.toMatch(/faster|slower|less memory|more memory/));

    const how = q<HTMLDetailsElement>('details.how', target)!;
    expect(how.open).toBe(false);
    click(q<HTMLButtonElement>('.legend button', target)!);
    await tick();
    expect(how.open).toBe(true);
    expect(document.activeElement).toBe(how.querySelector('summary'));

    const table = await api.throughput();
    unmountViews();
    const { target: t2 } = mountView(() => <Versus table={table} />);
    const groups = qa('table.vs tbody', t2);
    expect([groups.length, qa('tr', groups[0]!).length]).toEqual([2, versusYolo26n.length]);
    expect(qa('tr:not(.here-h)', groups[1]!).map((tr) => qa('td', tr).map((td) => td.lastChild?.textContent))).toEqual([
      ['5.90 ms', 'not run here', 'Measured here'], ['212 img/s', 'not run here', 'Measured here'],
    ]);
    for (const td of qa('td', groups[1]!)) expect(t2.querySelector(`#${td.getAttribute('headers')!.split(' ')[1]}`)?.getAttribute('scope')).toBe('col');
    unmountViews();
    const { target: t3 } = mountView(() => <Versus table={null} />);
    expect(qa('table.vs tbody', t3)).toHaveLength(1);
  });

  it('copies Markdown, downloads formula-safe CSV with exact click count, handles clipboard failure, and labels CPU servers', async () => {
    const api = setupHub('normal');
    const table = await api.throughput();
    const md = versusMarkdown(table);
    expect(md).toContain('| Measured | folo-n | YOLO26n | folo-n vs YOLO26n | Notes |');
    expect(md).toContain('GPU forward, batch 1 (ms)');
    expect(md).toContain('## Measured on this server');
    expect(md).toContain('5.90 ms');

    const csv = versusCsv(table);
    expect(csv.headers).toEqual(['source', 'device', 'metric', 'unit', 'folo_n', 'yolo26n', 'comparison', 'note']);
    expect([csv.rows.length, versusCsv(null).rows.length, csv.rows[0]![4], csv.rows[1]![4]]).toEqual([versusYolo26n.length + 2, versusYolo26n.length, 2.99, 1385]);
    expect([typeof csv.rows.at(-2)![4], typeof csv.rows.at(-1)![4]]).toEqual(['number', 'number']);

    const writeText = stubClipboard();
    const dl = captureDownloads();
    const { target } = mountView(() => <Versus table={table} />);
    const copyBtn = btn(target, 'Copy Markdown');
    click(copyBtn);
    await until(() => writeText.mock.calls.length === 1 && copyBtn.textContent?.includes('Copied'), 'Copied button');
    expect(writeText.mock.calls[0]![0]).toBe(md);

    click(btn(target, 'Download CSV'));
    expect(dl.clickSpy).toHaveBeenCalledTimes(1);
    expect(dl.files).toHaveLength(1);
    const csvText = await dl.files[0]!.blob.text();
    expect([csvText.includes('folo_n,yolo26n'), csvText.includes('1385,1454'), pendingBlobRevokeCount()]).toEqual([true, true, 1]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), dl.revoked]).toEqual([0, ['blob:test/1']]);

    const hostileTable = {
      ...table, device_name: '=CMD()|calc',
      inference: table.inference.map((r) => ({ ...r, measured_on: '=CMD()|calc' })),
      training: table.training.map((r) => ({ ...r, measured_on: '=CMD()|calc' })),
    };
    stubClipboard(async () => Promise.reject(new Error('denied')));
    unmountViews();
    const { target: tHostile } = mountView(() => <Versus table={hostileTable} />);
    click(btn(tHostile, 'Copy Markdown'));
    await until(() => toast.items.some((t) => t.title === 'Could not copy Markdown' && t.tone === 'error'), 'clipboard error toast');
    click(btn(tHostile, 'Download CSV'));
    expect(dl.clickSpy).toHaveBeenCalledTimes(2);
    expect(await dl.files[1]!.blob.text()).toContain("'=CMD()|calc");
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);

    const cpuTable = { ...table, device: 'cpu', device_name: 'Intel Core i7-14700KF', inference: table.inference.map((r) => ({ ...r, device: 'cpu', measured_on: 'Intel Core i7-14700KF' })), training: [] };
    expect([versusMarkdown(cpuTable).includes('CPU end to end, batch 1'), versusCsv(cpuTable).rows.at(-1)![2]]).toEqual([true, 'CPU end to end, batch 1']);
    unmountViews();
    const { target: tCpu } = mountView(() => <Versus table={cpuTable} />);
    expect(q('tbody.here', tCpu)!.textContent).toContain('CPU end to end, batch 1');
  });
});
