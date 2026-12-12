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
  const blobs = new Map<string, Blob>(), files: { filename: string; blob: Blob }[] = [], revoked: string[] = [];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => { const u = `blob:test/${blobs.size + 1}`; blobs.set(u, b as Blob); return u; });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => void revoked.push(u));
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    if (!this.hasAttribute('download')) return;
    const href = this.getAttribute('href') ?? '', blob = blobs.get(href);
    if (!blob) throw new Error(`Missing blob for download href: ${href}`);
    files.push({ filename: this.download, blob });
  });
  onTeardown(() => { try { revokePendingBlobUrls(); } finally { createSpy.mockRestore(); revokeSpy.mockRestore(); clickSpy.mockRestore(); } });
  return { files, revoked, clickSpy };
}

describe('Models list URL state', () => {
  it('round-trips with defaults omitted, summarizes empty filters, and restores return query once', () => {
    const s = { group: '~published', sort: 'bytes', dir: 'asc', q: 'folo-n' } as const, qs = writeState(s);
    expect([qs, readState(new URLSearchParams(qs)), writeState(DEFAULT_STATE)]).toEqual(['group=%7Epublished&q=folo-n&sort=bytes&dir=asc', s, '']);
    for (const [raw, want] of [
      ['sort=name', { sort: 'name', dir: 'asc' }], ['sort=bytes', { sort: 'bytes', dir: 'desc' }],
      ['group=%20%20&sort=unknown&dir=sideways', {}], ['group=%20~published%20&q=fo%0Alo', { group: '~published', q: 'folo' }],
    ] as const) expect(readState(new URLSearchParams(raw))).toEqual({ ...DEFAULT_STATE, ...want });

    for (const [state, label, want] of [
      [{ group: '~published', q: 'zebra' }, 'Published weights', 'No models in Published weights match "zebra".'],
      [{ group: 'ds_missing:val', q: 'zebra' }, null, 'No models match the selected group filter and "zebra".'],
      [{ group: '~imported', q: '' }, 'Imported', 'No models in Imported right now.'],
      [{ group: 'ds_missing:val', q: '' }, null, 'No models match the selected group filter.'],
      [{ group: 'all', q: 'zebra' }, undefined, 'No models match "zebra".'],
      [{ group: 'all', q: '' }, undefined, 'Try another dataset or search term.'],
    ] as const) expect(emptyFilterSummary(state, label)).toBe(want);

    leftForModel(7, 'group=~published&q=coco');
    expect([returnQuery(8, new URLSearchParams()), returnQuery(8, new URLSearchParams())]).toEqual(['group=~published&q=coco', null]);
    leftForModel(7, 'q=coco');
    expect(returnQuery(9, new URLSearchParams())).toBeNull();
  });
});

describe('Engine speed table (Versus)', () => {
  it('ties headers to metrics, states winners only on like-for-like rows, opens methodology, and renders server measurements', async () => {
    stubDialogEnv(); stubMatchMedia(false);
    const api = setupHub('normal'), { target } = mountView(() => <Versus />);
    const rows = qa('tbody tr', target);
    expect(rows).toHaveLength(versusYolo26n.length);
    rows.forEach((tr, i) => {
      const th = q('th[scope="row"]', tr)!, cells = qa('td', tr);
      expect(th.textContent).toContain(versusYolo26n[i]!.metric);
      expect(cells.map((td) => target.querySelector(`#${(td.getAttribute('headers') ?? '').split(' ')[1]}`)?.textContent)).toEqual(['folo-n', 'YOLO26n', 'folo-n vs YOLO26n']);
      for (const td of cells) {
        const [rowId, colId] = (td.getAttribute('headers') ?? '').split(' ');
        expect([rowId, target.querySelector(`#${colId}`)?.getAttribute('scope')]).toEqual([th.id, 'col']);
      }
    });

    const leads = qa('tbody td.lead', target).map((td) => [...td.childNodes].map((n) => n.textContent?.replace(/\u00a0/g, ' ').trim()).filter(Boolean).join(' | '));
    versusYolo26n.forEach((v, i) => {
      if (!comparable(v)) expect(leads[i]).toBe(`— | ${unlike[v.metric]!.differs} | — ${unlikeCondition(unlike[v.metric]!)}`);
      else expect(leads[i]).toMatch(v.unit === 'MiB' ? /^\d+% (less|more) memory$/ : /^\d+\.\d\d× (faster|slower)$/);
    });
    qa('tbody tr.unlike', target).forEach((tr) => expect(tr.textContent).not.toMatch(/faster|slower|less memory|more memory/));

    const how = q<HTMLDetailsElement>('details.how', target)!;
    expect(how.open).toBe(false);
    click(q<HTMLButtonElement>('.legend button', target)!); await tick();
    expect([how.open, document.activeElement === how.querySelector('summary')]).toEqual([true, true]);

    const table = await api.throughput();
    unmountViews();
    const { target: t2 } = mountView(() => <Versus table={table} />), groups = qa('table.vs tbody', t2);
    expect([groups.length, qa('tr', groups[0]!).length]).toEqual([2, versusYolo26n.length]);
    expect(qa('tr:not(.here-h)', groups[1]!).map((tr) => qa('td', tr).map((td) => td.lastChild?.textContent))).toEqual([
      ['5.90 ms', 'not run here', 'Measured here'], ['212 img/s', 'not run here', 'Measured here'],
    ]);
    for (const td of qa('td', groups[1]!)) expect(t2.querySelector(`#${td.getAttribute('headers')!.split(' ')[1]}`)?.getAttribute('scope')).toBe('col');
    unmountViews();
    expect(qa('table.vs tbody', mountView(() => <Versus table={null} />).target)).toHaveLength(1);
  });

  it('copies Markdown, downloads formula-safe CSV with exact click count, handles clipboard failure, and labels CPU servers', async () => {
    const table = await setupHub('normal').throughput(), md = versusMarkdown(table), csv = versusCsv(table);
    for (const part of ['| Measured | folo-n | YOLO26n | folo-n vs YOLO26n | Notes |', 'GPU forward, batch 1 (ms)', '## Measured on this server', '5.90 ms']) expect(md).toContain(part);
    expect([csv.headers, csv.rows.length, versusCsv(null).rows.length, csv.rows[0]![4], csv.rows[1]![4], typeof csv.rows.at(-2)![4], typeof csv.rows.at(-1)![4]])
      .toEqual([['source', 'device', 'metric', 'unit', 'folo_n', 'yolo26n', 'comparison', 'note'], versusYolo26n.length + 2, versusYolo26n.length, 2.99, 1385, 'number', 'number']);

    const writeText = stubClipboard(), dl = captureDownloads(), { target } = mountView(() => <Versus table={table} />);
    const copyBtn = btn(target, 'Copy Markdown');
    click(copyBtn);
    await until(() => writeText.mock.calls.length === 1 && copyBtn.textContent?.includes('Copied'), 'Copied button');
    expect(writeText.mock.calls[0]![0]).toBe(md);

    click(btn(target, 'Download CSV'));
    expect([dl.clickSpy.mock.calls.length, dl.files.length]).toEqual([1, 1]);
    const csvText = await dl.files[0]!.blob.text();
    expect([csvText.includes('folo_n,yolo26n'), csvText.includes('1385,1454'), pendingBlobRevokeCount()]).toEqual([true, true, 1]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), dl.revoked]).toEqual([0, ['blob:test/1']]);

    const withDev = (device_name: string, extra?: Partial<typeof table>) => ({
      ...table, device_name, ...extra,
      inference: table.inference.map((r) => ({ ...r, ...(extra?.device ? { device: extra.device } : {}), measured_on: device_name })),
      training: extra?.training ?? table.training.map((r) => ({ ...r, measured_on: device_name })),
    });
    stubClipboard(async () => Promise.reject(new Error('denied')));
    unmountViews();
    const { target: tHostile } = mountView(() => <Versus table={withDev('=CMD()|calc')} />);
    click(btn(tHostile, 'Copy Markdown'));
    await until(() => toast.items.some((t) => t.title === 'Could not copy Markdown' && t.tone === 'error'), 'clipboard error toast');
    click(btn(tHostile, 'Download CSV'));
    expect([dl.clickSpy.mock.calls.length, (await dl.files[1]!.blob.text()).includes("'=CMD()|calc")]).toEqual([2, true]);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);

    const cpuTable = withDev('Intel Core i7-14700KF', { device: 'cpu', training: [] });
    expect([versusMarkdown(cpuTable).includes('CPU end to end, batch 1'), versusCsv(cpuTable).rows.at(-1)![2]]).toEqual([true, 'CPU end to end, batch 1']);
    unmountViews();
    expect(q('tbody.here', mountView(() => <Versus table={cpuTable} />).target)!.textContent).toContain('CPU end to end, batch 1');
  });
});
