// @vitest-environment happy-dom
import { tick } from 'fw';
import { describe, expect, it } from 'vitest';
import { comparable, unlike, unlikeCondition, versusYolo26n } from '$lib/benchmarks';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { btn, captureDownloads, click, q, qa, stubClipboard, stubMatchMedia, until, useModelDom } from '../model/testHelpers';
import Versus from './Versus';
import { versusCsv, versusMarkdown } from './versusExport';

const env = useModelDom();

describe('Engine speed table', () => {
  it('ties every value to its metric and engine through headers, and states a winner only on like-for-like rows', async () => {
    stubMatchMedia(env, () => false);
    env.mount(() => <Versus />);
    const rows = qa('tbody tr', env.target);
    expect(rows).toHaveLength(versusYolo26n.length);
    rows.forEach((tr, i) => {
      const th = q('th[scope="row"]', tr);
      expect(th.textContent).toContain(versusYolo26n[i]!.metric);
      const cells = qa('td', tr);
      expect(cells.map((td) => env.target.querySelector(`#${(td.getAttribute('headers') ?? '').split(' ')[1]}`)?.textContent)).toEqual([
        'folo-n', 'YOLO26n', 'folo-n vs YOLO26n',
      ]);
      for (const td of cells) {
        const [rowId, colId] = (td.getAttribute('headers') ?? '').split(' ');
        expect(rowId).toBe(th.id);
        expect(env.target.querySelector(`#${colId}`)?.getAttribute('scope')).toBe('col');
      }
    });

    const leads = qa('tbody td.lead', env.target).map((td) =>
      [...td.childNodes].map((n) => n.textContent?.replace(/\u00a0/g, ' ').trim()).filter(Boolean).join(' | '),
    );
    versusYolo26n.forEach((v, i) => {
      if (!comparable(v)) expect(leads[i]).toBe(`— | ${unlike[v.metric]!.differs} | — ${unlikeCondition(unlike[v.metric]!)}`);
      else if (v.unit === 'MiB') expect(leads[i]).toMatch(/^\d+% (less|more) memory$/);
      else expect(leads[i]).toMatch(/^\d+\.\d\d× (faster|slower)$/);
    });
    qa('tbody tr.unlike', env.target).forEach((tr) => expect(tr.textContent).not.toMatch(/faster|slower|less memory|more memory/));

    const how = q<HTMLDetailsElement>('details.how', env.target);
    expect(how.open).toBe(false);
    click(q<HTMLButtonElement>('.legend button', env.target));
    await tick();
    expect(how.open).toBe(true);
    expect(document.activeElement).toBe(how.querySelector('summary'));
  });

  it("adds this server's own folo-n figures as a group of their own, compared with nothing, and only with a table", async () => {
    const table = await env.api.throughput();
    env.mount(() => <Versus table={table} />);
    const groups = qa('table.vs tbody', env.target);
    expect(groups).toHaveLength(2);
    expect(qa('tr', groups[0]!)).toHaveLength(versusYolo26n.length);
    const rows = qa('tr:not(.here-h)', groups[1]!);
    expect(rows.map((tr) => qa('td', tr).map((td) => td.lastChild?.textContent))).toEqual([
      ['5.90 ms', 'not run here', 'Measured here'],
      ['212 img/s', 'not run here', 'Measured here'],
    ]);
    for (const td of qa('td', groups[1]!)) expect(env.target.querySelector(`#${td.getAttribute('headers')!.split(' ')[1]}`)?.getAttribute('scope')).toBe('col');

    env.mount(() => <Versus table={null} />);
    expect(qa('table.vs tbody', env.target)).toHaveLength(1);
  });

  it('copies a complete Markdown report table, downloads CSV safely, neutralizes formulas, and labels CPU servers', async () => {
    const table = await env.api.throughput();
    const md = versusMarkdown(table);
    expect(md).toContain('| Measured | folo-n | YOLO26n | folo-n vs YOLO26n | Notes |');
    expect(md).toContain('GPU forward, batch 1 (ms)');
    expect(md).toContain('## Measured on this server');
    expect(md).toContain('5.90 ms');

    const csv = versusCsv(table);
    expect(csv.headers).toEqual(['source', 'device', 'metric', 'unit', 'folo_n', 'yolo26n', 'comparison', 'note']);
    expect(csv.rows).toHaveLength(versusYolo26n.length + 2);
    expect(versusCsv(null).rows).toHaveLength(versusYolo26n.length);
    expect([csv.rows[0]![4], csv.rows[1]![4]]).toEqual([2.99, 1385]);
    expect([typeof csv.rows.at(-2)![4], typeof csv.rows.at(-1)![4]]).toEqual(['number', 'number']);

    const writeText = stubClipboard(env);
    const dl = captureDownloads(env);
    env.mount(() => <Versus table={table} />);

    const copyBtn = btn('Copy Markdown', env.target)!;
    click(copyBtn);
    await until(() => writeText.mock.calls.length === 1 && copyBtn.textContent?.includes('Copied'), 'Copied button');
    expect(writeText.mock.calls[0]![0]).toBe(md);

    click(btn('Download CSV', env.target)!);
    expect(dl.files).toHaveLength(1);
    const csvText = await dl.files[0]!.blob.text();
    expect(csvText).toContain('folo_n,yolo26n');
    expect(csvText).toContain('1385,1454');
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
    expect(dl.revoked).toEqual(['blob:test/1']);

    // Hostile device_name starting with '=' is neutralized in CSV, and clipboard failure shows an error toast.
    const hostileTable = {
      ...table,
      device_name: '=CMD()|calc',
      inference: table.inference.map((r) => ({ ...r, measured_on: '=CMD()|calc' })),
      training: table.training.map((r) => ({ ...r, measured_on: '=CMD()|calc' })),
    };
    stubClipboard(env, async () => Promise.reject(new Error('denied')));
    env.mount(() => <Versus table={hostileTable} />);
    click(btn('Copy Markdown', env.target)!);
    await until(() => toast.items.some((t) => t.title === 'Could not copy Markdown' && t.tone === 'error'), 'clipboard error toast');
    click(btn('Download CSV', env.target)!);
    expect(await dl.files[1]!.blob.text()).toContain("'=CMD()|calc");
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);

    // CPU-only server throughput reports CPU latency rather than GPU in UI, Markdown, and CSV.
    const cpuTable = {
      ...table,
      device: 'cpu',
      device_name: 'Intel Core i7-14700KF',
      inference: table.inference.map((r) => ({ ...r, device: 'cpu', measured_on: 'Intel Core i7-14700KF' })),
      training: [],
    };
    expect(versusMarkdown(cpuTable)).toContain('CPU end to end, batch 1');
    expect(versusCsv(cpuTable).rows.at(-1)![2]).toBe('CPU end to end, batch 1');
    env.mount(() => <Versus table={cpuTable} />);
    expect(q('tbody.here', env.target).textContent).toContain('CPU end to end, batch 1');
  });
});
