// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { toast } from '$lib/ui/toast';
import { downloadBlob, downloadText, escapeCsvCell, exportTableCsv, exportTableJson, pendingBlobRevokeCount, revokePendingBlobUrls, safeFilename, toCsv, toJson, type CsvCell } from './tableExport';

describe('tableExport', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
    revokePendingBlobUrls();
    toast.items = [];
  });

  it('escapes RFC-4180 cells and neutralizes ASCII, full-width, and control-char formula prefixes while keeping numbers numeric', () => {
    const cases: [CsvCell, string][] = [
      [null, ''], [undefined, ''], [true, 'true'], [false, 'false'],
      [0.842, '0.842'], [-0.05, '-0.05'], [-42, '-42'], [Number.NaN, ''], [Number.POSITIVE_INFINITY, ''],
      ['plain', 'plain'], ['a, b', '"a, b"'], ['say "hi"', '"say ""hi"""'], ['line1\nline2', '"line1\nline2"'],
      ['=SUM(A1:A2)', "'=SUM(A1:A2)"], ['+1+1', "'+1+1"], ['-2+3', "'-2+3"], ['@SUM(A1:A2)', "'@SUM(A1:A2)"],
      ['@SUM(1,2)', `"'@SUM(1,2)"`], ['\uFF1DSUM(A1)', "'\uFF1DSUM(A1)"], ['\uFF0B1+1', "'\uFF0B1+1"],
      ['\uFF0D2+3', "'\uFF0D2+3"], ['\uFF20SUM(A1)', "'\uFF20SUM(A1)"], ['  =CMD()', "'  =CMD()"],
      ['  \uFF1DCMD()', "'  \uFF1DCMD()"], ['\t=1', "'\t=1"], ['\nfoo', `"'\nfoo"`], ['\rfoo', `"'\rfoo"`],
      ['=HYPERLINK("http://x","a,b")', `"'=HYPERLINK(""http://x"",""a,b"")"`],
    ];
    for (const [input, want] of cases) expect(escapeCsvCell(input)).toBe(want);
  });

  it('builds RFC-4180 CSV (neutralizing headers too), pretty JSON, and clean slug filenames', () => {
    expect(toCsv(['=Header', 'Score'], [['=evil,1', -0.04], ['ok', null]])).toBe("'=Header,Score\r\n\"'=evil,1\",-0.04\r\nok,\r\n");
    expect(toJson({ a: 1 })).toBe('{\n  "a": 1\n}\n');
    expect(() => toJson(undefined)).toThrow();
    expect([
      safeFilename('Sorting tray, night shift (v2)!', 'csv'),
      safeFilename('   ///   ', 'json'),
      safeFilename('a'.repeat(120), 'csv'),
      safeFilename(`${'a'.repeat(79)} bbb`, 'csv'),
    ]).toEqual(['sorting-tray-night-shift-v2.csv', 'export.json', `${'a'.repeat(80)}.csv`, `${'a'.repeat(79)}.csv`]);
  });

  it('downloads Blobs cleanly, revokes object URLs, and handles serialization and browser failures with error toasts', async () => {
    vi.useFakeTimers();
    const created: Array<{ blob: Blob; url: string }> = [];
    const revoked: string[] = [];
    const clicked: Array<{ href: string; download: string }> = [];
    vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => {
      const url = `blob:test/${created.length}`;
      created.push({ blob: b as Blob, url });
      return url;
    });
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => revoked.push(u));
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      clicked.push({ href: this.href, download: this.download });
    });

    expect([exportTableCsv('Fasteners Val', ['col'], [['v']]), exportTableJson('Fasteners Val', { ok: true })]).toEqual([true, true]);
    expect(clicked).toEqual([{ href: 'blob:test/0', download: 'fasteners-val.csv' }, { href: 'blob:test/1', download: 'fasteners-val.json' }]);
    expect([created[0]!.blob.type, created[1]!.blob.type]).toEqual(['text/csv;charset=utf-8', 'application/json;charset=utf-8']);
    expect([await created[0]!.blob.text(), await created[1]!.blob.text()]).toEqual(['col\r\nv\r\n', '{\n  "ok": true\n}\n']);
    expect(document.querySelectorAll('a[download]')).toHaveLength(0);

    vi.advanceTimersByTime(1000);
    expect(revoked).toEqual(['blob:test/0', 'blob:test/1']);

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect([exportTableJson('bad', circular), exportTableJson('undef', undefined)]).toEqual([false, false]);
    expect(toast.items.some((t) => t.title === 'Download failed' && t.tone === 'error')).toBe(true);

    toast.items = [];
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => { throw new Error('blocked'); });
    expect(downloadText('x', 'x.csv', 'text/csv')).toBe(false);
    expect(revoked).toContain('blob:test/2');
    expect(toast.items.some((t) => t.title === 'Download failed' && t.tone === 'error')).toBe(true);
    expect(pendingBlobRevokeCount()).toBe(0);
  });

  it('tracks pending blob revoke timers and clears all of them via revokePendingBlobUrls', () => {
    vi.useFakeTimers();
    const revoked: string[] = [];
    vi.spyOn(URL, 'createObjectURL').mockReturnValueOnce('blob:tracked/1').mockReturnValueOnce('blob:tracked/2');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => revoked.push(u));
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    expect([downloadBlob(new Blob(['a']), 'a.png'), downloadBlob(new Blob(['b']), 'b.png'), pendingBlobRevokeCount()]).toEqual([true, true, 2]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), revoked]).toEqual([0, ['blob:tracked/1', 'blob:tracked/2']]);
    vi.advanceTimersByTime(5000);
    expect(revoked).toHaveLength(2);
  });
});
