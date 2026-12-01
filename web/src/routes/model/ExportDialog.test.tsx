// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { HttpApi } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Model } from '$lib/api/types';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import ExportDialog, { type ExportDialogProps } from './ExportDialog';
import { asServer, btn, captureDownloads, click, deferred, makeModel, q, qa, radio, SYS, until, useModelDom } from './testHelpers';

const env = useModelDom();
const model = makeModel();
const dlg = () => q('dialog');
const dlgText = () => dlg().textContent?.replace(/\s+/g, ' ') ?? '';
const button = (text: string) => btn(text, dlg());
const pickFormat = (fmt: 'folo-f16' | 'onnx') => click(q<HTMLInputElement>(`input[value="${fmt}"]`, dlg()));
const switchBoxes = () => qa<HTMLInputElement>('[role="group"] input[type="checkbox"]', dlg());

function openDialog(props: Partial<ExportDialogProps> = {}) {
  env.mount(() => <ExportDialog model={model} open={true} {...props} />);
}

function setupHttp(features?: string[]) {
  const api = new HttpApi('http://folo.test');
  if (features !== undefined) vi.spyOn(api, 'system').mockResolvedValue({ ...SYS, features });
  hub.api = api;
  return api;
}

async function pickOnnxSwitches() {
  pickFormat('onnx');
  return until(() => {
    const all = switchBoxes();
    return all.length === 3 && all.every((b) => !b.disabled) ? all : null;
  }, 'ONNX switches');
}

describe('ExportDialog', () => {
  it('downloads the f16 file straight away, naming it on the button, and writes nothing on the server', async () => {
    const api = setupHttp([]);
    const exp = vi.spyOn(api, 'exportModel');
    const get = vi.spyOn(api, 'f16File').mockResolvedValue(new File([new Uint8Array(4096)], 'shapes-n-best-f16.folo'));
    const dlCap = captureDownloads(env);
    openDialog();
    const dl = await until(() => button('Download shapes-n-best-f16.folo'), 'download button');
    expect(dl.classList.contains('primary')).toBe(true);
    click(dl);
    await until(() => button('Done'), 'finished state');
    expect(get).toHaveBeenCalledWith('m_x');
    expect(exp).not.toHaveBeenCalled();
    expect(dlCap.files.map((f) => f.filename)).toEqual(['shapes-n-best-f16.folo']);
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
    expect(dlCap.revoked).toHaveLength(1);
    expect(button('Download')).toBeUndefined();
    expect(q('.done', dlg()).textContent).toContain('Nothing was written on the server.');
  });

  it('announces server-side ONNX export via dialog live region without a duplicate toast, and shows path note', async () => {
    for (const features of [[], ['export_onnx_switches']] as const) {
      hub.api = asServer(new MockApi('normal', 0));
      vi.spyOn(hub.api, 'system').mockResolvedValue({ ...SYS, features: [...features] });
      vi.spyOn(hub.api, 'exportModel').mockResolvedValue({ path: 'D:/folo/exports/shapes-n-best.onnx', bytes: 10_700_000 });
      const success = vi.spyOn(toast, 'success');
      openDialog();
      pickFormat('onnx');
      const expBtn = await until(() => { const b = button('Export'); return b && !b.disabled ? b : null; }, 'Export ready');
      click(expBtn);
      await until(() => dlg().querySelector('.where code'), 'saved path');
      expect(dlg().textContent).toContain('Export finished');
      expect(success).not.toHaveBeenCalled();
      const live = qa('p[role="status"]', dlg());
      expect(live).toHaveLength(1);
      expect(live[0]!.textContent).toBe('Export finished: shapes-n-best.onnx, 10.2 MiB.');
      expect(button('Download')).toBeUndefined();
      expect(button('Done')!.classList.contains('primary')).toBe(true);
      expect(q('.note', dlg()).textContent).toMatch(/cannot download ONNX/);
    }
  });

  it('sends supported ONNX switches without shifting layout, and hides/omits them on older servers', async () => {
    hub.api = asServer(new MockApi('normal', 0));
    vi.spyOn(hub.api, 'system').mockResolvedValue({ ...SYS, features: ['export_onnx_switches'] });
    const run = vi.spyOn(hub.api, 'exportModel');
    openDialog({ model: { ...model, id: 'm_fast_n' } });
    const off = await until(() => (switchBoxes().length === 3 ? switchBoxes() : null), 'disabled switches');
    expect(off.every((b) => b.disabled)).toBe(true);
    const height = q('fieldset', dlg()).childElementCount;
    const boxes = await pickOnnxSwitches();
    expect(q('fieldset', dlg()).childElementCount).toBe(height);
    expect(boxes.map((b) => b.closest('label')?.querySelector('.sw-name')?.textContent)).toEqual([
      'Decode boxes in the graph', 'Dynamic input size', 'Half precision (f16)',
    ]);
    click(boxes[0]!);
    click(boxes[2]!);
    click(button('Export')!);
    await until(() => dlg().querySelector('.where code'), 'saved path');
    expect(run).toHaveBeenCalledWith('m_fast_n', 'onnx', { decode: true, dynamic: false, half: true });
    expect(q('.where code', dlg()).textContent).toMatch(/-f16\.onnx$/);

    // Server without switch feature: checkboxes hidden and switches omitted.
    hub.api = asServer(new MockApi('normal', 0));
    vi.spyOn(hub.api, 'system').mockResolvedValue({ ...SYS, features: [] });
    const runOld = vi.spyOn(hub.api, 'exportModel').mockResolvedValue({ path: 'D:/folo/exports/shapes-n-best.onnx', bytes: 10_700_000 });
    openDialog();
    pickFormat('onnx');
    const expBtn = await until(() => { const b = button('Export'); return b && !b.disabled ? b : null; }, 'Export ready');
    expect(qa('input[type="checkbox"]', dlg())).toHaveLength(0);
    click(expBtn);
    await until(() => dlg().querySelector('.where code'), 'saved path');
    expect(runOld).toHaveBeenCalledWith('m_x', 'onnx', undefined);
  });
});

describe('ExportDialog: ONNX download (weights_onnx) & capabilities', () => {
  it('downloads the graph directly with query switches and updates the size estimate for f16', async () => {
    const api = setupHttp(['export_onnx_switches', 'weights_onnx']);
    const exp = vi.spyOn(api, 'exportModel');
    const get = vi.spyOn(api, 'onnxFile').mockResolvedValue(new File([new Uint8Array(2048)], 'shapes-n-best-f16.onnx'));
    const dlCap = captureDownloads(env);
    openDialog();
    const boxes = await pickOnnxSwitches();
    await until(() => button('Download shapes-n-best.onnx'), 'ONNX download button');
    const est = () => qa('.opt', dlg())[1]!.querySelector('.est')!.textContent!.trim();
    expect(est()).toMatch(/10\.3 MiB/);
    click(boxes[2]!);
    expect(est()).toMatch(/5\.1 MiB/);
    const dl = await until(() => button('Download shapes-n-best-f16.onnx'), 'f16 button');
    expect(dl.classList.contains('primary')).toBe(true);
    expect(button('Export')).toBeUndefined();
    click(dl);
    await until(() => button('Done'), 'finished state');
    expect(get).toHaveBeenCalledWith('m_x', { decode: false, dynamic: false, half: true });
    expect(exp).not.toHaveBeenCalled();
    expect(dlCap.files.map((f) => f.filename)).toEqual(['shapes-n-best-f16.onnx']);
    expect(q('.done', dlg()).textContent).toContain('Downloaded');
    expect(q('.done', dlg()).textContent).toContain('Nothing was written on the server.');
    expect(q('[role="status"]', dlg()).textContent).toBe('Downloaded shapes-n-best-f16.onnx, 2.0 KiB.');
  });

  it('halves the ONNX size estimate on weights_onnx-only servers and clears stale caps if system() fails on epoch change', async () => {
    const api = setupHttp();
    const sysSpy = vi.spyOn(api, 'system').mockResolvedValueOnce({ ...SYS, features: ['weights_onnx'] }).mockRejectedValueOnce(new Error('offline'));
    openDialog();
    const boxes = await pickOnnxSwitches();
    const est = () => qa('.opt', dlg())[1]!.querySelector('.est')!.textContent!.trim();
    const before = est();
    click(boxes[2]!);
    expect(est()).not.toBe(before);
    expect(est()).toMatch(/5\.1 MiB/);

    const callsBefore = sysSpy.mock.calls.length;
    hub.epoch++;
    flushSync();
    await until(() => sysSpy.mock.calls.length === callsBefore + 1 && qa('input[type="checkbox"]', dlg()).length === 0, 'cleared switches');
  });

  it('waits for slow /api/system and blocks/recovers via Retry on failure before allowing ONNX export', async () => {
    const api = setupHttp();
    const sysGate = deferred<typeof SYS & { features: string[] }>();
    vi.spyOn(api, 'system').mockReturnValue(sysGate.promise);
    const exp = vi.spyOn(api, 'exportModel');
    const get = vi.spyOn(api, 'onnxFile').mockResolvedValue(new File([new Uint8Array(1024)], 'shapes-n-best.onnx'));
    captureDownloads(env);
    openDialog();

    expect(button('Download shapes-n-best-f16.folo')?.disabled).toBe(false);
    pickFormat('onnx');
    const pendingBtn = button('Checking server…')!;
    expect(pendingBtn.disabled).toBe(true);
    click(pendingBtn);
    expect(exp).not.toHaveBeenCalled();

    sysGate.resolve({ ...SYS, features: ['export_onnx_switches', 'weights_onnx'] });
    const dl = await until(() => { const b = button('Download shapes-n-best.onnx'); return b && !b.disabled ? b : null; }, 'direct ONNX download');
    expect(switchBoxes()).toHaveLength(3);
    click(dl);
    await until(() => button('Done'), 'finished download');
    expect(get).toHaveBeenCalledWith('m_x', { decode: false, dynamic: false, half: false });
    expect(exp).not.toHaveBeenCalled();

    // Error -> Retry recovery flow.
    const api2 = setupHttp();
    const sysSpy = vi.spyOn(api2, 'system').mockRejectedValueOnce(new Error('502 Bad Gateway')).mockResolvedValueOnce({ ...SYS, features: ['export_onnx_switches', 'weights_onnx'] });
    const exp2 = vi.spyOn(api2, 'exportModel');
    const get2 = vi.spyOn(api2, 'onnxFile').mockResolvedValue(new File([new Uint8Array(1024)], 'shapes-n-best.onnx'));
    openDialog();
    pickFormat('onnx');
    const retryBtn = await until(() => button('Retry'), 'capability Retry');
    expect(retryBtn.disabled).toBe(false);
    const expBtn = button('Export')!;
    expect(expBtn.disabled).toBe(true);
    click(expBtn);
    expect(exp2).not.toHaveBeenCalled();

    pickFormat('folo-f16');
    expect(button('Download shapes-n-best-f16.folo')?.disabled).toBe(false);
    pickFormat('onnx');
    const beforeRetry = sysSpy.mock.calls.length;
    click(button('Retry')!);
    const dl2 = await until(() => { const b = button('Download shapes-n-best.onnx'); return b && !b.disabled ? b : null; }, 'ONNX download after retry');
    expect(sysSpy).toHaveBeenCalledTimes(beforeRetry + 1);
    click(dl2);
    await until(() => button('Done'), 'finished download');
    expect(get2).toHaveBeenCalledTimes(1);
    expect(exp2).not.toHaveBeenCalled();
  });

  it('moves keyboard focus to the done action on finish and back to the checked format radio on Export another', async () => {
    openDialog({ model: { ...model, id: 'm_fast_n', name: 'fasteners-n-best' } });
    const expBtn = button('Export')!;
    expBtn.focus();
    click(expBtn);
    await until(() => button('Done'), 'done state');
    await until(() => document.activeElement?.textContent?.includes('Connect to a server'), 'focus on primary done action');
    expect(document.activeElement).not.toBe(document.body);
    click(button('Export another')!);
    await until(() => document.activeElement?.matches('input[name="export-format"]:checked'), 'focus back on format radio');
  });
});

describe('ExportDialog: in-flight lifecycle, demo preview, dynamic axes, and CLI commands', () => {
  async function startThenClose(api: HttpApi) {
    vi.spyOn(api, 'system').mockResolvedValue(SYS);
    hub.api = api;
    openDialog();
    click(await until(() => button('Download shapes-n-best-f16.folo'), 'download button'));
    expect(dlg().textContent).toContain('Preparing');
    click(button('Cancel')!);
    if (!(dlg() as HTMLDialogElement).open) dlg().dispatchEvent(new Event('close'));
    flushSync();
  }

  it('finishes in-flight downloads via toast after closing (success and error)', async () => {
    const api = new HttpApi('http://folo.test');
    const d1 = deferred<File>();
    vi.spyOn(api, 'f16File').mockReturnValue(d1.promise);
    const dlCap = captureDownloads(env);
    const success = vi.spyOn(toast, 'success');
    await startThenClose(api);
    d1.resolve(new File([new Uint8Array(2048)], 'shapes-n-best-f16.folo'));
    await until(() => dlCap.files.length > 0, 'saved file');
    expect(dlCap.files.map((f) => f.filename)).toEqual(['shapes-n-best-f16.folo']);
    expect(success).toHaveBeenCalledWith('Downloaded shapes-n-best-f16.folo', '2.0 KiB');

    const api2 = new HttpApi('http://folo.test');
    const d2 = deferred<File>();
    vi.spyOn(api2, 'f16File').mockReturnValue(d2.promise);
    const failed = vi.spyOn(toast, 'error');
    await startThenClose(api2);
    d2.reject(new Error('disk full'));
    await until(() => failed.mock.calls.length > 0, 'error toast');
    expect(failed.mock.calls[0]![1]).toBe('Could not export shapes-n-best');
  });

  it('resets on hub.epoch change or model switch mid-export, and aborts system() probes cleanly', async () => {
    const api = setupHttp([]);
    const d1 = deferred<File>();
    vi.spyOn(api, 'f16File').mockReturnValue(d1.promise);
    const dlCap = captureDownloads(env);
    const success = vi.spyOn(toast, 'success');
    openDialog();
    click(await until(() => button('Download shapes-n-best-f16.folo'), 'download button'));
    expect(dlg().textContent).toContain('Preparing');

    hub.epoch++;
    flushSync();
    expect(dlg().textContent).not.toContain('Preparing');
    expect(q<HTMLFieldSetElement>('fieldset', dlg()).disabled).toBe(false);
    d1.resolve(new File([new Uint8Array(2048)], 'shapes-n-best-f16.folo'));
    await new Promise((r) => setTimeout(r, 20));
    flushSync();
    expect(dlCap.files).toEqual([]);
    expect(success).not.toHaveBeenCalled();

    // Model switch mid-export resets Model B while Model A finishes via toast.
    const d2 = deferred<File>();
    vi.spyOn(api, 'f16File').mockReturnValue(d2.promise);
    const current = signal<Model>(model);
    const openSig = signal(true);
    env.mount(() => <ExportDialog model={current.get()} bind:open={openSig} />);
    click(await until(() => button('Download shapes-n-best-f16.folo'), 'Model A download'));
    current.set({ ...model, id: 'm_y', name: 'fasteners-s-best' });
    flushSync();
    expect(dlg().textContent).not.toContain('Preparing');
    expect(button('Download fasteners-s-best-f16.folo')).toBeDefined();
    d2.resolve(new File([new Uint8Array(2048)], 'shapes-n-best-f16.folo'));
    await until(() => dlCap.files.length === 1, 'Model A save');
    expect(success).toHaveBeenCalledWith('Downloaded shapes-n-best-f16.folo', '2.0 KiB');
    expect(dlg().textContent).not.toContain('Downloaded');

    // AbortSignal propagation on epoch change and close.
    const api3 = setupHttp();
    const signals: (AbortSignal | undefined)[] = [];
    vi.spyOn(api3, 'system').mockImplementation((s) => (signals.push(s), new Promise(() => {})));
    const open3 = signal(true);
    env.mount(() => <ExportDialog model={model} bind:open={open3} />);
    expect(signals).toHaveLength(1);
    expect(signals[0]?.aborted).toBe(false);
    hub.epoch++;
    flushSync();
    expect(signals[0]?.aborted).toBe(true);
    expect(signals).toHaveLength(2);
    expect(signals[1]?.aborted).toBe(false);
    open3.set(false);
    flushSync();
    expect(signals[1]?.aborted).toBe(true);
  });

  it.each(['folo-f16', 'onnx'] as const)('shows neutral demo preview with no file for %s', async (fmt) => {
    const clicked = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    const success = vi.spyOn(toast, 'success');
    openDialog({ model: { ...model, id: 'm_fast_n', name: 'fasteners-n-best' } });
    if (fmt === 'onnx') pickFormat('onnx');
    await new Promise((r) => setTimeout(r, 20));
    flushSync();
    expect(dlgText()).toContain('Demo: no file is created.');
    expect(button('Download')).toBeUndefined();
    click(button('Export')!);
    await until(() => button('Done'), 'preview');
    expect(dlgText()).toContain('Demo preview: no file was created');
    expect(dlgText()).toContain(fmt === 'onnx' ? 'fasteners-n-best.onnx' : '.folo');
    expect(dlgText()).not.toMatch(/Export finished|Saved on the server|Downloaded/);
    expect(dlg().querySelector('.ok:not(.quiet)')).toBeNull();
    expect(button('Download')).toBeUndefined();
    const connect = qa<HTMLAnchorElement>('a', dlg()).find((a) => a.textContent?.includes('Connect to a server'))!;
    expect(connect.classList.contains('primary')).toBe(true);
    expect(connect.getAttribute('href')).toMatch(/settings$/);
    expect(clicked).not.toHaveBeenCalled();
    expect(success).not.toHaveBeenCalled();
    expect(q('[role="status"]', dlg()).textContent).toBe('Demo preview: no file was created.');
  });

  it('wires split dynamic axes via POST /export, isolates CLI-only axes, renders predict/quantize snippets, and describes o2o decode', async () => {
    const withPath = { ...model, path: 'D:/folo/models/shapes-n-best.folo' };
    const api = setupHttp(['export_onnx_switches', 'export_dynamic_axes', 'weights_onnx']);
    const exp = vi.spyOn(api, 'exportModel').mockResolvedValue({ path: 'D:/folo/exports/shapes-n-best-decoded.onnx', bytes: 10_200_000 });
    const dlSpy = vi.spyOn(api, 'onnxFile');
    openDialog({ model: withPath });
    pickFormat('onnx');
    const axesGroup = await until(() => dlg().querySelector('[role="radiogroup"][aria-label="Dynamic ONNX axes"]'), 'dynamic axes');
    expect(button('Download shapes-n-best.onnx')).toBeDefined();
    click(radio('Batch', axesGroup));
    expect(button('Download')).toBeUndefined();
    const expBtn = await until(() => button('Export'), 'Export button');
    click(switchBoxes()[0]!);
    click(expBtn);
    await until(() => dlg().querySelector('.where code'), 'saved path');
    expect(dlSpy).not.toHaveBeenCalled();
    expect(exp).toHaveBeenCalledWith('m_x', 'onnx', { decode: true, dynamic: false, dynamic_batch: true, dynamic_hw: false, half: false });
    expect(q('.note', dlg()).textContent).toMatch(/Split dynamic-axis ONNX exports/);
    expect(q('.note', dlg()).textContent).not.toMatch(/cannot download ONNX files yet/);

    // Without export_dynamic_axes, CLI-only axis picker never alters server download switches.
    const api2 = setupHttp(['export_onnx_switches', 'weights_onnx']);
    const get2 = vi.spyOn(api2, 'onnxFile').mockResolvedValue(new File([new Uint8Array(1024)], 'shapes-n-best.onnx'));
    captureDownloads(env);
    openDialog({ model: withPath });
    const boxes = await pickOnnxSwitches();
    expect(boxes[1]!.checked).toBe(false);
    click(q<HTMLButtonElement>('[data-export-cli] button.cli-toggle', dlg()));
    const cliAxes = await until(() => dlg().querySelector('[role="radiogroup"][aria-label="CLI dynamic ONNX axes"]'), 'CLI axes');
    click(radio('Batch', cliAxes));
    expect(q('pre[aria-label="Export CLI command"]', dlg()).textContent).toBe('folo export --model D:/folo/models/shapes-n-best.folo --format onnx --dynamic-batch');
    expect(boxes[1]!.checked).toBe(false);
    click(button('Download shapes-n-best.onnx')!);
    await until(() => button('Done'), 'finished download');
    expect(get2).toHaveBeenCalledWith('m_x', { decode: false, dynamic: false, half: false });

    // CLI export, predict, quantize snippets + o2o decode copy.
    setupHttp(['export_onnx_switches', 'export_dynamic_axes']);
    openDialog({ model: { ...withPath, head: 'o2o' } });
    const swGroup = await until(() => dlg().querySelector('[role="group"][aria-label="ONNX options"]'), 'ONNX options');
    expect(swGroup.textContent).toContain('end-to-end detections [batch, K, 6] (up to 300 per image)');
    expect(swGroup.textContent).toContain('no external NMS');
    expect(swGroup.textContent).not.toContain('NMS still runs outside');

    pickFormat('onnx');
    click(radio('H×W', await until(() => dlg().querySelector('[role="radiogroup"][aria-label="Dynamic ONNX axes"]'), 'axes')));
    click(q<HTMLButtonElement>('[data-export-cli] button.cli-toggle', dlg()));
    expect((await until(() => dlg().querySelector('pre[aria-label="Export CLI command"]'), 'export CLI')).textContent).toBe(
      'folo export --model D:/folo/models/shapes-n-best.folo --format onnx --dynamic-hw',
    );
    const predPre = q('pre[aria-label="Predict CLI command"]', dlg());
    expect(predPre.textContent).toContain('--tile 640 --tile-overlap 0.2');
    const predGroup = q('[role="radiogroup"][aria-label="Predict snippet mode"]', dlg());
    click(radio('TTA', predGroup));
    expect(predPre.textContent).toBe('folo predict --model D:/folo/models/shapes-n-best.folo <images> --tta');
    click(radio('ByteTrack', predGroup));
    expect(predPre.textContent).toBe('folo predict --model D:/folo/models/shapes-n-best.folo <frames_dir> --track');

    const quantPre = q('pre[aria-label="Quantize CLI command"]', dlg());
    const quantGroup = q('[role="radiogroup"][aria-label="Quantize selective-f32 policy"]', dlg());
    expect(quantPre.textContent).toBe('folo quantize --model D:/folo/models/shapes-n-best.folo --data <dataset> --f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35');
    click(radio('10% f32', quantGroup));
    expect(quantPre.textContent).toContain('--max-f32-macs 0.10 --sqnr-threshold 40');
    click(radio('P5 tail', quantGroup));
    expect(quantPre.textContent).toBe('folo quantize --model D:/folo/models/shapes-n-best.folo --data <dataset> --f32-policy p5-tail');
    click(radio('Full int8', quantGroup));
    expect(quantPre.textContent).toBe('folo quantize --model D:/folo/models/shapes-n-best.folo --data <dataset> --f32-policy none');
  });
});
