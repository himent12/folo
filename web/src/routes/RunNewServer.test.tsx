// @vitest-environment happy-dom
// New run with what the server can do: mixed precision, the end-to-end head, its estimate, its weights and its refusals.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi, type MockInstance } from 'vitest';
import { ApiError } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { RunEstimate } from '$lib/api/types';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import {
  chooseOpt,
  click,
  deferred,
  fireKey,
  hostEl,
  openRunNew,
  q,
  qa,
  resetSubcase,
  stubClipboard,
  submitForm,
  teardownRoute,
  tickFake,
  typeIn,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (query = '', scenario: Scenario = 'normal', api?: MockApi) =>
  openRunNew({ query, scenario, api, clearSession: true });
const cli = (t: HTMLElement) => q('.cli code', t)!.textContent!;
const rvRow = (t: HTMLElement, key: string) => qa('.summary .rv', t).find((r) => q('.rv-k', r)?.textContent === key);
const rvVal = (t: HTMLElement, key: string) => rvRow(t, key)?.querySelector('.rv-v')?.textContent;
const estDd = (t: HTMLElement, label: string) => qa('.summary .est dt', t).find((d) => d.textContent === label)?.nextElementSibling;
const basis = (t: HTMLElement) => q('.summary .est-how > summary', t)?.textContent ?? '';
const sel = (t: HTMLElement, id: string) => q<HTMLSelectElement>(`select#${id}`, t)!;
const inp = (t: HTMLElement, s: string) => q<HTMLInputElement>(s, t)!;
const archVal = (t: HTMLElement) => q<HTMLInputElement>('input[name="arch"]:checked', t)?.value;

describe('New run: mixed precision', () => {
  const sw = (t: HTMLElement) => q<HTMLInputElement>('input#amp', t);

  it('defaults off, toggles into Summary/CLI/estimate, disables on CPU, and restores on GPU', async () => {
    const { api, target } = await open();
    const s = await until(() => sw(target), 'the switch');
    expect([s.checked, s.disabled, s.getAttribute('role'), s.getAttribute('aria-describedby'), rvVal(target, 'Mixed precision')]).toEqual([
      false, false, 'switch', 'amp-hint', 'Off',
    ]);
    expect(cli(target)).not.toContain('--amp');
    await until(() => basis(target).startsWith('Measured'), "the server's estimate");
    const f32 = estDd(target, 'Est. time')!.textContent;
    click(s);
    expect([rvVal(target, 'Mixed precision'), cli(target).includes('--amp')]).toEqual(['On', true]);
    await until(() => estDd(target, 'Est. time')!.textContent !== f32, 'the new estimate');
    chooseOpt(sel(target, 'device'), 'cpu');
    expect([sw(target)!.disabled, sw(target)!.checked, cli(target).includes('--amp')]).toEqual([true, false, false]);
    chooseOpt(sel(target, 'device'), 'auto');
    expect(sw(target)!.checked).toBe(true);
    const create = vi.spyOn(api, 'createRun');
    await submitForm(target);
    expect(create.mock.calls[0]![0].amp).toBe(true);
  });

  it('shows Vulkan remedy on DX12-no-TC, omits it on AMD, shows --tensor-cores when off, and hides without capabilities', async () => {
    const { api, target } = await open('', 'no-tensor-cores');
    const s = await until(() => sw(target), 'the switch');
    expect([s.disabled, s.checked, s.getAttribute('aria-describedby')]).toEqual([true, false, 'amp-why']);
    const remedy = q('.amp .remedy', target)!;
    const vkCmd = "$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores";
    expect(q('pre.line', remedy)?.textContent).toBe(vkCmd);
    const write = stubClipboard();
    q<HTMLButtonElement>('button[aria-label="Copy command"]', remedy)!.click();
    expect(write).toHaveBeenCalledWith(vkCmd);
    const report = q<HTMLDetailsElement>('details.report', remedy)!;
    const reason = (await api.system()).capabilities!.amp.reason;
    expect([report.open, q('pre', report)?.textContent]).toEqual([false, reason]);
    q<HTMLButtonElement>('button[aria-label="Copy driver report"]', report)!.click();
    expect(write).toHaveBeenCalledWith(reason);
    const create = vi.spyOn(api, 'createRun');
    await submitForm(target);
    expect(create.mock.calls[0]![0].amp).toBe(false);

    // Non-NVIDIA GPU gets no Vulkan command.
    const amdApi = new MockApi('no-tensor-cores', 0);
    const amdSys = amdApi.system.bind(amdApi);
    amdApi.system = async () => ({ ...(await amdSys()), gpus: (await amdSys()).gpus.map((g) => ({ ...g, name: 'AMD Radeon RX 7900 XTX' })) });
    const { target: tAmd } = await open('', 'no-tensor-cores', amdApi);
    await until(() => sw(tAmd), 'the switch');
    expect([Boolean(q('#amp-why', tAmd)), q('.amp', tAmd)?.textContent?.includes('FOLO_GPU_BACKEND')]).toEqual([true, false]);

    // Server with tensor cores off gives plain --tensor-cores command.
    const { target: tOff } = await open('', 'tensor-cores-off');
    await until(() => sw(tOff), 'the switch');
    expect(q('.amp pre.line', tOff)?.textContent).toBe('folo serve --tensor-cores');

    // Older server without capabilities hides the switch and leaves amp out of createRun.
    const oldApi = new MockApi('gpu-unplugged', 0);
    const oldSys = oldApi.system.bind(oldApi);
    oldApi.system = async () => ({ ...(await oldSys()), capabilities: undefined });
    const { target: tOld } = await open('', 'gpu-unplugged', oldApi);
    expect([sw(tOld), rvRow(tOld, 'Mixed precision')]).toEqual([null, undefined]);
    const cOld = vi.spyOn(oldApi, 'createRun');
    await submitForm(tOld);
    expect('amp' in cOld.mock.calls[0]![0]).toBe(false);
  });
});

describe('New run: the end-to-end head', () => {
  const sw = (t: HTMLElement) => inp(t, 'input#head');

  it('defaults off (o2m), sends/logs o2o when on, handles fine-tune CLI & row focus, copies from ?from=, and rejects invalid head', async () => {
    const { api, target } = await open();
    const s = sw(target);
    expect([Boolean(s.closest('details.advanced')), s.checked, s.getAttribute('aria-describedby'), rvRow(target, 'Head'), cli(target).includes('--head')]).toEqual([
      true, false, 'head-hint', undefined, false,
    ]);
    const cDef = vi.spyOn(api, 'createRun');
    await submitForm(target);
    expect('head' in cDef.mock.calls[0]![0]).toBe(false);

    // Fine-tune names --head o2m until switched to o2o, and clicking Head row opens Advanced.
    const { target: tFt } = await open();
    const wSel = sel(tFt, 'weights');
    const opt = await until(() => q<HTMLOptionElement>('option:not([value="none"])', wSel), 'trained weights');
    chooseOpt(wSel, opt.value);
    expect(cli(tFt)).toContain('--head o2m');
    click(sw(tFt));
    expect([cli(tFt).includes('--head o2o'), cli(tFt).includes('--head o2m')]).toEqual([true, false]);
    const adv = q<HTMLDetailsElement>('details.advanced', tFt)!;
    expect(adv.open).toBe(false);
    (rvRow(tFt, 'Head') as HTMLButtonElement).click();
    await until(() => adv.open, 'Advanced open');

    // On: sends head o2o, logs dual assignment, copies back on via ?from=, and mock refuses invalid head.
    const { api: a2, target: t2 } = await open();
    click(sw(t2));
    expect([rvVal(t2, 'Head'), cli(t2).includes('--head o2o')]).toEqual(['End-to-end (no NMS)', true]);
    const c2 = vi.spyOn(a2, 'createRun');
    await submitForm(t2);
    expect(c2.mock.calls[0]![0].head).toBe('o2o');
    const run = await c2.mock.results[0]!.value;
    expect(run.config.head).toBe('o2o');
    for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await a2.stopRun(id);
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(Date.now() + 5000);
    await a2.runs();
    vi.setSystemTime(Date.now() + 5000);
    expect((await a2.runLogs(run.id, 50)).lines.some((l) => l.message.startsWith('head o2o: dual assignment'))).toBe(true);

    resetSubcase();
    const a3 = new MockApi('normal', 0);
    const base = (await a3.runs())[0]!.config;
    const src = await a3.createRun({ ...base, name: 'e2e-src', head: 'o2o' });
    const { target: t3 } = await open(`?from=${src.id}`, 'normal', a3);
    await until(() => sw(t3).checked, 'the switch on');
    expect(rvRow(t3, 'Head')).toBeDefined();
    await expect(a3.createRun({ ...base, name: 'bad-head', head: 'nms' as 'o2o' })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
  });
});

describe('New run: the estimate', () => {
  const time = (t: HTMLElement) => estDd(t, 'Est. time')?.textContent ?? '';
  const rough = (t: HTMLElement) => estDd(t, 'Est. time')?.classList.contains('rough');

  it('shows measured range & latency badges, marks stale while updating, omits blank/invalid seed, and falls back without run_estimate', async () => {
    const api = new MockApi('normal', 0);
    const real = api.estimateRun.bind(api);
    const held = deferred();
    let hold = false;
    const ask = vi.spyOn(api, 'estimateRun').mockImplementation(async (b) => (hold && (await held.promise), real(b)));
    const { target } = await open('', 'normal', api);
    await until(() => basis(target).startsWith('Measured'), "the server's estimate");
    expect([basis(target), rough(target)]).toEqual(['Measured on this GPU · 226 samples', false]);
    expect(time(target)).toMatch(/^\d+–\d+ min$/);
    const body = ask.mock.calls.at(-1)![0];
    expect([body.arch, body.imgsz, body.batch, body.amp]).toEqual(['folo-s', 640, 16, false]);
    expect(qa('.summary .how-list dt', target).map((d) => d.textContent).slice(0, 2)).toEqual(['90 epochs, mosaic', '10 epochs, no mosaic']);
    expect(q('.dock-est', target)?.textContent).toContain(time(target));

    // Measured latency badge on folo-n vs reference on folo-s.
    const here = await until(() => q('.lat .here', target), 'the measured latency');
    expect(here.textContent).toBe('5.90 ms');
    const nRow = here.closest('label')!;
    expect([inp(nRow, 'input').value, q('.a-src', nRow)?.textContent]).toEqual(['folo-n', 'measured']);
    expect(q('.a-src', inp(target, 'input[name="arch"][value="folo-s"]').closest('label')!)?.textContent).toBe('reference');

    // Memory figure + stale mark while in-flight, cleared when settled.
    const memDd = () => estDd(target, 'Est. GPU memory');
    const memory = memDd()!.textContent!.split(' / ')[0]!;
    const peak = qa('.summary .how-list dt', target).find((d) => d.textContent === 'Peak GPU memory')?.nextElementSibling;
    expect([peak?.textContent, estDd(target, 'Est. time')?.classList.contains('stale')]).toEqual([`${memory} measured`, false]);
    hold = true;
    click(inp(target, 'input[name="arch"][value="folo-n"]'));
    await until(() => basis(target) === 'Updating…', 'the updating line');
    expect([estDd(target, 'Est. time')?.classList.contains('stale'), memDd()?.classList.contains('stale'), Boolean(q('.dock-est .stale', target))]).toEqual([true, true, true]);
    held.resolve();
    await until(() => basis(target).startsWith('Measured') || basis(target).includes('caled'), 'the new estimate');
    expect([estDd(target, 'Est. time')?.classList.contains('stale'), memDd()?.classList.contains('stale'), q('.dock-est .stale', target)]).toEqual([false, false, null]);

    // Switching to folo-x scales estimate (rough).
    click(inp(target, 'input[name="arch"][value="folo-x"]'));
    await until(() => basis(target).includes('caled'), 'the folo-x estimate');
    expect(rough(target)).toBe(true);

    // Seed omitted when empty or non-integer (never 0).
    const seed = inp(target, 'input#seed');
    const asked = async (v: string) => {
      const n = ask.mock.calls.length;
      typeIn(seed, v);
      await until(() => ask.mock.calls.length > n, `estimate for ${JSON.stringify(v)}`);
      return ask.mock.calls.at(-1)![0];
    };
    expect((await asked('7')).seed).toBe(7);
    expect(await asked('9007199254740990.5')).not.toHaveProperty('seed');
    expect((await asked('7')).seed).toBe(7);
    expect(await asked('')).not.toHaveProperty('seed');

    // Fallback to reference figures without run_estimate.
    const ntApi = new MockApi('no-throughput', 0);
    const ntAsk = vi.spyOn(ntApi, 'estimateRun');
    const { target: tNt } = await open('', 'no-throughput', ntApi);
    await until(() => basis(tNt), 'the estimate');
    expect([basis(tNt), rough(tNt), q('.lat .here', tNt)]).toEqual(['Reference benchmarks · not run here yet', true, null]);
    expect(time(tNt)).toMatch(/^\d+–\d+ min$/);
    expect(q('.summary .how-note', tNt)?.textContent).toContain('does not estimate runs');
    expect(ntAsk).not.toHaveBeenCalled();
    expect(qa('.a-src', tNt).map((s) => s.textContent).filter(Boolean)).toEqual(['reference', 'reference']);
  });

  it.each([
    ['while the first one is still out', () => new Promise<RunEstimate>(() => {}), false],
    ['after the server refused the first one', () => Promise.reject(new ApiError(500, 'internal', 'estimator crashed')), true],
  ])('asks again 300 ms after the settings settle %s', async (_label, answer, waitRefusal) => {
    const api = new MockApi('normal', 0);
    const ask: MockInstance<MockApi['estimateRun']> = vi.spyOn(api, 'estimateRun').mockImplementation(answer);
    const { target } = await open('', 'normal', api);
    await until(() => ask.mock.calls.length === 1, 'the first estimate');
    if (waitRefusal) await until(() => q('.summary .how-note', target)?.textContent?.includes('could not estimate'), 'reference figures');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const ep = inp(target, 'input#epochs');
    for (const v of ['1', '12', '120']) typeIn(ep, v);
    expect(ask).toHaveBeenCalledTimes(1);
    await tickFake(299);
    expect(ask).toHaveBeenCalledTimes(1);
    await tickFake(1);
    expect([ask.mock.calls.length, ask.mock.calls[1]![0].epochs]).toEqual([2, 120]);
  });
});

describe('New run: DOGFOOD-3, published weights, and MuSGD', () => {
  async function fineTune(t: HTMLElement) {
    click(inp(t, 'input[name="arch"][value="folo-n"]'));
    const s = sel(t, 'weights');
    await until(() => q('option[value="m_fast_n"]', s), 'fasteners-n-best');
    chooseOpt(s, 'm_fast_n');
  }

  it('formats CLI weights placeholder/path/server command, shows Estimating while devices load, and handles memory_bytes 0', async () => {
    const { target } = await open();
    await fineTune(target);
    expect([cli(target).includes('--model'), cli(target).includes('m_fast_n'), cli(target).includes('--weights <path to fasteners-n-best.folo>')]).toEqual([false, false, true]);
    expect([Boolean(q('.summary .cli-note', target)), q('.summary .cli code', target)?.getAttribute('aria-describedby')]).toEqual([true, 'cli-note']);

    const pathApi = new MockApi('normal', 0);
    const realModels = pathApi.models.bind(pathApi);
    vi.spyOn(pathApi, 'models').mockImplementation(async () => (await realModels()).map((m) => ({ ...m, path: `D:/folo data/models/${m.name}.folo` })));
    const { target: tPath } = await open('', 'normal', pathApi);
    await fineTune(tPath);
    expect([cli(tPath).includes("--weights 'D:/folo data/models/fasteners-n-best.folo'"), q('.summary .cli-note', tPath)]).toEqual([true, null]);

    const cliApi = new MockApi('normal', 0);
    const realEst = cliApi.estimateRun.bind(cliApi);
    vi.spyOn(cliApi, 'estimateRun').mockImplementation(async (b) => ({ ...(await realEst(b)), cli: `folo train --data D:/x --weights D:/w.folo --name ${b.name}` }));
    const { target: tCli } = await open('', 'normal', cliApi);
    await fineTune(tCli);
    await until(() => cli(tCli).includes('D:/w.folo'), "the server's command");
    expect([cli(tCli).includes(`--name ${inp(tCli, 'input#name').value}`), q('.summary .cli-note', tCli)]).toEqual([true, null]);

    const hangApi = new MockApi('normal', 0);
    vi.spyOn(hangApi, 'system').mockReturnValue(new Promise(() => {}));
    const { target: tHang } = await openRunNew({ api: hangApi, clearSession: true, waitFor: 'none' });
    await until(() => q('.dock-est', tHang), 'the dataset');
    const sum = q('.summary', tHang)!.textContent!;
    expect([sum.includes('Estimating…'), q('.dock-est', tHang)?.textContent?.includes('Estimating…')]).toEqual([true, true]);
    for (const bad of ['CPU is roughly', 'steps / epoch', 'img/s']) expect(sum).not.toContain(bad);

    const zeroApi = new MockApi('normal', 0);
    const zSys = zeroApi.system.bind(zeroApi);
    vi.spyOn(zeroApi, 'system').mockImplementation(async () => ({ ...(await zSys()), gpus: (await zSys()).gpus.map((g) => ({ ...g, memory_bytes: 0 })) }));
    const { target: tZero } = await open('', 'normal', zeroApi);
    expect(estDd(tZero, 'Est. GPU memory')!.textContent).toMatch(/^~[\d.]+ GiB$/);
    const zSum = q('.summary', tZero)!.textContent!;
    expect([zSum.includes('unknown'), zSum.includes('reported'), q('.summary .vram', tZero)]).toEqual([false, false, null]);
  });

  it('lists published weights in their own optgroup, switches size, drops on arch change, and preserves MuSGD from ?from=', async () => {
    const { api, target } = await open();
    expect(archVal(target)).toBe('folo-s');
    const group = await until(() => q('optgroup[label="Published weights"]', sel(target, 'weights')), 'the published group');
    expect(q('option[value="folo-n-coco"]', group)).not.toBeNull();
    expect((await until(() => q('option[value="m_shapes_s"]', sel(target, 'weights')), 'the run models')).parentElement).not.toBe(group);
    chooseOpt(sel(target, 'weights'), 'folo-n-coco');
    expect([archVal(target), sel(target, 'weights').value, Boolean(q('.a-from', target)), q('#weights-about', target)]).toEqual(['folo-n', 'folo-n-coco', true, null]);
    click(q<HTMLButtonElement>('button[aria-controls="weights-about"]', target)!);
    expect([Boolean(q('#weights-about', target)), rvVal(target, 'Model'), rvVal(target, 'Start from')]).toEqual([true, 'folo-n', 'folo-n-coco']);
    await until(() => cli(target).includes('--weights folo-n-coco'), 'the command');
    const create = vi.spyOn(api, 'createRun');
    await submitForm(target);
    expect(create.mock.calls[0]![0]).toMatchObject({ arch: 'folo-n', weights: 'folo-n-coco' });

    const { target: t2 } = await open();
    await until(() => q('option[value="folo-n-coco"]', sel(t2, 'weights')), 'the published weights');
    chooseOpt(sel(t2, 'weights'), 'folo-n-coco');
    click(inp(t2, 'input[name="arch"][value="folo-m"]'));
    expect([sel(t2, 'weights').value, q('.a-from', t2)]).toEqual(['none', null]);

    const muApi = new MockApi('gpu-unplugged', 0);
    const made = await muApi.createRun({ ...(await muApi.run('run_a2f0')).config, name: 'shapes-musgd', device: 'cpu', optimizer: 'musgd' });
    const { target: tMu } = await open(`?from=${made.id}`, 'gpu-unplugged', muApi);
    const optSel = sel(tMu, 'opt');
    expect([...optSel.options].map((o) => o.value)).toEqual(['auto', 'sgd', 'adamw', 'musgd']);
    expect([optSel.value, optSel.options[optSel.selectedIndex]?.textContent?.trim()]).toEqual(['musgd', 'MuSGD']);
  });
});

describe('New run: server figures, refusals, ?weights=, name-only estimate skip, and Escape cancel', () => {
  it('shows server close_mosaic, routes amp 501 refusals (submit & estimate) to the field, and clears when switched off', async () => {
    const cmApi = new MockApi('normal', 0);
    const realCm = cmApi.estimateRun.bind(cmApi);
    vi.spyOn(cmApi, 'estimateRun').mockImplementation(async (b) => ({ ...(await realCm(b)), close_mosaic: 3 }));
    const { target: tCm } = await open('', 'normal', cmApi);
    await until(() => q('#close-hint', tCm)?.textContent?.includes('last 3 epochs'), "the server's count");

    // 501 on submit in amp-refused scenario -> disables switch, shows remedy without toast.
    const err = vi.spyOn(toast, 'error');
    const { target: tRef } = await open('', 'amp-refused');
    click(await until(() => inp(tRef, 'input#amp'), 'the switch'));
    await submitForm(tRef);
    expect(err).not.toHaveBeenCalled();
    await until(() => q('#amp-why', tRef), 'the remedy');
    const swRef = inp(tRef, 'input#amp');
    expect([swRef.disabled, swRef.checked, q('#amp-error', tRef), q('.amp [role="alert"]', tRef), q('#start-why', tRef)]).toEqual([true, false, null, null, null]);
    expect(qa('.amp button', tRef).some((b) => /full precision/i.test(b.textContent ?? ''))).toBe(false);
    expect(q('.amp pre.line', tRef)?.textContent).toBe('folo serve --tensor-cores');
    const rep = q<HTMLDetailsElement>('.amp details.report', tRef)!;
    expect(rep.open).toBe(false);
    expect(q('pre', rep)?.textContent).toMatch(/^Mixed-precision training \(amp\) needs a GPU with tensor cores/i);

    // 501 from estimateRun shown before Start, cleared by toggle, recovery, or network failure.
    const estApi = new MockApi('normal', 0);
    const realEst = estApi.estimateRun.bind(estApi);
    let [refuse, down] = [true, false];
    vi.spyOn(estApi, 'estimateRun').mockImplementation(async (b) => {
      if (down) throw new TypeError('Failed to fetch');
      if (b.amp && refuse) throw new ApiError(501, 'not_supported', 'mixed-precision training (amp) needs a GPU with tensor cores');
      return realEst(b);
    });
    const { target: tEst } = await open('', 'normal', estApi);
    const swEst = await until(() => inp(tEst, 'input#amp'), 'the switch');
    click(swEst);
    await until(() => q('#amp-error', tEst), 'the refusal at the field');
    expect(q('#start-why', tEst)?.textContent).toMatch(/^Mixed precision: /);
    click(swEst);
    expect([q('#amp-error', tEst), q('#start-why', tEst)]).toEqual([null, null]);
    click(swEst);
    await until(() => q('#amp-error', tEst), 'the refusal again');
    refuse = false;
    typeIn(inp(tEst, 'input#seed'), '5');
    await until(() => !q('#amp-error', tEst), 'the refusal answered');
    expect(q('#start-why', tEst)).toBeNull();
    refuse = true;
    typeIn(inp(tEst, 'input#seed'), '6');
    await until(() => q('#amp-error', tEst), 'refused once more');
    down = true;
    typeIn(inp(tEst, 'input#seed'), '7');
    await until(() => !q('#amp-error', tEst), 'the refusal let go');
    expect(q('#start-why', tEst)).toBeNull();

    // 501 from createRun holds Start while switch stays on, releases once toggled off.
    const crApi = new MockApi('normal', 0);
    vi.spyOn(crApi, 'createRun').mockRejectedValue(new ApiError(501, 'not_supported', 'mixed-precision training (amp) needs a GPU with tensor cores'));
    const { target: tCr } = await open('', 'normal', crApi);
    const swCr = await until(() => inp(tCr, 'input#amp'), 'the switch');
    click(swCr);
    await submitForm(tCr);
    await until(() => q('#amp-error', tCr), 'the refusal');
    expect(q('#start-why', tCr)?.textContent).toMatch(/^Mixed precision: /);
    expect(qa('.amp button', tCr).some((b) => /full precision/i.test(b.textContent ?? ''))).toBe(false);
    click(swCr);
    expect([q('#amp-error', tCr), q('.amp [role="alert"]', tCr), q('#start-why', tCr)]).toEqual([null, null, null]);
  });

  it('handles ?weights= prefill, missing/fused/failed catalog + Retry, and ?from=&weights=none override', async () => {
    const { target } = await open('?weights=m_fast_n');
    await until(() => sel(target, 'weights').value === 'm_fast_n', 'weights prefilled');
    expect(archVal(target)).toBe('folo-n');

    const { target: tMiss } = await open('?weights=m_missing');
    await until(() => toast.items.some((t) => t.title === 'Linked weights not found'), 'missing weights toast');
    expect(sel(tMiss, 'weights').value).toBe('none');

    // Catalog 503 holds Start/draft/estimate/CLI, recovers on Retry, and rejects fused weights.
    const api = new MockApi('normal', 0);
    const realModels = api.models.bind(api);
    const estSpy = vi.spyOn(api, 'estimateRun');
    let mode: 'fail' | 'ok' | 'fused' = 'fail';
    vi.spyOn(api, 'models').mockImplementation(async () => {
      if (mode === 'fail') throw new ApiError(503, 'unavailable', 'models catalog down');
      const list = await realModels();
      return mode === 'fused' ? list.map((m) => (m.id === 'm_fast_n' ? { ...m, fused: true } : m)) : list;
    });
    const { target: tFail } = await open('?weights=m_fast_n', 'normal', api);
    const errToast = await until(() => toast.items.find((t) => t.title === 'Could not load linked weights'), 'load error toast');
    expect([errToast.action?.label, errToast.timeout, q<HTMLButtonElement>('button[type="submit"]', tFail)!.disabled, sessionStorage.length, q('.cli code', tFail)]).toEqual([
      'Retry', 0, true, 0, null,
    ]);
    expect(estSpy).not.toHaveBeenCalled();
    expect(q('.cli .cli-note', tFail)?.textContent).toMatch(/linked weights/i);

    mode = 'ok';
    errToast.action!.run();
    await until(() => sel(tFail, 'weights').value === 'm_fast_n', 'recovered weights');
    expect([archVal(tFail), toast.items.some((t) => t.title === 'Could not load linked weights'), q<HTMLButtonElement>('button[type="submit"]', tFail)!.disabled]).toEqual([
      'folo-n', false, false,
    ]);

    for (const t of [...toast.items]) toast.dismiss(t.id);
    mode = 'fused';
    const { target: tFused } = await open('?weights=m_fast_n', 'normal', api);
    await until(() => toast.items.some((t) => t.title === 'Cannot fine-tune from fused weights'), 'fused weights toast');
    expect(sel(tFused, 'weights').value).toBe('none');

    // Explicit ?weights=none overrides source run weights on ?from=.
    const fApi = new MockApi('normal', 0);
    const made = await fApi.createRun({ ...(await fApi.run('run_a2f0')).config, name: 'shapes-ft', arch: 'folo-n', weights: 'm_fast_n', device: 'cpu' });
    const { target: tNone } = await open(`?from=${made.id}&weights=none`, 'normal', fApi);
    await until(() => inp(tNone, 'input#name').value.includes('shapes-ft'), 'copied run');
    expect(sel(tNone, 'weights').value).toBe('none');
  });

  it('skips redundant estimate calls on name-only edits and handles page-level Escape guardrails', async () => {
    const api = new MockApi('normal', 0);
    const real = api.estimateRun.bind(api);
    const ask = vi.spyOn(api, 'estimateRun').mockImplementation(async (b) => ({ ...(await real(b)), cli: `folo train --data D:/x --name ${b.name}` }));
    const { target } = await open('', 'normal', api);
    await until(() => cli(target).includes('D:/x'), "the server's command");
    const callsBefore = ask.mock.calls.length;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    typeIn(inp(target, 'input#name'), 'renamed-only');
    await tickFake(400);
    expect([ask.mock.calls.length, cli(target).includes('--name renamed-only')]).toEqual([callsBefore, true]);

    resetSubcase();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { target: tEsc } = await open();
    const form = q('form', tEsc)!;
    for (const s of ['input#name', 'select#device']) {
      fireKey(q(s, tEsc)!, 'Escape');
      expect(go).not.toHaveBeenCalled();
    }
    const overlays: (() => HTMLElement)[] = [
      () => Object.assign(hostEl('dialog'), { open: true }),
      () => { const d = hostEl('div'); d.id = 'folo-tooltip'; d.dataset.show = ''; return d; },
      () => Object.assign(hostEl('span'), { className: 'info-pop open' }),
    ];
    for (const make of overlays) {
      const el = make();
      fireKey(form, 'Escape');
      expect(go).not.toHaveBeenCalled();
      el.remove();
    }
    fireKey(form, 'Escape');
    flushSync();
    expect(go).toHaveBeenCalledWith('/runs');
  });
});
