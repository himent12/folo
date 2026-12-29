// @vitest-environment happy-dom
// Consolidated New Run page tests: device/OOM recovery, schedule/chrome/phone/imgsz/a11y, cloud runs, URL links/drafts/datasets/keyboard/naming/queue, mixed precision, o2o head, estimates, weights, and server refusals.
import { flush, tick } from 'fw';
import { afterEach, describe, expect, it, vi, type MockInstance } from 'vitest';
import { ApiError } from '$lib/api/index';
import { RECHECK } from '$lib/api/datasetReads';
import { MockApi, type Scenario } from '$lib/api/mock';
import { RTX_4090 } from '$lib/api/mock/cloud';
import type { RunEstimate, TrainConfig } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { page } from '$lib/shell/crumbs';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { errorDetail, toast } from '$lib/ui/toast';
import {
  btn, chooseOpt, click, deferred, fireKey, hostEl, openRunNew, q, qa, resetSubcase,
  setViewportWidth, stubClipboard, submitForm, teardownRoute, textOf, tickFake, typeIn, unmountViews, until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (query = '', opts: { scenario?: Scenario; api?: MockApi; clearSession?: boolean; waitFor?: 'name' | 'dataset' | 'none'; stubRouterGo?: boolean } = {}) =>
  openRunNew({ query, scenario: opts.scenario ?? 'gpu-unplugged', api: opts.api, clearSession: opts.clearSession ?? true, waitFor: opts.waitFor, stubRouterGo: opts.stubRouterGo });
const openNormal = (query = '', scenario: Scenario = 'normal', api?: MockApi) => open(query, { scenario, api });
const mkApi = (scenario: Scenario = 'gpu-unplugged', patch?: (a: MockApi) => void) => { const a = new MockApi(scenario, 0); patch?.(a); return a; };
const sel = (t: HTMLElement, id: string) => q<HTMLSelectElement>(`select#${id}`, t)!;
const inp = (t: HTMLElement, id: string) => q<HTMLInputElement>(id.includes('[') || id.includes('#') ? id : `input#${id}`, t)!;
const val = (t: HTMLElement, id: string) => inp(t, id).value;
const segVal = (t: HTMLElement, id: string) => q(`#${id} [aria-checked="true"]`, t)?.textContent?.trim();
const dsVal = (t: HTMLElement) => q<HTMLInputElement>('input[name="dataset"]:checked', t)?.value;
const archVal = (t: HTMLElement) => q<HTMLInputElement>('input[name="arch"]:checked', t)?.value;
const cli = (t: HTMLElement) => q('.cli code', t)!.textContent!;
const rvRow = (t: HTMLElement, key: string) => qa('.summary .rv', t).find((r) => q('.rv-k', r)?.textContent === key);
const rvVal = (t: HTMLElement, key: string) => rvRow(t, key)?.querySelector('.rv-v')?.textContent;
const estDd = (t: HTMLElement, label: string) => qa('.summary .est dt', t).find((d) => d.textContent === label)?.nextElementSibling;
const basis = (t: HTMLElement) => q('.summary .est-how > summary', t)?.textContent ?? '';
const startsAre = (t: HTMLElement, disabled: boolean) => { const bs = qa<HTMLButtonElement>('button[type="submit"]', t); return bs.length > 0 && bs.every((b) => b.disabled === disabled); };
const asked = (spy: { mock: { calls: unknown[][] } }, id: string) => spy.mock.calls.filter((c) => c[0] === id || (c[0] as { dataset_id?: string })?.dataset_id === id).length;

describe('New run: unavailable devices, OOM recovery, schedule, chrome, phone, and a11y', () => {
  it('reports unavailable/draft GPU devices at Device field and lets Use Auto recover', async () => {
    const { api, target } = await open();
    await until(() => q('select#device option[value="gpu:1"]', target));
    const name = val(target, 'name'); chooseOpt(sel(target, 'device'), 'gpu:1');
    const create = vi.spyOn(api, 'createRun'); await submitForm(target);
    const msg = await until(() => q('#device-error', target), 'the device error'); expect(create).toHaveBeenCalledOnce();
    await until(() => msg.textContent === 'GPU 1 (gpu:1) is no longer available. Pick Auto, GPU 0 (gpu:0) or CPU.', 'the short line');
    const detail = q('.dev-detail', target)!;
    expect([q('summary', detail)?.textContent, detail.textContent?.includes('This machine has gpu:0 (NVIDIA GeForce RTX 4080 SUPER, vulkan), cpu'), detail.textContent?.includes('`')]).toEqual(['Technical details', true, false]);
    const opt = await until(() => { const o = q<HTMLOptionElement>('select#device option[value="gpu:1"]', target); return o?.textContent?.includes('not found') ? o : null; });
    expect([opt.selected, val(target, 'name'), startsAre(target, true), q('#start-why', target)?.textContent]).toEqual([true, name, true, 'Device: GPU 1 (gpu:1) is not available.']);
    expect(qa('.start button[type="submit"], .dock button[type="submit"]', target).map((b) => b.getAttribute('aria-describedby'))).toEqual(['start-why', 'dock-why']);
    const dSel = sel(target, 'device'); expect([dSel.getAttribute('aria-invalid'), dSel.getAttribute('aria-describedby')]).toEqual(['true', 'device-error']);
    dSel.blur(); q<HTMLButtonElement>('#start-why button', target)!.click(); await until(() => document.activeElement === dSel, 'focus on Device');
    click(btn(target, 'Use Auto', '.dev-err button'));
    expect([dSel.value, q('#device-error', target), q('#start-why', target), dSel.hasAttribute('aria-invalid')]).toEqual(['auto', null, null, false]);

    const api2 = mkApi(), first = await open('', { api: api2 });
    await until(() => q('select#device option[value="gpu:1"]', first.target));
    chooseOpt(sel(first.target, 'device'), 'gpu:1'); expect(q('#device-error', first.target)).toBeNull(); unmountViews();
    (api2 as unknown as { state: { unplugged: boolean } }).state.unplugged = true;
    const c2 = vi.spyOn(api2, 'createRun'), { target: t2 } = await open('', { api: api2, clearSession: false });
    expect(sel(t2, 'device').value).toBe('gpu:1');
    expect((await until(() => q('#device-error', t2), 'the device error')).textContent).toBe('GPU 1 (gpu:1) is no longer available. Pick Auto, GPU 0 (gpu:0) or CPU.');
    expect([q('.dev-detail', t2), startsAre(t2, true), q('#start-why', t2)?.textContent]).toEqual([null, true, 'Device: GPU 1 (gpu:1) is not available.']);
    await submitForm(t2); expect(c2).not.toHaveBeenCalled();
    chooseOpt(sel(t2, 'device'), 'gpu:0'); expect([q('#device-error', t2), q('#start-why', t2)]).toEqual([null, null]);
  });

  it('normalizes copied device spelling and reports 501 GPU refusal', async () => {
    const api3 = mkApi(), realRun = api3.run.bind(api3);
    vi.spyOn(api3, 'run').mockImplementation(async (id: string) => ({ ...(await realRun(id)), config: { ...(await realRun(id)).config, device: ' GPU:00' as 'gpu:0' } }));
    const { target: t3 } = await open('?from=run_a2f0', { api: api3 });
    await until(() => sel(t3, 'device').value === 'gpu:0', 'the copied device');
    expect([q('#device-error', t3), (q('#start-why', t3)?.textContent ?? '').includes('Device')]).toEqual([null, false]);
    chooseOpt(sel(t3, 'device'), 'gpu:0');
    vi.spyOn(api3, 'createRun').mockRejectedValue(new ApiError(501, 'not_implemented', 'device gpu:0 cannot be used by this build', 'use device `cpu` (or `auto`, which falls back to the CPU)'));
    await submitForm(t3);
    expect((await until(() => q('#device-error', t3))).textContent).toBe('This server cannot train on GPU 0 (gpu:0). Pick Auto or CPU.');
    expect(q('.dev-detail p', t3)?.textContent).toBe('Device gpu:0 cannot be used by this build. Use device cpu (or auto, which falls back to the CPU).');
  });

  it('shows OOM diff notes and handles memory_bytes 0', async () => {
    const { target } = await open('?from=run_a2f0&batch=16'), note = await until(() => q('.oom-note', target));
    expect(textOf(note)).toMatch(/shapes-hard-m ran out of GPU memory at batch 32\. Batch 16 still won't fit: ~26\.\d GiB of 16\.0 GiB\./);
    expect([segVal(target, 'batch'), q('#batch', target)!.closest('.field')!.querySelector('.with-was .was')?.textContent, segVal(target, 'imgsz'), q('#imgsz', target)!.closest('.field')!.querySelector('.was')]).toEqual(['16', 'was 32', '960', null]);

    const { target: tFit } = await open('?from=run_a2f0&batch=8');
    expect(textOf(await until(() => (q('.oom-note', tFit)?.textContent?.includes('Now') ? q('.oom-note', tFit) : null), 'the note'))).toMatch(/at batch 32\. Now batch 8 · ~13\.\d GiB\./);

    const { target: tBad } = await open('?from=run_a2f0&imgsz=333'); await until(() => q('.oom-note', tBad));
    expect([segVal(tBad, 'imgsz'), q('#imgsz', tBad)!.closest('.field')!.querySelector('.was')]).toEqual(['960', null]);

    const zApi = mkApi('normal'), zSys = zApi.system.bind(zApi);
    vi.spyOn(zApi, 'system').mockImplementation(async () => ({ ...(await zSys()), gpus: (await zSys()).gpus.map((g) => ({ ...g, memory_bytes: 0 })) }));
    const { target: tZ } = await openNormal('?from=run_a2f0&batch=16', 'normal', zApi);
    const zNote = textOf(await until(() => (q('.oom-note', tZ)?.textContent?.includes('Now') ? q('.oom-note', tZ) : null), 'the note'));
    expect(zNote).toMatch(/at batch 32\. Now batch 16 · ~[\d.]+ GiB · this GPU doesn't report its memory, so the fit can't be checked\./); expect(zNote).not.toContain("won't fit");
  });

  it('promotes fitting OOM fix to primary and recovers fit across A->B->A revert', async () => {
    const { target: tFix } = await openNormal('?from=run_a2f0&batch=16');
    const fix = await until(() => qa('.start .btn.primary', tFix).find((b) => b.textContent?.includes('Use batch 8')), 'the fix');
    expect(fix.textContent).toMatch(/Use batch 8 · ~13\.\d GiB/);
    const startBtn = q<HTMLButtonElement>('.start button[type="submit"]', tFix)!;
    expect([startBtn.className.includes('secondary'), startBtn.getAttribute('aria-describedby')?.includes('rail-nofit'), qa('.dock .btn', tFix).map(textOf)]).toEqual([true, true, ['Use batch 8']]);
    click(fix); expect(segVal(tFix, 'batch')).toBe('8');
    await until(() => !q('#rail-nofit', tFix), 'the fit');
    await until(() => q('.start button[type="submit"]', tFix)?.className.includes('primary'), 'Start as the primary');
    expect(qa('.start .btn.primary', tFix)).toHaveLength(1);

    const rApi = mkApi('normal'), realEst = rApi.estimateRun.bind(rApi), held = deferred(); let [answeredA, fitAsks] = [false, 0];
    vi.spyOn(rApi, 'estimateRun').mockImplementation(async (b) => {
      if (b.arch === 'folo-m' && b.imgsz === 960 && b.batch === 16) return realEst(b).finally(() => (answeredA = true));
      if (answeredA) fitAsks++; await held.promise; return realEst(b);
    });
    const { target: tRev } = await openNormal('?from=run_a2f0&batch=16', 'normal', rApi);
    await until(() => fitAsks > 0, "A's fit, after A's estimate");
    expect(q('.start .btn.primary', tRev)?.textContent?.trim()).toBe('Finding settings that fit');
    click(btn(tRev, '32', '#batch [role="radio"]')); click(btn(tRev, '16', '#batch [role="radio"]')); held.resolve();
    expect((await until(() => qa('.start .btn.primary', tRev).find((b) => b.textContent?.includes('Use batch 8')), 'the fit')).textContent).toMatch(/Use batch 8 · ~13\.\d GiB/);
  });

  it('explains optimizer steps, warns on short runs, and caps close mosaic', async () => {
    const { target } = await open(), est = q('.summary .est', target)!, steps = q<HTMLButtonElement>('dd button.steps', est)!;
    expect([q('.short', target), q('dt', est)?.textContent, steps.textContent, q('dd.sched-acc', est)?.textContent, steps.getAttribute('aria-expanded')]).toEqual([
      null, 'Schedule', '30 optimizer steps / epoch. How the steps are counted', '4 batches per optimizer step · effective batch 64', 'false',
    ]);
    const why = () => document.getElementById(steps.getAttribute('aria-controls')!)?.textContent?.trim();
    click(steps); const line = document.getElementById(steps.getAttribute('aria-controls')!)!;
    expect([steps.getAttribute('aria-expanded'), line.tagName, est.contains(line), why()]).toEqual(['true', 'DD', true, '120 batches of 16 an epoch, 4 to each optimizer step.']);
    click(q<HTMLButtonElement>('#batch button[role="radio"]:nth-child(4)', target)!);
    expect([why(), q('dd.sched-acc', est)]).toEqual(['30 batches of 64 an epoch, one optimizer step each.', null]);

    click(q<HTMLButtonElement>('#batch button[role="radio"]:nth-child(2)', target)!); typeIn(inp(target, 'epochs'), 5);
    const warn = await until(() => q('.summary .short', target));
    expect([q('p.callout', warn)?.textContent?.includes('150 optimizer steps'), q('button.fix', warn)]).toEqual([true, null]);
    const more = q<HTMLButtonElement>('button.more', warn)!; click(more);
    const text = textOf(q(`#${more.getAttribute('aria-controls')}`, warn));
    expect([more.getAttribute('aria-expanded'), text.includes('Warmup takes 90 of the 150 optimizer steps'), /lr0|warmup_epochs/.test(text)]).toEqual(['true', true, false]);
    click(q<HTMLButtonElement>('button.fix', warn)!); expect([val(target, 'epochs'), q('.short', target)]).toEqual(['7', null]);
    typeIn(inp(target, 'epochs'), 8); expect(val(target, 'close')).toBe('4');
    typeIn(inp(target, 'close'), 8); expect(q('#close-hint', target)?.textContent).toContain('last 4 epochs');
    typeIn(inp(target, 'epochs'), 100); expect(q('#close-hint', target)?.textContent).not.toContain('4 epochs');

    const { target: t2 } = await open(); await until(() => qa('select#weights option', t2).length > 1, 'weights to start from');
    chooseOpt(sel(t2, 'weights'), qa<HTMLOptionElement>('select#weights option', t2)[1]!.value); typeIn(inp(t2, 'epochs'), 5);
    const w2 = await until(() => q('.summary .short', t2)); expect(q('p.callout span', w2)?.textContent?.trim()).toBe('Mostly warmup: 90 of 150 optimizer steps.');
    click(q<HTMLButtonElement>('button.more', w2)!); expect([w2.textContent?.includes('Too short'), w2.textContent?.includes('Warmup takes 90 of the 150 optimizer steps')]).toEqual([false, true]);
    click(q<HTMLButtonElement>('button.fix', w2)!); expect([val(t2, 'epochs'), q('.short', t2)]).toEqual(['6', null]);

    const { target: t3 } = await open('?dataset=ds_shapes'); click(q<HTMLButtonElement>('#batch button[role="radio"]:nth-child(3)', t3)!); typeIn(inp(t3, 'epochs'), 5);
    const w3 = await until(() => q('.summary .short', t3)); expect(q('p.callout span', w3)?.textContent?.trim()).toBe('Too short to learn: 65 optimizer steps.');
    click(q<HTMLButtonElement>('button.more', w3)!); expect(q('button.fix', w3)?.textContent).toBe('Train 16 epochs');
  });

  it('checks chrome/a11y, phone arch picker, and small-dataset imgsz', async () => {
    unmountViews(); const before = page.creators, { target: tA, unmount } = await open(), aug = q<HTMLButtonElement>('.aug-toggle', tA)!;
    expect([page.ownsCreate, document.documentElement.hasAttribute('data-dock'), aug.getAttribute('aria-expanded'), q('#aug-body', tA)?.classList.contains('shut')]).toEqual([true, true, 'false', true]);
    click(aug); expect([aug.getAttribute('aria-expanded'), q('#aug-body', tA)?.classList.contains('shut')]).toEqual(['true', false]);
    click(inp(tA, 'input[name="arch"][value="folo-n"]')); const wSel = sel(tA, 'weights');
    await until(() => q('option:not([value="none"])', wSel), 'trained folo-n weights');
    const ids = [...wSel.options].map((o) => o.value); expect([ids.includes('m_fast_n'), ids.includes('m_fast_n_f16')]).toEqual([true, false]);
    q<HTMLDetailsElement>('#sec-train details.advanced', tA)!.open = true; flush();
    expect([undescribedFields(tA), document.getElementById(q('#batch', tA)!.getAttribute('aria-describedby')!)?.textContent, q('#imgsz', tA)!.getAttribute('aria-describedby')]).toEqual([[], 'Images per batch. Lower it if GPU memory runs out.', 'imgsz-hint']);
    const seed = typeIn(inp(tA, 'seed'), '-1'); expect([undescribedFields(tA), seed.getAttribute('aria-describedby')]).toEqual([[], 'seed-error']);
    const epochs = inp(tA, 'epochs'); expect(epochs.hasAttribute('aria-invalid')).toBe(false); typeIn(epochs, '0');
    expect([epochs.getAttribute('aria-invalid'), epochs.getAttribute('aria-describedby'), q('#dock-why', tA)?.textContent?.includes(q('#epochs-error', tA)!.textContent!)]).toEqual(['true', 'epochs-error', true]);
    unmount(); expect([page.creators, document.documentElement.hasAttribute('data-dock')]).toEqual([before, false]);

    setViewportWidth(390); const { target: tPh } = await open(), compare = q<HTMLDetailsElement>('details.a-compare', tPh)!;
    expect(compare.open).toBe(false); click(qa<HTMLButtonElement>('#arch-pick button', tPh)[2]!); expect(q<HTMLInputElement>('input[name="arch"]:checked', compare)?.value).toBe('folo-m');
    compare.open = true; compare.dispatchEvent(new Event('toggle')); flush(); expect([q('#arch-pick', tPh), q('.a-sel', tPh)]).toEqual([null, null]);
    click(qa<HTMLInputElement>('input[name="arch"]', compare)[0]!); compare.open = false; compare.dispatchEvent(new Event('toggle')); flush(); expect(segVal(tPh, 'arch-pick')).toBe('N');

    const sApi = mkApi(), realImgs = sApi.datasetImages.bind(sApi);
    vi.spyOn(sApi, 'datasetImages').mockImplementation(async (id, query) => { if (id !== 'ds_shapes') throw new Error('listing failed'); const r = await realImgs(id, query); return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) }; });
    const { target: tSm } = await open('?dataset=ds_shapes', { api: sApi });
    await until(() => segVal(tSm, 'imgsz') === '320', 'image size 320'); expect(q('#imgsz', tSm)!.closest('.field')!.textContent).toContain('images are all 320 px');
    click(inp(tSm, 'input[name="dataset"]:not([value="ds_shapes"])')); await until(() => segVal(tSm, 'imgsz') === '640', 'back to 640');

    const wApi = mkApi(), list = vi.spyOn(wApi, 'datasetImages').mockResolvedValue({ total: 1, images: [{ id: 'img_0', file: 'a.jpg', split: 'train', width: 320, height: 320, boxes: [] }] });
    const { target: tWin } = await open('?imgsz=960', { api: wApi });
    await until(() => list.mock.results.length, 'the image sizes'); await list.mock.results.at(-1)!.value; await tick(); flush(); expect(segVal(tWin, 'imgsz')).toBe('960');
  });
});

describe('New run: Run on cloud', () => {
  const openCloud = (scenario: Scenario, query = '', api?: MockApi) => open(query, { scenario, api, waitFor: 'dataset', stubRouterGo: true });
  const summary = (t: HTMLElement, label: string) => textOf(estDd(t, label));
  async function onRunPod(t: HTMLElement) {
    await until(() => q('select#runon option[value="cc_4d2a"]', t), 'the connection'); chooseOpt(sel(t, 'runon'), 'cc_4d2a');
    await until(() => q('#offer-hint .price', t), 'the preselected GPU'); await until(() => q('.summary .cost-note', t), 'the cost');
  }
  async function start(api: MockApi, t: HTMLElement): Promise<TrainConfig> {
    const create = vi.spyOn(api, 'createRun'); await submitForm(t); await until(() => create.mock.calls.length, 'the request'); return create.mock.calls[0]![0];
  }

  it('gates Run on and sends compute config', async () => {
    const { api: aOff, target: tOff } = await openCloud('cloud-off'); await until(() => q('select#device', tOff), 'the device');
    expect([q('select#runon', tOff), 'compute' in (await start(aOff, tOff))]).toEqual([null, false]);

    const { api: aNone, target: tNone } = await openCloud('cloud-none');
    expect((await until(() => q('#runon-hint a', tNone), 'the hint')).getAttribute('href')).toBe('#/settings?section=cloud');
    expect([qa('select#runon option', tNone).map(textOf), q('select#offer', tNone)]).toEqual([['This machine'], null]);
    const cfgNone = await start(aNone, tNone); expect(['compute' in cfgNone, cfgNone.device]).toEqual([false, 'auto']);

    const { target: tTr } = await openCloud('cloud-trouble'), opt = await until(() => q<HTMLOptionElement>('select#runon option[value="cc_4d2a"]', tTr), 'the connection');
    expect([opt.disabled, textOf(opt).includes('RunPod rejected this API key')]).toEqual([true, true]);

    const { api, target } = await openCloud('normal'); expect(q('select#offer', target)).toBeNull(); await onRunPod(target);
    const offer = sel(target, 'offer'), hours = inp(target, 'hours');
    expect([offer.value, q<HTMLOptionElement>('option[value="NVIDIA A100 80GB PCIe@secure"]', offer)!.disabled, q('select#device', target), Number(hours.value) >= 1]).toEqual(['NVIDIA RTX A4000@community', true, null, true]);
    expect([rvVal(target, 'Runs on'), textOf(target).includes('Billing can continue until release is confirmed.'), summary(target, 'Est. at limit')]).toEqual(['RunPod · RTX A4000', true, `$${(0.17 * Number(hours.value)).toFixed(2)} at ${hours.value} h`]);
    expect(summary(target, 'Est. cost')).toMatch(/^\$\d+\.\d\d–\$\d+\.\d\d$/);
    const config = await start(api, target);
    expect([config.compute, config.device]).toEqual([{ connection_id: 'cc_4d2a', offer_id: 'NVIDIA RTX A4000@community', max_hours: Number(hours.value) }, 'auto']);
  });

  it('validates hours, routes cloud refusals, and copies cloud runs with vanished-GPU fallback', async () => {
    const { api: aVal, target: tVal } = await openCloud('normal'); await onRunPod(tVal); const hEl = inp(tVal, 'hours');
    typeIn(hEl, '1000'); expect(textOf(await until(() => q('#hours-error', tVal), 'the error'))).toBe('From 0.25 to 720 hours.');
    expect(q<HTMLButtonElement>('.start button[type="submit"]', tVal)!.disabled).toBe(true);
    for (const v of ['1000', '-3', '0', '']) { typeIn(hEl, v); expect([summary(tVal, 'Est. at limit'), summary(tVal, 'Est. time') !== 'Estimating…']).toEqual(['', true]); expect(summary(tVal, 'Est. cost')).toMatch(/^\$\d+\.\d\d–\$\d+\.\d\d$/); }
    typeIn(hEl, '2');

    const offers = vi.spyOn(aVal, 'cloudOffers');
    vi.spyOn(aVal, 'createRun').mockRejectedValueOnce(new ApiError(409, 'cloud_refused', 'RunPod has no RTX A4000 available right now', 'Pick another GPU.'));
    await submitForm(tVal); expect(textOf(await until(() => q('#offer-error', tVal), 'the GPU error'))).toBe('RunPod has no RTX A4000 available right now.');
    await until(() => offers.mock.calls.length, 'offers re-read'); chooseOpt(sel(tVal, 'offer'), RTX_4090.id); await until(() => !q('#offer-error', tVal), 'error cleared');
    vi.spyOn(aVal, 'createRun').mockRejectedValueOnce(new ApiError(404, 'connection_not_found', "no cloud connection 'cc_4d2a'"));
    await submitForm(tVal); expect(textOf(await until(() => q('#runon-error', tVal), 'the Run on error'))).toBe("No cloud connection 'cc_4d2a'.");

    const { api: a2, target: t2 } = await openCloud('normal'); await onRunPod(t2);
    vi.spyOn(a2, 'createRun').mockRejectedValueOnce(new ApiError(400, 'invalid_config', '`compute.max_hours` must be from 0.25 to 720 hours, not 3'));
    await submitForm(t2); expect(textOf(await until(() => q('#hours-error', t2), 'hours error'))).toBe('compute.max_hours must be from 0.25 to 720 hours, not 3.');

    const { target: tCp } = await openCloud('normal', '?from=run_c3d5');
    await until(() => sel(tCp, 'offer')?.value === RTX_4090.id, 'copied GPU'); expect([sel(tCp, 'runon').value, val(tCp, 'hours')]).toEqual(['cc_4d2a', '2']); unmountViews();

    const aGone = mkApi('normal'), real = aGone.cloudOffers.bind(aGone);
    vi.spyOn(aGone, 'cloudOffers').mockImplementation(async (...a) => ({ ...(await real(...a)), offers: (await real(...a)).offers.filter((o) => o.id !== RTX_4090.id) }));
    const { target: tGone } = await open('?from=run_c3d5', { api: aGone, waitFor: 'none', stubRouterGo: true });
    await until(() => q('#runon-hint', tGone)?.textContent?.includes('no longer offers'), 'the note');
    expect([sel(tGone, 'runon').value, q('select#offer', tGone)]).toEqual(['local', null]);
  });
});

describe('New run: URL links, session draft, unavailable datasets, keyboard, naming, queue, and edge states', () => {
  async function fromSeed(seed: number, api = mkApi()) {
    const run = api.run.bind(api); vi.spyOn(api, 'run').mockImplementation(async (id: string) => ({ ...(await run(id)), config: { ...(await run(id)).config, seed } }));
    const res = await open('?from=run_a2f0', { api }); await until(() => (val(res.target, 'name').includes('retry') ? true : null), 'the copy');
    return { ...res, el: inp(res.target, 'seed') };
  }

  it('honors ?epochs=/seed bounds and rejects unsafe copied seeds', async () => {
    const { target: tEp } = await open('?from=run_a2f0&epochs=40'); await until(() => val(tEp, 'epochs') === '40', 'epochs 40');
    const { target: tBig, el: bigEl } = await fromSeed(4294967296);
    expect([bigEl.value, q('#seed-error', tBig), (q('#start-why', tBig)?.textContent ?? '').includes('Seed')]).toEqual(['4294967296', null, false]);

    const why = "The copied run's seed is over 9,007,199,254,740,991, more than Studio holds exactly. Enter a seed.";
    const { api, target, el } = await fromSeed(2 ** 53), cliEl = q('details.cli', target)!;
    expect([el.value, q('#seed-error', target)?.textContent, q('#start-why', target)?.textContent, q('button[aria-label^="Copy"]', cliEl), q('code', cliEl), q('.cli-note', cliEl)?.textContent]).toEqual(['', why, `Seed: ${why}`, null, null, 'Enter a seed first: the command needs one.']);
    unmountViews();
    const { target: t2 } = await open('?from=run_a2f0', { api, clearSession: false }), el2 = inp(t2, 'seed');
    expect([el2.value, q('#seed-error', t2)?.textContent]).toEqual(['', why]);
    typeIn(el2, '12'); expect([q('#seed-error', t2), Boolean(q('details.cli button[aria-label="Copy command"]', t2)), q('details.cli code', t2)?.textContent?.includes('--seed 12')]).toEqual([null, true, true]);
    typeIn(el2, ''); expect(q('#seed-error', t2)?.textContent).toBe('A whole number from 0 to 9,007,199,254,740,991.');
  });

  it('persists and clears session drafts on submit', async () => {
    const { api: dApi, target: tD } = await open(); typeIn(inp(tD, 'name'), 'my-draft'); typeIn(inp(tD, 'epochs'), '7');
    const { target: tD2 } = await open('', { api: dApi, clearSession: false }); expect([val(tD2, 'name'), val(tD2, 'epochs')]).toEqual(['my-draft', '7']);
    vi.spyOn(dApi, 'createRun'); await submitForm(tD2); await until(() => router.route.path.startsWith('/runs/run_'), 'the new run');
    const { target: tD3 } = await open('', { api: dApi, clearSession: false }); expect([val(tD3, 'name') !== 'my-draft', val(tD3, 'epochs')]).toEqual([true, '100']);
  });

  it('overlays dataset query links on session drafts and resets corrupt draft fields', async () => {
    const dApi = mkApi();
    const { target: t4 } = await open('', { api: dApi }); typeIn(inp(t4, 'epochs'), '7'); const first = dsVal(t4)!; expect(first).not.toBe('ds_shapes');
    const { target: t5 } = await open('?dataset=ds_shapes', { api: dApi, clearSession: false }); expect([dsVal(t5), val(t5, 'epochs')]).toEqual(['ds_shapes', '7']);
    click(inp(t5, `input[name="dataset"][value="${first}"]`)); expect(dsVal((await open('?dataset=ds_shapes', { api: dApi, clearSession: false })).target)).toBe(first);

    const { target: t7 } = await open('?dataset=ds_shapes', { api: dApi }); typeIn(inp(t7, 'epochs'), '7');
    const other = qa<HTMLInputElement>('input[name="dataset"]', t7).find((i) => i.value !== 'ds_shapes')!.value;
    router.route = parse(`#/runs/new?dataset=${other}`); await until(() => dsVal(t7) === other, 'the linked dataset');
    expect([val(t7, 'epochs'), /^shapes-/.test(val(t7, 'name'))]).toEqual(['7', false]);
    router.route = parse('#/runs/new?dataset=ds_shapes'); await until(() => dsVal(t7) === 'ds_shapes', 'the first link');
    expect([val(t7, 'epochs'), router.route.path + router.route.query]).toEqual(['7', '/runs/newdataset=ds_shapes']);

    const kept = JSON.parse(sessionStorage.getItem('folo.runNew.draft')!);
    sessionStorage.setItem('folo.runNew.draft', JSON.stringify({ ...kept, augment: { ...kept.augment, hsv: null } }));
    const { target: t8 } = await open('', { api: dApi, clearSession: false });
    expect([val(t8, 'epochs'), JSON.parse(sessionStorage.getItem('folo.runNew.draft')!).augment.hsv]).toEqual(['100', [0.015, 0.7, 0.4]]);
  });

  it('guards missing and removed datasets', async () => {
    const mApi = mkApi();
    const read = vi.spyOn(mApi, 'dataset').mockImplementation(async (id) => id === 'ds_shapes_hard' ? Promise.reject(new ApiError(404, 'path_not_found', 'the folder of dataset shapes-hard is gone')) : MockApi.prototype.dataset.call(mApi, id));
    const images = vi.spyOn(mApi, 'datasetImages'), estimate = vi.spyOn(mApi, 'estimateRun');
    const { target: tMiss } = await open('?dataset=ds_shapes_hard', { api: mApi });
    expect([q('input[name="dataset"][value="ds_shapes_hard"]', tMiss)!.closest('.card')!.querySelector('.badge')?.textContent, startsAre(tMiss, true), q('#start-why', tMiss)?.textContent]).toEqual(['Folder missing', true, 'Dataset: Folder missing: put it back, or pick another dataset.']);
    await new Promise((r) => setTimeout(r, 50)); expect([asked(read, 'ds_shapes_hard'), asked(images, 'ds_shapes_hard'), asked(estimate, 'ds_shapes_hard')]).toEqual([1, 0, 0]);
    const { target: tMiss2 } = await open('?dataset=ds_shapes_hard', { api: mApi, clearSession: false }); await until(() => q('.card .badge', tMiss2)?.textContent === 'Folder missing', 'the mark'); expect(asked(read, 'ds_shapes_hard')).toBe(1);
    read.mockRestore(); vi.spyOn(Date, 'now').mockReturnValue(Date.now() + RECHECK + 1);
    const { target: tMiss3 } = await open('?dataset=ds_shapes_hard', { api: mApi, clearSession: false }); await until(() => startsAre(tMiss3, false), 'Start'); expect(q('.card .badge', tMiss3)).toBeNull();

    resetSubcase(); const a2 = mkApi(), imgs2 = vi.spyOn(a2, 'datasetImages'), est2 = vi.spyOn(a2, 'estimateRun');
    vi.spyOn(a2, 'runs').mockImplementation(async () => { const list = await MockApi.prototype.runs.call(a2); return [{ ...list[0]!, config: { ...list[0]!.config, dataset_id: 'ds_gone' }, dataset: { name: 'shapes-five', classes: [] } }, ...list.slice(1)]; });
    const { target: tGone } = await open('?dataset=ds_gone', { api: a2 }); await until(() => q('#start-why', tGone)?.textContent?.includes('removed'), 'the line');
    expect([dsVal(tGone), q('#start-why', tGone)?.textContent, q('#dataset-error', tGone)?.textContent, asked(imgs2, 'ds_gone'), asked(est2, 'ds_gone')]).toEqual([undefined, 'Dataset: shapes-five was removed: pick a dataset.', 'shapes-five was removed: pick a dataset.', 0, 0]);
    click(inp(tGone, 'input[name="dataset"][value="ds_shapes"]')); await until(() => startsAre(tGone, false), 'Start'); expect(q('#dataset-error', tGone)).toBeNull();
  });

  it('handles keyboard/Seed stepping, run naming, and queue states', async () => {
    const { api, target } = await open(), create = vi.spyOn(api, 'createRun');
    expect([fireKey(inp(target, 'epochs'), 'Enter').defaultPrevented, fireKey(inp(target, 'name'), 'Enter').defaultPrevented]).toEqual([true, true]); await tick(); expect(create).not.toHaveBeenCalled();
    const seed = inp(target, 'seed'), step = (from: string, key: string) => { typeIn(seed, from); const e = fireKey(seed, key); flush(); return [seed.value, e.defaultPrevented]; };
    expect([['7', 'ArrowUp'], ['007', 'ArrowDown'], ['0', 'ArrowDown'], ['9007199254740991', 'ArrowUp'], ['1.5', 'ArrowUp'], ['', 'ArrowDown']].map(([v, k]) => step(v!, k!)))
      .toEqual([['8', true], ['6', true], ['0', true], ['9007199254740991', true], ['1.5', false], ['', false]]);
    typeIn(seed, '0');

    const name = inp(target, 'name'), hint = () => q('#name-hint', target)?.textContent;
    typeIn(name, 'my first run'); expect([hint(), q('#name-error', target)]).toEqual(['Saved as my-first-run: letters, digits, dot, dash and underscore.', null]);
    name.dispatchEvent(new Event('blur')); flush(); expect([name.value, hint()]).toEqual(['my-first-run', undefined]);
    const other = (await api.runs())[0]!.name; typeIn(name, other); expect(hint()).toBe(`A run called ${other} already exists. Pick another name to tell them apart.`);
    typeIn(name, 'x'.repeat(65)); expect([q('#name-error', target)?.textContent, q('#start-why', target)?.textContent]).toEqual(['At most 64 characters (this one has 65).', 'Run name: At most 64 characters (this one has 65).']);
    typeIn(name, 'my second run');

    const tip = q('.start .start-tip', target)!, label = q('button', tip)!.textContent!.trim();
    tip.dispatchEvent(new Event('pointerenter')); await until(() => document.getElementById('folo-tooltip')?.textContent?.includes(label), 'the tooltip');
    expect(qa('#folo-tooltip kbd').map((k) => k.textContent)).toEqual(['Ctrl', '↵']);
    fireKey(inp(target, 'epochs'), 'Enter', { ctrlKey: true }); await until(() => create.mock.calls.length === 1, 'the start'); expect(create.mock.calls[0]![0].name).toBe('my-second-run');

    const said = vi.spyOn(toast, 'success'), { api: qApi, target: tQ } = await open();
    const runs = await qApi.runs(), training = runs.find((r) => r.status === 'running' && !r.cloud)!, waiting = runs.filter((r) => r.queue_position != null).length; expect(waiting).toBe(2);
    const line = await until(() => q('.summary .ahead', tQ), 'the queue line');
    expect(line.textContent?.startsWith(`${training.name} is training and ${waiting} runs wait: this run will be 3rd in the queue`)).toBe(true);
    expect([q('.start button[type="submit"]', tQ)?.textContent?.trim(), q('.dock button[type="submit"]', tQ)?.textContent?.trim()]).toEqual(['Queue run', 'Queue run']);
    const run = { ...(await qApi.run(training.id)), id: 'run_q2', name: 'q-two', status: 'queued' as const, queue_position: waiting + 1 };
    vi.spyOn(qApi, 'createRun').mockResolvedValue(run); await submitForm(tQ); await until(() => said.mock.calls.length, 'the toast');
    expect([said.mock.calls[0]![0], /^3rd in queue · /.test(String(said.mock.calls[0]![1]))]).toEqual(['Queued q-two', true]);

    vi.mocked(qApi.createRun).mockResolvedValue({ ...run, queue_position: 1 }); said.mockClear();
    vi.spyOn(qApi, 'runs').mockResolvedValue(runs.filter((r) => !['queued', 'running', 'stopping'].includes(r.status)));
    const { target: tFree } = await open('', { api: qApi }); expect([q('.summary .ahead', tFree), q('.start button[type="submit"]', tFree)?.textContent?.trim()]).toEqual([null, 'Start training']);
    await submitForm(tFree); await until(() => said.mock.calls.length, 'the toast'); expect(said.mock.calls[0]![0]).toBe('Started q-two');
  });

  it('handles zero-train/empty datasets, cross-size weights, missing ?from=, and remote removal', async () => {
    const zApi = mkApi('gpu-unplugged', (a) => { const realDs = a.dataset.bind(a); vi.spyOn(a, 'dataset').mockImplementation(async (id) => (id === 'ds_shapes' ? { ...(await realDs(id)), splits: { train: 0, val: 0, test: 72 } } : realDs(id))); });
    const zAsk = vi.spyOn(zApi, 'estimateRun'), { target: tZ } = await open('?dataset=ds_shapes', { api: zApi }); await until(() => q('#dataset-error', tZ), 'the dataset error');
    expect([q('#dataset-error', tZ)!.textContent, q('#start-why', tZ)?.textContent, startsAre(tZ, true), qa('.summary .est dd', tZ).map((d) => d.textContent), zAsk.mock.calls.filter(([c]) => c.dataset_id === 'ds_shapes').length]).toEqual([
      'No training images (72 in test). Training needs images in a train split: pick another dataset, or add training images to this one.', 'Dataset: No training images (72 in test).', true, ['—no estimate', '—no estimate'], 0,
    ]);

    const cApi = mkApi(), realM = cApi.models.bind(cApi); vi.spyOn(cApi, 'models').mockImplementation(async (...a) => (await realM(...a)).filter((m) => m.arch === 'folo-n'));
    const { target: tC } = await open('', { api: cApi }); expect(archVal(tC)).toBe('folo-s');
    const wSel = sel(tC, 'weights'), others = await until(() => qa<HTMLOptionElement>('optgroup[label="folo-n: switches the size"] option', wSel).filter((o) => o.value).length || null, 'folo-n models');
    const trained = (await realM()).filter((m) => m.arch === 'folo-n' && m.fused !== true && m.source !== 'published').length;
    expect([others, q('#weights-hint', tC)?.textContent]).toEqual([trained, `No trained folo-s models yet. ${trained} trained folo-n models are in the list: picking one switches the size.`]);
    const opt = q<HTMLOptionElement>('optgroup[label="folo-n: switches the size"] option', wSel)!; chooseOpt(wSel, opt.value);
    expect([archVal(tC), wSel.value, q('#weights-error', tC)]).toEqual(['folo-n', opt.value, null]);
    const est = () => qa('.summary .est > dd.num', tC).map((d) => d.textContent);
    for (const bad of ['99999', '0']) { typeIn(inp(tC, 'epochs'), bad); expect([Boolean(q('#epochs-error', tC)), est()]).toEqual([true, ['—no estimate', '—no estimate']]); }
    typeIn(inp(tC, 'epochs'), '20'); await until(() => !est().includes('—no estimate'), 'the figures'); expect(est()[1]).toMatch(/\d/);

    const { target: tEmpty } = await open('', { scenario: 'empty', waitFor: 'none' }); await until(() => tEmpty.textContent?.includes('Add a dataset first'), 'the empty state');
    expect(qa<HTMLAnchorElement>('a', tEmpty).map((a) => [a.textContent?.trim(), a.getAttribute('href')])).toEqual([['Add dataset', '#/datasets?add=folder'], ['Generate sample set', '#/datasets?add=synthetic']]);

    const mApi = mkApi('gpu-unplugged', (a) => { vi.spyOn(a, 'run').mockRejectedValue(new ApiError(404, 'run_not_found', "run 'run_nope' does not exist", 'list_runs (MCP) or GET /api/runs lists the runs that exist')); });
    await open('?from=run_nope', { api: mApi }); const t = await until(() => toast.items.find((x) => x.title === 'Run to copy not found'), 'the toast');
    expect([t.detail, JSON.stringify(toast.items).includes('MCP')]).toEqual(['It was deleted or the link is wrong. The form starts from the defaults.', false]); unmountViews();
    expect([toast.items.find((x) => x.title === 'Run to copy not found'), errorDetail(new ApiError(404, 'model_not_found', 'No model m_x.', 'list_models (MCP) or GET /api/models lists them')), errorDetail(new ApiError(409, 'busy', 'a run is active', 'stop it first'))]).toEqual([undefined, 'No model m_x.', 'A run is active. Stop it first.']);

    resetSubcase(); vi.useFakeTimers({ shouldAdvanceTime: true });
    const rApi = mkApi(), { target: tRem } = await open('', { api: rApi }), id = await until(() => dsVal(tRem), 'a picked dataset'), dsName = (await rApi.datasets()).find((d) => d.id === id)!.name;
    expect(q('#start-why', tRem)?.textContent ?? '').not.toContain('removed');
    const list = rApi.datasets.bind(rApi); vi.spyOn(rApi, 'datasets').mockImplementation(async () => (await list()).filter((d) => d.id !== id));
    await tickFake(5000); const whyEl = await until(() => (q('#start-why', tRem)?.textContent?.includes('removed') ? q('#start-why', tRem) : null), 'the removal');
    expect([whyEl.textContent?.includes(`${dsName} was removed`), startsAre(tRem, true)]).toEqual([true, true]);
  });
});

describe('New run: server capabilities (amp, o2o head, estimates, weights, CLI, refusals, Escape)', () => {
  const time = (t: HTMLElement) => estDd(t, 'Est. time')?.textContent ?? '';
  const rough = (t: HTMLElement) => estDd(t, 'Est. time')?.classList.contains('rough');

  it('handles mixed precision toggles, remedies, and capability fallback', async () => {
    const { api, target } = await openNormal(), s = await until(() => q<HTMLInputElement>('input#amp', target), 'the switch');
    expect([s.checked, s.disabled, s.getAttribute('role'), s.getAttribute('aria-describedby'), rvVal(target, 'Mixed precision'), cli(target).includes('--amp')]).toEqual([false, false, 'switch', 'amp-hint', 'Off', false]);
    await until(() => basis(target).startsWith('Measured'), "the server's estimate"); const f32 = estDd(target, 'Est. time')!.textContent;
    click(s); expect([rvVal(target, 'Mixed precision'), cli(target).includes('--amp')]).toEqual(['On', true]);
    await until(() => estDd(target, 'Est. time')!.textContent !== f32, 'the new estimate');
    chooseOpt(sel(target, 'device'), 'cpu'); expect([inp(target, 'amp').disabled, inp(target, 'amp').checked, cli(target).includes('--amp')]).toEqual([true, false, false]);
    chooseOpt(sel(target, 'device'), 'auto'); expect(inp(target, 'amp').checked).toBe(true);
    const create = vi.spyOn(api, 'createRun'); await submitForm(target); expect(create.mock.calls[0]![0].amp).toBe(true);

    const { api: aNo, target: tNo } = await openNormal('', 'no-tensor-cores'), sNo = await until(() => q<HTMLInputElement>('input#amp', tNo), 'the switch');
    expect([sNo.disabled, sNo.checked, sNo.getAttribute('aria-describedby')]).toEqual([true, false, 'amp-why']);
    const remedy = q('.amp .remedy', tNo)!, vkCmd = "$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores"; expect(q('pre.line', remedy)?.textContent).toBe(vkCmd);
    const write = stubClipboard(); q<HTMLButtonElement>('button[aria-label="Copy command"]', remedy)!.click(); expect(write).toHaveBeenCalledWith(vkCmd);
    const report = q<HTMLDetailsElement>('details.report', remedy)!, reason = (await aNo.system()).capabilities!.amp.reason;
    expect([report.open, q('pre', report)?.textContent]).toEqual([false, reason]);
    q<HTMLButtonElement>('button[aria-label="Copy driver report"]', report)!.click(); expect(write).toHaveBeenCalledWith(reason);
    const cNo = vi.spyOn(aNo, 'createRun'); await submitForm(tNo); expect(cNo.mock.calls[0]![0].amp).toBe(false);

    const amdApi = mkApi('no-tensor-cores'), amdSys = amdApi.system.bind(amdApi);
    amdApi.system = async () => ({ ...(await amdSys()), gpus: (await amdSys()).gpus.map((g) => ({ ...g, name: 'AMD Radeon RX 7900 XTX' })) });
    const { target: tAmd } = await openNormal('', 'no-tensor-cores', amdApi); await until(() => q('input#amp', tAmd), 'the switch');
    expect([Boolean(q('#amp-why', tAmd)), q('.amp', tAmd)?.textContent?.includes('FOLO_GPU_BACKEND')]).toEqual([true, false]);

    const { target: tOff } = await openNormal('', 'tensor-cores-off'); await until(() => q('input#amp', tOff), 'the switch');
    expect(q('.amp pre.line', tOff)?.textContent).toBe('folo serve --tensor-cores');

    const oldApi = mkApi(), oldSys = oldApi.system.bind(oldApi); oldApi.system = async () => ({ ...(await oldSys()), capabilities: undefined });
    const { target: tOld } = await open('', { api: oldApi }); expect([q('input#amp', tOld), rvRow(tOld, 'Mixed precision')]).toEqual([null, undefined]);
    const cOld = vi.spyOn(oldApi, 'createRun'); await submitForm(tOld); expect('amp' in cOld.mock.calls[0]![0]).toBe(false);
  });

  it('handles end-to-end (o2o) head defaults, CLI, logs, and ?from=', async () => {
    const { api: aH, target: tH } = await openNormal(), hSw = inp(tH, 'head');
    expect([Boolean(hSw.closest('details.advanced')), hSw.checked, hSw.getAttribute('aria-describedby'), rvRow(tH, 'Head'), cli(tH).includes('--head')]).toEqual([true, false, 'head-hint', undefined, false]);
    const cDef = vi.spyOn(aH, 'createRun'); await submitForm(tH); expect('head' in cDef.mock.calls[0]![0]).toBe(false);

    const { target: tFt } = await openNormal(), wSel = sel(tFt, 'weights');
    chooseOpt(wSel, (await until(() => q<HTMLOptionElement>('option:not([value="none"])', wSel), 'trained weights')).value); expect(cli(tFt)).toContain('--head o2m');
    click(inp(tFt, 'head')); expect([cli(tFt).includes('--head o2o'), cli(tFt).includes('--head o2m')]).toEqual([true, false]);
    const adv = q<HTMLDetailsElement>('details.advanced', tFt)!; expect(adv.open).toBe(false); (rvRow(tFt, 'Head') as HTMLButtonElement).click(); await until(() => adv.open, 'Advanced open');

    const { api: a2, target: t2 } = await openNormal(); click(inp(t2, 'head')); expect([rvVal(t2, 'Head'), cli(t2).includes('--head o2o')]).toEqual(['End-to-end (no NMS)', true]);
    const c2 = vi.spyOn(a2, 'createRun'); await submitForm(t2); expect(c2.mock.calls[0]![0].head).toBe('o2o');
    const run = await c2.mock.results[0]!.value; expect(run.config.head).toBe('o2o');
    for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await a2.stopRun(id);
    vi.useFakeTimers({ toFake: ['Date'] }); vi.setSystemTime(Date.now() + 5000); await a2.runs(); vi.setSystemTime(Date.now() + 5000);
    expect((await a2.runLogs(run.id, 50)).lines.some((l) => l.message.startsWith('head o2o: dual assignment'))).toBe(true);

    resetSubcase(); const a3 = mkApi('normal'), base = (await a3.runs())[0]!.config, src = await a3.createRun({ ...base, name: 'e2e-src', head: 'o2o' });
    const { target: t3 } = await openNormal(`?from=${src.id}`, 'normal', a3); await until(() => inp(t3, 'head').checked, 'the switch on'); expect(rvRow(t3, 'Head')).toBeDefined();
    await expect(a3.createRun({ ...base, name: 'bad-head', head: 'nms' as 'o2o' })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
  });

  it('shows measured estimates, stale markers, seed omission, and fallback', async () => {
    const api = mkApi('normal'), real = api.estimateRun.bind(api), held = deferred(); let hold = false;
    const ask = vi.spyOn(api, 'estimateRun').mockImplementation(async (b) => (hold && (await held.promise), real(b)));
    const { target } = await openNormal('', 'normal', api); await until(() => basis(target).startsWith('Measured'), "the server's estimate");
    const body = ask.mock.calls.at(-1)![0];
    expect([basis(target), rough(target), body.arch, body.imgsz, body.batch, body.amp, qa('.summary .how-list dt', target).map((d) => d.textContent).slice(0, 2), q('.dock-est', target)?.textContent?.includes(time(target))]).toEqual([
      'Measured on this GPU · 226 samples', false, 'folo-s', 640, 16, false, ['90 epochs, mosaic', '10 epochs, no mosaic'], true,
    ]);
    expect(time(target)).toMatch(/^\d+–\d+ min$/);
    const here = await until(() => q('.lat .here', target), 'the measured latency'), nRow = here.closest('label')!;
    expect([here.textContent, q<HTMLInputElement>('input', nRow)!.value, q('.a-src', nRow)?.textContent, q('.a-src', inp(target, 'input[name="arch"][value="folo-s"]').closest('label')!)?.textContent]).toEqual(['5.90 ms', 'folo-n', 'measured', 'reference']);

    const memDd = () => estDd(target, 'Est. GPU memory'), memory = memDd()!.textContent!.split(' / ')[0]!;
    const peak = qa('.summary .how-list dt', target).find((d) => d.textContent === 'Peak GPU memory')?.nextElementSibling;
    expect([peak?.textContent, estDd(target, 'Est. time')?.classList.contains('stale')]).toEqual([`${memory} measured`, false]);
    hold = true; click(inp(target, 'input[name="arch"][value="folo-n"]')); await until(() => basis(target) === 'Updating…', 'the updating line');
    expect([estDd(target, 'Est. time')?.classList.contains('stale'), memDd()?.classList.contains('stale'), Boolean(q('.dock-est .stale', target))]).toEqual([true, true, true]);
    held.resolve(); await until(() => basis(target).startsWith('Measured') || basis(target).includes('caled'), 'the new estimate');
    expect([estDd(target, 'Est. time')?.classList.contains('stale'), memDd()?.classList.contains('stale'), q('.dock-est .stale', target)]).toEqual([false, false, null]);
    click(inp(target, 'input[name="arch"][value="folo-x"]')); await until(() => basis(target).includes('caled'), 'the folo-x estimate'); expect(rough(target)).toBe(true);

    const seed = inp(target, 'seed'), askedSeed = async (v: string) => { const n = ask.mock.calls.length; typeIn(seed, v); await until(() => ask.mock.calls.length > n, `estimate for ${JSON.stringify(v)}`); return ask.mock.calls.at(-1)![0]; };
    expect((await askedSeed('7')).seed).toBe(7); expect(await askedSeed('9007199254740990.5')).not.toHaveProperty('seed');
    expect((await askedSeed('7')).seed).toBe(7); expect(await askedSeed('')).not.toHaveProperty('seed');

    const ntApi = mkApi('no-throughput'), ntAsk = vi.spyOn(ntApi, 'estimateRun'), { target: tNt } = await openNormal('', 'no-throughput', ntApi);
    await until(() => basis(tNt), 'the estimate');
    expect([basis(tNt), rough(tNt), q('.lat .here', tNt), q('.summary .how-note', tNt)?.textContent?.includes('does not estimate runs'), ntAsk.mock.calls.length, qa('.a-src', tNt).map((s) => s.textContent).filter(Boolean)]).toEqual([
      'Reference benchmarks · not run here yet', true, null, true, 0, ['reference', 'reference'],
    ]);
    expect(time(tNt)).toMatch(/^\d+–\d+ min$/);
  });

  it('formats CLI weights, loading states, and zero GPU memory', async () => {
    const fineTune = async (t: HTMLElement) => { click(inp(t, 'input[name="arch"][value="folo-n"]')); const s = sel(t, 'weights'); await until(() => q('option[value="m_fast_n"]', s), 'fasteners-n-best'); chooseOpt(s, 'm_fast_n'); };
    const { target: tFt } = await openNormal(); await fineTune(tFt);
    expect([cli(tFt).includes('--model'), cli(tFt).includes('m_fast_n'), cli(tFt).includes('--weights <path to fasteners-n-best.folo>'), Boolean(q('.summary .cli-note', tFt)), q('.summary .cli code', tFt)?.getAttribute('aria-describedby')]).toEqual([false, false, true, true, 'cli-note']);

    const pathApi = mkApi('normal'), realModels = pathApi.models.bind(pathApi);
    vi.spyOn(pathApi, 'models').mockImplementation(async () => (await realModels()).map((m) => ({ ...m, path: `D:/folo data/models/${m.name}.folo` })));
    const { target: tPath } = await openNormal('', 'normal', pathApi); await fineTune(tPath);
    expect([cli(tPath).includes("--weights 'D:/folo data/models/fasteners-n-best.folo'"), q('.summary .cli-note', tPath)]).toEqual([true, null]);

    const cliApi = mkApi('normal'), realEst = cliApi.estimateRun.bind(cliApi);
    vi.spyOn(cliApi, 'estimateRun').mockImplementation(async (b) => ({ ...(await realEst(b)), cli: `folo train --data D:/x --weights D:/w.folo --name ${b.name}` }));
    const { target: tCli } = await openNormal('', 'normal', cliApi); await fineTune(tCli);
    await until(() => cli(tCli).includes('D:/w.folo'), "the server's command"); expect([cli(tCli).includes(`--name ${val(tCli, 'name')}`), q('.summary .cli-note', tCli)]).toEqual([true, null]);

    const hangApi = mkApi('normal'); vi.spyOn(hangApi, 'system').mockReturnValue(new Promise(() => {}));
    const { target: tHang } = await open('', { api: hangApi, waitFor: 'none' }); await until(() => q('.dock-est', tHang), 'the dataset');
    const sum = q('.summary', tHang)!.textContent!;
    expect([sum.includes('Estimating…'), q('.dock-est', tHang)?.textContent?.includes('Estimating…'), ['CPU is roughly', 'steps / epoch', 'img/s'].some((b) => sum.includes(b))]).toEqual([true, true, false]);

    const zeroApi = mkApi('normal'), zSys = zeroApi.system.bind(zeroApi);
    vi.spyOn(zeroApi, 'system').mockImplementation(async () => ({ ...(await zSys()), gpus: (await zSys()).gpus.map((g) => ({ ...g, memory_bytes: 0 })) }));
    const { target: tZero } = await openNormal('', 'normal', zeroApi), zSum = q('.summary', tZero)!.textContent!;
    expect([/^~[\d.]+ GiB$/.test(estDd(tZero, 'Est. GPU memory')!.textContent ?? ''), zSum.includes('unknown'), zSum.includes('reported'), q('.summary .vram', tZero)]).toEqual([true, false, false, null]);
  });

  it('supports published weights and MuSGD optimizer', async () => {
    const { api: aPub, target: tPub } = await openNormal(); expect(archVal(tPub)).toBe('folo-s');
    const group = await until(() => q('optgroup[label="Published weights"]', sel(tPub, 'weights')), 'the published group');
    expect([Boolean(q('option[value="folo-n"]', group)), (await until(() => q('option[value="m_shapes_s"]', sel(tPub, 'weights')), 'the run models')).parentElement !== group]).toEqual([true, true]);
    chooseOpt(sel(tPub, 'weights'), 'folo-n'); expect([archVal(tPub), sel(tPub, 'weights').value, Boolean(q('.a-from', tPub)), q('#weights-about', tPub)]).toEqual(['folo-n', 'folo-n', true, null]);
    click(q<HTMLButtonElement>('button[aria-controls="weights-about"]', tPub)!); expect([Boolean(q('#weights-about', tPub)), rvVal(tPub, 'Model'), rvVal(tPub, 'Start from')]).toEqual([true, 'folo-n', 'folo-n']);
    await until(() => cli(tPub).includes('--weights folo-n'), 'the command');
    const cPub = vi.spyOn(aPub, 'createRun'); await submitForm(tPub); expect(cPub.mock.calls[0]![0]).toMatchObject({ arch: 'folo-n', weights: 'folo-n' });

    const { target: tPub2 } = await openNormal(); await until(() => q('option[value="folo-n"]', sel(tPub2, 'weights')), 'the published weights');
    chooseOpt(sel(tPub2, 'weights'), 'folo-s');
    await until(() => archVal(tPub2) === 'folo2-s' && sel(tPub2, 'weights').value === 'folo-s', 'the published Small uses v2');
    expect(tPub2.textContent).toContain('Pretrained on COCO (80 classes)');
    chooseOpt(sel(tPub2, 'weights'), 'folo-n'); click(inp(tPub2, 'input[name="arch"][value="folo-m"]')); expect([sel(tPub2, 'weights').value, q('.a-from', tPub2)]).toEqual(['none', null]);

    const muApi = mkApi(), made = await muApi.createRun({ ...(await muApi.run('run_a2f0')).config, name: 'shapes-musgd', device: 'cpu', optimizer: 'musgd' });
    const { target: tMu } = await open(`?from=${made.id}`, { api: muApi }), optSel = sel(tMu, 'opt');
    expect([[...optSel.options].map((o) => o.value), optSel.value, optSel.options[optSel.selectedIndex]?.textContent?.trim()]).toEqual([['auto', 'sgd', 'adamw', 'musgd'], 'musgd', 'MuSGD']);
  });

  it.each([
    ['while the first one is still out', () => new Promise<RunEstimate>(() => {}), false],
    ['after the server refused the first one', () => Promise.reject(new ApiError(500, 'internal', 'estimator crashed')), true],
  ])('debounces estimate 300 ms after settings settle %s', async (_label, answer, waitRefusal) => {
    const api = mkApi('normal'), ask: MockInstance<MockApi['estimateRun']> = vi.spyOn(api, 'estimateRun').mockImplementation(answer);
    const { target } = await openNormal('', 'normal', api); await until(() => ask.mock.calls.length === 1, 'the first estimate');
    if (waitRefusal) await until(() => q('.summary .how-note', target)?.textContent?.includes('could not estimate'), 'reference figures');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const ep = inp(target, 'epochs'); for (const v of ['1', '12', '120']) typeIn(ep, v);
    expect(ask).toHaveBeenCalledTimes(1); await tickFake(299); expect(ask).toHaveBeenCalledTimes(1);
    await tickFake(1); expect([ask.mock.calls.length, ask.mock.calls[1]![0].epochs]).toEqual([2, 120]);
  });

  it('handles close_mosaic and amp 501 refusals', async () => {
    const cmApi = mkApi('normal'), realCm = cmApi.estimateRun.bind(cmApi);
    vi.spyOn(cmApi, 'estimateRun').mockImplementation(async (b) => ({ ...(await realCm(b)), close_mosaic: 3 }));
    const { target: tCm } = await openNormal('', 'normal', cmApi); await until(() => q('#close-hint', tCm)?.textContent?.includes('last 3 epochs'), "the server's count");

    const err = vi.spyOn(toast, 'error'), { target: tRef } = await openNormal('', 'amp-refused');
    click(await until(() => q<HTMLInputElement>('input#amp', tRef), 'the switch')); await submitForm(tRef); expect(err).not.toHaveBeenCalled();
    await until(() => q('#amp-why', tRef), 'the remedy');
    const swRef = inp(tRef, 'amp'), rep = q<HTMLDetailsElement>('.amp details.report', tRef)!;
    expect([swRef.disabled, swRef.checked, q('#amp-error', tRef), q('.amp [role="alert"]', tRef), q('#start-why', tRef), qa('.amp button', tRef).some((b) => /full precision/i.test(b.textContent ?? '')), q('.amp pre.line', tRef)?.textContent, rep.open]).toEqual([true, false, null, null, null, false, 'folo serve --tensor-cores', false]);
    expect(q('pre', rep)?.textContent).toMatch(/^Mixed-precision training \(amp\) needs a GPU with tensor cores/i);

    const estApi = mkApi('normal'), realEst = estApi.estimateRun.bind(estApi); let [refuse, down] = [true, false];
    vi.spyOn(estApi, 'estimateRun').mockImplementation(async (b) => { if (down) throw new TypeError('Failed to fetch'); if (b.amp && refuse) throw new ApiError(501, 'not_supported', 'mixed-precision training (amp) needs a GPU with tensor cores'); return realEst(b); });
    const { target: tEst } = await openNormal('', 'normal', estApi), swEst = await until(() => q<HTMLInputElement>('input#amp', tEst), 'the switch');
    click(swEst); await until(() => q('#amp-error', tEst), 'the refusal at the field'); expect(q('#start-why', tEst)?.textContent).toMatch(/^Mixed precision: /);
    click(swEst); expect([q('#amp-error', tEst), q('#start-why', tEst)]).toEqual([null, null]);
    click(swEst); await until(() => q('#amp-error', tEst), 'the refusal again');
    refuse = false; typeIn(inp(tEst, 'seed'), '5'); await until(() => !q('#amp-error', tEst), 'the refusal answered'); expect(q('#start-why', tEst)).toBeNull();
    refuse = true; typeIn(inp(tEst, 'seed'), '6'); await until(() => q('#amp-error', tEst), 'refused once more');
    down = true; typeIn(inp(tEst, 'seed'), '7'); await until(() => !q('#amp-error', tEst), 'the refusal let go'); expect(q('#start-why', tEst)).toBeNull();

    const crApi = mkApi('normal'); vi.spyOn(crApi, 'createRun').mockRejectedValue(new ApiError(501, 'not_supported', 'mixed-precision training (amp) needs a GPU with tensor cores'));
    const { target: tCr } = await openNormal('', 'normal', crApi), swCr = await until(() => q<HTMLInputElement>('input#amp', tCr), 'the switch');
    click(swCr); await submitForm(tCr); await until(() => q('#amp-error', tCr), 'the refusal');
    expect([/^Mixed precision: /.test(q('#start-why', tCr)?.textContent ?? ''), qa('.amp button', tCr).some((b) => /full precision/i.test(b.textContent ?? ''))]).toEqual([true, false]);
    click(swCr); expect([q('#amp-error', tCr), q('.amp [role="alert"]', tCr), q('#start-why', tCr)]).toEqual([null, null, null]);
  });

  it('handles ?weights= catalog, retry, fused, and override links', async () => {
    const { target: tW } = await openNormal('?weights=m_fast_n'); await until(() => sel(tW, 'weights').value === 'm_fast_n', 'weights prefilled'); expect(archVal(tW)).toBe('folo-n');
    const { target: tMiss } = await openNormal('?weights=m_missing'); await until(() => toast.items.some((t) => t.title === 'Linked weights not found'), 'missing weights toast'); expect(sel(tMiss, 'weights').value).toBe('none');

    const wApi = mkApi('normal'), realModels = wApi.models.bind(wApi), estSpy = vi.spyOn(wApi, 'estimateRun'); let mode: 'fail' | 'ok' | 'fused' = 'fail';
    vi.spyOn(wApi, 'models').mockImplementation(async () => { if (mode === 'fail') throw new ApiError(503, 'unavailable', 'models catalog down'); const list = await realModels(); return mode === 'fused' ? list.map((m) => (m.id === 'm_fast_n' ? { ...m, fused: true } : m)) : list; });
    const { target: tFail } = await openNormal('?weights=m_fast_n', 'normal', wApi), errToast = await until(() => toast.items.find((t) => t.title === 'Could not load linked weights'), 'load error toast');
    expect([errToast.action?.label, errToast.timeout, q<HTMLButtonElement>('button[type="submit"]', tFail)!.disabled, sessionStorage.length, q('.cli code', tFail), estSpy.mock.calls.length, /linked weights/i.test(q('.cli .cli-note', tFail)?.textContent ?? '')]).toEqual(['Retry', 0, true, 0, null, 0, true]);
    mode = 'ok'; errToast.action!.run(); await until(() => sel(tFail, 'weights').value === 'm_fast_n', 'recovered weights');
    expect([archVal(tFail), toast.items.some((t) => t.title === 'Could not load linked weights'), q<HTMLButtonElement>('button[type="submit"]', tFail)!.disabled]).toEqual(['folo-n', false, false]);
    for (const t of [...toast.items]) toast.dismiss(t.id);
    mode = 'fused'; const { target: tFused } = await openNormal('?weights=m_fast_n', 'normal', wApi);
    await until(() => toast.items.some((t) => t.title === 'Cannot fine-tune from fused weights'), 'fused weights toast'); expect(sel(tFused, 'weights').value).toBe('none');

    const fApi = mkApi('normal'), made = await fApi.createRun({ ...(await fApi.run('run_a2f0')).config, name: 'shapes-ft', arch: 'folo-n', weights: 'm_fast_n', device: 'cpu' });
    const { target: tNone } = await openNormal(`?from=${made.id}&weights=none`, 'normal', fApi);
    await until(() => val(tNone, 'name').includes('shapes-ft'), 'copied run'); expect(sel(tNone, 'weights').value).toBe('none');
  });

  it('skips estimate on name-only edits and enforces Escape guardrails', async () => {
    const nApi = mkApi('normal'), realN = nApi.estimateRun.bind(nApi), askN = vi.spyOn(nApi, 'estimateRun').mockImplementation(async (b) => ({ ...(await realN(b)), cli: `folo train --data D:/x --name ${b.name}` }));
    const { target: tN } = await openNormal('', 'normal', nApi); await until(() => cli(tN).includes('D:/x'), "the server's command"); const callsBefore = askN.mock.calls.length;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] }); typeIn(inp(tN, 'name'), 'renamed-only'); await tickFake(400);
    expect([askN.mock.calls.length, cli(tN).includes('--name renamed-only')]).toEqual([callsBefore, true]);

    resetSubcase(); const go = vi.spyOn(router, 'go').mockImplementation(() => {}), { target: tEsc } = await openNormal(), form = q('form', tEsc)!;
    for (const s of ['input#name', 'select#device']) { fireKey(q(s, tEsc)!, 'Escape'); expect(go).not.toHaveBeenCalled(); }
    for (const make of [() => Object.assign(hostEl('dialog'), { open: true }), () => { const d = hostEl('div'); d.id = 'folo-tooltip'; d.dataset.show = ''; return d; }, () => Object.assign(hostEl('span'), { className: 'info-pop open' })]) {
      const el = make(); fireKey(form, 'Escape'); expect(go).not.toHaveBeenCalled(); el.remove();
    }
    fireKey(form, 'Escape'); flush(); expect(go).toHaveBeenCalledWith('/runs');
  });
});
