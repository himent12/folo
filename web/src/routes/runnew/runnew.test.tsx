// @vitest-environment happy-dom
// Component and end-to-end DOM tests for New run: sections, CLI command preview, bindings, validation, async Start guards, and FOLO v2 weights resolution.
import { computed, flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Resource } from '$lib/api/resource';
import type { Arch, Dataset, Model, SystemInfo, ThroughputTable, TrainConfig } from '$lib/api/types';
import { FOLO2_FEATURE, V2_ARCHES } from '$lib/arch';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import type { ListedDataset } from '../datasets/problem';
import {
  btn, chooseOpt, click, mountView, openRunNew, pressKey, q, qa, resetSubcase, saveRouteState, setViewportWidth,
  stubClipboard, submitForm, teardownRoute, textOf, typeIn, until,
} from '../routeTestHarness.testing';
import CliCommand from './CliCommand';
import { FIELD, type FormErrors, type Jump } from './draft';
import ModelSection, { DatasetSection, type ModelSectionState } from './ModelSection';
import { runNewState, CloudPick } from './state';
import { EstimateFigures, WhyLine, type EstimateFiguresState } from './SummaryRail';

beforeEach(saveRouteState);
afterEach(teardownRoute);

const cleanErrors = (): FormErrors => Object.fromEntries(Object.keys(FIELD).map((k) => [k, null])) as FormErrors;
const open = (query = '') => openRunNew({ query, stubRouterGo: true, waitFor: 'dataset', clearSession: true });
const checked = (root: ParentNode, group: string) => q(`#${group} [aria-checked="true"]`, root)?.textContent?.trim();
const rowVal = (root: ParentNode, k: string) => qa('.summary .rv', root).find((r) => q('.rv-k', r)?.textContent === k)?.querySelector('.rv-v')?.textContent;

async function start(api: MockApi, target: HTMLElement): Promise<TrainConfig> {
  const create = vi.spyOn(api, 'createRun');
  await submitForm(target);
  await until(() => create.mock.calls.length, 'the request');
  expect(create).toHaveBeenCalledTimes(1);
  return create.mock.calls[0]![0];
}

function openAdvanced(target: HTMLElement) {
  const adv = q<HTMLDetailsElement>('#sec-train details.advanced', target)!;
  adv.open = true;
  adv.dispatchEvent(new Event('toggle'));
  flush();
}

describe('New run components: DatasetSection, ModelSection, WhyLine, EstimateFigures, CliCommand', () => {
  it('announces DatasetSection train-only note, updates WhyLine reactively, and pluralizes EstimateFigures', () => {
    const ds = (id: string, train: number, val: number) =>
      ({ id, name: id, format: 'yolo', path: `D:/data/${id}`, splits: { train, val, test: 0 }, classes: ['bolt'] }) as unknown as ListedDataset;
    const list = [ds('train-only', 192, 0), ds('with-val', 192, 48)];
    const id = signal('with-val');
    const datasets = { data: list } as unknown as Resource<ListedDataset[]>;
    const { target: tDs } = mountView(() => <DatasetSection datasets={datasets} bind:datasetId={id} dataset={list.find((d) => d.id === id.get())} errors={cleanErrors()} />);
    const note = () => q('#dataset-note', tDs)?.textContent?.trim() ?? null;
    const desc = (sel: string) => q(sel, tDs)?.getAttribute('aria-describedby') ?? null;
    expect([note(), !!q('[aria-live="polite"]', tDs)]).toEqual([null, true]);
    click(q<HTMLInputElement>('input[name="dataset"][value="train-only"]', tDs)!);
    expect([id.get(), !!q('[aria-live="polite"] #dataset-note', tDs), desc('[role="radiogroup"]')]).toEqual(['train-only', true, 'dataset-note']);
    expect(note()).toMatch(/^No validation images: each epoch is scored on the training images/);
    expect(desc('select#dataset-pick')).toContain('dataset-note');
    click(q<HTMLInputElement>('input[name="dataset"][value="with-val"]', tDs)!);
    expect([note(), desc('[role="radiogroup"]'), (desc('select#dataset-pick') ?? '').includes('dataset-note')]).toEqual([null, null, false]);
    resetSubcase();

    const jump = vi.fn();
    const why = signal<{ text: string; key: Jump; more?: number } | null>({ text: 'Run name: empty', key: 'name', more: 2 });
    const { target: tWhy } = mountView(() => <WhyLine id="start-why" why={why.get()} jump={jump} />);
    expect(q('#start-why', tWhy)?.textContent).toBe('Run name: empty (+2 more)');
    click(q<HTMLButtonElement>('#start-why button', tWhy)!);
    expect(jump).toHaveBeenCalledWith('name');
    why.set({ text: 'Epochs: bad', key: 'epochs', more: 0 }); flush();
    expect(q('#start-why', tWhy)?.textContent).toBe('Epochs: bad');
    why.set(null); flush();
    expect(q('#start-why', tWhy)).toBeNull();
    resetSubcase();

    const [cfg, epochs] = [signal<[number, number, number]>([0, 0, 0]), signal(0)];
    const val = <T,>(v: T) => computed(() => v);
    const estS: EstimateFiguresState = {
      noFigures: val(false), estReady: val(true), batchN: val(16), stepsOpen: signal(false), estStale: val(false),
      estimating: signal(false), memShown: val(false), vram: val(0), onCloud: val(false), cloudCost: val(null),
      gpuMem: val(null), scale: val(1), onCpu: val(false), vramLevel: val(null), vramPct: val(0), noFit: val(false),
      fix: val(null), fixLoading: val(false), shortWhy: signal(true), epochs,
      cloudPick: { offer: val(undefined), hours: signal(0) } as unknown as CloudPick,
      sched: computed(() => ({ stepsPerEpoch: cfg.get()[0], accumulate: 4, steps: cfg.get()[1], warmup: 0 })),
      est: computed(() => ({ stepsPerEpoch: Math.max(1, cfg.get()[0]), imgsPerS: 100, epochSeconds: 1, totalSeconds: 7, lowSeconds: 5, highSeconds: 10, vramBytes: 1024 ** 3, phases: [{ phase: 'mosaic' as const, epochs: Math.max(1, cfg.get()[2]), train_imgs_per_s: 100, epoch_s: 1 }], valImages: 4, valImgsPerS: 200, startupS: 6 })),
      shown: computed(() => ({ lo: 5, hi: 10, rough: false, basis: 'Reference', how: 'Reference timing.', updated: null, phases: [{ phase: 'mosaic' as const, epochs: Math.max(1, cfg.get()[2]), train_imgs_per_s: 100, epoch_s: 1 }], val: { images: 4, rate: 200, reference: true }, startup: 6, vram: 1024 ** 3, vramMeasured: false })),
      short: computed(() => ({ stepsPerEpoch: cfg.get()[0], accumulate: 4, steps: cfg.get()[1], warmup: 0, scratch: true, warmupHeavy: false, epochs: 200 })),
    };
    const { target: tEst } = mountView(() => <EstimateFigures s={estS} where="rail" />);
    for (const [spe, total, ep, wantSched, wantCallout, wantDetail] of [
      [0, 0, 0, '0 optimizer steps / epoch', 'Too short to learn: 0 optimizer steps.', '0 epochs × 0 optimizer steps.'],
      [1, 1, 1, '1 optimizer step / epoch', 'Too short to learn: 1 optimizer step.', '1 epoch × 1 optimizer step.'],
      [2, 4, 2, '2 optimizer steps / epoch', 'Too short to learn: 4 optimizer steps.', '2 epochs × 2 optimizer steps.'],
    ] as const) {
      cfg.set([spe, total, ep]); epochs.set(ep); flush();
      expect(q('dd.sched button.steps', tEst)?.textContent).toContain(wantSched);
      expect(q('.short p.callout span', tEst)?.textContent?.trim()).toBe(wantCallout);
      expect(textOf(q('.short-why p', tEst))).toContain(wantDetail);
    }
  });

  it('switches ModelSection between FOLO v1 and FOLO v2 preserving scale and disables v2 when unsupported', () => {
    const [arch, weights, folo2Supported] = [signal<Arch>('folo-s'), signal('none'), signal(true)];
    const s: ModelSectionState = {
      arch, weights, folo2Supported: computed(() => folo2Supported.get()),
      tp: { data: null, loading: false, error: undefined } as unknown as Resource<ThroughputTable | null>,
      oomRun: computed(() => null), was: () => undefined, pickedPublished: computed(() => null),
      startHint: computed(() => 'Fine-tuning from a trained model converges much faster.'),
      pickedAbout: computed(() => null), errors: computed(cleanErrors), weightChoices: computed(() => []),
      otherChoices: computed(() => []), publishedOptions: computed(() => []),
      scoreCtx: computed(() => () => ({ split: null, dataset: null }) as never), pickWeights: () => {},
    };
    const { target } = mountView(() => <ModelSection s={s} />);
    const radios = () => qa<HTMLButtonElement>('#arch-family [role="radio"]', target);
    expect([radios().map((b) => textOf(b)), q<HTMLInputElement>('input[name="arch"]:checked', target)?.value]).toEqual([['FOLO v1', 'FOLO v2'], 'folo-s']);
    click(radios()[1]!);
    expect([arch.get(), qa<HTMLInputElement>('input[name="arch"]', target).map((i) => i.value)]).toEqual(['folo2-s', [...V2_ARCHES]]);
    arch.set('folo2-m'); flush();
    click(radios()[0]!);
    expect(arch.get()).toBe('folo-m');
    folo2Supported.set(false); flush();
    expect([radios()[1]!.disabled, q('#arch-family-note', target)?.textContent?.includes('folo2_arch')]).toEqual([true, true]);
  });

  it('toggles CliCommand --set auto_batch=true in preview/clipboard, disables on CPU, and never alters RunNew POST payloads', async () => {
    const onCpu = signal(false);
    const baseParts = ['folo train', '--data D:/shapes', '--model folo-s', '--epochs 100', '--batch 16', '--imgsz 640'];
    const baseLine = baseParts.join(' ');
    const { target } = mountView(() => <CliCommand cliParts={baseParts} cli={baseLine} cliPlaceholder={null} onCpu={onCpu.get()} />);
    const toggle = q<HTMLInputElement>('[data-auto-batch-toggle]', target)!;
    expect([toggle.checked, toggle.disabled, q('.cli code', target)?.textContent?.includes('--set auto_batch=true')]).toEqual([false, false, false]);
    toggle.checked = true; toggle.dispatchEvent(new Event('change', { bubbles: true })); flush();
    expect([q('.cli code', target)?.textContent?.includes('--set auto_batch=true'), q('[data-auto-batch-note]', target)?.textContent?.includes('CLI-only')]).toEqual([true, true]);
    const write = stubClipboard();
    click(q<HTMLButtonElement>('button[aria-label="Copy command"]', target)!);
    await Promise.resolve();
    expect(write).toHaveBeenCalledWith(`${baseLine} --set auto_batch=true`);
    onCpu.set(true); flush();
    expect([toggle.disabled, toggle.checked, q('.cli code', target)?.textContent?.includes('--set auto_batch=true')]).toEqual([true, false, false]);
    resetSubcase();

    const { api, target: tRun } = await open();
    const t2 = await until(() => { const el = q<HTMLInputElement>('[data-auto-batch-toggle]', tRun); return el && !el.disabled ? el : null; }, 'enabled auto-batch toggle');
    t2.checked = true; t2.dispatchEvent(new Event('change', { bubbles: true })); flush();
    expect(q('.cli code', tRun)?.textContent).toContain('--set auto_batch=true');
    const create = vi.spyOn(api, 'createRun');
    await submitForm(tRun);
    expect(create).toHaveBeenCalledTimes(1);
    const payload = create.mock.calls[0]![0];
    expect([payload.batch, 'auto_batch' in payload]).toEqual([16, false]);
  });

  it('keeps a copied swarm from starting on one GPU if the server lacks support', async () => {
    const api = new MockApi('normal', 0);
    const colab = await api.connectCloud({ provider: 'colab', values: { credentials_key: 'fixture' } });
    const system = await api.system();
    const older = { ...system, features: system.features?.filter((f) => f !== 'colab_swarm') };
    hub.api = api;
    hub.mode = 'mock';
    let cp!: CloudPick;
    mountView(() => { cp = new CloudPick(() => older); return <div />; });
    const offer = (await api.cloudOffers(colab.id)).offers[0]!;
    cp.prefill({ connection_id: colab.id, offer_id: offer.id, swarm_size: 2 }, offer.gpu);
    await until(() => cp.offer.get(), 'restored offer');
    expect(cp.errors.get().runon).toContain('Colab swarm support');
    cp.choose('local');
    cp.choose(colab.id);
    expect(cp.errors.get().runon).toBeNull();
  });

  it('offers paid Colab swarms, validates the count, resets on connection changes and previews the exact request', async () => {
    const api = new MockApi('normal', 0);
    const colab = await api.connectCloud({ provider: 'colab', values: { credentials_key: 'fixture' } });
    const { target } = await openRunNew({ api, stubRouterGo: true, waitFor: 'dataset', clearSession: true });
    const pick = (id: string) => chooseOpt(q<HTMLSelectElement>('select#runon', target)!, id);
    await until(() => q(`select#runon option[value="${colab.id}"]`, target), 'Colab connection');
    pick(colab.id);
    const swarm = await until(() => q<HTMLInputElement>('#swarm', target), 'GPU count');
    await until(() => q('.cli code', target)?.textContent?.includes('--cloud'), 'Colab command');
    expect(swarm.value).toBe('1');
    expect(q('.cli code', target)?.textContent).not.toContain('--swarm-size');
    for (const wrong of ['0', '1.5', '9']) {
      typeIn(swarm, wrong);
      expect(swarm.getAttribute('aria-invalid')).toBe('true');
      expect(q('.cli code', target)).toBeNull();
    }
    typeIn(swarm, '3');
    expect(q('.cli code', target)?.textContent).toContain('--swarm-size 3');
    expect(target.textContent).toContain('Start on 3 GPUs');
    expect(target.textContent).toContain('1 GPU reference');
    expect(target.textContent).not.toContain('Not billed');
    pick('cc_4d2a');
    expect(q('#swarm', target)).toBeNull();
    pick(colab.id);
    expect(q<HTMLInputElement>('#swarm', target)!.value).toBe('1');
    typeIn(q<HTMLInputElement>('#swarm', target)!, '2');
    await until(() => q('.cli code', target)?.textContent?.includes('--swarm-size 2'), 'swarm command');
    expect((await start(api, target)).compute).toMatchObject({ connection_id: colab.id, swarm_size: 2 });
  });

  it('syncs cloud --cloud/--offer/--max-preempt-retries CLI preview and sends max_preempt_retries only to createRun', async () => {
    const { api, target } = await open();
    const [estimateSpy, createSpy] = [vi.spyOn(api, 'estimateRun'), vi.spyOn(api, 'createRun')];
    await until(() => q('select#runon option[value="cc_4d2a"]', target), 'cloud connection');
    chooseOpt(q<HTMLSelectElement>('select#runon', target)!, 'cc_4d2a');
    await until(() => q('input#preempt', target) && q('.cli code', target)?.textContent?.includes('--cloud cc_4d2a'), 'cloud CLI');
    expect([q<HTMLInputElement>('[data-auto-batch-toggle]', target)!.disabled, q('.cli code', target)?.textContent?.includes('--set auto_batch=true'), q('.cli code', target)?.textContent?.includes('--max-preempt-retries')]).toEqual([true, false, false]);

    typeIn(q<HTMLInputElement>('input#preempt', target)!, '21');
    expect([q('.cli code', target), /0.*20/.test(q('.cli .cli-note', target)?.textContent ?? '')]).toEqual([null, true]);
    typeIn(q<HTMLInputElement>('input#preempt', target)!, '3');
    typeIn(q<HTMLInputElement>('input#hours', target)!, '0');
    expect(q('.cli code', target)).toBeNull();
    typeIn(q<HTMLInputElement>('input#hours', target)!, '12');

    prefs.serverUrl = 'http://gpu-box:7878';
    typeIn(q<HTMLInputElement>('input#preempt', target)!, '0');
    const cloudCode = q('.cli code', target)?.textContent ?? '';
    expect([cloudCode.includes('--max-preempt-retries 0'), cloudCode.includes('--server http://gpu-box:7878'), /--data ds_\w+/.test(cloudCode), q('.cli', target)?.textContent?.includes('FOLO_TOKEN')]).toEqual([true, true, true, true]);

    await submitForm(target);
    expect(createSpy).toHaveBeenCalledOnce();
    expect(createSpy.mock.calls[0]![0].compute?.connection_id).toBe('cc_4d2a');
    expect(createSpy.mock.calls[0]![1]).toEqual({ max_preempt_retries: 0 });
    for (const call of estimateSpy.mock.calls) expect('max_preempt_retries' in (call[0] as unknown as Record<string, unknown>)).toBe(false);
  });
});

describe('New run form bindings, validation, and Summary sheet', () => {
  it('preserves typed run name, syncs dataset select/cards, and drives phone arch picker via keyboard', async () => {
    const { api: a1, target: t1 } = await open();
    typeIn(q<HTMLInputElement>('input#name', t1)!, 'my-run');
    click(q<HTMLInputElement>('input[name="dataset"]:not(:checked)', t1)!);
    click(q<HTMLInputElement>('input[name="arch"][value="folo-m"]', t1)!);
    expect(q<HTMLInputElement>('input#name', t1)!.value).toBe('my-run');
    expect((await start(a1, t1)).name).toBe('my-run');
    resetSubcase();

    const { api: a2, target: t2 } = await open();
    const other = q<HTMLInputElement>('input[name="dataset"]:not(:checked)', t2)!.value;
    chooseOpt(q<HTMLSelectElement>('select#dataset-pick', t2)!, other);
    const otherRadio = q<HTMLInputElement>(`input[name="dataset"][value="${other}"]`, t2)!;
    expect([otherRadio.checked, otherRadio.closest('.card')!.classList.contains('on')]).toEqual([true, true]);
    const back = q<HTMLInputElement>('input[name="dataset"]:not(:checked)', t2)!;
    click(back);
    expect(q<HTMLSelectElement>('select#dataset-pick', t2)!.value).toBe(back.value);
    expect((await start(a2, t2)).dataset_id).toBe(back.value);
    resetSubcase();

    setViewportWidth(390);
    const { api: a3, target: t3 } = await open();
    expect(checked(t3, 'arch-pick')).toBe('S');
    pressKey(q('#arch-pick', t3)!, 'ArrowRight');
    expect([checked(t3, 'arch-pick'), q<HTMLInputElement>('input[name="arch"]:checked', t3)!.value]).toEqual(['M', 'folo-m']);
    pressKey(q('#arch-pick', t3)!, 'Home');
    expect([checked(t3, 'arch-pick'), rowVal(t3, 'Model')]).toEqual(['N', 'folo-n']);
    expect((await start(a3, t3)).arch).toBe('folo-n');
  });

  it('auto-derives uniform dataset imgsz, keeps manual imgsz across dataset switch, and sends Advanced settings + lr0/seed validation', async () => {
    const api = new MockApi('normal', 0);
    const real = api.datasetImages.bind(api);
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, qArgs) => {
      const r = await real(id, qArgs);
      return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) };
    });
    const { target } = await openRunNew({ api, query: '?dataset=ds_shapes', stubRouterGo: true, waitFor: 'none', clearSession: true });
    await until(() => checked(target, 'imgsz') === '320', 'the dataset’s own size');
    pressKey(q('#batch', target)!, 'ArrowLeft');
    expect([checked(target, 'batch'), rowVal(target, 'Batch')]).toEqual(['8', '8']);
    click(qa<HTMLElement>('#imgsz [role="radio"]', target).find((b) => textOf(b) === '480')!);
    expect(rowVal(target, 'Image size')).toBe('480 px');
    click(q<HTMLInputElement>('input[name="dataset"]:not([value="ds_shapes"])', target)!);
    await new Promise((r) => setTimeout(r, 50));
    flush();
    expect(checked(target, 'imgsz')).toBe('480');
    const c1 = await start(api, target);
    expect([c1.batch, c1.imgsz]).toEqual([8, 480]);
    resetSubcase();

    const { api: a2, target: t2 } = await open();
    openAdvanced(t2);
    const lrHint = () => { const id = q<HTMLInputElement>('input#lr0', t2)!.getAttribute('aria-describedby'); return id ? q(`#${id}`, t2)?.textContent?.trim() : undefined; };
    expect(lrHint()).toBe('Not used with Auto, which picks 0.01. Choose an optimizer to set it.');
    click(qa<HTMLButtonElement>('#sec-model .seg button', t2).find((b) => b.textContent?.includes('FOLO v2'))!);
    expect(lrHint()).toBe('Not used with Auto, which picks 0.012. Choose an optimizer to set it.');
    const weightOpt = [...q<HTMLSelectElement>('select#weights', t2)!.options].find((o) => o.value !== 'none')!;
    chooseOpt(q<HTMLSelectElement>('select#weights', t2)!, weightOpt.value);
    expect(lrHint()).toBe('Not used with Auto, which picks 0.01. Choose an optimizer to set it.');
    chooseOpt(q<HTMLSelectElement>('select#opt', t2)!, 'adamw');
    expect(lrHint()).toBe('Warmup 3 epochs, then linear to 1%.');

    for (const [v, bad] of [['1e-46', true], ['9.9999999999', true], ['1e-30', false], ['0.01', false]] as const) {
      typeIn(q<HTMLInputElement>('input#lr0', t2)!, v);
      expect(q<HTMLInputElement>('input#lr0', t2)!.getAttribute('aria-invalid'), v).toBe(bad ? 'true' : null);
    }

    chooseOpt(q<HTMLSelectElement>('select#opt', t2)!, 'sgd');
    typeIn(q<HTMLInputElement>('input#lr0', t2)!, '0.02');
    typeIn(q<HTMLInputElement>('input#seed', t2)!, '7');
    expect(rowVal(t2, 'Optimizer')).toBe('SGD');
    const c2 = await start(a2, t2);
    expect([c2.optimizer, c2.lr0, c2.seed]).toEqual(['sgd', 0.02, 7]);
    resetSubcase();

    const { api: a3, target: t3 } = await open();
    openAdvanced(t3);
    const create = vi.spyOn(a3, 'createRun');
    for (const bad of ['9007199254740992', '-1', '9007199254740990.5', '1e3', '5.0', '+5', '1,000', '']) {
      typeIn(q<HTMLInputElement>('input#seed', t3)!, bad);
      expect(q('#seed-error', t3)!.textContent).toBe('A whole number from 0 to 9,007,199,254,740,991.');
    }
    typeIn(q<HTMLInputElement>('input#seed', t3)!, '9007199254740990.5');
    await submitForm(t3);
    expect(create).not.toHaveBeenCalled();
    for (const [raw, want] of [['9007199254740991', 9007199254740991], [' 007 ', 7], ['4294967296', 4294967296]] as const) {
      typeIn(q<HTMLInputElement>('input#seed', t3)!, raw);
      expect(q('#seed-error', t3)).toBeNull();
      create.mockClear();
      expect((await start(a3, t3)).seed).toBe(want);
      await until(() => !q<HTMLButtonElement>('button[type="submit"]', t3)?.disabled, 'submit idle');
    }
  });

  it('edits augmentation sliders with Defaults reset and toggles Summary sheet / shared steps state', async () => {
    const { api, target } = await open();
    click(q<HTMLButtonElement>('.aug-toggle', target)!);
    const slider = (label: string) => qa('#sec-aug .slider', target).find((s) => q('label', s)?.textContent === label)!;
    const slide = (label: string, v: string) => { const inp = q<HTMLInputElement>('input[type="range"]', slider(label))!; inp.value = v; inp.dispatchEvent(new Event('input', { bubbles: true })); flush(); };
    slide('Mosaic', '0.5');
    slide('Colour jitter (saturation)', '0.3');
    expect([q('output', slider('Mosaic'))?.textContent, qa('.aug-line.wide-only .changed', target).map((s) => s.textContent)]).toEqual(['0.50', ['mosaic 0.5', 'colour 0.3']]);
    typeIn(q<HTMLInputElement>('input#close', target)!, '3');
    const sent = (await start(api, target)).augment;
    expect([sent.mosaic, sent.hsv[1], sent.close_mosaic]).toEqual([0.5, 0.3, 3]);
    click(btn(q('#sec-aug .aug-actions', target)!, 'Defaults'));
    expect([q<HTMLInputElement>('input', slider('Mosaic'))!.value, q<HTMLInputElement>('input', slider('Colour jitter (saturation)'))!.value, qa('.aug-line.wide-only .changed', target).length]).toEqual(['1', '0.7', 0]);
    typeIn(q<HTMLInputElement>('input#epochs', target)!, '8');
    expect(q<HTMLInputElement>('input#close', target)!.value).toBe('4');

    const dlg = q<HTMLDialogElement>('dialog', target)!;
    expect(dlg.open).toBe(false);
    click(q<HTMLButtonElement>('.dock-est', target)!);
    expect(dlg.open).toBe(true);
    click(btn(dlg, 'Keep editing'));
    expect(dlg.open).toBe(false);
    click(q<HTMLButtonElement>('.dock-est', target)!);
    click(qa<HTMLButtonElement>('.rv', dlg).find((b) => q('.rv-k', b)?.textContent === 'Epochs')!);
    expect(dlg.open).toBe(false);

    const rail = q<HTMLButtonElement>('.summary button.steps', target)!;
    click(rail);
    expect([!!document.getElementById('rail-steps-why'), !!document.getElementById('sheet-steps-why')]).toEqual([true, true]);
    click(q<HTMLButtonElement>('dialog button.steps', target)!);
    expect([document.getElementById('rail-steps-why'), rail.getAttribute('aria-expanded')]).toEqual([null, 'false']);
  });
});

describe('New run async Start guards, cloud hours edit, and pickWeights folo2 resolution', () => {
  async function startHeld(api: MockApi, target: HTMLElement) {
    let answer!: () => Promise<void>;
    const real = api.createRun.bind(api);
    vi.spyOn(api, 'createRun').mockImplementation((c) => new Promise((ok, fail) => (answer = () => real(c).then(ok, fail))));
    await submitForm(target);
    await until(() => answer, 'the request');
    return answer;
  }
  const wentToRun = () => vi.mocked(router.go).mock.calls.some(([to]) => /^\/runs\/(?!new)/.test(String(to)));
  async function answered(answer: () => Promise<void>) {
    const shown = vi.spyOn(toast, 'success');
    await answer();
    await until(() => shown.mock.calls.length, 'the start’s toast');
    flush();
  }

  it('navigates and clears draft while showing, stays put when user navigates or route is held, and preserves a reopened form', async () => {
    const { api, target } = await open();
    typeIn(q<HTMLInputElement>('input#name', target)!, 'first-form');
    expect(sessionStorage.getItem('folo.runNew.draft')).not.toBeNull();
    await answered(await startHeld(api, target));
    expect([wentToRun(), sessionStorage.getItem('folo.runNew.draft')]).toEqual([true, null]);
    resetSubcase();

    const first = await open();
    const ans1 = await startHeld(first.api, first.target);
    router.route = parse('#/datasets'); flush();
    await answered(ans1);
    expect(wentToRun()).toBe(false);
    resetSubcase();

    const second = await open();
    const ans2 = await startHeld(second.api, second.target);
    const release = router.holdWhile((to) => to.name === 'datasets');
    try {
      router.route = parse('#/datasets'); flush();
      expect([router.route.name, !!q('form', second.target)]).toEqual(['run-new', true]);
      await answered(ans2);
      expect(wentToRun()).toBe(false);
    } finally { release(); }
    resetSubcase();

    const a = await open();
    const ans3 = await startHeld(a.api, a.target);
    a.unmount();
    const b = await open();
    typeIn(q<HTMLInputElement>('input#name', b.target)!, 'second-form');
    await answered(ans3);
    expect(wentToRun()).toBe(false);
    await until(() => { const d = sessionStorage.getItem('folo.runNew.draft'); return d && JSON.parse(d).name === 'second-form'; }, 'the second form’s debounced draft');
  });

  it('keeps hand-typed 0 -> 0.25 cloud stop-after hours without snapping back when estimate updates', async () => {
    const { api, target } = await open();
    await until(() => qa('select#runon option', target).length > 1, 'cloud connection options');
    chooseOpt(q<HTMLSelectElement>('select#runon', target)!, qa<HTMLOptionElement>('select#runon option', target)[1]!.value);
    const hours = await until(() => q<HTMLInputElement>('input#hours', target), 'Stop after input');
    await until(() => Number(hours.value) >= 1, 'default stop-after limit');
    await new Promise((r) => setTimeout(r, 400)); flush();

    hours.value = '0'; hours.dispatchEvent(new Event('input', { bubbles: false })); flush();
    expect([hours.value, hours.getAttribute('aria-invalid')]).toEqual(['0', 'true']);
    typeIn(hours, '0.25');
    expect([hours.value, hours.getAttribute('aria-invalid')]).toEqual(['0.25', null]);
    expect((await start(api, target)).compute?.max_hours).toBe(0.25);
  });

  it('avoids v1 arch/error flash while resolving a wire folo-n v2 checkpoint and honors newer explicit arch changes', async () => {
    const mk = (id: string, name: string): Model => ({ id, name, arch: 'folo-n', imgsz: 640, classes: ['circle'], params: 7_179_024, flops_g: 18.2, bytes: 14_400_000, created: '2026-11-27T00:00:00Z', run_id: null, metrics: null });
    const [wireV2, wireV1] = [mk('m_v2_pick', 'shapes-folo2-n-best'), mk('m_v1_pick', 'shapes-v1-n-best')];
    const ds: Dataset = { id: 'ds_shapes', name: 'playtest-shapes', path: '/tmp/shapes', format: 'yolo', classes: ['circle'], splits: { train: 12, val: 4, test: 0 }, created: '2026-11-27T00:00:00Z' };
    const sys: SystemInfo = { cpu: { name: 'test-cpu', threads: 8, util: 0 }, memory: { total_bytes: 16e9, used_bytes: 4e9 }, gpus: [], features: [FOLO2_FEATURE] };
    let resolveV2!: (m: Model) => void;
    let resolveV1!: (m: Model) => void;
    hub.api = Object.assign(new MockApi('normal', 0), {
      mock: false as const, datasets: async () => [ds], dataset: async () => ds, runs: async () => [],
      models: async () => [wireV2, wireV1], system: async () => sys,
      model: (id: string) => new Promise<Model>((r) => (id === 'm_v2_pick' ? (resolveV2 = r) : (resolveV1 = r))),
    });
    hub.mode = 'live';
    router.route = parse('#/runs/new?arch=folo2-x');

    let s!: ReturnType<typeof runNewState>;
    mountView(() => { s = runNewState(); return <div />; });
    await until(() => s.otherChoices.get().length > 0, 'otherChoices');
    expect(s.arch.get()).toBe('folo2-x');

    s.weights.set('m_v2_pick'); s.pickWeights('m_v2_pick'); flush();
    expect([s.arch.get(), s.errors.get().weights, s.valid.get()]).toEqual(['folo2-x', null, false]);
    resolveV2({ ...wireV2, arch: 'folo2-n' });
    await until(() => s.arch.get() === 'folo2-n', 'resolved arch');
    expect([s.weights.get(), s.errors.get().weights]).toEqual(['m_v2_pick', null]);

    s.weights.set('m_v1_pick'); s.pickWeights('m_v1_pick'); flush();
    s.arch.set('folo2-m'); flush();
    expect(s.weights.get()).toBe('none');
    resolveV1(wireV1);
    await new Promise((r) => setTimeout(r, 10)); flush();
    expect([s.arch.get(), s.weights.get()]).toEqual(['folo2-m', 'none']);
  });
});
