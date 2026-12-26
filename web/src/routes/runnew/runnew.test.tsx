// @vitest-environment happy-dom
// Component, DOM, unit, and API-hydration tests for New run: sections, CLI preview, validation, drafts, estimates, async guards, and FOLO v2 contracts.
import { computed, flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ARCH_HYDRATE_DEADLINE_MS } from '$lib/api/archHydrate';
import { HttpApi } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { closeMosaicEpochs } from '$lib/api/progress';
import { healthy, jsonRes, stubFetchCalls } from '$lib/api/testHelpers.testing';
import type { Resource } from '$lib/api/resource';
import type { Arch, Dataset, Model, Run, SystemInfo, ThroughputTable, TrainConfig } from '$lib/api/types';
import { archFamily, archFromCli, archNameSuffix, archWithFamily, FOLO2_FEATURE, isArch, isFolo2Arch, smallerArchInFamily, V2_ARCHES } from '$lib/arch';
import { oomFixes, oomScale } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { splitCliFlags, trainCommand, withAutoBatch } from '$lib/trainCli';
import { toast } from '$lib/ui/toast';
import type { ListedDataset } from '../datasets/problem';
import {
  btn, chooseOpt, click, deferred, hostEl, mountRoot, mountView, openRunNew, pressKey, q, qa, resetSubcase,
  saveRouteState, setViewportWidth, stubClipboard, submitForm, teardownRoute, textOf, typeIn, until,
} from '../routeTestHarness.testing';
import {
  canonicalDevice, clipName, DEFAULT_AUGMENT, DRAFT_DEBOUNCE_MS, DRAFT_KEY, errorCount, FIELD, firstError, formErrors,
  isDraft, jumpTarget, missingDevice, nameHint, nameLength, noValNote, parseInitialQuery, parseQueryInt, readDraft,
  runName, saveDraft, uniqueName, useDraftPersistence, type Draft, type FormErrors, type Jump,
} from './draft';
import {
  aheadLine, aheadOf, AMP_SPEEDUP, archesForFamily, autoCloseMosaic, defaultImgsz, estimate, estimateKey, reviewRows,
  shortRun, startedToast, startHintOf, warmup, warmupIters, withServerCliName,
} from './estimate';
import ModelSection, { DatasetSection } from './ModelSection';
import { runNewState, CloudPick } from './state';
import { CliCommand, EstimateFigures, WhyLine } from './SummaryRail';

beforeEach(saveRouteState);
afterEach(teardownRoute);

const SERVER = 'http://127.0.0.1:7878', GiB = 2 ** 30;
const cleanErrors = (): FormErrors => Object.fromEntries(Object.keys(FIELD).map((k) => [k, null])) as FormErrors;
const open = (query = '', api?: MockApi, waitFor: 'dataset' | 'none' = 'dataset') =>
  openRunNew({ query, api, stubRouterGo: true, waitFor, clearSession: true });
const checked = (root: ParentNode, group: string) => q(`#${group} [aria-checked="true"]`, root)?.textContent?.trim();
const rowVal = (root: ParentNode, k: string) => qa('.summary .rv', root).find((r) => q('.rv-k', r)?.textContent === k)?.querySelector('.rv-v')?.textContent;
const makeDraft = (o: Partial<Draft> = {}): Draft => ({
  server: 'mock', query: '', datasetId: 'ds_1', arch: 'folo-s', epochs: 100, batch: '16', imgsz: '640', imgszChosen: false,
  device: 'auto', optimizer: 'auto', amp: false, e2e: false, lr0: 0.01, seed: '0', seedOver: false, weights: 'none',
  name: 'run-1', nameEdited: false, closeEdited: false, advancedOpen: false, augOpen: false,
  augment: { ...DEFAULT_AUGMENT, hsv: [...DEFAULT_AUGMENT.hsv] },
  cloud: { target: 'local', offerId: null, offerChosen: false, hours: null, hoursEdited: false }, ...o,
});
const makeCfg = (o: Partial<TrainConfig> = {}): TrainConfig => ({
  name: 'run-alpha', dataset_id: 'ds_shapes', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640, device: 'auto',
  optimizer: 'auto', lr0: 0.01, weights: null, seed: 0, augment: { ...DEFAULT_AUGMENT, hsv: [...DEFAULT_AUGMENT.hsv] }, ...o,
});
const makeModel = (o: Partial<Model> = {}): Model => ({
  id: 'm_1', name: 'shapes-folo-s-best', arch: 'folo-s', imgsz: 640, classes: ['circle'], params: 7_179_024,
  flops_g: 18.2, bytes: 14_400_000, created: '2026-11-27T00:00:00Z', run_id: null, metrics: null, ...o,
});
const makeRun = (o: Partial<Run> = {}, cfg: Partial<TrainConfig> = {}): Run => ({
  id: 'run_1', name: 'shapes-folo-s', status: 'completed', device: 'cpu', epoch: 1, epochs: 1, step: 1, steps_per_epoch: 1,
  eta_s: 0, model_id: null, created: '2026-11-27T00:00:00Z', started: '2026-11-27T00:00:01Z', finished: '2026-11-27T00:00:02Z',
  error: null, best: null, config: makeCfg({ name: o.name ?? 'shapes-folo-s', ...cfg }), ...o,
});

function memoryStorage() {
  const map = new Map<string, string>();
  let writes = 0;
  const storage = {
    get length() { return map.size; }, clear: () => map.clear(), key: (i: number) => [...map.keys()][i] ?? null,
    getItem: (k: string) => map.get(k) ?? null, setItem: (k: string, v: string) => { writes++; map.set(k, v); },
    removeItem: (k: string) => void map.delete(k),
  } as Storage;
  return { storage, writes: () => writes, read: () => map.get(DRAFT_KEY) ?? null };
}

async function start(api: MockApi, target: HTMLElement): Promise<TrainConfig> {
  const create = vi.spyOn(api, 'createRun');
  await submitForm(target);
  await until(() => create.mock.calls.length, 'the request');
  expect(create).toHaveBeenCalledTimes(1);
  return create.mock.calls[0]![0];
}

function openAdvanced(target: HTMLElement) {
  const adv = q<HTMLDetailsElement>('#sec-train details.advanced', target)!;
  adv.open = true; adv.dispatchEvent(new Event('toggle')); flush();
}

describe('New run components: DatasetSection, ModelSection, WhyLine, EstimateFigures, CliCommand', () => {
  it('announces DatasetSection train-only note, updates WhyLine reactively, and pluralizes EstimateFigures', () => {
    const ds = (id: string, train: number, val: number) => ({ id, name: id, format: 'yolo', path: `D:/data/${id}`, splits: { train, val, test: 0 }, classes: ['bolt'] }) as unknown as ListedDataset;
    const list = [ds('train-only', 192, 0), ds('with-val', 192, 48)], id = signal('with-val');
    const datasets = { data: list } as unknown as Resource<ListedDataset[]>;
    const { target: tDs } = mountView(() => <DatasetSection datasets={datasets} bind:datasetId={id} dataset={list.find((d) => d.id === id.get())} errors={cleanErrors()} />);
    const note = () => q('#dataset-note', tDs)?.textContent?.trim() ?? null, desc = (sel: string) => q(sel, tDs)?.getAttribute('aria-describedby') ?? null;
    expect([note(), !!q('[aria-live="polite"]', tDs)]).toEqual([null, true]);
    click(q<HTMLInputElement>('input[name="dataset"][value="train-only"]', tDs)!);
    expect([id.get(), !!q('[aria-live="polite"] #dataset-note', tDs), desc('[role="radiogroup"]')]).toEqual(['train-only', true, 'dataset-note']);
    expect(note()).toMatch(/^No validation images: each epoch is scored on the training images/);
    expect(desc('select#dataset-pick')).toContain('dataset-note');
    click(q<HTMLInputElement>('input[name="dataset"][value="with-val"]', tDs)!);
    expect([note(), desc('[role="radiogroup"]'), (desc('select#dataset-pick') ?? '').includes('dataset-note')]).toEqual([null, null, false]);
    resetSubcase();

    const jump = vi.fn(), why = signal<{ text: string; key: Jump; more?: number } | null>({ text: 'Run name: empty', key: 'name', more: 2 });
    const { target: tWhy } = mountView(() => <WhyLine id="start-why" why={why.get()} jump={jump} />);
    expect(q('#start-why', tWhy)?.textContent).toBe('Run name: empty (+2 more)');
    click(q<HTMLButtonElement>('#start-why button', tWhy)!);
    expect(jump).toHaveBeenCalledWith('name');
    why.set({ text: 'Epochs: bad', key: 'epochs', more: 0 }); flush();
    expect(q('#start-why', tWhy)?.textContent).toBe('Epochs: bad');
    why.set(null); flush();
    expect(q('#start-why', tWhy)).toBeNull();
    resetSubcase();

    const [cfg, epochs] = [signal<[number, number, number]>([0, 0, 0]), signal(0)], val = <T,>(v: T) => computed(() => v);
    const estS: Parameters<typeof EstimateFigures>[0]['s'] = {
      noFigures: val(false), estReady: val(true), batchN: val(16), stepsOpen: signal(false), estStale: val(false),
      estimating: signal(false), memShown: val(false), vram: val(0), onCloud: val(false), cloudCost: val(null),
      gpuMem: val(null), scale: val(1), onCpu: val(false), vramLevel: val(null), vramPct: val(0), noFit: val(false),
      fix: val(null), fixLoading: val(false), shortWhy: signal(true), epochs,
      cloudPick: { offer: val(undefined), hours: signal(0) } as unknown as CloudPick,
      sched: computed(() => ({ stepsPerEpoch: cfg.get()[0], accumulate: 4, steps: cfg.get()[1], warmup: 0 })),
      est: computed(() => ({ stepsPerEpoch: Math.max(1, cfg.get()[0]), imgsPerS: 100, epochSeconds: 1, totalSeconds: 7, lowSeconds: 5, highSeconds: 10, vramBytes: GiB, phases: [{ phase: 'mosaic' as const, epochs: Math.max(1, cfg.get()[2]), train_imgs_per_s: 100, epoch_s: 1 }], valImages: 4, valImgsPerS: 200, startupS: 6 })),
      shown: computed(() => ({ lo: 5, hi: 10, rough: false, basis: 'Reference', how: 'Reference timing.', updated: null, phases: [{ phase: 'mosaic' as const, epochs: Math.max(1, cfg.get()[2]), train_imgs_per_s: 100, epoch_s: 1 }], val: { images: 4, rate: 200, reference: true }, startup: 6, vram: GiB, vramMeasured: false })),
      short: computed(() => ({ stepsPerEpoch: cfg.get()[0], accumulate: 4, steps: cfg.get()[1], warmup: 0, scratch: true, warmupHeavy: false, epochs: 200 })),
    };
    const { target: tEst } = mountView(() => <EstimateFigures s={estS} where="rail" />);
    for (const [spe, total, ep, wSched, wCallout, wDetail] of [
      [0, 0, 0, '0 optimizer steps / epoch', 'Too short to learn: 0 optimizer steps.', '0 epochs × 0 optimizer steps.'],
      [1, 1, 1, '1 optimizer step / epoch', 'Too short to learn: 1 optimizer step.', '1 epoch × 1 optimizer step.'],
      [2, 4, 2, '2 optimizer steps / epoch', 'Too short to learn: 4 optimizer steps.', '2 epochs × 2 optimizer steps.'],
    ] as const) {
      cfg.set([spe, total, ep]); epochs.set(ep); flush();
      expect([q('dd.sched button.steps', tEst)?.textContent?.includes(wSched), q('.short p.callout span', tEst)?.textContent?.trim(), textOf(q('.short-why p', tEst)).includes(wDetail)]).toEqual([true, wCallout, true]);
    }
  });

  it('switches ModelSection between FOLO v1 and FOLO v2 preserving scale and disables v2 when unsupported', () => {
    const [arch, weights, folo2Supported] = [signal<Arch>('folo-s'), signal('none'), signal(true)];
    const s: Parameters<typeof ModelSection>[0]['s'] = {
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
    const onCpu = signal(false), baseParts = ['folo train', '--data D:/shapes', '--model folo-s', '--epochs 100', '--batch 16', '--imgsz 640'], baseLine = baseParts.join(' ');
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
    const payload = await start(api, tRun);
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
    const { target } = await open('', api);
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
    expect([createSpy.mock.calls[0]![0].compute?.connection_id, createSpy.mock.calls[0]![1]]).toEqual(['cc_4d2a', { max_preempt_retries: 0 }]);
    for (const call of estimateSpy.mock.calls) expect('max_preempt_retries' in (call[0] as unknown as Record<string, unknown>)).toBe(false);
  });
});

describe('New run form bindings, validation, and Summary sheet', () => {
  it('preserves typed run name, syncs dataset select/cards, and drives phone arch picker via keyboard', async () => {
    const { api: a1, target: t1 } = await open();
    typeIn(q<HTMLInputElement>('input#name', t1)!, 'my-run');
    click(q<HTMLInputElement>('input[name="dataset"]:not(:checked)', t1)!);
    click(q<HTMLInputElement>('input[name="arch"][value="folo-m"]', t1)!);
    expect([q<HTMLInputElement>('input#name', t1)!.value, (await start(a1, t1)).name]).toEqual(['my-run', 'my-run']);
    resetSubcase();

    const { api: a2, target: t2 } = await open();
    const other = q<HTMLInputElement>('input[name="dataset"]:not(:checked)', t2)!.value;
    chooseOpt(q<HTMLSelectElement>('select#dataset-pick', t2)!, other);
    const otherRadio = q<HTMLInputElement>(`input[name="dataset"][value="${other}"]`, t2)!;
    expect([otherRadio.checked, otherRadio.closest('.card')!.classList.contains('on')]).toEqual([true, true]);
    const back = q<HTMLInputElement>('input[name="dataset"]:not(:checked)', t2)!;
    click(back);
    expect([q<HTMLSelectElement>('select#dataset-pick', t2)!.value, (await start(a2, t2)).dataset_id]).toEqual([back.value, back.value]);
    resetSubcase();

    setViewportWidth(390);
    const { api: a3, target: t3 } = await open();
    expect(checked(t3, 'arch-pick')).toBe('S');
    pressKey(q('#arch-pick', t3)!, 'ArrowRight');
    expect([checked(t3, 'arch-pick'), q<HTMLInputElement>('input[name="arch"]:checked', t3)!.value]).toEqual(['M', 'folo-m']);
    pressKey(q('#arch-pick', t3)!, 'Home');
    expect([checked(t3, 'arch-pick'), rowVal(t3, 'Model'), (await start(a3, t3)).arch]).toEqual(['N', 'folo-n', 'folo-n']);
  });

  it('auto-derives uniform dataset imgsz, keeps manual imgsz across dataset switch, and sends Advanced settings + lr0/seed validation', async () => {
    const api = new MockApi('normal', 0), real = api.datasetImages.bind(api);
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, qArgs) => { const r = await real(id, qArgs); return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) }; });
    const { target } = await open('?dataset=ds_shapes', api, 'none');
    await until(() => checked(target, 'imgsz') === '320', 'the dataset’s own size');
    pressKey(q('#batch', target)!, 'ArrowLeft');
    expect([checked(target, 'batch'), rowVal(target, 'Batch')]).toEqual(['8', '8']);
    click(qa<HTMLElement>('#imgsz [role="radio"]', target).find((b) => textOf(b) === '480')!);
    expect(rowVal(target, 'Image size')).toBe('480 px');
    click(q<HTMLInputElement>('input[name="dataset"]:not([value="ds_shapes"])', target)!);
    await new Promise((r) => setTimeout(r, 50)); flush();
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
    chooseOpt(q<HTMLSelectElement>('select#weights', t2)!, [...q<HTMLSelectElement>('select#weights', t2)!.options].find((o) => o.value !== 'none')!.value);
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
    slide('Mosaic', '0.5'); slide('Colour jitter (saturation)', '0.3');
    expect([q('output', slider('Mosaic'))?.textContent, qa('.aug-line.wide-only .changed', target).map((s) => s.textContent)]).toEqual(['0.50', ['mosaic 0.5', 'colour 0.3']]);
    typeIn(q<HTMLInputElement>('input#close', target)!, '3');
    const sent = (await start(api, target)).augment;
    expect([sent.mosaic, sent.hsv[1], sent.close_mosaic]).toEqual([0.5, 0.3, 3]);
    click(btn(q('#sec-aug .aug-actions', target)!, 'Defaults'));
    expect([q<HTMLInputElement>('input', slider('Mosaic'))!.value, q<HTMLInputElement>('input', slider('Colour jitter (saturation)'))!.value, qa('.aug-line.wide-only .changed', target).length]).toEqual(['1', '0.7', 0]);
    typeIn(q<HTMLInputElement>('input#epochs', target)!, '8');
    expect(q<HTMLInputElement>('input#close', target)!.value).toBe('4');
    expect([qa('.aug-line.wide-only .changed', target).length, q('.aug-line.phone-only', target)?.textContent?.trim()]).toEqual([0, 'All 7 settings at their defaults']);

    // Restored short-epoch draft: clicking Defaults must keep autoCloseMosaic(epochs), not jump to 10 and break validation.
    resetSubcase();
    saveDraft(makeDraft({ server: 'mock', query: '', datasetId: 'ds_shapes', epochs: 5, augment: { ...DEFAULT_AUGMENT, mosaic: 0.5, hsv: [...DEFAULT_AUGMENT.hsv], close_mosaic: 2 }, closeEdited: false, augOpen: true }));
    const restored = await openRunNew({ stubRouterGo: true, clearSession: false });
    expect([q<HTMLInputElement>('input#epochs', restored.target)!.value, q<HTMLInputElement>('input#close', restored.target)!.value]).toEqual(['5', '2']);
    click(btn(q('#sec-aug .aug-actions', restored.target)!, 'Defaults'));
    expect([
      q<HTMLInputElement>('input#close', restored.target)!.value,
      q('#close-error', restored.target),
      q<HTMLButtonElement>('.summary button[type="submit"]', restored.target)!.disabled,
      qa('.aug-line.wide-only .changed', restored.target).length,
      q('.aug-line.phone-only', restored.target)?.textContent?.trim(),
    ]).toEqual(['2', null, false, 0, 'All 7 settings at their defaults']);
    const restoredSent = (await start(restored.api, restored.target)).augment;
    expect([restoredSent.mosaic, restoredSent.close_mosaic]).toEqual([1, 2]);
    await until(() => !q<HTMLButtonElement>('.summary button[type="submit"]', restored.target)?.disabled, 'restored submit idle');
    typeIn(q<HTMLInputElement>('input#epochs', restored.target)!, '100');
    expect([q<HTMLInputElement>('input#close', restored.target)!.value, qa('.aug-line.wide-only .changed', restored.target).length]).toEqual(['10', 0]);
    typeIn(q<HTMLInputElement>('input#epochs', restored.target)!, '0');
    click(btn(q('#sec-aug .aug-actions', restored.target)!, 'Defaults'));
    typeIn(q<HTMLInputElement>('input#epochs', restored.target)!, '5');
    expect([q<HTMLInputElement>('input#close', restored.target)!.value, q('#close-error', restored.target)]).toEqual(['2', null]);
    resetSubcase();
    const { target: tSheet } = await open();

    const dlg = q<HTMLDialogElement>('dialog', tSheet)!;
    expect(dlg.open).toBe(false);
    click(q<HTMLButtonElement>('.dock-est', tSheet)!); expect(dlg.open).toBe(true);
    click(btn(dlg, 'Keep editing')); expect(dlg.open).toBe(false);
    click(q<HTMLButtonElement>('.dock-est', tSheet)!);
    click(qa<HTMLButtonElement>('.rv', dlg).find((b) => q('.rv-k', b)?.textContent === 'Epochs')!);
    expect(dlg.open).toBe(false);

    const rail = q<HTMLButtonElement>('.summary button.steps', tSheet)!;
    click(rail);
    expect([!!document.getElementById('rail-steps-why'), !!document.getElementById('sheet-steps-why')]).toEqual([true, true]);
    click(q<HTMLButtonElement>('dialog button.steps', tSheet)!);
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
    await answer(); await until(() => shown.mock.calls.length, 'the start’s toast'); flush();
  }

  it('navigates and clears draft while showing, stays put when user navigates or route is held, and preserves a reopened form', async () => {
    const { api, target } = await open();
    typeIn(q<HTMLInputElement>('input#name', target)!, 'first-form');
    expect(sessionStorage.getItem(DRAFT_KEY)).not.toBeNull();
    await answered(await startHeld(api, target));
    expect([wentToRun(), sessionStorage.getItem(DRAFT_KEY)]).toEqual([true, null]);
    resetSubcase();

    const first = await open(), ans1 = await startHeld(first.api, first.target);
    router.route = parse('#/datasets'); flush();
    await answered(ans1);
    expect(wentToRun()).toBe(false);
    resetSubcase();

    const second = await open(), ans2 = await startHeld(second.api, second.target);
    const release = router.holdWhile((to) => to.name === 'datasets');
    try {
      router.route = parse('#/datasets'); flush();
      expect([router.route.name, !!q('form', second.target)]).toEqual(['run-new', true]);
      await answered(ans2);
      expect(wentToRun()).toBe(false);
    } finally { release(); }
    resetSubcase();

    const a = await open(), ans3 = await startHeld(a.api, a.target);
    a.unmount();
    const b = await open();
    typeIn(q<HTMLInputElement>('input#name', b.target)!, 'second-form');
    await answered(ans3);
    expect(wentToRun()).toBe(false);
    await until(() => { const d = sessionStorage.getItem(DRAFT_KEY); return d && JSON.parse(d).name === 'second-form'; }, 'the second form’s debounced draft');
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
    expect([hours.value, hours.getAttribute('aria-invalid'), (await start(api, target)).compute?.max_hours]).toEqual(['0.25', null, 0.25]);
  });

  it('avoids v1 arch/error flash while resolving a wire folo-n v2 checkpoint and honors newer explicit arch changes', async () => {
    const [wireV2, wireV1] = [makeModel({ id: 'm_v2_pick', name: 'shapes-folo2-n-best', arch: 'folo-n' }), makeModel({ id: 'm_v1_pick', name: 'shapes-v1-n-best', arch: 'folo-n' })];
    const ds: Dataset = { id: 'ds_shapes', name: 'playtest-shapes', path: '/tmp/shapes', format: 'yolo', classes: ['circle'], splits: { train: 12, val: 4, test: 0 }, created: '2026-11-27T00:00:00Z' };
    const sys: SystemInfo = { cpu: { name: 'test-cpu', threads: 8, util: 0 }, memory: { total_bytes: 16e9, used_bytes: 4e9 }, gpus: [], features: [FOLO2_FEATURE] };
    const v2 = deferred<Model>(), v1 = deferred<Model>();
    const model = vi.fn((id: string) => id === 'm_v2_pick' ? v2.promise : v1.promise);
    hub.api = Object.assign(new MockApi('normal', 0), {
      mock: false as const, datasets: async () => [ds], dataset: async () => ds, runs: async () => [],
      models: async () => [wireV2, wireV1], model, system: async () => sys,
    });
    hub.mode = 'live'; router.route = parse('#/runs/new?arch=folo2-x');

    let s!: ReturnType<typeof runNewState>;
    mountView(() => { s = runNewState(); return <div />; });
    await until(() => s.otherChoices.get().length > 0, 'otherChoices');
    expect(s.arch.get()).toBe('folo2-x');

    s.weights.set('m_v2_pick'); s.pickWeights('m_v2_pick'); flush();
    expect(model).toHaveBeenCalledWith('m_v2_pick');
    expect([s.arch.get(), s.errors.get().weights, s.valid.get()]).toEqual(['folo2-x', null, false]);
    v2.resolve({ ...wireV2, arch: 'folo2-n' });
    await until(() => s.arch.get() === 'folo2-n', 'resolved arch');
    expect([s.weights.get(), s.errors.get().weights]).toEqual(['m_v2_pick', null]);

    model.mockClear();
    s.weights.set('m_v1_pick'); s.pickWeights('m_v1_pick'); flush();
    expect(model).toHaveBeenCalledWith('m_v1_pick');
    s.arch.set('folo2-m'); flush();
    expect(s.weights.get()).toBe('none');
    v1.resolve(wireV1);
    await new Promise((r) => setTimeout(r, 10)); flush();
    expect([s.arch.get(), s.weights.get()]).toEqual(['folo2-m', 'none']);
  });
});

describe('runnew draft schema, debounced persistence, and query/CLI helpers', () => {
  const sampleDraft = makeDraft({ server: SERVER, datasetId: 'ds_shapes', epochs: null, name: 'shapes-s-1' });

  it('reads valid drafts and drops other-server, malformed, or blocked-storage drafts', () => {
    const { storage } = memoryStorage();
    saveDraft(sampleDraft, () => storage);
    expect(readDraft(SERVER, () => storage)).toEqual(sampleDraft);
    for (const other of ['http://127.0.0.1:7979', 'mock']) {
      const s = memoryStorage().storage; saveDraft(sampleDraft, () => s);
      expect([readDraft(other, () => s), s.getItem(DRAFT_KEY)]).toEqual([null, null]);
    }
    const bad = memoryStorage().storage; bad.setItem(DRAFT_KEY, '{');
    expect([readDraft(SERVER, () => bad), bad.getItem(DRAFT_KEY), readDraft(SERVER, () => { throw new Error('blocked'); })]).toEqual([null, null, null]);

    for (const [label, change] of [
      ['hsv null', (d) => ({ ...d, augment: { ...d.augment, hsv: null } })], ['hsv of two', (d) => ({ ...d, augment: { ...d.augment, hsv: [0.1, 0.2] } })],
      ['hsv of strings', (d) => ({ ...d, augment: { ...d.augment, hsv: ['0.1', 0.2, 0.3] } })], ['mosaic out of range', (d) => ({ ...d, augment: { ...d.augment, mosaic: 2 } })],
      ['scale of 1', (d) => ({ ...d, augment: { ...d.augment, scale: 1 } })], ['augment array', (d) => ({ ...d, augment: [] })],
      ['unknown size', (d) => ({ ...d, arch: 'folo-z' })], ['unknown optimizer', (d) => ({ ...d, optimizer: 'adam' })],
      ['epochs text', (d) => ({ ...d, epochs: '7' })], ['missing flag', ({ amp: _, ...d }) => d],
      ['cloud target bad', (d) => ({ ...d, cloud: { ...d.cloud, target: 1 } })], ['not object', () => [1, 2]], ['null', () => null], ['no server', ({ server: _, ...d }) => d],
    ] as [string, (d: Draft) => unknown][]) {
      const s = memoryStorage().storage; s.setItem(DRAFT_KEY, JSON.stringify(change(sampleDraft)));
      expect([readDraft(SERVER, () => s), s.getItem(DRAFT_KEY)], label).toEqual([null, null]);
    }
  });

  it('writes initial ready draft immediately, debounces rapid edits, flushes on cleanup, and guards ownership on markStarted', () => {
    vi.useFakeTimers();
    const mem = memoryStorage(), [name, ready] = [signal('initial'), signal(false)];
    const stop1 = mountRoot(() => useDraftPersistence({ ready: () => ready.get(), build: () => makeDraft({ name: name.get() }), store: () => mem.storage }));
    flush(); expect(mem.writes()).toBe(0);
    ready.set(true); flush(); expect([mem.writes(), JSON.parse(mem.read()!).name]).toEqual([1, 'initial']);
    for (const v of ['a', 'ab', 'abc']) { name.set(v); flush(); }
    expect(mem.writes()).toBe(1);
    vi.advanceTimersByTime(DRAFT_DEBOUNCE_MS - 1); expect(mem.writes()).toBe(1);
    vi.advanceTimersByTime(1); expect([mem.writes(), JSON.parse(mem.read()!).name]).toEqual([2, 'abc']);
    stop1();

    const mem2 = memoryStorage(), epochs = signal(100);
    const stop2 = mountRoot(() => useDraftPersistence({ ready: () => true, build: () => makeDraft({ epochs: epochs.get() }), store: () => mem2.storage }));
    flush(); epochs.set(42); flush(); expect(mem2.writes()).toBe(1);
    stop2(); expect([mem2.writes(), JSON.parse(mem2.read()!).epochs]).toEqual([2, 42]);

    const epochs2 = signal(50);
    const stop3 = mountRoot(() => useDraftPersistence({ ready: () => true, build: () => makeDraft({ epochs: epochs2.get() }), store: () => mem2.storage }));
    flush(); epochs2.set(60); flush(); mem2.storage.setItem(DRAFT_KEY, '{"external":true}');
    stop3(); expect(mem2.read()).toBe('{"external":true}');

    const mem3 = memoryStorage(), [n1, n2] = [signal('first'), signal('second')];
    let ctrl1!: ReturnType<typeof useDraftPersistence>;
    const stopA = mountRoot(() => { ctrl1 = useDraftPersistence({ ready: () => true, build: () => makeDraft({ name: n1.get() }), store: () => mem3.storage }); });
    flush(); expect(mem3.read()).not.toBeNull();
    const stopB = mountRoot(() => useDraftPersistence({ ready: () => true, build: () => makeDraft({ name: n2.get() }), store: () => mem3.storage }));
    flush(); n2.set('second-edited'); flush(); ctrl1.markStarted();
    vi.advanceTimersByTime(DRAFT_DEBOUNCE_MS);
    expect(JSON.parse(mem3.read()!).name).toBe('second-edited');
    stopA(); stopB();
  });

  it('parses URL query overrides, integer bounds, name-independent estimateKey, server CLI name updates, and withAutoBatch', () => {
    const linkDraft = makeDraft({ query: 'dataset=ds_a', datasetId: 'ds_a', arch: 'folo-m', epochs: 50, weights: 'm_old', name: 'old-name', nameEdited: true });
    const q = new URLSearchParams('dataset=ds_b&imgsz=960&weights=m_fast_n');
    expect(parseInitialQuery(q, null, linkDraft)).toEqual({ fromId: null, datasetId: 'ds_b', arch: 'folo-m', queryImgsz: true, imgsz: '960', imgszChosen: true, queryWeights: 'm_fast_n', weights: 'none' });
    expect(parseInitialQuery(q, linkDraft, linkDraft)).toEqual({ fromId: null, datasetId: 'ds_a', arch: 'folo-m', queryImgsz: false, imgsz: '640', imgszChosen: false, queryWeights: null, weights: 'm_old' });
    expect(parseInitialQuery(new URLSearchParams('weights=none'), null, linkDraft)).toMatchObject({ queryWeights: null, weights: 'none' });
    expect(parseInitialQuery(new URLSearchParams('weights=   '), null, null).queryWeights).toBeNull();

    const pq = new URLSearchParams('epochs=40&bad=0&imgsz=960&odd=650&blank=');
    for (const [k, lo, hi, step, want] of [['epochs', 1, 10000, 1, '40'], ['bad', 1, 10000, 1, null], ['imgsz', 64, 4096, 32, '960'], ['odd', 64, 4096, 32, null], ['blank', 1, 100, 1, null]] as const) {
      expect(parseQueryInt(pq, k, lo, hi, step)).toBe(want);
    }

    const cfg = makeCfg();
    expect(estimateKey(cfg)).toBe(estimateKey({ ...cfg, name: 'completely-different-name' }));
    expect(estimateKey(cfg)).not.toBe(estimateKey({ ...cfg, epochs: 50 }));
    const base = 'folo train --data D:/x --weights D:/w.folo --name shapes-n';
    for (const [next, want] of [['shapes-n', base], ['custom-run', 'folo train --data D:/x --weights D:/w.folo --name custom-run'], ['my run', "folo train --data D:/x --weights D:/w.folo --name 'my run'"], ['-dash', 'folo train --data D:/x --weights D:/w.folo --name=-dash'], ['', 'folo train --data D:/x --weights D:/w.folo']] as const) {
      expect(withServerCliName(base, 'shapes-n', next)).toBe(want);
    }

    const baseParts = ['folo train', '--data D:/shapes', '--batch 16'], first = withAutoBatch(baseParts, baseParts.join(' '));
    expect([first.line, first.parts.at(-1), withAutoBatch(first.parts, first.line)]).toEqual(['folo train --data D:/shapes --batch 16 --set auto_batch=true', '--set auto_batch=true', first]);
    const trickyLine = "folo train --data 'D:/datasets --set auto_batch=true backup' --batch 16", trickyParts = splitCliFlags(trickyLine);
    expect(trickyParts).toEqual(['folo train', "--data 'D:/datasets --set auto_batch=true backup'", '--batch 16']);
    const withOverride = withAutoBatch(trickyParts, trickyLine);
    expect([withOverride.line, withOverride.parts.at(-1)]).toEqual([`${trickyLine} --set auto_batch=true`, '--set auto_batch=true']);
  });
});

describe('runnew estimation, schedule math, validation, queue wording, and weight hints', () => {
  it('computes oomScale, warmup, shortRun, closeMosaic, defaultImgsz, and reference estimates', () => {
    const k = oomScale(8 * GiB, 16 * GiB);
    expect(k).toBeCloseTo(2.1); expect(8 * GiB * k).toBeGreaterThan(16 * GiB);
    expect([oomScale(27 * GiB, 16 * GiB), oomScale(0, 16 * GiB)]).toEqual([1, 1]);

    for (const [we, ep, spe, want] of [[3, 30, 13, 39], [0, 30, 13, 0], [3, 1, 13, 0], [3, 10, 13, 39], [3, 12, 3, 9], [0.5, 37, 9, 5], [0.5, 334, 1, 1], [3, 4, 3, 9], [3, 3, 5, 10]] as const) expect(warmupIters(we, ep, spe)).toBe(want);
    expect(warmup(800, 10, 16)).toEqual({ stepsPerEpoch: 13, accumulate: 4, steps: 130, warmup: 39 });
    expect([warmup(1000, 100, 64).stepsPerEpoch, warmup(1000, 100, 128).stepsPerEpoch, warmup(64, 1, 16).warmup, warmup(100_000, 100, 16).warmup]).toEqual([16, 8, 0, Math.round(3 * Math.ceil(6250 / 4))]);
    expect(warmup(64, 5, 16)).toEqual({ stepsPerEpoch: 1, accumulate: 4, steps: 5, warmup: 3 });

    expect([shortRun(1920, 100, 16, true), shortRun(800, 10, 16, false), shortRun(800, 16, 16, true), shortRun(1920, 6, 16, false), shortRun(64, 20, 16, false), shortRun(0, 10, 16, true), shortRun(1920, Number.NaN, 16, true)]).toEqual(Array(7).fill(null));
    expect(shortRun(800, 10, 16, true)).toEqual({ stepsPerEpoch: 13, accumulate: 4, steps: 130, warmup: 39, scratch: true, warmupHeavy: false, epochs: 16 });
    expect(shortRun(1920, 5, 16, false)).toEqual({ stepsPerEpoch: 30, accumulate: 4, steps: 150, warmup: 90, scratch: false, warmupHeavy: true, epochs: 6 });
    for (const [args, want] of [
      [[64, 4, 16, false], { warmup: 3, steps: 4, warmupHeavy: true, epochs: 6 }],
      [[1920, 5, 16, true], { scratch: true, warmupHeavy: true, epochs: 7 }],
      [[800, 5, 32, true], { stepsPerEpoch: 13, accumulate: 2, steps: 65, warmup: 39, epochs: 16 }],
      [[3200, 3, 64, true], { stepsPerEpoch: 50, scratch: true, epochs: 4 }],
      [[3200, 4, 64, true], { scratch: false, warmupHeavy: true, epochs: 6 }],
    ] as [[number, number, number, boolean], Record<string, unknown>][]) expect(shortRun(...args)).toMatchObject(want);

    expect([20, 30, 12, 8, 1].map((e) => closeMosaicEpochs(10, e))).toEqual([10, 10, 6, 4, 0]);
    expect([closeMosaicEpochs(3, 100), ...[1, 2, 5, 20, 100].map(autoCloseMosaic)]).toEqual([3, 0, 1, 2, 10, 10]);
    for (const [sizes, want] of [[[[320, 320], [320, 320]], 320], [[[300, 200]], 320], [[[1024, 768]], 640], [[[320, 320], [480, 480]], 640], [[], 640], [null, 640]] as [readonly (readonly [number, number])[] | null, number][]) expect(defaultImgsz(sizes)).toBe(want);

    const [f32, amp] = [estimate('folo-s', 1000, 10, 16, 640, false), estimate('folo-s', 1000, 10, 16, 640, false, true)];
    expect(amp.imgsPerS / f32.imgsPerS).toBeCloseTo(AMP_SPEEDUP['folo-s']!);
    expect(amp.vramBytes).toBeLessThan(f32.vramBytes);
    expect(estimate('folo-m', 1000, 10, 16, 640, false, true).imgsPerS / estimate('folo-m', 1000, 10, 16, 640, false).imgsPerS).toBeCloseTo(AMP_SPEEDUP['folo-s']!);
    expect(estimate('folo-n', 1000, 10, 16, 640, true, true)).toEqual(estimate('folo-n', 1000, 10, 16, 640, true));
    const n = estimate('folo-n', 1000, 10, 16, 640, false);
    expect(n.imgsPerS).toBeCloseTo(208); expect(n.vramBytes / 2 ** 20).toBeCloseTo(3474, -1);
    const [all, closed] = [estimate('folo-n', 2000, 10, 16, 640, false, false, { valImages: 200 }), estimate('folo-n', 2000, 10, 16, 640, false, false, { valImages: 200, closeEpochs: 5 })];
    expect(all.totalSeconds).toBeCloseTo(6 + 10 * (2000 / 208 + 200 / 275));
    expect(closed.totalSeconds).toBeLessThan(all.totalSeconds);
    expect(estimate('folo-n', 2000, 10, 16, 640, false, false, { valImages: 0 }).totalSeconds).toBeCloseTo(6 + 10 * (2000 / 208 + 2000 / 275));
    const [here, other] = [estimate('folo-s', 1000, 10, 16, 640, false, false, { sameMachine: true }), estimate('folo-s', 1000, 10, 16, 640, false)];
    expect([here.lowSeconds / here.totalSeconds, here.highSeconds / here.totalSeconds]).toEqual([0.7, 1.6].map((x) => expect.closeTo(x)));
    expect([other.lowSeconds / other.totalSeconds, other.highSeconds / other.totalSeconds]).toEqual([0.4, 3].map((x) => expect.closeTo(x)));
    expect(estimate('folo-s', 1000, 10, 16, 480, false).imgsPerS / f32.imgsPerS).toBeCloseTo((640 / 480) ** (2 * 0.55));
  });

  it('sanitizes run names, canonicalizes devices, detects val-split/errors, and builds reviewRows, queue lines, and start hints', () => {
    for (const [raw, want] of [['my first run', 'my-first-run'], ['  café: v2!  ', 'café-v2'], ['shapes_1k.v2-n', 'shapes_1k.v2-n'], ['!!!', ''], ['ünïcødé-名前', 'ünïcødé-名前'], ['名前', '名前'], ['Москва 2', 'Москва-2'], ['cafe\u0301 🐟 run', 'cafe\u0301-run']] as const) expect(runName(raw)).toBe(want);
    const [wide, long, taken] = ['𠀀'.repeat(64), 'd'.repeat(70), new Set(['shapes-n'])];
    expect([nameHint('名前', new Set(), true), nameLength('𠀀𠀀'), clipName('a𠀀b', 2)]).toEqual([null, 2, 'a𠀀']);
    expect([uniqueName(wide, new Set()), uniqueName(wide, new Set([wide])), uniqueName('shapes-n', new Set()), uniqueName('shapes-n', new Set(['shapes-n', 'shapes-n-2'])), uniqueName(long, new Set()), uniqueName(long, new Set(['d'.repeat(64)]))]).toEqual([wide, `${'𠀀'.repeat(62)}-2`, 'shapes-n', 'shapes-n-3', 'd'.repeat(64), `${'d'.repeat(62)}-2`]);
    expect([nameHint('shapes-n', taken, true), nameHint('shapes-n', taken, false), nameHint('my run', taken, true), nameHint('my-run', taken, true)]).toEqual(['A run called shapes-n already exists. Pick another name to tell them apart.', null, 'Saved as my-run: letters, digits, dot, dash and underscore.', null]);

    expect(['gpu:00', 'GPU:0', ' cuda:0 ', 'gpu', 'CUDA', 'gpu:+0'].map(canonicalDevice)).toEqual(Array(6).fill('gpu:0'));
    for (const [raw, want] of [['cuda:12', 'gpu:12'], [' CPU ', 'cpu'], ['', 'auto'], ['Auto', 'auto'], ['gpu:x', 'gpu:x']] as const) expect(canonicalDevice(raw)).toBe(want);
    const sys = { gpus: [{ ordinal: 0, name: 'GPU', backend: 'vulkan', memory_bytes: 0, util: null }] } as unknown as SystemInfo;
    expect([missingDevice('gpu:00', sys), missingDevice('GPU:0', sys), missingDevice('gpu:1', sys), missingDevice('gpu:1', undefined)]).toEqual([null, null, { device: 'gpu:1', gone: true, detail: '' }, null]);

    expect(noValNote({ splits: { train: 192, val: 0, test: 0 } })).toMatch(/^No validation images: each epoch is scored on the training images/);
    expect([noValNote({ splits: { train: 192, val: 48, test: 0 } }), noValNote({ splits: { train: 0, val: 0, test: 0 } }), noValNote(undefined)]).toEqual([null, null, null]);

    const one = { ...cleanErrors(), epochs: 'A whole number from 1 to 10,000.' }, three = { ...one, name: 'Give the run a name.', seed: 'A whole number from 0 up.' };
    expect([errorCount(cleanErrors()), firstError(cleanErrors()), errorCount(one), errorCount(three), firstError(one), firstError(three)]).toEqual([0, null, 1, 3, { text: 'Epochs: A whole number from 1 to 10,000.', key: 'epochs', more: 0 }, { text: 'Run name: Give the run a name.', key: 'name', more: 2 }]);
    hostEl().innerHTML = '<input type="radio" name="dataset" disabled /><input type="radio" name="dataset" id="ds-first" />';
    expect(jumpTarget('data')?.id).toBe('ds-first');

    const errs: FormErrors = { ...cleanErrors(), amp: 'Not available on this server now.', hours: 'Pick a stop-after limit.', lr0: 'Greater than 0 and below 10.', seed: 'A whole number from 0 up.', close: 'A whole number up to the epoch count.' };
    const fakeCloud = { provider: 'RunPod', provisions: true, preemptRetries: signal<number | null>(0), offer: computed(() => ({ gpu: 'RTX 4090' })) } as unknown as CloudPick;
    const byKey = new Map(reviewRows({ dataset: undefined, errors: errs, arch: 'folo-s', epochs: 50, batchN: 16, imgszN: 640, onCloud: true, cloudPick: fakeCloud, deviceLabel: 'Auto', deviceMsg: null, caps: undefined, ampOn: true, weights: 'none', picked: undefined, optimizer: 'auto', e2e: false, spotResumeOn: true }).map((r) => [r.key, r]));
    expect([byKey.get('runon')?.warn, byKey.get('amp')?.warn, byKey.get('hours'), byKey.get('preempt'), byKey.get('lr0'), byKey.get('seed'), byKey.get('close')]).toEqual([
      false, true, { key: 'hours', label: 'Stop after', value: 'Invalid', warn: true }, { key: 'preempt', label: 'Spot auto-resume', value: 'Off', warn: false },
      { key: 'lr0', label: 'Learning rate', value: 'Invalid', warn: true }, { key: 'seed', label: 'Seed', value: 'Invalid', warn: true }, { key: 'close', label: 'Close mosaic', value: 'Invalid', warn: true },
    ]);

    const mkRun = (name: string, status: Run['status'], queue_position: number | null = null, extra: Partial<Run> = {}) => ({ id: `run_${name}`, name, status, queue_position, eta_s: null, config: {}, ...extra }) as Run;
    expect([aheadOf([mkRun('done', 'completed'), mkRun('old', 'failed')], false), aheadOf([mkRun('q-one', 'running')], true), aheadOf([mkRun('far', 'running', null, { cloud: {} as Run['cloud'] })], false)]).toEqual([null, null, null]);
    const qOne = aheadOf([mkRun('q-one', 'running', null, { eta_s: 30, epoch: 2, epochs: 5, step: 60, steps_per_epoch: 50 })], false)!;
    const qFirst = aheadOf([mkRun('q-one', 'running', null, { eta_s: 23, epoch: 1, epochs: 5, step: 3, steps_per_epoch: 50 })], false)!;
    const qThree = aheadOf([mkRun('q-one', 'running'), mkRun('q-two', 'queued', 1), mkRun('q-three', 'queued', 2)], false)!;
    expect([qOne.position, aheadLine(qOne), aheadLine(qFirst), qThree.position, aheadLine(qThree), aheadLine(aheadOf([mkRun('q-one', 'queued')], false)!)]).toEqual([
      1, 'q-one is training: this run waits in the queue and starts when it ends (it ends in about 30s).',
      'q-one is training: this run waits in the queue and starts when it ends.',
      3, 'q-one is training and 2 runs wait: this run will be 3rd in the queue.',
      'q-one is starting: this run waits in the queue and starts when it ends.',
    ]);
    const busy = aheadOf([mkRun('q-one', 'running')], false);
    expect([startedToast(mkRun('q-two', 'queued', 1), busy), startedToast(mkRun('q-two', 'queued', 1), null), startedToast(mkRun('q-two', 'queued', null), busy), startedToast(mkRun('q-three', 'queued', 2), null)]).toEqual([
      { title: 'Queued q-two', place: '1st in queue' }, { title: 'Started q-two', place: null }, { title: 'Started q-two', place: null }, { title: 'Queued q-three', place: '2nd in queue' },
    ]);

    const mkM = (m: Partial<Model>) => makeModel({ id: 'm', name: 'm', arch: 'folo-n', classes: [], source: 'run', ...m });
    const coco = mkM({ id: 'folo-n', source: 'published', about: 'folo-n from scratch on COCO train2017', classes: Array.from({ length: 80 }, (_, i) => `c${i}`) });
    const none = () => ({ split: null, dataset: null }) as never, bccd = { name: 'bccd', classes: ['RBC', 'WBC', 'Platelets'] };
    expect(startHintOf(coco, none, 'folo-n', 1, [], bccd)).toBe("Pretrained on COCO (80 classes) · good for fine-tuning. Its classes are not bccd's: the class outputs start fresh, other weights are kept where their shapes match.");
    expect(startHintOf(mkM({ classes: ['RBC', 'WBC', 'Platelets'] }), none, 'folo-n', 1, [], bccd)).not.toContain('start fresh');
    expect(startHintOf(mkM({ classes: ['WBC', 'RBC', 'Platelets'] }), none, 'folo-n', 1, [], bccd)).toContain("Its classes are not bccd's");
    expect(startHintOf(mkM({}), none, 'folo-n', 1, [], bccd)).toBe('Fine-tuning from a trained model converges much faster.');
  });
});

describe('FOLO v2 helpers, MockApi, and HttpApi arch hydration contracts', () => {
  it('handles folo2 family helpers, OOM step-down, estimation, CLI, drafts, and cloud guard', () => {
    for (const a of V2_ARCHES) {
      const e = estimate(a, 1000, 10, 16, 640, false, false);
      expect([isArch(a), isFolo2Arch(a), archFamily(a), archNameSuffix(a), e.imgsPerS > 0, e.totalSeconds > 0, e.vramBytes > 0]).toEqual([true, true, 'folo2', a, true, true, true]);
    }
    expect([archNameSuffix('folo-s'), archWithFamily('folo-s', 'folo2'), archWithFamily('folo2-l', 'folo'), smallerArchInFamily('folo2-m'), smallerArchInFamily('folo2-n'), archesForFamily('folo2').length]).toEqual(['s', 'folo2-s', 'folo-l', 'folo2-s', undefined, 5]);
    expect([oomFixes({ arch: 'folo2-n', batch: 4, imgsz: 320, device: 'gpu:0' }).some((f) => f.kind === 'arch'), oomFixes({ arch: 'folo2-m', batch: 16, imgsz: 640, device: 'gpu:0' }).find((f) => f.kind === 'arch')?.query.arch]).toEqual([false, 'folo2-s']);
    expect([trainCommand(makeCfg({ name: 'shapes-folo2-s', arch: 'folo2-s', epochs: 20 }), 'D:/data/shapes').line.includes('--model folo2-s'), parseInitialQuery(new URLSearchParams('arch=folo2-m&dataset=ds_shapes'), null, null).arch, isDraft(makeDraft({ server: '', datasetId: 'ds_shapes', arch: 'folo2-l', epochs: 50, name: 'shapes-folo2-l' }))]).toEqual([true, 'folo2-m', true]);
    expect(formErrors({ name: 'shapes-folo2-s', epochs: 50, lr0: 0.01, seed: '0', augment: DEFAULT_AUGMENT, dataset: { id: 'ds_shapes', name: 'shapes', splits: { train: 100, val: 20, test: 0 }, classes: ['circle'] } as never, gone: null, weights: 'none', picked: undefined, arch: 'folo2-s', deviceErr: null, onCloud: true, device: 'auto', ampErr: null, ampOn: false, cloudOn: true, cloudErrors: { runon: null, offer: null, swarm: null, hours: null, preempt: null } }).runon).toContain('FOLO v2 trains locally only');
    expect([archFromCli({ argv: ['folo', 'train', '--model', 'folo2-m'] }), archFromCli({ argv: ['folo', 'train', '--model=folo2-l'] }), archFromCli({ argv: ['folo', 'train', '--model', 'folo-s'] })]).toEqual(['folo2-m', 'folo2-l', 'folo-s']);
  });

  it('MockApi advertises folo2_arch, handles local folo2 runs, and refuses cloud folo2 runs', async () => {
    const api = new MockApi('normal', 0), cfg = makeCfg({ name: 'shapes-folo2-n', arch: 'folo2-n', epochs: 10 });
    expect((await api.system()).features).toContain(FOLO2_FEATURE);
    expect((await api.estimateRun(cfg)).cli).toContain('--model folo2-n');
    const run = await api.createRun(cfg);
    expect([run.config.arch, (await api.runCli(run.id)).cli.includes('--model folo2-n')]).toEqual(['folo2-n', true]);
    const conns = await api.cloudConnections(), offers = await api.cloudOffers(conns[0]!.id);
    await expect(api.createRun({ ...cfg, compute: { connection_id: conns[0]!.id, offer_id: offers.offers[0]!.id, max_hours: 1 } })).rejects.toMatchObject({ status: 400, code: 'invalid_config' });
  });

  it('HttpApi promotes x-folo-arch, preserves CLI-derived folo2-*, hydrates cold loads once, handles aborts/501s/deadlines', async () => {
    stubFetchCalls(() => jsonRes(makeModel({ id: 'm_v2', name: 'shapes-folo2-s-best' }), 200, { 'x-folo-arch': 'folo2-s' }));
    expect((await new HttpApi(SERVER).model('m_v2')).arch).toBe('folo2-s');
    resetSubcase();

    const wireRun = makeRun({ id: 'run_v2', name: 'shapes-folo2-m', status: 'running' }, { arch: 'folo-m', epochs: 20 });
    const wireModel = makeModel({ id: 'm_v2_run', name: 'shapes-folo2-m-best', arch: 'folo-m', run_id: 'run_v2' });
    stubFetchCalls((url) => url.endsWith('/api/runs/run_v2/cli') ? jsonRes({ argv: ['folo', 'train', '--model', 'folo2-m'], cli: 'folo train --model folo2-m' }) : url.endsWith('/api/runs') ? jsonRes({ runs: [wireRun] }) : url.endsWith('/api/models') ? jsonRes({ models: [wireModel] }) : jsonRes(wireRun));
    const api1 = new HttpApi(SERVER);
    await api1.runCli('run_v2');
    expect([(await api1.run('run_v2')).config.arch, (await api1.runs())[0]!.config.arch, (await api1.models())[0]!.arch]).toEqual(['folo2-m', 'folo2-m', 'folo2-m']);
    resetSubcase();

    const coldRun = makeRun({ id: 'run_cold', name: 'shapes-folo2-n', model_id: 'm_cold' }, { arch: 'folo-n', epochs: 1, batch: 4, imgsz: 128, device: 'cpu' });
    const coldModel = makeModel({ id: 'm_cold', name: 'shapes-folo2-n-best', arch: 'folo-n', imgsz: 128, run_id: 'run_cold' });
    const calls = stubFetchCalls((url) => url.endsWith('/api/system') ? jsonRes({ features: [] }) : url.endsWith('/api/runs') ? jsonRes({ runs: [coldRun] }) : url.endsWith('/api/models') ? jsonRes({ models: [coldModel] }) : url.endsWith('/api/models/m_cold') ? jsonRes(coldModel, 200, { 'x-folo-arch': 'folo2-n' }) : jsonRes({ argv: ['folo', 'train', '--model', 'folo2-n'], cli: 'folo train --model folo2-n' }));
    const api2 = new HttpApi('http://127.0.0.1:7895');
    expect([(await api2.runs())[0]!.config.arch, (await api2.models())[0]!.arch]).toEqual(['folo2-n', 'folo2-n']);
    const probes = (requests: typeof calls) => requests.map(({ url }) => url).filter((u) => u.includes('/models/m_cold') || u.includes('/cli'));
    expect(probes(calls)).toHaveLength(1);
    await api2.runs(); await api2.models();
    expect(probes(calls)).toHaveLength(1);

    const oldCalls = stubFetchCalls((url) => url.endsWith('/api/health') ? healthy({ features: [] }) : url.endsWith('/api/runs') ? jsonRes({ runs: [coldRun] }) : jsonRes({ models: [coldModel] }));
    const oldApi = new HttpApi('http://127.0.0.1:7895');
    await oldApi.health();
    expect([(await oldApi.runs())[0]!.config.arch, (await oldApi.models())[0]!.arch, probes(oldCalls)]).toEqual(['folo-n', 'folo-n', []]);
    resetSubcase();

    const cliModel = makeModel({ id: 'm_cli', name: 'shapes-folo2-s-best', arch: 'folo-s', run_id: 'run_cli' }), cliRun = makeRun({ id: 'run_cli', name: 'shapes-folo2-s' }, { arch: 'folo-s', epochs: 1, batch: 4, device: 'cpu' }), cliGate = deferred<void>();
    stubFetchCalls(async (url) => {
      if (url.endsWith('/api/models')) return jsonRes({ models: [cliModel] });
      if (url.endsWith('/api/models/m_cli')) return jsonRes(cliModel);
      if (url.endsWith('/api/runs/run_cli/cli')) { await cliGate.promise; return jsonRes({ argv: ['folo', 'train', '--model', 'folo2-s'], cli: 'folo train --model folo2-s' }); }
      return jsonRes(cliRun);
    });
    const api3 = new HttpApi('http://127.0.0.1:7895'), ctrlA = new AbortController(), [pA, pB] = [api3.models(ctrlA.signal), api3.models()];
    await new Promise((r) => setTimeout(r, 5));
    ctrlA.abort();
    await expect(pA).rejects.toMatchObject({ name: 'AbortError' });
    cliGate.resolve();
    expect((await pB)[0]!.arch).toBe('folo2-s');

    const probeUrls = stubFetchCalls((url) => (url.endsWith('/api/runs') ? jsonRes({ runs: [cliRun] }) : jsonRes({ error: { code: 'not_implemented', message: 'no cli' } }, 501)));
    const api501 = new HttpApi('http://127.0.0.1:7895');
    await api501.runs(); await api501.runs();
    expect(probeUrls.filter(({ url }) => url.endsWith('/cli'))).toHaveLength(1);

    vi.useFakeTimers();
    stubFetchCalls((url) => (url.endsWith('/api/runs') ? jsonRes({ runs: [cliRun] }) : new Promise<Response>(() => {})));
    const runsP = new HttpApi('http://127.0.0.1:7895').runs();
    await vi.advanceTimersByTimeAsync(ARCH_HYDRATE_DEADLINE_MS + 20);
    expect((await runsP)[0]!.id).toBe('run_cli');
  });
});
