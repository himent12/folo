// Reactive state, prefill, validation, server/local estimation, OOM fit-fix, draft persistence, and submission for New run.
import { computed, deep, effect, onCleanup, onDocument, signal, tick, untrack } from 'fw';
import { followedDatasets, listedName } from '$lib/api/datasetReads';
import { ApiError, hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { Arch, Augment, DatasetImage, Device, Model, Optimizer, TrainConfig } from '$lib/api/types';
import { archFromCli, archNameSuffix, archScale, archWithFamily, isFolo2Arch, supportsFolo2 } from '$lib/arch';
import { hasCloud, hasCloudSpotResume, validPreemptRetries } from '$lib/cloud';
import { sentence } from '$lib/format';
import { isTyping } from '$lib/keys';
import { fitFix, isOom, oomCalibration, vramForecaster, type OomFix } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { REF_CPU, REF_GPU } from '$lib/reference';
import { router } from '$lib/router';
import { modelChoices, scoreMeta } from '$lib/scoreSummary';
import { parseSeed } from '$lib/seed';
import { watched } from '$lib/shell/runList';
import { hasFeature } from '$lib/throughput';
import { cliServerUrl, serverCommand } from '$lib/trainCli';
import { errorDetail, toast } from '$lib/ui/toast';
import { queueToastKey } from '../run/queueActions';
import { cliOf } from './CliCommand';
import { CloudPick } from './cloudPick';
import { DEFAULT_AUGMENT, initialDraftState, parseInitialQuery, parseQueryInt, useDraftPersistence } from './draft';
import { arches, autoCloseMosaic, closeMosaicEpochs, defaultImgsz, estimate, estimateKey, serverEstimate, shortRun, warmup, withServerCliName } from './estimate';
import { aheadOf, cloudCostOf, closeMosaicShown, isPublished, otherSizeChoices, reviewRows, scoreContextOf, shownEstimate, startedToast, startHintOf } from './summary';
import { ampBlockOf, canonicalDevice, clipName, copiedSeed, deviceLabelOf, deviceMessage, errorCount, firstError, formErrors, isInt, landOn, MAX_RUN_NAME, missingDevice, runName, uniqueName, type DeviceError, type Jump } from './validation';

/** Shortcut that starts the run, shown on Start button tooltips. */
export const START_KEYS = 'Mod+Enter';
const FROM_TOAST = 'runnew-from';
const WEIGHTS_TOAST = 'runnew-weights';

function bindStartKeys(form: () => HTMLFormElement | undefined, onCancel: () => void) {
  onDocument('keydown', (e) => {
    const f = form();
    if (!f || e.isComposing || e.defaultPrevented) return;
    const el = e.target as HTMLElement | null;
    if (e.key === 'Escape') {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || isTyping(e)) return;
      let hasPopover = false;
      try {
        hasPopover = !!document.querySelector('[popover]:popover-open');
      } catch {
        // Older engines without :popover-open.
      }
      if (hasPopover || document.querySelector('dialog[open], [aria-expanded="true"][aria-haspopup], #folo-tooltip[data-show], .info-pop.open')) return;
      if (el?.closest?.('[role="dialog"], [role="listbox"], [role="menu"]')) return;
      e.preventDefault();
      return onCancel();
    }
    if (e.key !== 'Enter') return;
    if (e.ctrlKey || e.metaKey) {
      const dialog = el?.closest?.('dialog[open]');
      if (dialog && !f.contains(dialog)) return;
      e.preventDefault();
      f.requestSubmit();
    } else if (el?.tagName === 'INPUT' && f.contains(el)) {
      e.preventDefault();
    }
  });
}

async function trainSizesOf(id: string, s: AbortSignal) {
  if (!id) return null;
  const sizes: (readonly [number, number])[] = [];
  let total = Infinity;
  for (let page = 0; page < 8 && sizes.length < Math.min(total, 2000); page++) {
    const r = await hub.api.datasetImages(id, { split: 'train', offset: sizes.length, limit: 1000 }, s);
    total = r.total;
    if (total > 2000 || !r.images.length) break;
    sizes.push(...r.images.map((i) => [i.width, i.height] as const));
  }
  return { id, sizes: sizes.length === total ? sizes : null };
}

/** Creates the reactive state, resources, effects, and handlers for the New run form. */
export function runNewState() {
  const q = untrack(() => router.route.query);
  const query = q.toString();
  const fromId = q.get('from');
  const { own, draft } = initialDraftState(query, hub.server, fromId);
  const init = parseInitialQuery(q, own, draft);

  const datasetId = signal(init.datasetId);
  const startEl = signal<HTMLElement>();
  const formEl = signal<HTMLFormElement>();
  bindStartKeys(() => formEl.get(), () => router.go('/runs'));

  const startVisible = signal(false);
  effect(() => {
    const el = startEl.get();
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(([e]) => startVisible.set(!!e?.isIntersecting));
    io.observe(el);
    return () => io.disconnect();
  });

  const arch = signal<Arch>(init.arch);
  const epochs = signal<number>(draft ? (draft.epochs as number) : 100);
  const batch = signal(draft?.batch ?? '16');
  const imgsz = signal(init.imgsz);
  const imgszChosen = signal(init.imgszChosen);
  const device = signal(canonicalDevice(draft?.device ?? 'auto'));
  const optimizer = signal<Optimizer>(draft?.optimizer ?? 'auto');
  const amp = signal(draft?.amp ?? false);
  const e2e = signal(draft?.e2e ?? false);
  const lr0 = signal<number>(draft ? (draft.lr0 as number) : 0.01);
  const seed = signal(draft?.seed ?? '0');
  const seedCopy = copiedSeed(seed, draft?.seedOver ?? false);
  const weights = signal(init.weights);
  const name = signal(draft?.name ?? '');
  const nameEdited = signal(draft?.nameEdited ?? false);
  const augment = signal<Augment>(deep(structuredClone({ ...DEFAULT_AUGMENT, ...draft?.augment })));
  const closeEdited = signal(draft?.closeEdited ?? false);
  const submitting = signal(false);
  const shortWhy = signal(false);
  const advancedOpen = signal(draft?.advancedOpen ?? false);
  const augOpen = signal(draft?.augOpen ?? false);
  const sumOpen = signal(false);
  const stepsOpen = signal(false);

  effect(() => {
    const e = epochs.get();
    if (closeEdited.get() || !Number.isFinite(e) || e < 1) return;
    const want = autoCloseMosaic(e);
    if (untrack(() => augment.get().close_mosaic) !== want) augment.get().close_mosaic = want;
  });

  const datasets = followedDatasets();
  const system = new Resource((s) => hub.api.system(s));
  const folo2Supported = computed(() => supportsFolo2(system.data));
  effect(() => {
    if (system.data && !folo2Supported.get() && isFolo2Arch(arch.get())) arch.set(archWithFamily(arch.get(), 'folo'));
  });

  const cloudPick = new CloudPick(() => system.data);
  if (draft) cloudPick.restore(draft.cloud);
  const cloudOn = computed(() => hasCloud(system.data));
  const spotResumeOn = computed(() => hasCloudSpotResume(system.data));
  const onCloud = computed(() => cloudOn.get() && cloudPick.cloud);
  const models = new Resource((s) => hub.api.models(s));
  const runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });
  const ahead = computed(() => aheadOf(watched.runs ?? runs.data, onCloud.get()));
  const startLabel = computed(() => (ahead.get() ? 'Queue run' : 'Start training'));
  const taken = computed(() => new Set((runs.data ?? []).map((r) => r.name)));
  const tp = new Resource((s) => (hasFeature(system.data, 'throughput') ? hub.api.throughput(s).catch(() => null) : Promise.resolve(null)));

  const resolvedModelArchs = signal<Record<string, Arch>>({});
  const resolvingModelId = signal<string | null>(null);
  const checkedModelsTick = signal(0);
  const resolvingWeights = computed(() => resolvingModelId.get() !== null && weights.get() === resolvingModelId.get());
  const startable = computed(() => {
    const overrides = resolvedModelArchs.get();
    return (models.data ?? []).filter((m) => m.fused !== true).map((m) => (overrides[m.id] && overrides[m.id] !== m.arch ? { ...m, arch: overrides[m.id]! } : m));
  });

  // ---------- ?from= and ?weights= prefill ----------
  const source = new Resource(async (s) => {
    if (!fromId) return null;
    const [run, cli] = await Promise.all([hub.api.run(fromId, s), hub.api.runCli(fromId, s).catch(() => null)]);
    const cliArch = archFromCli(cli);
    return cliArch && isFolo2Arch(cliArch) && cliArch !== run.config.arch ? { ...run, config: { ...run.config, arch: cliArch } } : run;
  });
  const prefilled = signal(!fromId || !!own);
  const pendingWeights = signal<string | null>(init.queryWeights);

  effect(() => {
    const r = source.data;
    if (!r || (!runs.data && !runs.error) || untrack(() => prefilled.get())) return;
    const c = r.config;
    datasetId.set(c.dataset_id);
    arch.set(arches.find((a) => a.arch === q.get('arch'))?.arch ?? c.arch);
    epochs.set(Number(parseQueryInt(q, 'epochs', 1, 10000) ?? c.epochs));
    batch.set(parseQueryInt(q, 'batch', 1, 1024) ?? String(c.batch));
    imgsz.set(parseQueryInt(q, 'imgsz', 64, 4096, 32) ?? String(c.imgsz));
    imgszChosen.set(true);
    device.set(q.get('device') === 'cpu' ? 'cpu' : canonicalDevice(c.device));
    optimizer.set(c.optimizer);
    amp.set(c.amp ?? false);
    e2e.set(c.head === 'o2o');
    lr0.set(c.lr0);
    seedCopy.copy(c.seed);
    weights.set(init.queryWeights || q.get('weights')?.trim() === 'none' ? 'none' : (c.weights ?? 'none'));
    cloudPick.prefill(c.compute, r.cloud?.offer.gpu ?? 'GPU', r.cloud_preemption?.max_retries);
    augment.set(deep(structuredClone(c.augment)));
    closeEdited.set(true);
    name.set(uniqueName(`${runName(c.name)}-retry`, taken.get()));
    nameEdited.set(true);
    prefilled.set(true);
  });

  effect(() => {
    if (!source.error || untrack(() => prefilled.get())) return;
    const e = source.error;
    untrack(() =>
      e instanceof ApiError && e.code === 'run_not_found'
        ? toast.show({ tone: 'error', title: 'Run to copy not found', detail: 'It was deleted or the link is wrong. The form starts from the defaults.', key: FROM_TOAST })
        : toast.error(e, 'Could not load the run to copy', { key: FROM_TOAST }),
    );
    prefilled.set(true);
  });

  effect(() => {
    const id = pendingWeights.get();
    if (!id || !prefilled.get()) return;
    const all = models.data;
    if (models.error && !all) {
      untrack(() =>
        toast.show({
          tone: 'error',
          title: 'Could not load linked weights',
          detail: `${errorDetail(models.error)} Retry to load the linked checkpoint.`,
          timeout: 0,
          action: { label: 'Retry', run: () => void models.refresh() },
          key: WEIGHTS_TOAST,
        }),
      );
      return;
    }
    if (!all) return;
    const match = startable.get().find((m) => m.id === id);
    if (match) {
      untrack(() => toast.clear(WEIGHTS_TOAST));
      if (untrack(() => arch.get()) !== match.arch) arch.set(match.arch);
      weights.set(match.id);
    } else {
      const raw = all.find((m) => m.id === id);
      weights.set('none');
      untrack(() =>
        toast.show(
          raw?.fused === true
            ? { tone: 'info', title: 'Cannot fine-tune from fused weights', detail: `${raw.name} is an exported inference model. Starting from scratch instead.`, key: WEIGHTS_TOAST }
            : { tone: 'info', title: 'Linked weights not found', detail: 'That model was deleted or the link is wrong. Starting from scratch instead.', key: WEIGHTS_TOAST },
        ),
      );
    }
    pendingWeights.set(null);
  });

  let mounted = true;
  onCleanup(() => {
    mounted = false;
    toast.clear(FROM_TOAST);
    toast.clear(WEIGHTS_TOAST);
  });

  effect(() => {
    if (datasets.data?.length && !untrack(() => datasetId.get())) datasetId.set(datasets.data[0]!.id);
  });

  const gone = computed(() => {
    const id = datasetId.get();
    if (!id || !datasets.data || datasets.data.some((d) => d.id === id)) return null;
    const prev = listedName(id) ?? runs.data?.find((r) => r.config.dataset_id === id)?.dataset?.name;
    return `${prev ?? 'The dataset asked for'} was removed: pick a dataset.`;
  });

  const draftStore = useDraftPersistence({
    ready: () => prefilled.get() && !pendingWeights.get(),
    build: () => ({
      server: hub.server, query, datasetId: datasetId.get(), arch: arch.get(), epochs: epochs.get(),
      batch: batch.get(), imgsz: imgsz.get(), imgszChosen: imgszChosen.get(), device: device.get(),
      optimizer: optimizer.get(), amp: amp.get(), e2e: e2e.get(), lr0: lr0.get(), seed: seed.get(),
      seedOver: seedCopy.over(), weights: weights.get(), name: name.get(), nameEdited: nameEdited.get(),
      augment: { ...augment.get(), hsv: [...augment.get().hsv] as Augment['hsv'] },
      closeEdited: closeEdited.get(), advancedOpen: advancedOpen.get(), augOpen: augOpen.get(), cloud: cloudPick.draft,
    }),
  });

  const dataset = computed(() => datasets.data?.find((d) => d.id === datasetId.get()));

  // ---------- weights & canonical folo2 resolution ----------
  const scoreCtx = computed(() => scoreContextOf(runs, datasets));
  const weightOptions = computed(() => startable.get().filter((m) => !isPublished(m) && m.arch === arch.get()));
  const otherOptions = computed(() => startable.get().filter((m) => !isPublished(m) && m.arch !== arch.get()));
  const publishedOptions = computed(() => startable.get().filter(isPublished));
  const weightChoices = computed(() => modelChoices(weightOptions.get(), scoreCtx.get()));
  const otherChoices = computed(() => otherSizeChoices(otherOptions.get(), arch.get(), scoreCtx.get()));
  const picked = computed(() => (weights.get() === 'none' ? undefined : startable.get().find((m) => m.id === weights.get())));
  const startHint = computed(() => startHintOf(picked.get(), scoreCtx.get(), arch.get(), weightOptions.get().length, otherOptions.get(), dataset.get()));
  const pickedPublished = computed(() => (picked.get() && isPublished(picked.get()!) ? picked.get()! : null));
  const pickedAbout = computed(() => {
    const p = pickedPublished.get();
    return p ? [p.about, scoreMeta(p.metrics?.map50_95, scoreCtx.get()(p))].filter(Boolean).join(' · ') : null;
  });

  const checkedModels = new Set<string>();
  const inFlightModels = new Set<string>();
  const pendingPick = signal<{ id: string; startArch: Arch } | null>(null);
  let resolveSeq = 0;

  async function resolveModelArch(m: Model, applyResolvedArch = false) {
    if (hub.api.mock || isFolo2Arch(m.arch) || checkedModels.has(m.id)) return;
    if (applyResolvedArch) {
      pendingPick.set({ id: m.id, startArch: arch.peek() });
      resolvingModelId.set(m.id);
    }
    if (inFlightModels.has(m.id)) return;
    inFlightModels.add(m.id);
    const seq = ++resolveSeq;
    resolvingModelId.set(m.id);
    try {
      const detail = await hub.api.model(m.id).catch(() => null);
      let resolved: Arch = detail && isFolo2Arch(detail.arch) ? detail.arch : m.arch;
      if (!isFolo2Arch(resolved) && m.run_id) {
        const cliArch = archFromCli(await hub.api.runCli(m.run_id).catch(() => null));
        if (cliArch && isFolo2Arch(cliArch)) resolved = cliArch;
      }
      checkedModels.add(m.id);
      if (mounted) {
        if (resolved !== m.arch) resolvedModelArchs.set({ ...resolvedModelArchs.peek(), [m.id]: resolved });
        const pp = pendingPick.peek();
        const stillSamePick = pp?.id === m.id && arch.peek() === pp.startArch;
        if (pp?.id === m.id) pendingPick.set(null);
        const draftMatch = resolved !== m.arch && archScale(arch.peek()) === archScale(resolved);
        if ((stillSamePick || draftMatch) && weights.peek() === m.id && arch.peek() !== resolved) arch.set(resolved);
        checkedModelsTick.set((t) => t + 1);
      }
    } finally {
      inFlightModels.delete(m.id);
      if (mounted && (seq === resolveSeq || resolvingModelId.peek() === m.id)) resolvingModelId.set(null);
    }
  }

  effect(() => {
    const a = arch.get();
    const list = startable.get();
    void checkedModelsTick.get();
    if (!models.data || pendingWeights.get() !== null) return;
    const w = untrack(() => weights.get());
    if (w === 'none') return;
    const m = list.find((x) => x.id === w);
    if (!m) return weights.set('none');
    if (m.arch === a) return;
    const pp = untrack(() => pendingPick.get());
    if (pp?.id === m.id && a !== pp.startArch) {
      pendingPick.set(null);
      return weights.set('none');
    }
    if (!hub.api.mock && !isFolo2Arch(m.arch) && !checkedModels.has(m.id) && ((pp?.id === m.id && inFlightModels.has(m.id)) || (isFolo2Arch(a) && archScale(a) === archScale(m.arch)))) {
      return untrack(() => void resolveModelArch(m));
    }
    weights.set('none');
  });

  effect(() => {
    const p = picked.get();
    if (p && !hub.api.mock && !isFolo2Arch(p.arch) && !checkedModels.has(p.id)) void resolveModelArch(p);
  });

  function pickWeights(id: string) {
    const m = startable.get().find((x) => x.id === id);
    if (!m) return pendingPick.set(null);
    if (!hub.api.mock && !isFolo2Arch(m.arch) && !checkedModels.has(m.id)) return void resolveModelArch(m, true);
    pendingPick.set(null);
    if (m.arch !== arch.get()) arch.set(m.arch);
  }

  const gpu = computed(() => system.data?.gpus[0]);
  effect(() => {
    const suffix = archNameSuffix(arch.get());
    const ds = clipName(runName(dataset.get()?.name ?? ''), Math.max(8, MAX_RUN_NAME - (suffix.length + 3))) || 'run';
    if (!untrack(() => nameEdited.get())) name.set(uniqueName(`${ds}-${suffix}`, taken.get()));
  });

  const readableId = computed(() => (dataset.get() && !dataset.get()!.problem ? dataset.get()!.id : ''));
  const sampleImages = new Resource<DatasetImage[]>(async (s) =>
    readableId.get() ? (await hub.api.datasetImages(readableId.get(), { split: 'train', offset: 0, limit: 12 }, s)).images.filter((i) => i.boxes.length > 0) : [],
  );
  const trainSizes = new Resource((s) => trainSizesOf(readableId.get(), s));
  const datasetImgsz = computed(() => (trainSizes.data?.id === datasetId.get() ? defaultImgsz(trainSizes.data.sizes) : null));
  effect(() => {
    const d = datasetImgsz.get();
    if (!untrack(() => imgszChosen.get())) imgsz.set(String(d ?? 640));
  });

  // ---------- estimates, OOM calibration, validation ----------
  const batchN = computed(() => Math.max(1, Math.round(Number(batch.get()) || 16)));
  const imgszN = computed(() => Number(imgsz.get()) || 640);
  const onCpu = computed(() => !onCloud.get() && (device.get() === 'cpu' || (device.get() === 'auto' && !gpu.get())));
  const caps = computed(() => system.data?.capabilities);
  const ampBlock = computed(() => ampBlockOf(caps.get(), device.get(), onCloud.get(), system.data));
  const ampOn = computed(() => amp.get() && (onCloud.get() || (!!caps.get() && !ampBlock.get())));
  const refMachine = computed(() => !onCloud.get() && (onCpu.get() ? system.data?.cpu.name === REF_CPU : gpu.get()?.name === REF_GPU));

  const est = computed(() =>
    estimate(arch.get(), dataset.get()?.splits.train ?? 0, epochs.get(), batchN.get(), imgszN.get(), onCpu.get(), ampOn.get(), {
      valImages: dataset.get()?.splits.val ?? 0,
      closeEpochs: augment.get().mosaic <= 0 ? epochs.get() : closeMosaicEpochs(augment.get().close_mosaic, epochs.get()),
      sameMachine: refMachine.get(),
    }),
  );
  const sched = computed(() => warmup(dataset.get()?.splits.train ?? 0, Number.isInteger(epochs.get()) && epochs.get() > 0 ? epochs.get() : 1, batchN.get()));
  const estReady = computed(() => !!dataset.get() && (system.data !== undefined || system.error !== undefined) && (!onCloud.get() || !!cloudPick.offer.get()));
  const gpuMem = computed(() => (onCloud.get() ? cloudPick.offer.get()?.vram_bytes || null : gpu.get() && gpu.get()!.memory_bytes > 0 ? gpu.get()!.memory_bytes : null));
  const memShown = computed(() => (onCloud.get() ? !!cloudPick.offer.get() : !onCpu.get() && !!gpu.get()));
  effect(() => {
    if (onCloud.get()) cloudPick.preselect(dataset.get() ? est.get().vramBytes : null);
  });

  const oomRun = computed(() => (source.data?.status === 'failed' && isOom(source.data.error) ? source.data : null));
  const oomChanges = computed(() => {
    const c = oomRun.get()?.config;
    if (!c) return [];
    return [
      c.batch !== batchN.get() && { key: 'batch' as const, was: `batch ${c.batch}`, now: `batch ${batchN.get()}` },
      c.imgsz !== imgszN.get() && { key: 'imgsz' as const, was: `${c.imgsz} px`, now: `${imgszN.get()} px` },
      c.arch !== arch.get() && { key: 'model' as const, was: c.arch, now: arch.get() },
      c.device !== device.get() && { key: 'device' as const, was: c.device, now: device.get() },
    ].filter(Boolean) as { key: 'batch' | 'imgsz' | 'model' | 'device'; was: string; now: string }[];
  });
  const was = (key: string) => oomChanges.get().find((x) => x.key === key)?.was;
  const scale = computed(() => (oomRun.get() ? oomCalibration(oomRun.get()!.config, gpuMem.get()) : 1));

  const ampRefused = signal<{ device: string; message: string } | null>(null);
  const ampEstimated = signal<{ device: string; message: string } | null>(null);
  const ampErr = computed(() => {
    const r = ampRefused.get();
    if (r && r.device === device.get()) return r;
    const e = ampEstimated.get();
    return e && e.device === device.get() && ampOn.get() && !onCloud.get() ? e : null;
  });

  const deviceError = signal<DeviceError | null>(null);
  const deviceErr = computed(() => {
    const e = deviceError.get();
    return e && e.device === device.get() ? e : onCloud.get() ? null : missingDevice(device.get(), system.data);
  });
  const deviceMsg = computed(() => deviceMessage(deviceErr.get(), system));

  const rawErrors = computed(() =>
    seedCopy.errors(
      formErrors({
        name: name.get(), epochs: epochs.get(), lr0: lr0.get(), seed: seed.get(), augment: augment.get(),
        dataset: dataset.get(), gone: gone.get(), weights: weights.get(), picked: picked.get(), arch: arch.get(),
        deviceErr: deviceErr.get(), onCloud: onCloud.get(), device: device.get(), ampErr: ampErr.get(),
        ampOn: ampOn.get(), cloudOn: cloudOn.get(), cloudErrors: cloudPick.errors.get(), spotResumeOn: spotResumeOn.get(),
      }),
    ),
  );
  const errors = computed(() => (resolvingWeights.get() && rawErrors.get().weights ? { ...rawErrors.get(), weights: null } : rawErrors.get()));
  const valid = computed(() => prefilled.get() && !pendingWeights.get() && !resolvingWeights.get() && errorCount(errors.get()) === 0);
  const noFigures = computed(() => !!errors.get().dataset || !isInt(epochs.get(), 1, 10000) || !!errors.get().close);
  const why = computed(() => firstError(errors.get()));
  const showWhy = computed(() => !valid.get() && !!why.get() && prefilled.get() && !pendingWeights.get() && !resolvingWeights.get());
  const short = computed(() => (errors.get().epochs ? null : shortRun(dataset.get()?.splits.train ?? 0, epochs.get(), batchN.get(), weights.get() === 'none')));

  const config = computed<TrainConfig>(() => ({
    name: runName(name.get()), dataset_id: datasetId.get(), arch: arch.get(), epochs: epochs.get(),
    batch: batchN.get(), imgsz: imgszN.get(), device: onCloud.get() ? 'auto' : (device.get() as Device),
    optimizer: optimizer.get(), lr0: lr0.get(), weights: weights.get() === 'none' ? null : weights.get(),
    augment: { ...augment.get(), hsv: [...augment.get().hsv] as [number, number, number], close_mosaic: Math.min(augment.get().close_mosaic, epochs.get()) },
    seed: parseSeed(seed.get()) ?? NaN,
    ...(caps.get() || onCloud.get() ? { amp: ampOn.get() } : {}),
    ...(e2e.get() ? { head: 'o2o' as const } : {}),
    ...(onCloud.get() && cloudPick.compute.get() ? { compute: cloudPick.compute.get()! } : {}),
  }));

  const canEstimate = computed(() => hasFeature(system.data, 'run_estimate'));
  const estKey = computed(() => estimateKey(config.get()));
  const { served, estimating } = serverEstimate(
    config,
    estKey,
    () => canEstimate.get() && prefilled.get() && !pendingWeights.get() && !noFigures.get() && !(onCloud.get() && isFolo2Arch(arch.get())) && (!onCloud.get() || !!cloudPick.compute.get()),
    ampEstimated,
  );
  const closeEff = computed(() => closeMosaicShown(errors.get(), served.get(), estKey.get(), augment.get(), epochs.get()));
  const estStale = computed(() => !!served.get() && served.get()!.key !== estKey.get());
  const shown = computed(() => shownEstimate(served.get(), est.get(), onCloud.get(), refMachine.get(), onCpu.get(), canEstimate.get(), estimating.get()));
  const vram = computed(() => shown.get().vram * (shown.get().vramMeasured ? 1 : scale.get()));
  const vramPct = computed(() => (gpuMem.get() ? vram.get() / gpuMem.get()! : 0));
  const vramLevel = computed(() => (!memShown.get() || !gpuMem.get() || noFigures.get() ? null : vramPct.get() > 1 ? ('danger' as const) : vramPct.get() > 0.9 ? ('warning' as const) : null));
  const noFit = computed(() => vramLevel.get() === 'danger');
  const vramFit = computed(() => (!memShown.get() ? null : !gpuMem.get() ? ('unknown' as const) : noFit.get() ? ('no' as const) : ('fits' as const)));
  effect(() => cloudPick.follow(estReady.get() ? shown.get().hi : null));
  const cloudCost = computed(() => cloudCostOf(onCloud.get(), cloudPick, served.get(), shown.get()));

  const fitted = signal<{ key: string; fix: OomFix | null } | null>(null);
  effect(() => {
    const key = estKey.get();
    if (!prefilled.get() || !!pendingWeights.get() || !noFit.get() || estimating.get() || untrack(() => fitted.get()?.key) === key) return;
    const ctrl = new AbortController();
    fitFix(untrack(() => config.get()), gpuMem.get(), vramForecaster(hub.api, untrack(() => system.data), ctrl.signal), untrack(() => scale.get())).then(
      (f) => !ctrl.signal.aborted && fitted.set({ key, fix: f }),
      () => {},
    );
    return () => ctrl.abort();
  });
  const fix = computed(() => (noFit.get() && fitted.get()?.key === estKey.get() ? fitted.get()!.fix : null));
  const fixLoading = computed(() => noFit.get() && fitted.get()?.key !== estKey.get());
  function applyFix(f: OomFix) {
    for (const [k, v] of Object.entries(f.query)) {
      if (k === 'batch') batch.set(v);
      else if (k === 'imgsz') (imgsz.set(v), imgszChosen.set(true));
      else if (k === 'arch') arch.set(v as Arch);
      else if (k === 'device') device.set(v);
    }
  }

  // ---------- CLI command & submission ----------
  const activePreemptRetries = computed(() =>
    onCloud.get() && cloudPick.provisions && spotResumeOn.get() && validPreemptRetries(cloudPick.preemptRetries.get()) ? cloudPick.preemptRetries.get() : null,
  );
  const cloudServerUrl = computed(() => (onCloud.get() ? cliServerUrl(prefs.serverUrl, hub.mode) : null));
  const cliBlocked = computed(() => {
    if (!onCloud.get()) return null;
    const e = errors.get();
    const fieldErr = e.runon ?? e.offer ?? e.hours ?? e.preempt;
    if (fieldErr) return `${fieldErr} Fix this before copying the command.`;
    if (cloudPick.offers.loading) return 'Loading cloud GPU offers…';
    return cloudPick.compute.get() ? null : 'Finish cloud compute settings first: the command needs a valid cloud target.';
  });
  const cli = cliOf(
    () => config.get(),
    () => (onCloud.get() ? datasetId.get() : (dataset.get()?.path ?? datasetId.get())),
    () => models.data?.find((m) => m.id === weights.get()),
    () => {
      if (onCloud.get()) return null;
      const s = served.get();
      const cmd = s && s.key === estKey.get() ? serverCommand(s.est) : null;
      return cmd ? withServerCliName(cmd, s!.name, config.get().name) : null;
    },
    () => activePreemptRetries.get(),
    () => cloudServerUrl.get(),
  );

  async function jump(key: Jump) {
    sumOpen.set(false);
    if (key === 'opt' || key === 'lr0' || key === 'seed' || key === 'head') advancedOpen.set(true);
    if (key === 'close') augOpen.set(true);
    await tick();
    requestAnimationFrame(() => landOn(key));
  }

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    if (!valid.get() || submitting.get()) return;
    sumOpen.set(false);
    submitting.set(true);
    const before = ahead.get();
    const here = router.location;
    const stayed = () => mounted && router.location.path === here.path && router.location.query.toString() === here.query.toString();
    try {
      const retries = activePreemptRetries.get();
      const run = await hub.api.createRun(config.get(), retries !== null ? { max_preempt_retries: retries } : undefined);
      runsChanged();
      draftStore.markStarted();
      const where = run.cloud ? `, at ${cloudPick.provider} on ${run.cloud.offer.gpu}` : '';
      const t = startedToast(run, before);
      toast.success(t.title, `${t.place ? `${t.place} · ` : ''}${run.epochs} epochs of ${run.config.arch} on ${dataset.get()?.name}${where}.`, undefined, { key: queueToastKey(run.id) });
      if (stayed()) router.go(`/runs/${run.id}`);
    } catch (err) {
      if (err instanceof ApiError && (err.code === 'device_not_found' || (err.code === 'not_implemented' && device.get().startsWith('gpu:')))) {
        deviceError.set({ device: device.get(), gone: err.code === 'device_not_found', detail: [err.message, err.hint].filter((x): x is string => !!x).map((x) => sentence(x, true)).join(' ') });
        void system.refresh();
        void jump('device');
      } else if (err instanceof ApiError && err.code === 'not_supported' && config.get().amp) {
        ampRefused.set({ device: device.get(), message: err.message });
        void system.refresh();
        void jump('amp');
      } else {
        const field = cloudPick.refuse(err);
        if (field) void jump(field);
        else toast.error(err, 'Could not start the run');
        if (err instanceof ApiError && err.code === 'dataset_not_found') void datasets.refresh();
      }
    } finally {
      submitting.set(false);
    }
  }

  const review = computed(() =>
    reviewRows({
      dataset: dataset.get(), errors: errors.get(), arch: arch.get(), epochs: epochs.get(),
      batchN: batchN.get(), imgszN: imgszN.get(), onCloud: onCloud.get(), cloudPick,
      deviceLabel: deviceLabelOf(device.get(), gpu.get(), system), deviceMsg: deviceMsg.get(),
      caps: caps.get(), ampOn: ampOn.get(), weights: weights.get(), picked: picked.get(),
      optimizer: optimizer.get(), e2e: e2e.get(), spotResumeOn: spotResumeOn.get(),
    }),
  );

  return {
    datasetId, startEl, formEl, startVisible, arch, epochs, batch, imgsz, imgszChosen, device, optimizer, amp, e2e,
    lr0, seed, weights, name, nameEdited, augment, closeEdited, submitting, shortWhy, advancedOpen, augOpen, sumOpen,
    datasets, system, folo2Supported, cloudPick, cloudOn, spotResumeOn, onCloud, ahead, startLabel, taken, tp,
    prefilled, pendingWeights, dataset, weightChoices, otherChoices, publishedOptions, scoreCtx, startHint,
    pickedAbout, pickedPublished, pickWeights, gpu, sampleImages, datasetImgsz, batchN, onCpu, caps, ampBlock,
    ampRefused, ampErr, ampOn, est, sched, stepsOpen, estReady, gpuMem, memShown, oomRun, oomChanges, was, scale,
    deviceErr, deviceMsg, errors, valid, noFigures, why, showWhy, short, closeEff, estStale, estimating,
    shown, vram, vramPct, vramLevel, noFit, vramFit, cloudCost, fix, fixLoading, applyFix, cli, cliBlocked,
    cloudServerUrl, review, jump, submit,
  };
}

export type RunNewState = ReturnType<typeof runNewState>;
