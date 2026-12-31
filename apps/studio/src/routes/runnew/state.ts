// Reactive state, cloud target picker, prefill, validation, server/local estimation, OOM fit-fix, draft persistence, and submission for New run.
import { computed, deep, effect, onCleanup, onDocument, signal, tick, untrack } from 'fw';
import { followedDatasets, listedName } from '$lib/api/datasetReads';
import { ApiError, hub } from '$lib/api/index';
import { isDetector } from '$lib/api/models';
import { closeMosaicEpochs } from '$lib/api/progress';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { Arch, Augment, CloudConnection, CloudProvider, Compute, DatasetImage, Device, Model, Optimizer, SystemInfo, TrainConfig } from '$lib/api/types';
import { archFromCli, archNameSuffix, archScale, archWithFamily, isFolo2Arch, supportsFolo2 } from '$lib/arch';
import { COLAB_SWARM_FEATURE, MAX_SWARM_SIZE, validSwarmSize, DEFAULT_HOURS, DEFAULT_MAX_PREEMPT_RETRIES, defaultMaxHours, hasCloud, hasCloudSpotResume, MAX_HOURS, MAX_PREEMPT_RETRIES, MIN_HOURS, pickOffer, providerName, validPreemptRetries } from '$lib/cloud';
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
import { cliServerUrl, serverCommand, splitCliFlags, trainCommand } from '$lib/trainCli';
import { errorDetail, toast } from '$lib/ui/toast';
import { queueToastKey } from '../run/queueState';
import { useSystem } from '../routeUi';
import {
  ampBlockOf, canonicalDevice, clipName, copiedSeed, DEFAULT_AUGMENT, deviceLabelOf, deviceMessage, errorCount,
  firstError, formErrors, initialDraftState, isInt, landOn, MAX_RUN_NAME, missingDevice, parseInitialQuery,
  parseQueryInt, runName, uniqueName, useDraftPersistence, type CloudDraft, type DeviceError, type Jump,
} from './draft';
import {
  aheadOf, arches, autoCloseMosaic, closeMosaicShown, cloudCostOf, defaultImgsz, estimate,
  estimateKey, isPublished, otherSizeChoices, reviewRows, scoreContextOf, serverEstimate, shortRun, shownEstimate,
  startedToast, startHintOf, warmup, withServerCliName,
} from './estimate';

export const LOCAL = 'local', START_KEYS = 'Mod+Enter';
export type CloudField = 'runon' | 'offer' | 'hours' | 'preempt' | 'swarm';
const FROM_TOAST = 'runnew-from', WEIGHTS_TOAST = 'runnew-weights';

/** Reactive cloud target, GPU offer, time-limit, and spot-retry selector for New run. */
export class CloudPick {
  readonly target = signal<string>(LOCAL);
  readonly offerId = signal<string | null>(null);
  readonly offerChosen = signal(false);
  readonly hours = signal<number | null>(DEFAULT_HOURS);
  readonly hoursEdited = signal(false);
  readonly swarmSize = signal<number | null>(1);
  readonly preemptRetries = signal<number | null>(DEFAULT_MAX_PREEMPT_RETRIES);
  readonly refused = signal<{ field: CloudField; value: string; message: string } | null>(null);
  readonly lost = signal<string | null>(null);
  readonly connections: Resource<CloudConnection[] | null>;
  readonly providers: Resource<CloudProvider[] | null>;
  readonly offers;
  #fresh = false;
  #wanted = signal<{ compute: Compute; gpu: string; draft?: boolean } | null>(null);

  readonly connection = computed(() => (this.target.get() === LOCAL ? undefined : this.connections.data?.find((c) => c.id === this.target.get())));
  readonly offerList = computed(() => (this.offers.data?.id === this.target.get() ? this.offers.data.offers : null));
  readonly offer = computed(() => this.offerList.get()?.find((o) => o.id === this.offerId.get()));
  get canSwarm(): boolean { return this.connection.get()?.provider === 'colab' && !!this.system()?.features?.includes(COLAB_SWARM_FEATURE); }
  get width(): number { const n = this.swarmSize.get(); return this.canSwarm && validSwarmSize(n) ? n : 1; }
  readonly compute = computed((): Compute | null => {
    const o = this.offer.get(), h = this.hours.get(), n = this.width;
    return this.cloud && o && h !== null ? { connection_id: this.target.get(), offer_id: o.id, max_hours: h, ...(n > 1 ? { swarm_size: n } : {}) } : null;
  });
  readonly errors = computed((): Record<CloudField, string | null> => {
    const r = this.refused.get(), at = (f: CloudField, v: string) => (r && r.field === f && r.value === v ? r.message : null);
    const h = this.hours.get(), p = this.preemptRetries.get();
    return {
      runon: this.cloud && (this.swarmSize.get() ?? 1) > 1 && !this.canSwarm
        ? 'This run needs a server with Colab swarm support. To use one GPU, select This machine and pick Colab again.'
        : at('runon', this.target.get()),
      swarm: !this.canSwarm ? null : !validSwarmSize(this.swarmSize.get()) ? `A whole number from 1 to ${MAX_SWARM_SIZE}.` : at('swarm', String(this.width)),
      offer: this.cloud && this.offerList.get() && !this.offer.get() ? 'Pick a GPU.' : at('offer', this.offerId.get() ?? ''),
      hours: !this.cloud ? null : h === null || !(h >= MIN_HOURS && h <= MAX_HOURS) ? `From ${MIN_HOURS} to ${MAX_HOURS} hours.` : at('hours', String(h)),
      preempt: !this.cloud || !this.provisions ? null : !validPreemptRetries(p) ? `A whole number from 0 to ${MAX_PREEMPT_RETRIES}.` : at('preempt', String(p)),
    };
  });

  constructor(readonly system: () => SystemInfo | undefined) {
    const on = () => hasCloud(system());
    this.connections = new Resource((s) => (on() ? hub.api.cloudConnections(s) : Promise.resolve(null)));
    this.providers = new Resource((s) => (on() ? hub.api.cloudProviders(s) : Promise.resolve(null)));
    this.offers = new Resource(async (s) => {
      const id = this.target.get();
      if (!on() || id === LOCAL) return null;
      const fresh = this.#fresh; this.#fresh = false;
      return { id, ...(await hub.api.cloudOffers(id, s, fresh)) };
    });
    effect(() => {
      const want = this.#wanted.get(), list = this.connections.data;
      if (!want || !list) return;
      const conn = list.find((c) => c.id === want.compute.connection_id);
      if (!conn || conn.status === 'error') {
        const state = conn ? 'not working' : 'gone';
        return this.#drop(want.draft ? `The cloud connection you picked is ${state}, so this run trains on this machine.` : `The run’s cloud connection is ${state}, so this one trains on this machine.`);
      }
      const got = this.offers.data;
      if (!got || got.id !== conn.id) return;
      if (got.offers.some((o) => o.id === want.compute.offer_id)) { this.offerId.set(want.compute.offer_id); this.offerChosen.set(true); this.#wanted.set(null); }
      else if (want.draft) this.#wanted.set(null);
      else this.#drop(`${conn.name} no longer offers the run’s ${want.gpu}, so this one trains on this machine.`);
    });
  }

  get provider(): string { const c = this.connection.get(); return c ? providerName(c.provider, this.providers.data ?? undefined) : ''; }
  get provisions(): boolean { const c = this.connection.get(); return !!c && !!this.providers.data?.find((p) => p.id === c.provider)?.provisions; }
  get cloud(): boolean { return this.target.get() !== LOCAL; }
  get draft(): CloudDraft { return { target: this.target.get(), offerId: this.offerId.get(), offerChosen: this.offerChosen.get(), hours: this.hours.get(), hoursEdited: this.hoursEdited.get(), preemptRetries: this.preemptRetries.get(), swarmSize: this.swarmSize.get() }; }
  choose(target: string) { this.swarmSize.set(1); this.target.set(target); this.offerId.set(null); this.offerChosen.set(false); this.lost.set(null); this.#wanted.set(null); }
  preselect(needBytes: number | null) { const list = this.offerList.get(); if (list && !this.#wanted.get() && !(this.offerChosen.get() && this.offer.get())) this.offerId.set(pickOffer(list, needBytes)); }
  follow(highSeconds: number | null) { if (!this.hoursEdited.get()) this.hours.set(defaultMaxHours(highSeconds)); }
  editHours(v: number | null) { this.hoursEdited.set(true); this.hours.set(v); }
  prefill(compute: Compute | null | undefined, gpu: string, maxPreemptRetries?: number) {
    if (!compute) return;
    this.choose(compute.connection_id); this.#wanted.set({ compute, gpu });
    if (validSwarmSize(compute.swarm_size)) this.swarmSize.set(compute.swarm_size);
    if (compute.max_hours !== undefined) { this.hours.set(compute.max_hours); this.hoursEdited.set(true); }
    if (validPreemptRetries(maxPreemptRetries)) this.preemptRetries.set(maxPreemptRetries);
  }
  restore(d: CloudDraft) {
    this.hours.set(d.hours); this.hoursEdited.set(d.hoursEdited);
    if (d.preemptRetries !== undefined) this.preemptRetries.set(d.preemptRetries);
    if (d.target === LOCAL) return;
    this.choose(d.target);
    if (validSwarmSize(d.swarmSize)) this.swarmSize.set(d.swarmSize);
    this.#wanted.set({ compute: { connection_id: d.target, offer_id: d.offerChosen && d.offerId ? d.offerId : '', max_hours: d.hours ?? undefined }, gpu: 'GPU', draft: true });
  }
  #drop(why: string) { this.choose(LOCAL); this.lost.set(why); }
  refuse(err: unknown): CloudField | null {
    if (!(err instanceof ApiError) || !this.cloud) return null;
    const field: CloudField | null =
      err.code === 'offer_not_found' || err.code === 'cloud_refused' ? 'offer'
        : err.code === 'connection_not_found' || err.code === 'cloud_auth_failed' ? 'runon'
          : err.code === 'invalid_config' && /swarm/.test(err.message) ? 'swarm'
          : err.code === 'invalid_config' && /max_hours/.test(err.message) ? 'hours'
            : err.code === 'invalid_config' && /max_preempt_retries/.test(err.message) ? 'preempt' : null;
    if (!field) return null;
    const values: Record<CloudField, string> = { swarm: String(this.width), offer: this.offerId.get() ?? '', runon: this.target.get(), hours: String(this.hours.get()), preempt: String(this.preemptRetries.get()) };
    this.refused.set({ field, value: values[field], message: sentence(err.message, true) });
    if (field === 'offer') this.retryOffers();
    if (field === 'runon') void this.connections.refresh();
    return field;
  }
  retryOffers() { this.#fresh = true; void this.offers.refresh(); }
}

function bindStartKeys(form: () => HTMLFormElement | undefined, onCancel: () => void) {
  onDocument('keydown', (e) => {
    const f = form(), el = e.target as HTMLElement | null;
    if (!f || e.isComposing || e.defaultPrevented) return;
    if (e.key === 'Escape') {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || isTyping(e)) return;
      let hasPopover = false;
      try { hasPopover = !!document.querySelector('[popover]:popover-open'); } catch { /* older engines */ }
      if (hasPopover || document.querySelector('dialog[open], [aria-expanded="true"][aria-haspopup], #folo-tooltip[data-show], .info-pop.open') || el?.closest?.('[role="dialog"], [role="listbox"], [role="menu"]')) return;
      e.preventDefault(); return onCancel();
    }
    if (e.key !== 'Enter') return;
    if (e.ctrlKey || e.metaKey) { const dlg = el?.closest?.('dialog[open]'); if (dlg && !f.contains(dlg)) return; e.preventDefault(); f.requestSubmit(); }
    else if (el?.tagName === 'INPUT' && f.contains(el)) e.preventDefault();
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
  const q = untrack(() => router.route.query), query = q.toString(), fromId = q.get('from');
  const { own, draft } = initialDraftState(query, hub.server, fromId), init = parseInitialQuery(q, own, draft);
  const datasetId = signal(init.datasetId), startEl = signal<HTMLElement>(), formEl = signal<HTMLFormElement>();
  bindStartKeys(() => formEl.get(), () => router.go('/runs'));

  const arch = signal<Arch>(init.arch), epochs = signal<number>(draft ? (draft.epochs as number) : 100), batch = signal(draft?.batch ?? '16');
  const imgsz = signal(init.imgsz), imgszChosen = signal(init.imgszChosen), device = signal(canonicalDevice(draft?.device ?? 'auto'));
  const optimizer = signal<Optimizer>(draft?.optimizer ?? 'auto'), amp = signal(draft?.amp ?? false), e2e = signal(draft?.e2e ?? false);
  const lr0 = signal<number>(draft ? (draft.lr0 as number) : 0.01), seed = signal(draft?.seed ?? '0'), seedCopy = copiedSeed(seed, draft?.seedOver ?? false);
  const weights = signal(init.weights), name = signal(draft?.name ?? ''), nameEdited = signal(draft?.nameEdited ?? false);
  const augment = signal<Augment>(deep(structuredClone({ ...DEFAULT_AUGMENT, ...draft?.augment }))), closeEdited = signal(draft?.closeEdited ?? false);
  const submitting = signal(false), shortWhy = signal(false), advancedOpen = signal(draft?.advancedOpen ?? false);
  const augOpen = signal(draft?.augOpen ?? false), sumOpen = signal(false), stepsOpen = signal(false);

  const defaultCloseMosaic = computed(() => {
    const e = epochs.get();
    return Number.isFinite(e) && e >= 1 ? autoCloseMosaic(e) : DEFAULT_AUGMENT.close_mosaic;
  });

  effect(() => {
    const e = epochs.get();
    if (closeEdited.get() || !Number.isFinite(e) || e < 1) return;
    const want = defaultCloseMosaic.get();
    untrack(() => { if (augment.get().close_mosaic !== want) augment.get().close_mosaic = want; });
  });

  const resetAugment = () => {
    closeEdited.set(false);
    augment.set(deep({ ...structuredClone(DEFAULT_AUGMENT), close_mosaic: untrack(() => defaultCloseMosaic.get()) }));
  };

  const datasets = followedDatasets(), system = useSystem(), folo2Supported = computed(() => supportsFolo2(system.data));
  effect(() => { if (system.data && !folo2Supported.get() && isFolo2Arch(arch.get())) arch.set(archWithFamily(arch.get(), 'folo')); });

  const cloudPick = new CloudPick(() => system.data);
  if (draft) cloudPick.restore(draft.cloud);
  const cloudOn = computed(() => hasCloud(system.data)), spotResumeOn = computed(() => hasCloudSpotResume(system.data)), onCloud = computed(() => cloudOn.get() && cloudPick.cloud);
  const models = new Resource((s) => hub.api.models(s)), runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });
  const ahead = computed(() => aheadOf(watched.runs ?? runs.data, onCloud.get())), startLabel = computed(() => (onCloud.get() && cloudPick.width > 1 ? `Start on ${cloudPick.width} GPUs` : ahead.get() ? 'Queue run' : 'Start training'));
  const taken = computed(() => new Set((runs.data ?? []).map((r) => r.name)));
  const tp = new Resource((s) => (hasFeature(system.data, 'throughput') ? hub.api.throughput(s).catch(() => null) : Promise.resolve(null)));

  const resolvedModelArchs = signal<Record<string, Arch>>({}), resolvingModelId = signal<string | null>(null), checkedModelsTick = signal(0);
  const resolvingWeights = computed(() => resolvingModelId.get() !== null && weights.get() === resolvingModelId.get());
  const startable = computed(() => {
    const overrides = resolvedModelArchs.get();
    return (models.data ?? []).filter((m) => m.fused !== true && isDetector(m)).map((m) => (overrides[m.id] && overrides[m.id] !== m.arch ? { ...m, arch: overrides[m.id]! } : m));
  });

  // ---------- ?from= and ?weights= prefill ----------
  const source = new Resource(async (s) => {
    if (!fromId) return null;
    const [run, cli] = await Promise.all([hub.api.run(fromId, s), hub.api.runCli(fromId, s).catch(() => null)]);
    const cliArch = archFromCli(cli);
    return cliArch && isFolo2Arch(cliArch) && cliArch !== run.config.arch ? { ...run, config: { ...run.config, arch: cliArch } } : run;
  });
  const prefilled = signal(!fromId || !!own), pendingWeights = signal<string | null>(init.queryWeights);

  effect(() => {
    const r = source.data;
    if (!r || (!runs.data && !runs.error) || untrack(() => prefilled.get())) return;
    const c = r.config;
    datasetId.set(c.dataset_id); arch.set(arches.find((a) => a.arch === q.get('arch'))?.arch ?? c.arch);
    epochs.set(Number(parseQueryInt(q, 'epochs', 1, 10000) ?? c.epochs)); batch.set(parseQueryInt(q, 'batch', 1, 1024) ?? String(c.batch));
    imgsz.set(parseQueryInt(q, 'imgsz', 64, 4096, 32) ?? String(c.imgsz)); imgszChosen.set(true);
    device.set(q.get('device') === 'cpu' ? 'cpu' : canonicalDevice(c.device)); optimizer.set(c.optimizer);
    amp.set(c.amp ?? false); e2e.set(c.head === 'o2o'); lr0.set(c.lr0); seedCopy.copy(c.seed);
    weights.set(init.queryWeights || q.get('weights')?.trim() === 'none' ? 'none' : (c.weights ?? 'none'));
    cloudPick.prefill(c.compute, r.cloud?.offer.gpu ?? 'GPU', r.cloud_preemption?.max_retries);
    augment.set(deep(structuredClone(c.augment))); closeEdited.set(true);
    name.set(uniqueName(`${runName(c.name)}-retry`, taken.get())); nameEdited.set(true); prefilled.set(true);
  });

  effect(() => {
    if (!source.error || untrack(() => prefilled.get())) return;
    const e = source.error;
    untrack(() => e instanceof ApiError && e.code === 'run_not_found'
      ? toast.show({ tone: 'error', title: 'Run to copy not found', detail: 'It was deleted or the link is wrong. The form starts from the defaults.', key: FROM_TOAST })
      : toast.error(e, 'Could not load the run to copy', { key: FROM_TOAST }));
    prefilled.set(true);
  });

  effect(() => {
    const id = pendingWeights.get(), all = models.data;
    if (!id || !prefilled.get()) return;
    if (models.error && !all) {
      return void untrack(() => toast.show({ tone: 'error', title: 'Could not load linked weights', detail: `${errorDetail(models.error)} Retry to load the linked checkpoint.`, timeout: 0, action: { label: 'Retry', run: () => void models.refresh() }, key: WEIGHTS_TOAST }));
    }
    if (!all) return;
    const match = startable.get().find((m) => m.id === id);
    if (match) { untrack(() => toast.clear(WEIGHTS_TOAST)); if (untrack(() => arch.get()) !== match.arch) arch.set(match.arch); weights.set(match.id); }
    else {
      const raw = all.find((m) => m.id === id);
      weights.set('none');
      untrack(() => toast.show(raw?.fused === true
        ? { tone: 'info', title: 'Cannot fine-tune from fused weights', detail: `${raw.name} is an exported inference model. Starting from scratch instead.`, key: WEIGHTS_TOAST }
        : raw ? { tone: 'info', title: 'Cannot fine-tune from this model', detail: `${raw.name} is a ${raw.task} model, and runs train detectors. Starting from scratch instead.`, key: WEIGHTS_TOAST }
        : { tone: 'info', title: 'Linked weights not found', detail: 'That model was deleted or the link is wrong. Starting from scratch instead.', key: WEIGHTS_TOAST }));
    }
    pendingWeights.set(null);
  });

  let mounted = true;
  onCleanup(() => { mounted = false; toast.clear(FROM_TOAST); toast.clear(WEIGHTS_TOAST); });
  effect(() => { if (datasets.data?.length && !untrack(() => datasetId.get())) datasetId.set(datasets.data[0]!.id); });

  const gone = computed(() => {
    const id = datasetId.get();
    if (!id || !datasets.data || datasets.data.some((d) => d.id === id)) return null;
    return `${listedName(id) ?? runs.data?.find((r) => r.config.dataset_id === id)?.dataset?.name ?? 'The dataset asked for'} was removed: pick a dataset.`;
  });

  const draftStore = useDraftPersistence({
    ready: () => prefilled.get() && !pendingWeights.get(),
    build: () => ({
      server: hub.server, query, datasetId: datasetId.get(), arch: arch.get(), epochs: epochs.get(), batch: batch.get(),
      imgsz: imgsz.get(), imgszChosen: imgszChosen.get(), device: device.get(), optimizer: optimizer.get(), amp: amp.get(),
      e2e: e2e.get(), lr0: lr0.get(), seed: seed.get(), seedOver: seedCopy.over(), weights: weights.get(), name: name.get(),
      nameEdited: nameEdited.get(), augment: { ...augment.get(), hsv: [...augment.get().hsv] as Augment['hsv'] },
      closeEdited: closeEdited.get(), advancedOpen: advancedOpen.get(), augOpen: augOpen.get(), cloud: cloudPick.draft,
    }),
  });

  const dataset = computed(() => datasets.data?.find((d) => d.id === datasetId.get()));
  const scoreCtx = computed(() => scoreContextOf(runs, datasets));
  const weightOptions = computed(() => startable.get().filter((m) => !isPublished(m) && m.arch === arch.get()));
  const otherOptions = computed(() => startable.get().filter((m) => !isPublished(m) && m.arch !== arch.get()));
  const publishedOptions = computed(() => startable.get().filter(isPublished));
  const weightChoices = computed(() => modelChoices(weightOptions.get(), scoreCtx.get()));
  const otherChoices = computed(() => otherSizeChoices(otherOptions.get(), arch.get(), scoreCtx.get()));
  const picked = computed(() => (weights.get() === 'none' ? undefined : startable.get().find((m) => m.id === weights.get())));
  const startHint = computed(() => startHintOf(picked.get(), scoreCtx.get(), arch.get(), weightOptions.get().length, otherOptions.get(), dataset.get()));
  const pickedPublished = computed(() => (picked.get() && isPublished(picked.get()!) ? picked.get()! : null));
  const pickedAbout = computed(() => { const p = pickedPublished.get(); return p ? [p.about, scoreMeta(p.metrics?.map50_95, scoreCtx.get()(p))].filter(Boolean).join(' · ') : null; });

  const checkedModels = new Set<string>(), inFlightModels = new Set<string>(), pendingPick = signal<{ id: string; startArch: Arch } | null>(null);
  let resolveSeq = 0;

  async function resolveModelArch(m: Model, applyResolvedArch = false) {
    if (hub.api.mock || isFolo2Arch(m.arch) || checkedModels.has(m.id)) return;
    if (applyResolvedArch) { pendingPick.set({ id: m.id, startArch: arch.peek() }); resolvingModelId.set(m.id); }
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
        const pp = pendingPick.peek(), stillSamePick = pp?.id === m.id && arch.peek() === pp.startArch;
        if (pp?.id === m.id) pendingPick.set(null);
        if ((stillSamePick || (resolved !== m.arch && archScale(arch.peek()) === archScale(resolved))) && weights.peek() === m.id && arch.peek() !== resolved) arch.set(resolved);
        checkedModelsTick.set((t) => t + 1);
      }
    } finally {
      inFlightModels.delete(m.id);
      if (mounted && (seq === resolveSeq || resolvingModelId.peek() === m.id)) resolvingModelId.set(null);
    }
  }

  effect(() => {
    const a = arch.get(), list = startable.get();
    void checkedModelsTick.get();
    if (!models.data || pendingWeights.get() !== null) return;
    const w = untrack(() => weights.get());
    if (w === 'none') return;
    const m = list.find((x) => x.id === w);
    if (!m) return weights.set('none');
    if (m.arch === a) return;
    const pp = untrack(() => pendingPick.get());
    if (pp?.id === m.id && a !== pp.startArch) { pendingPick.set(null); return weights.set('none'); }
    if (!hub.api.mock && !isFolo2Arch(m.arch) && !checkedModels.has(m.id) && ((pp?.id === m.id && inFlightModels.has(m.id)) || (isFolo2Arch(a) && archScale(a) === archScale(m.arch)))) return untrack(() => void resolveModelArch(m));
    weights.set('none');
  });
  effect(() => { const p = picked.get(); if (p && !hub.api.mock && !isFolo2Arch(p.arch) && !checkedModels.has(p.id)) void resolveModelArch(p); });

  function pickWeights(id: string) {
    const m = startable.get().find((x) => x.id === id);
    if (!m) return pendingPick.set(null);
    if (!hub.api.mock && !isFolo2Arch(m.arch) && !checkedModels.has(m.id)) return void resolveModelArch(m, true);
    pendingPick.set(null);
    if (m.arch !== arch.get()) arch.set(m.arch);
  }

  const gpu = computed(() => system.data?.gpus[0]);
  effect(() => {
    const suffix = archNameSuffix(arch.get()), ds = clipName(runName(dataset.get()?.name ?? ''), Math.max(8, MAX_RUN_NAME - (suffix.length + 3))) || 'run';
    if (!untrack(() => nameEdited.get())) name.set(uniqueName(`${ds}-${suffix}`, taken.get()));
  });

  const readableId = computed(() => (dataset.get() && !dataset.get()!.problem ? dataset.get()!.id : ''));
  const sampleImages = new Resource<DatasetImage[]>(async (s) => (readableId.get() ? (await hub.api.datasetImages(readableId.get(), { split: 'train', offset: 0, limit: 12 }, s)).images.filter((i) => i.boxes.length > 0) : []));
  const trainSizes = new Resource((s) => trainSizesOf(readableId.get(), s));
  const datasetImgsz = computed(() => (trainSizes.data?.id === datasetId.get() ? defaultImgsz(trainSizes.data.sizes) : null));
  effect(() => { const d = datasetImgsz.get(); if (!untrack(() => imgszChosen.get())) imgsz.set(String(d ?? 640)); });

  // ---------- estimates, OOM calibration, validation ----------
  const batchN = computed(() => Math.max(1, Math.round(Number(batch.get()) || 16))), imgszN = computed(() => Number(imgsz.get()) || 640);
  const onCpu = computed(() => !onCloud.get() && (device.get() === 'cpu' || (device.get() === 'auto' && !gpu.get())));
  const caps = computed(() => system.data?.capabilities), ampBlock = computed(() => ampBlockOf(caps.get(), device.get(), onCloud.get(), system.data));
  const ampOn = computed(() => amp.get() && (onCloud.get() || (!!caps.get() && !ampBlock.get())));
  const refMachine = computed(() => !onCloud.get() && (onCpu.get() ? system.data?.cpu.name === REF_CPU : gpu.get()?.name === REF_GPU));

  const est = computed(() => estimate(arch.get(), dataset.get()?.splits.train ?? 0, epochs.get(), batchN.get(), imgszN.get(), onCpu.get(), ampOn.get(), { valImages: dataset.get()?.splits.val ?? 0, closeEpochs: augment.get().mosaic <= 0 ? epochs.get() : closeMosaicEpochs(augment.get().close_mosaic, epochs.get()), sameMachine: refMachine.get() }));
  const shardImages = computed(() => Math.ceil((dataset.get()?.splits.train ?? 0) / (onCloud.get() ? cloudPick.width : 1)));
  const sched = computed(() => warmup(shardImages.get(), Number.isInteger(epochs.get()) && epochs.get() > 0 ? epochs.get() : 1, batchN.get()));
  const estReady = computed(() => !!dataset.get() && (system.data !== undefined || system.error !== undefined) && (!onCloud.get() || !!cloudPick.offer.get()));
  const gpuMem = computed(() => (onCloud.get() ? cloudPick.offer.get()?.vram_bytes || null : gpu.get() && gpu.get()!.memory_bytes > 0 ? gpu.get()!.memory_bytes : null));
  const memShown = computed(() => (onCloud.get() ? !!cloudPick.offer.get() : !onCpu.get() && !!gpu.get()));
  effect(() => { if (onCloud.get()) cloudPick.preselect(dataset.get() ? est.get().vramBytes : null); });

  const oomRun = computed(() => (source.data?.status === 'failed' && isOom(source.data.error, source.data.error_code) ? source.data : null));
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

  const ampRefused = signal<{ device: string; message: string } | null>(null), ampEstimated = signal<{ device: string; message: string } | null>(null);
  const ampErr = computed(() => { const r = ampRefused.get(); if (r && r.device === device.get()) return r; const e = ampEstimated.get(); return e && e.device === device.get() && ampOn.get() && !onCloud.get() ? e : null; });
  const deviceError = signal<DeviceError | null>(null);
  const deviceErr = computed(() => { const e = deviceError.get(); return e && e.device === device.get() ? e : onCloud.get() ? null : missingDevice(device.get(), system.data); });
  const deviceMsg = computed(() => deviceMessage(deviceErr.get(), system));

  const rawErrors = computed(() => seedCopy.errors(formErrors({ name: name.get(), epochs: epochs.get(), lr0: lr0.get(), seed: seed.get(), augment: augment.get(), dataset: dataset.get(), gone: gone.get(), weights: weights.get(), picked: picked.get(), arch: arch.get(), deviceErr: deviceErr.get(), onCloud: onCloud.get(), device: device.get(), ampErr: ampErr.get(), ampOn: ampOn.get(), cloudOn: cloudOn.get(), cloudErrors: cloudPick.errors.get(), swarmSize: cloudPick.width, spotResumeOn: spotResumeOn.get() })));
  const errors = computed(() => (resolvingWeights.get() && rawErrors.get().weights ? { ...rawErrors.get(), weights: null } : rawErrors.get()));
  const valid = computed(() => prefilled.get() && !pendingWeights.get() && !resolvingWeights.get() && errorCount(errors.get()) === 0);
  const noFigures = computed(() => !!errors.get().dataset || !isInt(epochs.get(), 1, 10000) || !!errors.get().close);
  const why = computed(() => firstError(errors.get())), showWhy = computed(() => !valid.get() && !!why.get() && prefilled.get() && !pendingWeights.get() && !resolvingWeights.get());
  const short = computed(() => (errors.get().epochs ? null : shortRun(shardImages.get(), epochs.get(), batchN.get(), weights.get() === 'none')));

  const config = computed<TrainConfig>(() => ({
    name: runName(name.get()), dataset_id: datasetId.get(), arch: arch.get(), epochs: epochs.get(), batch: batchN.get(), imgsz: imgszN.get(),
    device: onCloud.get() ? 'auto' : (device.get() as Device), optimizer: optimizer.get(), lr0: lr0.get(), weights: weights.get() === 'none' ? null : weights.get(),
    augment: { ...augment.get(), hsv: [...augment.get().hsv] as [number, number, number], close_mosaic: Math.min(augment.get().close_mosaic, epochs.get()) },
    seed: parseSeed(seed.get()) ?? NaN, ...(caps.get() || onCloud.get() ? { amp: ampOn.get() } : {}),
    ...(e2e.get() ? { head: 'o2o' as const } : {}), ...(onCloud.get() && cloudPick.compute.get() ? { compute: cloudPick.compute.get()! } : {}),
  }));

  const canEstimate = computed(() => hasFeature(system.data, 'run_estimate')), estKey = computed(() => estimateKey(config.get()));
  const { served, estimating } = serverEstimate(config, estKey, () => canEstimate.get() && prefilled.get() && !pendingWeights.get() && !noFigures.get() && !(onCloud.get() && isFolo2Arch(arch.get())) && (!onCloud.get() || !!cloudPick.compute.get()), ampEstimated);
  const closeEff = computed(() => closeMosaicShown(errors.get(), served.get(), estKey.get(), augment.get(), epochs.get()));
  const estStale = computed(() => !!served.get() && served.get()!.key !== estKey.get());
  const shown = computed(() => shownEstimate(served.get(), est.get(), onCloud.get(), refMachine.get(), onCpu.get(), canEstimate.get(), estimating.get()));
  const vram = computed(() => shown.get().vram * (shown.get().vramMeasured ? 1 : scale.get())), vramPct = computed(() => (gpuMem.get() ? vram.get() / gpuMem.get()! : 0));
  const vramLevel = computed(() => (!memShown.get() || !gpuMem.get() || noFigures.get() ? null : vramPct.get() > 1 ? ('danger' as const) : vramPct.get() > 0.9 ? ('warning' as const) : null));
  const noFit = computed(() => vramLevel.get() === 'danger'), vramFit = computed(() => (!memShown.get() ? null : !gpuMem.get() ? ('unknown' as const) : noFit.get() ? ('no' as const) : ('fits' as const)));
  effect(() => cloudPick.follow(estReady.get() ? shown.get().hi : null));
  const cloudCost = computed(() => cloudCostOf(onCloud.get(), cloudPick, served.get(), shown.get()));

  const fitted = signal<{ key: string; fix: OomFix | null } | null>(null);
  effect(() => {
    const key = estKey.get();
    if (!prefilled.get() || !!pendingWeights.get() || !noFit.get() || estimating.get() || untrack(() => fitted.get()?.key) === key) return;
    const ctrl = new AbortController();
    fitFix(untrack(() => config.get()), gpuMem.get(), vramForecaster(hub.api, untrack(() => system.data), ctrl.signal), untrack(() => scale.get())).then((f) => !ctrl.signal.aborted && fitted.set({ key, fix: f }), () => {});
    return () => ctrl.abort();
  });
  const fix = computed(() => (noFit.get() && fitted.get()?.key === estKey.get() ? fitted.get()!.fix : null)), fixLoading = computed(() => noFit.get() && fitted.get()?.key !== estKey.get());
  function applyFix(f: OomFix) {
    for (const [k, v] of Object.entries(f.query)) {
      if (k === 'batch') batch.set(v);
      else if (k === 'imgsz') (imgsz.set(v), imgszChosen.set(true));
      else if (k === 'arch') arch.set(v as Arch);
      else if (k === 'device') device.set(v);
    }
  }

  // ---------- CLI command & submission ----------
  const activePreemptRetries = computed(() => (onCloud.get() && cloudPick.provisions && spotResumeOn.get() && validPreemptRetries(cloudPick.preemptRetries.get()) ? cloudPick.preemptRetries.get() : null));
  const cloudServerUrl = computed(() => (onCloud.get() ? cliServerUrl(prefs.serverUrl, hub.mode) : null));
  const cliBlocked = computed(() => {
    if (!onCloud.get()) return null;
    const e = errors.get(), fieldErr = e.runon ?? e.offer ?? e.swarm ?? e.hours ?? e.preempt;
    if (fieldErr) return `${fieldErr} Fix this before copying the command.`;
    if (cloudPick.offers.loading) return 'Loading cloud GPU offers…';
    return cloudPick.compute.get() ? null : 'Finish cloud compute settings first: the command needs a valid cloud target.';
  });
  const servedCli = computed(() => {
    if (onCloud.get()) return null;
    const s = served.get(), cmd = s && s.key === estKey.get() ? serverCommand(s.est) : null;
    return cmd ? withServerCliName(cmd, s!.name, config.get().name) : null;
  });
  const ownCli = computed(() => trainCommand(config.get(), onCloud.get() ? datasetId.get() : (dataset.get()?.path ?? datasetId.get()), models.data?.find((m) => m.id === weights.get()), { maxPreemptRetries: activePreemptRetries.get(), serverUrl: cloudServerUrl.get() }));
  const cli = {
    parts: computed(() => (servedCli.get() ? splitCliFlags(servedCli.get()!) : ownCli.get().parts)),
    line: computed(() => servedCli.get() ?? ownCli.get().line),
    placeholder: computed(() => (servedCli.get() ? null : ownCli.get().placeholder)),
  };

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
    sumOpen.set(false); submitting.set(true);
    const before = ahead.get(), here = router.location;
    const stayed = () => mounted && router.location.path === here.path && router.location.query.toString() === here.query.toString();
    try {
      const retries = activePreemptRetries.get();
      const run = await hub.api.createRun(config.get(), retries !== null ? { max_preempt_retries: retries } : undefined);
      runsChanged(); draftStore.markStarted();
      const where = run.cloud ? `, at ${cloudPick.provider} on ${run.cloud.offer.gpu}` : '', t = startedToast(run, before);
      toast.success(t.title, `${t.place ? `${t.place} · ` : ''}${run.epochs} epochs of ${run.config.arch} on ${dataset.get()?.name}${where}.`, undefined, { key: queueToastKey(run.id) });
      if (stayed()) router.go(`/runs/${run.id}`);
    } catch (err) {
      if (err instanceof ApiError && (err.code === 'device_not_found' || (err.code === 'not_implemented' && device.get().startsWith('gpu:')))) {
        deviceError.set({ device: device.get(), gone: err.code === 'device_not_found', detail: [err.message, err.hint].filter((x): x is string => !!x).map((x) => sentence(x, true)).join(' ') });
        void system.refresh(); void jump('device');
      } else if (err instanceof ApiError && err.code === 'not_supported' && config.get().amp) {
        ampRefused.set({ device: device.get(), message: err.message }); void system.refresh(); void jump('amp');
      } else {
        const field = cloudPick.refuse(err);
        if (field) void jump(field);
        else toast.error(err, 'Could not start the run');
        if (err instanceof ApiError && err.code === 'dataset_not_found') void datasets.refresh();
      }
    } finally { submitting.set(false); }
  }

  const review = computed(() => reviewRows({ dataset: dataset.get(), errors: errors.get(), arch: arch.get(), epochs: epochs.get(), batchN: batchN.get(), imgszN: imgszN.get(), onCloud: onCloud.get(), cloudPick, deviceLabel: deviceLabelOf(device.get(), gpu.get(), system), deviceMsg: deviceMsg.get(), caps: caps.get(), ampOn: ampOn.get(), weights: weights.get(), picked: picked.get(), optimizer: optimizer.get(), e2e: e2e.get(), spotResumeOn: spotResumeOn.get() }));

  return {
    datasetId, startEl, formEl, arch, epochs, batch, imgsz, imgszChosen, device, optimizer, amp, e2e,
    lr0, seed, weights, name, nameEdited, augment, closeEdited, defaultCloseMosaic, resetAugment, submitting, shortWhy, advancedOpen, augOpen, sumOpen,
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
