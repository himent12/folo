// In-browser mock of the Studio API (`?mock=1`): training runs, agent labeling, vision benchmarks, and inference.
// Extends `./server` (scenarios, throughput, shared state, system, datasets, models, cloud compute).

import { ApiError, type Api, type BenchEventHandlers, type LabelEventHandlers, type RlEventHandlers, type RunEventHandlers, type WeightsFormat, type WorldEventHandlers } from '../client';
import type {
  Bench, BenchCatalog, BenchDesign, BenchEntry, BenchEntryImagePage, BenchEntryImagesQuery, BenchImageOptions,
  BenchImagePage, BenchImagesQuery, BenchLoop, BenchPrediction, BenchResult, Box, CliCommand, CloudConnection,
  CloudOffer, CreateBench, CreateLabelJob, CreateRlEnvRequest, CreateRunOptions, CreateWorldRun, CreateWorldSession,
  Dataset, DesignBench, GenerateRlEnvsRequest, GenerateRlEnvsResponse, InferencePreset, InferenceProfileReport,
  InferenceProfileRequest, LabelAgent, LabelDatasetRequest, LabelImage, PresetProfileEntry,
  LabelImagePage, LabelImagesAdded, LabelImagesQuery, LabelJob, LabelSplitSummary, LogLine, PredictBox, PredictInput, PredictOptions,
  Prediction, QueueRequest, RegisterRlBaseModel, RegisterWorldDataset, RlBaseModel, RlEnv, RlEnvsQuery, RlPolicy,
  RlRun, RlRunConfig, RlRunMetrics, Run, RunCloud, RunEstimate, RunLogs, RunMetrics, RunSamples, Sample,
  StartBenchEntry, StartBenchLoop, StartLabeling, SyntheticWorldDataset, TrainConfig, UpdateBench, UpdateLabelJob, UploadImageMeta,
  WorldDataset, WorldEnvInfo, WorldEpisodeDetail, WorldEpisodePage, WorldEpisodesQuery, WorldEvalReport,
  WorldEvalRequest, WorldExportResult, WorldExportSpec, WorldModel, WorldResetRequest, WorldRolloutRequest,
  WorldRolloutResponse, WorldRun, WorldRunMetrics, WorldRunSamples, WorldSession, WorldStepRequest, WorldStepResponse,
} from '../types';
import { applyQueueMove } from '../queue';
import { resolveUploadMeta, sliceChunkMeta, uploadInChunks, type UploadProgress } from '../upload';
import { archScaleRank, isFolo2Arch } from '../../arch';
import { DEFAULT_MAX_PREEMPT_RETRIES, MAX_PREEMPT_RETRIES, validSwarmSize } from '../../cloud';
import { trainCommand } from '../../trainCli';
import { MockBench } from './bench';
import { seedBenches } from './benchData';
import { cloudLog, PROVIDERS, trainAt, type CloudTimeline } from './cloud';
import { image, imageIndex, specs, toDataset, total, type MockDatasetSpec } from './datasets';
import { mockAgents } from './label';
import { hash, rng } from './rng';
import { badBody, badConfig, byCreatedDesc, checkInt, conflict, EventHub, hex, imageSize, inventBoxes, iso, mustFind, notImpl, predictBoxes, r2, round, shortId, sleep, sliceLogs, withDuplicates, type Scored } from './util';
import {
  archInfo, cloudFinish, cloudOf, DEVICE, epochAt, epochLog, history, loopStart, optimizerSteps, progressAt,
  startLogs, stepAt, toRun, trainEnd, withResolved, type RunProfile,
} from './runs';
import { mockEffectiveInference, MockServer, STALE_AFTER } from './server';

export type { Scenario } from './server';
export { capabilities } from './server';

const AMP_HINT =
  'set `amp: false` to train in f32, or restart this server with tensor cores (`folo serve --tensor-cores`, or ' +
  "FOLO_GPU_TENSOR_CORES=1) on a GPU that has them; GET /api/system's `capabilities.amp` says when amp is available";

export class MockApi extends MockServer implements Api {
  #hub = new EventHub<RunEventHandlers>();
  #notes = new Map<string, LogLine[]>();
  #benchSeeded = false;
  #warm = new Set<string>();

  // ---------- training run helpers ----------

  #toRun(p: RunProfile, now: number): Run {
    const i = this.state.queue.indexOf(p.id);
    p.datasetName ??= this.state.datasets.find((d) => d.id === p.config.dataset_id)?.name;
    return {
      ...toRun(p, now),
      queue_position: i < 0 ? null : i + 1,
      ...(p.datasetName ? { dataset: { name: p.datasetName, classes: p.classNames } } : {}),
      ...(p.cloud && this.state.cloudOn ? { cloud_preemption: { retries: 0, max_retries: p.maxPreemptRetries ?? DEFAULT_MAX_PREEMPT_RETRIES, recovering: false } } : {}),
    };
  }

  #note(id: string, message: string) {
    const line: LogLine = { t: iso(Date.now()), level: 'info', message };
    this.#notes.set(id, [...(this.#notes.get(id) ?? []), line]);
    this.#hub.emit(id, (h) => h.log?.(line));
  }

  #profile = (id: string): RunProfile => mustFind(this.state.runs, (r) => r.id === id, 'run_not_found', `No run with id ${id}.`);
  #withWeights = (c: TrainConfig): TrainConfig => (c.weights ? { ...c, arch: this.findModel(c.weights).arch } : c);

  #refuseAmp(c: TrainConfig) {
    if (!c.amp) return;
    const caps = this.capabilities();
    if (c.device !== 'cpu' && caps.amp.available) return;
    const reason = c.device === 'cpu'
      ? 'mixed-precision training (amp) needs a GPU with tensor cores (f16 cooperative matrices): the run is on the CPU; train without amp (f32), or on such a GPU'
      : (caps.amp.reason ?? 'mixed-precision training (amp) is not available on this server');
    throw new ApiError(501, 'not_supported', reason, AMP_HINT);
  }

  #checkGpu(device: string) {
    const gpu = /^gpu:(\d+)$/.exec(device), gpus = gpu ? this.gpus() : null;
    if (gpu && !gpus!.some((g) => g.ordinal === Number(gpu[1]))) {
      throw new ApiError(
        404, 'device_not_found',
        `device ${device} is not available: this machine has no such GPU; FOLO can use ${['cpu', ...gpus!.map((g) => `gpu:${g.ordinal}`)].join(', ')}`,
        `this machine has ${gpus!.map((g) => `gpu:${g.ordinal} (${g.name}, ${g.backend})`).join(', ')}, cpu; use device \`auto\` (the GPU when there is one) or \`cpu\``,
      );
    }
  }

  #cli(c: TrainConfig): CliCommand {
    const ds = this.spec(c.dataset_id);
    const m = c.weights ? this.allModels().find((x) => x.id === c.weights) : undefined;
    const cmd = trainCommand(c, ds.path, m && m.source !== 'published' ? { ...m, path: `D:/folo/models/${m.name}.folo` } : m);
    return { cli: cmd.line, argv: ['folo', ...cmd.argv] };
  }

  #makeProfile(c: TrainConfig, ds: MockDatasetSpec, id: string, now: number, extra: Partial<RunProfile> & { startedAt: number | null; device: string }): RunProfile {
    const sizeIdx = Math.max(0, archScaleRank(c.arch));
    return withResolved({
      id, name: c.name, config: c, classes: ds.classes.length, classNames: [...ds.classes],
      classEase: ds.classes.map((_, i) => 0.85 + 0.3 * rng(hash(id) + i)()),
      stepsPerEpoch: optimizerSteps(ds.splits.train, c.batch), epochSeconds: 600 / Math.max(1, c.epochs),
      mapMax: 0.55 + sizeIdx * 0.04, tau: Math.max(4, c.epochs / 7), imgsPerS: [520, 320, 170, 130, 70][sizeIdx] ?? 200,
      createdAt: now, modelId: `m_${id.slice(4)}`, ...extra,
    }, ds.splits.train);
  }

  #cloudTarget(want: { connection_id: string; offer_id: string; max_hours?: number | null; swarm_size?: number | null }, device: string, refuse = true, kind = 'run'): { conn: CloudConnection; offer: CloudOffer; hours: number } {
    const conn = this.cloudConnection(want.connection_id);
    const width = want.swarm_size ?? 1;
    if (!validSwarmSize(width) || (width > 1 && conn.provider !== 'colab'))
      throw new ApiError(400, 'invalid_config', 'Choose between 1 and 8 GPUs on Google Colab, or one on other providers.');
    if (conn.status === 'error') throw new ApiError(422, 'cloud_auth_failed', conn.error ?? `${conn.name} rejected the credentials`, 'Check the connection in Settings › Cloud.');
    const offer = this.cloudOffersOf(conn).find((o) => o.id === want.offer_id);
    if (!offer) throw new ApiError(404, 'offer_not_found', `${conn.name} has no offer '${want.offer_id}' (any more)`, 'List its offers again: GET /api/cloud/connections/{id}/offers.');
    const hours = want.max_hours ?? 12;
    if (!(hours >= 0.25 && hours <= 720)) throw new ApiError(400, 'invalid_config', `\`compute.max_hours\` must be from 0.25 to 720 hours, not ${hours}`);
    if (device !== 'auto') throw new ApiError(400, 'invalid_config', `\`device\` must be \`auto\` for a cloud ${kind} (the worker picks its GPU), not \`${device}\``);
    if (refuse && offer.availability === 'none')
      throw new ApiError(409, 'cloud_refused', `${conn.name} has no ${offer.gpu} (${offer.detail ?? offer.id}) available right now`, 'Pick another GPU, or try again later.');
    return { conn, offer, hours };
  }

  #compute(c: TrainConfig, refuse = true) {
    if (!c.compute || !this.state.cloudOn) return null;
    if (isFolo2Arch(c.arch))
      throw new ApiError(400, 'invalid_config', 'folo2 architectures are not supported for cloud runs yet (train locally, or use folo-n..folo-x for cloud compute)');
    return this.#cloudTarget(c.compute, c.device, refuse);
  }

  #createCloudRun(c: TrainConfig, ds: MockDatasetSpec, cloud: { conn: CloudConnection; offer: CloudOffer; hours: number }, maxPreemptRetries?: number): Run {
    const now = Date.now();
    const id = shortId('run', c.name + now + this.state.nextId++);
    const nonce = hex(hash(`${id}:nonce`));
    const provisions = PROVIDERS.find((x) => x.id === cloud.conn.provider)?.provisions ?? false;
    const timeline: CloudTimeline = {
      connectionId: cloud.conn.id, provider: cloud.conn.provider, offer: cloud.offer, maxHours: cloud.hours,
      instanceId: provisions ? `ci_${nonce}` : null, instanceName: `folo-${id}-${nonce}`,
      providerRef: (hash(`${id}:pod`) >>> 0).toString(36).padStart(7, '0'),
      launchedAt: now, provisionMs: provisions ? 2000 : 0, bootMs: 2000, syncMs: 2000,
      uploadBytes: total(ds) * 90_000, weightsBytes: archInfo[c.arch].params * 32,
    };
    const p = this.#makeProfile({ ...c, compute: { ...c.compute!, max_hours: cloud.hours } }, ds, id, now, {
      startedAt: trainAt(timeline), device: `NVIDIA GeForce ${cloud.offer.gpu} (vulkan)`, cloud: timeline,
      ...(maxPreemptRetries !== undefined ? { maxPreemptRetries } : {}),
    });
    this.state.runs.unshift(p);
    this.state.created.add(p.id);
    return this.#toRun(p, now);
  }

  // ---------- runs ----------

  runs(): Promise<Run[]> { return this.call(() => { const now = Date.now(); return this.state.runs.map((p) => this.#toRun(p, now)).sort(byCreatedDesc); }); }
  run(id: string): Promise<Run> { return this.call(() => this.#toRun(this.#profile(id), Date.now())); }
  runCli(id: string): Promise<CliCommand> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute(`GET /api/runs/${id}/cli`);
      return this.#cli(this.#profile(id).config);
    }, 80);
  }

  createRun(body: TrainConfig, opts?: CreateRunOptions): Promise<Run> {
    return this.call(() => {
      const ds = this.spec(body.dataset_id);
      if ([...body.name].length > 64) throw badConfig('name: must be at most 64 characters');
      const maxPreemptRetries = opts?.max_preempt_retries;
      if (maxPreemptRetries !== undefined) {
        if (!body.compute) throw badConfig('max_preempt_retries is only valid for cloud runs (set `compute` alongside it)');
        checkInt(maxPreemptRetries, 0, MAX_PREEMPT_RETRIES, `max_preempt_retries must be in 0..=${MAX_PREEMPT_RETRIES}, got ${maxPreemptRetries}`, badConfig);
      }
      const c = this.#withWeights(body), cloud = this.#compute(c);
      if (cloud) return this.#createCloudRun(c, ds, cloud, maxPreemptRetries);
      if (this.scenario === 'gpu-unplugged' && c.device === 'gpu:1') this.state.unplugged = true;
      this.#checkGpu(c.device);
      if (c.head !== undefined && c.head !== 'o2m' && c.head !== 'o2o')
        throw badBody(`field \`head\`: unknown variant \`${String(c.head)}\`, expected \`o2m\` or \`o2o\``);
      if (c.amp && this.scenario === 'amp-refused') this.state.ampRefused = true;
      this.#refuseAmp(c);
      const now = Date.now(), id = shortId('run', c.name + now + this.state.nextId++);
      const p = this.#makeProfile(c, ds, id, now, { startedAt: null, device: c.device === 'cpu' ? 'cpu (AMD Ryzen 9 7950X)' : DEVICE });
      this.state.runs.unshift(p); this.state.created.add(p.id); this.state.queue.push(p.id); this.schedule(now);
      return this.#toRun(p, now);
    }, 300);
  }

  estimateRun(body: TrainConfig): Promise<RunEstimate> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute('POST /api/runs/estimate');
      const ds = this.spec(body.dataset_id);
      this.#checkGpu(body.device);
      const c = this.#withWeights(body);
      if (!c.compute) this.#refuseAmp(c);
      const cloud = this.#compute(c, false);
      const est = { ...this.state.throughput.estimate(c, ds.splits.train, ds.splits.val, cloud?.offer.gpu), cli: this.#cli(c).cli };
      const price = cloud?.offer.price_per_hour;
      if (!cloud || price == null) return est;
      const usd = (s: number) => r2(price * (s / 3600));
      return { ...est, cost: { price_per_hour: price, est_usd: usd(est.est_total_s), est_usd_low: usd(est.est_total_s_low), est_usd_high: usd(est.est_total_s_high), max_usd: r2(price * cloud.hours) } };
    }, 120);
  }

  resumeRun(id: string): Promise<Run> { return this.call(() => { this.#profile(id); throw notImpl('Resuming runs needs a real server.', 'Start folo serve without --mock to resume from checkpoints.'); }, 200); }

  stopRun(id: string): Promise<Run> {
    return this.call(() => {
      const p = this.#profile(id), now = Date.now(), { done, status } = progressAt(p, now);
      if (status !== 'running' && status !== 'queued') throw conflict('run_not_running', `Run ${p.name} is ${status}; only queued or running runs can be stopped.`);
      if (p.cloud) {
        p.cloud.endAt = Math.min(now, trainEnd(p));
        const end = cloudFinish({ ...p, cloud: p.cloud });
        if (status === 'queued') { p.startedAt = null; p.neverStarted = true; }
        p.terminal = { status: 'stopped', atEpoch: done, at: end, stoppingUntil: end };
        return this.#toRun(p, now);
      }
      const waiting = status === 'queued';
      this.state.queue = this.state.queue.filter((x) => x !== p.id);
      p.startedAt = loopStart(p, now); p.loop = false; p.neverStarted = waiting;
      p.terminal = waiting ? { status: 'stopped', atEpoch: 0, at: now } : { status: 'stopped', atEpoch: done, at: now + 1200, stoppingUntil: now + 1200 };
      return this.#toRun(p, now);
    });
  }

  deleteRun(id: string): Promise<void> {
    return this.call(() => {
      const p = this.#profile(id), status = progressAt(p, Date.now()).status;
      if (!(status === 'queued' && !p.cloud) && ['queued', 'running', 'stopping'].includes(status))
        throw conflict('run_active', `Run ${p.name} is ${status}.`, 'Stop it first.');
      this.state.queue = this.state.queue.filter((x) => x !== id);
      this.state.runs = this.state.runs.filter((r) => r.id !== id);
    });
  }

  moveRun(id: string, req: QueueRequest): Promise<Run> {
    return this.call(() => {
      const p = this.#profile(id);
      const action = 'action' in req, position = 'position' in req;
      if (action === position || (position && !(Number.isInteger(req.position) && req.position >= 1)))
        throw new ApiError(400, 'invalid_body', 'give exactly one of `action` and `position` (a place from 1)');
      const now = Date.now();
      const from = this.state.queue.indexOf(id);
      const order = applyQueueMove(this.state.queue, id, req);
      if (!order) {
        const status = progressAt(p, now).status;
        throw new ApiError(409, 'run_not_queued', `run '${id}' ${status === 'queued' ? 'is starting' : `is ${status}`}, not waiting in the queue`, 'only runs waiting in the queue (with a queue_position) can be moved');
      }
      this.state.queue = order;
      const start = action && req.action === 'start';
      if (start) this.schedule(now);
      const to = this.state.queue.indexOf(id);
      const place = `${to + 1} of ${this.state.queue.length}`;
      this.#note(
        id,
        start
          ? to < 0 ? 'start requested: starting now' : `start requested: moved to the front (${place}); it starts when the active run ends`
          : from === to ? `queue position unchanged (${place})` : `moved in the queue to position ${place}`,
      );
      return this.#toRun(p, now);
    }, 160);
  }

  runMetrics(id: string, _signal?: AbortSignal, every = 4): Promise<RunMetrics> {
    return this.call(() => {
      const p = this.#profile(id);
      const now = Date.now();
      return history(p.loop && p.startedAt !== null ? { ...p, startedAt: loopStart(p, now), loop: false } : p, now, every);
    }, 220);
  }

  runSamples(id: string, epoch?: number): Promise<RunSamples> {
    return this.call(() => {
      const p = this.#profile(id);
      const done = Math.floor(progressAt(p, Date.now()).done);
      const e = Math.max(0, Math.min(done - 1, (epoch ?? done) - 1));
      const ds = this.state.datasets.find((d) => d.id === p.config.dataset_id) ?? specs.find((d) => d.id === p.config.dataset_id) ?? this.spec(p.config.dataset_id);
      const quality = done > 0 ? epochAt(p, e).val.map50_95 : 0;
      const fromTrain = ds.splits.val === 0;
      const pool = fromTrain ? ds.splits.train : ds.splits.val;
      const first = fromTrain ? 0 : ds.splits.train;
      const n = Math.min(16, pool);
      const samples: Sample[] = Array.from({ length: n }, (_, i) => {
        const img = image(ds, first + Math.floor((i * pool) / n));
        return {
          image_id: img.id, dataset_id: ds.id, width: img.width, height: img.height, truth: img.boxes,
          pred: predictBoxes(img.boxes, img.width, img.height, quality, hash(p.id) + i * 977 + e * 13, ds.classes.length)
            .filter((b) => b.score >= 0.25)
            .map((b) => ({ ...b, name: ds.classes[b.class] ?? `class ${b.class}` })),
        };
      });
      return { epoch: e + 1, samples };
    }, 260);
  }

  runLogs(id: string, limit = 500): Promise<RunLogs> {
    return this.call(() => {
      const p = this.#profile(id);
      const notes = this.#notes.get(id) ?? [];
      const now = Date.now();
      const ds = specs.find((s) => s.id === p.config.dataset_id);
      const cloud = p.cloud ? cloudLog(p.cloud, trainEnd(p), now, ds?.name ?? p.config.dataset_id) : [];
      if (p.startedAt === null || now < p.startedAt) return { lines: sliceLogs([...cloud, ...notes].sort((a, b) => a.t.localeCompare(b.t)), limit) };
      const start = loopStart(p, now);
      const lines = startLogs(p, start, ds?.name ?? '', ds?.splits.train ?? 0);
      const done = Math.floor(progressAt(p, now).done);
      for (let e = 0; e < done; e++) lines.push(...epochLog(p, epochAt(p, e), start));
      if (p.terminal?.status === 'failed') lines.push({ t: iso(start + done * p.epochSeconds * 1000), level: 'error', message: p.terminal.error ?? 'failed' });
      return { lines: sliceLogs([...cloud, ...lines, ...notes].sort((a, b) => a.t.localeCompare(b.t)), limit) };
    }, 120);
  }

  /** Shared SSE poll-loop setup for runs, labeling, and benchmark streams. */
  #pollStream(enabled: boolean, intervalMs: number, onConn: ((s: 'open' | 'reconnecting') => void) | undefined, subscribe: () => () => void, initial: () => void, tick: (now: number) => void): () => void {
    if (this.scenario === 'loading' || this.scenario === 'error' || !enabled) {
      if (this.scenario === 'error') setTimeout(() => onConn?.('reconnecting'), 500);
      return () => {};
    }
    const unsub = subscribe();
    const t0 = setTimeout(() => { onConn?.('open'); try { initial(); } catch { /* Deleted meanwhile. */ } }, 30);
    let dropped = false;
    const timer = setInterval(() => {
      if (this.scenario === 'stale' && Date.now() - this.state.t0 > STALE_AFTER) {
        if (!dropped) onConn?.('reconnecting');
        dropped = true;
        return;
      }
      tick(Date.now());
    }, intervalMs);
    return () => { clearTimeout(t0); clearInterval(timer); unsub(); };
  }

  runEvents(id: string, h: RunEventHandlers): () => void {
    const p = this.state.runs.find((r) => r.id === id);
    if (!p && this.scenario !== 'loading' && this.scenario !== 'error') return () => {};
    const ds = p ? specs.find((s) => s.id === p.config.dataset_id) : undefined;
    const place = () => { const i = this.state.queue.indexOf(id); return i < 0 ? null : { position: i + 1, waiting: this.state.queue.length }; };
    const cloudKey = (c: RunCloud) => JSON.stringify([c.phase, c.instance_id, c.deadline, c.synced]);
    const now0 = Date.now();
    let last = p ? progressAt(p, now0) : { done: 0, status: 'queued' as const };
    let [lastPlace, lastStart, lastStep, lastEpoch, lastCloud, cloudSent] = [
      JSON.stringify(place()), p ? loopStart(p, now0) : 0, p ? Math.floor(last.done * p.stepsPerEpoch) : 0,
      Math.floor(last.done), p?.cloud ? cloudOf({ ...p, cloud: p.cloud }, now0) : null, now0,
    ];
    return this.#pollStream(!!p, 100, (s) => h.connection?.(s), () => this.#hub.subscribe(id, h), () => h.status?.({ status: last.status, error: p!.terminal?.error ?? null }), (now) => {
      this.schedule(now);
      const q = place(), qk = JSON.stringify(q);
      if (qk !== lastPlace) { lastPlace = qk; if (q) h.queue?.(q); }
      const cur = progressAt(p!, now), start = loopStart(p!, now);
      if (p!.loop && p!.startedAt !== null && start !== lastStart) {
        [lastStart, lastStep, lastEpoch] = [start, -1, 0];
        h.status?.({ status: 'running', error: null });
        for (const l of startLogs(p!, start, ds?.name ?? p!.config.dataset_id, ds?.splits.train ?? 0)) h.log?.(l);
        h.reconnect?.();
      }
      if (cur.status === 'running') { const step = Math.floor(cur.done * p!.stepsPerEpoch); if (step !== lastStep) { lastStep = step; h.step?.(stepAt(p!, step)); } }
      if (cur.status !== 'queued') {
        const ep = Math.floor(cur.done);
        while (lastEpoch < ep) { const e = epochAt(p!, lastEpoch++); h.epoch?.(e); for (const l of epochLog(p!, e, start)) h.log?.(l); }
      }
      if (p!.cloud && lastCloud) {
        const c = cloudOf({ ...p!, cloud: p!.cloud }, now);
        const moved = c.progress?.done_bytes !== lastCloud.progress?.done_bytes && now - cloudSent >= 1000;
        const billed = c.cost_usd !== lastCloud.cost_usd && now - cloudSent >= 60_000;
        if (cloudKey(c) !== cloudKey(lastCloud) || moved || billed) { lastCloud = c; cloudSent = now; h.cloud?.(c); }
      }
      if (cur.status !== last.status) h.status?.({ status: cur.status, error: p!.terminal?.error ?? null, ...(p!.terminal?.errorCode ? { error_code: p!.terminal.errorCode } : {}) });
      if (cur.status === 'stopped' && last.status !== 'stopped') h.log?.({ t: iso(now), level: 'warn', message: `stopped by user at epoch ${Math.floor(cur.done) + 1}; last checkpoint kept` });
      last = cur;
    });
  }

  // ---------- agent labeling ----------
  #lbl = <T>(path: string, fn: (l: typeof this.state.label, now: number) => T | Promise<T>, latency?: number): Promise<T> =>
    this.featureCall(this.labeling(), path, 'Agent labeling needs a real server.', 'Start folo serve without --mock to label images.', () => fn(this.state.label, Date.now()), latency);

  labelAgents(): Promise<LabelAgent[]> { return this.#lbl('GET /api/label/agents', () => mockAgents(this.scenario === 'all-agents'), 80); }
  labelJobs(): Promise<LabelJob[]> { return this.#lbl('GET /api/label/jobs', (l, t) => l.jobs(t)); }
  labelJob(id: string): Promise<LabelJob> { return this.#lbl(`GET /api/label/jobs/${id}`, (l, t) => l.job(id, t)); }
  createLabelJob(body: CreateLabelJob, signal?: AbortSignal): Promise<LabelJob> {
    if (signal?.aborted) return Promise.reject(new DOMException('Request aborted.', 'AbortError'));
    return this.#lbl('POST /api/label/jobs', (l, t) => {
      if (signal?.aborted) throw new DOMException('Request aborted.', 'AbortError');
      return l.create(body, t);
    }, 300);
  }
  updateLabelJob(id: string, body: UpdateLabelJob): Promise<LabelJob> { return this.#lbl(`PUT /api/label/jobs/${id}`, (l, t) => l.update(id, body, t)); }
  deleteLabelJob(id: string): Promise<void> { return this.#lbl(`DELETE /api/label/jobs/${id}`, (l, t) => l.delete(id, t)); }
  labelImages(jobId: string, q: LabelImagesQuery = {}): Promise<LabelImagePage> { return this.#lbl(`GET /api/label/jobs/${jobId}/images`, (l, t) => l.images(jobId, q, t), 90); }
  importLabelImages(jobId: string, path: string): Promise<LabelImagesAdded> { return this.#lbl(`POST /api/label/jobs/${jobId}/images`, (l, t) => l.importPath(jobId, path, t), 500); }
  updateLabelImage(jobId: string, imageId: string, boxes: Box[], expect?: string): Promise<LabelImage> { return this.#lbl(`PUT /api/label/jobs/${jobId}/images/${imageId}`, (l, t) => l.updateImage(jobId, imageId, boxes, t, expect)); }
  reviewLabelImage(jobId: string, imageId: string, reviewed: boolean, expect?: string): Promise<LabelImage> { return this.#lbl(`PUT /api/label/jobs/${jobId}/images/${imageId}`, (l, t) => l.reviewImage(jobId, imageId, reviewed, t, expect)); }
  deleteLabelImage(jobId: string, imageId: string): Promise<void> { return this.#lbl(`DELETE /api/label/jobs/${jobId}/images/${imageId}`, (l, t) => l.deleteImage(jobId, imageId, t)); }
  startLabeling(jobId: string, body: StartLabeling): Promise<LabelJob> { return this.#lbl(`POST /api/label/jobs/${jobId}/start`, (l, t) => l.start(jobId, body, t), 200); }
  stopLabeling(jobId: string): Promise<LabelJob> { return this.#lbl(`POST /api/label/jobs/${jobId}/stop`, (l, t) => l.stop(jobId, t)); }
  labelLogs(jobId: string, limit = 500): Promise<{ lines: LogLine[] }> { return this.#lbl(`GET /api/label/jobs/${jobId}/logs`, (l, t) => l.logs(jobId, limit, t), 120); }
  async labelImageUrl(jobId: string, imageId: string, thumb?: number): Promise<string> { return this.state.label.imageUrl(jobId, imageId, thumb); }

  addLabelImages(jobId: string, files: File[], onprogress?: (p: UploadProgress) => void, meta?: readonly UploadImageMeta[], signal?: AbortSignal): Promise<LabelImagesAdded> {
    if (signal?.aborted) return Promise.reject(new DOMException('Upload aborted.', 'AbortError'));
    return this.#lbl(`POST /api/label/jobs/${jobId}/images`, async (l) => {
      const resolved = resolveUploadMeta(files, meta, badBody);
      const send = async (chunk: File[], offset: number) => {
        if (signal?.aborted) throw new DOMException('Upload aborted.', 'AbortError');
        const chunkMeta = sliceChunkMeta(chunk, offset, resolved);
        const part = await l.upload(jobId, chunk, Date.now(), chunkMeta);
        if (this.latency > 0) await sleep(this.latency * 2);
        if (signal?.aborted) throw new DOMException('Upload aborted.', 'AbortError');
        return part;
      };
      return (await uploadInChunks(files, send, onprogress, resolved, { makeError: badBody }, signal)) ?? { added: [], skipped: [], job: l.job(jobId, Date.now()) };
    });
  }

  previewLabelDataset(jobId: string, body: LabelDatasetRequest, signal?: AbortSignal): Promise<LabelSplitSummary> {
    if (signal?.aborted) return Promise.reject(new DOMException('Request aborted.', 'AbortError'));
    return this.#lbl(`POST /api/label/jobs/${jobId}/dataset/preview`, (l, t) => l.previewDataset(jobId, body, t), 120);
  }

  createLabelDataset(jobId: string, body: LabelDatasetRequest, signal?: AbortSignal): Promise<Dataset> {
    if (signal?.aborted) return Promise.reject(new DOMException('Request aborted.', 'AbortError'));
    return this.#lbl(`POST /api/label/jobs/${jobId}/dataset`, (l, t) => {
      if (signal?.aborted) throw new DOMException('Request aborted.', 'AbortError');
      const spec = l.dataset(jobId, body, this.state.datasets.map((d) => d.name), t);
      this.state.datasets.unshift(spec);
      l.announce(jobId, t);
      return toDataset(spec, this.state.t0, true);
    }, 700);
  }

  labelEvents(jobId: string, h: LabelEventHandlers): () => void {
    return this.#pollStream(this.labeling(), 250, (s) => h.connection?.(s), () => this.state.label.subscribe(jobId, h), () => h.job?.(this.state.label.job(jobId, Date.now())), (now) => this.state.label.tick(jobId, now));
  }

  // ---------- vision benchmarks ----------
  #benchState(): MockBench {
    if (!this.#benchSeeded) {
      this.#benchSeeded = true;
      if (this.scenario !== 'empty') seedBenches(this.state.bench, this.state.t0, { loopAtGen0: this.scenario === 'bench-loop-gen0', failedOnly: this.scenario === 'bench-failed-only' });
    }
    return this.state.bench;
  }
  #bn = <T>(path: string, fn: (b: MockBench, now: number) => T | Promise<T>, latency?: number): Promise<T> =>
    this.featureCall(this.benching(), path, 'Vision benchmarks need a real server.', 'Start folo serve without --mock to make benchmarks.', () => fn(this.#benchState(), Date.now()), latency);

  benchCatalog(): Promise<BenchCatalog> { return this.#bn('GET /api/bench/catalog', (b) => b.catalog(), 60); }
  benches(): Promise<Bench[]> { return this.#bn('GET /api/bench/benchmarks', (b, t) => b.list(t)); }
  bench(id: string): Promise<Bench> { return this.#bn(`GET /api/bench/benchmarks/${id}`, (b, t) => b.get(id, t)); }
  createBench(body: CreateBench): Promise<Bench> { return this.#bn('POST /api/bench/benchmarks', (b, t) => b.create(body, t), 600); }
  updateBench(id: string, body: UpdateBench): Promise<Bench> { return this.#bn(`PUT /api/bench/benchmarks/${id}`, (b, t) => b.update(id, body, t)); }
  deleteBench(id: string): Promise<void> { return this.#bn(`DELETE /api/bench/benchmarks/${id}`, (b, t) => b.delete(id, t)); }
  benchImages(id: string, q: BenchImagesQuery = {}): Promise<BenchImagePage> { return this.#bn(`GET /api/bench/benchmarks/${id}/images`, (b, t) => b.images(id, q, t), 90); }
  async benchImageUrl(id: string, imageId: string, opts: BenchImageOptions = {}): Promise<string> { return this.#benchState().imageUrl(id, imageId, opts); }
  benchEntries(id: string): Promise<BenchEntry[]> { return this.#bn(`GET /api/bench/benchmarks/${id}/entries`, (b, t) => b.entries(id, t)); }
  startBenchEntry(id: string, body: StartBenchEntry): Promise<BenchEntry> { return this.#bn(`POST /api/bench/benchmarks/${id}/entries`, (b, t) => b.start(id, body, t), body.contestant.kind === 'external' ? 900 : 250); }
  benchEntry(id: string, entryId: string): Promise<BenchEntry> { return this.#bn(`GET /api/bench/benchmarks/${id}/entries/${entryId}`, (b, t) => b.entry(id, entryId, t)); }
  benchResult(id: string, entryId: string): Promise<BenchResult> { return this.#bn(`GET /api/bench/benchmarks/${id}/entries/${entryId}/result`, (b, t) => b.result(id, entryId, t), 160); }
  benchEntryImages(id: string, entryId: string, q: BenchEntryImagesQuery = {}): Promise<BenchEntryImagePage> { return this.#bn(`GET /api/bench/benchmarks/${id}/entries/${entryId}/images`, (b, t) => b.entryImages(id, entryId, q, t), 160); }
  stopBenchEntry(id: string, entryId: string): Promise<BenchEntry> { return this.#bn(`POST /api/bench/benchmarks/${id}/entries/${entryId}/stop`, (b, t) => b.stopEntry(id, entryId, t)); }
  sendBenchPredictions(id: string, entryId: string, predictions: BenchPrediction[]): Promise<BenchEntry> { return this.#bn(`POST /api/bench/benchmarks/${id}/entries/${entryId}/predictions`, (b, t) => b.sendPredictions(id, entryId, predictions, t), 300); }
  finishBenchEntry(id: string, entryId: string): Promise<BenchEntry> { return this.#bn(`POST /api/bench/benchmarks/${id}/entries/${entryId}/finish`, (b, t) => b.finishEntry(id, entryId, t), 600); }
  deleteBenchEntry(id: string, entryId: string): Promise<void> { return this.#bn(`DELETE /api/bench/benchmarks/${id}/entries/${entryId}`, (b, t) => b.deleteEntry(id, entryId, t)); }
  benchLoops(id: string): Promise<BenchLoop[]> { return this.#bn(`GET /api/bench/benchmarks/${id}/loops`, (b, t) => b.loops(id, t)); }
  startBenchLoop(id: string, body: StartBenchLoop): Promise<BenchLoop> { return this.#bn(`POST /api/bench/benchmarks/${id}/loops`, (b, t) => b.startLoop(id, body, t), 300); }
  benchLoop(id: string, loopId: string): Promise<BenchLoop> { return this.#bn(`GET /api/bench/benchmarks/${id}/loops/${loopId}`, (b, t) => b.loop(id, loopId, t)); }
  stopBenchLoop(id: string, loopId: string): Promise<BenchLoop> { return this.#bn(`POST /api/bench/benchmarks/${id}/loops/${loopId}/stop`, (b, t) => b.stopLoop(id, loopId, t)); }
  deleteBenchLoop(id: string, loopId: string): Promise<void> { return this.#bn(`DELETE /api/bench/benchmarks/${id}/loops/${loopId}`, (b, t) => b.deleteLoop(id, loopId, t)); }
  designBench(id: string, body: DesignBench): Promise<BenchDesign> {
    return this.#bn(`POST /api/bench/benchmarks/${id}/design`, async (b, t) => {
      b.design(id, body, t);
      if (this.latency > 0) await sleep(this.scenario === 'bench-agent-fails' ? 2200 : 3800);
      return b.design(id, body, Date.now());
    }, 80);
  }
  benchEvents(id: string, h: BenchEventHandlers): () => void {
    return this.#pollStream(this.benching() && this.scenario !== 'no-throughput', 250, (s) => h.connection?.(s), () => this.#benchState().subscribe(id, h), () => h.bench?.(this.#benchState().get(id, Date.now())), (now) => this.#benchState().tick(id, now));
  }

  // ---------- world models ----------
  #w = <T>(path: string, fn: (w: typeof this.state.world, now: number) => T, latency?: number): Promise<T> =>
    this.featureCall(this.worldOn(), path, 'World models are not enabled on this server.', 'Upgrade folo serve to a build with world_models support.', () => fn(this.state.world, Date.now()), latency);

  worldEnvs(): Promise<WorldEnvInfo[]> { return this.#w('GET /api/world/envs', (w) => w.envs(), 50); }
  async startWorldRl(): Promise<never> { throw new ApiError(501, 'not_implemented', 'Demo mode cannot train a policy.'); }
  worldRl(): Promise<never> { return this.startWorldRl(); }
  cancelWorldRl(): Promise<never> { return this.startWorldRl(); }
  worldDatasets(): Promise<WorldDataset[]> { return this.#w('GET /api/world/datasets', (w) => w.datasets()); }
  worldDataset(id: string): Promise<WorldDataset> { return this.#w(`GET /api/world/datasets/${id}`, (w) => w.dataset(id)); }
  registerWorldDataset(body: RegisterWorldDataset): Promise<WorldDataset> { return this.#w('POST /api/world/datasets', (w) => w.registerDataset(body), 240); }
  createSyntheticWorldDataset(body: SyntheticWorldDataset): Promise<WorldDataset> { return this.#w('POST /api/world/datasets/synthetic', (w) => w.createSyntheticDataset(body), 350); }
  deleteWorldDataset(id: string): Promise<void> { return this.#w(`DELETE /api/world/datasets/${id}`, (w) => w.deleteDataset(id)); }
  worldDatasetEpisodes(id: string, q: WorldEpisodesQuery = {}): Promise<WorldEpisodePage> { return this.#w(`GET /api/world/datasets/${id}/episodes`, (w) => w.datasetEpisodes(id, q), 70); }
  worldEpisode(datasetId: string, episodeId: string): Promise<WorldEpisodeDetail> { return this.#w(`GET /api/world/datasets/${datasetId}/episodes/${episodeId}`, (w) => w.episode(datasetId, episodeId), 70); }
  async worldFrameUrl(url: string): Promise<string> { return this.state.world.frameUrl(url); }
  worldRuns(): Promise<WorldRun[]> { return this.#w('GET /api/world/runs', (w, t) => w.runs(t)); }
  worldRun(id: string): Promise<WorldRun> { return this.#w(`GET /api/world/runs/${id}`, (w, t) => w.run(id, t)); }
  createWorldRun(body: CreateWorldRun): Promise<WorldRun> {
    return this.#w('POST /api/world/runs', (w, now) => {
      let cloud: RunCloud | null = null;
      if (body.compute && this.state.cloudOn) {
        const { conn, offer, hours } = this.#cloudTarget(body.compute, body.device?.trim() || 'auto', true, 'world run');
        const provisions = PROVIDERS.find((x) => x.id === conn.provider)?.provisions ?? false;
        cloud = {
          connection_id: conn.id, provider: conn.provider, offer: structuredClone(offer),
          instance_id: provisions ? shortId('ci', `${conn.id}:${offer.id}:${now}`) : null, phase: 'training', progress: null,
          max_hours: hours, deadline: iso(now + hours * 3_600_000), cost_usd: offer.price_per_hour === null ? null : 0, synced: iso(now),
        };
      }
      return w.createRun(body, now, cloud);
    }, 260);
  }
  stopWorldRun(id: string): Promise<WorldRun> { return this.#w(`POST /api/world/runs/${id}/stop`, (w, t) => w.stopRun(id, t)); }
  deleteWorldRun(id: string): Promise<void> { return this.#w(`DELETE /api/world/runs/${id}`, (w, t) => w.deleteRun(id, t)); }
  worldRunMetrics(id: string): Promise<WorldRunMetrics> { return this.#w(`GET /api/world/runs/${id}/metrics`, (w, t) => w.runMetrics(id, t), 120); }
  worldRunSamples(id: string): Promise<WorldRunSamples> { return this.#w(`GET /api/world/runs/${id}/samples`, (w, t) => w.runSamples(id, t), 120); }
  worldRunEvents(id: string, h: WorldEventHandlers): () => void {
    return this.#pollStream(
      this.worldOn() && this.scenario !== 'no-throughput', 300, (s) => h.connection?.(s), () => this.state.world.subscribeRun(id, h),
      () => { const r = this.state.world.run(id, Date.now()); h.status?.({ status: r.status, error: r.error, steps_per_epoch: r.steps_per_epoch, epochs: r.epochs }); },
      (now) => this.state.world.tickRun(id, now),
    );
  }
  worldModels(): Promise<WorldModel[]> { return this.#w('GET /api/world/models', (w, t) => w.models(t)); }
  worldModel(id: string): Promise<WorldModel> { return this.#w(`GET /api/world/models/${id}`, (w, t) => w.model(id, t)); }
  evalWorldModel(id: string, body: WorldEvalRequest = {}): Promise<WorldEvalReport> { return this.#w(`POST /api/world/models/${id}/eval`, (w) => w.evalModel(id, body), 260); }
  exportWorldModel(id: string, body: WorldExportSpec): Promise<WorldExportResult> { return this.#w(`POST /api/world/models/${id}/export`, (w) => w.exportModel(id, body), 300); }
  worldModelWeights(id: string): Promise<ArrayBuffer> { return Promise.reject(notImpl(`Demo world model ${id} has no binary weights file.`, 'Connect to a live folo serve instance to run world models in the browser.')); }
  worldModelWeightsUrl(id: string): string { return `/api/world/models/${encodeURIComponent(id)}/weights`; }
  deleteWorldModel(id: string): Promise<void> { return this.#w(`DELETE /api/world/models/${id}`, (w, t) => w.deleteModel(id, t)); }
  createWorldSession(body: CreateWorldSession): Promise<WorldSession> { return this.#w('POST /api/world/sessions', (w, t) => w.createSession(body, t), 120); }
  worldSession(id: string): Promise<WorldSession> { return this.#w(`GET /api/world/sessions/${id}`, (w) => w.session(id)); }
  stepWorldSession(id: string, body: WorldStepRequest): Promise<WorldStepResponse> { return this.#w(`POST /api/world/sessions/${id}/step`, (w) => w.stepSession(id, body), 35); }
  resetWorldSession(id: string, body: WorldResetRequest = {}): Promise<WorldSession> { return this.#w(`POST /api/world/sessions/${id}/reset`, (w) => w.resetSession(id, body), 80); }
  rolloutWorldSession(id: string, body: WorldRolloutRequest): Promise<WorldRolloutResponse> { return this.#w(`POST /api/world/sessions/${id}/rollout`, (w) => w.rolloutSession(id, body), 120); }
  deleteWorldSession(id: string): Promise<void> { return this.#w(`DELETE /api/world/sessions/${id}`, (w) => w.deleteSession(id)); }

  // ---------- reinforcement learning ----------
  #rl = <T>(path: string, fn: (rl: typeof this.state.rl, now: number) => T, latency?: number): Promise<T> =>
    this.featureCall(this.rlOn(), path, 'Reinforcement learning is not enabled on this server.', 'Upgrade folo serve to a build with `rl` support.', () => fn(this.state.rl, Date.now()), latency);

  rlAgents(): Promise<LabelAgent[]> { return this.#rl('GET /api/rl/agents', () => mockAgents(true), 60); }
  rlBaseModels(): Promise<RlBaseModel[]> { return this.#rl('GET /api/rl/base-models', (rl) => rl.baseModels(), 80); }
  registerRlBaseModel(req: RegisterRlBaseModel): Promise<RlBaseModel> { return this.#rl('POST /api/rl/base-models', (rl, t) => rl.registerBaseModel(req, t), 160); }
  rlEnvs(params?: RlEnvsQuery): Promise<RlEnv[]> { return this.#rl('GET /api/rl/envs', (rl) => rl.envs(params), 80); }
  createRlEnv(req: CreateRlEnvRequest): Promise<RlEnv> { return this.#rl('POST /api/rl/envs', (rl, t) => rl.createEnv(req, t), 180); }
  generateRlEnvs(req: GenerateRlEnvsRequest): Promise<GenerateRlEnvsResponse> { return this.#rl('POST /api/rl/envs/generate', (rl, t) => rl.generateEnvs(req, t), 450); }
  rlEnv(id: string): Promise<RlEnv> { return this.#rl(`GET /api/rl/envs/${id}`, (rl) => rl.env(id), 60); }
  deleteRlEnv(id: string): Promise<void> { return this.#rl(`DELETE /api/rl/envs/${id}`, (rl) => rl.deleteEnv(id)); }
  rlEnvPreviewUrl(id: string, seed?: number, step?: number): string { return this.state.rl.previewUrl(id, seed, step); }
  rlRuns(): Promise<RlRun[]> { return this.#rl('GET /api/rl/runs', (rl, t) => rl.runs(t), 80); }
  createRlRun(cfg: RlRunConfig): Promise<RlRun> { return this.#rl('POST /api/rl/runs', (rl, t) => rl.createRun(cfg, t), 200); }
  rlRun(id: string): Promise<RlRun> { return this.#rl(`GET /api/rl/runs/${id}`, (rl, t) => rl.run(id, t), 60); }
  stopRlRun(id: string): Promise<RlRun> { return this.#rl(`POST /api/rl/runs/${id}/stop`, (rl, t) => rl.stopRun(id, t), 120); }
  deleteRlRun(id: string): Promise<void> { return this.#rl(`DELETE /api/rl/runs/${id}`, (rl, t) => rl.deleteRun(id, t)); }
  rlRunMetrics(id: string): Promise<RlRunMetrics> { return this.#rl(`GET /api/rl/runs/${id}/metrics`, (rl, t) => rl.runMetrics(id, t), 80); }
  rlRunEvents(id: string, h: RlEventHandlers): () => void {
    const interval = this.latency === 0 ? 25 : 150;
    return this.#pollStream(
      this.rlOn() && this.scenario !== 'no-throughput', interval, (s) => h.connection?.(s), () => this.state.rl.subscribeRun(id, h),
      () => {
        const r = this.state.rl.run(id, Date.now());
        h.phase?.({ phase: r.phase, detail: r.phase_detail ?? null, transfer: r.transfer ?? null });
      },
      (now) => this.state.rl.tickRun(id, now),
    );
  }
  rlPolicies(): Promise<RlPolicy[]> { return this.#rl('GET /api/rl/policies', (rl) => rl.policies(), 80); }
  deleteRlPolicy(id: string): Promise<void> { return this.#rl(`DELETE /api/rl/policies/${id}`, (rl) => rl.deletePolicy(id)); }
  rlPolicyWeightsUrl(id: string): string { return `/api/rl/policies/${encodeURIComponent(id)}/weights`; }

  // ---------- inference ----------
  modelWeightsTag(_id: string, _signal?: AbortSignal, _format?: WeightsFormat): Promise<string | null> { return Promise.resolve(null); }
  modelWeights(id: string, _signal?: AbortSignal, _format?: WeightsFormat): Promise<ArrayBuffer> { return Promise.reject(notImpl(`Demo model ${id} has no weights file.`)); }
  predict(input: PredictInput, opts: PredictOptions): Promise<Prediction> { return this.#predict(input, opts, true); }
  predictInPage(input: PredictInput, opts: PredictOptions): Promise<Prediction> { return this.#predict(input, opts, false); }

  profileModel(id: string, body: InferenceProfileRequest = {}): Promise<InferenceProfileReport> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute(`POST /api/models/${id}/profile`);
      const budget = body.budget_ms ?? null;
      if (budget !== null && (!Number.isFinite(budget) || budget <= 0)) throw badBody('field `budget_ms`: must be finite and > 0');
      if (body.override_preset != null && !['fast', 'balanced', 'accurate'].includes(body.override_preset))
        throw badBody('field `override_preset`: expected fast, balanced, or accurate');
      if (body.task != null && !['predict', 'val'].includes(body.task))
        throw badBody('field `task`: expected predict or val');
      if (body.imgsz !== undefined && (!Number.isInteger(body.imgsz) || body.imgsz < 32 || body.imgsz > 2048 || body.imgsz % 32 !== 0))
        throw badBody(`field \`imgsz\`: must be a multiple of 32 in 32..=2048, got ${body.imgsz}`);
      if (body.conf !== undefined && (!Number.isFinite(body.conf) || body.conf < 0 || body.conf > 1))
        throw badBody(`field \`conf\`: must be in 0..=1, got ${body.conf}`);
      if (body.max_det !== undefined && (!Number.isInteger(body.max_det) || body.max_det < 1 || body.max_det > 3000))
        throw badBody(`field \`max_det\`: must be in 1..=3000, got ${body.max_det}`);
      if (body.warmup !== undefined && (!Number.isInteger(body.warmup) || body.warmup < 0 || body.warmup > 20))
        throw badBody(`field \`warmup\`: must be at most 20, got ${body.warmup}`);
      if (body.repeats !== undefined && (!Number.isInteger(body.repeats) || body.repeats < 1 || body.repeats > 100))
        throw badBody(`field \`repeats\`: must be in 1..=100, got ${body.repeats}`);
      const hasDs = body.dataset_id !== undefined, hasIm = body.image_id !== undefined;
      if (hasDs !== hasIm || (hasDs && (!body.dataset_id!.trim() || !body.image_id!.trim())))
        throw badBody('field `dataset_id`: dataset_id and image_id must both be non-empty when profiling on a dataset image');
      const task = body.task ?? 'predict';
      const model = body.imgsz === undefined ? this.findModel(id) : undefined;
      const imgsz = body.imgsz ?? model!.imgsz;
      if (!Number.isInteger(imgsz) || imgsz < 32 || imgsz > 2048 || imgsz % 32 !== 0)
        throw badBody(`field \`imgsz\`: effective imgsz must be a multiple of 32 in 32..=2048, got ${imgsz}`);
      const warmup = body.warmup ?? 5, repeats = body.repeats ?? 20;
      const pixelPasses = imgsz * imgsz * (warmup + repeats);
      if (pixelPasses > 640 * 640 * 256)
        throw badBody(`field \`repeats\`: combined profiling workload (${imgsz}x${imgsz} x ${warmup + repeats} passes) exceeds the server limit`);
      const m = model ?? this.findModel(id);
      const now = Date.now();
      const active = this.state.runs.find((p) => this.state.created.has(p.id) && !p.cloud && ['queued', 'running', 'stopping'].includes(progressAt(p, now).status));
      if (active)
        throw conflict('run_active', 'a training run is queued or running; profiling now would measure both slower', 'wait until it finishes (or stop it), then profile again');
      let width = 640, height = 480, probeSource = 'synthetic';
      if (body.dataset_id && body.image_id) {
        const img = image(this.spec(body.dataset_id), imageIndex(body.image_id));
        width = img.width; height = img.height; probeSource = 'image';
      }
      const scale = (imgsz / 640) ** 2;
      const baseInf = archInfo[m.arch].ms * scale;
      const pre = round(0.62 * Math.sqrt(scale), 2);
      const presets: PresetProfileEntry[] = (['fast', 'balanced', 'accurate'] as const).map((preset) => {
        const eff = mockEffectiveInference(m, task, { preset, imgsz, conf: body.conf, max_det: body.max_det, rect: body.rect });
        const postBase = eff.fusion === 'none' ? 0.16 : eff.refine_edges ? 0.92 : eff.score === 'none' ? 0.34 : 0.46;
        const med = round(pre + baseInf + postBase, 2);
        return {
          preset, effective: eff, median_ms: med, p90_ms: round(med * 1.07, 2), p95_ms: round(med * 1.1, 2),
          min_ms: round(med * 0.95, 2), max_ms: round(med * 1.14, 2), preprocess_ms: pre, inference_ms: round(baseInf, 2),
          postprocess_ms: round(postBase, 2), mean_detections: 4, meets_budget: budget === null ? null : med <= budget,
        };
      });
      const formatBudgetMs = (b: number) => (b >= 1 ? b.toFixed(1) : b >= 0.05 ? b.toFixed(2) : String(b));
      const sameExec = (a: PresetProfileEntry, b: PresetProfileEntry) =>
        a.effective.fusion === b.effective.fusion && a.effective.score === b.effective.score && a.effective.refine_edges === b.effective.refine_edges && a.effective.iou === b.effective.iou;
      const distinct = presets.filter((e, i) => !presets.slice(0, i).some((p) => sameExec(p, e)));
      const balDistinct = !sameExec(presets[1]!, presets[0]!);
      const accDistinct = !sameExec(presets[2]!, presets[1]!);
      let recommended: InferencePreset = 'balanced';
      let meetsBudget: boolean | null = null;
      let reason = `balanced is the checkpoint-aware default (fast ${presets[0]!.median_ms.toFixed(2)} ms, balanced ${presets[1]!.median_ms.toFixed(2)} ms, accurate ${presets[2]!.median_ms.toFixed(2)} ms); pass budget_ms to auto-select for a latency target`;
      if (budget !== null) {
        const bStr = formatBudgetMs(budget);
        if (accDistinct && presets[2]!.median_ms <= budget) {
          recommended = 'accurate'; meetsBudget = true;
          reason = `accurate meets the ${bStr} ms budget (median ${presets[2]!.median_ms.toFixed(2)} ms, p90 ${presets[2]!.p90_ms.toFixed(2)} ms)`;
        } else if (balDistinct && presets[1]!.median_ms <= budget) {
          recommended = 'balanced'; meetsBudget = true;
          reason = `balanced meets the ${bStr} ms budget (median ${presets[1]!.median_ms.toFixed(2)} ms, p90 ${presets[1]!.p90_ms.toFixed(2)} ms)`;
        } else if (presets[0]!.median_ms <= budget) {
          recommended = 'fast'; meetsBudget = true;
          reason = `fast meets the ${bStr} ms budget (median ${presets[0]!.median_ms.toFixed(2)} ms, p90 ${presets[0]!.p90_ms.toFixed(2)} ms)`;
        } else {
          const fastest = distinct.reduce((best, cur) => (cur.median_ms < best.median_ms ? cur : best), distinct[0]!);
          recommended = fastest.preset; meetsBudget = false;
          reason = `fastest measured preset (${fastest.preset}, median ${fastest.median_ms.toFixed(2)} ms) exceeds the ${bStr} ms budget`;
        }
      }
      const selected = body.override_preset ?? recommended;
      const overridden = body.override_preset != null;
      if (overridden) reason += selected === recommended ? ` (explicit override matches recommendation: ${selected})` : ` (overridden to ${selected} by explicit selection)`;
      return {
        model_id: m.id, arch: m.arch, device: 'gpu:0', precision: m.precision ?? 'f32', task,
        probe_size: { width, height }, probe_source: probeSource, warmup, repeats,
        budget_ms: budget, presets, recommended, selected, overridden, meets_budget: meetsBudget, reason,
      };
    }, 180);
  }

  async #predict(input: PredictInput, opts: PredictOptions, server: boolean): Promise<Prediction> {
    const m = (await this.models()).find((x) => x.id === opts.model_id);
    if (!m) throw new ApiError(404, 'model_not_found', `No model with id ${opts.model_id}.`);
    if (server && this.scenario === 'oom' && m.arch !== 'folo-n')
      throw new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (wgpu backend: Out of Memory)', 'lower `batch` or `imgsz`, or use a smaller `arch` (folo-n, folo-s)');
    let width: number, height: number, boxes: Scored[];
    const quality = (m.metrics?.map50_95 ?? 0.5) + 0.12;
    if (input.kind === 'dataset') {
      const s = this.spec(input.dataset_id);
      const img = image(s, imageIndex(input.image_id));
      width = img.width;
      height = img.height;
      const toModel = s.classes.map((n, i) => {
        const j = m.classes.indexOf(n);
        return j >= 0 ? j : hash(`${n}:${i}`) % Math.max(1, m.classes.length);
      });
      boxes = predictBoxes(img.boxes.map((b) => ({ ...b, class: toModel[b.class] ?? 0 })), width, height, quality, hash(input.image_id + m.id), m.classes.length);
    } else {
      ({ width, height } = await imageSize(input.file));
      boxes = inventBoxes(width, height, hash(`${input.file.size}:${width}x${height}`), m.classes.length);
    }
    if ((opts.iou ?? 0.7) > 0.8) boxes = withDuplicates(boxes, width, height, hash(m.id) ^ (width * 31 + height));
    const r = rng(hash(m.id) + width + height);
    const scale = (m.imgsz / 640) ** 2;
    const cold = server && !this.#warm.has(m.id);
    if (server) this.#warm.add(m.id);
    const inference = archInfo[m.arch].ms * scale * (1 + (r() - 0.5) * 0.08) + (cold ? 180 * scale : 0);
    const pre = 0.55 + r() * 0.35;
    const baseMaxDet = opts.max_det ?? 300;
    const finalMaxDet = opts.tile ? Math.min(baseMaxDet, opts.tile.max_det) : opts.tta ? Math.min(baseMaxDet, opts.tta.max_det ?? baseMaxDet) : baseMaxDet;
    const effective = mockEffectiveInference(m, 'predict', {
      preset: opts.preset, conf: opts.conf, iou: opts.iou, max_det: finalMaxDet, rect: opts.rect,
      fusion: opts.fusion, fusion_iou: opts.fusion_iou, score: opts.score,
      nms_kind: opts.nms_kind, iou_alpha: opts.iou_alpha, refine_edges: opts.refine_edges,
      multi_view: opts.tile ? 'sahi' : opts.tta ? 'tta' : null,
    });
    const postExtra = effective.refine_edges ? 0.72 : effective.fusion === 'sebf' ? 0.24 : 0;
    const post = 0.12 + postExtra + boxes.length * 0.004 + r() * 0.05;
    const out: PredictBox[] = boxes
      .filter((b) => b.score >= (opts.conf ?? 0.25))
      .slice(0, finalMaxDet)
      .map((b) => ({ ...b, name: m.classes[b.class] ?? `class ${b.class}` }));
    return {
      model_id: m.id, image: { width, height }, boxes: out,
      timing: { preprocess_ms: round(pre, 2), inference_ms: round(inference, 2), postprocess_ms: round(post, 2), total_ms: round(pre + inference + post, 2) },
      device: 'gpu:0', ...(cold ? { cold: true } : {}), ...(this.scenario === 'no-throughput' ? {} : { effective }),
    };
  }
}
