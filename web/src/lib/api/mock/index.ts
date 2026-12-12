// In-browser mock of the Studio API (`?mock=1`): training runs, agent labeling, vision benchmarks, and inference.
// Extends `./server` (scenarios, throughput, shared state, system, datasets, models, cloud compute).

import { ApiError, type Api, type BenchEventHandlers, type LabelEventHandlers, type RunEventHandlers, type WorldEventHandlers } from '../client';
import type {
  Bench, BenchCatalog, BenchDesign, BenchEntry, BenchEntryImagePage, BenchEntryImagesQuery, BenchImageOptions,
  BenchImagePage, BenchImagesQuery, BenchLoop, BenchPrediction, BenchResult, Box, CliCommand, CloudConnection,
  CloudOffer, CreateBench, CreateLabelJob, CreateRunOptions, CreateWorldRun, CreateWorldSession, Dataset, DesignBench,
  LabelAgent, LabelDatasetRequest, LabelImage, LabelImagePage, LabelImagesAdded, LabelImagesQuery, LabelJob, LogLine,
  PredictBox, PredictInput, PredictOptions, Prediction, QueueRequest, RegisterWorldDataset, Run, RunCloud, RunEstimate,
  RunLogs, RunMetrics, RunSamples, Sample, StartBenchEntry, StartBenchLoop, StartLabeling, SyntheticWorldDataset,
  TrainConfig, UpdateBench, UpdateLabelJob, WorldDataset, WorldEnvInfo, WorldEpisodeDetail, WorldEpisodePage,
  WorldEpisodesQuery, WorldEvalReport, WorldEvalRequest, WorldExportResult, WorldExportSpec, WorldModel,
  WorldResetRequest, WorldRolloutRequest, WorldRolloutResponse, WorldRun, WorldRunMetrics, WorldRunSamples,
  WorldSession, WorldStepRequest, WorldStepResponse,
} from '../types';
import { applyQueueMove } from '../queue';
import { uploadInChunks, type UploadProgress } from '../upload';
import { archScaleRank, isFolo2Arch } from '../../arch';
import { DEFAULT_MAX_PREEMPT_RETRIES, MAX_PREEMPT_RETRIES, validSwarmSize } from '../../cloud';
import { trainCommand } from '../../trainCli';
import { MockBench } from './bench';
import { seedBenches } from './benchData';
import { cloudLog, PROVIDERS, trainAt, type CloudTimeline } from './cloud';
import { image, imageIndex, specs, toDataset, total, type MockDatasetSpec } from './datasets';
import { mockAgents } from './label';
import { hash, rng } from './rng';
import { EventHub, hex, imageSize, inventBoxes, iso, predictBoxes, r2, round, shortId, sleep, sliceLogs, withDuplicates, type Scored } from './util';
import {
  archInfo, cloudFinish, cloudOf, DEVICE, epochAt, epochLog, history, loopStart, optimizerSteps, progressAt,
  startLogs, stepAt, toRun, trainEnd, withResolved, type RunProfile,
} from './runs';
import { MockServer, STALE_AFTER } from './server';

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

  #profile(id: string): RunProfile {
    const p = this.state.runs.find((r) => r.id === id);
    if (!p) throw new ApiError(404, 'run_not_found', `No run with id ${id}.`);
    return p;
  }

  #withWeights(c: TrainConfig): TrainConfig {
    return c.weights ? { ...c, arch: this.findModel(c.weights).arch } : c;
  }

  #refuseAmp(c: TrainConfig) {
    if (!c.amp) return;
    const caps = this.capabilities();
    if (c.device !== 'cpu' && caps.amp.available) return;
    const reason =
      c.device === 'cpu'
        ? 'mixed-precision training (amp) needs a GPU with tensor cores (f16 cooperative matrices): the run is on the CPU; train without amp (f32), or on such a GPU'
        : (caps.amp.reason ?? 'mixed-precision training (amp) is not available on this server');
    throw new ApiError(501, 'not_supported', reason, AMP_HINT);
  }

  #noDevice(device: string): ApiError {
    const gpus = this.gpus();
    return new ApiError(
      404, 'device_not_found',
      `device ${device} is not available: this machine has no such GPU; FOLO can use ${['cpu', ...gpus.map((g) => `gpu:${g.ordinal}`)].join(', ')}`,
      `this machine has ${gpus.map((g) => `gpu:${g.ordinal} (${g.name}, ${g.backend})`).join(', ')}, cpu; use device \`auto\` (the GPU when there is one) or \`cpu\``,
    );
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

  #compute(c: TrainConfig, refuse = true): { conn: CloudConnection; offer: CloudOffer; hours: number } | null {
    const want = c.compute;
    if (!want || !this.state.cloudOn) return null;
    if (isFolo2Arch(c.arch))
      throw new ApiError(400, 'invalid_config', 'folo2 architectures are not supported for cloud runs yet (train locally, or use folo-n..folo-x for cloud compute)');
    const conn = this.cloudConnection(want.connection_id);
    const width = want.swarm_size ?? 1;
    if (!validSwarmSize(width) || (width > 1 && conn.provider !== 'colab'))
      throw new ApiError(400, 'invalid_config', 'Choose between 1 and 8 GPUs on Google Colab, or one on other providers.');
    if (conn.status === 'error') throw new ApiError(422, 'cloud_auth_failed', conn.error ?? `${conn.name} rejected the credentials`, 'Check the connection in Settings › Cloud.');
    const offer = this.cloudOffersOf(conn).find((o) => o.id === want.offer_id);
    if (!offer) throw new ApiError(404, 'offer_not_found', `${conn.name} has no offer '${want.offer_id}' (any more)`, 'List its offers again: GET /api/cloud/connections/{id}/offers.');
    const hours = want.max_hours ?? 12;
    if (!(hours >= 0.25 && hours <= 720)) throw new ApiError(400, 'invalid_config', `\`compute.max_hours\` must be from 0.25 to 720 hours, not ${hours}`);
    if (c.device !== 'auto') throw new ApiError(400, 'invalid_config', `\`device\` must be \`auto\` for a cloud run (the worker picks its GPU), not \`${c.device}\``);
    if (refuse && offer.availability === 'none')
      throw new ApiError(409, 'cloud_refused', `${conn.name} has no ${offer.gpu} (${offer.detail ?? offer.id}) available right now`, 'Pick another GPU, or try again later.');
    return { conn, offer, hours };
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

  runs(): Promise<Run[]> {
    return this.call(() => {
      const now = Date.now();
      return this.state.runs.map((p) => this.#toRun(p, now)).sort((a, b) => b.created.localeCompare(a.created));
    });
  }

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
      if ([...body.name].length > 64) throw new ApiError(400, 'invalid_config', 'name: must be at most 64 characters');
      const maxPreemptRetries = opts?.max_preempt_retries;
      if (maxPreemptRetries !== undefined) {
        if (!body.compute) throw new ApiError(400, 'invalid_config', 'max_preempt_retries is only valid for cloud runs (set `compute` alongside it)');
        if (!Number.isInteger(maxPreemptRetries) || maxPreemptRetries < 0 || maxPreemptRetries > MAX_PREEMPT_RETRIES)
          throw new ApiError(400, 'invalid_config', `max_preempt_retries must be in 0..=${MAX_PREEMPT_RETRIES}, got ${maxPreemptRetries}`);
      }
      const c = this.#withWeights(body);
      const cloud = this.#compute(c);
      if (cloud) return this.#createCloudRun(c, ds, cloud, maxPreemptRetries);
      if (this.scenario === 'gpu-unplugged' && c.device === 'gpu:1') this.state.unplugged = true;
      const gpu = /^gpu:(\d+)$/.exec(c.device);
      if (gpu && !this.gpus().some((g) => g.ordinal === Number(gpu[1]))) throw this.#noDevice(c.device);
      if (c.head !== undefined && c.head !== 'o2m' && c.head !== 'o2o')
        throw new ApiError(400, 'invalid_body', `field \`head\`: unknown variant \`${String(c.head)}\`, expected \`o2m\` or \`o2o\``);
      if (c.amp && this.scenario === 'amp-refused') this.state.ampRefused = true;
      this.#refuseAmp(c);
      const now = Date.now();
      const id = shortId('run', c.name + now + this.state.nextId++);
      const p = this.#makeProfile(c, ds, id, now, { startedAt: null, device: c.device === 'cpu' ? 'cpu (AMD Ryzen 9 7950X)' : DEVICE });
      this.state.runs.unshift(p);
      this.state.created.add(p.id);
      this.state.queue.push(p.id);
      this.schedule(now);
      return this.#toRun(p, now);
    }, 300);
  }

  estimateRun(body: TrainConfig): Promise<RunEstimate> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute('POST /api/runs/estimate');
      const ds = this.spec(body.dataset_id);
      const gpu = /^gpu:(\d+)$/.exec(body.device);
      if (gpu && !this.gpus().some((g) => g.ordinal === Number(gpu[1]))) throw this.#noDevice(body.device);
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

  resumeRun(id: string): Promise<Run> {
    return this.call(() => {
      this.#profile(id);
      throw new ApiError(501, 'not_implemented', 'Resuming runs needs a real server.', 'Start folo serve without --mock to resume from checkpoints.');
    }, 200);
  }

  stopRun(id: string): Promise<Run> {
    return this.call(() => {
      const p = this.#profile(id);
      const now = Date.now();
      const { done, status } = progressAt(p, now);
      if (status !== 'running' && status !== 'queued')
        throw new ApiError(409, 'run_not_running', `Run ${p.name} is ${status}; only queued or running runs can be stopped.`);
      if (p.cloud) {
        p.cloud.endAt = Math.min(now, trainEnd(p));
        const end = cloudFinish({ ...p, cloud: p.cloud });
        if (status === 'queued') {
          p.startedAt = null;
          p.neverStarted = true;
        }
        p.terminal = { status: 'stopped', atEpoch: done, at: end, stoppingUntil: end };
        return this.#toRun(p, now);
      }
      const waiting = status === 'queued';
      this.state.queue = this.state.queue.filter((x) => x !== p.id);
      p.startedAt = loopStart(p, now);
      p.loop = false;
      p.neverStarted = waiting;
      p.terminal = waiting ? { status: 'stopped', atEpoch: 0, at: now } : { status: 'stopped', atEpoch: done, at: now + 1200, stoppingUntil: now + 1200 };
      return this.#toRun(p, now);
    });
  }

  deleteRun(id: string): Promise<void> {
    return this.call(() => {
      const p = this.#profile(id);
      const status = progressAt(p, Date.now()).status;
      if (!(status === 'queued' && !p.cloud) && ['queued', 'running', 'stopping'].includes(status))
        throw new ApiError(409, 'run_active', `Run ${p.name} is ${status}.`, 'Stop it first.');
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
  #pollStream(
    enabled: boolean,
    intervalMs: number,
    onConn: ((s: 'open' | 'reconnecting') => void) | undefined,
    subscribe: () => () => void,
    initial: () => void,
    tick: (now: number) => void,
  ): () => void {
    if (this.scenario === 'loading' || this.scenario === 'error' || !enabled) {
      if (this.scenario === 'error') setTimeout(() => onConn?.('reconnecting'), 500);
      return () => {};
    }
    const unsub = subscribe();
    const t0 = setTimeout(() => {
      onConn?.('open');
      try {
        initial();
      } catch {
        // Deleted meanwhile.
      }
    }, 30);
    let dropped = false;
    const timer = setInterval(() => {
      if (this.scenario === 'stale' && Date.now() - this.state.t0 > STALE_AFTER) {
        if (!dropped) onConn?.('reconnecting');
        dropped = true;
        return;
      }
      tick(Date.now());
    }, intervalMs);
    return () => {
      clearTimeout(t0);
      clearInterval(timer);
      unsub();
    };
  }

  runEvents(id: string, h: RunEventHandlers): () => void {
    const p = this.state.runs.find((r) => r.id === id);
    if (!p && this.scenario !== 'loading' && this.scenario !== 'error') return () => {};
    const ds = p ? specs.find((s) => s.id === p.config.dataset_id) : undefined;
    const place = () => {
      const i = this.state.queue.indexOf(id);
      return i < 0 ? null : { position: i + 1, waiting: this.state.queue.length };
    };
    const cloudKey = (c: RunCloud) => JSON.stringify([c.phase, c.instance_id, c.deadline, c.synced]);
    let lastPlace = JSON.stringify(place());
    let last = p ? progressAt(p, Date.now()) : { done: 0, status: 'queued' as const };
    let lastStart = p ? loopStart(p, Date.now()) : 0;
    let lastStep = p ? Math.floor(last.done * p.stepsPerEpoch) : 0;
    let lastEpoch = Math.floor(last.done);
    let lastCloud = p?.cloud ? cloudOf({ ...p, cloud: p.cloud }, Date.now()) : null;
    let cloudSent = Date.now();
    return this.#pollStream(
      !!p,
      100,
      (s) => h.connection?.(s),
      () => this.#hub.subscribe(id, h),
      () => h.status?.({ status: last.status, error: p!.terminal?.error ?? null }),
      (now) => {
        this.schedule(now);
        const q = place();
        if (JSON.stringify(q) !== lastPlace) {
          lastPlace = JSON.stringify(q);
          if (q) h.queue?.(q);
        }
        const cur = progressAt(p!, now);
        const start = loopStart(p!, now);
        if (p!.loop && p!.startedAt !== null && start !== lastStart) {
          lastStart = start;
          lastStep = -1;
          lastEpoch = 0;
          h.status?.({ status: 'running', error: null });
          for (const l of startLogs(p!, start, ds?.name ?? p!.config.dataset_id, ds?.splits.train ?? 0)) h.log?.(l);
          h.reconnect?.();
        }
        if (cur.status === 'running') {
          const step = Math.floor(cur.done * p!.stepsPerEpoch);
          if (step !== lastStep) {
            lastStep = step;
            h.step?.(stepAt(p!, step));
          }
        }
        if (cur.status !== 'queued') {
          const ep = Math.floor(cur.done);
          while (lastEpoch < ep) {
            const e = epochAt(p!, lastEpoch++);
            h.epoch?.(e);
            for (const l of epochLog(p!, e, start)) h.log?.(l);
          }
        }
        if (p!.cloud && lastCloud) {
          const c = cloudOf({ ...p!, cloud: p!.cloud }, now);
          const moved = c.progress?.done_bytes !== lastCloud.progress?.done_bytes && now - cloudSent >= 1000;
          const billed = c.cost_usd !== lastCloud.cost_usd && now - cloudSent >= 60_000;
          if (cloudKey(c) !== cloudKey(lastCloud) || moved || billed) {
            lastCloud = c;
            cloudSent = now;
            h.cloud?.(c);
          }
        }
        if (cur.status !== last.status)
          h.status?.({ status: cur.status, error: p!.terminal?.error ?? null, ...(p!.terminal?.errorCode ? { error_code: p!.terminal.errorCode } : {}) });
        if (cur.status === 'stopped' && last.status !== 'stopped')
          h.log?.({ t: iso(now), level: 'warn', message: `stopped by user at epoch ${Math.floor(cur.done) + 1}; last checkpoint kept` });
        last = cur;
      },
    );
  }

  // ---------- agent labeling ----------

  async #labelCall<T>(path: string, fn: () => T | Promise<T>, latency?: number): Promise<T> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute(path);
      if (!this.labeling()) throw new ApiError(501, 'not_implemented', 'Agent labeling needs a real server.', 'Start folo serve without --mock to label images.');
      return fn();
    }, latency);
  }

  labelAgents(): Promise<LabelAgent[]> { return this.#labelCall('GET /api/label/agents', () => mockAgents(this.scenario === 'all-agents'), 80); }
  labelJobs(): Promise<LabelJob[]> { return this.#labelCall('GET /api/label/jobs', () => this.state.label.jobs(Date.now())); }
  labelJob(id: string): Promise<LabelJob> { return this.#labelCall(`GET /api/label/jobs/${id}`, () => this.state.label.job(id, Date.now())); }
  createLabelJob(body: CreateLabelJob): Promise<LabelJob> { return this.#labelCall('POST /api/label/jobs', () => this.state.label.create(body, Date.now()), 300); }
  updateLabelJob(id: string, body: UpdateLabelJob): Promise<LabelJob> { return this.#labelCall(`PUT /api/label/jobs/${id}`, () => this.state.label.update(id, body, Date.now())); }
  deleteLabelJob(id: string): Promise<void> { return this.#labelCall(`DELETE /api/label/jobs/${id}`, () => this.state.label.delete(id, Date.now())); }
  labelImages(jobId: string, q: LabelImagesQuery = {}): Promise<LabelImagePage> { return this.#labelCall(`GET /api/label/jobs/${jobId}/images`, () => this.state.label.images(jobId, q, Date.now()), 90); }
  importLabelImages(jobId: string, path: string): Promise<LabelImagesAdded> { return this.#labelCall(`POST /api/label/jobs/${jobId}/images`, () => this.state.label.importPath(jobId, path, Date.now()), 500); }
  updateLabelImage(jobId: string, imageId: string, boxes: Box[], expect?: string): Promise<LabelImage> { return this.#labelCall(`PUT /api/label/jobs/${jobId}/images/${imageId}`, () => this.state.label.updateImage(jobId, imageId, boxes, Date.now(), expect)); }
  reviewLabelImage(jobId: string, imageId: string, reviewed: boolean, expect?: string): Promise<LabelImage> { return this.#labelCall(`PUT /api/label/jobs/${jobId}/images/${imageId}`, () => this.state.label.reviewImage(jobId, imageId, reviewed, Date.now(), expect)); }
  deleteLabelImage(jobId: string, imageId: string): Promise<void> { return this.#labelCall(`DELETE /api/label/jobs/${jobId}/images/${imageId}`, () => this.state.label.deleteImage(jobId, imageId, Date.now())); }
  startLabeling(jobId: string, body: StartLabeling): Promise<LabelJob> { return this.#labelCall(`POST /api/label/jobs/${jobId}/start`, () => this.state.label.start(jobId, body, Date.now()), 200); }
  stopLabeling(jobId: string): Promise<LabelJob> { return this.#labelCall(`POST /api/label/jobs/${jobId}/stop`, () => this.state.label.stop(jobId, Date.now())); }
  labelLogs(jobId: string, limit = 500): Promise<{ lines: LogLine[] }> { return this.#labelCall(`GET /api/label/jobs/${jobId}/logs`, () => this.state.label.logs(jobId, limit, Date.now()), 120); }
  async labelImageUrl(jobId: string, imageId: string, thumb?: number): Promise<string> { return this.state.label.imageUrl(jobId, imageId, thumb); }

  addLabelImages(jobId: string, files: File[], onprogress?: (p: UploadProgress) => void): Promise<LabelImagesAdded> {
    return this.#labelCall(`POST /api/label/jobs/${jobId}/images`, async () => {
      const send = async (chunk: File[]) => {
        const part = await this.state.label.upload(jobId, chunk, Date.now());
        if (this.latency > 0) await sleep(this.latency * 2);
        return part;
      };
      return (await uploadInChunks(files, send, onprogress)) ?? { added: [], skipped: [], job: this.state.label.job(jobId, Date.now()) };
    });
  }

  createLabelDataset(jobId: string, body: LabelDatasetRequest): Promise<Dataset> {
    return this.#labelCall(`POST /api/label/jobs/${jobId}/dataset`, () => {
      const spec = this.state.label.dataset(jobId, body, this.state.datasets.map((d) => d.name), Date.now());
      this.state.datasets.unshift(spec);
      this.state.label.announce(jobId, Date.now());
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

  async #benchCall<T>(path: string, fn: (b: MockBench) => T | Promise<T>, latency?: number): Promise<T> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute(path);
      if (!this.benching()) throw new ApiError(501, 'not_implemented', 'Vision benchmarks need a real server.', 'Start folo serve without --mock to make benchmarks.');
      return fn(this.#benchState());
    }, latency);
  }

  benchCatalog(): Promise<BenchCatalog> { return this.#benchCall('GET /api/bench/catalog', (b) => b.catalog(), 60); }
  benches(): Promise<Bench[]> { return this.#benchCall('GET /api/bench/benchmarks', (b) => b.list(Date.now())); }
  bench(id: string): Promise<Bench> { return this.#benchCall(`GET /api/bench/benchmarks/${id}`, (b) => b.get(id, Date.now())); }
  createBench(body: CreateBench): Promise<Bench> { return this.#benchCall('POST /api/bench/benchmarks', (b) => b.create(body, Date.now()), 600); }
  updateBench(id: string, body: UpdateBench): Promise<Bench> { return this.#benchCall(`PUT /api/bench/benchmarks/${id}`, (b) => b.update(id, body, Date.now())); }
  deleteBench(id: string): Promise<void> { return this.#benchCall(`DELETE /api/bench/benchmarks/${id}`, (b) => b.delete(id, Date.now())); }
  benchImages(id: string, q: BenchImagesQuery = {}): Promise<BenchImagePage> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/images`, (b) => b.images(id, q, Date.now()), 90); }
  async benchImageUrl(id: string, imageId: string, opts: BenchImageOptions = {}): Promise<string> { return this.#benchState().imageUrl(id, imageId, opts); }
  benchEntries(id: string): Promise<BenchEntry[]> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/entries`, (b) => b.entries(id, Date.now())); }
  startBenchEntry(id: string, body: StartBenchEntry): Promise<BenchEntry> { return this.#benchCall(`POST /api/bench/benchmarks/${id}/entries`, (b) => b.start(id, body, Date.now()), body.contestant.kind === 'external' ? 900 : 250); }
  benchEntry(id: string, entryId: string): Promise<BenchEntry> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/entries/${entryId}`, (b) => b.entry(id, entryId, Date.now())); }
  benchResult(id: string, entryId: string): Promise<BenchResult> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/entries/${entryId}/result`, (b) => b.result(id, entryId, Date.now()), 160); }
  benchEntryImages(id: string, entryId: string, q: BenchEntryImagesQuery = {}): Promise<BenchEntryImagePage> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/entries/${entryId}/images`, (b) => b.entryImages(id, entryId, q, Date.now()), 160); }
  stopBenchEntry(id: string, entryId: string): Promise<BenchEntry> { return this.#benchCall(`POST /api/bench/benchmarks/${id}/entries/${entryId}/stop`, (b) => b.stopEntry(id, entryId, Date.now())); }
  sendBenchPredictions(id: string, entryId: string, predictions: BenchPrediction[]): Promise<BenchEntry> { return this.#benchCall(`POST /api/bench/benchmarks/${id}/entries/${entryId}/predictions`, (b) => b.sendPredictions(id, entryId, predictions, Date.now()), 300); }
  finishBenchEntry(id: string, entryId: string): Promise<BenchEntry> { return this.#benchCall(`POST /api/bench/benchmarks/${id}/entries/${entryId}/finish`, (b) => b.finishEntry(id, entryId, Date.now()), 600); }
  deleteBenchEntry(id: string, entryId: string): Promise<void> { return this.#benchCall(`DELETE /api/bench/benchmarks/${id}/entries/${entryId}`, (b) => b.deleteEntry(id, entryId, Date.now())); }
  benchLoops(id: string): Promise<BenchLoop[]> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/loops`, (b) => b.loops(id, Date.now())); }
  startBenchLoop(id: string, body: StartBenchLoop): Promise<BenchLoop> { return this.#benchCall(`POST /api/bench/benchmarks/${id}/loops`, (b) => b.startLoop(id, body, Date.now()), 300); }
  benchLoop(id: string, loopId: string): Promise<BenchLoop> { return this.#benchCall(`GET /api/bench/benchmarks/${id}/loops/${loopId}`, (b) => b.loop(id, loopId, Date.now())); }
  stopBenchLoop(id: string, loopId: string): Promise<BenchLoop> { return this.#benchCall(`POST /api/bench/benchmarks/${id}/loops/${loopId}/stop`, (b) => b.stopLoop(id, loopId, Date.now())); }
  deleteBenchLoop(id: string, loopId: string): Promise<void> { return this.#benchCall(`DELETE /api/bench/benchmarks/${id}/loops/${loopId}`, (b) => b.deleteLoop(id, loopId, Date.now())); }

  designBench(id: string, body: DesignBench): Promise<BenchDesign> {
    return this.#benchCall(`POST /api/bench/benchmarks/${id}/design`, async (b) => {
      b.design(id, body, Date.now());
      if (this.latency > 0) await sleep(this.scenario === 'bench-agent-fails' ? 2200 : 3800);
      return b.design(id, body, Date.now());
    }, 80);
  }

  benchEvents(id: string, h: BenchEventHandlers): () => void {
    const enabled = this.benching() && this.scenario !== 'no-throughput';
    return this.#pollStream(enabled, 250, (s) => h.connection?.(s), () => this.#benchState().subscribe(id, h), () => h.bench?.(this.#benchState().get(id, Date.now())), (now) => this.#benchState().tick(id, now));
  }

  // ---------- world models ----------

  async #worldCall<T>(path: string, fn: () => T, latency?: number): Promise<T> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute(path);
      if (!this.worldOn()) throw new ApiError(501, 'not_implemented', 'World models are not enabled on this server.', 'Upgrade folo serve to a build with world_models support.');
      return fn();
    }, latency);
  }

  worldEnvs(): Promise<WorldEnvInfo[]> { return this.#worldCall('GET /api/world/envs', () => this.state.world.envs(), 50); }
  worldDatasets(): Promise<WorldDataset[]> { return this.#worldCall('GET /api/world/datasets', () => this.state.world.datasets()); }
  worldDataset(id: string): Promise<WorldDataset> { return this.#worldCall(`GET /api/world/datasets/${id}`, () => this.state.world.dataset(id)); }
  registerWorldDataset(body: RegisterWorldDataset): Promise<WorldDataset> { return this.#worldCall('POST /api/world/datasets', () => this.state.world.registerDataset(body), 240); }
  createSyntheticWorldDataset(body: SyntheticWorldDataset): Promise<WorldDataset> { return this.#worldCall('POST /api/world/datasets/synthetic', () => this.state.world.createSyntheticDataset(body), 350); }
  deleteWorldDataset(id: string): Promise<void> { return this.#worldCall(`DELETE /api/world/datasets/${id}`, () => this.state.world.deleteDataset(id)); }
  worldDatasetEpisodes(id: string, q: WorldEpisodesQuery = {}): Promise<WorldEpisodePage> { return this.#worldCall(`GET /api/world/datasets/${id}/episodes`, () => this.state.world.datasetEpisodes(id, q), 70); }
  worldEpisode(datasetId: string, episodeId: string): Promise<WorldEpisodeDetail> { return this.#worldCall(`GET /api/world/datasets/${datasetId}/episodes/${episodeId}`, () => this.state.world.episode(datasetId, episodeId), 70); }
  async worldFrameUrl(url: string): Promise<string> { return this.state.world.frameUrl(url); }
  worldRuns(): Promise<WorldRun[]> { return this.#worldCall('GET /api/world/runs', () => this.state.world.runs(Date.now())); }
  worldRun(id: string): Promise<WorldRun> { return this.#worldCall(`GET /api/world/runs/${id}`, () => this.state.world.run(id, Date.now())); }
  createWorldRun(body: CreateWorldRun): Promise<WorldRun> {
    return this.#worldCall('POST /api/world/runs', () => {
      const now = Date.now();
      let cloud: RunCloud | null = null;
      if (body.compute && this.state.cloudOn) {
        const conn = this.cloudConnection(body.compute.connection_id);
        if (conn.status === 'error') throw new ApiError(422, 'cloud_auth_failed', conn.error ?? `${conn.name} rejected the credentials`, 'Check the connection in Settings › Cloud.');
        const offer = this.cloudOffersOf(conn).find((o) => o.id === body.compute!.offer_id);
        if (!offer) throw new ApiError(404, 'offer_not_found', `${conn.name} has no offer '${body.compute.offer_id}'.`);
        const hours = body.compute.max_hours ?? 12;
        if (!(hours >= 0.25 && hours <= 720)) throw new ApiError(400, 'invalid_config', `\`compute.max_hours\` must be from 0.25 to 720 hours, not ${hours}`);
        if (body.device && body.device !== 'auto') throw new ApiError(400, 'invalid_config', `\`device\` must be \`auto\` for a cloud world run, not \`${body.device}\``);
        if (offer.availability === 'none') throw new ApiError(409, 'cloud_refused', `${conn.name} has no ${offer.gpu} available right now.`);
        const provisions = PROVIDERS.find((x) => x.id === conn.provider)?.provisions ?? false;
        cloud = {
          connection_id: conn.id,
          provider: conn.provider,
          offer: structuredClone(offer),
          instance_id: provisions ? shortId('ci', `${conn.id}:${offer.id}:${now}`) : null,
          phase: 'training',
          progress: null,
          max_hours: hours,
          deadline: iso(now + hours * 3_600_000),
          cost_usd: offer.price_per_hour === null ? null : 0,
          synced: iso(now),
        };
      }
      return this.state.world.createRun(body, now, cloud);
    }, 260);
  }
  stopWorldRun(id: string): Promise<WorldRun> { return this.#worldCall(`POST /api/world/runs/${id}/stop`, () => this.state.world.stopRun(id, Date.now())); }
  deleteWorldRun(id: string): Promise<void> { return this.#worldCall(`DELETE /api/world/runs/${id}`, () => this.state.world.deleteRun(id, Date.now())); }
  worldRunMetrics(id: string): Promise<WorldRunMetrics> { return this.#worldCall(`GET /api/world/runs/${id}/metrics`, () => this.state.world.runMetrics(id, Date.now()), 120); }
  worldRunSamples(id: string): Promise<WorldRunSamples> { return this.#worldCall(`GET /api/world/runs/${id}/samples`, () => this.state.world.runSamples(id, Date.now()), 120); }
  worldRunEvents(id: string, h: WorldEventHandlers): () => void {
    const enabled = this.worldOn() && this.scenario !== 'no-throughput';
    return this.#pollStream(
      enabled,
      300,
      (s) => h.connection?.(s),
      () => this.state.world.subscribeRun(id, h),
      () => { const r = this.state.world.run(id, Date.now()); h.status?.({ status: r.status, error: r.error, steps_per_epoch: r.steps_per_epoch, epochs: r.epochs }); },
      (now) => this.state.world.tickRun(id, now),
    );
  }
  worldModels(): Promise<WorldModel[]> { return this.#worldCall('GET /api/world/models', () => this.state.world.models(Date.now())); }
  worldModel(id: string): Promise<WorldModel> { return this.#worldCall(`GET /api/world/models/${id}`, () => this.state.world.model(id, Date.now())); }
  evalWorldModel(id: string, body: WorldEvalRequest = {}): Promise<WorldEvalReport> { return this.#worldCall(`POST /api/world/models/${id}/eval`, () => this.state.world.evalModel(id, body), 260); }
  exportWorldModel(id: string, body: WorldExportSpec): Promise<WorldExportResult> { return this.#worldCall(`POST /api/world/models/${id}/export`, () => this.state.world.exportModel(id, body), 300); }
  worldModelWeights(id: string): Promise<ArrayBuffer> { return Promise.reject(new ApiError(501, 'not_implemented', `Demo world model ${id} has no binary weights file.`, 'Connect to a live folo serve instance to run world models in the browser.')); }
  worldModelWeightsUrl(id: string): string { return `/api/world/models/${encodeURIComponent(id)}/weights`; }
  deleteWorldModel(id: string): Promise<void> { return this.#worldCall(`DELETE /api/world/models/${id}`, () => this.state.world.deleteModel(id, Date.now())); }
  createWorldSession(body: CreateWorldSession): Promise<WorldSession> { return this.#worldCall('POST /api/world/sessions', () => this.state.world.createSession(body, Date.now()), 120); }
  worldSession(id: string): Promise<WorldSession> { return this.#worldCall(`GET /api/world/sessions/${id}`, () => this.state.world.session(id)); }
  stepWorldSession(id: string, body: WorldStepRequest): Promise<WorldStepResponse> { return this.#worldCall(`POST /api/world/sessions/${id}/step`, () => this.state.world.stepSession(id, body), 35); }
  resetWorldSession(id: string, body: WorldResetRequest = {}): Promise<WorldSession> { return this.#worldCall(`POST /api/world/sessions/${id}/reset`, () => this.state.world.resetSession(id, body), 80); }
  rolloutWorldSession(id: string, body: WorldRolloutRequest): Promise<WorldRolloutResponse> { return this.#worldCall(`POST /api/world/sessions/${id}/rollout`, () => this.state.world.rolloutSession(id, body), 120); }
  deleteWorldSession(id: string): Promise<void> { return this.#worldCall(`DELETE /api/world/sessions/${id}`, () => this.state.world.deleteSession(id)); }

  // ---------- inference ----------

  modelWeightsTag(_id?: string, _signal?: AbortSignal, _format?: 'f16' | 'stored'): Promise<string | null> { return Promise.resolve(null); }
  modelWeights(id: string, _signal?: AbortSignal, _format?: 'f16' | 'stored'): Promise<ArrayBuffer> { return Promise.reject(new ApiError(501, 'not_implemented', `Demo model ${id} has no weights file.`)); }
  predict(input: PredictInput, opts: PredictOptions): Promise<Prediction> { return this.#predict(input, opts, true); }
  predictInPage(input: PredictInput, opts: PredictOptions): Promise<Prediction> { return this.#predict(input, opts, false); }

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
    const post = 0.12 + boxes.length * 0.004 + r() * 0.05;
    const out: PredictBox[] = boxes
      .filter((b) => b.score >= (opts.conf ?? 0.25))
      .slice(0, opts.max_det ?? 300)
      .map((b) => ({ ...b, name: m.classes[b.class] ?? `class ${b.class}` }));
    return {
      model_id: m.id, image: { width, height }, boxes: out,
      timing: { preprocess_ms: round(pre, 2), inference_ms: round(inference, 2), postprocess_ms: round(post, 2), total_ms: round(pre + inference + post, 2) },
      device: 'gpu:0', ...(cold ? { cold: true } : {}),
    };
  }
}
