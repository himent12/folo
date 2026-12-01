// Mock Training runs and Cloud compute endpoints (docs/API.md). Extended by MockApi (./index).

import { ApiError, type RunEventHandlers } from '../client';
import type {
  CliCommand, CloudConnection, CloudInstance, CloudOffer, CloudOfferList, CloudProvider, ConnectCloud,
  CreateRunOptions, LogLine, QueueRequest, Run, RunCloud, RunEstimate, RunLogs, RunMetrics, RunSamples, Sample, TrainConfig,
} from '../types';
import { applyQueueMove } from '../queue';
import { archScaleRank, isFolo2Arch } from '../../arch';
import { DEFAULT_MAX_PREEMPT_RETRIES, MAX_PREEMPT_RETRIES } from '../../cloud';
import { trainCommand } from '../../trainCli';
import { cloudLog, instanceAt, PROVIDERS, REMOTE_OFFER, RUNPOD_OFFERS, secretHint, trainAt, type CloudTimeline } from './cloud';
import { image, specs, total, type MockDatasetSpec } from './datasets';
import { hash, rng } from './rng';
import {
  archInfo, cloudFinish, cloudOf, epochAt, epochLog, history, loopStart, optimizerSteps, progressAt,
  startLogs, stepAt, toRun, trainEnd, type RunProfile,
} from './runs';
import { DEVICE, withResolved } from './runSeed';
import { STALE_AFTER } from './scenario';
import { MockServer } from './server';
import { EventHub, hex, iso, predictBoxes, r2, shortId, sliceLogs } from './util';

const AMP_HINT =
  'set `amp: false` to train in f32, or restart this server with tensor cores (`folo serve --tensor-cores`, or ' +
  "FOLO_GPU_TENSOR_CORES=1) on a GPU that has them; GET /api/system's `capabilities.amp` says when amp is available";

export class MockTrainingApi extends MockServer {
  #hub = new EventHub<RunEventHandlers>();
  #notes = new Map<string, LogLine[]>();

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

  #compute(c: TrainConfig, refuse = true): { conn: CloudConnection; offer: CloudOffer; hours: number } | null {
    const want = c.compute;
    if (!want || !this.state.cloudOn) return null;
    if (isFolo2Arch(c.arch))
      throw new ApiError(400, 'invalid_config', 'folo2 architectures are not supported for cloud runs yet (train locally, or use folo-n..folo-x for cloud compute)');
    const conn = this.#connection(want.connection_id);
    if (conn.status === 'error') throw new ApiError(422, 'cloud_auth_failed', conn.error ?? `${conn.name} rejected the credentials`, 'Check the connection in Settings › Cloud.');
    const offer = this.#offersOf(conn).find((o) => o.id === want.offer_id);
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
      const action = 'action' in req;
      const position = 'position' in req;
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

  runEvents(id: string, h: RunEventHandlers): () => void {
    if (this.scenario === 'loading' || this.scenario === 'error') {
      if (this.scenario === 'error') setTimeout(() => h.connection?.('reconnecting'), 500);
      return () => {};
    }
    const p = this.state.runs.find((r) => r.id === id);
    if (!p) return () => {};
    const ds = specs.find((s) => s.id === p.config.dataset_id);
    const unsub = this.#hub.subscribe(id, h);
    const place = () => {
      const i = this.state.queue.indexOf(id);
      return i < 0 ? null : { position: i + 1, waiting: this.state.queue.length };
    };
    const cloudKey = (c: RunCloud) => JSON.stringify([c.phase, c.instance_id, c.deadline, c.synced]);
    let lastPlace = JSON.stringify(place());
    let last = progressAt(p, Date.now());
    let lastStart = loopStart(p, Date.now());
    let lastStep = Math.floor(last.done * p.stepsPerEpoch);
    let lastEpoch = Math.floor(last.done);
    let lastCloud = p.cloud ? cloudOf({ ...p, cloud: p.cloud }, Date.now()) : null;
    let cloudSent = Date.now();
    const t0 = setTimeout(() => {
      h.connection?.('open');
      h.status?.({ status: last.status, error: p.terminal?.error ?? null });
    }, 30);
    let dropped = false;
    const timer = setInterval(() => {
      const now = Date.now();
      if (this.scenario === 'stale' && now - this.state.t0 > STALE_AFTER) {
        if (!dropped) h.connection?.('reconnecting');
        dropped = true;
        return;
      }
      this.schedule(now);
      const q = place();
      if (JSON.stringify(q) !== lastPlace) {
        lastPlace = JSON.stringify(q);
        if (q) h.queue?.(q);
      }
      const cur = progressAt(p, now);
      const start = loopStart(p, now);
      if (p.loop && p.startedAt !== null && start !== lastStart) {
        lastStart = start;
        lastStep = -1;
        lastEpoch = 0;
        h.status?.({ status: 'running', error: null });
        for (const l of startLogs(p, start, ds?.name ?? p.config.dataset_id, ds?.splits.train ?? 0)) h.log?.(l);
        h.reconnect?.();
      }
      if (cur.status === 'running') {
        const step = Math.floor(cur.done * p.stepsPerEpoch);
        if (step !== lastStep) {
          lastStep = step;
          h.step?.(stepAt(p, step));
        }
      }
      if (cur.status !== 'queued') {
        const ep = Math.floor(cur.done);
        while (lastEpoch < ep) {
          const e = epochAt(p, lastEpoch++);
          h.epoch?.(e);
          for (const l of epochLog(p, e, start)) h.log?.(l);
        }
      }
      if (p.cloud && lastCloud) {
        const c = cloudOf({ ...p, cloud: p.cloud }, now);
        const moved = c.progress?.done_bytes !== lastCloud.progress?.done_bytes && now - cloudSent >= 1000;
        const billed = c.cost_usd !== lastCloud.cost_usd && now - cloudSent >= 60_000;
        if (cloudKey(c) !== cloudKey(lastCloud) || moved || billed) {
          lastCloud = c;
          cloudSent = now;
          h.cloud?.(c);
        }
      }
      if (cur.status !== last.status)
        h.status?.({ status: cur.status, error: p.terminal?.error ?? null, ...(p.terminal?.errorCode ? { error_code: p.terminal.errorCode } : {}) });
      if (cur.status === 'stopped' && last.status !== 'stopped')
        h.log?.({ t: iso(now), level: 'warn', message: `stopped by user at epoch ${Math.floor(cur.done) + 1}; last checkpoint kept` });
      last = cur;
    }, 100);
    return () => {
      clearTimeout(t0);
      clearInterval(timer);
      unsub();
    };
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

  // ---------- cloud ----------

  #cloudCall = <T>(path: string, fn: () => T, latency?: number): Promise<T> =>
    this.call(() => {
      if (!this.state.cloudOn) throw this.noRoute(path);
      return fn();
    }, latency);

  #connection(id: string): CloudConnection {
    const c = this.state.connections.find((x) => x.id === id);
    if (!c) throw new ApiError(404, 'connection_not_found', `no cloud connection '${id}'`, 'GET /api/cloud/connections lists them.');
    return c;
  }

  #offersOf = (c: CloudConnection): CloudOffer[] => (c.provider === 'runpod' ? RUNPOD_OFFERS : [REMOTE_OFFER]);

  #instances(now: number): { instance: CloudInstance; run: RunProfile }[] {
    const out: { instance: CloudInstance; run: RunProfile }[] = [];
    for (const p of this.state.runs) {
      const instance = p.cloud ? instanceAt(p.cloud, p.id, trainEnd(p), now) : null;
      if (instance) out.push({ instance, run: p });
    }
    const alive = (i: CloudInstance) => i.status !== 'terminated' && i.status !== 'lost';
    return out.sort((a, b) => Number(alive(b.instance)) - Number(alive(a.instance)) || b.instance.created.localeCompare(a.instance.created));
  }

  cloudProviders(): Promise<CloudProvider[]> { return this.#cloudCall('GET /api/cloud/providers', () => structuredClone(PROVIDERS), 60); }
  cloudConnections(): Promise<CloudConnection[]> { return this.#cloudCall('GET /api/cloud/connections', () => structuredClone(this.state.connections), 80); }

  connectCloud(body: ConnectCloud): Promise<CloudConnection> {
    return this.#cloudCall('POST /api/cloud/connections', () => {
      const provider = PROVIDERS.find((x) => x.id === body.provider);
      if (!provider) throw new ApiError(404, 'provider_not_found', `no cloud provider '${body.provider}'`, 'GET /api/cloud/providers lists them.');
      const value = (key: string) => (body.values[key] ?? '').trim();
      for (const f of provider.fields) if (f.required && !value(f.key)) throw new ApiError(400, 'invalid_body', `\`${f.key}\` is required to connect ${provider.name}`);
      const remote = provider.id === 'remote' ? parseRemoteUrl(value('url')) : null;
      const host = remote?.host ?? '';
      if (provider.fields.some((f) => f.secret && value(f.key).includes('bad')))
        throw new ApiError(
          422, 'cloud_auth_failed',
          provider.id === 'remote' ? `the server at ${host} rejected the token` : `${provider.name} rejected this API key`,
          provider.id === 'remote' ? 'Use the token the server was started with (`folo serve --token`).' : 'Create a key with read and write access to pods: RunPod console → Settings → API Keys.',
        );
      const taken = new Set(this.state.connections.map((c) => c.name));
      let name = body.name?.trim() || provider.name;
      for (let k = 2; !body.name?.trim() && taken.has(name); k++) name = `${provider.name} ${k}`;
      const now = Date.now();
      const conn: CloudConnection = {
        id: shortId('cc', `${name}:${now}:${this.state.nextId++}`), provider: provider.id, name, created: iso(now), status: 'ok',
        account: provider.id === 'remote' ? host : 'you@example.com', balance_usd: provider.id === 'remote' ? null : 42.17,
        error: null,
        note: remote && !remote.https && !remote.local ? 'Reached over http://: the token and the data travel unencrypted. Use https:// across networks you do not control.' : null,
        checked: iso(now),
        values: Object.fromEntries(provider.fields.filter((f) => value(f.key)).map((f) => [f.key, f.secret ? secretHint(value(f.key)) : value(f.key)])),
      };
      this.state.connections.push(conn);
      return structuredClone(conn);
    }, 1200);
  }

  checkCloudConnection(id: string): Promise<CloudConnection> {
    return this.#cloudCall(`POST /api/cloud/connections/${id}/check`, () => {
      const c = this.#connection(id);
      c.checked = iso(Date.now());
      return structuredClone(c);
    }, 900);
  }

  disconnectCloud(id: string): Promise<void> {
    return this.#cloudCall(`DELETE /api/cloud/connections/${id}`, () => {
      const c = this.#connection(id);
      const now = Date.now();
      const live = this.#instances(now).find(({ instance }) => instance.connection_id === id && instance.status !== 'terminated' && instance.status !== 'lost');
      const active = this.state.runs.find((p) => p.cloud?.connectionId === id && ['queued', 'running', 'stopping'].includes(progressAt(p, now).status));
      if (live || active)
        throw new ApiError(409, 'connection_in_use', live ? `${c.name} has a live instance, ${live.instance.name}` : `${c.name} has an active run, ${active!.name}`, 'Terminate its instances, or wait for its runs to end, then disconnect it.');
      this.state.connections = this.state.connections.filter((x) => x.id !== id);
    }, 300);
  }

  cloudOffers(id: string): Promise<CloudOfferList> {
    return this.#cloudCall(`GET /api/cloud/connections/${id}/offers`, () => {
      const c = this.#connection(id);
      if (c.status === 'error') throw new ApiError(422, 'cloud_auth_failed', c.error ?? `${c.name} rejected the credentials`, 'Check the connection in Settings › Cloud.');
      return { offers: structuredClone(this.#offersOf(c)), fetched: iso(Date.now()) };
    }, 400);
  }

  cloudInstances(): Promise<CloudInstance[]> {
    return this.#cloudCall('GET /api/cloud/instances', () => this.#instances(Date.now()).map((x) => x.instance), 100);
  }

  terminateCloudInstance(id: string): Promise<CloudInstance> {
    return this.#cloudCall(`DELETE /api/cloud/instances/${id}`, () => {
      const now = Date.now();
      const hit = this.#instances(now).find((x) => x.instance.id === id);
      if (!hit) throw new ApiError(404, 'instance_not_found', `no cloud instance '${id}'`, 'GET /api/cloud/instances lists them.');
      const { instance, run: p } = hit;
      if (instance.status === 'terminated' || instance.status === 'lost' || instance.error || !p.cloud) return instance;
      const { done, status } = progressAt(p, now);
      if (['queued', 'running', 'stopping'].includes(status)) {
        p.terminal = { status: 'failed', atEpoch: done, error: `the instance ${instance.name} was terminated before the run ended; the checkpoints copied so far are kept`, errorCode: 'cloud_instance_lost', at: now };
        if (status === 'queued') {
          p.startedAt = null;
          p.neverStarted = true;
        }
      }
      p.cloud.endAt = Math.min(now, p.cloud.endAt ?? now);
      p.cloud.lost = true;
      return instanceAt(p.cloud, p.id, trainEnd(p), now) ?? instance;
    }, 500);
  }
}

const isLocalIpv4 = (a: number, b: number, c: number, d: number) =>
  a <= 255 && b <= 255 && c <= 255 && d <= 255 && (a === 127 || a === 10 || (a === 192 && b === 168) || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31));

function parseRemoteUrl(raw: string): { host: string; local: boolean; https: boolean } {
  const invalid = (why: string) => new ApiError(400, 'invalid_body', `\`url\` ${why}`);
  if (!/^[\x21-\x7e]+$/.test(raw)) throw invalid('must not contain spaces or control characters');
  if (!/^https?:\/\//i.test(raw)) throw invalid('must start with https:// or http://');
  if (raw.includes('?') || raw.includes('#')) throw invalid('must not have a query or a fragment');
  if (raw.includes('\\')) throw invalid('is not a valid URL');
  const afterScheme = raw.slice(raw.indexOf('://') + 3);
  const authority = afterScheme.split('/')[0] ?? '';
  if (!authority) throw invalid('has no host');
  if (authority.includes('@')) throw invalid('must not contain a user name or password');
  if (authority.endsWith(':') || authority.includes('%')) throw invalid('is not a valid URL');
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    throw invalid('is not a valid URL');
  }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !parsed.hostname || parsed.port === '0') throw invalid('is not a valid URL');
  if (parsed.username || parsed.password) throw invalid('must not contain a user name or password');
  const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  const mapped6 = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host);
  const local =
    host === 'localhost' || host === '::1' ||
    (ipv4 !== null && isLocalIpv4(+ipv4[1]!, +ipv4[2]!, +ipv4[3]!, +ipv4[4]!)) ||
    (mapped6 !== null && isLocalIpv4(parseInt(mapped6[1]!, 16) >> 8, parseInt(mapped6[1]!, 16) & 0xff, parseInt(mapped6[2]!, 16) >> 8, parseInt(mapped6[2]!, 16) & 0xff)) ||
    /^f[cd][0-9a-f]{2}:|^fe[89ab][0-9a-f]:/.test(host);
  return { host: parsed.host, local, https: parsed.protocol === 'https:' };
}
