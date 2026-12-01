// The Studio API surface (docs/API.md) and its HTTP implementation; ./mock implements the same interface.

import type {
  Bench, BenchCatalog, BenchDesign, BenchEntry, BenchEntryImagePage, BenchEntryImagesQuery, BenchEventMap,
  BenchImageOptions, BenchImagePage, BenchImagesQuery, BenchLoop, BenchPrediction, BenchmarkReport, BenchmarkRequest,
  BenchResult, Box, CliCommand, CloudConnection, CloudInstance, CloudOfferList, CloudProvider, ConnectCloud,
  CreateBench, CreateDataset, CreateLabelJob, CreateRunOptions, CreateSyntheticDataset, Dataset, DatasetImages,
  DatasetImagesQuery, DatasetIssues, DatasetIssuesQuery, DesignBench, ExportFormat, ExportResult, Health, LabelAgent,
  LabelDatasetRequest, LabelEventMap, LabelImage, LabelImagePage, LabelImagesAdded, LabelImagesQuery, LabelJob,
  LogLine, Model, ModelEval, OnnxSwitches, PredictInput, PredictOptions, Prediction, QueueRequest, Run, RunEstimate,
  RunEventMap, RunLogs, RunMetrics, RunSamples, StartBenchEntry, StartBenchLoop, StartLabeling, SystemInfo,
  ThroughputTable, TrainConfig, UpdateBench, UpdateLabelJob, ValReport, ValRequest,
} from './types';
import { isArch } from '$lib/arch';
import { ArchHydrator } from './archHydrate';
import type { AccessWatch } from './access';
import type { Reachability } from './reach';
import { BENCH_EVENTS, LABEL_EVENTS, openEventStream, RUN_EVENTS, type EventHandlers } from './sse';
import { uploadInChunks, type UploadProgress } from './upload';

/** Typed HTTP/network error from the Studio API client (`request` is `METHOD /api/path` without query when known). */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly hint?: string | null,
    readonly request?: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/** Weight download format: f16 export or untouched stored checkpoint. */
export type WeightsFormat = 'f16' | 'stored';
export type RunEventHandlers = EventHandlers<RunEventMap>;
export type LabelEventHandlers = EventHandlers<LabelEventMap>;
export type BenchEventHandlers = EventHandlers<BenchEventMap>;

/** Unified client interface implemented by `HttpApi` and `MockApi`. */
export interface Api {
  readonly mock: boolean;
  health(signal?: AbortSignal): Promise<Health>;
  system(signal?: AbortSignal): Promise<SystemInfo>;
  /** `GET /api/system/throughput` (feature `throughput`). */
  throughput(signal?: AbortSignal): Promise<ThroughputTable>;
  /** `POST /api/system/benchmark` (feature `benchmark`); `409 run_active` while a run is active. */
  benchmark(body?: BenchmarkRequest): Promise<BenchmarkReport>;

  datasets(signal?: AbortSignal): Promise<Dataset[]>;
  dataset(id: string, signal?: AbortSignal): Promise<Dataset>;
  createDataset(body: CreateDataset): Promise<Dataset>;
  createSyntheticDataset(body: CreateSyntheticDataset): Promise<Dataset>;
  datasetImages(id: string, q: DatasetImagesQuery, signal?: AbortSignal): Promise<DatasetImages>;
  /** `GET /api/datasets/{id}/issues`: `folo dataset check` findings. */
  datasetIssues(id: string, q: DatasetIssuesQuery, signal?: AbortSignal): Promise<DatasetIssues>;
  /** URL of a dataset image (thumbnail when `thumb` is set). */
  imageUrl(datasetId: string, imageId: string, thumb?: number): Promise<string>;
  /** Unregisters a dataset; `files` also deletes server-managed data dir files. */
  deleteDataset(id: string, opts?: { files?: boolean }): Promise<void>;

  models(signal?: AbortSignal): Promise<Model[]>;
  model(id: string, signal?: AbortSignal): Promise<Model>;
  /** PR curves, confusion matrix and per-class metrics on the model's validation split. */
  modelEval(id: string, signal?: AbortSignal): Promise<ModelEval>;
  /** `POST /api/val`: validation with optional `thresholds` (`threshold_calibration`). */
  valModel?(body: ValRequest, signal?: AbortSignal): Promise<ValReport>;
  /** Exports a model; `switches` apply to `onnx` only (`export_onnx_switches`). */
  exportModel(id: string, format: ExportFormat, switches?: OnnxSwitches): Promise<ExportResult>;
  /** Downloads `GET /api/models/{id}/weights?format=onnx` as a `File` (`weights_onnx`). */
  onnxFile(id: string, switches: OnnxSwitches, signal?: AbortSignal): Promise<File>;
  /** Downloads `GET /api/models/{id}/weights?format=f16` as a `File`. */
  f16File(id: string, signal?: AbortSignal): Promise<File>;

  runs(signal?: AbortSignal): Promise<Run[]>;
  run(id: string, signal?: AbortSignal): Promise<Run>;
  createRun(config: TrainConfig, opts?: CreateRunOptions): Promise<Run>;
  /** `POST /api/runs/estimate` (feature `run_estimate`). */
  estimateRun(config: TrainConfig, signal?: AbortSignal): Promise<RunEstimate>;
  stopRun(id: string): Promise<Run>;
  /** `POST /api/runs` with `resume_run_id`: continues a stopped/failed run from its last checkpoint. */
  resumeRun(id: string, device?: string): Promise<Run>;
  deleteRun(id: string): Promise<void>;
  /** `GET /api/runs/{id}/cli` (feature `run_cli`). */
  runCli(id: string, signal?: AbortSignal): Promise<CliCommand>;
  /** `POST /api/runs/{id}/queue` (`queue_control`); `409 run_not_queued` if already active. */
  moveRun(id: string, req: QueueRequest): Promise<Run>;
  /** Full metric history; `every` thins long runs to every N-th step plus latest. */
  runMetrics(id: string, signal?: AbortSignal, every?: number): Promise<RunMetrics>;
  /** Most recent `limit` log lines, oldest first. */
  runLogs(id: string, limit?: number, signal?: AbortSignal): Promise<RunLogs>;
  runSamples(id: string, epoch?: number, signal?: AbortSignal): Promise<RunSamples>;
  /** Subscribes to a run's SSE stream; returns an unsubscribe function. */
  runEvents(id: string, handlers: RunEventHandlers): () => void;

  predict(input: PredictInput, opts: PredictOptions, signal?: AbortSignal): Promise<Prediction>;
  /** Downloads `.folo` weights (`?format=f16` default, or untouched `'stored'`). */
  modelWeights(id: string, signal?: AbortSignal, format?: WeightsFormat): Promise<ArrayBuffer>;
  /** Current weights ETag via HEAD, or null when unknown. */
  modelWeightsTag(id: string, signal?: AbortSignal, format?: WeightsFormat): Promise<string | null>;

  // Cloud compute (feature `cloud`).
  cloudProviders(signal?: AbortSignal): Promise<CloudProvider[]>;
  cloudConnections(signal?: AbortSignal): Promise<CloudConnection[]>;
  /** `POST /api/cloud/connections`: validates and stores credentials (never log or persist in Studio). */
  connectCloud(body: ConnectCloud): Promise<CloudConnection>;
  checkCloudConnection(id: string): Promise<CloudConnection>;
  disconnectCloud(id: string): Promise<void>;
  cloudOffers(id: string, signal?: AbortSignal, refresh?: boolean): Promise<CloudOfferList>;
  cloudInstances(signal?: AbortSignal): Promise<CloudInstance[]>;
  terminateCloudInstance(id: string): Promise<CloudInstance>;

  // Agent labeling (feature `agent_labeling`).
  labelAgents(signal?: AbortSignal): Promise<LabelAgent[]>;
  labelJobs(signal?: AbortSignal): Promise<LabelJob[]>;
  labelJob(id: string, signal?: AbortSignal): Promise<LabelJob>;
  createLabelJob(body: CreateLabelJob): Promise<LabelJob>;
  updateLabelJob(id: string, body: UpdateLabelJob): Promise<LabelJob>;
  deleteLabelJob(id: string): Promise<void>;
  labelImages(jobId: string, q?: LabelImagesQuery, signal?: AbortSignal): Promise<LabelImagePage>;
  /** Uploads images in ~48 MiB / 50-file multipart chunks, merging answers or throwing `UploadIncomplete`. */
  addLabelImages(jobId: string, files: File[], onprogress?: (p: UploadProgress) => void): Promise<LabelImagesAdded>;
  importLabelImages(jobId: string, path: string): Promise<LabelImagesAdded>;
  updateLabelImage(jobId: string, imageId: string, boxes: Box[], expect?: string): Promise<LabelImage>;
  reviewLabelImage(jobId: string, imageId: string, reviewed: boolean, expect?: string): Promise<LabelImage>;
  deleteLabelImage(jobId: string, imageId: string): Promise<void>;
  startLabeling(jobId: string, body: StartLabeling): Promise<LabelJob>;
  stopLabeling(jobId: string): Promise<LabelJob>;
  labelEvents(jobId: string, handlers: LabelEventHandlers): () => void;
  labelLogs(jobId: string, limit?: number, signal?: AbortSignal): Promise<{ lines: LogLine[] }>;
  createLabelDataset(jobId: string, body: LabelDatasetRequest): Promise<Dataset>;
  labelImageUrl(jobId: string, imageId: string, thumb?: number): Promise<string>;

  // Vision benchmarks (feature `vision_bench`).
  benchCatalog(signal?: AbortSignal): Promise<BenchCatalog>;
  benches(signal?: AbortSignal): Promise<Bench[]>;
  bench(id: string, signal?: AbortSignal): Promise<Bench>;
  createBench(body: CreateBench): Promise<Bench>;
  updateBench(id: string, body: UpdateBench): Promise<Bench>;
  deleteBench(id: string): Promise<void>;
  designBench(id: string, body: DesignBench, signal?: AbortSignal): Promise<BenchDesign>;
  benchImages(id: string, q?: BenchImagesQuery, signal?: AbortSignal): Promise<BenchImagePage>;
  benchImageUrl(id: string, imageId: string, opts?: BenchImageOptions): Promise<string>;
  benchEntries(id: string, signal?: AbortSignal): Promise<BenchEntry[]>;
  startBenchEntry(id: string, body: StartBenchEntry): Promise<BenchEntry>;
  benchEntry(id: string, entryId: string, signal?: AbortSignal): Promise<BenchEntry>;
  benchResult(id: string, entryId: string, signal?: AbortSignal): Promise<BenchResult>;
  benchEntryImages(id: string, entryId: string, q?: BenchEntryImagesQuery, signal?: AbortSignal): Promise<BenchEntryImagePage>;
  stopBenchEntry(id: string, entryId: string): Promise<BenchEntry>;
  sendBenchPredictions(id: string, entryId: string, predictions: BenchPrediction[]): Promise<BenchEntry>;
  finishBenchEntry(id: string, entryId: string): Promise<BenchEntry>;
  deleteBenchEntry(id: string, entryId: string): Promise<void>;
  benchLoops(id: string, signal?: AbortSignal): Promise<BenchLoop[]>;
  startBenchLoop(id: string, body: StartBenchLoop): Promise<BenchLoop>;
  benchLoop(id: string, loopId: string, signal?: AbortSignal): Promise<BenchLoop>;
  stopBenchLoop(id: string, loopId: string): Promise<BenchLoop>;
  deleteBenchLoop(id: string, loopId: string): Promise<void>;
  benchEvents(id: string, handlers: BenchEventHandlers): () => void;
}

const enc = encodeURIComponent;
const sanitizeFile = (name: string) => name.replace(/[^A-Za-z0-9._-]/g, '_');
const isAbort = (e: unknown) => e instanceof DOMException && e.name === 'AbortError';
const NET_HINT = 'Is folo serve running? Check the server URL in Settings.';
type ErrShape = { error?: { code?: string; message?: string; hint?: string } } | undefined;

/** Extracts the file name from a `Content-Disposition: attachment; filename="…"` header, or null. */
export function attachmentName(header: string | null): string | null {
  const m = header ? /filename="?([^";]+)"?/i.exec(header) : null;
  return m?.[1]?.trim() || null;
}

/** Server ONNX download file name (`<name>[-decoded][-f16].onnx`). */
export function onnxFileName(modelName: string, half: boolean, decode = false): string {
  return `${sanitizeFile(modelName)}${decode ? '-decoded' : ''}${half ? '-f16' : ''}.onnx`;
}

/** Server FOLO f16 download file name (`<name>-f16.folo`). */
export function f16FileName(modelName: string): string {
  return `${sanitizeFile(modelName)}-f16.folo`;
}

/** Builds a query string from defined, non-empty values only. */
export function qs(params: Record<string, string | number | undefined | null>): string {
  const u = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== '') u.set(k, String(v));
  const s = u.toString();
  return s ? `?${s}` : '';
}

/** HTTP implementation of `Api` talking to `folo serve` over `/api/*`. */
export class HttpApi implements Api {
  readonly mock = false;
  #archs = new ArchHydrator(this);

  constructor(
    readonly base: string = '',
    readonly reach?: Reachability,
    readonly access?: AccessWatch,
    readonly onRecover?: (fn: () => void) => () => void,
  ) {}

  #answered(res: Response, seen: number): void {
    if (res.status === 401 || res.status === 403) this.access?.refused(seen);
  }

  #stream<M>(path: string, events: readonly (keyof M & string)[], handlers: EventHandlers<M>): () => void {
    const watch = this.reach || this.access || this.onRecover ? { reach: this.reach, access: this.access, onRecover: this.onRecover } : undefined;
    return openEventStream(`${this.base}/api${path}`, events, handlers, undefined, undefined, watch);
  }

  #netErr(e: unknown, request?: string): never {
    if (isAbort(e)) throw e;
    this.reach?.failed();
    throw new ApiError(0, 'network', 'Cannot reach the FOLO server.', NET_HINT, request);
  }

  async #fetchRaw(path: string, init?: RequestInit, request?: string): Promise<Response> {
    const seen = this.access?.checks ?? 0;
    let res: Response;
    try {
      res = await fetch(`${this.base}/api${path}`, init);
    } catch (e) {
      this.#netErr(e, request);
    }
    this.reach?.ok();
    this.#answered(res, seen);
    return res;
  }

  async #req<T>(method: string, path: string, body?: unknown, signal?: AbortSignal, onResponse?: (res: Response) => void): Promise<T> {
    const init: RequestInit = { method, signal, headers: { accept: 'application/json' } };
    if (body instanceof FormData) init.body = body;
    else if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { ...init.headers, 'content-type': 'application/json' };
    }
    const request = `${method} /api${path.split('?')[0]}`;
    const res = await this.#fetchRaw(path, init, request);
    if (res.status === 204) return undefined as T;
    const text = await res.text();
    let json: unknown;
    try {
      json = text ? JSON.parse(text) : undefined;
    } catch {
      throw new ApiError(res.status, 'bad_response', `The server sent a response that is not JSON (HTTP ${res.status}).`, null, request);
    }
    if (!res.ok) {
      const err = (json as ErrShape)?.error;
      throw new ApiError(res.status, err?.code ?? `http_${res.status}`, err?.message ?? `Request failed (HTTP ${res.status}).`, err?.hint, request);
    }
    onResponse?.(res);
    return json as T;
  }

  #get = <T>(path: string, signal?: AbortSignal, onResponse?: (res: Response) => void) => this.#req<T>('GET', path, undefined, signal, onResponse);
  #post = <T>(path: string, body?: unknown, signal?: AbortSignal) => this.#req<T>('POST', path, body, signal);
  #put = <T>(path: string, body?: unknown) => this.#req<T>('PUT', path, body);
  #del = <T = void>(path: string) => this.#req<T>('DELETE', path);

  async #list<T>(path: string, key: string, signal?: AbortSignal): Promise<T[]> {
    return (await this.#envelope<Record<string, T[]>>(path, key, false, signal))[key]!;
  }

  async #envelope<T extends object>(path: string, key: string, paged: boolean, signal?: AbortSignal): Promise<T> {
    const json = await this.#get<Record<string, unknown> | undefined>(path, signal);
    const ok = json !== null && typeof json === 'object' && !Array.isArray(json) && Array.isArray(json[key]) && (!paged || typeof json.total === 'number');
    if (!ok) {
      const what = paged ? `no page of ${key}` : `no list of ${key}`;
      throw new ApiError(200, 'bad_response', `The server sent an answer of an unexpected shape (${what}).`, 'Is the server a FOLO server of the same version as Studio?', `GET /api${path.split('?')[0]}`);
    }
    return json as T;
  }

  async #fetchWeights<T>(id: string, query: string, what: string, read: (res: Response) => Promise<T>, signal?: AbortSignal): Promise<T> {
    const res = await this.#fetchRaw(`/models/${enc(id)}/weights${query}`, { signal });
    if (!res.ok) {
      const err = ((await res.json().catch(() => undefined)) as ErrShape)?.error;
      throw new ApiError(res.status, err?.code ?? `http_${res.status}`, err?.message ?? `Could not download ${what} (HTTP ${res.status}).`, err?.hint);
    }
    try {
      return await read(res);
    } catch (e) {
      this.#netErr(e);
    }
  }

  async health(signal?: AbortSignal) {
    const h = await this.#get<Health>('/health', signal);
    this.#archs.noteCapabilities(h);
    return h;
  }
  async system(signal?: AbortSignal) {
    const sys = await this.#get<SystemInfo>('/system', signal);
    this.#archs.noteCapabilities(sys);
    return sys;
  }
  throughput(signal?: AbortSignal) { return this.#get<ThroughputTable>('/system/throughput', signal); }
  benchmark(body: BenchmarkRequest = {}) { return this.#post<BenchmarkReport>('/system/benchmark', body); }

  datasets(signal?: AbortSignal) { return this.#list<Dataset>('/datasets', 'datasets', signal); }
  dataset(id: string, signal?: AbortSignal) { return this.#get<Dataset>(`/datasets/${enc(id)}`, signal); }
  createDataset(body: CreateDataset) { return this.#post<Dataset>('/datasets', body); }
  createSyntheticDataset(body: CreateSyntheticDataset) { return this.#post<Dataset>('/datasets/synthetic', body); }
  datasetImages(id: string, q: DatasetImagesQuery, signal?: AbortSignal) {
    return this.#envelope<DatasetImages>(`/datasets/${enc(id)}/images${qs({ split: q.split, offset: q.offset, limit: q.limit, class: q.class })}`, 'images', true, signal);
  }
  datasetIssues(id: string, q: DatasetIssuesQuery, signal?: AbortSignal) {
    return this.#get<DatasetIssues>(`/datasets/${enc(id)}/issues${qs({ kind: q.kind, severity: q.severity, offset: q.offset, limit: q.limit })}`, signal);
  }
  async imageUrl(datasetId: string, imageId: string, thumb?: number) {
    return `${this.base}/api/datasets/${enc(datasetId)}/images/${enc(imageId)}${qs({ thumb })}`;
  }
  deleteDataset(id: string, opts: { files?: boolean } = {}) {
    return this.#del(`/datasets/${enc(id)}${opts.files ? '?files=true' : ''}`);
  }

  async models(signal?: AbortSignal) { return this.#archs.hydrateModels(await this.#list<Model>('/models', 'models', signal), signal); }
  async model(id: string, signal?: AbortSignal): Promise<Model> {
    let headerArch: string | null = null;
    const m = await this.#get<Model>(`/models/${enc(id)}`, signal, (res) => { headerArch = res.headers.get('x-folo-arch')?.trim() ?? null; });
    return this.#archs.recordModelProbe(m, isArch(headerArch) ? headerArch : null);
  }
  modelEval(id: string, signal?: AbortSignal) { return this.#get<ModelEval>(`/models/${enc(id)}/eval`, signal); }
  valModel(body: ValRequest, signal?: AbortSignal) { return this.#post<ValReport>('/val', body, signal); }
  exportModel(id: string, format: ExportFormat, switches?: OnnxSwitches) {
    // With `folo-f16` any switch is a 400: send them for ONNX only.
    return this.#post<ExportResult>(`/models/${enc(id)}/export`, format === 'onnx' && switches ? { format, ...switches } : { format });
  }
  modelWeights(id: string, signal?: AbortSignal, format: WeightsFormat = 'f16') {
    return this.#fetchWeights(id, format === 'stored' ? '' : '?format=f16', 'the model', (r) => r.arrayBuffer(), signal);
  }
  onnxFile(id: string, switches: OnnxSwitches, signal?: AbortSignal) {
    const on = (k: keyof OnnxSwitches) => (switches[k] ? 'true' : undefined);
    const query = qs({ format: 'onnx', decode: on('decode'), dynamic: on('dynamic'), half: on('half') });
    return this.#weightsFile(id, query, onnxFileName('model', !!switches.half, !!switches.decode), 'the ONNX file', signal);
  }
  f16File(id: string, signal?: AbortSignal) {
    return this.#weightsFile(id, '?format=f16', f16FileName('model'), 'the model', signal);
  }
  #weightsFile(id: string, query: string, fallback: string, what: string, signal?: AbortSignal) {
    return this.#fetchWeights(id, query, what, async (r) => new File([await r.blob()], attachmentName(r.headers.get('content-disposition')) ?? fallback, { type: 'application/octet-stream' }), signal);
  }
  async modelWeightsTag(id: string, signal?: AbortSignal, format: WeightsFormat = 'f16') {
    const seen = this.access?.checks ?? 0;
    try {
      const res = await fetch(`${this.base}/api/models/${enc(id)}/weights${format === 'stored' ? '' : '?format=f16'}`, { method: 'HEAD', signal });
      this.reach?.ok();
      this.#answered(res, seen);
      return res.ok ? res.headers.get('etag') : null;
    } catch {
      return null;
    }
  }

  async runs(signal?: AbortSignal) { return this.#archs.hydrateRuns(await this.#list<Run>('/runs', 'runs', signal), signal); }
  async run(id: string, signal?: AbortSignal) { return this.#archs.hydrateRun(await this.#get<Run>(`/runs/${enc(id)}`, signal), signal); }
  async createRun(config: TrainConfig, opts?: CreateRunOptions) {
    const body = opts?.max_preempt_retries !== undefined ? { ...config, max_preempt_retries: opts.max_preempt_retries } : config;
    const run = await this.#post<Run>('/runs', body);
    this.#archs.recordRun(run.id, config.arch);
    return this.#archs.promoteRun(run);
  }
  estimateRun(config: TrainConfig, signal?: AbortSignal) { return this.#post<RunEstimate>('/runs/estimate', config, signal); }
  async stopRun(id: string) { return this.#archs.promoteRun(await this.#post<Run>(`/runs/${enc(id)}/stop`)); }
  async resumeRun(id: string, device?: string) {
    return this.#archs.promoteRun(await this.#post<Run>('/runs', device ? { resume_run_id: id, device } : { resume_run_id: id }));
  }
  deleteRun(id: string) { return this.#del(`/runs/${enc(id)}`); }
  async moveRun(id: string, req: QueueRequest) { return this.#archs.promoteRun(await this.#post<Run>(`/runs/${enc(id)}/queue`, req)); }
  async runCli(id: string, signal?: AbortSignal) {
    const cmd = await this.#get<CliCommand>(`/runs/${enc(id)}/cli`, signal);
    this.#archs.recordRunCli(id, cmd);
    return cmd;
  }
  runMetrics(id: string, signal?: AbortSignal, every?: number) { return this.#get<RunMetrics>(`/runs/${enc(id)}/metrics${qs({ every })}`, signal); }
  runLogs(id: string, limit?: number, signal?: AbortSignal) { return this.#get<RunLogs>(`/runs/${enc(id)}/logs${qs({ limit })}`, signal); }
  runSamples(id: string, epoch?: number, signal?: AbortSignal) { return this.#get<RunSamples>(`/runs/${enc(id)}/samples${qs({ epoch })}`, signal); }
  runEvents(id: string, handlers: RunEventHandlers) { return this.#stream(`/runs/${enc(id)}/events`, RUN_EVENTS, handlers); }

  cloudProviders(signal?: AbortSignal) { return this.#list<CloudProvider>('/cloud/providers', 'providers', signal); }
  cloudConnections(signal?: AbortSignal) { return this.#list<CloudConnection>('/cloud/connections', 'connections', signal); }
  connectCloud(body: ConnectCloud) { return this.#post<CloudConnection>('/cloud/connections', body); }
  checkCloudConnection(id: string) { return this.#post<CloudConnection>(`/cloud/connections/${enc(id)}/check`); }
  disconnectCloud(id: string) { return this.#del(`/cloud/connections/${enc(id)}`); }
  cloudOffers(id: string, signal?: AbortSignal, refresh = false) {
    return this.#envelope<CloudOfferList>(`/cloud/connections/${enc(id)}/offers${qs({ refresh: refresh ? 'true' : undefined })}`, 'offers', false, signal);
  }
  cloudInstances(signal?: AbortSignal) { return this.#list<CloudInstance>('/cloud/instances', 'instances', signal); }
  terminateCloudInstance(id: string) { return this.#del<CloudInstance>(`/cloud/instances/${enc(id)}`); }

  labelAgents(signal?: AbortSignal) { return this.#list<LabelAgent>('/label/agents', 'agents', signal); }
  labelJobs(signal?: AbortSignal) { return this.#list<LabelJob>('/label/jobs', 'jobs', signal); }
  labelJob(id: string, signal?: AbortSignal) { return this.#get<LabelJob>(`/label/jobs/${enc(id)}`, signal); }
  createLabelJob(body: CreateLabelJob) { return this.#post<LabelJob>('/label/jobs', body); }
  updateLabelJob(id: string, body: UpdateLabelJob) { return this.#put<LabelJob>(`/label/jobs/${enc(id)}`, body); }
  deleteLabelJob(id: string) { return this.#del(`/label/jobs/${enc(id)}`); }
  labelImages(jobId: string, q: LabelImagesQuery = {}, signal?: AbortSignal) {
    return this.#envelope<LabelImagePage>(`/label/jobs/${enc(jobId)}/images${qs({ status: q.status, ids: q.ids?.join(','), offset: q.offset, limit: q.limit })}`, 'images', true, signal);
  }
  async addLabelImages(jobId: string, files: File[], onprogress?: (p: UploadProgress) => void) {
    const send = (chunk: File[]) => {
      const fd = new FormData();
      for (const f of chunk) fd.append('image', f, f.name);
      return this.#post<LabelImagesAdded>(`/label/jobs/${enc(jobId)}/images`, fd);
    };
    return (await uploadInChunks(files, send, onprogress)) ?? { added: [], skipped: [], job: await this.labelJob(jobId) };
  }
  importLabelImages(jobId: string, path: string) { return this.#post<LabelImagesAdded>(`/label/jobs/${enc(jobId)}/images`, { path }); }
  updateLabelImage(jobId: string, imageId: string, boxes: Box[], expect?: string) {
    return this.#put<LabelImage>(`/label/jobs/${enc(jobId)}/images/${enc(imageId)}`, { boxes, expect });
  }
  reviewLabelImage(jobId: string, imageId: string, reviewed: boolean, expect?: string) {
    return this.#put<LabelImage>(`/label/jobs/${enc(jobId)}/images/${enc(imageId)}`, { reviewed, expect });
  }
  deleteLabelImage(jobId: string, imageId: string) { return this.#del(`/label/jobs/${enc(jobId)}/images/${enc(imageId)}`); }
  startLabeling(jobId: string, body: StartLabeling) { return this.#post<LabelJob>(`/label/jobs/${enc(jobId)}/start`, body); }
  stopLabeling(jobId: string) { return this.#post<LabelJob>(`/label/jobs/${enc(jobId)}/stop`); }
  labelEvents(jobId: string, handlers: LabelEventHandlers) { return this.#stream(`/label/jobs/${enc(jobId)}/events`, LABEL_EVENTS, handlers); }
  labelLogs(jobId: string, limit?: number, signal?: AbortSignal) { return this.#get<{ lines: LogLine[] }>(`/label/jobs/${enc(jobId)}/logs${qs({ limit })}`, signal); }
  createLabelDataset(jobId: string, body: LabelDatasetRequest) { return this.#post<Dataset>(`/label/jobs/${enc(jobId)}/dataset`, body); }
  async labelImageUrl(jobId: string, imageId: string, thumb?: number) {
    return `${this.base}/api/label/jobs/${enc(jobId)}/images/${enc(imageId)}${qs({ thumb })}`;
  }

  benchCatalog(signal?: AbortSignal) { return this.#get<BenchCatalog>('/bench/catalog', signal); }
  benches(signal?: AbortSignal) { return this.#list<Bench>('/bench/benchmarks', 'benchmarks', signal); }
  bench(id: string, signal?: AbortSignal) { return this.#get<Bench>(`/bench/benchmarks/${enc(id)}`, signal); }
  createBench(body: CreateBench) { return this.#post<Bench>('/bench/benchmarks', body); }
  updateBench(id: string, body: UpdateBench) { return this.#put<Bench>(`/bench/benchmarks/${enc(id)}`, body); }
  deleteBench(id: string) { return this.#del(`/bench/benchmarks/${enc(id)}`); }
  designBench(id: string, body: DesignBench, signal?: AbortSignal) { return this.#post<BenchDesign>(`/bench/benchmarks/${enc(id)}/design`, body, signal); }
  benchImages(id: string, q: BenchImagesQuery = {}, signal?: AbortSignal) {
    return this.#envelope<BenchImagePage>(`/bench/benchmarks/${enc(id)}/images${qs({ offset: q.offset, limit: q.limit, condition: q.condition, severity: q.severity })}`, 'images', true, signal);
  }
  async benchImageUrl(id: string, imageId: string, opts: BenchImageOptions = {}) {
    return `${this.base}/api/bench/benchmarks/${enc(id)}/images/${enc(imageId)}${qs({ condition: opts.condition, severity: opts.severity, thumb: opts.thumb })}`;
  }
  benchEntries(id: string, signal?: AbortSignal) { return this.#list<BenchEntry>(`/bench/benchmarks/${enc(id)}/entries`, 'entries', signal); }
  startBenchEntry(id: string, body: StartBenchEntry) { return this.#post<BenchEntry>(`/bench/benchmarks/${enc(id)}/entries`, body); }
  benchEntry(id: string, entryId: string, signal?: AbortSignal) { return this.#get<BenchEntry>(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}`, signal); }
  benchResult(id: string, entryId: string, signal?: AbortSignal) { return this.#get<BenchResult>(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}/result`, signal); }
  benchEntryImages(id: string, entryId: string, q: BenchEntryImagesQuery = {}, signal?: AbortSignal) {
    return this.#envelope<BenchEntryImagePage>(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}/images${qs({ sort: q.sort, offset: q.offset, limit: q.limit })}`, 'images', true, signal);
  }
  stopBenchEntry(id: string, entryId: string) { return this.#post<BenchEntry>(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}/stop`); }
  sendBenchPredictions(id: string, entryId: string, predictions: BenchPrediction[]) {
    return this.#post<BenchEntry>(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}/predictions`, { predictions });
  }
  finishBenchEntry(id: string, entryId: string) { return this.#post<BenchEntry>(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}/finish`); }
  deleteBenchEntry(id: string, entryId: string) { return this.#del(`/bench/benchmarks/${enc(id)}/entries/${enc(entryId)}`); }
  benchLoops(id: string, signal?: AbortSignal) { return this.#list<BenchLoop>(`/bench/benchmarks/${enc(id)}/loops`, 'loops', signal); }
  startBenchLoop(id: string, body: StartBenchLoop) { return this.#post<BenchLoop>(`/bench/benchmarks/${enc(id)}/loops`, body); }
  benchLoop(id: string, loopId: string, signal?: AbortSignal) { return this.#get<BenchLoop>(`/bench/benchmarks/${enc(id)}/loops/${enc(loopId)}`, signal); }
  stopBenchLoop(id: string, loopId: string) { return this.#post<BenchLoop>(`/bench/benchmarks/${enc(id)}/loops/${enc(loopId)}/stop`); }
  deleteBenchLoop(id: string, loopId: string) { return this.#del(`/bench/benchmarks/${enc(id)}/loops/${enc(loopId)}`); }
  benchEvents(id: string, handlers: BenchEventHandlers) { return this.#stream(`/bench/benchmarks/${enc(id)}/events`, BENCH_EVENTS, handlers); }

  predict(input: PredictInput, opts: PredictOptions, signal?: AbortSignal) {
    if (input.kind === 'file') {
      const fd = new FormData();
      fd.set('image', input.file);
      fd.set('model_id', opts.model_id);
      if (opts.conf !== undefined) fd.set('conf', String(opts.conf));
      if (opts.iou !== undefined) fd.set('iou', String(opts.iou));
      if (opts.max_det !== undefined) fd.set('max_det', String(opts.max_det));
      if (opts.tile !== undefined) fd.set('tile', JSON.stringify(opts.tile));
      if (opts.tta !== undefined) fd.set('tta', JSON.stringify(opts.tta));
      return this.#post<Prediction>('/predict', fd, signal);
    }
    return this.#post<Prediction>(
      '/predict',
      {
        model_id: opts.model_id,
        dataset_id: input.dataset_id,
        image_id: input.image_id,
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        ...(opts.tile !== undefined ? { tile: opts.tile } : {}),
        ...(opts.tta !== undefined ? { tta: opts.tta } : {}),
      },
      signal,
    );
  }
}
