// Studio API surface (docs/API.md), fetch-backed SSE client (`openEventStream`), and `HttpApi` implementation.
import type {
  Bench, BenchCatalog, BenchDesign, BenchEntry, BenchEntryImagePage, BenchEntryImagesQuery, BenchEventMap,
  BenchImageOptions, BenchImagePage, BenchImagesQuery, BenchLoop, BenchPrediction, BenchmarkReport, BenchmarkRequest,
  BenchResult, Box, CliCommand, CloudConnection, CloudInstance, CloudOfferList, CloudProvider, ConnectCloud,
  CreateBench, CreateDataset, CreateLabelJob, CreateRlEnvRequest, CreateRunOptions, CreateSyntheticDataset, CreateWorldRun,
  CreateWorldSession, Dataset, DatasetImages, DatasetImagesQuery, DatasetIssues, DatasetIssuesQuery, DesignBench,
  ExportFormat, ExportResult, GenerateRlEnvsRequest, GenerateRlEnvsResponse, Health, InferenceProfileReport, InferenceProfileRequest,
  LabelAgent, LabelDatasetRequest,
  LabelEventMap, LabelImage, LabelImagePage, LabelImagesAdded, LabelImagesQuery, LabelJob, LabelSplitSummary, LogLine, Model, ModelEval,
  OnnxSwitches, PredictInput, PredictOptions, Prediction, QueueRequest, RegisterRlBaseModel, RegisterWorldDataset,
  RlBaseModel, RlEnv, RlEnvsQuery, RlEventMap, RlPolicy, RlRun, RlRunConfig, RlRunMetrics, Run, RunEstimate, RunEventMap,
  RunLogs, RunMetrics, RunSamples, StartBenchEntry, StartBenchLoop, StartLabeling, SyntheticWorldDataset, SystemInfo,
  ThroughputTable, TrainConfig, UpdateBench, UpdateLabelJob, UploadImageMeta, ValReport, ValRequest, WorldDataset, WorldEnvInfo,
  WorldEpisodeDetail, WorldEpisodePage, WorldEpisodesQuery, WorldEvalReport, WorldEvalRequest, WorldEventMap,
  WorldExportResult, WorldExportSpec, WorldModel, WorldResetRequest, WorldRlConfig, WorldRlExperiment, WorldRolloutRequest, WorldRolloutResponse, WorldRun,
  WorldRunMetrics, WorldRunSamples, WorldSession, WorldStepRequest, WorldStepResponse,
} from './types';
import { isArch } from '$lib/arch';
import { ArchHydrator } from './archHydrate';
import type { AccessWatch, Reachability } from './reach';
import { resolveUploadMeta, sliceChunkMeta, uploadInChunks, type UploadProgress } from './upload';

// ---------- SSE stream client ----------

/** Event handlers keyed by SSE `event:` name, plus `reconnect` and `connection` lifecycle callbacks. */
export type EventHandlers<M> = { [K in keyof M]?: (data: M[K]) => void } & {
  reconnect?: () => void;
  connection?: (state: 'open' | 'reconnecting') => void;
};
export type RunEventHandlers = EventHandlers<RunEventMap>;
export type LabelEventHandlers = EventHandlers<LabelEventMap>;
export type BenchEventHandlers = EventHandlers<BenchEventMap>;
export type WorldEventHandlers = EventHandlers<WorldEventMap>;
export type RlEventHandlers = EventHandlers<RlEventMap>;

export const RUN_EVENTS: readonly (keyof RunEventMap)[] = ['status', 'step', 'epoch', 'log', 'queue', 'cloud'];
export const LABEL_EVENTS: readonly (keyof LabelEventMap)[] = ['job', 'image', 'removed', 'reload', 'log'];
export const BENCH_EVENTS: readonly (keyof BenchEventMap)[] = ['bench', 'entry', 'loop', 'removed'];
export const WORLD_EVENTS: readonly (keyof WorldEventMap)[] = ['status', 'step', 'epoch', 'sample', 'log', 'cloud'];
export const RL_EVENTS: readonly (keyof RlEventMap)[] = ['status', 'phase', 'iteration', 'env_eval', 'done', 'failed', 'stopped'];
/** Silence timeout (ms) before an unresponsive stream is aborted and reopened (3 × 15 s keep-alive). */
export const STREAM_SILENCE_MS = 45_000;

export interface Backoff { delay(attempt: number): number; }
/** Default exponential backoff: 1 s, 2 s, 4 s, 8 s, capped at 15 s. */
export const defaultBackoff: Backoff = { delay: (attempt) => Math.min(15_000, 1000 * 2 ** attempt) };
export interface StreamWatch { reach?: Reachability; access?: AccessWatch; onRecover?: (fn: () => void) => () => void; }

/** Incremental SSE text parser: invokes `emit(eventName, data)` on each complete event, ignoring comments. */
export function sseParser(emit: (name: string, data: string) => void): (chunk: string) => void {
  let buf = '';
  let name = '';
  let data: string[] = [];
  const line = (l: string) => {
    if (l === '') { if (data.length) emit(name || 'message', data.join('\n')); name = ''; data = []; return; }
    if (l.startsWith(':')) return;
    const colon = l.indexOf(':');
    const field = colon < 0 ? l : l.slice(0, colon);
    let value = colon < 0 ? '' : l.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') name = value;
    else if (field === 'data') data.push(value);
  };
  return (chunk) => {
    buf += chunk;
    const end = buf.endsWith('\r') ? buf.length - 1 : buf.length;
    const lines = buf.slice(0, end).split(/\r\n|\r|\n/);
    buf = (lines.pop() ?? '') + buf.slice(end);
    for (const l of lines) line(l);
  };
}

/** Opens a fetch-backed SSE stream at `url` with silence watchdog, backoff reconnect, and wake hooks; returns close(). */
export function openEventStream<M>(
  url: string,
  events: readonly (keyof M & string)[],
  handlers: EventHandlers<M>,
  backoff: Backoff = defaultBackoff,
  silence: number = STREAM_SILENCE_MS,
  watch?: StreamWatch,
): () => void {
  const wanted = new Set<string>(events);
  let [closed, attempt, hadError, heard] = [false, 0, false, 0];
  let timer: ReturnType<typeof setTimeout> | undefined, watchdog: ReturnType<typeof setTimeout> | undefined;
  let ctrl: AbortController | null = null;
  const clearTimers = () => { clearTimeout(timer); clearTimeout(watchdog); timer = watchdog = undefined; };
  const dropBody = (res: Response) => void res.body?.cancel().catch(() => {});
  const emit = (name: string, data: string) => {
    const handler = wanted.has(name) ? (handlers[name as keyof M] as ((d: unknown) => void) | undefined) : undefined;
    if (!handler) return;
    try { handler(JSON.parse(data)); } catch (e) { console.warn(`bad SSE '${name}' payload`, e); }
  };

  const drop = (notifyReachFailed = true, immediate = false) => {
    if (closed) return;
    const old = ctrl; ctrl = null; old?.abort();
    clearTimers();
    hadError = true;
    if (notifyReachFailed) watch?.reach?.failed();
    handlers.connection?.('reconnecting');
    if (immediate) { attempt = 0; void connect(); return; }
    timer = setTimeout(() => { timer = undefined; void connect(); }, backoff.delay(attempt++));
  };

  const checkSilence = () => {
    if (closed || !ctrl) return;
    const idle = Date.now() - heard;
    if (idle >= silence) drop();
    else watchdog = setTimeout(checkSilence, silence - idle);
  };
  const wake = () => {
    if (closed) return;
    if (!ctrl && timer !== undefined) { clearTimeout(timer); timer = undefined; attempt = 0; void connect(); }
    else if (ctrl && Date.now() - heard >= silence) drop(true, true);
  };
  const onVisible = () => { if (typeof document !== 'undefined' && document.visibilityState === 'visible') wake(); };
  const bind = (t: EventTarget | undefined, ev: string, fn: () => void) => {
    if (typeof t?.addEventListener !== 'function') return () => {};
    t.addEventListener(ev, fn);
    return () => t.removeEventListener(ev, fn);
  };
  const offs = [
    bind(typeof window !== 'undefined' ? window : undefined, 'online', wake),
    bind(typeof document !== 'undefined' ? document : undefined, 'visibilitychange', onVisible),
    watch?.onRecover?.(wake),
  ];

  const connect = async () => {
    if (closed) return;
    const my = (ctrl = new AbortController());
    heard = Date.now();
    clearTimeout(watchdog);
    watchdog = setTimeout(checkSilence, silence);
    const seen = watch?.access?.checks ?? 0;
    let res: Response;
    try { res = await fetch(url, { headers: { accept: 'text/event-stream' }, cache: 'no-store', signal: my.signal }); }
    catch { if (ctrl === my) drop(); return; }
    if (ctrl !== my) return dropBody(res);
    if (res.status === 401 || res.status === 403) { dropBody(res); watch?.reach?.ok(); watch?.access?.refused(seen); return drop(false); }
    if (!res.ok) {
      dropBody(res);
      const outage = res.status === 500 || (res.status >= 502 && res.status <= 504);
      if (!outage) watch?.reach?.ok();
      return drop(outage);
    }
    if (!res.body || !(res.headers.get('content-type') ?? '').includes('text/event-stream')) { dropBody(res); return drop(); }
    heard = Date.now(); attempt = 0;
    watch?.reach?.ok();
    handlers.connection?.('open');
    if (hadError) { hadError = false; handlers.reconnect?.(); }
    const [feed, decoder, reader] = [sseParser(emit), new TextDecoder(), res.body.getReader()];
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (ctrl !== my) return;
        if (done) { const tail = decoder.decode(); if (tail) feed(tail); break; }
        heard = Date.now();
        feed(decoder.decode(value, { stream: true }));
      }
    } catch { /* Aborted or broken stream: `ctrl === my` below decides whether to reconnect. */ }
    if (ctrl === my) drop();
  };

  void connect();
  return () => {
    closed = true;
    clearTimers();
    for (const off of offs) off?.();
    const old = ctrl; ctrl = null; old?.abort();
  };
}

// ---------- API errors, interface & helpers ----------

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

export type WeightsFormat = 'f16' | 'stored';

/** Unified client interface implemented by `HttpApi` and `MockApi`. */
export interface Api {
  readonly mock: boolean;
  health(signal?: AbortSignal): Promise<Health>;
  system(signal?: AbortSignal): Promise<SystemInfo>;
  throughput(signal?: AbortSignal): Promise<ThroughputTable>;
  benchmark(body?: BenchmarkRequest): Promise<BenchmarkReport>;

  datasets(signal?: AbortSignal): Promise<Dataset[]>;
  dataset(id: string, signal?: AbortSignal): Promise<Dataset>;
  createDataset(body: CreateDataset): Promise<Dataset>;
  createSyntheticDataset(body: CreateSyntheticDataset): Promise<Dataset>;
  datasetImages(id: string, q: DatasetImagesQuery, signal?: AbortSignal): Promise<DatasetImages>;
  datasetIssues(id: string, q: DatasetIssuesQuery, signal?: AbortSignal): Promise<DatasetIssues>;
  imageUrl(datasetId: string, imageId: string, thumb?: number): Promise<string>;
  deleteDataset(id: string, opts?: { files?: boolean }): Promise<void>;

  models(signal?: AbortSignal): Promise<Model[]>;
  model(id: string, signal?: AbortSignal): Promise<Model>;
  modelEval(id: string, signal?: AbortSignal): Promise<ModelEval>;
  profileModel?(id: string, body?: InferenceProfileRequest, signal?: AbortSignal): Promise<InferenceProfileReport>;
  valModel?(body: ValRequest, signal?: AbortSignal): Promise<ValReport>;
  exportModel(id: string, format: ExportFormat, switches?: OnnxSwitches): Promise<ExportResult>;
  onnxFile(id: string, switches: OnnxSwitches, signal?: AbortSignal): Promise<File>;
  f16File(id: string, signal?: AbortSignal): Promise<File>;
  modelWeights(id: string, signal?: AbortSignal, format?: WeightsFormat): Promise<ArrayBuffer>;
  modelWeightsTag(id: string, signal?: AbortSignal, format?: WeightsFormat): Promise<string | null>;

  runs(signal?: AbortSignal): Promise<Run[]>;
  run(id: string, signal?: AbortSignal): Promise<Run>;
  createRun(config: TrainConfig, opts?: CreateRunOptions): Promise<Run>;
  estimateRun(config: TrainConfig, signal?: AbortSignal): Promise<RunEstimate>;
  stopRun(id: string): Promise<Run>;
  resumeRun(id: string, device?: string): Promise<Run>;
  deleteRun(id: string): Promise<void>;
  runCli(id: string, signal?: AbortSignal): Promise<CliCommand>;
  moveRun(id: string, req: QueueRequest): Promise<Run>;
  runMetrics(id: string, signal?: AbortSignal, every?: number): Promise<RunMetrics>;
  runLogs(id: string, limit?: number, signal?: AbortSignal): Promise<RunLogs>;
  runSamples(id: string, epoch?: number, signal?: AbortSignal): Promise<RunSamples>;
  runEvents(id: string, handlers: RunEventHandlers): () => void;
  predict(input: PredictInput, opts: PredictOptions, signal?: AbortSignal): Promise<Prediction>;

  cloudProviders(signal?: AbortSignal): Promise<CloudProvider[]>;
  cloudConnections(signal?: AbortSignal): Promise<CloudConnection[]>;
  connectCloud(body: ConnectCloud): Promise<CloudConnection>;
  checkCloudConnection(id: string): Promise<CloudConnection>;
  disconnectCloud(id: string): Promise<void>;
  cloudOffers(id: string, signal?: AbortSignal, refresh?: boolean): Promise<CloudOfferList>;
  cloudInstances(signal?: AbortSignal): Promise<CloudInstance[]>;
  terminateCloudInstance(id: string): Promise<CloudInstance>;

  labelAgents(signal?: AbortSignal): Promise<LabelAgent[]>;
  labelJobs(signal?: AbortSignal): Promise<LabelJob[]>;
  labelJob(id: string, signal?: AbortSignal): Promise<LabelJob>;
  createLabelJob(body: CreateLabelJob, signal?: AbortSignal): Promise<LabelJob>;
  updateLabelJob(id: string, body: UpdateLabelJob): Promise<LabelJob>;
  deleteLabelJob(id: string): Promise<void>;
  labelImages(jobId: string, q?: LabelImagesQuery, signal?: AbortSignal): Promise<LabelImagePage>;
  addLabelImages(jobId: string, files: File[], onprogress?: (p: UploadProgress) => void, meta?: readonly UploadImageMeta[], signal?: AbortSignal): Promise<LabelImagesAdded>;
  importLabelImages(jobId: string, path: string): Promise<LabelImagesAdded>;
  updateLabelImage(jobId: string, imageId: string, boxes: Box[], expect?: string): Promise<LabelImage>;
  reviewLabelImage(jobId: string, imageId: string, reviewed: boolean, expect?: string): Promise<LabelImage>;
  deleteLabelImage(jobId: string, imageId: string): Promise<void>;
  startLabeling(jobId: string, body: StartLabeling): Promise<LabelJob>;
  stopLabeling(jobId: string): Promise<LabelJob>;
  labelEvents(jobId: string, handlers: LabelEventHandlers): () => void;
  labelLogs(jobId: string, limit?: number, signal?: AbortSignal): Promise<{ lines: LogLine[] }>;
  previewLabelDataset(jobId: string, body: LabelDatasetRequest, signal?: AbortSignal): Promise<LabelSplitSummary>;
  createLabelDataset(jobId: string, body: LabelDatasetRequest, signal?: AbortSignal): Promise<Dataset>;
  labelImageUrl(jobId: string, imageId: string, thumb?: number): Promise<string>;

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

  worldEnvs(signal?: AbortSignal): Promise<WorldEnvInfo[]>;
  startWorldRl(config: WorldRlConfig, requestId: string): Promise<WorldRlExperiment>;
  worldRl(id: string, signal?: AbortSignal): Promise<WorldRlExperiment>;
  cancelWorldRl(id: string): Promise<WorldRlExperiment>;
  worldDatasets(signal?: AbortSignal): Promise<WorldDataset[]>;
  worldDataset(id: string, signal?: AbortSignal): Promise<WorldDataset>;
  registerWorldDataset(body: RegisterWorldDataset): Promise<WorldDataset>;
  createSyntheticWorldDataset(body: SyntheticWorldDataset): Promise<WorldDataset>;
  deleteWorldDataset(id: string): Promise<void>;
  worldDatasetEpisodes(id: string, q?: WorldEpisodesQuery, signal?: AbortSignal): Promise<WorldEpisodePage>;
  worldEpisode(datasetId: string, episodeId: string, signal?: AbortSignal): Promise<WorldEpisodeDetail>;
  worldFrameUrl(url: string): Promise<string>;
  worldRuns(signal?: AbortSignal): Promise<WorldRun[]>;
  worldRun(id: string, signal?: AbortSignal): Promise<WorldRun>;
  createWorldRun(body: CreateWorldRun): Promise<WorldRun>;
  stopWorldRun(id: string): Promise<WorldRun>;
  deleteWorldRun(id: string): Promise<void>;
  worldRunMetrics(id: string, signal?: AbortSignal): Promise<WorldRunMetrics>;
  worldRunSamples(id: string, signal?: AbortSignal): Promise<WorldRunSamples>;
  worldRunEvents(id: string, handlers: WorldEventHandlers): () => void;
  worldModels(signal?: AbortSignal): Promise<WorldModel[]>;
  worldModel(id: string, signal?: AbortSignal): Promise<WorldModel>;
  evalWorldModel(id: string, body?: WorldEvalRequest, signal?: AbortSignal): Promise<WorldEvalReport>;
  exportWorldModel(id: string, body: WorldExportSpec): Promise<WorldExportResult>;
  worldModelWeights(id: string, signal?: AbortSignal): Promise<ArrayBuffer>;
  worldModelWeightsUrl(id: string): string;
  deleteWorldModel(id: string): Promise<void>;
  createWorldSession(body: CreateWorldSession): Promise<WorldSession>;
  worldSession(id: string, signal?: AbortSignal): Promise<WorldSession>;
  stepWorldSession(id: string, body: WorldStepRequest): Promise<WorldStepResponse>;
  resetWorldSession(id: string, body?: WorldResetRequest): Promise<WorldSession>;
  rolloutWorldSession(id: string, body: WorldRolloutRequest): Promise<WorldRolloutResponse>;
  deleteWorldSession(id: string): Promise<void>;

  rlAgents(signal?: AbortSignal): Promise<LabelAgent[]>;
  rlBaseModels(signal?: AbortSignal): Promise<RlBaseModel[]>;
  registerRlBaseModel(req: RegisterRlBaseModel): Promise<RlBaseModel>;
  rlEnvs(params?: RlEnvsQuery, signal?: AbortSignal): Promise<RlEnv[]>;
  createRlEnv(req: CreateRlEnvRequest): Promise<RlEnv>;
  generateRlEnvs(req: GenerateRlEnvsRequest): Promise<GenerateRlEnvsResponse>;
  rlEnv(id: string, signal?: AbortSignal): Promise<RlEnv>;
  deleteRlEnv(id: string): Promise<void>;
  rlEnvPreviewUrl(id: string, seed?: number, step?: number): string;
  rlRuns(signal?: AbortSignal): Promise<RlRun[]>;
  createRlRun(cfg: RlRunConfig): Promise<RlRun>;
  rlRun(id: string, signal?: AbortSignal): Promise<RlRun>;
  stopRlRun(id: string): Promise<RlRun>;
  deleteRlRun(id: string): Promise<void>;
  rlRunMetrics(id: string, signal?: AbortSignal): Promise<RlRunMetrics>;
  rlRunEvents(id: string, handlers: RlEventHandlers): () => void;
  rlPolicies(signal?: AbortSignal): Promise<RlPolicy[]>;
  deleteRlPolicy(id: string): Promise<void>;
  rlPolicyWeightsUrl(id: string): string;
}

const enc = encodeURIComponent;
const sanitizeFile = (name: string) => name.replace(/[^A-Za-z0-9._-]/g, '_');
const isAbort = (e: unknown) => e instanceof DOMException && e.name === 'AbortError';
const NET_HINT = 'Is folo serve running? Check the server URL in Settings.';
type ErrShape = { error?: { code?: string; message?: string; hint?: string } } | undefined;

export const attachmentName = (header: string | null): string | null => (/filename="?([^";]+)"?/i.exec(header ?? '')?.[1]?.trim() || null);
export const onnxFileName = (modelName: string, half: boolean, decode = false): string => `${sanitizeFile(modelName)}${decode ? '-decoded' : ''}${half ? '-f16' : ''}.onnx`;
export const f16FileName = (modelName: string): string => `${sanitizeFile(modelName)}-f16.folo`;

/** Builds a query string from defined, non-empty values only. */
export function qs(params: Record<string, string | number | boolean | undefined | null>): string {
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

  #answered(res: Response, seen: number): void { if (res.status === 401 || res.status === 403) this.access?.refused(seen); }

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
    try { res = await fetch(`${this.base}/api${path}`, init); } catch (e) { this.#netErr(e, request); }
    this.reach?.ok();
    this.#answered(res, seen);
    return res;
  }

  async #req<T>(method: string, path: string, body?: unknown, signal?: AbortSignal, onResponse?: (res: Response) => void): Promise<T> {
    const init: RequestInit = { method, signal, headers: { accept: 'application/json' } };
    if (body instanceof FormData) init.body = body;
    else if (body !== undefined) { init.body = JSON.stringify(body); init.headers = { ...init.headers, 'content-type': 'application/json' }; }
    const request = `${method} /api${path.split('?')[0]}`;
    const res = await this.#fetchRaw(path, init, request);
    if (res.status === 204) return undefined as T;
    const text = await res.text();
    let json: unknown;
    try { json = text ? JSON.parse(text) : undefined; }
    catch { throw new ApiError(res.status, 'bad_response', `The server sent a response that is not JSON (HTTP ${res.status}).`, null, request); }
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
  #list = async <T>(path: string, key: string, signal?: AbortSignal): Promise<T[]> => (await this.#envelope<Record<string, T[]>>(path, key, false, signal))[key]!;

  async #envelope<T extends object>(path: string, key: string, paged: boolean, signal?: AbortSignal): Promise<T> {
    const json = await this.#get<Record<string, unknown> | undefined>(path, signal);
    const ok = json !== null && typeof json === 'object' && !Array.isArray(json) && Array.isArray(json[key]) && (!paged || typeof json.total === 'number');
    if (!ok) {
      throw new ApiError(200, 'bad_response', `The server sent an answer of an unexpected shape (${paged ? `no page of ${key}` : `no list of ${key}`}).`, 'Is the server a FOLO server of the same version as Studio?', `GET /api${path.split('?')[0]}`);
    }
    return json as T;
  }

  async #fetchBinary<T>(path: string, what: string, read: (res: Response) => Promise<T>, signal?: AbortSignal, request?: string): Promise<T> {
    const res = await this.#fetchRaw(path, { signal }, request);
    if (!res.ok) {
      const err = ((await res.json().catch(() => undefined)) as ErrShape)?.error;
      throw new ApiError(res.status, err?.code ?? `http_${res.status}`, err?.message ?? `Could not download ${what} (HTTP ${res.status}).`, err?.hint, request);
    }
    try { return await read(res); } catch (e) { this.#netErr(e, request); }
  }
  #weightsFile = (id: string, query: string, fallback: string, what: string, signal?: AbortSignal) =>
    this.#fetchBinary(`/models/${enc(id)}/weights${query}`, what, async (r) => new File([await r.blob()], attachmentName(r.headers.get('content-disposition')) ?? fallback, { type: 'application/octet-stream' }), signal);

  #p = (prefix: string, id: string, tail = '') => `${prefix}/${enc(id)}${tail}`;

  // ---------- System & datasets ----------
  async health(signal?: AbortSignal) { const h = await this.#get<Health>('/health', signal); this.#archs.noteCapabilities(h); return h; }
  async system(signal?: AbortSignal) { const sys = await this.#get<SystemInfo>('/system', signal); this.#archs.noteCapabilities(sys); return sys; }
  throughput = (signal?: AbortSignal) => this.#get<ThroughputTable>('/system/throughput', signal);
  benchmark = (body: BenchmarkRequest = {}) => this.#post<BenchmarkReport>('/system/benchmark', body);

  datasets = (signal?: AbortSignal) => this.#list<Dataset>('/datasets', 'datasets', signal);
  dataset = (id: string, signal?: AbortSignal) => this.#get<Dataset>(this.#p('/datasets', id), signal);
  createDataset = (body: CreateDataset) => this.#post<Dataset>('/datasets', body);
  createSyntheticDataset = (body: CreateSyntheticDataset) => this.#post<Dataset>('/datasets/synthetic', body);
  datasetImages = (id: string, q: DatasetImagesQuery, signal?: AbortSignal) => this.#envelope<DatasetImages>(`${this.#p('/datasets', id, '/images')}${qs({ split: q.split, offset: q.offset, limit: q.limit, class: q.class })}`, 'images', true, signal);
  datasetIssues = (id: string, q: DatasetIssuesQuery, signal?: AbortSignal) => this.#get<DatasetIssues>(`${this.#p('/datasets', id, '/issues')}${qs({ kind: q.kind, severity: q.severity, offset: q.offset, limit: q.limit })}`, signal);
  imageUrl = async (datasetId: string, imageId: string, thumb?: number) => `${this.base}/api${this.#p('/datasets', datasetId, `/images/${enc(imageId)}`)}${qs({ thumb })}`;
  deleteDataset = (id: string, opts: { files?: boolean } = {}) => this.#del(this.#p('/datasets', id, opts.files ? '?files=true' : ''));

  // ---------- Models ----------
  async models(signal?: AbortSignal) { return this.#archs.hydrateModels(await this.#list<Model>('/models', 'models', signal), signal); }
  async model(id: string, signal?: AbortSignal): Promise<Model> {
    let headerArch: string | null = null;
    const m = await this.#get<Model>(this.#p('/models', id), signal, (res) => { headerArch = res.headers.get('x-folo-arch')?.trim() ?? null; });
    return this.#archs.recordModelProbe(m, isArch(headerArch) ? headerArch : null);
  }
  modelEval = (id: string, signal?: AbortSignal) => this.#get<ModelEval>(this.#p('/models', id, '/eval'), signal);
  profileModel = (id: string, body: InferenceProfileRequest = {}, signal?: AbortSignal) => this.#post<InferenceProfileReport>(this.#p('/models', id, '/profile'), body, signal);
  valModel = (body: ValRequest, signal?: AbortSignal) => this.#post<ValReport>('/val', body, signal);
  exportModel = (id: string, format: ExportFormat, switches?: OnnxSwitches) => this.#post<ExportResult>(this.#p('/models', id, '/export'), format === 'onnx' && switches ? { format, ...switches } : { format });
  modelWeights = (id: string, signal?: AbortSignal, format: WeightsFormat = 'f16') => this.#fetchBinary(this.#p('/models', id, `/weights${format === 'stored' ? '' : '?format=f16'}`), 'the model', (r) => r.arrayBuffer(), signal);
  onnxFile = (id: string, switches: OnnxSwitches, signal?: AbortSignal) => {
    const on = (k: keyof OnnxSwitches) => (switches[k] ? 'true' : undefined);
    return this.#weightsFile(id, qs({ format: 'onnx', decode: on('decode'), dynamic: on('dynamic'), half: on('half') }), onnxFileName('model', !!switches.half, !!switches.decode), 'the ONNX file', signal);
  };
  f16File = (id: string, signal?: AbortSignal) => this.#weightsFile(id, '?format=f16', f16FileName('model'), 'the model', signal);
  async modelWeightsTag(id: string, signal?: AbortSignal, format: WeightsFormat = 'f16') {
    const seen = this.access?.checks ?? 0;
    try {
      const res = await fetch(`${this.base}/api${this.#p('/models', id, `/weights${format === 'stored' ? '' : '?format=f16'}`)}`, { method: 'HEAD', signal });
      this.reach?.ok(); this.#answered(res, seen);
      return res.ok ? res.headers.get('etag') : null;
    } catch { return null; }
  }

  // ---------- Runs & inference ----------
  async runs(signal?: AbortSignal) { return this.#archs.hydrateRuns(await this.#list<Run>('/runs', 'runs', signal), signal); }
  async run(id: string, signal?: AbortSignal) { return this.#archs.hydrateRun(await this.#get<Run>(this.#p('/runs', id), signal), signal); }
  async createRun(config: TrainConfig, opts?: CreateRunOptions) {
    const run = await this.#post<Run>('/runs', opts?.max_preempt_retries !== undefined ? { ...config, max_preempt_retries: opts.max_preempt_retries } : config);
    this.#archs.recordRun(run.id, config.arch);
    return this.#archs.promoteRun(run);
  }
  estimateRun = (config: TrainConfig, signal?: AbortSignal) => this.#post<RunEstimate>('/runs/estimate', config, signal);
  async stopRun(id: string) { return this.#archs.promoteRun(await this.#post<Run>(this.#p('/runs', id, '/stop'))); }
  async resumeRun(id: string, device?: string) { return this.#archs.promoteRun(await this.#post<Run>('/runs', device ? { resume_run_id: id, device } : { resume_run_id: id })); }
  deleteRun = (id: string) => this.#del(this.#p('/runs', id));
  async moveRun(id: string, req: QueueRequest) { return this.#archs.promoteRun(await this.#post<Run>(this.#p('/runs', id, '/queue'), req)); }
  async runCli(id: string, signal?: AbortSignal) { const cmd = await this.#get<CliCommand>(this.#p('/runs', id, '/cli'), signal); this.#archs.recordRunCli(id, cmd); return cmd; }
  runMetrics = (id: string, signal?: AbortSignal, every?: number) => this.#get<RunMetrics>(`${this.#p('/runs', id, '/metrics')}${qs({ every })}`, signal);
  runLogs = (id: string, limit?: number, signal?: AbortSignal) => this.#get<RunLogs>(`${this.#p('/runs', id, '/logs')}${qs({ limit })}`, signal);
  runSamples = (id: string, epoch?: number, signal?: AbortSignal) => this.#get<RunSamples>(`${this.#p('/runs', id, '/samples')}${qs({ epoch })}`, signal);
  runEvents = (id: string, handlers: RunEventHandlers) => this.#stream(this.#p('/runs', id, '/events'), RUN_EVENTS, handlers);

  predict(input: PredictInput, opts: PredictOptions, signal?: AbortSignal) {
    if (input.kind === 'file') {
      const fd = new FormData();
      fd.set('image', input.file); fd.set('model_id', opts.model_id);
      for (const k of ['preset', 'conf', 'iou', 'max_det', 'rect', 'fusion', 'fusion_iou', 'score', 'nms_kind', 'iou_alpha', 'refine_edges'] as const) {
        if (opts[k] !== undefined) fd.set(k, String(opts[k]));
      }
      for (const k of ['tile', 'tta'] as const) if (opts[k] !== undefined) fd.set(k, JSON.stringify(opts[k]));
      return this.#post<Prediction>('/predict', fd, signal);
    }
    const body: Record<string, unknown> = { model_id: opts.model_id, dataset_id: input.dataset_id, image_id: input.image_id };
    for (const k of ['preset', 'conf', 'iou', 'max_det', 'rect', 'fusion', 'fusion_iou', 'score', 'nms_kind', 'iou_alpha', 'refine_edges', 'tile', 'tta'] as const) {
      if (opts[k] !== undefined) body[k] = opts[k];
    }
    return this.#post<Prediction>('/predict', body, signal);
  }

  // ---------- Cloud compute ----------
  cloudProviders = (signal?: AbortSignal) => this.#list<CloudProvider>('/cloud/providers', 'providers', signal);
  cloudConnections = (signal?: AbortSignal) => this.#list<CloudConnection>('/cloud/connections', 'connections', signal);
  connectCloud = (body: ConnectCloud) => this.#post<CloudConnection>('/cloud/connections', body);
  checkCloudConnection = (id: string) => this.#post<CloudConnection>(this.#p('/cloud/connections', id, '/check'));
  disconnectCloud = (id: string) => this.#del(this.#p('/cloud/connections', id));
  cloudOffers = (id: string, signal?: AbortSignal, refresh = false) => this.#envelope<CloudOfferList>(`${this.#p('/cloud/connections', id, '/offers')}${qs({ refresh: refresh ? 'true' : undefined })}`, 'offers', false, signal);
  cloudInstances = (signal?: AbortSignal) => this.#list<CloudInstance>('/cloud/instances', 'instances', signal);
  terminateCloudInstance = (id: string) => this.#del<CloudInstance>(this.#p('/cloud/instances', id));

  // ---------- Agent labeling ----------
  #lbl = (id: string, tail = '') => this.#p('/label/jobs', id, tail);
  labelAgents = (signal?: AbortSignal) => this.#list<LabelAgent>('/label/agents', 'agents', signal);
  labelJobs = (signal?: AbortSignal) => this.#list<LabelJob>('/label/jobs', 'jobs', signal);
  labelJob = (id: string, signal?: AbortSignal) => this.#get<LabelJob>(this.#lbl(id), signal);
  createLabelJob = (body: CreateLabelJob, signal?: AbortSignal) => this.#post<LabelJob>('/label/jobs', body, signal);
  updateLabelJob = (id: string, body: UpdateLabelJob) => this.#put<LabelJob>(this.#lbl(id), body);
  deleteLabelJob = (id: string) => this.#del(this.#lbl(id));
  labelImages = (jobId: string, q: LabelImagesQuery = {}, signal?: AbortSignal) => this.#envelope<LabelImagePage>(`${this.#lbl(jobId, '/images')}${qs({ status: q.status, reviewed: q.reviewed, ids: q.ids?.join(','), offset: q.offset, limit: q.limit })}`, 'images', true, signal);
  async addLabelImages(jobId: string, files: File[], onprogress?: (p: UploadProgress) => void, meta?: readonly UploadImageMeta[], signal?: AbortSignal) {
    const resolved = resolveUploadMeta(files, meta);
    const send = (chunk: File[], offset: number) => {
      const fd = new FormData();
      for (const f of chunk) fd.append('image', f, f.name);
      const chunkMeta = sliceChunkMeta(chunk, offset, resolved);
      if (chunkMeta) fd.append('meta', JSON.stringify(chunkMeta));
      return this.#post<LabelImagesAdded>(this.#lbl(jobId, '/images'), fd, signal);
    };
    return (await uploadInChunks(files, send, onprogress, resolved, undefined, signal)) ?? { added: [], skipped: [], job: await this.labelJob(jobId, signal) };
  }
  importLabelImages = (jobId: string, path: string) => this.#post<LabelImagesAdded>(this.#lbl(jobId, '/images'), { path });
  updateLabelImage = (jobId: string, imageId: string, boxes: Box[], expect?: string) => this.#put<LabelImage>(this.#lbl(jobId, `/images/${enc(imageId)}`), { boxes, expect });
  reviewLabelImage = (jobId: string, imageId: string, reviewed: boolean, expect?: string) => this.#put<LabelImage>(this.#lbl(jobId, `/images/${enc(imageId)}`), { reviewed, expect });
  deleteLabelImage = (jobId: string, imageId: string) => this.#del(this.#lbl(jobId, `/images/${enc(imageId)}`));
  startLabeling = (jobId: string, body: StartLabeling) => this.#post<LabelJob>(this.#lbl(jobId, '/start'), body);
  stopLabeling = (jobId: string) => this.#post<LabelJob>(this.#lbl(jobId, '/stop'));
  labelEvents = (jobId: string, handlers: LabelEventHandlers) => this.#stream(this.#lbl(jobId, '/events'), LABEL_EVENTS, handlers);
  labelLogs = (jobId: string, limit?: number, signal?: AbortSignal) => this.#get<{ lines: LogLine[] }>(`${this.#lbl(jobId, '/logs')}${qs({ limit })}`, signal);
  previewLabelDataset = (jobId: string, body: LabelDatasetRequest, signal?: AbortSignal) => this.#post<LabelSplitSummary>(this.#lbl(jobId, '/dataset/preview'), body, signal);
  createLabelDataset = (jobId: string, body: LabelDatasetRequest, signal?: AbortSignal) => this.#post<Dataset>(this.#lbl(jobId, '/dataset'), body, signal);
  labelImageUrl = async (jobId: string, imageId: string, thumb?: number) => `${this.base}/api${this.#lbl(jobId, `/images/${enc(imageId)}`)}${qs({ thumb })}`;

  // ---------- Vision benchmarks ----------
  #bn = (id: string, tail = '') => this.#p('/bench/benchmarks', id, tail);
  benchCatalog = (signal?: AbortSignal) => this.#get<BenchCatalog>('/bench/catalog', signal);
  benches = (signal?: AbortSignal) => this.#list<Bench>('/bench/benchmarks', 'benchmarks', signal);
  bench = (id: string, signal?: AbortSignal) => this.#get<Bench>(this.#bn(id), signal);
  createBench = (body: CreateBench) => this.#post<Bench>('/bench/benchmarks', body);
  updateBench = (id: string, body: UpdateBench) => this.#put<Bench>(this.#bn(id), body);
  deleteBench = (id: string) => this.#del(this.#bn(id));
  designBench = (id: string, body: DesignBench, signal?: AbortSignal) => this.#post<BenchDesign>(this.#bn(id, '/design'), body, signal);
  benchImages = (id: string, q: BenchImagesQuery = {}, signal?: AbortSignal) => this.#envelope<BenchImagePage>(`${this.#bn(id, '/images')}${qs({ offset: q.offset, limit: q.limit, condition: q.condition, severity: q.severity })}`, 'images', true, signal);
  benchImageUrl = async (id: string, imageId: string, opts: BenchImageOptions = {}) => `${this.base}/api${this.#bn(id, `/images/${enc(imageId)}`)}${qs({ condition: opts.condition, severity: opts.severity, thumb: opts.thumb })}`;
  benchEntries = (id: string, signal?: AbortSignal) => this.#list<BenchEntry>(this.#bn(id, '/entries'), 'entries', signal);
  startBenchEntry = (id: string, body: StartBenchEntry) => this.#post<BenchEntry>(this.#bn(id, '/entries'), body);
  benchEntry = (id: string, entryId: string, signal?: AbortSignal) => this.#get<BenchEntry>(this.#bn(id, `/entries/${enc(entryId)}`), signal);
  benchResult = (id: string, entryId: string, signal?: AbortSignal) => this.#get<BenchResult>(this.#bn(id, `/entries/${enc(entryId)}/result`), signal);
  benchEntryImages = (id: string, entryId: string, q: BenchEntryImagesQuery = {}, signal?: AbortSignal) => this.#envelope<BenchEntryImagePage>(`${this.#bn(id, `/entries/${enc(entryId)}/images`)}${qs({ sort: q.sort, offset: q.offset, limit: q.limit })}`, 'images', true, signal);
  stopBenchEntry = (id: string, entryId: string) => this.#post<BenchEntry>(this.#bn(id, `/entries/${enc(entryId)}/stop`));
  sendBenchPredictions = (id: string, entryId: string, predictions: BenchPrediction[]) => this.#post<BenchEntry>(this.#bn(id, `/entries/${enc(entryId)}/predictions`), { predictions });
  finishBenchEntry = (id: string, entryId: string) => this.#post<BenchEntry>(this.#bn(id, `/entries/${enc(entryId)}/finish`));
  deleteBenchEntry = (id: string, entryId: string) => this.#del(this.#bn(id, `/entries/${enc(entryId)}`));
  benchLoops = (id: string, signal?: AbortSignal) => this.#list<BenchLoop>(this.#bn(id, '/loops'), 'loops', signal);
  startBenchLoop = (id: string, body: StartBenchLoop) => this.#post<BenchLoop>(this.#bn(id, '/loops'), body);
  benchLoop = (id: string, loopId: string, signal?: AbortSignal) => this.#get<BenchLoop>(this.#bn(id, `/loops/${enc(loopId)}`), signal);
  stopBenchLoop = (id: string, loopId: string) => this.#post<BenchLoop>(this.#bn(id, `/loops/${enc(loopId)}/stop`));
  deleteBenchLoop = (id: string, loopId: string) => this.#del(this.#bn(id, `/loops/${enc(loopId)}`));
  benchEvents = (id: string, handlers: BenchEventHandlers) => this.#stream(this.#bn(id, '/events'), BENCH_EVENTS, handlers);

  // ---------- World models ----------
  worldEnvs = (signal?: AbortSignal) => this.#list<WorldEnvInfo>('/world/envs', 'envs', signal);
  startWorldRl = (config: WorldRlConfig, requestId: string) => this.#post<WorldRlExperiment>(`/world/rl/experiments?request_id=${encodeURIComponent(requestId)}`, config);
  worldRl = (id: string, signal?: AbortSignal) => this.#get<WorldRlExperiment>(this.#p('/world/rl/experiments', id), signal);
  cancelWorldRl = (id: string) => this.#del<WorldRlExperiment>(this.#p('/world/rl/experiments', id));
  worldDatasets = (signal?: AbortSignal) => this.#list<WorldDataset>('/world/datasets', 'datasets', signal);
  worldDataset = (id: string, signal?: AbortSignal) => this.#get<WorldDataset>(this.#p('/world/datasets', id), signal);
  registerWorldDataset = (body: RegisterWorldDataset) => this.#post<WorldDataset>('/world/datasets', body);
  createSyntheticWorldDataset = (body: SyntheticWorldDataset) => this.#post<WorldDataset>('/world/datasets/synthetic', body);
  deleteWorldDataset = (id: string) => this.#del(this.#p('/world/datasets', id));
  worldDatasetEpisodes = (id: string, q: WorldEpisodesQuery = {}, signal?: AbortSignal) => this.#envelope<WorldEpisodePage>(`${this.#p('/world/datasets', id, '/episodes')}${qs({ split: q.split, offset: q.offset, limit: q.limit })}`, 'episodes', true, signal);
  worldEpisode = (datasetId: string, episodeId: string, signal?: AbortSignal) => this.#get<WorldEpisodeDetail>(this.#p('/world/datasets', datasetId, `/episodes/${enc(episodeId)}`), signal);
  worldFrameUrl = async (url: string) => (/^(https?:\/\/|data:|blob:)/.test(url) ? url : `${this.base}${url.startsWith('/') ? '' : '/'}${url}`);
  worldRuns = (signal?: AbortSignal) => this.#list<WorldRun>('/world/runs', 'runs', signal);
  worldRun = (id: string, signal?: AbortSignal) => this.#get<WorldRun>(this.#p('/world/runs', id), signal);
  createWorldRun = (body: CreateWorldRun) => this.#post<WorldRun>('/world/runs', body);
  stopWorldRun = (id: string) => this.#post<WorldRun>(this.#p('/world/runs', id, '/stop'));
  deleteWorldRun = (id: string) => this.#del(this.#p('/world/runs', id));
  worldRunMetrics = (id: string, signal?: AbortSignal) => this.#get<WorldRunMetrics>(this.#p('/world/runs', id, '/metrics'), signal);
  worldRunSamples = (id: string, signal?: AbortSignal) => this.#get<WorldRunSamples>(this.#p('/world/runs', id, '/samples'), signal);
  worldRunEvents = (id: string, handlers: WorldEventHandlers) => this.#stream(this.#p('/world/runs', id, '/events'), WORLD_EVENTS, handlers);
  worldModels = (signal?: AbortSignal) => this.#list<WorldModel>('/world/models', 'models', signal);
  worldModel = (id: string, signal?: AbortSignal) => this.#get<WorldModel>(this.#p('/world/models', id), signal);
  evalWorldModel = (id: string, body: WorldEvalRequest = {}, signal?: AbortSignal) => this.#post<WorldEvalReport>(this.#p('/world/models', id, '/eval'), body, signal);
  exportWorldModel = (id: string, body: WorldExportSpec) => this.#post<WorldExportResult>(this.#p('/world/models', id, '/export'), body);
  worldModelWeights = (id: string, signal?: AbortSignal) => this.#fetchBinary(this.#p('/world/models', id, '/weights'), 'world model weights', (r) => r.arrayBuffer(), signal, `GET /api/world/models/${id}/weights`);
  worldModelWeightsUrl = (id: string) => `${this.base}/api${this.#p('/world/models', id, '/weights')}`;
  deleteWorldModel = (id: string) => this.#del(this.#p('/world/models', id));
  createWorldSession = (body: CreateWorldSession) => this.#post<WorldSession>('/world/sessions', body);
  worldSession = (id: string, signal?: AbortSignal) => this.#get<WorldSession>(this.#p('/world/sessions', id), signal);
  stepWorldSession = (id: string, body: WorldStepRequest) => this.#post<WorldStepResponse>(this.#p('/world/sessions', id, '/step'), body);
  resetWorldSession = (id: string, body: WorldResetRequest = {}) => this.#post<WorldSession>(this.#p('/world/sessions', id, '/reset'), body);
  rolloutWorldSession = (id: string, body: WorldRolloutRequest) => this.#post<WorldRolloutResponse>(this.#p('/world/sessions', id, '/rollout'), body);
  deleteWorldSession = (id: string) => this.#del(this.#p('/world/sessions', id));

  // ---------- Reinforcement learning ----------
  rlAgents = (signal?: AbortSignal) => this.#list<LabelAgent>('/rl/agents', 'agents', signal);
  rlBaseModels = (signal?: AbortSignal) => this.#list<RlBaseModel>('/rl/base-models', 'models', signal);
  registerRlBaseModel = (req: RegisterRlBaseModel) => this.#post<RlBaseModel>('/rl/base-models', req);
  rlEnvs = (params?: RlEnvsQuery, signal?: AbortSignal) =>
    this.#list<RlEnv>(`/rl/envs${qs({ source: params?.source, base_model_id: params?.base_model_id, difficulty: params?.difficulty })}`, 'envs', signal);
  createRlEnv = (req: CreateRlEnvRequest) => this.#post<RlEnv>('/rl/envs', req);
  generateRlEnvs = (req: GenerateRlEnvsRequest) => this.#post<GenerateRlEnvsResponse>('/rl/envs/generate', req);
  rlEnv = (id: string, signal?: AbortSignal) => this.#get<RlEnv>(this.#p('/rl/envs', id), signal);
  deleteRlEnv = (id: string) => this.#del(this.#p('/rl/envs', id));
  rlEnvPreviewUrl = (id: string, seed?: number, step?: number) => `${this.base}/api${this.#p('/rl/envs', id, '/preview')}${qs({ seed, step })}`;
  rlRuns = (signal?: AbortSignal) => this.#list<RlRun>('/rl/runs', 'runs', signal);
  createRlRun = (cfg: RlRunConfig) => this.#post<RlRun>('/rl/runs', cfg);
  rlRun = (id: string, signal?: AbortSignal) => this.#get<RlRun>(this.#p('/rl/runs', id), signal);
  stopRlRun = (id: string) => this.#post<RlRun>(this.#p('/rl/runs', id, '/stop'));
  deleteRlRun = (id: string) => this.#del(this.#p('/rl/runs', id));
  rlRunMetrics = (id: string, signal?: AbortSignal) => this.#get<RlRunMetrics>(this.#p('/rl/runs', id, '/metrics'), signal);
  rlRunEvents = (id: string, handlers: RlEventHandlers) => this.#stream(this.#p('/rl/runs', id, '/events'), RL_EVENTS, handlers);
  rlPolicies = (signal?: AbortSignal) => this.#list<RlPolicy>('/rl/policies', 'policies', signal);
  deleteRlPolicy = (id: string) => this.#del(this.#p('/rl/policies', id));
  rlPolicyWeightsUrl = (id: string) => `${this.base}/api${this.#p('/rl/policies', id, '/weights')}`;
}
