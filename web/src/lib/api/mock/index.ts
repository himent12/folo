// In-browser mock of the Studio API (`?mock=1`, scenarios in `./scenario`): agent labeling, vision benchmarks, and inference.
// Extends `./trainingApi` (runs, cloud compute), which extends `./server` (state, request gate, system, datasets, models).

import { ApiError, type Api, type BenchEventHandlers, type LabelEventHandlers } from '../client';
import type {
  Bench, BenchCatalog, BenchDesign, BenchEntry, BenchEntryImagePage, BenchEntryImagesQuery, BenchImageOptions,
  BenchImagePage, BenchImagesQuery, BenchLoop, BenchPrediction, BenchResult, Box, CreateBench, CreateLabelJob,
  Dataset, DesignBench, LabelAgent, LabelDatasetRequest, LabelImage, LabelImagePage, LabelImagesAdded,
  LabelImagesQuery, LabelJob, LogLine, PredictBox, PredictInput, PredictOptions, Prediction, StartBenchEntry,
  StartBenchLoop, StartLabeling, UpdateBench, UpdateLabelJob,
} from '../types';
import { uploadInChunks, type UploadProgress } from '../upload';
import { MockBench } from './bench';
import { seedBenches } from './benchSeed';
import { image, imageIndex, toDataset } from './datasets';
import { mockAgents } from './label';
import { hash, rng } from './rng';
import { archInfo } from './runs';
import { STALE_AFTER } from './scenario';
import { MockTrainingApi } from './trainingApi';
import { imageSize, inventBoxes, predictBoxes, round, sleep, withDuplicates, type Scored } from './util';

export type { Scenario } from './scenario';
export { capabilities } from './scenario';

export class MockApi extends MockTrainingApi implements Api {
  /** Shared SSE poll-loop setup for labeling and benchmark streams. */
  #pollStream(
    enabled: boolean,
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
    }, 250);
    return () => {
      clearTimeout(t0);
      clearInterval(timer);
      unsub();
    };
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
    return this.#pollStream(this.labeling(), (state) => h.connection?.(state), () => this.state.label.subscribe(jobId, h), () => h.job?.(this.state.label.job(jobId, Date.now())), (now) => this.state.label.tick(jobId, now));
  }

  // ---------- vision benchmarks ----------

  #benchSeeded = false;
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
    return this.#pollStream(
      enabled,
      (state) => h.connection?.(state),
      () => this.#benchState().subscribe(id, h),
      () => h.bench?.(this.#benchState().get(id, Date.now())),
      (now) => this.#benchState().tick(id, now),
    );
  }

  // ---------- inference ----------

  modelWeightsTag(_id?: string, _signal?: AbortSignal, _format?: 'f16' | 'stored'): Promise<string | null> { return Promise.resolve(null); }
  modelWeights(id: string, _signal?: AbortSignal, _format?: 'f16' | 'stored'): Promise<ArrayBuffer> { return Promise.reject(new ApiError(501, 'not_implemented', `Demo model ${id} has no weights file.`)); }
  predict(input: PredictInput, opts: PredictOptions): Promise<Prediction> { return this.#predict(input, opts, true); }
  predictInPage(input: PredictInput, opts: PredictOptions): Promise<Prediction> { return this.#predict(input, opts, false); }

  #warm = new Set<string>();

  async #predict(input: PredictInput, opts: PredictOptions, server: boolean): Promise<Prediction> {
    const m = (await this.models()).find((x) => x.id === opts.model_id);
    if (!m) throw new ApiError(404, 'model_not_found', `No model with id ${opts.model_id}.`);
    if (server && this.scenario === 'oom' && m.arch !== 'folo-n')
      throw new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (wgpu backend: Out of Memory)', 'lower `batch` or `imgsz`, or use a smaller `arch` (folo-n, folo-s)');
    let width: number;
    let height: number;
    let boxes: Scored[];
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
