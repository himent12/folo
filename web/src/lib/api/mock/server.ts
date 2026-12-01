// Mock server base: shared state, request gate/scheduler, System, Datasets, and Models endpoints.

import { ApiError, f16FileName, onnxFileName } from '../client';
import type {
  Arch, BenchmarkReport, BenchmarkRequest, Capabilities, CloudConnection, CreateDataset, CreateSyntheticDataset,
  Dataset, DatasetImages, DatasetImagesQuery, DatasetIssues, DatasetIssuesQuery, ExportFormat, ExportResult,
  GpuPool, Health, IssueCounts, Model, ModelEval, OnnxSwitches, Split, SystemInfo, ThroughputTable, ValReport, ValRequest,
} from '../types';
import { FOLO2_FEATURE } from '../../arch';
import { BENCH_FEATURE, BENCH_GENERATED_FEATURE } from '../../bench/rules';
import { CLOUD_SPOT_RESUME_FEATURE } from '../../cloud';
import { LABEL_FEATURE } from '../../label';
import { MockBench } from './bench';
import { seedConnection } from './cloud';
import { image, imageIndex, indices, issues, specs, stats, toDataset, total, type MockDatasetSpec } from './datasets';
import { synthEvaluation, toModelEval } from './evaluation';
import { mockAgents, MockLabeling } from './label';
import { renderImage } from './render';
import { hash, smoothNoise } from './rng';
import { GPU_NAME, archInfo, bestOf, epochAt, progressAt, toRun, type RunProfile } from './runs';
import { profiles } from './runSeed';
import { capabilities, STALE_AFTER, type Scenario } from './scenario';
import { CPU_NAME, MockThroughput } from './throughput';
import { clamp, DAY, iso, mean, normPath, pageSlice, r3, r4, round, shortId, sleep, UrlCache } from './util';

export { sleep } from './util';

const COCO_ABOUT = 'folo-n trained from scratch on COCO train2017 at 640 px (EMA weights, f32, unfused: fine-tune or predict); examples/coco';
const COCO80: readonly string[] = (
  'person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,' +
  'elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,' +
  'surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,' +
  'couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,' +
  'scissors,teddy bear,hair drier,toothbrush'
).split(',');

export class MockState {
  t0!: number;
  runs!: RunProfile[];
  datasets!: MockDatasetSpec[];
  nextId = 1;
  queue!: string[];
  throughput!: MockThroughput;
  created = new Set<string>();
  label!: MockLabeling;
  bench!: MockBench;
  connections!: CloudConnection[];
  cloudOn!: boolean;
  unplugged = false;
  ampRefused = false;
}

export class MockServer {
  readonly mock = true;
  protected readonly state = new MockState();
  #extraModels: Model[] = [];
  #images = new UrlCache(900);
  #probing = false;

  constructor(readonly scenario: Scenario = 'normal', readonly latency = 140) {
    this.state.t0 = Date.now();
    this.state.runs = scenario === 'empty' ? [] : profiles(this.state.t0, scenario);
    this.state.datasets = scenario === 'empty' ? [] : [...specs];
    this.state.throughput = new MockThroughput(this.state.t0);
    this.state.label = new MockLabeling(this.state.t0, scenario !== 'empty', scenario === 'all-agents');
    this.state.bench = new MockBench(this.state.t0, {
      models: () => this.allModels(),
      datasets: () => this.state.datasets,
      labeling: this.state.label,
      agents: () => mockAgents(this.scenario === 'all-agents'),
    });
    this.state.bench.designFails = scenario === 'bench-agent-fails';
    this.state.cloudOn = !['cloud-off', 'no-throughput'].includes(scenario);
    this.state.connections = this.state.cloudOn && !['empty', 'cloud-none'].includes(scenario) ? [seedConnection(this.state.t0, scenario === 'cloud-trouble')] : [];
    this.state.queue = this.state.runs.filter((p) => p.startedAt === null && !p.terminal).sort((a, b) => a.createdAt - b.createdAt).map((p) => p.id);
  }

  protected schedule(now: number) {
    if (!this.state.queue.length) return;
    const busy = this.state.runs.some(
      (p) => !p.cloud && !this.state.queue.includes(p.id) && ((p.startedAt !== null && p.startedAt > now) || ['running', 'stopping'].includes(progressAt(p, now).status)),
    );
    if (busy) return;
    const p = this.state.runs.find((r) => r.id === this.state.queue[0]);
    this.state.queue.shift();
    if (p) p.startedAt = Math.max(now + 1500, p.createdAt + 1500);
  }

  protected async call<T>(fn: () => T, latency?: number): Promise<T> {
    if (this.scenario === 'loading') return new Promise<T>(() => {});
    const ms = latency ?? this.latency;
    if (this.latency > 0 && ms > 0) await sleep(ms * (0.7 + 0.6 * Math.random()));
    if (this.scenario === 'error' || ((this.scenario === 'stale' || this.scenario === 'stale-lists') && Date.now() - this.state.t0 > STALE_AFTER))
      throw new ApiError(0, 'network', 'Cannot reach the FOLO server.', 'Is folo serve running? Check the server URL in Settings.');
    this.schedule(Date.now());
    return fn();
  }

  protected spec(id: string): MockDatasetSpec {
    const s = this.state.datasets.find((d) => d.id === id);
    if (!s) throw new ApiError(404, 'dataset_not_found', `No dataset with id ${id}.`, 'List datasets with GET /api/datasets.');
    return s;
  }

  protected findModel(id: string): Model {
    const m = this.allModels().find((x) => x.id === id);
    if (!m) throw new ApiError(404, 'model_not_found', `No model with id ${id}.`);
    return m;
  }

  protected noRoute = (path: string) => new ApiError(404, 'not_found', `No route for ${path}.`);
  protected capabilities = (): Capabilities => capabilities(this.state.ampRefused ? 'tensor-cores-off' : this.scenario);
  protected labeling = () => this.scenario !== 'no-labeling' && this.scenario !== 'no-throughput';
  protected benching = () => this.scenario !== 'no-bench' && this.labeling();

  // ---------- system ----------

  health(): Promise<Health> {
    return this.call(() => ({ status: 'ok' as const, version: '0.1.0', api: 'v1', mock: true }), 20);
  }

  #trainingHere = () => this.state.runs.some((p) => !p.cloud && progressAt(p, Date.now()).status === 'running');

  protected gpus(): SystemInfo['gpus'] {
    const t = Date.now() / 1000;
    const gpus: SystemInfo['gpus'] = [{
      ordinal: 0, name: GPU_NAME, backend: this.scenario === 'no-tensor-cores' ? 'dx12' : 'vulkan',
      memory_bytes: 16 * 2 ** 30, util: this.#trainingHere() ? round(0.91 + 0.04 * smoothNoise(5, t / 2), 3) : 0.02,
    }];
    if (this.scenario === 'gpu-unplugged' && !this.state.unplugged)
      gpus.push({ ordinal: 1, name: 'NVIDIA GeForce RTX 3060', backend: 'vulkan', memory_bytes: 12 * 2 ** 30, util: 0 });
    return gpus;
  }

  #gpuPool(): GpuPool | undefined {
    if (this.scenario === 'empty' || this.scenario === 'no-throughput') return undefined;
    const peak = Math.round(5.31 * 2 ** 30);
    return this.#trainingHere()
      ? { device: 'gpu:0', live_bytes: Math.round(4.62 * 2 ** 30), cached_bytes: Math.round(0.88 * 2 ** 30), peak_live_bytes: peak }
      : { device: 'gpu:0', live_bytes: 0, cached_bytes: 0, peak_live_bytes: peak };
  }

  system(): Promise<SystemInfo> {
    return this.call(() => {
      const t = Date.now() / 1000;
      const pool = this.#gpuPool();
      return {
        cpu: { name: CPU_NAME, threads: 32, util: round(0.27 + 0.08 * smoothNoise(3, t / 4), 3) },
        memory: { used_bytes: Math.round((21.4 + 0.3 * smoothNoise(4, t / 9)) * 2 ** 30), total_bytes: 64 * 2 ** 30 },
        gpus: this.gpus(),
        features: [
          ...(this.scenario === 'no-throughput'
            ? ['export_onnx_switches', 'queue_control', 'weights_onnx']
            : ['export_onnx_switches', 'export_dynamic_axes', 'queue_control', 'weights_onnx', 'throughput', 'run_estimate', 'benchmark', 'run_cli', 'threshold_calibration', FOLO2_FEATURE]),
          ...(this.scenario === 'no-wasm' ? [] : ['web_wasm']),
          ...(this.labeling() ? [LABEL_FEATURE] : []),
          ...(this.benching() ? [BENCH_FEATURE, BENCH_GENERATED_FEATURE] : []),
          ...(this.state.cloudOn ? ['cloud', CLOUD_SPOT_RESUME_FEATURE] : []),
        ],
        capabilities: this.capabilities(),
        ...(pool ? { gpu_pool: pool } : {}),
        ...(this.scenario !== 'no-throughput'
          ? { cpu_simd: { avx2: true, avx_vnni: true, avx512_vnni: false, neon: false, int8_fast: true, int8_kernel: 'AVX-VNNI' } }
          : {}),
      };
    }, 60);
  }

  throughput(): Promise<ThroughputTable> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute('GET /api/system/throughput');
      return this.state.throughput.table();
    }, 80);
  }

  async benchmark(body: BenchmarkRequest = {}): Promise<BenchmarkReport> {
    if (this.scenario === 'no-throughput') return this.call(() => Promise.reject(this.noRoute('POST /api/system/benchmark')));
    const now = Date.now();
    const active = this.state.runs.find((p) => this.state.created.has(p.id) && !p.cloud && ['queued', 'running', 'stopping'].includes(progressAt(p, now).status));
    const err = this.#probing
      ? new ApiError(409, 'run_active', 'A benchmark probe is already running.', 'Wait for it to finish.')
      : active
        ? new ApiError(409, 'run_active', `Run ${active.name} is ${progressAt(active, now).status}.`, 'Measure when it has finished, or stop it first.')
        : null;
    if (err) return this.call(() => Promise.reject(err), 60);
    this.#probing = true;
    const t = Date.now();
    try {
      if (this.scenario === 'loading') return await new Promise<BenchmarkReport>(() => {});
      if (this.latency > 0) await sleep(1500);
      if (this.scenario === 'error') throw new ApiError(0, 'network', 'Cannot reach the FOLO server.', 'Is folo serve running? Check the server URL in Settings.');
      return this.state.throughput.probe(body, Date.now(), (Date.now() - t) / 1000);
    } finally {
      this.#probing = false;
    }
  }

  // ---------- datasets ----------

  datasets(): Promise<Dataset[]> { return this.call(() => this.state.datasets.map((s) => toDataset(s, this.state.t0, false))); }
  dataset(id: string): Promise<Dataset> { return this.call(() => toDataset(this.spec(id), this.state.t0, true)); }

  createDataset(body: CreateDataset): Promise<Dataset> {
    return this.call(() => {
      const path = body.path.trim().replace(/^(["'])(.*)\1$/s, '$2').trim();
      if (!/^([A-Za-z]:[\\/]|[\\/])/.test(path))
        throw new ApiError(400, 'invalid_body', `'${path}' is not a full path`, "use the folder's full path on the machine running folo serve, such as D:/data/my-dataset");
      const known = this.state.datasets.find((d) => normPath(d.path) === normPath(path));
      if (known) return toDataset(known, this.state.t0, true);
      throw new ApiError(400, 'dataset_not_found_on_disk', `No YOLO or COCO dataset found at ${path}.`, 'The mock server cannot read your disk; connect to folo serve to register folders.');
    }, 400);
  }

  createSyntheticDataset(body: CreateSyntheticDataset): Promise<Dataset> {
    return this.call(() => {
      const n = body.images;
      if (!Number.isInteger(n) || n < 0) throw new ApiError(422, 'invalid_body', 'images: invalid type: expected u64');
      if (n < 1 || n > 100_000) throw new ApiError(400, 'invalid_body', 'images must be in 1..=100000');
      const train = Math.round(n * 0.8);
      const classes = (body.classes.length ? body.classes : ['circle', 'square', 'triangle']).slice(0, 6);
      const spec: MockDatasetSpec = {
        ...specs.find((s) => s.id === 'ds_shapes')!,
        id: shortId('ds', body.name + this.state.nextId++), name: body.name, path: `D:/data/${body.name}`,
        classes, classWeights: classes.map(() => 1), classShape: classes.map(() => 'square' as const),
        splits: { train, val: n - train, test: 0 }, width: body.imgsz, height: body.imgsz,
        seed: body.seed, createdAgoS: (this.state.t0 - Date.now()) / 1000,
      };
      this.state.datasets.unshift(spec);
      return toDataset(spec, this.state.t0, true);
    }, 900);
  }

  datasetImages(id: string, q: DatasetImagesQuery): Promise<DatasetImages> {
    return this.call(() => {
      const s = this.spec(id);
      const idx = indices(s, q.split, q.class);
      const count = idx ? idx.length : total(s);
      const offset = Math.max(0, q.offset ?? 0);
      const limit = Math.max(0, Math.min(500, q.limit ?? 100));
      const images = [];
      for (let i = offset; i < Math.min(count, offset + limit); i++) images.push(image(s, idx ? idx[i]! : i));
      return { total: count, images };
    }, 90);
  }

  datasetIssues(id: string, q: DatasetIssuesQuery): Promise<DatasetIssues> {
    return this.call(() => {
      const all = issues(this.spec(id));
      const matching = all.filter((i) => (!q.kind || i.kind === q.kind) && (!q.severity || i.severity === q.severity));
      const counts: IssueCounts = { error: 0, warning: 0, info: 0, by_kind: {} };
      for (const i of all) {
        counts[i.severity]++;
        counts.by_kind[i.kind] = (counts.by_kind[i.kind] ?? 0) + 1;
      }
      return { total: matching.length, issues: pageSlice(matching, q.offset, q.limit, 1000), counts };
    }, 120);
  }

  imageUrl(datasetId: string, imageId: string, thumb?: number): Promise<string> {
    return this.#images.get(`${datasetId}/${imageId}/${thumb ?? 0}`, async () => {
      const s = this.spec(datasetId);
      const index = imageIndex(imageId);
      return renderImage(s, image(s, index), index, thumb);
    });
  }

  deleteDataset(id: string, opts: { files?: boolean } = {}): Promise<void> {
    return this.call(() => {
      if (opts.files) throw new ApiError(400, 'invalid_query', "this dataset's folder is not one this server wrote; its files are never deleted");
      this.spec(id);
      this.state.datasets = this.state.datasets.filter((d) => d.id !== id);
    });
  }

  // ---------- models ----------

  protected allModels(): Model[] {
    const now = Date.now();
    const out: Model[] = [...this.#extraModels];
    const staticModel = (
      id: string, name: string, arch: Arch, classes: readonly string[], daysAgo: number,
      metrics: Model['metrics'], extra: Partial<Model> = {},
    ): Model => ({
      id, name, arch, imgsz: 640, classes: [...classes], params: archInfo[arch].params, flops_g: archInfo[arch].flops,
      bytes: Math.round(archInfo[arch].params * 2.06), created: iso(this.state.t0 - daysAgo * DAY), run_id: null,
      metrics, head: 'o2m', trained_with: null, precision: 'f32', fused: false, source: 'file', ...extra,
    });
    for (const p of this.state.runs) {
      const run = toRun(p, now);
      if (!run.model_id) continue;
      const best = bestOf(p, Math.floor(progressAt(p, now).done));
      const ep = best ? epochAt(p, best.epoch - 1) : null;
      const info = archInfo[p.config.arch];
      out.push({
        id: run.model_id, name: `${p.name}-${p.terminal?.status === 'stopped' ? 'last' : 'best'}`,
        arch: p.config.arch, imgsz: p.config.imgsz, classes: [...p.classNames],
        params: info.params, flops_g: info.flops, bytes: Math.round(info.params * 2.06),
        created: run.finished ?? run.created, run_id: p.id,
        metrics: ep ? { map50: ep.val.map50, map50_95: ep.val.map50_95, precision: ep.val.precision, recall: ep.val.recall, best_f1_conf: ep.val.best_f1_conf ?? null } : null,
        head: p.config.head ?? 'o2m', trained_with: { amp: p.config.amp ?? false, imgsz: p.config.imgsz, epochs: p.config.epochs },
        precision: 'f32', fused: false, source: 'run',
      });
    }
    const src = out.find((m) => m.id === 'm_fast_n');
    if (src) {
      out.push({
        ...src, id: 'm_fast_n_f16', name: 'fasteners-n-f16', bytes: Math.round(src.params * 2.02),
        created: iso(Date.parse(src.created) + 3_600_000), trained_with: null, precision: 'f16', fused: true, source: 'file',
      });
    }
    if (this.scenario !== 'empty') {
      out.push(
        staticModel('m_coco_s', 'folo-s-coco80', 'folo-s', COCO80, 20, { map50: 0.611, map50_95: 0.448, precision: 0.672, recall: 0.571, best_f1_conf: null }, { bytes: 18_870_000 }),
        staticModel('folo-n-coco', 'folo-n-coco', 'folo-n', COCO80, 9, { map50: 0.455, map50_95: 0.314, precision: 0.583, recall: 0.427, best_f1_conf: null }, { bytes: Math.round(archInfo['folo-n'].params * 4.03), trained_with: { amp: false, imgsz: 640, epochs: 50 }, source: 'published', about: COCO_ABOUT }),
        staticModel('m_shapes_e5', 'shapes-n-early', 'folo-n', ['circle', 'square', 'triangle'], 10, { map50: 0.341, map50_95: 0.198, precision: 0.412, recall: 0.377, best_f1_conf: 0.12 }, { trained_with: { amp: false, imgsz: 640, epochs: 5 } }),
        staticModel('m_mini_n', 'fasteners-mini-n', 'folo-n', ['bolt', 'nut'], 4, { map50: 0.912, map50_95: 0.701, precision: 0.884, recall: 0.861, best_f1_conf: 0.402 }, { trained_with: { amp: false, imgsz: 640, epochs: 60 } }),
      );
    }
    return out.sort((a, b) => b.created.localeCompare(a.created));
  }

  models(): Promise<Model[]> { return this.call(() => this.allModels()); }
  model(id: string): Promise<Model> { return this.call(() => this.findModel(id)); }

  #evalFor(m: Model, ds: MockDatasetSpec | undefined, split: Split) {
    const p = m.run_id ? this.state.runs.find((r) => r.id === m.run_id) : undefined;
    const best = p ? bestOf(p, Math.floor(progressAt(p, Date.now()).done)) : null;
    const perClass = best ? epochAt(p!, best.epoch - 1).val.per_class : null;
    const images = ds ? ds.splits[split] : 500;
    const instances = ds ? stats(ds).class_counts.map((c) => c * (images / Math.max(1, total(ds)))) : null;
    return { images, evaluation: toModelEval(synthEvaluation({ seed: m.id, classes: m.classes, metrics: m.metrics, perClass, instances }), images) };
  }

  modelEval(id: string): Promise<ModelEval> {
    return this.call(() => {
      const m = this.findModel(id);
      const p = m.run_id ? this.state.runs.find((r) => r.id === m.run_id) : undefined;
      const ds = p
        ? this.state.datasets.find((d) => d.id === p.config.dataset_id)
        : this.state.datasets.find((d) => d.classes.length === m.classes.length && d.classes.every((c, i) => c === m.classes[i]));
      const split: Split = ds && ds.splits.val === 0 ? 'train' : 'val';
      const { images, evaluation } = this.#evalFor(m, ds, split);
      if (!ds) return { ...evaluation, best_f1_conf: m.metrics?.best_f1_conf ?? null };
      return {
        ...evaluation, best_f1_conf: m.metrics?.best_f1_conf ?? null,
        dataset_id: ds.id, dataset_name: ds.name, split,
        split_fallback: split === 'val' ? null : { requested: 'val', reason: 'empty_split', message: `dataset '${ds.name}' has no val images, so this is its train split (${images} images): training-set numbers, not held-out ones` },
        confusion_conf: 0.25, confusion_iou: 0.45,
      };
    }, 180);
  }

  valModel(body: ValRequest): Promise<ValReport> {
    return this.call(() => {
      const m = this.findModel(body.model_id);
      const ds = this.spec(body.dataset_id);
      const split: Split = body.split ?? 'val';
      const images = ds.splits[split];
      if (images === 0) throw new ApiError(400, 'invalid_dataset', `dataset '${ds.name}' has no ${split} images`);
      const { evaluation } = this.#evalFor(m, ds, split);
      const globalConf = r3(m.metrics?.best_f1_conf ?? 0.35);
      const evaluated = evaluation.per_class
        .map((c) => ({ ...c, truths: Math.round((evaluation.confusion[c.class] ?? []).reduce((a, b) => a + b, 0)) }))
        .filter((c) => c.truths > 0)
        .sort((a, b) => a.class - b.class);
      const f1Of = (p: number, r: number) => (p + r > 0 ? (2 * p * r) / (p + r) : 0);
      const perClassCal = evaluated.map((c) => {
        const h = hash(`${m.id}:${ds.id}:${split}:${c.class}`);
        const offset = ((h % 31) - 15) * 0.01;
        const precision = r4(clamp(c.precision + (offset > 0 ? 0.015 : -0.005)));
        const recall = r4(clamp(c.recall + (offset < 0 ? 0.015 : -0.005)));
        return {
          class: c.class, best_conf: r3(clamp(globalConf + offset, 0.05, 0.95)), best_f1: r4(f1Of(precision, recall)),
          precision, recall, truths: c.truths, preds: Math.max(c.truths, Math.round(c.truths * (1.1 + (h % 7) * 0.08))),
        };
      });
      const gP = r4(mean(evaluated.map((c) => c.precision)));
      const gR = r4(mean(evaluated.map((c) => c.recall)));
      const gF1 = r4(mean(evaluated.map((c) => f1Of(c.precision, c.recall))));
      return {
        model_id: m.id, dataset_id: ds.id, dataset_name: ds.name, split, imgsz: body.imgsz ?? m.imgsz, images,
        val: { map50: r4(mean(evaluated.map((c) => c.map50))), map50_95: r4(mean(evaluated.map((c) => c.map50_95))), precision: gP, recall: gR, best_f1_conf: globalConf, per_class: evaluation.per_class },
        timing: { total_s: r3(images * 0.012), per_image_ms: 12 },
        ...(this.scenario === 'no-throughput'
          ? {}
          : { thresholds: { global: { best_conf: globalConf, best_f1: gF1, precision: gP, recall: gR }, macro_f1: r4(Math.max(gF1, mean(perClassCal.map((c) => c.best_f1)))), per_class: perClassCal } }),
      };
    }, 180);
  }

  onnxFile(id: string, switches: OnnxSwitches): Promise<File> {
    return this.call(() => new File([], onnxFileName(this.findModel(id).name, !!switches.half, !!switches.decode), { type: 'application/octet-stream' }), 1200);
  }

  f16File(id: string): Promise<File> {
    return this.call(() => new File([], f16FileName(this.findModel(id).name), { type: 'application/octet-stream' }), 1200);
  }

  exportModel(id: string, format: ExportFormat, switches?: OnnxSwitches): Promise<ExportResult> {
    return this.call(() => {
      const m = this.findModel(id);
      const on = { decode: !!switches?.decode, dynamic: !!switches?.dynamic, dynamic_batch: switches?.dynamic_batch, dynamic_hw: switches?.dynamic_hw, half: !!switches?.half };
      if (format !== 'onnx' && (on.decode || on.dynamic || on.half || on.dynamic_batch !== undefined || on.dynamic_hw !== undefined))
        throw new ApiError(400, 'invalid_body', 'decode, dynamic, dynamic_batch, dynamic_hw and half apply to ONNX exports only.');
      if (on.dynamic && (on.dynamic_batch === false || on.dynamic_hw === false))
        throw new ApiError(400, 'invalid_body', '`dynamic: true` cannot be combined with `dynamic_batch: false` or `dynamic_hw: false`');
      const file = format === 'onnx' ? `${m.name}${on.decode ? '-decoded' : ''}${on.half ? '-f16' : ''}.onnx` : `${m.name}-f16.folo`;
      return { path: `D:/folo/exports/${file}`, bytes: Math.round(m.params * (format === 'onnx' ? (on.half ? 2.05 : 4.1) : 2.03)) };
    }, 1200);
  }
}
