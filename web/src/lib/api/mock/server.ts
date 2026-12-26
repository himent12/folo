// Mock server base: scenarios, throughput table, shared state, scheduler, and System / Datasets / Models / Cloud endpoints.

import { ApiError, f16FileName, onnxFileName } from '../client';
import {
  FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE,
  type Arch, type BenchmarkReport, type BenchmarkRequest, type Capabilities, type CloudConnection, type CloudInstance,
  type CloudOffer, type CloudOfferList, type CloudProvider, type Confidence, type ConnectCloud, type CreateDataset,
  type CreateSyntheticDataset, type Dataset, type DatasetImages, type DatasetImagesQuery, type DatasetIssues,
  type DatasetIssuesQuery, type EffectiveInference, type EstimatePhase, type ExportFormat, type ExportResult,
  type GpuPool, type Health, type InferencePreset, type InferenceTask, type InferThroughput, type IssueCounts,
  type Model, type ModelEval, type OnnxSwitches, type Rate, type RunEstimate, type Split, type SystemInfo,
  type ThroughputSource, type ThroughputTable, type TrainConfig, type TrainThroughput, type ValReport, type ValRequest,
} from '../types';
import { FOLO2_FEATURE } from '../../arch';
import { BENCH_FEATURE, BENCH_GENERATED_FEATURE } from '../../bench/rules';
import { f1 } from '../../bench/score';
import { CLOUD_SPOT_RESUME_FEATURE, COLAB_SWARM_FEATURE } from '../../cloud';
import { LABEL_FEATURE } from '../../label';
import { closeMosaicEpochs, isActiveRunStatus } from '../progress';
import { RL_FEATURE } from '../rlTypes';
import { FEATURE_WORLD_MODELS } from '../worldTypes';
import { compute, REF_CPU, REF_STARTUP_S, referenceRates, referenceSpread, referenceVram } from '$lib/reference';
import { MockBench } from './bench';
import { COLAB_OFFERS, GCP_OFFERS, instanceAt, parseRemoteUrl, PROVIDERS, REMOTE_OFFER, RUNPOD_OFFERS, secretHint, seedConnection } from './cloud';
import { image, imageIndex, indices, issues, specs, splitOffset, stats, synthEvaluation, toDataset, toModelEval, total, type MockDatasetSpec } from './datasets';
import { mockAgents, MockLabeling } from './label';
import { renderImage } from './render';
import { hash, smoothNoise } from './rng';
import { badBody, badConfig, byCreatedDesc, checkInt, clamp, conflict, DAY, HOUR, iso, mean, MIN, mustFind, netErr, normPath, notImpl, pageSlice, r1, r2, r3, r4, round, shortId, sleep, UrlCache } from './util';
import { archInfo, bestOf, epochAt, GPU_NAME, profiles, progressAt, toRun, trainEnd, type RunProfile } from './runs';
import { MockRl } from './rl';
import { MockWorld } from './world';

export { sleep } from './util';

// ---------- scenarios & capabilities ----------

export type Scenario =
  | 'normal' | 'empty' | 'error' | 'loading' | 'oom' | 'gpu-unplugged' | 'short-run'
  | 'tensor-cores-off' | 'no-tensor-cores' | 'finishing' | 'train-split' | 'long-dataset-name' | 'no-throughput'
  | 'amp-refused' | 'stale' | 'stale-lists' | 'no-wasm' | 'no-labeling' | 'all-agents'
  | 'no-bench' | 'bench-agent-fails' | 'bench-loop-gen0' | 'bench-failed-only'
  | 'no-world' | 'no-rl'
  | 'cloud-none' | 'cloud-off' | 'cloud-trouble' | 'cloud-training' | 'cloud-upload';

/** The `stale` scenario: how long the server answers before it stops. */
export const STALE_AFTER = 3000;

/** `/api/system`'s `capabilities` matching folo-server's mock wording (`MockTensorCores`). */
export function capabilities(scenario: Scenario): Capabilities {
  const status = scenario === 'tensor-cores-off' ? 'off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)'
    : scenario === 'no-tensor-cores' ? `off: ${GPU_NAME} (Dx12) has no cooperative matrices in wgpu` : null;
  return {
    device: 'gpu:0', shader_f16: true,
    tensor_cores: { available: scenario !== 'no-tensor-cores', enabled: status === null, reason: status },
    amp: status === null ? { available: true, reason: null } : {
      available: false,
      reason: `mixed-precision training (amp) needs a GPU with tensor cores (f16 cooperative matrices): gpu:0 has tensor cores ${status}; train without amp (f32), or on such a GPU (\`folo train --amp\` asks for them; start \`folo serve\` or \`folo mcp\` with \`--tensor-cores\`)`,
    },
  };
}

// ---------- throughput & run estimation ----------

const CPU_NAME = 'AMD Ryzen 9 7950X 16-Core Processor';
const ARCHES: Arch[] = ['folo-n', 'folo-s', 'folo-m', 'folo-l', 'folo-x'];
const REF_NOTES = {
  trainGpu: 'docs/BENCHMARKS.md: FOLO trainer, COCO train2017 (50 epochs, batch 16) on an RTX 4080 SUPER, scaled by compute to other sizes',
  trainCpu: 'docs/BENCHMARKS.md: FOLO trainer on an i7-14700KF, scaled by compute; not measured on this device',
  inferGpu: 'docs/BENCHMARKS.md: end to end, batch 1, on an RTX 4080 SUPER, scaled by compute to other sizes',
  inferCpu: 'docs/BENCHMARKS.md: end to end, batch 1, on an i7-14700KF, scaled by compute; not measured on this device',
};
const REF_E2E_640: Record<Arch, number> = {
  'folo-n': 5.18, 'folo-s': 7.87, 'folo-m': 11.4, 'folo-l': 12.4, 'folo-x': 16.0,
  'folo2-n': 4.85, 'folo2-s': 7.42, 'folo2-m': 10.15, 'folo2-l': 12.2, 'folo2-x': 14.1,
};

const refTrainRate = (arch: Arch, imgsz: number, amp: boolean, cpu: boolean) => referenceRates(arch, imgsz, amp, cpu).mosaic;
const refLatency = (arch: Arch, imgsz: number, f16: boolean, cpu: boolean): number =>
  cpu ? 26.9 * (compute(arch, imgsz) / compute('folo-n', 640)) ** 0.9 : REF_E2E_640[arch] * ((imgsz / 640) ** 2) ** 0.35 * (f16 ? 0.8 : 1);
const rate = (imgs: number, lo: number, hi: number, samples: number): Rate => ({ imgs_per_s: r1(imgs), low: r1(imgs * lo), high: r1(imgs * hi), samples });
const isoSec = (t: number) => iso(t).replace(/\.\d{3}Z$/, 'Z');
const checkImgsz = (imgsz: number, err = badBody) => { if (imgsz % 32 !== 0 || imgsz < 64 || imgsz > 1280) throw err('`imgsz` must be a multiple of 32 in 64..=1280.'); };

function refTrainRow(device: string, arch: Arch, imgsz: number, amp: boolean): TrainThroughput {
  const cpu = device === 'cpu', v = referenceRates(arch, imgsz, amp, cpu);
  return {
    device, measured_on: cpu ? REF_CPU : GPU_NAME, arch, imgsz, batch: 16, amp, imgs_per_s: r1(v.mosaic),
    mosaic: rate(v.mosaic, 1 / 1.6, 1 / 0.7, 0), close_mosaic: rate(v.close, 1 / 1.6, 1 / 0.7, 0), val: rate(v.val, 1 / 1.6, 1 / 0.7, 0),
    startup_s: REF_STARTUP_S, peak_vram_bytes: cpu ? null : Math.round(referenceVram(arch, imgsz, 16, amp)),
    source: 'reference', samples: 0, probes: 0, updated: null, note: cpu ? REF_NOTES.trainCpu : REF_NOTES.trainGpu,
  };
}
function refInferRow(device: string, arch: Arch, imgsz: number, f16: boolean): InferThroughput {
  const cpu = device === 'cpu', ms = refLatency(arch, imgsz, f16, cpu);
  return {
    device, measured_on: cpu ? REF_CPU : GPU_NAME, arch, imgsz, batch: 1, precision: f16 ? 'f16' : 'f32', tensor_cores: f16,
    latency_ms: r2(ms), latency_ms_low: r2(ms * 0.85), latency_ms_high: r2(ms * 1.3), inference_ms: r2(ms * 0.55),
    imgs_per_s: r1(1000 / ms), source: 'reference', samples: 0, updated: null, note: cpu ? REF_NOTES.inferCpu : REF_NOTES.inferGpu,
  };
}

const sameBase = (a: { device: string; measured_on: string; arch: Arch; imgsz: number }, b: { device: string; measured_on: string; arch: Arch; imgsz: number }) =>
  a.device === b.device && a.measured_on === b.measured_on && a.arch === b.arch && a.imgsz === b.imgsz;
const sameTrain = (a: TrainThroughput, b: Pick<TrainThroughput, 'device' | 'measured_on' | 'arch' | 'imgsz' | 'batch' | 'amp'>) => sameBase(a, b) && a.batch === b.batch && a.amp === b.amp;
const sameInfer = (a: InferThroughput, b: Pick<InferThroughput, 'device' | 'measured_on' | 'arch' | 'imgsz' | 'precision'>) => sameBase(a, b) && a.precision === b.precision;

class MockThroughput {
  #training: TrainThroughput[];
  #inference: InferThroughput[];
  constructor(t0: number) {
    const gpuTrain = (o: Partial<TrainThroughput> & Pick<TrainThroughput, 'arch' | 'imgsz' | 'amp' | 'imgs_per_s'>): TrainThroughput =>
      ({ device: 'gpu:0', measured_on: GPU_NAME, batch: 16, mosaic: null, close_mosaic: null, val: null, startup_s: 5.4, peak_vram_bytes: null, source: 'measured', samples: 0, probes: 0, updated: null, note: null, ...o });
    const gpuInfer = (o: Partial<InferThroughput> & Pick<InferThroughput, 'arch' | 'latency_ms' | 'latency_ms_low' | 'latency_ms_high' | 'inference_ms' | 'imgs_per_s' | 'samples' | 'updated'>): InferThroughput =>
      ({ device: 'gpu:0', measured_on: GPU_NAME, imgsz: 640, batch: 1, precision: 'f32', tensor_cores: false, source: 'measured', note: null, ...o });
    this.#training = [
      gpuTrain({ arch: 'folo-n', imgsz: 640, amp: false, imgs_per_s: 212.4, peak_vram_bytes: 3_652_000_000, samples: 99, updated: isoSec(t0 - 40 * MIN), mosaic: { imgs_per_s: 212.4, low: 205.1, high: 219.8, samples: 81 }, close_mosaic: { imgs_per_s: 221.2, low: 214.6, high: 226.0, samples: 18 }, val: { imgs_per_s: 281.9, low: 270.3, high: 290.4, samples: 99 } }),
      gpuTrain({ arch: 'folo-s', imgsz: 640, amp: false, imgs_per_s: 124.6, peak_vram_bytes: 5_918_000_000, samples: 226, updated: isoSec(t0 - 5 * HOUR), mosaic: { imgs_per_s: 124.6, low: 119.8, high: 129.1, samples: 196 }, close_mosaic: { imgs_per_s: 129.3, low: 125.0, high: 133.2, samples: 30 }, val: { imgs_per_s: 171.5, low: 165.2, high: 176.9, samples: 226 } }),
      gpuTrain({ arch: 'folo-n', imgsz: 320, amp: true, imgs_per_s: 905.3, startup_s: null, peak_vram_bytes: 1_206_000_000, samples: 3, probes: 3, updated: isoSec(t0 - 2 * DAY), mosaic: { imgs_per_s: 905.3, low: 871.0, high: 931.8, samples: 3 } }),
    ];
    this.#inference = [
      gpuInfer({ arch: 'folo-n', latency_ms: 5.9, latency_ms_low: 5.5, latency_ms_high: 6.4, inference_ms: 3.1, imgs_per_s: 169.5, samples: 214, updated: isoSec(t0 - 12 * MIN) }),
      gpuInfer({ measured_on: 'NVIDIA GeForce RTX 3060', arch: 'folo-s', latency_ms: 14.8, latency_ms_low: 13.9, latency_ms_high: 16.2, inference_ms: 9.6, imgs_per_s: 67.6, samples: 57, updated: isoSec(t0 - 19 * DAY) }),
    ];
  }

  table(): ThroughputTable {
    const byNew = <T extends { updated: string | null }>(a: T, b: T) => (b.updated ?? '').localeCompare(a.updated ?? '');
    const training = [...this.#training].sort(byNew), inference = [...this.#inference].sort(byNew);
    for (const device of ['gpu:0', 'cpu']) {
      const here = device === 'cpu' ? CPU_NAME : GPU_NAME;
      for (const arch of ARCHES) for (const imgsz of [640, 320]) for (const half of device === 'cpu' ? [false] : [false, true]) {
        const t = refTrainRow(device, arch, imgsz, half), i = refInferRow(device, arch, imgsz, half);
        if (!this.#training.some((m) => sameTrain(m, { ...t, measured_on: here }))) training.push(t);
        if (!this.#inference.some((m) => sameInfer(m, { ...i, measured_on: here }))) inference.push(i);
      }
    }
    return { device: 'gpu:0', device_name: GPU_NAME, training, inference };
  }

  estimate(c: TrainConfig, trainImages: number, valImages: number, cloudGpu?: string): RunEstimate {
    if (!Number.isInteger(c.epochs) || c.epochs < 1) throw badConfig('`epochs` must be at least 1.');
    checkImgsz(c.imgsz, badConfig);
    if (c.batch < 1) throw badConfig('`batch` must be at least 1.');
    const device = cloudGpu ? 'cloud' : c.device === 'auto' ? 'gpu:0' : c.device, cpu = device === 'cpu';
    const here = cloudGpu ?? (cpu ? CPU_NAME : GPU_NAME), amp = !!c.amp && !cpu;
    const rows = this.#training.filter((r) => r.source === 'measured' && r.device === device && r.measured_on === here && r.mosaic);
    const exact = rows.find((r) => r.arch === c.arch && r.imgsz === c.imgsz && r.batch === c.batch && r.amp === amp);

    let row: TrainThroughput, factor = 1, confidence: Confidence, spread: [number, number], source: ThroughputSource = 'measured', note: string;
    if (exact) {
      row = exact;
      const m = exact.mosaic!;
      confidence = exact.samples >= 3 ? 'high' : 'medium';
      spread = exact.samples >= 3 ? [Math.min(-0.1, m.imgs_per_s / m.high - 1), Math.max(0.1, m.imgs_per_s / m.low - 1)] : [-0.2, 0.3];
      note = `measured on this device with these settings: ${exact.samples} ${exact.probes === exact.samples ? 'probes' : 'epochs of runs'}`;
    } else {
      const target = compute(c.arch, c.imgsz);
      const dist = (r: TrainThroughput) => Math.abs(Math.log(compute(r.arch, r.imgsz) / target)) + (r.amp === amp ? 0 : 10) + Math.abs(Math.log(r.batch / c.batch)) * 0.01;
      const near = [...rows].sort((a, b) => dist(a) - dist(b))[0];
      if (near) {
        row = near;
        factor = refTrainRate(c.arch, c.imgsz, amp, cpu) / refTrainRate(near.arch, near.imgsz, near.amp, cpu);
        const close = Math.max(target / compute(near.arch, near.imgsz), compute(near.arch, near.imgsz) / target) <= 4 && near.amp === amp;
        [confidence, spread] = close ? ['medium', [-0.25, 0.4]] : ['low', [-0.4, 0.8]];
        note = `carried over from ${near.arch} at ${near.imgsz} px, batch ${near.batch}${near.amp ? ', amp' : ''}, measured on this device, by the reference's ratio`;
      } else {
        row = refTrainRow(device, c.arch, c.imgsz, amp);
        [source, confidence, spread] = ['reference', 'low', referenceSpread(!cpu && !cloudGpu)];
        note = cloudGpu ? `FOLO's reference benchmarks (RTX 4080 SUPER), scaled to these settings; the ${cloudGpu} may be faster or slower`
          : cpu ? 'reference figures, not measured on this device' : 'reference figures (docs/BENCHMARKS.md) for this GPU model';
      }
    }

    const ref = referenceRates(c.arch, c.imgsz, amp, cpu);
    const [mosaicRate, closeRate, valRate, startup] = [row.mosaic!.imgs_per_s * factor, row.close_mosaic ? row.close_mosaic.imgs_per_s * factor : ref.close, row.val ? row.val.imgs_per_s * factor : ref.val, row.startup_s ?? REF_STARTUP_S];
    const cappedClose = closeMosaicEpochs(c.augment.close_mosaic, c.epochs), closeN = c.augment.mosaic <= 0 ? c.epochs : cappedClose, val = valImages > 0 ? valImages : trainImages;
    const phase = (p: EstimatePhase['phase'], epochs: number, r: number): EstimatePhase => { const train_s = trainImages / r, val_s = val / valRate; return { phase: p, epochs, train_imgs_per_s: r1(r), train_s: r2(train_s), val_s: r2(val_s), epoch_s: r2(train_s + val_s) }; };
    const phases = [...(c.epochs - closeN > 0 ? [phase('mosaic', c.epochs - closeN, mosaicRate)] : []), ...(closeN > 0 ? [phase('close_mosaic', closeN, closeRate)] : [])];
    const totalS = startup + phases.reduce((s, p) => s + p.epochs * p.epoch_s, 0);
    const vramRow = cpu ? undefined : rows.filter((r) => r.arch === c.arch && r.imgsz === c.imgsz && r.amp === amp && r.peak_vram_bytes).sort((a, b) => Math.abs(a.batch - c.batch) - Math.abs(b.batch - c.batch))[0];
    const vram = cpu ? null : vramRow ? vramRow.peak_vram_bytes! * (referenceVram(c.arch, c.imgsz, c.batch, amp) / referenceVram(c.arch, c.imgsz, vramRow.batch, amp)) : referenceVram(c.arch, c.imgsz, c.batch, amp);

    return {
      device, device_name: here, train_images: trainImages, val_images: val, batches_per_epoch: Math.ceil(trainImages / c.batch),
      epochs: c.epochs, phases, val_imgs_per_s: r1(valRate), startup_s: startup, est_epoch_s: r2((totalS - startup) / c.epochs),
      est_total_s: r1(totalS), est_total_s_low: r1(totalS * (1 + spread[0])), est_total_s_high: r1(totalS * (1 + spread[1])),
      source, confidence,
      basis: { source, arch: row.arch, imgsz: row.imgsz, batch: row.batch, amp: row.amp, measured_on: row.measured_on, samples: row.samples, updated: row.updated, exact: !!exact, note },
      val_source: row.val && row.val.samples > 0 ? 'measured' : 'reference',
      est_peak_vram_bytes: vram === null ? null : Math.round(vram), vram_source: cpu ? null : vramRow ? 'measured' : 'reference', close_mosaic: cappedClose,
    };
  }

  probe(req: BenchmarkRequest, now: number, elapsedS: number) {
    const arch = req.arch ?? 'folo-n', imgsz = req.imgsz ?? 320, batch = req.batch ?? 16, amp = req.amp ?? false, budget = req.budget_s ?? 4;
    checkImgsz(imgsz);
    checkInt(batch, 1, 64, '`batch` must be in 1..=64.');
    if (budget < 1 || budget > 10) throw badBody('`budget_s` must be in 1..=10.');
    const key = { device: 'gpu:0', measured_on: GPU_NAME, arch, imgsz, batch, amp };
    let t = this.#training.find((r) => sameTrain(r, key));
    const jitter = 1 + 0.03 * Math.sin(((t?.samples ?? 0) + 1) * 2.1), trainRate = refTrainRate(arch, imgsz, amp, false) * jitter, updated = isoSec(now);
    if (!t) { t = { ...refTrainRow('gpu:0', arch, imgsz, amp), batch, source: 'measured', samples: 0, probes: 0, note: null, startup_s: null, close_mosaic: null, val: null }; this.#training.unshift(t); }
    const prev = t.mosaic && t.samples > 0 ? t.mosaic : null;
    t.mosaic = { imgs_per_s: r1(prev ? (prev.imgs_per_s * prev.samples + trainRate) / (prev.samples + 1) : trainRate), low: r1(Math.min(prev?.low ?? trainRate, trainRate)), high: r1(Math.max(prev?.high ?? trainRate, trainRate)), samples: (prev?.samples ?? 0) + 1 };
    Object.assign(t, { imgs_per_s: t.mosaic.imgs_per_s, samples: t.samples + 1, probes: t.probes + 1, updated });

    const ikey = { device: 'gpu:0', measured_on: GPU_NAME, arch, imgsz, precision: amp ? 'f16' : 'f32' } as const;
    let inf = this.#inference.find((r) => sameInfer(r, ikey));
    const lat = refLatency(arch, imgsz, amp, false) * (2 - jitter);
    if (!inf) { inf = { ...refInferRow('gpu:0', arch, imgsz, amp), source: 'measured', samples: 0, note: null, latency_ms_low: r2(lat), latency_ms_high: r2(lat) }; this.#inference.unshift(inf); }
    const predictions = Math.round(((budget * 0.4) / lat) * 1000);
    inf.latency_ms = r2(((inf.samples > 0 ? inf.latency_ms : lat) * inf.samples + lat * predictions) / (inf.samples + predictions));
    Object.assign(inf, { latency_ms_low: r2(Math.min(inf.latency_ms_low, lat * 0.94)), latency_ms_high: r2(Math.max(inf.latency_ms_high, lat * 1.08)), imgs_per_s: r1(1000 / inf.latency_ms), samples: inf.samples + predictions, updated });
    return {
      device: 'gpu:0', device_name: GPU_NAME, train_imgs_per_s: r1(trainRate),
      train_batches: Math.round((budget * 0.6 * 0.7 * trainRate) / batch), latency_ms: r2(lat),
      predictions, elapsed_s: r1(elapsedS), training: { ...t }, inference: { ...inf },
    };
  }
}

// ---------- server state & base ----------

const NANO_ABOUT = 'Nano trained on COCO · 640 px · compact box head · predict or fine-tune';
const SMALL_ABOUT = 'Small trained on COCO · 640 px · v2 Plus · predict or fine-tune';
const COCO80: readonly string[] = (
  'person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,' +
  'elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,' +
  'surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,' +
  'couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,' +
  'scissors,teddy bear,hair drier,toothbrush'
).split(',');

const OFFERS_BY_PROVIDER: Record<string, CloudOffer[]> = { runpod: RUNPOD_OFFERS, colab: COLAB_OFFERS, gcp: GCP_OFFERS, remote: [REMOTE_OFFER] };
const isLiveInstance = (i: CloudInstance) => i.status !== 'terminated' && i.status !== 'lost';

interface MockState {
  t0: number; runs: RunProfile[]; datasets: MockDatasetSpec[]; nextId: number; queue: string[];
  throughput: MockThroughput; created: Set<string>; label: MockLabeling; bench: MockBench; world: MockWorld; rl: MockRl;
  connections: CloudConnection[]; cloudOn: boolean; unplugged: boolean; ampRefused: boolean;
}

export function mockEffectiveInference(
  m: Model,
  task: InferenceTask,
  opts: {
    preset?: InferencePreset | null; conf?: number; iou?: number; max_det?: number; imgsz?: number; rect?: boolean;
    fusion?: string; fusion_iou?: number; score?: string; nms_kind?: string; nms_sigma?: number | null;
    iou_alpha?: number; refine_edges?: boolean; multi_view?: 'sahi' | 'tta' | null;
  } = {},
): EffectiveInference {
  const hasLegacyPostproc = opts.iou !== undefined || opts.fusion !== undefined || opts.fusion_iou !== undefined
    || opts.score !== undefined || opts.nms_kind !== undefined || opts.iou_alpha !== undefined || opts.refine_edges !== undefined;
  const rawLegacy = opts.preset == null && hasLegacyPostproc;
  const preset: InferencePreset | undefined = rawLegacy ? undefined : (opts.preset ?? 'balanced');
  const isCoco = m.classes.length === 80 && m.classes[0] === 'person' && m.classes[79] === 'toothbrush' && m.source === 'published';
  const isO2o = m.head === 'o2o';
  const iouHead = m.arch.startsWith('folo2-');
  const tier = isO2o ? 'o2o' : iouHead ? 'iou_head' : isCoco ? 'coco_o2m' : 'custom_o2m';
  const defaultIou = tier === 'coco_o2m' && preset === 'balanced' || (tier === 'coco_o2m' || tier === 'custom_o2m') && preset === 'accurate' ? 0.78 : 0.7;
  const defaultFusion = rawLegacy || isO2o || preset === 'fast' ? 'none' : 'sebf';
  const defaultScore = rawLegacy || isO2o || iouHead || preset === 'fast' ? 'none' : isCoco ? 'dfl-rank' : preset === 'accurate' ? 'dfl-loop' : 'none';
  const fusion = opts.fusion ?? defaultFusion;
  const fusionIou = opts.fusion_iou ?? 0.75;
  const score = opts.score ?? defaultScore;
  const nmsKind = opts.nms_kind ?? 'standard';
  const nmsSigma = nmsKind === 'soft_gaussian' || nmsKind === 'matrix_gaussian' ? (opts.nms_sigma ?? 0.5) : undefined;
  const iouAlpha = opts.iou_alpha ?? 0.5;
  const notes: string[] = [];
  let refineEdges = opts.refine_edges ?? (tier === 'coco_o2m' && preset === 'accurate');
  if (refineEdges && opts.multi_view) {
    refineEdges = false;
    notes.push(`edge refinement skipped for ${opts.multi_view === 'sahi' ? 'tiled' : 'tta'} inference`);
  }
  if (!rawLegacy) {
    if (tier === 'iou_head' && preset !== 'fast') notes.push('SEBF preserves native iou_head scoring');
    else if (tier === 'custom_o2m' && preset === 'balanced') notes.push('custom checkpoint uses model-free SEBF without COCO score calibration');
    else if (tier === 'custom_o2m' && preset === 'accurate') notes.push('custom checkpoint uses analytical DFL-Loop without COCO edge refinement');
    else if (isO2o && preset !== 'fast') notes.push('end-to-end o2o head uses NMS-free top-k selection');
  }
  const overrides: string[] = [];
  const defaultConf = task === 'val' ? 0.001 : 0.25;
  const conf = opts.conf ?? defaultConf;
  const iou = opts.iou ?? defaultIou;
  const maxDet = opts.max_det ?? 300;
  const rect = opts.rect ?? (task === 'predict');
  if (opts.conf !== undefined && Math.abs(opts.conf - defaultConf) > 1e-6) overrides.push('conf');
  if (opts.iou !== undefined && Math.abs(opts.iou - defaultIou) > 1e-6) overrides.push('iou');
  if (opts.max_det !== undefined && opts.max_det !== 300) overrides.push('max_det');
  if (opts.rect !== undefined && opts.rect !== (task === 'predict')) overrides.push('rect');
  if (opts.fusion !== undefined && opts.fusion !== defaultFusion) overrides.push('fusion');
  if (opts.score !== undefined && opts.score !== defaultScore) overrides.push('score');
  if (opts.nms_kind !== undefined && opts.nms_kind !== 'standard') overrides.push('nms_kind');
  if (opts.refine_edges !== undefined) overrides.push('refine_edges');
  return {
    ...(preset !== undefined ? { preset } : {}),
    task, imgsz: opts.imgsz ?? m.imgsz, rect, conf, iou, max_det: maxDet,
    multi_label: task === 'val', head: isO2o ? 'o2o' : 'o2m', fusion, fusion_iou: fusionIou,
    score, nms_kind: nmsKind, ...(nmsSigma !== undefined ? { nms_sigma: nmsSigma } : {}), iou_alpha: iouAlpha,
    refine_edges: refineEdges, checkpoint_profile: tier,
    ...(overrides.length ? { overrides } : {}), ...(notes.length ? { notes } : {}),
  };
}

export class MockServer {
  readonly mock = true;
  protected readonly state: MockState;
  #images = new UrlCache(900);
  #probing = false;

  constructor(readonly scenario: Scenario = 'normal', readonly latency = 140) {
    const t0 = Date.now();
    const runs = scenario === 'empty' ? [] : profiles(t0, scenario);
    const label = new MockLabeling(t0, scenario !== 'empty', scenario === 'all-agents');
    const bench = new MockBench(t0, { models: () => this.allModels(), datasets: () => this.state.datasets, labeling: label, agents: () => mockAgents(this.scenario === 'all-agents') });
    bench.designFails = scenario === 'bench-agent-fails';
    const cloudOn = !['cloud-off', 'no-throughput'].includes(scenario);
    const world = new MockWorld(t0, scenario === 'empty');
    const rl = new MockRl(t0, {
      detectModels: () => this.allModels(),
      worldModels: () => world.models(Date.now()),
      agents: () => mockAgents(true),
    }, scenario === 'empty', latency === 0);
    const datasets = scenario === 'empty' ? [] : specs.map((d) => scenario === 'long-dataset-name' && d.id === 'ds_fasteners'
      ? { ...d, name: 'assembly_line_04_fasteners_production_inspection_validation_2026_12_26' } : d);
    this.state = {
      t0, runs, datasets, nextId: 1,
      queue: runs.filter((p) => p.startedAt === null && !p.terminal).sort((a, b) => a.createdAt - b.createdAt).map((p) => p.id),
      throughput: new MockThroughput(t0), created: new Set(), label, bench,
      world, rl, cloudOn,
      connections: cloudOn && !['empty', 'cloud-none'].includes(scenario) ? [seedConnection(t0, scenario === 'cloud-trouble')] : [],
      unplugged: false, ampRefused: false,
    };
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

  protected async call<T>(fn: () => T | Promise<T>, latency?: number): Promise<T> {
    if (this.scenario === 'loading') return new Promise<T>(() => {});
    const ms = latency ?? this.latency;
    if (this.latency > 0 && ms > 0) await sleep(ms * (0.7 + 0.6 * Math.random()));
    if (this.scenario === 'error' || ((this.scenario === 'stale' || this.scenario === 'stale-lists') && Date.now() - this.state.t0 > STALE_AFTER)) throw netErr();
    this.schedule(Date.now());
    return fn();
  }

  protected gated<T>(enabled: boolean, path: string, err: (() => ApiError) | null, fn: () => T | Promise<T>, latency?: number): Promise<T> {
    return this.call(() => {
      if (this.scenario === 'no-throughput') throw this.noRoute(path);
      if (!enabled) throw err ? err() : this.noRoute(path);
      return fn();
    }, latency);
  }
  protected featureCall = <T>(enabled: boolean, path: string, msg: string, hint: string, fn: () => T | Promise<T>, latency?: number): Promise<T> =>
    this.gated(enabled, path, () => notImpl(msg, hint), fn, latency);

  protected spec = (id: string): MockDatasetSpec => mustFind(this.state.datasets, (d) => d.id === id, 'dataset_not_found', `No dataset with id ${id}.`, 'List datasets with GET /api/datasets.');
  protected findModel = (id: string): Model => mustFind(this.allModels(), (x) => x.id === id, 'model_not_found', `No model with id ${id}.`);

  protected noRoute = (path: string) => new ApiError(404, 'not_found', `No route for ${path}.`);
  protected capabilities = (): Capabilities => capabilities(this.state.ampRefused ? 'tensor-cores-off' : this.scenario);
  protected labeling = () => this.scenario !== 'no-labeling' && this.scenario !== 'no-throughput';
  protected benching = () => this.scenario !== 'no-bench' && this.labeling();
  protected worldOn = () => this.scenario !== 'no-world' && this.scenario !== 'no-throughput';
  protected rlOn = () => this.scenario !== 'no-rl' && this.scenario !== 'no-throughput';

  // ---------- system ----------

  health(): Promise<Health> { return this.call(() => ({ status: 'ok' as const, version: '0.1.0', api: 'v1', mock: true }), 20); }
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
            : ['export_onnx_switches', 'export_dynamic_axes', 'queue_control', 'weights_onnx', 'throughput', 'run_estimate', 'benchmark', 'run_cli', 'threshold_calibration', FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE, FOLO2_FEATURE]),
          ...(this.scenario === 'no-wasm' ? [] : ['web_wasm']),
          ...(this.labeling() ? [LABEL_FEATURE, 'label_job_expect', 'label_provenance', 'label_video_splits', 'label_random_holdout_guard'] : []),
          ...(this.benching() ? [BENCH_FEATURE, BENCH_GENERATED_FEATURE] : []),
          ...(this.worldOn() ? [FEATURE_WORLD_MODELS] : []),
          ...(this.rlOn() ? [RL_FEATURE] : []),
          ...(this.state.cloudOn ? ['cloud', CLOUD_SPOT_RESUME_FEATURE, COLAB_SWARM_FEATURE] : []),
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
    const active = this.state.runs.find((p) => this.state.created.has(p.id) && !p.cloud && isActiveRunStatus(progressAt(p, now).status));
    const err = this.#probing
      ? conflict('run_active', 'A benchmark probe is already running.', 'Wait for it to finish.')
      : active ? conflict('run_active', `Run ${active.name} is ${progressAt(active, now).status}.`, 'Measure when it has finished, or stop it first.') : null;
    if (err) return this.call(() => Promise.reject(err), 60);
    this.#probing = true;
    const t = Date.now();
    try {
      if (this.scenario === 'loading') return await new Promise<BenchmarkReport>(() => {});
      if (this.latency > 0) await sleep(1500);
      if (this.scenario === 'error') throw netErr();
      return this.state.throughput.probe(body, Date.now(), (Date.now() - t) / 1000);
    } finally { this.#probing = false; }
  }

  // ---------- datasets ----------

  datasets(): Promise<Dataset[]> { return this.call(() => this.state.datasets.map((s) => toDataset(s, this.state.t0, false))); }
  dataset(id: string): Promise<Dataset> { return this.call(() => toDataset(this.spec(id), this.state.t0, true)); }

  createDataset(body: CreateDataset): Promise<Dataset> {
    return this.call(() => {
      const path = body.path.trim().replace(/^(["'])(.*)\1$/s, '$2').trim();
      if (!/^([A-Za-z]:[\\/]|[\\/])/.test(path))
        throw badBody(`'${path}' is not a full path`, "use the folder's full path on the machine running folo serve, such as D:/data/my-dataset");
      const known = this.state.datasets.find((d) => normPath(d.path) === normPath(path));
      if (known) return toDataset(known, this.state.t0, true);
      throw new ApiError(400, 'dataset_not_found_on_disk', `No YOLO or COCO dataset found at ${path}.`, 'The mock server cannot read your disk; connect to folo serve to register folders.');
    }, 400);
  }

  createSyntheticDataset(body: CreateSyntheticDataset): Promise<Dataset> {
    return this.call(() => {
      const n = body.images;
      if (!Number.isInteger(n) || n < 0) throw new ApiError(422, 'invalid_body', 'images: invalid type: expected u64');
      if (n < 1 || n > 100_000) throw badBody('images must be in 1..=100000');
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
      const s = this.spec(id), idx = indices(s, q.split, q.class), count = idx ? idx.length : total(s);
      const offset = Math.max(0, q.offset ?? 0), end = Math.min(count, offset + Math.max(0, Math.min(500, q.limit ?? 100)));
      return { total: count, images: Array.from({ length: Math.max(0, end - offset) }, (_, k) => image(s, idx ? idx[offset + k]! : offset + k)) };
    }, 90);
  }

  datasetIssues(id: string, q: DatasetIssuesQuery): Promise<DatasetIssues> {
    return this.call(() => {
      const all = issues(this.spec(id)), counts: IssueCounts = { error: 0, warning: 0, info: 0, by_kind: {} };
      for (const i of all) { counts[i.severity]++; counts.by_kind[i.kind] = (counts.by_kind[i.kind] ?? 0) + 1; }
      const matching = all.filter((i) => (!q.kind || i.kind === q.kind) && (!q.severity || i.severity === q.severity));
      return { total: matching.length, issues: pageSlice(matching, q.offset, q.limit, 1000), counts };
    }, 120);
  }

  imageUrl(datasetId: string, imageId: string, thumb?: number): Promise<string> {
    return this.#images.get(`${datasetId}/${imageId}/${thumb ?? 0}`, async () => { const s = this.spec(datasetId), i = imageIndex(imageId); return renderImage(s, image(s, i), i, thumb); });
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
    const out: Model[] = [];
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
        staticModel('m_coco_s', 'sample-small', 'folo-s', COCO80, 20, { map50: 0.611, map50_95: 0.448, precision: 0.672, recall: 0.571, best_f1_conf: null }, { bytes: 18_870_000 }),
        staticModel('folo-n', 'folo-n', 'folo-n', COCO80, 9, null, { bytes: 1_799_356, params: 2_366_352, flops_g: 5.49, precision: 'f16', source: 'published', about: NANO_ABOUT }),
        staticModel('folo-s', 'folo-s', 'folo2-s', COCO80, 10, null, { bytes: 4_812_106, params: 10_676_848, flops_g: 20.46, precision: 'f16', source: 'published', about: SMALL_ABOUT }),
        staticModel('m_shapes_e5', 'shapes-n-early', 'folo-n', ['circle', 'square', 'triangle'], 10, { map50: 0.341, map50_95: 0.198, precision: 0.412, recall: 0.377, best_f1_conf: 0.12 }, { trained_with: { amp: false, imgsz: 640, epochs: 5 } }),
        staticModel('m_mini_n', 'fasteners-mini-n', 'folo-n', ['bolt', 'nut'], 4, { map50: 0.912, map50_95: 0.701, precision: 0.884, recall: 0.861, best_f1_conf: 0.402 }, { trained_with: { amp: false, imgsz: 640, epochs: 60 } }),
      );
    }
    return out.sort(byCreatedDesc);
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
      // Compute exact per-split class ground-truth counts and a deterministic split revision from the split's images.
      const splitCounts = ds.classes.map(() => 0);
      const start = splitOffset(ds, split);
      let revHash = hash(`${ds.id}:${split}:${ds.classes.join(',')}:${images}`);
      for (let i = start; i < start + images; i++) {
        const im = image(ds, i);
        revHash = Math.imul(revHash ^ hash(`${im.file}:${im.width}x${im.height}:${im.boxes.length}`), 0x01000193);
        for (const b of im.boxes) {
          if (b.class >= 0 && b.class < splitCounts.length) splitCounts[b.class]!++;
          revHash = Math.imul(revHash ^ ((b.class << 24) ^ b.x1 ^ (b.y1 << 6) ^ (b.x2 << 12) ^ (b.y2 << 18)), 0x01000193);
        }
      }
      const datasetRevision = `mock:${ds.id}:${split}:${(revHash >>> 0).toString(16).padStart(8, '0')}`;
      const evaluated = evaluation.per_class
        .map((c) => ({ ...c, truths: splitCounts[c.class] ?? 0 }))
        .filter((c) => c.truths > 0)
        .sort((a, b) => a.class - b.class);
      const perClassCal = evaluated.map((c) => {
        const h = hash(`${m.id}:${ds.id}:${split}:${c.class}`);
        const offset = ((h % 31) - 15) * 0.01;
        const precision = r4(clamp(c.precision + (offset > 0 ? 0.015 : -0.005)));
        const recall = r4(clamp(c.recall + (offset < 0 ? 0.015 : -0.005)));
        return {
          class: c.class, best_conf: r3(clamp(globalConf + offset, 0.05, 0.95)), best_f1: r4(f1(precision, recall)),
          precision, recall, truths: c.truths, preds: Math.max(c.truths, Math.round(c.truths * (1.1 + (h % 7) * 0.08))),
        };
      });
      const gP = r4(mean(evaluated.map((c) => c.precision)));
      const gR = r4(mean(evaluated.map((c) => c.recall)));
      const gF1 = r4(mean(evaluated.map((c) => f1(c.precision, c.recall))));
      return {
        model_id: m.id, dataset_id: ds.id, dataset_name: ds.name, dataset_revision: datasetRevision, split, imgsz: body.imgsz ?? m.imgsz, images,
        val: { map50: r4(mean(evaluated.map((c) => c.map50))), map50_95: r4(mean(evaluated.map((c) => c.map50_95))), precision: gP, recall: gR, best_f1_conf: globalConf, per_class: evaluation.per_class },
        timing: { total_s: r3(images * 0.012), per_image_ms: 12 },
        ...(this.scenario === 'no-throughput'
          ? {}
          : {
              effective: mockEffectiveInference(m, 'val', {
                preset: body.preset, conf: body.conf, iou: body.iou, max_det: body.max_det, imgsz: body.imgsz ?? undefined, rect: body.rect,
                fusion: body.fusion, fusion_iou: body.fusion_iou, score: body.score, nms_kind: body.nms_kind,
                iou_alpha: body.iou_alpha, refine_edges: body.refine_edges,
              }),
              thresholds: { global: { best_conf: globalConf, best_f1: gF1, precision: gP, recall: gR }, macro_f1: r4(Math.max(gF1, mean(perClassCal.map((c) => c.best_f1)))), per_class: perClassCal },
            }),
      };
    }, 180);
  }

  onnxFile(id: string, switches: OnnxSwitches): Promise<File> { return this.call(() => new File([], onnxFileName(this.findModel(id).name, !!switches.half, !!switches.decode), { type: 'application/octet-stream' }), 1200); }
  f16File(id: string): Promise<File> { return this.call(() => new File([], f16FileName(this.findModel(id).name), { type: 'application/octet-stream' }), 1200); }

  exportModel(id: string, format: ExportFormat, switches?: OnnxSwitches): Promise<ExportResult> {
    return this.call(() => {
      const m = this.findModel(id);
      const on = { decode: !!switches?.decode, dynamic: !!switches?.dynamic, dynamic_batch: switches?.dynamic_batch, dynamic_hw: switches?.dynamic_hw, half: !!switches?.half };
      if (format !== 'onnx' && (on.decode || on.dynamic || on.half || on.dynamic_batch !== undefined || on.dynamic_hw !== undefined))
        throw badBody('decode, dynamic, dynamic_batch, dynamic_hw and half apply to ONNX exports only.');
      if (on.dynamic && (on.dynamic_batch === false || on.dynamic_hw === false))
        throw badBody('`dynamic: true` cannot be combined with `dynamic_batch: false` or `dynamic_hw: false`');
      const file = format === 'onnx' ? `${m.name}${on.decode ? '-decoded' : ''}${on.half ? '-f16' : ''}.onnx` : `${m.name}-f16.folo`;
      return { path: `D:/folo/exports/${file}`, bytes: Math.round(m.params * (format === 'onnx' ? (on.half ? 2.05 : 4.1) : 2.03)) };
    }, 1200);
  }

  // ---------- cloud ----------

  #cloudCall = <T>(path: string, fn: () => T, latency?: number): Promise<T> => this.gated(this.state.cloudOn, path, null, fn, latency);

  protected cloudConnection = (id: string): CloudConnection =>
    mustFind(this.state.connections, (x) => x.id === id, 'connection_not_found', `no cloud connection '${id}'`, 'GET /api/cloud/connections lists them.');

  protected cloudOffersOf = (c: CloudConnection): CloudOffer[] => (Object.hasOwn(OFFERS_BY_PROVIDER, c.provider) ? OFFERS_BY_PROVIDER[c.provider]! : [REMOTE_OFFER]);

  #instances(now: number): { instance: CloudInstance; run: RunProfile }[] {
    const out: { instance: CloudInstance; run: RunProfile }[] = [];
    for (const p of this.state.runs) {
      const instance = p.cloud ? instanceAt(p.cloud, p.id, trainEnd(p), now) : null;
      if (instance) out.push({ instance, run: p });
    }
    return out.sort((a, b) => Number(isLiveInstance(b.instance)) - Number(isLiveInstance(a.instance)) || b.instance.created.localeCompare(a.instance.created));
  }

  cloudProviders(): Promise<CloudProvider[]> { return this.#cloudCall('GET /api/cloud/providers', () => structuredClone(PROVIDERS), 60); }
  cloudConnections(): Promise<CloudConnection[]> { return this.#cloudCall('GET /api/cloud/connections', () => structuredClone(this.state.connections), 80); }
  checkCloudConnection(id: string): Promise<CloudConnection> { return this.#cloudCall(`POST /api/cloud/connections/${id}/check`, () => { const c = this.cloudConnection(id); c.checked = iso(Date.now()); return structuredClone(c); }, 900); }
  cloudInstances(): Promise<CloudInstance[]> { return this.#cloudCall('GET /api/cloud/instances', () => this.#instances(Date.now()).map((x) => x.instance), 100); }

  connectCloud(body: ConnectCloud): Promise<CloudConnection> {
    return this.#cloudCall('POST /api/cloud/connections', () => {
      const provider = mustFind(PROVIDERS, (x) => x.id === body.provider, 'provider_not_found', `no cloud provider '${body.provider}'`, 'GET /api/cloud/providers lists them.');
      const value = (key: string) => (body.values[key] ?? '').trim();
      for (const f of provider.fields) if (f.required && !value(f.key)) throw badBody(`\`${f.key}\` is required to connect ${provider.name}`);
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
      const account =
        provider.id === 'remote' ? host
        : provider.id === 'colab' ? 'Colab Pro+ / AI Ultra'
        : provider.id === 'gcp' ? `${value('project') || 'my-folo-project'} (${value('zone') || 'us-central1-a'})`
        : 'you@example.com';
      const conn: CloudConnection = {
        id: shortId('cc', `${name}:${now}:${this.state.nextId++}`), provider: provider.id, name, created: iso(now), status: 'ok',
        account, balance_usd: provider.id === 'runpod' ? 42.17 : null,
        error: null,
        note: remote && !remote.https && !remote.local ? 'Reached over http://: the token and the data travel unencrypted. Use https:// across networks you do not control.' : null,
        checked: iso(now),
        values: Object.fromEntries(provider.fields.filter((f) => value(f.key)).map((f) => [f.key, f.secret ? secretHint(value(f.key)) : value(f.key)])),
      };
      this.state.connections.push(conn);
      return structuredClone(conn);
    }, 1200);
  }

  disconnectCloud(id: string): Promise<void> {
    return this.#cloudCall(`DELETE /api/cloud/connections/${id}`, () => {
      const c = this.cloudConnection(id);
      const now = Date.now();
      const live = this.#instances(now).find(({ instance }) => instance.connection_id === id && isLiveInstance(instance));
      const active = this.state.runs.find((p) => p.cloud?.connectionId === id && isActiveRunStatus(progressAt(p, now).status));
      if (live || active)
        throw conflict('connection_in_use', live ? `${c.name} has a live instance, ${live.instance.name}` : `${c.name} has an active run, ${active!.name}`, 'Terminate its instances, or wait for its runs to end, then disconnect it.');
      this.state.connections = this.state.connections.filter((x) => x.id !== id);
    }, 300);
  }

  cloudOffers(id: string): Promise<CloudOfferList> {
    return this.#cloudCall(`GET /api/cloud/connections/${id}/offers`, () => {
      const c = this.cloudConnection(id);
      if (c.status === 'error') throw new ApiError(422, 'cloud_auth_failed', c.error ?? `${c.name} rejected the credentials`, 'Check the connection in Settings › Cloud.');
      return { offers: structuredClone(this.cloudOffersOf(c)), fetched: iso(Date.now()) };
    }, 400);
  }

  terminateCloudInstance(id: string): Promise<CloudInstance> {
    return this.#cloudCall(`DELETE /api/cloud/instances/${id}`, () => {
      const now = Date.now();
      const { instance, run: p } = mustFind(this.#instances(now), (x) => x.instance.id === id, 'instance_not_found', `no cloud instance '${id}'`, 'GET /api/cloud/instances lists them.');
      if (!isLiveInstance(instance) || instance.error || !p.cloud) return instance;
      const { done, status } = progressAt(p, now);
      if (isActiveRunStatus(status)) {
        p.terminal = { status: 'failed', atEpoch: done, error: `the instance ${instance.name} was terminated before the run ended; the checkpoints copied so far are kept`, errorCode: 'cloud_instance_lost', at: now };
        if (status === 'queued') { p.startedAt = null; p.neverStarted = true; }
      }
      p.cloud.endAt = Math.min(now, p.cloud.endAt ?? now);
      p.cloud.lost = true;
      return instanceAt(p.cloud, p.id, trainEnd(p), now) ?? instance;
    }, 500);
  }
}
