// Shared fixtures, BMP/video stubs, and route mount helpers for `routes/video/*.test.tsx` suites.
import { createComponent } from 'fw/internal';
import { vi } from 'vitest';
import type { MockApi } from '$lib/api/mock';
import type { ClassMetrics, EffectiveInference, LabelJob, ValReport, ValRequest } from '$lib/api/types';
import { encodeRgbaToBmp24, type SelectedVideoFrame } from '$lib/video/scanner';
import { click, enabledButton, openRoute, q, typeIn, until } from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';

/** Per-class validation metrics fixture with ground-truth box count. */
type CourtScore = ClassMetrics & { truths: number };

/** Builds a deterministic 64×36 24-bit BMP `File` with solid RGB color derived from `shade` and `delta`. */
export function makeBmpFile(name: string, shade: number, delta = 35): File {
  const rgba = new Uint8ClampedArray(64 * 36 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = shade; rgba[i + 1] = (shade + delta) & 255; rgba[i + 2] = (shade + delta * 2) & 255; rgba[i + 3] = 255;
  }
  return new File([encodeRgbaToBmp24(rgba, 64, 36)], name, { type: 'image/bmp' });
}

/** Uploads one synthetic BMP frame with provenance to a labeling job (marking `train` frames reviewed). */
export async function addFrame(
  api: MockApi, jobId: string, file: string, shade: number,
  { clip = file, split = 'train', inset = 4 }: { clip?: string; split?: 'train' | 'test'; inset?: number } = {},
) {
  const bmp = makeBmpFile(`${file}.bmp`, shade);
  const result = await api.addLabelImages(jobId, [bmp], undefined, [{
    file: bmp.name, boxes: [{ class: 0, x1: inset, y1: inset, x2: 20, y2: 20 }],
    provenance: { clip: `${clip}.mp4`, timestamp_ms: 1000, split_hint: split },
  }]);
  if (split === 'train') await api.reviewLabelImage(jobId, result.added[0]!.id, true);
}

/** Creates a labeling job seeded with a single reviewed training frame. */
export async function trainingJob(api: MockApi, name: string, classes: string[], frame: { file: string; clip: string; shade: number }) {
  const job = await api.createLabelJob({ name, classes });
  await addFrame(api, job.id, frame.file, frame.shade, { clip: frame.clip });
  return job;
}

/** Mounts `VideoActiveLearning` attached to `job` via `?job=<id>`. */
export const openJob = (api: MockApi, job: LabelJob) =>
  openRoute(`/datasets/label/video?job=${job.id}`, () => createComponent(VideoActiveLearning, {}), { api }).target;

/** Builds a synthetic `SelectedVideoFrame` fixture with proposed boxes. */
export function makeSelectedFrame(id: string, boxes: { class: number; name?: string; score: number }[]): SelectedVideoFrame {
  return {
    fileName: `${id}.jpg`, blob: new Blob(['img'], { type: 'image/jpeg' }),
    candidate: {
      id, clip: 'clip.mp4', timestampMs: 1000, frameIndex: 6, width: 640, height: 360, dhash: 0n, contentKey: `key:${id}`,
      splitHint: 'train', reasons: ['uncertain'], priorityScore: 0.7, uncertaintyScore: 0.7, disappearanceScore: 0, disagreementScore: 0,
      detail: 'borderline',
      boxes: boxes.map((b, i) => ({ class: b.class, name: b.name ?? '', score: b.score, x1: 10 + i * 20, y1: 10, x2: 28 + i * 20, y2: 30 })),
    },
  };
}

/** Builds a deterministic `ValReport` matching `req` and `perClass` metrics. */
export function makeValReport(
  req: ValRequest, perClass: CourtScore[], images: number,
  opts: { imgsz?: number; datasetName?: string; revision?: string; effective?: EffectiveInference } = {},
): ValReport {
  const split = req.split ?? 'val';
  const mean = (key: keyof ClassMetrics) => perClass.reduce((sum, c) => sum + c[key], 0) / perClass.length;
  const threshold = { best_conf: 0.35, best_f1: 0.8 }, precision = mean('precision'), recall = mean('recall');
  return {
    model_id: req.model_id, dataset_id: req.dataset_id, dataset_name: opts.datasetName ?? 'court-eval',
    dataset_revision: opts.revision ?? `rev:${req.dataset_id}:${split}`, split, imgsz: opts.imgsz ?? req.imgsz ?? 640, images,
    val: { map50: mean('map50'), map50_95: mean('map50_95'), precision, recall, per_class: perClass.map(({ truths: _t, ...m }) => m) },
    timing: { total_s: 0.4, per_image_ms: 10 },
    thresholds: {
      global: { ...threshold, precision, recall }, macro_f1: 0.8,
      per_class: perClass.map((c) => ({ ...threshold, class: c.class, precision: c.precision, recall: c.recall, truths: c.truths, preds: c.truths })),
    },
    ...(opts.effective !== undefined ? { effective: opts.effective } : {}),
  };
}

/** Builds a default `EffectiveInference` payload with optional field overrides. */
export const makeEffective = (overrides: Partial<EffectiveInference> = {}): EffectiveInference => ({
  task: 'val', imgsz: 640, rect: false, conf: 0.001, iou: 0.7, max_det: 300, multi_label: true, head: 'o2m',
  fusion: 'none', fusion_iou: 0.75, score: 'none', nms_kind: 'standard', nms_sigma: null, iou_alpha: 0.5,
  refine_edges: false, checkpoint_profile: 'custom_o2m', ...overrides,
});

/** Stubs `<video>` metadata and 2D `<canvas>` contexts in happy-dom for clip scanning tests. */
export function stubHtmlVideoMetadata(
  durationSec = 18, width = 640, height = 360,
  opts: { readyState?: number; fireLoaded?: boolean; src?: string; stubCanvas?: boolean } = {},
) {
  const origCreate = document.createElement.bind(document), fireLoaded = opts.fireLoaded ?? true;
  vi.spyOn(document, 'createElement').mockImplementation(((tag: string, options?: ElementCreationOptions) => {
    const el = origCreate(tag, options);
    if (tag.toLowerCase() === 'video') {
      Object.defineProperties(el, {
        videoWidth: { configurable: true, value: width }, videoHeight: { configurable: true, value: height },
        duration: { configurable: true, value: durationSec }, readyState: { configurable: true, value: opts.readyState ?? 4 },
        src: { configurable: true, set() { if (fireLoaded) queueMicrotask(() => el.dispatchEvent(new Event('loadedmetadata'))); }, get() { return opts.src ?? 'blob:stub'; } },
      });
      vi.spyOn(el as HTMLVideoElement, 'pause').mockImplementation(() => {});
      vi.spyOn(el as HTMLVideoElement, 'load').mockImplementation(() => {});
    }
    if (opts.stubCanvas !== false && tag.toLowerCase() === 'canvas') {
      vi.spyOn(el as HTMLCanvasElement, 'getContext').mockReturnValue({
        drawImage: vi.fn(), putImageData: vi.fn(),
        getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h })),
        createImageData: vi.fn((w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h })),
      } as unknown as CanvasRenderingContext2D);
      vi.spyOn(el as HTMLCanvasElement, 'toBlob').mockImplementation((cb) => cb(null));
    }
    return el;
  }) as typeof document.createElement);
}

/** Loads the 3-clip synthetic demo, runs a scan, and waits for the Step 2 review queue. */
export async function openUploadQueue(api: MockApi, samples = '18', budget = '4') {
  const { target } = openRoute('/datasets/label/video', () => createComponent(VideoActiveLearning, {}), { api });
  await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');
  click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
  await enabledButton(target, 'button[data-start-scan]', 'scan ready');
  typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, samples);
  typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, budget);
  click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
  await until(() => q('[data-step-panel="queue"]', target), 'Step 2 queue');
  return target;
}
