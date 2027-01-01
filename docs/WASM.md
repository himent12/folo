# FOLO in the browser (folo-wasm)

`crates/folo-wasm` runs FOLO detectors, instance segmentation (`FoloSegmenter`), semantic segmentation (`FoloSemSeg`),
pose estimation (`FoloPoseEstimator`), oriented boxes (`FoloObbDetector`), image classification (`FoloClassifier`),
monocular depth (`FoloDepth`), multi-object tracking (`FoloTracker`: ByteTrack, BoT-SORT, OC-SORT), interactive
flow-matching world models (`FoloWorld`), and unified FOLO-Omni Vision + World models (`FoloOmni`) entirely in the page: it loads a `.folo` file from bytes and runs
inference on **WebGPU** (folo-gpu's kernels through wgpu's browser backend) or, without WebGPU, on the **CPU**
(folo-core's kernels compiled to wasm with SIMD128). Detection results have the shape of `POST /api/predict`
(docs/API.md), so a page can switch between the server and the browser without changing how it reads them; world and
omni rollouts emit tight RGBA `Uint8Array` frames ready for HTML5 `<canvas>` `ImageData` and support zero-server Real
vs Model stepping against built-in environments.

## Building

```sh
sh scripts/build-wasm.sh            # or: powershell -File scripts\build-wasm.ps1
```

writes `apps/studio/public/folo-wasm/` (git-ignored): `folo_wasm.js` (an ES module), `folo_wasm_bg.wasm` (about 11.6 MB,
3.8 MB gzipped, after `wasm-opt`) and TypeScript declarations (`folo_wasm.d.ts`). Requirements: the `wasm32-unknown-unknown` target
(the script adds it with rustup) and `wasm-bindgen-cli` at exactly the version of `wasm-bindgen` in `Cargo.lock`
(`cargo install wasm-bindgen-cli --version <v> --locked`; the script looks on `PATH` and in `$FOLO_TOOLS/bin`).
`--dev` builds unoptimised, `--out DIR` writes elsewhere, `--locked` (`-Locked`) refuses to update `Cargo.lock`; `wasm-opt` is applied when it is on `PATH`. CI's `wasm` job
runs the same script on every PR, and the release workflow runs it (with a pinned `wasm-opt`) before `vite build`,
so `apps/studio/dist/folo-wasm/` and the Studio embedded in release binaries include it (`folo doctor` reports
`web_folo_wasm`; docs/RELEASE.md). Vite serves `apps/studio/public/` as is, so Studio imports it as
`/folo-wasm/folo_wasm.js`.

## JS API

```js
import init, { FoloDetector, FoloTracker, hasWebGpu, version } from "/folo-wasm/folo_wasm.js";

await init();                                          // fetches and instantiates folo_wasm_bg.wasm (once)
// Any .folo bytes (folo-* v1 or folo2-* v2-Iso); from folo serve: GET /api/models/{id}/weights (?format=f16 for small export).
const bytes = new Uint8Array(await (await fetch("/api/models/m_31aa/weights?format=f16")).arrayBuffer());
const det = await FoloDetector.load(bytes, { backend: "auto", modelId: "m_31aa" });
det.backend;                                           // "webgpu" | "cpu"
det.info();                                            // see below

const res = await det.detect(imageData, undefined, undefined, { preset: "balanced", conf: 0.25 });
// or: await det.detect(rgbaBytes, width, height, options)
const prof = await det.profile({ budgetMs: 33.3 });    // auto-recommends fast | balanced | accurate on this device
const tiled = await det.detectTiled(imageData, undefined, undefined, { tileSize: 640, overlap: 0.2, fullImage: true });
const tta = await det.detectTta(imageData, undefined, undefined, { hflip: true, scales: [0.83, 1.0, 1.17] });

// Only some classes, by id or name, with NMS across them:
const cars = await det.detect(imageData, undefined, undefined, { classes: ["car", 7], agnosticNms: true });

// Multi-object tracking over frame-by-frame detections (ByteTrack; BoT-SORT and OC-SORT with `kind`):
const tracker = new FoloTracker({ highThresh: 0.5, lowThresh: 0.1, trackBuffer: 30, classes: det.info().classes });
const tracks = tracker.update(res.boxes);              // FoloTrackedBox[] with persistent track_id, age, hits, state
tracker.reset();                                       // clears state between videos / streams
tracker.free();
det.free();                                            // releases the model (wasm memory, GPU buffers)
```

### `FoloDetector.load(bytes, options?) → Promise<FoloDetector>`
`bytes` is a `Uint8Array` or `ArrayBuffer` holding a `.folo` file for either **FOLO v1** (`folo-*`) or **FOLO v2-Iso** (`folo2-*`, including `o2o`, `iou_head`, and `folo.quant` int8 quantized checkpoints): weights, a checkpoint (its EMA weights are used),
an export (`folo export`, F32 or F16), or a quantized checkpoint (`folo quantize` for v1 `folo-*`, or `folo2-*` calibrated via the Rust API), matching `Predictor::open` / `Predictor::open_int8`. The model is fused (`Conv+BN` and v2 `WS-QARepConv3x3` multi-branch folding) on
the CPU, then moved to the backend. Options (all optional; unknown fields are ignored):

| option | default | meaning |
|---|---|---|
| `backend` | `"auto"` | `"auto"`: WebGPU when it initialises and passes a test pass (a small gray image letterboxed to `imgsz`, which also compiles the kernels a real call needs), otherwise the CPU, with the reason in `info().fallback` (explicit `precision: "int8"` on `"auto"` runs directly on the CPU). `"webgpu"`: WebGPU or a rejected promise. `"cpu"`: always the CPU |
| `modelId` | `""` | echoed as `model_id` in every result |
| `imgsz` | the file's `folo.imgsz` | letterbox size `S` (a multiple of 32): one image is padded `rect` to multiples of 32 inside `S × S`, like `folo predict` |
| `precision` | omitted (auto) | `"f32"`: always f32. `"f16"`: half precision (f16 weights and activations, f32 accumulation) on WebGPU when the adapter has `shader-f16`; on the CPU or without `shader-f16` the model runs in f32 and `info().precisionFallback` says why. `"int8"`: post-training int8 backbone & neck on the CPU (WASM SIMD128 `i32x4_dot_i16x8` / native SIMD) using the file's `folo.quant` calibration metadata (requires `folo.quant` on `"auto"`/`"cpu"`; on explicit `backend: "webgpu"` it runs in f32 and records `info().precisionFallback`). When omitted, WebGPU runs in `"f32"` and the CPU activates `"int8"` automatically when the file carries valid `folo.quant` metadata |

Rejects with an `Error` whose message says what is wrong (not a `.folo` file, unsupported config, missing/mismatched
`folo.quant` calibration when `precision: "int8"` is requested, no WebGPU, a
detached buffer, ...). `detect` likewise never throws: every problem rejects its promise.

### `detector.detect(image, width?, height?, options?) → Promise<FoloDetectResult>`
`image` is an `ImageData` (or any `{ data, width, height }`, in which case `width` / `height` may be `undefined`),
or raw RGBA bytes (`Uint8Array` / `Uint8ClampedArray`, `width × height × 4`, rows top to bottom) with `width` and
`height`. Alpha is ignored. The pixels are copied before the call returns, so the buffer may be reused at once.
Options match `/api/predict` (docs/API.md), resolved centrally through `folo_vision::preset::resolve_inference`:
- `preset`: `"fast"`, `"balanced"`, or `"accurate"`. When `preset` is omitted and no explicit post-processing override
  (`iou`, `fusion`, `fusionIou`, `score`, `nmsKind`, `iouAlpha`, `iouRankBlend`, `refineEdges`) is supplied, `detect` defaults to
  `"balanced"` (checkpoint-aware: `sebf` + `dfl-rank` + `iou 0.78` on COCO `o2m`, model-free `sebf` + `iou 0.70` on
  custom or `iou_head` checkpoints, NMS-free top-k on `o2o`). Passing an explicit post-processing knob such as
  `{ iou: 0.7 }` without `preset` preserves legacy plain post-processing (`fusion: "none"`, `score: "none"`,
  `refine_edges: false`) for backward compatibility (rank blending uses an explicit score rule with `iouAlpha: 0`, e.g.
  `{ fusion: "sebf", score: "dfl-rank", iouAlpha: 0, iouRankBlend: 0.5 }`).
- `conf` (0.25, `0..=1`), `iou` (`0..=1`, preset default `0.70` or `0.78`), `maxDet` (300, `>= 1`), `rect` (`true`
  stride-32 rectangular letterbox; `false` forces square), `head` (`"o2m"` | `"o2o"`).
- Explicit post-processing overrides (always win over preset defaults): `fusion` (`"none" | "vote" | "dfl" | "sebf" |
  "w2"`), `fusionIou` (`0..=1`), `score` (`"none" | "consensus" | "elc" | "dfl-consensus" | "dfl-repulse" | "dfl-cgr"
  | "dfl-cgr-diou" | "dfl-loop" | "dfl-rank"`), `nmsKind` (`"standard" | "diou" | "soft_linear" | "soft_gaussian" |
  "matrix_linear" | "matrix_gaussian"`, or tagged `{ kind: "soft_gaussian" | "matrix_gaussian", sigma?: number }`),
  `iouAlpha` (`[0, 1)`), `iouRankBlend` (`0..=1`, requires `iouAlpha: 0` on `iou_head` checkpoints to blend post-rescoring
  rank with localization-quality logits), and `refineEdges` (single-pass RGB edge refinement).
  Detection and profiling use [embedded detector calibration](FORMAT.md#detector-calibration-tables)
  on CPU and WebGPU. The one-to-many head uses the rank table for `score: "dfl-rank"`.
  A 27-feature table needs a v2 IoU head and `iouAlpha: 0`. The edge table applies only with
  RGB refinement. Inactive tables are ignored.
- `perClassConf`: optional `Record<number, number>` mapping canonical non-negative integer class IDs (`"0"`, `"1"`, ...)
  to finite confidence thresholds in `[0, 1]`. Classes present in `perClassConf` use their mapped threshold instead of
  `conf`; all other classes fall back to `conf`. With an `o2o` head, these thresholds act after the cut to `maxDet`, as
  in native prediction, so fewer boxes can come back.
- `confInclusive`: optional boolean (default `false`). When `true`, uses inclusive (`score >= conf`) thresholding
  matching `folo val`'s calibrated F1 operating points (`ThresholdCalibration`); when `false`, uses strict `score > conf`.
  Both `perClassConf` and `confInclusive` are inherited by `detectTiled` and `detectTta` on both CPU and WebGPU paths.
  The last digits of a score can differ from native prediction. In a test on the CPU with `folo-n` and 24 photos, the
  browser module found the same boxes, with scores at most 0.000005 apart. So a box whose native score is exactly the
  threshold can be missing. To keep it, lower the threshold slightly, for example by 0.00001. With the `accurate`
  preset, check that on your own images.
- `classes`: optional array of class ids and names. Only these classes are kept, before NMS and before `maxDet` counts,
  with an `o2o` head too. A name matches exactly, or else in any letter case. A class that the model does not have
  rejects the call, and an empty array keeps nothing. `FoloOmni.detect` takes it too.
- `agnosticNms`: optional boolean (default `false`). When `true`, boxes of different classes suppress each other, also
  where `detectTiled` and `detectTta` merge their passes (as with `classAgnostic`). An `o2o` head runs no NMS on a
  single view, which `effective.notes` then says. `FoloOmni.detect` takes it too.
- `fitMode`: applies only to `FoloOmni.detect` (`"stretch"` | `"letterbox"`) and is ignored by `FoloDetector` (which
  always uses aspect-preserving letterboxing matching the native predictor).
The result is `/api/predict`'s response (including `effective`: the resolved preset — omitted in raw legacy mode —
thresholds, fusion/score/NMS rules, `nms_sigma` when Gaussian NMS is active, `refine_edges`, `checkpoint_profile`,
`overrides`, and advisory `notes`) plus `backend`:

```jsonc
{ "model_id": "m_31aa", "image": { "width": 1280, "height": 720 },
  "boxes": [{ "class": 1, "name": "square", "score": 0.93, "x1": 10, "y1": 20, "x2": 200, "y2": 180 }],
  "timing": { "preprocess_ms": 2.8, "inference_ms": 10.8, "postprocess_ms": 0.4, "total_ms": 14.0 },
  "device": "gpu:0",            // "gpu:0" on WebGPU, "cpu" on the CPU, as the server reports them
  "effective": { "preset": "balanced", "task": "predict", "imgsz": 640, "rect": true, "conf": 0.25, "iou": 0.78,
    "max_det": 300, "multi_label": false, "head": "o2m", "fusion": "sebf", "fusion_iou": 0.75, "score": "dfl-rank",
    "nms_kind": "standard", "iou_alpha": 0.5, "refine_edges": false, "checkpoint_profile": "coco_o2m" },
  "backend": "webgpu" }         // "webgpu" | "cpu"
```

Boxes are in image pixels, highest score first, with the same letterbox, decode and NMS as the native predictor.
Timings use `performance.now()` (coarsened by browsers to 0.1 ms, or 5 µs on cross-origin isolated pages).
`preprocess_ms` is RGBA → RGB (SIMD128 `rgba_to_rgb`), letterbox and upload on WebGPU, or direct zero-intermediate-RGB
SIMD128 RGBA → planar-`f32` letterboxing on the CPU; on WebGPU `inference_ms` is the forward pass, device-side candidate
extraction (`Tensor::detect_candidates_with_iou`, or dense decode fallback) and the awaited compact readback (the forward pass is
queued work, the readback is where the GPU time shows), and `postprocess_ms` is NMS and rescaling. On the CPU the split
matches the native predictor: on the candidate-first path (`predict_candidates`), forward, candidate selection, and
sparse box decode count in `inference_ms` while `finish_candidates` (NMS / top-k) and rescaling count in
`postprocess_ms`; on the dense fallback path (`out.detections`), decode counts in `postprocess_ms`.
Several `detect` calls may be in flight on one detector; each awaits its own readback. Repeated frames of the same
or smaller size reuse `FoloDetector`'s internal RGBA input copy buffer, RGB staging buffer (WebGPU), and letterbox
work buffers (CPU) with zero per-frame scratch reallocations. All numeric arguments (`width`, `height`, and every
numeric option) reject `NaN`, `±Infinity`, zero/negative dimensions, and out-of-range values with a rejected `Error`
instead of silently coercing or panicking.

### `detector.detectTiled(image, width?, height?, options?) → Promise<FoloDetectResult>`
Runs **SAHI (Slicing Aided Hyper Inference)** overlapping tiled detection for small objects in high-resolution
images, matching `folo_vision::Predictor::predict_tiled`: slices the image into uniform overlapping tiles, runs them
(in bounded batches of `tileBatch` on WebGPU with automatic OOM half-splitting, or direct zero-RGB-intermediate RGBA
crops on the CPU), optionally runs one full-image pass so large boundary-spanning objects stay intact, and merges all
detections deterministically in original-image pixel coordinates. When the image fits in a single tile, it degrades
directly to a single pass with zero slicing overhead. Grids exceeding 4,096 tiles (`MAX_BROWSER_TILES`, checked in
`O(1)` before allocating the tile grid) reject with an `Error`.

Options extend `FoloDetectOptions` (including `preset`, `conf`, `iou`, `maxDet`, `rect`, `head`, `fusion`,
`fusionIou`, `score`, `nmsKind` (string or `{ kind, sigma? }`), `iouAlpha`, `iouRankBlend`, `perClassConf`,
`confInclusive`, `classes`, and `agnosticNms`; explicit `refineEdges: true` is rejected in tiled mode and preset
`accurate` skips edge refinement with a note in `effective.notes`; Matrix-NMS pre-NMS candidates are capped at `1024`):

| option | default | meaning |
|---|---|---|
| `tileSize` | `640` | convenience square tile size in pixels (`tileWidth` / `tileHeight` override it when set) |
| `tileWidth`, `tileHeight` | `tileSize` (or `640`) | target tile dimensions in pixels (`>= 1`, clamped to image size) |
| `overlap` | `0.2` | convenience symmetric overlap ratio in `[0, 1)` (`overlapX` / `overlapY` override it) |
| `overlapX`, `overlapY` | `overlap` (or `0.2`) | horizontal / vertical overlap ratios in `[0, 1)` |
| `fullImage` | `true` | also run one full-image pass alongside the tiles (also accepts `fullImagePass`) |
| `tileBatch` | `8` | maximum cropped tiles predicted per WebGPU batch (`>= 1`; additionally bounded by 32 MiB host RGB crop and 64 MiB letterboxed input tensor budgets per batch; pre-merge detections are capped at 200,000) |
| `mergeMetric` | `"ios"` | `"ios"` (Intersection-over-Smaller, suppresses truncated tile-seam fragments) or `"iou"`. Boxes cut off at an edge between tiles are merged last, by [a rule of their own](VISION.md#tiled-inference-sahi) |
| `mergeThreshold` | `0.5` | cross-tile merge overlap threshold in `[0, 1]` (also accepts `mergeIou`); not used for boxes cut off at an edge between tiles |
| `mergeFusion` | `"vote"` | cross-tile box refinement: `"vote"`, `"none"`, `"dfl"`, or `"sebf"` |
| `classAgnostic` | `false` | merge overlapping detections across different classes |

### `detector.detectTta(image, width?, height?, options?) → Promise<FoloDetectResult>`
Runs **Test-Time Augmentation (TTA)** matching `folo_vision::Predictor::predict_tta`: evaluates each resolved
stride-32 inference scale (and optionally a horizontally flipped mirror — batched together per scale on WebGPU, or
mirrored via SIMD128 4-pixel-per-instruction RGBA reversal on the CPU), maps mirrored boxes back to original pixel
coordinates, and merges all views deterministically. When TTA resolves to a single unflipped view, it runs a single
pass at that size without cross-view merging.

Options extend `FoloDetectOptions` (including `preset`, `conf`, `iou`, `maxDet`, `rect`, `head`, `fusion`,
`fusionIou`, `score`, `nmsKind` (string or `{ kind, sigma? }`), `iouAlpha`, `iouRankBlend`, `perClassConf`,
`confInclusive`, `classes`, and `agnosticNms`; explicit `refineEdges: true` is rejected in TTA mode and preset
`accurate` skips edge refinement with a note in `effective.notes`; Matrix-NMS pre-NMS candidates are capped at `1024`):

| option | default | meaning |
|---|---|---|
| `hflip` | `true` | also evaluate a horizontally flipped copy of the image at each scale |
| `scales` | `[0.83, 1.0, 1.17]` | positive finite multipliers applied to the detector's `imgsz` (each rounded multiple of 32 must lie in `32..=8192`; duplicates are deduplicated in first-seen order) |
| `mergeIou` | resolved `iou` | cross-view IoU threshold in `[0, 1]` (defaults to the resolved preset's `iou`, e.g. `0.78` on COCO `balanced`/`accurate` or `0.70` on `fast`/custom `balanced`) |
| `mergeFusion` | `"vote"` | cross-view box refinement: `"vote"`, `"none"`, `"dfl"`, or `"sebf"` |
| `classAgnostic` | `false` | merge overlapping detections across different classes |

### `detector.profile(options?)` & `detector.profile(image, width?, height?, options?) → Promise<FoloInferenceProfileReport>`
Profiles `fast`, `balanced`, and `accurate` presets directly on the loaded browser backend (WebGPU or WASM CPU) and
checkpoint with warmup and interleaved timed rounds (rotating preset order per round), delegating percentile
summarization and budget recommendation to `folo_vision::preset::recommend_profile`. When no image is supplied (either
`det.profile(options)` or `det.profile(null, undefined, undefined, options)`), uses the deterministic 640×480
high-contrast synthetic probe image (`probe_source: "synthetic"`); passing an `ImageData`, `{ data, width, height }`,
or raw RGBA bytes profiles on that exact image (`probe_source: "image"`).

Options (`FoloProfileOptions`, all optional): `budgetMs` (finite > 0), `overridePreset` (`"fast" | "balanced" |
"accurate"`), `task` (`"predict"` default or `"val"`), `imgsz`, `rect`, `conf`, `maxDet`, `head`, `warmup` (`0..=100`,
defaults 3 CPU / 5 WebGPU), and `repeats` (`1..=500`, defaults 10 CPU / 20 WebGPU). Returns the same
`InferenceProfileReport` shape as `POST /api/models/{id}/profile` (docs/API.md) plus `backend` (`"webgpu" | "cpu"`).

### `detector.info() → FoloDetectorInfo`
`{ backend, device, adapter, fallback, precision, precisionFallback, simd128, threads, family, arch, headMode, hasO2o, hasIouHead, checkpointProfile, imgsz, classes, modelId }`:
`adapter` is the GPU adapter's name, or `null` when the browser does not disclose it (Chrome does not); `fallback` is
why `auto` chose the CPU (`null` otherwise); `precision` is what the model runs in (`"f32"`, `"f16"`, or `"int8"`) and
`precisionFallback` why a requested or embedded precision runs in f32 (`null` otherwise); `simd128` is whether the module was built with SIMD128 (always, from the script);
`threads` is 1 (see Limitations); `family` is `"folo"` or `"folo2"`; `arch` is e.g. `"folo-n"` or `"folo2-n"`; `headMode` is `"o2m"` (NMS) or `"o2o"` (NMS-free top-k); `hasO2o` reports whether the model includes a one-to-one head branch; `hasIouHead` reports whether a FOLO v2 model includes the `iou_head` localization-quality branch; and `checkpointProfile` reports the capability tier guiding preset selection (`"coco_o2m"`, `"custom_o2m"`, `"iou_head"`, `"o2o"`, or `"non_standard"`).

### `inspectModelTask(bytes) → FoloModelTask`
Tells which class loads a `.folo` file, from its `folo.task`:

| result | class |
|---|---|
| `"detect"` | `FoloDetector` |
| `"segment"` | `FoloSegmenter` |
| `"pose"` | `FoloPoseEstimator` |
| `"obb"` | `FoloObbDetector` |
| `"classify"` | `FoloClassifier` |
| `"semseg"` | `FoloSemSeg` |
| `"depth"` | `FoloDepth` |
| `"world"` | `FoloWorld` |
| `"omni"` | `FoloOmni` |

Other names, such as `"world-vae"`, come back as they are ([FORMAT.md](FORMAT.md)). No class
here loads such a file by itself. Only the file's header is copied into wasm memory and checked, so the size of the
weights does not matter, and `bytes` may even end after the header. Throws an `Error` if `bytes` do not start with the header of a `.folo` file. The `load` of
`FoloDetector`, `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg` and `FoloDepth`
makes the same check and names the right class in its error.

### `FoloSegmenter` (instance segmentation)

```js
const seg = await FoloSegmenter.load(bytes, { backend: "auto" });
const { boxes } = await seg.predict(imageData, undefined, undefined, { conf: 0.4, classes: ["person"] });
for (const box of boxes) {
  const path = new Path2D();
  for (const [x, y, ...rest] of box.polygons) {
    path.moveTo(x, y);
    for (let i = 0; i < rest.length; i += 2) path.lineTo(rest[i], rest[i + 1]);
    path.closePath();
  }
  ctx.fill(path, "evenodd"); // holes are outlines of their own
}
seg.free();
```

`FoloSegmenter.load(bytes, options?)` takes a `.folo` file with `folo.task` `"segment"`
([VISION.md](VISION.md#instance-segmentation-and-pose)) and the `backend`, `modelId`, `imgsz` and `precision` of
`FoloDetector.load`. The precision is `"f32"` or `"f16"`. Where `"f16"` is not available, and for `"int8"`, the model
runs in f32 and `info().precisionFallback` says why.

`seg.predict(image, width?, height?, options?)` takes the image like `detect`. Options (all optional):

| option | default | meaning |
|---|---|---|
| `conf`, `iou`, `maxDet`, `perClassConf`, `confInclusive`, `classes`, `agnosticNms` | `0.25`, `0.7`, `300`, none, `false`, all, `false` | as for `detect`. There are no presets: box fusion, score rules and soft NMS move or re-score a box away from the anchor that its mask belongs to |
| `rect` | `true` | pad the image only to multiples of 32, as [`InputSize::rect`](VISION.md#shape-of-the-input) does in Rust. `false` pads to a square and gives the result of `FoloSegmentModel::predict` up to float rounding |
| `masks` | `"polygons"` | `"polygons"` or `"rle"`, see below |
| `maskThreshold` | `0.5` | a pixel belongs to the object when its probability is above this (`0..=1`) |
| `maskSize` | `2048` | longest side of the masks (`32..=8192`) |

It resolves to `/api/predict`'s response without `effective`, plus `backend`. Each box also has:

- `area`: the mask's area in image pixels.
- `polygons` (with `masks: "polygons"`): the mask's outlines, largest first, each as `[x0, y0, x1, y1, ...]` in image
  pixels. They run along the pixel edges, so filling all of them with the even-odd rule gives the mask exactly.
- `rle` (with `masks: "rle"`): `{ size: [height, width], counts }`, COCO's uncompressed run lengths. The pixels are
  counted column by column, in turn outside and inside the object, starting outside.

**Memory.** Masks are bits, not bytes, and never leave wasm memory. They have the size of the image up to `maskSize` on
the longest side. Larger images get coarser masks, in whose cells `rle.size` counts, while `polygons` and `area` stay in
image pixels. With the default, one mask takes at most 512 KiB, and 300 take 150 MiB. A call whose `maxDet` masks could
take more than 512 MiB is rejected before the network runs.

### `FoloPoseEstimator` (pose estimation)

```js
const pose = await FoloPoseEstimator.load(bytes, { backend: "auto" });
const { boxes } = await pose.predict(imageData);
for (const [x, y, visibility] of boxes[0].keypoints) if (visibility > 0.5) ctx.fillRect(x - 2, y - 2, 4, 4);
pose.free();
```

`FoloPoseEstimator.load` and `predict` take the options of `FoloSegmenter`, without the three about masks, and a `.folo`
file with `folo.task` `"pose"`. Each box also has `keypoints`: `[x, y, visibility]` per keypoint, in the order of the
model's layout. `x` and `y` are image pixels, moved into the image where they fall outside. `visibility` is the
probability that the point is there, seen or hidden, and `1` for models that do not predict it (`kptShape: [K, 2]`).

### `FoloObbDetector` (oriented boxes)

```js
const obb = await FoloObbDetector.load(bytes, { backend: "auto" });
const { boxes } = await obb.predict(imageData, undefined, undefined, { conf: 0.4, classes: ["ship"] });
for (const { corners } of boxes) {
  ctx.beginPath();
  for (const [x, y] of corners) ctx.lineTo(x, y);
  ctx.closePath();
  ctx.stroke();
}
obb.free();
```

`FoloObbDetector.load` takes the options of `FoloSegmenter.load` and a `.folo` file with `folo.task` `"obb"`
([VISION.md](VISION.md#oriented-boxes-obb)). `predict` takes the options of `FoloPoseEstimator.predict`, with two other
defaults: `iou` is `0.45` and measures the exact overlap of the turned boxes, and `confInclusive` is `true`. These are
the defaults of `FoloObbModel::predict` in Rust, whose result `rect: false` gives, up to float rounding. `classes` and
`perClassConf` apply before NMS and before `maxDet`. For models without NMS (`o2o`) too: there, `detect` applies
`perClassConf` after `maxDet`.

Each box has:

- `class`, `name` and `score`, as in `detect`.
- `cx`, `cy`, `w`, `h`: the centre and the two sides in image pixels, and `angle`: the direction of the side `w` in
  radians, clockwise, in `[0, π/2)` ([DATA.md](DATA.md#yolo-obb-rotated-boxes)). `w` can be the shorter side.
- `corners`: `[[x, y], [x, y], [x, y], [x, y]]` in order around the box. Corners of an object that the image cuts off
  can lie outside the image.
- `x1`, `y1`, `x2`, `y2`: the upright rectangle around the box, cut at the edges of the image, so code that draws or
  tracks the boxes of `detect` works with these too.

### `FoloClassifier` (image classification)

```js
const classifier = await FoloClassifier.load(bytes, { backend: "auto" });
const { top } = await classifier.predict(imageData, undefined, undefined, { topK: 3 });
console.log(top[0].name, top[0].score);
classifier.free();
```

`FoloClassifier.load` takes the options of `FoloSegmenter.load` and a `.folo` file with `folo.task` `"classify"`
([VISION.md](VISION.md#image-classification-classify)). `predict` takes the image like `detect` and looks at its central
square only, resized to `imgsz`, as `FoloClassifier::predict` does in Rust. Its one option is `topK`, the number
of classes to return (default `5`, at least 1). A model with fewer classes returns them all.

It resolves to `{ model_id, image, top, timing, device, backend }`. `top` holds `{ class, name, score }`, the most likely
class first. `score` is the probability of the class, and those of all classes add up to 1.

### `FoloSemSeg` (semantic segmentation)

```js
const semseg = await FoloSemSeg.load(bytes, { backend: "auto" });
const { mask, classes } = await semseg.predict(imageData);
ctx.putImageData(new ImageData(semseg.overlayRgba(mask, imageData), imageData.width), 0, 0);
for (const { name, fraction } of classes) console.log(name, `${(100 * fraction).toFixed(1)} %`);
semseg.free();
```

`FoloSemSeg.load` takes the options of `FoloSegmenter.load` and a `.folo` file with `folo.task` `"semseg"`
([VISION.md](VISION.md#semantic-segmentation)). `semseg.predict(image, width?, height?, options?)` takes the image like
`detect` and gives every pixel a class. Options (all optional):

| option | default | meaning |
|---|---|---|
| `rect` | `true` | pad the image only to multiples of 32, as [`InputSize::rect`](VISION.md#shape-of-the-input) does in Rust. `false` pads to a square and gives the mask of `FoloSemSegModel::predict` up to float rounding, for images up to `maskSize` |
| `maskSize` | `2048` | longest side of the mask (`32..=8192`). Larger images get a coarser mask, which has the classes at the centres of its cells |

It resolves to `{ model_id, image, mask, classes, timing, device, backend }`:

- `mask`: `{ width, height, data }`. `data` is a `Uint8Array` of class ids, row by row: pixel `(x, y)` has the class
  `data[y * width + x]`. The mask has the size of the image, or less if that exceeds `maskSize`.
- `classes`: `{ class, name, pixels, fraction }` for each class in the mask, the largest first. `pixels` counts pixels of
  the mask, and `fraction` is their part of it.

**Time.** The CPU picks the class of each pixel on both backends. On one desktop, a mask of 1280×720 pixels takes about
2 ms with 5 classes and 4 ms with 80. Places where many classes meet take longer than large regions. For large images on
slow devices, set a smaller `maskSize`.

Two methods paint a mask without a loop over its pixels in JS. Both return RGBA bytes for `new ImageData(bytes, width)`
and also work in a worker or in Node:

- `semseg.overlayRgba(mask, image, width?, height?, options?)` blends the colours into the image and keeps its alpha. The
  result has the size of the image, over which the mask is stretched, so a coarser mask or a smaller copy of the image
  works too.
- `semseg.colorize(mask, options?)` gives only the colours, at the size of the mask and transparent where nothing is
  painted, for a canvas on top of the image or video. CSS can scale it (`image-rendering: pixelated` keeps hard edges).

| option | default | meaning |
|---|---|---|
| `opacity` | `0.5` | strength of the colours: `0` is invisible, `1` hides the image |
| `colors` | `info().colors` | `"#rrggbb"` for each class, by id. Must have as many entries as the model has classes |
| `classes` | all | paint only these classes, by id or name. The rest of the image stays as it is |

A legend can take its colours from `info().colors`. They are fixed: the first 16 are Studio's class colours, and all 256
that a mask can hold differ. Mask values that are no class of the model, such as the 255 of unlabelled pixels, are not
painted.

### `FoloDepth` (monocular depth)

```js
const estimator = await FoloDepth.load(bytes, { backend: "auto" });
const { depth } = await estimator.predict(imageData);
console.log(`${depth.minDepth.toFixed(1)} to ${depth.maxDepth.toFixed(1)} m`);
ctx.putImageData(new ImageData(estimator.colorize(depth), depth.width), 0, 0);
estimator.free();
```

`FoloDepth.load` takes the options of `FoloSegmenter.load` and a `.folo` file with `folo.task` `"depth"`
([VISION.md](VISION.md#monocular-depth)). `estimator.predict(image, width?, height?, options?)` takes the image like
`detect` and estimates how far away every pixel is. Options (all optional):

| option | default | meaning |
|---|---|---|
| `rect` | `true` | pad the image only to multiples of 32, as [`InputSize::rect`](VISION.md#shape-of-the-input) does in Rust. `false` pads to a square and gives the depths of `FoloDepthModel::predict` up to float rounding, for images up to `mapSize` |
| `mapSize` | `2048` | longest side of the depth map (`32..=8192`). Larger images get a coarser map, which has the depths at the centres of its cells |

It resolves to `{ model_id, image, depth, timing, device, backend }`. `depth` has:

- `width`, `height`: the size of the image, or less if that exceeds `mapSize`.
- `data`: a `Float32Array` of depths, row by row: pixel `(x, y)` has the depth `data[y * width + x]`. The unit is that of
  the model's training data, so metres for a model trained on metres. Every depth lies in `info().depthRange`, the range
  that the model was trained for, even where the scene is nearer or farther.
- `minDepth`, `maxDepth`, `meanDepth`: the smallest, largest and mean depth in `data`.

Two methods paint a depth map. Both return RGBA bytes for `new ImageData(bytes, width)` and also work in a worker or in
Node. They take any `{ width, height, data }` with a `Float32Array`, for example a measured map:

- `estimator.colorize(depth, options?)` gives a picture with the size of the map.
- `estimator.overlayRgba(depth, image, width?, height?, options?)` blends the colours into the image and keeps its alpha.
  The result has the size of the image, over which the map is stretched.

| option | default | meaning |
|---|---|---|
| `colormap` | `"turbo"` | `"turbo"` separates close depths best: near is dark red, far dark blue. `"inferno"` goes from light yellow (near) to black (far), and its lightness changes evenly |
| `range` | the map's | `[near, far]`: the depths that get the nearest and the farthest colour, as do depths beyond them. Set it for video, for example to `info().depthRange`, or the colours change with the nearest and the farthest pixel of each frame |
| `opacity` | `1` for `colorize`, `0.5` for `overlayRgba` | strength of the colours: `0` is invisible, `1` hides the image |

The colours are those of `colorize` in Rust. Values that are no depth (`0`, negative or not finite) are not painted.

### `info()` of the task classes

`info()` of `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg` and `FoloDepth`
returns `{ task, backend, device, adapter, fallback, precision, precisionFallback, simd128, threads, family, arch, imgsz,
classes, modelId }`, which mean what they do for `FoloDetector` (`family` and `arch` are those of the detector that the
model is built on, and `classes` is empty for depth), plus `numProtos` (instance segmentation), `kptShape` (pose),
`colors` (semantic segmentation) or `depthRange` (depth). `backend` is a property, as on `FoloDetector`.

### `new FoloTracker(options?) → FoloTracker`
Stateful multi-object tracker backed by `folo_vision::track::MultiObjectTracker`, for tracking objects across video or
webcam frames in the browser. [VISION.md](VISION.md) compares the three algorithms. Call `tracker.free()` when finished.

| `kind` | for |
|---|---|
| `"bytetrack"` (default) | a camera that stands still, and the lowest cost |
| `"botsort"` | a moving camera, and matching by appearance (`withReid`) |
| `"ocsort"` | objects that turn or stop while hidden |

Options (`FoloTrackOptions`, all optional; unknown fields are ignored):

| option | default | meaning |
|---|---|---|
| `kind` | `"bytetrack"` | the algorithm, see above |
| `highThresh` | `0.5` | minimum score for stage-1 high-confidence association (`0..=1`) |
| `lowThresh` | `min(0.1, highThresh)` | minimum score for stage-2 low-confidence occlusion recovery (`0..=highThresh`). OC-SORT uses it only with `useLowScores` |
| `newTrackThresh` | `max(0.6, highThresh)` | minimum score to spawn a new track (`highThresh..=1`) |
| `matchIou` | `0.2` | minimum IoU for stage-1 association (`0..=1`) |
| `secondMatchIou` | `0.5` | minimum IoU for stage-2 occlusion recovery (`0..=1`). OC-SORT uses it only with `useLowScores` |
| `tentativeMatchIou` | `0.3` | minimum IoU for tentative (unconfirmed) tracks (`0..=1`). OC-SORT has no such stage and ignores it, though `config()` returns it |
| `trackBuffer` | `30` | consecutive missed frames a lost track coasts before retiring (`>= 0`) |
| `minHits` | `1` | consecutive matched detections required before confirming a new track (`>= 1`) |
| `classAware` | `true` | require matching `class` IDs when associating detections with tracks |
| `classes` | `[]` | optional class name table indexed by `class` (populates `FoloTrackedBox.name`) |
| `gmc` | `"sparse_block_flow"` with BoT-SORT, `"none"` with OC-SORT | camera motion compensation, from the frames given to `update` |
| `fuseScore` | `true` | BoT-SORT: multiply the IoU by the detection's score |
| `withReid` | `false` | BoT-SORT: also match by a color descriptor of each box, from the frames given to `update` |
| `proximityIou`, `appearanceDist` | `0.5`, `0.25` | BoT-SORT with `withReid`: minimum IoU and maximum appearance distance for appearance to count (`0..=1`) |
| `appearanceMomentum` | `0.9` | BoT-SORT with `withReid`: share of a track's average appearance that a new one leaves (`0..=1`) |
| `duplicateIou` | `0.85` | BoT-SORT: an active and a lost track that overlap by more are one object (`0..=1`) |
| `deltaT` | `3` | OC-SORT: frames over which the direction of motion is measured (`1..=1000`) |
| `inertia` | `0.2` | OC-SORT: weight of the direction in the matching cost (`0..=1`) |
| `useLowScores` | `false` | OC-SORT: also match the tracks that are left to boxes between `lowThresh` and `highThresh` |

The options from `gmc` on are an error with an algorithm that does not have them.

Methods on `FoloTracker`:
- `tracker.update(boxes, image?, width?, height?) → FoloTrackedBox[]`: advances the tracker by one frame and returns all active confirmed tracks sorted by ascending `track_id`. Accepts `FoloBox[]` directly (from `det.detect(...).boxes`, with lower `conf` such as `lowThresh` so stage-2 occlusion recovery sees low-score detections) or `{ class, name?, score, x1, y1, x2, y2 }[]`. Each returned `FoloTrackedBox` extends `FoloBox` (`class`, `name`, `score`, `x1`, `y1`, `x2`, `y2`) with `track_id` (starts at `1`), `age`, `hits`, and `state` (`"tracked"`). The boxes of `FoloSegmenter`, `FoloPoseEstimator` and `FoloObbDetector` can be passed as they are; tracked boxes are upright and do not carry masks, keypoints or angles. `image` is the frame in the forms that `detect` takes. Pass it when `info().usesFrames` is `true` (`gmc` or `withReid`); a frame without one is tracked by its boxes alone, and trackers that do not use frames ignore it. If `update` throws, the tracker has not changed.
- `tracker.skipFrames(frames)`: says that `frames` camera frames passed without an `update`, for example because the camera is faster than the model. The next `update` then moves and ages every track by them too, so objects that moved on can keep their `track_id`, and `trackBuffer` counts camera frames. Calls add up, and `skipFrames(0)` changes nothing. Throws if `frames` is not a whole number from 0 to 4294967295. [VISION.md](VISION.md#multi-object-tracking) explains what a pause does to a track.
- `tracker.reset()`: clears active, tentative, and lost tracks and resets `frameId` to `0` and the next `track_id` to `1` (retaining the configured options and `classes` table).
- `tracker.config() → FoloTrackConfig`: returns the resolved validated tracker configuration, with `kind` and the settings that this algorithm has.
- `tracker.info() → FoloTrackerInfo`: returns `{ frameId, activeTracks, lostTracks, usesFrames, config }`. `frameId` counts the updates and the frames of `skipFrames`, those from the next `update` on.

### `FoloWorld` (interactive world models)

Runs action-conditioned flow-matching world models (`folo-world-*`, `folo.task = "world"`) directly in the browser on
WebGPU (with optional `f16` weights and `ForwardPlans::run_many` command-list replay) or WASM SIMD128 CPU — supporting
pixel-space `FlowWorldModel`, paired `WorldVae` + `LatentFlowWorldModel` (`folo.task = "world-vae"`), opt-in recurrent
`SpatialMemoryCell` (`memory_channels > 0`), and rectangular `width × height` frames.

```js
import init, { FoloWorld } from "/folo-wasm/folo_wasm.js";

await init();
const bytes = new Uint8Array(await (await fetch("./world-arena-f16.folo")).arrayBuffer());
const world = await FoloWorld.load(bytes, { backend: "auto", precision: "auto", solver: "midpoint", denoiseSteps: 2, seed: 42 });

// Or load a latent-space world model paired with a WorldVae (.folo with folo.task = "world-vae"):
// const vaeBytes = new Uint8Array(await (await fetch("./world-vae-d8c8-f16.folo")).arrayBuffer());
// const latentWorld = await FoloWorld.loadWithVae(modelBytes, vaeBytes, { backend: "auto", solver: "euler", denoiseSteps: 1 });
// (Equivalently: FoloWorld.load(modelBytes, { vaeBytes, backend: "auto" }))

world.backend();                                       // "webgpu" | "cpu"
world.info();                                          // arch, width, height, latentSpace, memoryChannels, contextFrames, actionSpace, params, ...

// Seed from a built-in pure-Rust environment ("arena" | "breakout" | "drive" | "pong" | "snake" | "shooter" | "pacman" | "fps3d" | "flight3d" | "racer3d") — also enables Real vs Model shadow stepping:
const initRgba = world.resetEnv("arena", 42);          // Uint8Array (width * height * 4)
// Or seed from custom canvas RGBA pixels (single frame or oldest-to-newest array):
// world.resetRgba(imageData.data, imageData.width, imageData.height, 42);

// O(1) counterfactual branching (preserving context, action history, and recurrent SpatialMemoryCell state) + async step:
const forkId = world.fork();
const out = await world.step(1, { solver: "euler", denoiseSteps: 3, cfgScale: 1.0 });
// Draw directly onto a 2D canvas:
ctx.putImageData(new ImageData(new Uint8ClampedArray(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength), out.width, out.height), 0, 0);
// Optional Real vs Model shadow frame when seeded with resetEnv:
if (out.realRgba) { /* draw out.realRgba side by side */ }

world.restore(forkId);                                 // branch again from the exact same state, memory & RNG counter
const alt = await world.step(2);
world.dropSnapshot(forkId);

// GPU/CPU Model Predictive Control planning (`exhaustive` | `beam` | `cem` | `mppi`):
const plan = await world.plan({ strategy: "beam", horizon: 4, beamWidth: 4, discount: 0.99 });
const { plan: nextPlan, step: plannedStep } = await world.planAndStep({ strategy: "cem", horizon: 4, branches: 16 });
world.resetPlanner();
world.free();
```

#### `FoloWorld.load(bytes, options?)` & `FoloWorld.loadWithVae(modelBytes, vaeBytes, options?) → Promise<FoloWorld>`
`bytes` (`modelBytes`) is a `Uint8Array` or `ArrayBuffer` containing a `folo.task = "world"` `.folo` weights or
checkpoint file (EMA weights are loaded automatically when present; non-world detection `.folo` files reject cleanly).
For latent-space models (`latent_space = true`), pass the companion `folo.task = "world-vae"` `.folo` bytes either via
`FoloWorld.loadWithVae(modelBytes, vaeBytes, options?)` or `FoloWorld.load(modelBytes, { ...options, vaeBytes })` —
`FoloWorld` validates matching `latent_channels`, `spatial_downsample`, and rectangular `width × height` divisibility
up front and runs the full latent ODE integration + VAE decode inside `LatentFlowWorldModel` (`ForwardPlans::run_many`
on WebGPU). Pixel-space models loaded with a VAE or latent models loaded without one reject cleanly with an `Error`.
Options (`WorldLoadOptions`, all optional):

| option | default | meaning |
|---|---|---|
| `backend` | `"auto"` | `"auto"`: probes WebGPU with a 1-step Euler pass + async readback and falls back to the CPU (`info().fallback` records why). `"webgpu"`: WebGPU or a rejected promise. `"cpu"`: always the CPU |
| `precision` | `"auto"` | `"auto"` or `"f32"`: runs in `f32`. `"f16"`: casts weights and rollout tensors to `f16` on WebGPU when `shader-f16` is available (otherwise runs in `f32` and explains why in `info().precisionFallback`) |
| `solver` | file's `default_solver` | default ODE integrator: `"euler"`, `"midpoint"`, `"heun"`, or `"unipc2"` |
| `denoiseSteps` | file's `default_denoise_steps` | default ODE denoising steps per frame (`>= 1`) |
| `seed` | `0` | initial Philox RNG seed (non-negative integer) |
| `vaeBytes` | omitted | (`FoloWorld.load` only) optional `Uint8Array` / `ArrayBuffer` holding companion `folo.task = "world-vae"` weights for latent-space models |

#### Methods on `FoloWorld`
- `world.resetRgba(rgba, width, height, seed?) → void`: resets the context buffer (and clears any recurrent
  `SpatialMemoryCell` hidden state) from a single RGBA `Uint8Array` / `Uint8ClampedArray` (or an oldest-to-newest array
  of frames) of size `width × height × 4`, resizing to the model's rectangular `width × height` if needed, and clears
  any active shadow environment.
- `world.resetEnv(envId, seed?) → Uint8Array`: resets the context buffer (and clears any recurrent memory state) from a
  built-in pure-Rust environment (`"arena"`, `"breakout"`, `"drive"`, `"pong"`, `"snake"`, `"shooter"`, `"pacman"`,
  `"fps3d"`, `"flight3d"`, or `"racer3d"`), retains a shadow environment rendered at the
  model's rectangular `width × height` for zero-server Real vs Model stepping, and returns the initial frame as a tight
  RGBA `Uint8Array` (`width × height × 4`).
- `world.step(action, options?) → Promise<WorldStepJsResult>`: advances one rollout step with a discrete index
  (`number`) or continuous vector (`number[]` or `Float32Array`) and optional per-step overrides
  (`WorldStepOptions`: `{ solver?, denoiseSteps?, cfgScale? }`). On WebGPU, frame, reward, and done tensors are
  downloaded asynchronously (`download_async` / `download_many_async`, never blocking the page thread). Resolves to
  `{ step, width, height, rgba, reward, done, latencyMs, realRgba, realReward, realDone }`, where `rgba` (and optional
  `realRgba`) is a `Uint8Array` of length `width × height × 4` with alpha `255`.
- `world.plan(options?) → Promise<WorldPlanResult>`: runs Model Predictive Control planning over the loaded world model
  from the current rollout state without mutating the rollout state or shadow environment. Accepts `WorldPlanOptions`
  (`{ strategy?, horizon?, branches?, beamWidth?, iterations?, elites?, temperature?, discount?, terminalPenalty?, survivalWeighting?, warmStart?, actionRepeat?, initStd?, minStd?, momentum?, noiseMode?, seed?, solver?, denoiseSteps?, cfgScale? }`;
  `strategy` defaults to `"beam"` on discrete spaces and `"cem"` on continuous spaces). On CPU it runs
  `folo_world::WorldPlanner` directly; on WebGPU it drives `BatchedRolloutEngine::step_batch_latents` (skipping VAE
  decode during lookahead) with chunked `folo_gpu::download_many_async` readbacks and full-precision `f64`
  survival-weighted accumulation (`folo_world::TrajectoryAccumulator`) so the browser thread never blocks and combined
  work stays within safe browser caps. Resolves to `{ strategy, action, actionIndex, actionName, actionSequence, expectedReturn, survivalProb, branchesEvaluated, imaginedSteps, planningMs }`.
- `world.planAndStep(planOptions?, stepOptions?) → Promise<WorldPlanAndStepJsResult>`: runs `plan(planOptions)` and
  immediately executes `plan.action` via `step(plan.action, stepOptions)`, resolving to `{ plan, step }`.
- `world.resetPlanner() → void`: clears any cached receding-horizon warm-start distribution (also cleared automatically
  by `resetRgba`, `resetEnv`, and `restore`).
- `world.fork() → number`: takes an O(1) snapshot of the device-resident context tensor, action history, recurrent
  `SpatialMemoryCell` hidden state (when `memoryChannels > 0`), step/RNG counters, and shadow environment (bounded to
  64 live handles, evicting the oldest when full).
- `world.restore(handle) → void`: restores a previously forked snapshot without consuming it so multiple counterfactual
  actions can branch from the same handle.
- `world.dropSnapshot(handle) → void`: releases a snapshot handle.
- `world.setSampleConfig(options) → void`: updates the default `solver`, `denoiseSteps`, and/or `cfgScale`.
- `world.info() → WorldInfo`: returns `{ arch, width, height, contextFrames, latentSpace, memoryChannels, defaultSolver, defaultDenoiseSteps, actionSpace, predictReward, predictDone, params, backend, precision, device, adapter, fallback, precisionFallback, simd128, threads, shadowEnv }`.
- `world.backend() → "webgpu" | "cpu"`: returns the active backend.
- `world.free()`: releases wasm and GPU buffers.

### `FoloOmni` (unified Vision + World models)

Runs unified FOLO-Omni Vision + World models (`folo-omni-*`, `folo.task = "omni"`) directly in the browser on WebGPU
(with optional `f16` weights and batched `folo_gpu::download_many_async` readbacks) or WASM SIMD128 CPU — combining
single-frame object detection, autoregressive world rollouts with zero-re-encode `FuturePyramid` anticipated detections,
streaming temporal detection (`PredictiveFusionGate`), built-in Real vs Model shadow environments, bounded O(1)
counterfactual branching, and Object-Aware Model Predictive Control (`OmniPlanner`). Supports both pixel-space
`FoloOmniModel` and paired `WorldVae` + `LatentOmniModel` (`options.vaeBytes`) checkpoints.

```js
import init, { FoloOmni } from "/folo-wasm/folo_wasm.js";

await init();
const bytes = new Uint8Array(await (await fetch("./omni-arena-f16.folo")).arrayBuffer());
const omni = await FoloOmni.load(bytes, {
  backend: "auto",
  precision: "auto",
  solver: "euler",
  denoiseSteps: 2,
  seed: 42,
  maxSnapshots: 64,
});

// Or load a latent-space omni model paired with a WorldVae (.folo with folo.task = "world-vae"):
// const vaeBytes = new Uint8Array(await (await fetch("./world-vae-d4c4-f16.folo")).arrayBuffer());
// const latentOmni = await FoloOmni.load(modelBytes, { vaeBytes, backend: "auto" });

omni.backend();                                        // "webgpu" | "cpu"
const info = omni.info();                              // arch, scale, classNames, supportsPlanning, ...

// 1. Single-frame object detection (ImageData, { data, width, height }, or raw RGBA + width, height):
const det = await omni.detect(imageData, undefined, undefined, {
  conf: 0.25,
  iou: 0.7,
  maxDet: 300,
  fitMode: "letterbox", // "stretch" (default) | "letterbox" (aspect-preserving for webcams/video)
});

// 2. Seed rollout & temporal engines from a built-in environment ("arena" | "breakout" | "drive" | "pong" | "snake" | "shooter" | "pacman" | "fps3d" | "flight3d" | "racer3d") or RGBA pixels:
const initOut = omni.resetEnv("arena", 42);            // { width, height, rgba, detections, anticipatedDetections, ... }
// Or: const initImg = omni.resetRgba(imageData, undefined, undefined, 42);

// 3. O(1) counterfactual branching + autoregressive rollout step (RGBA + shadow RGBA + anticipated boxes + reward/done):
const snapId = omni.fork();
const stepOut = await omni.step(1, { solver: "euler", denoiseSteps: 1, conf: 0.25, decodeAnticipated: true });
ctx.putImageData(
  new ImageData(new Uint8ClampedArray(stepOut.rgba.buffer, stepOut.rgba.byteOffset, stepOut.rgba.byteLength), stepOut.width, stepOut.height),
  0,
  0,
);
omni.restore(snapId);
omni.dropSnapshot(snapId);

// 4. Streaming temporal detection with optional previous action, fitMode, and PredictiveFusionGate toggle:
const tempOut = await omni.detectNext(imageData, undefined, undefined, 1, {
  conf: 0.25,
  usePredictiveFusion: true,
  fitMode: "letterbox",
});

// 4b. Action-free passive multi-step anticipation (1..=64 steps) without mutating live temporal or rollout state:
const forecast = await omni.anticipatePassive(3, { conf: 0.25 }); // { width, height, steps, timingMs }

// 5. Optional v1/v2 OmniActorCritic policy (`folo.task = "omni-rl"`) + Policy-Guided Object-Aware MPC
//    (requires `{ backend: "cpu" }` on wasm32; inspect `omni.info().supportsPlanning`):
if (info.supportsPlanning) {
  const policyInfo = omni.loadPolicyFromBytes(policyBytes); // v1 LegacyPool or v2, including ObjectRelations
  if (omni.hasPolicy()) {
    const greedyAction = omni.selectPolicyAction(true);     // direct policy inference (WorldActionValue)
    void greedyAction;
  }
  const { plan, step } = await omni.planAndStep({
    strategy: "beam",
    horizon: 3,
    beamWidth: 2,
    valueWeight: 1.0,
    policyPriorFraction: 0.25,
    policyPriorWeight: 0.15,
    fastFuturePrior: true,
    fastFutureRlFeatures: true,
    objectives: [
      { kind: "neural_reward", weight: 1.0 },
      { kind: "approach", actorClass: "player", targetClass: "goal", weight: 1.5 },
      { kind: "avoid", actorClass: "player", hazardClass: "hazard", minDistNorm: 0.2, penalty: 2.0 },
    ],
  });
  omni.clearPolicy();
  omni.resetPlanner();
  void policyInfo;
}

omni.free();                                           // releases wasm memory and WebGPU buffers
```

#### `FoloOmni.load(bytes, options?) → Promise<FoloOmni>`
`bytes` is a `Uint8Array` or `ArrayBuffer` holding a `folo.task = "omni"` `.folo` weights, checkpoint, or F16 export
file (EMA weights are loaded automatically when present; non-omni `.folo` files and checkpoints with overflowing or
oversized frame/context buffer dimensions reject cleanly before constructing CPU or GPU engines). For latent-space
models (`latentSpace: true`), pass companion `folo.task = "world-vae"` bytes in `options.vaeBytes`; pixel-space models
with unexpected `vaeBytes` or latent models without `vaeBytes` reject with an `Error`.

Options (`FoloOmniLoadOptions`, all optional; unknown fields are ignored):

| option | default | meaning |
|---|---|---|
| `backend` | `"auto"` | `"auto"`: probes WebGPU with a 1-step Euler rollout + async readback (preserving compiled `ForwardPlans`) and falls back to the CPU (`info().fallback` records why). `"webgpu"`: WebGPU or a rejected promise. `"cpu"`: always the CPU (required on `wasm32` if `planAndStep` will be called) |
| `precision` | `"auto"` | `"auto"` or `"f32"`: runs in `f32`. `"f16"`: casts weights and tensors to `f16` on WebGPU when `shader-f16` is available (otherwise runs in `f32` and explains why in `info().precisionFallback`) |
| `solver` | file's `default_solver` | default ODE integrator: `"euler"`, `"midpoint"`, `"heun"`, or `"unipc2"` |
| `denoiseSteps` | file's `default_denoise_steps` | default ODE denoising steps per transition (`>= 1`) |
| `seed` | `0` | initial Philox RNG seed (non-negative integer) |
| `vaeBytes` | omitted | optional `Uint8Array` / `ArrayBuffer` holding companion `folo.task = "world-vae"` weights for latent-space (`latentSpace: true`) omni models |
| `maxSnapshots` | `64` | maximum live counterfactual snapshots retained before evicting the oldest handle (`1..=1024`) |

#### Methods on `FoloOmni`
- `omni.detect(image, width?, height?, options?) → Promise<FoloOmniDetectResult>`: runs single-frame object detection on
  an `ImageData`, `{ data, width, height }`, or raw RGBA bytes with `width` and `height` (accepting `FoloDetectOptions`:
  `conf`, `iou`, `maxDet`, `perClassConf`, `confInclusive`, `classes`, `agnosticNms`, `fitMode`). Set `fitMode: "letterbox"` for aspect-preserving
  letterboxing of arbitrary webcam/video aspect ratios (default `"stretch"` preserves legacy linear scaling). On WebGPU,
  decodes on device and awaits one batched `folo_gpu::download_many_async` readback without blocking the page thread.
  Resolves to `{ width, height, boxes, timingMs, backend, device }` with finite `boxes` unmapped back to caller image
  coordinates.
- `omni.resetEnv(envName, seed?) → FoloOmniResetResult`: synchronously resets both the rollout engine and the streaming
  temporal engine from a built-in pure-Rust environment (`"arena"`, `"breakout"`, `"drive"`, `"pong"`, `"snake"`,
  `"shooter"`, `"pacman"`, `"fps3d"`, `"flight3d"`, or `"racer3d"`), retaining a shadow
  environment for Real vs Model split-screen. Returns
  `{ width, height, rgba, detections, anticipatedDetections, reward, doneProb, shadowEnv, timingMs }`.
  **Note on `wasm32` WebGPU:** because synchronous JS methods cannot block on GPU→CPU readbacks in the browser,
  `resetEnv` and `resetRgba` on `wasm32` WebGPU initialize the GPU rollout context and temporal prior state on device
  and return empty `detections` / `anticipatedDetections` arrays and `null` `reward` / `doneProb`. Call the async
  `detect(...)`, `detectNext(...)`, or `step(...)` methods for WebGPU detection and reward/done readbacks.
- `omni.resetRgba(image, width?, height?, seed?) → FoloOmniResetResult`: synchronously resets both rollout and temporal
  engines from an `ImageData`, `{ data, width, height }`, or raw RGBA bytes with `width` and `height`, resizing to the
  model's `width × height` if needed, and clears any active shadow environment. Returned `detections` and
  `anticipatedDetections` are in the `[0..width, 0..height]` coordinate space of the returned `rgba` frame (consistent
  with `resetEnv`; empty on `wasm32` WebGPU synchronous reset as noted above).
- `omni.step(action, options?) → Promise<FoloOmniStepResult>`: advances the autoregressive world model by one step with
  a discrete index (`number`) or continuous vector (`number[]` or `Float32Array`) and optional `FoloOmniStepOptions`
  (`{ solver?, denoiseSteps?, cfgScale?, conf?, iou?, maxDet?, decodeAnticipated? }`). On WebGPU, downloads the
  predicted frame, optional reward/done scalars, and optional `FuturePyramid` head together in one
  `folo_gpu::download_many_async` roundtrip. Resolves to
  `{ step, width, height, rgba, shadowRgba, shadowReward, shadowDone, anticipatedDetections, reward, doneProb, done, stepMs }`.
- `omni.detectNext(image, width?, height?, prevAction?, options?) → Promise<FoloOmniTemporalResult>`: processes the next
  observed RGBA frame in the streaming temporal detector after `resetEnv` or `resetRgba`, with an optional `prevAction`
  (`number | number[] | Float32Array | null`) and `FoloOmniTemporalOptions`
  (`{ conf?, iou?, maxDet?, usePredictiveFusion?, solver?, denoiseSteps?, fitMode? }`; per-frame `solver`/`denoiseSteps`
  overrides never persist to subsequent frames, and `fitMode: "letterbox"` unmaps both `detections` and
  `anticipatedDetections` back into caller `(width, height)` coordinates). On WebGPU, executes the encoder, neck,
  `PredictiveFusionGate`, and world prior on device and downloads all outputs in one `folo_gpu::download_many_async`
  call. Resolves to
  `{ frameIndex, width, height, detections, anticipatedDetections, reward, doneProb, usedPrior, timingMs }`.
- `omni.anticipatePassive(horizon, options?) → Promise<FoloOmniAnticipateResult>`: runs action-free passive multi-step
  anticipation for `horizon` (`1..=64`, total ODE velocity evaluations capped at `256` across
  `horizon × denoiseSteps × solverEvals`) future steps from a cloned snapshot of the live temporal state using null action
  tokens, without mutating live temporal/rollout state or blocking concurrent live calls (even on error). Accepts
  `FoloOmniAnticipateOptions` (`{ conf?, iou?, maxDet?, solver?, denoiseSteps? }`). Detections are automatically unmapped
  using the last committed `detectNext` frame's `(width, height)` and `fitMode` (including `fitMode: "letterbox"`
  de-padding), or returned in `[modelWidth, modelHeight]` directly after `resetEnv` / `resetRgba`. On WebGPU, batches all
  `horizon` steps into one non-blocking `folo_gpu::download_many_async` readback. Resolves to
  `{ width, height, steps: [{ horizon, detections, reward, doneProb }, ...], timingMs }` with finite-validated outputs.
- `omni.planAndStep(options?) → Promise<FoloOmniPlanAndStepResult>`: runs Object-Aware MPC planning (`OmniPlanner`, also
  callable as `OmniRuntime::plan` / `OmniRuntime::plan_and_step` in Rust) from the current rollout state and immediately
  executes the selected action via `step`. Accepts `FoloOmniPlanOptions` (extending `WorldPlanOptions` with `objectives`,
  `conf`, `iou`, `maxDet`, `valueWeight`, `policyPriorFraction`, `policyPriorWeight`, `fastFuturePrior`, and
  `fastFutureRlFeatures`). Each objective in `objectives` (`FoloOmniPlanObjective`, accepting camelCase or snake_case
  field spellings) is one of:
  - `{ kind: "neural_reward" | "neuralReward", weight? }`
  - `{ kind: "approach", actorClass, targetClass, weight? }` (or `actor_class`, `target_class`)
  - `{ kind: "avoid", actorClass, hazardClass, minDistNorm, penalty }` (or `actor_class`, `hazard_class`, `min_dist_norm`)
  - `{ kind: "align_axis" | "alignAxis", actorClass, targetClass, axis: "x" | "y", weight? }` (or `actor_class`, `target_class`)
  - `{ kind: "keep_visible" | "keepVisible", className, bonus }` (or `class_name`)
  Resolves to `{ plan: WorldPlanResult, step: FoloOmniStepResult }`.
  **Backend note:** both CPU and native GPU support `plan` / `planAndStep`. On `wasm32`, `OmniPlanner` currently
  requires `{ backend: "cpu" }` because browser WebGPU does not allow synchronous batched head readback inside the
  planner loop — inspect `omni.info().supportsPlanning` at runtime (`true` on CPU and native GPU, `false` on `wasm32`
  WebGPU) and load with `{ backend: "cpu" }` when in-browser planning is needed.
- `omni.loadPolicyFromBytes(bytes) → FoloOmniPolicyInfo`: loads a v1 (`LegacyPool + V-critic`) or v2
  (including `GeoSpatial` and `ObjectRelations`) `folo.task = "omni-rl"` policy from a `Uint8Array` or `ArrayBuffer`, validates
  feature dimension and action space compatibility without clobbering any previously loaded policy on error, attaches
  the policy to this runtime and any cached planner, and returns
  `{ family, spec, featureMode, featureDim, hiddenDim, numLayers, numCritics, simnormGroups, useQCritic, twohotBins, actionSpace }`.
  `featureMode` is `legacy_pool`, `geo_spatial` or `object_relations`.
- `omni.clearPolicy() → void`: detaches any currently loaded `omni-rl` policy from this runtime and cached planner.
- `omni.hasPolicy() → boolean`: returns `true` when an `omni-rl` policy is currently attached.
- `omni.selectPolicyAction(deterministic?, seed?) → WorldActionValue`: selects an action directly from the attached
  `omni-rl` policy using the current rollout state (`deterministic` defaults to `true`; pass `false` to sample
  stochastically with optional `seed`, defaulting to the load-time seed). Returns a discrete index (`number`) or
  continuous vector (`number[]`) passable directly to `omni.step(...)`. On `wasm32`, requires `{ backend: "cpu" }`.
- `omni.resetPlanner() → void`: clears any cached MPC warm-start distribution (also cleared automatically by `resetEnv`,
  `resetRgba`, and `restore`).
- `omni.fork() → number`: takes an O(1) snapshot of the rollout state (and active shadow environment), returning a
  handle bounded by `maxSnapshots` (evicting the oldest handle when full).
- `omni.restore(id) → void`: restores a previously forked snapshot without consuming it.
- `omni.dropSnapshot(id) → void`: releases a snapshot handle.
- `omni.setSampleConfig(options) → void`: updates the default `solver`, `denoiseSteps`, and/or `cfgScale`.
- `omni.info() → FoloOmniInfo`: returns `{ backend, device, adapter, fallback, precision, precisionFallback, arch, scale, width, height, numClasses, classNames, contextLen, memoryChannels, hasRewardDone, hasIouHead, hasO2o, latentSpace, objectPrior, predictiveFusion, actionSpace, params, simd128, threads, defaultSolver, defaultDenoiseSteps, shadowEnv, supportsPlanning }`.
- `omni.backend() → "webgpu" | "cpu"`: returns the active backend.
- `omni.free()`: releases wasm memory and WebGPU buffers (also implements `Symbol.dispose` via `wasm-bindgen`).

### When a call crashes
A call that returns a promise rejects with an `Error` when it fails. This includes a crash of the module while it works
on the call, most often because it ran out of memory: the message then starts with `FOLO crashed in this call`. Every
other open call still ends, with a result or an error. Start FOLO again after such an error: reload the page, or load
the module in a new worker. A crashed call keeps its memory, and later calls may fail because of it.

Use `await` inside `try`, not only `.catch()`: if the module crashes while a call still reads its arguments, the call
throws the browser's own `RuntimeError` at once and returns no promise. Calls that never return a promise, such as
`tracker.update()`, throw the same error when they crash.

A call can still stay open without an end in two cases. With WebGPU, the module can crash in a callback that the browser
makes itself, when results come back from the GPU; other calls are not affected. And if memory is used up completely,
there may not be enough left to make the error. Use a time limit if your page has to notice these cases.

### Functions
- `hasWebGpu()`: whether `navigator.gpu` exists. A `true` does not guarantee a usable device; `auto` checks that.
- `version()`: the crate version.

`folo_wasm.d.ts` types all of the above (`FoloBackend`, `FoloFrameFitMode`, `FoloInferencePreset`, `FoloInferenceTask`,
`FoloLoadOptions`, `FoloDetectOptions`, `FoloTileDetectOptions`, `FoloTtaDetectOptions`, `FoloTileMergeMetric`,
`FoloBoxFusion`, `FoloScoreRule`, `FoloNmsKind`, `FoloEffectiveInference`, `FoloProfileOptions`,
`FoloPresetProfileEntry`, `FoloInferenceProfileReport`, `FoloDetectResult`, `FoloBox`, `FoloDetectorInfo`, `FoloImage`,
`FoloModelTask`, `FoloTaskLoadOptions`, `FoloTaskInfo`, `FoloSegmenter`, `FoloSegmentOptions`, `FoloSegmentResult`,
`FoloSegmentBox`, `FoloMaskRle`, `FoloSegmenterInfo`, `FoloPoseEstimator`, `FoloPoseOptions`, `FoloPoseResult`,
`FoloPoseBox`, `FoloKeypoint`, `FoloPoseEstimatorInfo`, `FoloObbDetector`, `FoloObbOptions`, `FoloObbResult`,
`FoloObbBox`, `FoloObbDetectorInfo`, `FoloClassifier`, `FoloClassifyOptions`, `FoloClassifyResult`, `FoloClassScore`,
`FoloClassifierInfo`, `FoloSemSeg`, `FoloSemSegOptions`, `FoloPaintOptions`, `FoloSemSegResult`, `FoloClassMask`,
`FoloClassShare`, `FoloSemSegInfo`, `FoloDepth`, `FoloDepthOptions`, `FoloDepthPaintOptions`, `FoloDepthResult`,
`FoloDepthMap`, `FoloDepthInfo`,
`FoloTracker`, `FoloTrackerKind`, `FoloGmcMethod`, `FoloTrackOptions`, `FoloTrackConfig`, `FoloTrackInputBox`,
`FoloTrackState`, `FoloTrackedBox`, `FoloTrackerInfo`, `FoloWorld`, `WorldOdeSolver`, `WorldPrecisionChoice`,
`WorldPrecision`, `WorldActionSpace`, `WorldLoadOptions`, `WorldStepOptions`, `WorldInfo`, `WorldStepJsResult`,
`WorldPlanStrategy`, `WorldNoiseMode`, `WorldActionValue`, `WorldPlanOptions`, `WorldPlanResult`,
`WorldPlanAndStepJsResult`, `FoloOmni`, `FoloOmniLoadOptions`, `FoloOmniInfo`, `FoloOmniDetectResult`,
`FoloOmniResetResult`, `FoloOmniStepOptions`, `FoloOmniStepResult`, `FoloOmniTemporalOptions`,
`FoloOmniTemporalResult`, `FoloOmniAnticipateOptions`, `FoloOmniAnticipatedStep`, `FoloOmniAnticipateResult`,
`FoloOmniPlanObjective`, `FoloOmniPlanOptions`, `FoloOmniPlanAndStepResult`, `FoloOmniRlFeatureMode`,
`FoloOmniPolicyInfo`).
wasm-bindgen's class declaration uses `Symbol.dispose`, so a strict type check of
it needs the `esnext.disposable` lib (or `skipLibCheck`, as Studio has). `crates/folo-wasm/demo/api-check.ts`
exercises the documented calls; CI runs `tsc -p crates/folo-wasm/demo/tsconfig.json` on it.

### Swapping it in for `/api/predict`
The result is a superset of the server's response, so code that renders `/api/predict` renders it unchanged. Load
the model's bytes once (from the page's own storage, an upload, or a URL the app serves), keep the `FoloDetector`
and reuse it per image: loading parses and fuses the model and, on WebGPU, compiles pipelines.

## How it works
- **Same engine.** folo-core, folo-nn, folo-vision, folo-world, folo-omni, and folo-gpu compile for `wasm32-unknown-unknown` from
  the same source. Some inner loops, such as those of NMS and box decoding, also have an AVX2 version for x86.
  `folo-wasm` drives `folo_vision::Predictor`'s steps (`prepare` → `forward_detector` → decode →
  `finish`) for both `folo-*` (v1) and `folo2-*` (v2-Iso, including `o2o` and `iou_head` score fusion), SAHI tiling (`folo_vision::tile`), TTA (`folo_vision::tta`), multi-object tracking (`folo_vision::track::MultiObjectTracker`), `folo_world::RolloutEngine` / `WorldPlanner`, and `folo_omni::OmniRolloutEngine` / `TemporalDetectEngine` / `OmniPlanner`; `crates/folo-wasm/src/detector/`, `crates/folo-wasm/src/tasks/`, `crates/folo-wasm/src/tracker/`, `crates/folo-wasm/src/world/`, and `crates/folo-wasm/src/omni/` have
  no wasm-bindgen types and are tested natively (`cargo test -p folo-wasm`: boxes exactly equal to those of `Predictor`, in the same order, on the
  CPU for single-pass, tiled, and TTA across both `folo` and `folo2`, the GPU paths against the CPU/native GPU `Predictor`, partly within a tolerance, `Tracker` against `MultiObjectTracker`, and `WorldRuntime` / `OmniRuntime` CPU and WebGPU parity).
  These tests compile both sides for the same machine, so they do not show the rounding of `wasm32-unknown-unknown`.
  `tests/native_boxes.mjs` does: it runs a detector on the CPU of the built module and compares the boxes with recorded ones of the native build.
- **Segmentation, pose, oriented boxes, classification and depth.** `tasks/` runs the task model's forward pass, brings its
  outputs to the CPU in one awaited `download_many_async` on WebGPU, and hands them to folo-vision's own decoding:
  `segment::postprocess`, `pose::postprocess`, `ObbOutput::detections` with `obb_nms`, `semseg::class_masks`,
  `depth::depth_maps`, or the softmax of a classifier.
  Given the same input, the results on the CPU therefore equal the native ones up to float rounding. Where a value lies
  right at a cutoff or two values are nearly equal, rounding can change the outcome, such as the class of a mask pixel.
- **WebGPU.** The browser creates adapters and devices asynchronously and never lets the page's thread block, so
  folo-gpu has async entry points used on every target: `GpuContext::new_async` / `shared_async`,
  `folo_gpu::init_async()`, `folo_gpu::download_async(ctx, tensor)`, and `folo_gpu::download_many_async(ctx, tensors)` (readbacks that resolve when WebGPU has
  mapped the staging buffers). `download_many_async` batches candidate-overflow rows or, on the dense fallback,
  the decoded FOLO v2 head and its `iou_raw` tensor into one awaited round trip. The blocking ones (`GpuContext::new`, `sync`'s wait, `Tensor::to_vec` of a GPU
  tensor) return a "use the async variant" error in the browser instead of hanging. To avoid downloading the full
  `~2.8 MiB` decoded head on every frame, `Detector::detect` runs device-side candidate extraction
  (`folo_gpu::detect_candidates_with_stats` when SEBF, DFL-Loop, or DFL-Rank needs inline DFL moments/entropy, or
  `Tensor::detect_candidates_with_iou` otherwise, including quality fusion for `iou_head` models and a cached `[3, A]`
  device anchors tensor per canvas shape) and awaits a compact
  async readback (`download_candidate_records_batch`: count plus up to
  `CANDIDATE_READBACK` = 1,024 inline records, issuing a second readback only on overflow and falling back to dense
  `decoded_on_device()` + `folo_gpu::detect::dfl_stats` when candidate extraction is unavailable), followed by optional
  single-pass RGB edge refinement (`folo_vision::edges::refine_image_boxes` on WebGPU or `refine_planar_f32_boxes` on
  the CPU). Quality heads use the same [reference score cases](MODEL.md#95-candidate-first-evaluation)
  as native prediction, including thresholds calibrated with inclusive validation scores. Shader compile errors are
  reported through the device's error sink at the next readback (natively they still come from an error scope at
  pipeline creation). The kernels are the native WGSL unchanged; Chrome's compiler (Tint) is stricter than Naga in
  places (it rejects `-3.4028235e38` as out of `f32` range, so `softmax` spells `-f32::MAX` by its bits, and rejects
  const-evaluated `bitcast<f32>(0x7fc00000u)` as non-representable `NaN`, so `f32`/`u32` detection and DFL-stats
  shaders store raw `0x7fc00000u` sentinels directly while `f16` `fdr_summary` materializes quiet `NaN` via the runtime
  `qnan_f()` helper in `detect_common.wgsl`).
- **CPU.** rayon runs on the calling thread on wasm (no threads without the `atomics` target feature), so the
  parallel paths need no separate code. `.cargo/config.toml` (and the build script, and CI) enable `+simd128` for
  wasm32, which every current browser supports:
  - `folo-wasm/src/simd/` provides explicit Wasm SIMD128 RGBA→RGB stripping (`rgba_to_rgb`, used before WebGPU
    uploads), 4-pixel-per-op RGBA horizontal mirroring (`flip_rgba_h`), and direct RGBA→planar-`f32` letterboxing
    (`letterbox_rgba_planar_f32_with_scratch`, zero intermediate RGB allocation, reusable `RgbaScratch` buffers,
    bit-exact with `folo_data::Letterbox::apply_planar_f32`), paired with candidate-first / sparse CPU decode.
    `FoloOmni` and `FoloWorld` frames take the same resize straight from RGBA to the model's RGB size
    (`fit_rgba_to_rgb`), so a camera frame is never copied at full resolution as RGB. A frame that is an exact
    multiple of the resized size (1280 × 720 or 1920 × 1080 at 640) needs only the box filter, because every
    bilinear tap then has weight 0.
  - `folo-core` adds explicit Wasm SIMD128 kernels for 4-lane non-FMA elementwise transcendentals and binary ops
    (`cpu/elementwise/wasm_simd.rs`), int8 `i32x4_dot_i16x8` micro-kernels with hoisted weight splats plus
    vectorized non-FMA `silu_q8_wasm4` / `apply_epi_wasm` / `accumulate_part_f32_wasm` epilogues (`cpu/q8/wasm_simd.rs`),
    stride-1 depthwise convs with register-fused bias/SiLU/ReLU (`cpu/conv/depthwise/wasm.rs`),
    and 4-tile Winograd F(2×2, 3×3) (`cpu/conv/winograd_wasm.rs`) and F(4×4, 3×3) (`cpu/conv/winograd4/wasm.rs`)
    input/output transforms — all bit-exact with their scalar paths.
  - LLVM also vectorises the portable GEMM micro-kernel to SIMD128 (which originally took folo-n from 1758 ms scalar to
    491 ms at 640). A hand-written SIMD128 6×16 GEMM kernel (two 6×8 halves to fit 16 vector registers, multiply + add
    since base SIMD128 has no FMA) measured the same as the vectorised portable one (about 20 GFLOP/s on one thread,
    `cargo bench -p folo-core --bench gemm` built for `wasm32-wasip1` and run under Node's WASI), so it was not kept.
- **Timing.** `std::time::Instant` panics on `wasm32-unknown-unknown`; folo-vision and folo-wasm use `web-time`
  there.
- **Memory.** `ModelFile::from_bytes` parses in place (no mmap in the browser); the wasm heap holds the file once
  while loading and the fused F32 model after. `FoloWorld` and `FoloOmni` with `backend: "auto"` check for a WebGPU
  device before parsing, so a browser without one builds the model once, for the CPU. For a pixel-space model that
  also saves the second copy of the file kept for the fallback; a latent model loaded with its VAE still copies both
  files while parsing. `FoloDetector` and `FoloOmni` each keep one idle input buffer between frames.
  On the CPU the engine keeps freed buffers for the next picture of the same shape, at most 64 MiB in the browser
  ([CORE.md](CORE.md#the-buffer-cache)). folo-n at 640 takes 90 MiB of wasm memory with one picture shape and 140 MiB
  after all 39 shapes that the letterbox can give (measured in Node). All models share the cache. `free()` empties it
  once the model's open calls have ended, so the next model can use the memory. Another model that stays loaded then has
  to fill it again once, at its next picture. The wasm memory itself only grows: to give it back to the system, run FOLO
  in a worker and terminate the worker.

## Performance
folo-n at 640 (a 640 × 640 image, `rect` letterbox, conf 0.25, a small shapes model), median of 20 calls after 3
warm-up calls, wall time around `await detect(...)`, headless Chrome 156 on Windows 11 (RTX 4080 SUPER through
Chrome's D3D12 Dawn, i7-14700KF), `crates/folo-wasm/demo/test.mjs`:

| backend | median | min | split of one call | load |
|---|---|---|---|---|
| WebGPU | **14.1 ms** | 10.5 ms | preprocess 2.5, inference (forward, GPU decode, readback) 11.1, NMS 0.2 | 3.0–3.7 s |
| CPU (wasm SIMD128, 1 thread) | **496 ms** | 475 ms | preprocess 6, inference 477, decode + NMS 8 | 60–80 ms |
| CPU, scalar build (no SIMD128) | 1758 ms | 1682 ms | | |

- The GPU was shared with other jobs (33–90% busy) during these runs. Natively under the same load, folo-vision's
  end-to-end predict bench measured 12.7–26 ms median at batch 1 (8.69 ms on an idle GPU, docs/BENCHMARKS.md), so
  the browser is close to native; the remaining gap is per-dispatch cost through the WebGPU JS API and the
  `mapAsync` round trip.
- **Load time on WebGPU is pipeline compilation**: the test pass (at the letterbox size, so with the same kernel
  specialisations as a real call) compiles them through Chrome's shader compiler. The first call at 640 after loading
  took 26 ms. The CPU loads in tens of milliseconds.
- The CPU backend is single-threaded (see Limitations): about 13 GFLOP/s effective on folo-n's 6.5 GFLOPs.

## Demo and browser test
`crates/folo-wasm/demo/index.html` is a standalone page (vanilla JS): pick a `.folo` model and an image, choose the
backend and inference preset (or run Auto-profile to measure `fast` / `balanced` / `accurate`), detect, draw the boxes,
and benchmark 20 runs. Serve the repository root (any static server; `.wasm` should
be `application/wasm`) after building, and open `/crates/folo-wasm/demo/`.

`crates/folo-wasm/demo/test.mjs` is the automated check: it serves the repository, opens the demo in headless
Chrome through Playwright (`playwright-core` from `apps/studio/node_modules`, so run `npm ci` in `apps/studio/` first), runs the model
on each backend, prints the latency and compares the boxes with the native predictor's:

```sh
sh scripts/build-wasm.sh
folo predict --model shapes-n.folo img.jpg --imgsz 640 --device cpu --json > native.json
node crates/folo-wasm/demo/test.mjs --model shapes-n.folo --image img.jpg --imgsz 640 --expect native.json
```

Options: `--backends webgpu,cpu,auto`, `--preset fast|balanced|accurate`, `--iou <n>`, `--runs 20`, `--conf 0.25`, `--imgsz <n>`, `--chrome <path>`,
`--chrome-args="<flags>"` (e.g. `--disable-gpu` to exercise `auto`'s CPU fallback), `--headed`, `--screenshots <dir>`.
Chrome runs with `--enable-unsafe-webgpu`, which headless Chrome needs for WebGPU. The script exits non-zero when a
backend fails, runs on another backend than requested, disagrees with the native boxes (same class, IoU ≥ 0.98,
score within 0.01), or does not reject bad inputs (detached buffers, wrong or overflowing sizes, bad options) with an
`Error`.

## Limitations and follow-ups
- **One CPU thread.** Threads need `wasm-bindgen-rayon`, a nightly toolchain with `-Z build-std` and
  `+atomics,+bulk-memory`, and a cross-origin isolated page (COOP / COEP headers). FOLO stays on stable Rust, so the
  CPU backend is single-threaded; WebGPU is the fast path.
- **f16 on WebGPU is opt-in** (`precision: "f16"`) and needs the adapter's `shader-f16` (Chrome exposes it on most
  desktop GPUs; WebGPU on D3D12 through Dawn may not). It is not benchmarked in the browser yet; natively it is a
  modest gain at large batches (docs/BENCHMARKS.md) and none at batch 1, which is what the page runs.
- **Firefox before version 164 is slow on WebGPU.** Firefox 162, the 163 beta and ESR 153 check only every 100 ms
  whether the GPU is done, unless the page sends it more work in the meantime. This can limit a page that waits for
  each result before it sends the next image to about 10 results per second, however fast the GPU is. Firefox 164
  (planned for January 2027) [fixes this](https://bugzilla.mozilla.org/show_bug.cgi?id=1870699). With an older version,
  use Chrome for live video. We measured this on Linux with a software GPU and a tiny job, not with a FOLO model.
  Windows and macOS use the same code, but we did not test them.
- No video / webcam streaming helper yet (call `detect` per frame); no batching (`predictBatch`) in the JS API.
- Segmentation, pose, oriented boxes, classification and depth have no presets, tiling, test-time augmentation or
  candidate-first decode, and load as f32 when asked for int8. On WebGPU they read back every output of the network,
  which for `FoloClassifier` is one row of logits; its `predict` has no option but `topK`. `FoloSemSeg` reads back the
  logits of every class and picks the class of each pixel on the CPU, on the calling thread. `FoloDepth` reads back one
  depth per 4×4 pixels of the network's input and interpolates them there.
- Training is not exposed (folo-vision's trainer compiles for wasm but needs threads and files).
