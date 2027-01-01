# folo-wasm

folo-wasm runs FOLO detectors, instance and semantic segmentation, pose estimation, oriented boxes, image classification,
monocular depth, multi-object tracking (ByteTrack, BoT-SORT, OC-SORT), interactive world models, and unified FOLO-Omni
Vision + World models in the browser: wasm-bindgen bindings over folo-vision's predictor, task models and `MultiObjectTracker`,
folo-world's `RolloutEngine`, and folo-omni's `OmniRolloutEngine` / `TemporalDetectEngine` / `OmniPlanner`, on WebGPU
(folo-gpu) or on the wasm CPU backend (folo-core, SIMD128). It loads a `.folo` file from bytes (detection results have
the shape of `POST /api/predict` in [API.md](../../docs/API.md); world and omni rollouts return tight RGBA
`Uint8Array` frames ready for HTML5 `<canvas>` `ImageData`). It depends on folo-api, folo-core, folo-data, folo-gpu,
folo-nn, folo-omni, folo-vision, and folo-world; no crate depends on it (`publish = false`). It builds as a `cdylib`
for the browser and as an `rlib`, so the workspace's native tests can use it. FOLO Studio loads the built module from
`folo-wasm/folo_wasm.js` under its base URL (`apps/studio/src/lib/inference/browser.ts`).
[WASM.md](../../docs/WASM.md) documents the JS API, how it works and its performance.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | The JS API: `FoloDetector` (`load`, `detect`, `detectTiled`, `detectTta`, `profile`, `info`, `backend`), `FoloTracker` (`new`, `update`, `skipFrames`, `reset`, `config`, `info`), `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg`, `FoloDepth`, `inspectModelTask`, `FoloWorld` and `FoloOmni` re-exports, `hasWebGpu`, `version`, pooled RGBA input copies, and the panic hook |
| `src/ts_types.rs` | Hand-written TypeScript declarations (`TS_TYPES`) emitted into `folo_wasm.d.ts` via `wasm_bindgen(typescript_custom_section)` |
| `src/tasks_js.rs`, `src/ts_tasks.rs` | JS wrappers of `src/tasks/`: `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg` and `FoloDepth` (`load`, `predict`, `info`, `backend`, and for the last two also `colorize` and `overlayRgba`) and `inspectModelTask`, and their TypeScript declarations (`TS_TASKS`) |
| `src/world_js.rs` | `FoloWorld` wasm-bindgen JS wrapper (`load`, `loadWithVae`, `resetRgba`, `resetEnv`, `step`, `plan`, `planAndStep`, `resetPlanner`, `fork`, `restore`, `dropSnapshot`, `setSampleConfig`, `info`, `backend`) with strict JS argument parsing, optional `options.vaeBytes`, and zero-JSON `Uint8Array` RGBA step result packing |
| `src/omni_js.rs` | `FoloOmni` wasm-bindgen JS wrapper (`load`, `info`, `backend`, `detect`, `resetEnv`, `resetRgba`, `step`, `detectNext`, `anticipatePassive`, `fork`, `restore`, `dropSnapshot`, `planAndStep`, `resetPlanner`, `loadPolicyFromBytes`, `clearPolicy`, `hasPolicy`, `selectPolicyAction`, `setSampleConfig`) with strict JS argument validation, optional `options.vaeBytes`, and zero-JSON `Uint8Array` RGBA packing |
| `src/js_util/` | Safe catching `Reflect` traversal, typed-array copies, action parsing, JS result-object builders (`mod.rs`), `FoloTracker.update` boxes read property by property when they are plain objects and through the JSON traversal otherwise (`track.rs`), the image arguments and options that every prediction call takes and class masks (`call.rs`), promises that are also rejected when the module crashes in a call (`crash.rs`), and strict `f64`-range option validators & omitted-field policies (`validate.rs`) |
| `src/runtime/` | Shared pure-Rust runtime primitives across `detector`, `world`, and `omni`: `SharedModel<W>` weight sharing, pixel/latent macros (`dispatch_pl!`, `delegate_pl!`, `map_pl!`), `impl_runtime_accessors!`, `SnapshotTable<S>`, `TxnGuard`, `RuntimeMeta`, `RuntimeState<S>`, `TensorDownloadBatch` (`mod.rs`), backend fallback loading, GPU probes, `FrameFit` box unmapping, shadow-env setup/stepping, and frame/reward/done decoding (`codec.rs`), plus the pooled JS frame copy (`RgbaPool`) and the direct RGBA fit to a model's input size (`RgbaFrame`) (`ingest.rs`) |
| `src/detector/mod.rs` | `Detector` loads `folo-*` (v1) and `folo2-*` (v2-Iso) checkpoints, including `o2o`, `iou_head` and CPU int8. Single-image detection, one-tile and one-view calls, and profiling share one execution path. It handles pooled RGBA/RGB buffers, optional mirrored WebGPU views, planar-`f32` CPU edge refinement and `effective` reporting. |
| `src/detector/gpu.rs` | WebGPU batched execution (`detect_gpu_batch`), inline DFL moments/entropy candidate readback (`folo_gpu::detect_candidates_with_stats`) with dense async fallback (`folo_gpu::detect::dfl_stats`), device-side `iou_head` score fusion, single-pass RGB edge refinement, and typed OOM/limit chunk-splitting |
| `src/detector/options.rs` | `Backend`, `BackendChoice`, `Precision`, `FrameFitMode`, `LoadOptions`, `DetectOptions` (`preset`, `rect`, `head`, `fusion`, `fusionIou`, `score`, `nmsKind`, `iouAlpha`, `refineEdges`, `perClassConf`, `confInclusive`, `fitMode`), `ProfileOptions`, `DetectorInfo` (`checkpointProfile`), `DetectResult`, `ProfileResult`, shared defaults, builders, preset, embedded calibration and NMS resolution for all three detector modes, and strict option/key validators shared with the native bindings in `folo_vision::preset::bindings` |
| `src/detector/filter.rs` | The `classes` option (`ClassRef`: ids and names resolved against the model's classes, unknown ones rejected) and the plain NMS settings that omni and the box tasks share (`PlainNms`) |
| `src/detector/profile.rs` | Automatic browser device/model latency-budget profiler (`Detector::profile`): warmup + interleaved timed rounds across distinct resolved presets on WebGPU or CPU, delegating percentiles and recommendations to `folo_vision::preset::recommend_profile` |
| `src/detector/tiled.rs` | SAHI overlapping tiled inference (`Detector::detect_tiled`, `TileDetectOptions`, `MAX_BROWSER_TILES`): `O(1)` tile-count cap, `MultiViewMode::Tile` preset resolution, direct RGBA tile cropping on CPU, batched tile execution on WebGPU, optional full-image pass, and deterministic IoS/IoU merging |
| `src/detector/tta.rs` | Multi-scale & horizontal-flip Test-Time Augmentation (`Detector::detect_tta`, `TtaDetectOptions`): `MultiViewMode::Tta` preset resolution, SIMD128 RGBA horizontal mirror on CPU, batched views on WebGPU, box un-flipping, and cross-view fusion |
| `src/tasks/` | Instance and semantic segmentation, pose, oriented boxes, classification and depth without wasm-bindgen types: `inspect_model_task` and the wrong-task errors (`inspect.rs`), loading, backend choice, the forward pass and its awaited readback for all six (`runtime.rs`), `Segmenter` with polygon and RLE masks under a memory bound (`segment.rs`), `PoseEstimator` (`pose.rs`), `ObbDetector` (`obb.rs`), `Classifier` (`classify.rs`), `SemSegmenter` with its class summary (`semseg.rs`), `DepthEstimator` with the colours of depth maps (`depth.rs`), and the class colours and the blending of both (`paint.rs`) |
| `src/tracker/mod.rs` | `Tracker`: pure-Rust multi-object tracker (`TrackerOptions` with `kind`, `TrackerConfig`, `TrackerInfo`, `TrackInputBox`, `TrackedBox`) over `folo_vision::track::MultiObjectTracker`, free of wasm-bindgen types |
| `src/world/mod.rs`, `src/world/engine.rs` | `WorldRuntime` lifecycle, config, resets (`reset_rgba`, `reset_env`), bounded O(1) counterfactual snapshots (`MAX_WORLD_SNAPSHOTS = 64`), and `WorldEngine` / `CpuWorldPlanner` / `BatchedWorldEngine` dispatch across pixel-space (`FlowWorldModel`) and VAE latent-space (`LatentFlowWorldModel`) models (including recurrent `SpatialMemoryCell` state and rectangular `WxH` frames) |
| `src/world/planner/` | GPU/CPU MPC planning (`mod.rs`, `async_gpu.rs`, `beam_async.rs`, `sampling_async.rs`): exposes `plan`, `plan_and_step`, and `reset_planner` over `Exhaustive`, `Beam`, `Cem`, and `Mppi` — delegates to `folo_world::WorldPlanner` on CPU and drives `BatchedRolloutEngine::step_batch_latents` + chunked `folo_gpu::download_many_async` + full-precision `f64` `folo_world::TrajectoryAccumulator` on WebGPU without blocking or holding `RefCell` borrows across `.await` |
| `src/world/load.rs` | Byte loading for pixel-space (`load`) and paired `WorldVae` latent-space (`load_with_vae`) `.folo` models, WebGPU/CPU selection with 1-step Euler probe, and optional `f16` WebGPU weights |
| `src/world/step.rs` | Interactive rollout stepping (`step_discrete`, `step_continuous`), step transaction guards, async frame/reward/done readback (`download_async` / `download_many_async`), planar `[-1, 1]` → RGBA packing, and built-in `arena`/`breakout`/`drive` shadow-env sync |
| `src/world/options.rs`, `src/world/tests.rs` | `WorldPrecisionChoice`, `WorldPrecision`, `WorldLoadOptions`, `WorldStepOptions`, `WorldInfo` (`width`, `height`, `latentSpace`, `memoryChannels`), `WorldStepOutput`, `WorldPlanStrategy`, `WorldNoiseMode`, `WorldPlanOptions`, `WorldActionValue`, `WorldPlanResult`, `WorldPlanAndStepOutput`, and pure-Rust unit tests |
| `src/omni/mod.rs`, `src/omni/engine.rs` | `OmniRuntime` lifecycle, resets (`reset_env`, `reset_rgba`), shadow environment sync, v1/v2 `omni-rl` policy loading/selection (`load_policy_from_bytes`, `clear_policy`, `has_policy`, `select_policy_action`), bounded O(1) counterfactual snapshot table (`MAX_OMNI_SNAPSHOTS = 64`), and `OmniEngine` / `CachedOmniPlanner` dispatch across pixel-space (`FoloOmniModel`) and VAE latent-space (`LatentOmniModel`) models |
| `src/omni/load.rs`, `src/omni/options.rs` | Byte loading for `folo.task = "omni"` (and optional `options.vaeBytes` `WorldVae` pairing) with checked checkpoint buffer-size guards, 1-step Euler WebGPU probe preserving `ForwardPlans`, and optional `f16` weights; `OmniLoadOptions`, `OmniInfo` (including `supportsPlanning`), `OmniPolicyInfo`, `OmniDetectOutput`, `OmniResetOutput`, `OmniStepOptions`, `OmniStepOutput`, `OmniTemporalOptions` (including `fitMode`), `OmniTemporalOutput`, `OmniAnticipateOptions`, `OmniAnticipatedStep`, `OmniAnticipateOutput`, `OmniPlanOptions` (including `valueWeight`, `policyPriorFraction`, `policyPriorWeight`, `fastFuturePrior`, `fastFutureRlFeatures`), `OmniPlanAndStepOutput` |
| `src/omni/step.rs`, `src/omni/temporal.rs`, `src/omni/anticipate.rs`, `src/omni/planner.rs` | Non-blocking WebGPU `folo_gpu::download_many_async` single-frame `detect_rgba` and autoregressive `step_async` (`step.rs`: RGBA + shadow RGBA + `FuturePyramid` anticipated detections + reward/done, with `FrameFitMode` letterboxing and strict finite output guards); streaming temporal `detect_next_rgba` and GPU-resident `GpuTemporalState` (`temporal.rs`, with `use_predictive_fusion` and `fit_mode`); action-free passive multi-step `anticipate_passive_async` (`anticipate.rs`, `horizon in 1..=64`, non-destructive cloned temporal rollout on CPU & WebGPU); Object-Aware MPC `plan` / `plan_and_step` (`planner.rs`: runs on CPU and native GPU; on `wasm32` requires `{ backend: "cpu" }`) |
| `src/simd/` | WASM SIMD128 (`wasm_simd.rs`) and portable pixel kernels: the row-at-a-time box prefilter with exact reciprocal division (`box_filter.rs`), one resize driver writing planar `f32` or packed RGB with reusable `RgbaScratch` (`fit.rs`), and RGBA→RGB stripping, RGB and planar `[-1, 1]` → opaque RGBA packing, tile cropping and horizontal flipping (`mod.rs`) |
| `tests/common/mod.rs` | Shared integration-test fixtures (`cached_bytes!`, `save_to_bytes`, `has_gpu`, `zero_cls_biases`, `fill_cls_biases`, `rgba_gradient`, `pattern_rgba`, `rgb_to_rgba`, `detector_only_bytes`, `env_space`, `from_json`) and NaN-safe `#[track_caller]` assertions (`assert_close_f32`, `assert_opt_f32_close`, `assert_rgba_close`, `assert_boxes_valid_in_bounds`, `assert_boxes_close_unordered`, `assert_boxes_close_ordered`, `assert_json_err_all`) |
| `tests/detector/` | Native detector parity tests (`main.rs`, `presets.rs`, `classes.rs`): `folo-*` (v1) and `folo2-*` (v2-Iso, `o2m` / `o2m + iou_head` / `o2o`) single-pass, tiled, and TTA CPU & GPU paths against `folo_vision::Predictor`, `fast` / `balanced` / `accurate` presets (SEBF, DFL-Loop, DFL-Rank, RGB edge refinement, checkpoint-tier adaptation, legacy `iou` compatibility, multi-view rules), `Detector::profile` budget recommendation & overrides, `perClassConf` / `confInclusive`, `classes` / `agnosticNms`, quantized int8 loading & parity, `f16` precision, concurrent futures, invalid parameter rejection, JSON shape, and options parsing |
| `tests/tasks/` | Native tests of the six task classes (`main.rs`, `obb.rs`, `classify.rs`, `semseg.rs`, `depth.rs`): boxes, masks, keypoints, turned boxes, probabilities, class masks and depth maps against folo-vision's own `predict` (v1 and v2 heads, square and rectangular input), masks and depth maps coarser than the image, the memory bound, class filters before `maxDet`, painted masks and depth maps, WebGPU against the CPU, JSON shape, task inspection, and wrong-task errors |
| `tests/tracker.rs` | Native tracker integration tests: parity of all three algorithms with `folo_vision::track::MultiObjectTracker`, camera motion, multi-frame ID persistence, stage-2 low-confidence occlusion recovery, coasting/retirement, skipped frames, `min_hits`, `class_aware`, `reset()`, end-to-end `folo2` → `Tracker`, and invalid config rejection |
| `tests/world.rs` | Native world-model integration tests: pixel-space & VAE latent-space (`load_with_vae`) CPU & WebGPU loading, bit-exact RGBA / reward / done parity against native `RolloutEngine` (discrete & continuous, Euler/Midpoint/Heun + CFG, recurrent `SpatialMemoryCell`, rectangular `WxH`), `reset_rgba` & `reset_env` shadow-env parity, O(1) `fork` / `restore` / `drop_snapshot` + eviction, `f16`, MPC `plan` / `plan_and_step` parity across CPU & WebGPU (`Exhaustive`, `Beam`, `Cem`, `Mppi`), and invalid option/file/VAE-mismatch rejection |
| `tests/omni/` | Native FOLO-Omni integration tests (`main.rs`, `policy.rs`, `letterbox_passive.rs`): pixel-space & paired `WorldVae` latent-space CPU & WebGPU loading (including F16 exported weights & malformed/mismatched byte rejection), `detect_rgba` parity & resizing (`Stretch` vs aspect-preserving `Letterbox` on non-square frames), `reset_env` / `reset_rgba` + `step_async` + O(1) snapshots, streaming `detect_next_rgba` (`use_predictive_fusion`, `fit_mode`), action-free `anticipate_passive_async` non-destructive live-state preservation & horizon bounds, `plan_and_step` across all `OmniPlanObjective` variants, and v1/v2 `omni-rl` policy lifecycle |
| `tests/buffer_cache.rs` | A dropped model of each kind (detector, task model, world model, Omni) leaves the engine's cache of free CPU buffers empty, also when a call was still open. One test, because the cache belongs to the process |
| `tests/js_api.mjs` | How the built module reads JS values, in plain Node (no browser or model file): `FoloTracker.update` getters, `toJSON`, aliases, error messages and signed zeros, tracker kinds, frames and skipped frames, `classes`, `inspectModelTask`, what `FoloSemSeg` and `FoloDepth` return and paint with models of zero weights that the test puts together, and `auto` loads rejecting files without a `.folo` header before any WebGPU check. Runs in `wasm.yml` |
| `tests/crash.mjs` | Started by `js_api.mjs` with little wasm memory: a prediction that does not fit is rejected, and the calls before and behind it in the queue end as well, with the right answer or an error, 20 times in a row |
| `tests/native_boxes.mjs`, `tests/native_boxes.rs`, `tests/native_boxes.json` | The built module finds the boxes of the native build on the CPU, up to rounding, with and without `rect`. Both tests make the same image and a model with the layout of the published folo-n from formulas and compare with the recorded boxes, the first in Node, the second natively. The second also checks that no box is close to a limit, and records the boxes again with `FOLO_BLESS=1` |
| `tests/native_model.mjs` | The model and the image of `native_boxes.mjs`. `node crates/folo-wasm/tests/native_model.mjs DIR` writes them and the recorded boxes into a new folder, for the check of the Python wheels ([docs/RELEASE.md](../../docs/RELEASE.md#python-wheels)) |
| `demo/index.html` | A standalone page: pick a model and an image, pick the backend, detect, benchmark |
| `demo/test.mjs` | End-to-end check in headless Chrome (Playwright): each backend, latency, boxes against `folo predict --json` |
| `demo/api-check.ts`, `demo/tsconfig.json` | Type-checks the documented JS API (`FoloDetector`, `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg`, `FoloDepth`, `FoloTracker`, `FoloWorld`, `FoloOmni`) against the generated declarations |

## Building

```sh
sh scripts/build-wasm.sh              # release build into apps/studio/public/folo-wasm/
sh scripts/build-wasm.sh --dev        # unoptimised, faster to build
sh scripts/build-wasm.sh --out DIR    # somewhere else
```

`scripts/build-wasm.ps1` is the PowerShell version. The script writes `folo_wasm.js` (an ES module),
`folo_wasm_bg.wasm` and their TypeScript declarations. It needs the `wasm32-unknown-unknown` target (added with
rustup when missing) and `wasm-bindgen-cli` at exactly the `wasm-bindgen` version in `Cargo.lock`; it builds with
`-C target-feature=+simd128` and runs `wasm-opt` on a release build when it is on `PATH`.

## Start here

1. The module docs and `FoloDetector` in `src/lib.rs`: the whole JS API in one place.
2. `Detector::load` in `src/detector/mod.rs`: parsing the `.folo` file and picking WebGPU or the CPU (`auto` checks
   WebGPU with one small forward pass and falls back to the CPU).
3. `Detector::detect` (`src/detector/mod.rs`), `Detector::detect_tiled` (`src/detector/tiled.rs`), and
   `Detector::detect_tta` (`src/detector/tta.rs`): folo-vision's `Predictor` pipeline, with batched device-side
   candidate extraction and an awaited `folo_gpu::download_async` on WebGPU (~28 KiB per image, with OOM
   chunk-splitting and a dense fallback), direct SIMD128 RGBA→planar-`f32` letterboxing + candidate-first decode
   on the CPU, and reusable RGBA/RGB scratch buffers across repeated frames.

## Common changes

| To do this | Touch these files |
|---|---|
| Add or change an option or a result field | See `src/detector/options.rs` for shared settings and results, `src/detector/tiled.rs` for `TileDetectOptions`, and `src/detector/tta.rs` for `TtaDetectOptions`. `DetectResult` flattens `folo_api::PredictResponse`. Update `TS_TYPES` in `src/ts_types.rs`, `tests/detector/`, `demo/api-check.ts` and WASM.md (JS API). |
| Change segmentation, pose, oriented boxes or classification | `src/tasks/` (behaviour), `src/tasks_js.rs` and `src/ts_tasks.rs` (JS and TypeScript), `tests/tasks/`, `demo/api-check.ts` and WASM.md. Masks, keypoints, turned boxes and class scores themselves come from `folo_vision::{segment, pose, obb, classify}`. |
| Change the JS bindings | `src/lib.rs` and `src/ts_types.rs` (keep `TS_TYPES` in step: `load`, `detect`, `detectTiled`, `detectTta`, and `profile` are declared there, not generated); `demo/api-check.ts`; WASM.md |

## Tests

```sh
cargo test -p folo-wasm                                  # native: CPU path, GPU path, JSON shape, options
sh scripts/build-wasm.sh && node crates/folo-wasm/tests/js_api.mjs   # the module's JS inputs, in Node
node crates/folo-wasm/tests/native_boxes.mjs             # the module's boxes against the native ones, in Node
apps/studio/node_modules/.bin/tsc -p crates/folo-wasm/demo/tsconfig.json
node crates/folo-wasm/demo/test.mjs --model shapes-n.folo --image img.jpg [--expect native.json]
```

The GPU tests in `tests/detector/` skip without a hardware adapter (`FOLO_GPU_TEST_SOFTWARE=1` allows a software
one). `demo/test.mjs` needs `playwright-core`, from `apps/studio/node_modules` (`npm ci` in `apps/studio/`) or anywhere Node resolves
it, and a Chrome. No test is `#[ignore]`d.

## Further reading

- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [WASM.md](../../docs/WASM.md): building, the JS API, how it works, performance, the demo and its limits.
- Neighbours: [folo-vision](../folo-vision/README.md) (the predictor it wraps), [folo-world](../folo-world/README.md)
  (the world-model rollout engine it wraps), [folo-omni](../folo-omni/README.md) (the unified Vision + World engine it
  wraps), [folo-gpu](../folo-gpu/README.md) (WebGPU through wgpu), [folo-core](../folo-core/README.md) (the CPU
  kernels).
