# FOLO architecture

FOLO ("**F**orecast **O**utcomes, **L**ook **O**nce") is a vision and world-model framework written from scratch in
Rust: a tensor engine with autograd, CPU and GPU kernels, neural-network layers, YOLO-style real-time object detectors,
action-conditioned Rectified Flow world models, training and evaluation pipelines, a server, a CLI, a web studio and a
native desktop app on its own UI framework.
This file is the map: how the parts fit, how a request travels through them and which files to open for a change.
Each crate's details are in its deep-dive doc and its README, linked from [The crates](#the-crates).

## Design principles
These are stated in [AGENTS.md](../AGENTS.md) and in the code, and they explain most of the layout.
- **The ML stack is FOLO's own.** Tensors, kernels, autograd, layers, optimizers, the detector, losses, assigners,
  NMS, metrics, augmentation and the GPU kernels are written here; no ML framework is a dependency. Commodity crates
  do commodity jobs (`image` / `zune-jpeg`, `wgpu`, `rayon`, `serde`, `axum` / `tokio`, `clap`).
- **The CPU backend is the reference.** folo-core's CPU kernels define the results; every GPU kernel is tested
  against them within a stated tolerance, and every differentiable op has a finite-difference gradient check.
- **Deterministic by construction.** CPU results are bitwise identical for every thread count, randomness comes from
  a seeded RNG, data-loader batches do not depend on the worker count, resuming a run is bit-exact, and a benchmark
  variant and a synthetic dataset have the same bytes on every machine and in every build.
- **Plain data at the edges.** folo-data does not depend on folo-core: it produces plain buffers that the trainer wraps
  in tensors. folo-vision's detection math (boxes, decode, NMS, metrics, assigner) works on plain slices, so the
  trainer, the predictor, the server and the browser share it.
- **Front ends talk to the HTTP API.** Studio uses only [API.md](API.md). FOLO Desktop uses the same API through a
  local `folo serve`; it links the engine crates only to run a model in process in its Playground and to grade its
  built-in demo benchmarks.
- **Agent-first.** Every command takes `--json`, errors carry stable codes, and `folo mcp` exposes the same `Store`
  the HTTP handlers use ([Agent-first design](#agent-first-design)).

## System diagram
The crates and their cargo dependencies. An arrow points at a direct dependency; not every edge is drawn (the
table in [The crates](#the-crates) lists them all).

```text
 folo-cli ─────────────────────► folo-mcp
 (the `folo` binary)                 │
     │                               │
     ▼                               │
 folo-server ◄───────────────────────┘
     │   │                 │
     │   │                 └──► folo-cloud ──► folo-client ──► folo-api
     │   └──► folo-bench
     │            │       folo-wasm    folo-ffi    folo-desktop (apps/desktop/, on folo-ui)
     ▼            ▼           │           │            │
 folo-vision ◄────┴───────────┴───────────┴────────────┘    folo-world (sibling to folo-vision)
     ▲                                                             ▲
     └─────────────────────── folo-omni ───────────────────────────┘
     │                                                             │
     ├──► folo-data ◄──────────────────────────────────────────────┤
     ├──► folo-nn ───┐ ◄───────────────────────────────────────────┤
     └──► folo-gpu ──┴──► folo-core ◄──────────────────────────────┘

 Among the edges not drawn: folo-api is a direct dependency of folo-cli, folo-mcp, folo-server, folo-cloud,
 folo-bench, folo-vision, folo-world, folo-omni, folo-wasm, folo-ffi and folo-desktop; folo-server also uses
 folo-world and folo-omni (for `/api/world` and `/api/rl`); folo-omni also uses folo-nn, folo-gpu, folo-data and
 folo-core; folo-wasm, folo-ffi and folo-desktop also use folo-nn, folo-gpu, folo-data and folo-core.
 folo-test-support is a dev-dependency only.
```

The running processes. `┄` lines are not cargo dependencies: they are HTTP, SSE, stdio or spawned processes.

```text
 apps/studio/ FOLO Studio (in a browser) ┄┄┄┄┄┄┄┄┄┄ HTTP + SSE ┄┄┐
   runs models in the page with folo-wasm                        ┊
 apps/desktop/ FOLO Desktop ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄ HTTP + SSE ┄┄┤  Desktop can spawn the server it talks to
   runs models in process with folo-vision                       ┊
                                                                 ▼
 an MCP client ┄┄ stdio ┄┄► folo mcp ┄┄ HTTP, with --server ┄┄► folo serve ┄┄ HTTP (folo-client) ┄┄► folo serve
                            (else embedded)                      ┊      ┊                            on a cloud worker
                                                                 ┊      └┄┄ HTTP (folo-cloud) ┄┄► a provider's API
                                                                 └┄┄ spawns ┄┄► claude -p / codex exec / agy acp (agent labeling, bench design, RL env generation)
```

## Repository map

| path | what it is | read more |
|---|---|---|
| `crates/` | the cargo workspace of the engine and services: the 17 crates below | [The crates](#the-crates) |
| `python/` | native Python 3.9–3.13 SDK (`folo`) over `folo-ffi` (`ctypes`, zero required deps, optional zero-copy NumPy & Pillow interop) with detection, instance and semantic segmentation, pose, classification, oriented boxes, depth and tracking, which also runs exported models and has video analytics | [python/README.md](../python/README.md), [PYTHON.md](PYTHON.md) |
| `apps/studio/` | FOLO Studio: TypeScript + Vite on fw, FOLO's own UI framework (`apps/studio/framework/`) | [apps/studio/README.md](../apps/studio/README.md) |
| `apps/desktop/` | FOLO Desktop, its own cargo workspace: the app and `ui/` (folo-ui, its UI framework) | [apps/desktop/README.md](../apps/desktop/README.md) |
| `design/` | the design system both apps share: `tokens.json` (with the built-in colour themes under `themes`), fonts, the logo, `UNIFIED.md` (screen by screen), `THEMES.md` (themes and the custom theme format, with examples in `themes/` and the shared cases in `theme-cases.json`), `contrast.mjs` (the colour checks) | [design/README.md](../design/README.md) |
| `docs/` | the documentation; `docs/notes/` holds the engineering notebooks, `docs/img/` the README's images | [docs/README.md](README.md) |
| `site/` | the docs website, with [HOME.md](HOME.md) as the landing page and the [root README](../README.md) as the overview | [site/README.md](../site/README.md) |
| `examples/` | pointer README to [`himent12/folo-examples`](https://github.com/himent12/folo-examples) (all worked apps, PoE2 60+ Hz Co-Pilot, dashcam, arena, shapes, COCO, Colab, `bench_external.py`) | [examples/README.md](../examples/README.md) |
| `bench/` | measurement scripts outside Cargo for matched prediction latency, Ultralytics baselines, fine-tuning, FOLO variants on RF100-VL and ONNX parity | [bench/README.md](../bench/README.md), [BENCHMARKS.md](BENCHMARKS.md) |
| `tools/` | CI and development helpers including `file-size.sh` (+ `file-size-test.sh`), `test-tmp.sh`, `ci-retry.sh` (+ `ci-retry-test.sh`), `changelog.py` (+ `changelog-test.py`), `bench-ab.ps1`, `boat.py`, `charts/` | [tools/README.md](../tools/README.md) |
| `changelog.d/` | one small file for each changelog entry since the last release; `tools/changelog.py` moves them into `CHANGELOG.md` | [changelog.d/README.md](../changelog.d/README.md) |
| `scripts/` | `build-wasm.sh` / `.ps1` (folo-wasm into `apps/studio/public/folo-wasm/`), `install.sh` / `.ps1` (the CLI from a release), `build_wheel.py` (the Python wheels), `convert_backbone.py` (pretrained ConvNeXt and DINOv2 weights to `.folo`) | [scripts/README.md](../scripts/README.md) |
| `.github/` | CI workflows (`ci`, `arm`, `web`, `wasm`, `desktop`, `site`, `python`, `wheels`, `release`), issue and PR templates | [CI.md](CI.md), [RELEASE.md](RELEASE.md) |
| `Cargo.toml`, `.cargo/`, `rust-toolchain.toml`, `rustfmt.toml` | the workspace and its build settings | [AGENTS.md](../AGENTS.md) |
| `Dockerfile`, `.dockerignore` | the container image; `.dockerignore` lists what its build may read | [DOCKER.md](DOCKER.md) |
| `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, `llms.txt` | rules and entry points for contributors and agents | [AGENTS.md](../AGENTS.md) |

## The crates

| crate | responsibility | depends on | entry points | read more |
|---|---|---|---|---|
| folo-core | tensors, dtypes, CPU kernels, autograd, autocast, RNG, the `Backend` trait | none | `Tensor`, `backend::Backend`, `no_grad`, `autocast`, `rng::Rng`, `testing::grad_check` | [CORE.md](CORE.md), [README](../crates/folo-core/README.md) |
| folo-gpu | wgpu device, buffer pool, WGSL kernels; implements `Backend` | core | `GpuContext`, `GpuBackend`, `init`, `GpuTensor`, `ForwardPlans`, `kernels` | [GPU.md](GPU.md), [README](../crates/folo-gpu/README.md) |
| folo-nn | modules, layers, init, optimizers, schedules, EMA, loss scaling, LoRA adapters, `.folo` files | core | `Module`, `Forward`, `ConvBnAct`, `optim`, `LrSchedule`, `ModelEma`, `GradScaler`, `io::ModelFile` | [NN.md](NN.md), [FORMAT.md](FORMAT.md), [README](../crates/folo-nn/README.md) |
| folo-data | image IO, YOLO / COCO datasets, image folders, polygon, keypoint and rotated-box labels, depth maps, augmentation, the data loader, synthetic data | none | `open`, `open_with`, `Dataset`, `DataLoader`, `AugmentConfig`, `synthetic`, `pack` | [DATA.md](DATA.md), [README](../crates/folo-data/README.md) |
| folo-vision | the detector, loss, assigner, box ops, NMS, metrics, trainer, experiment trackers, predictor, multi-object tracking, instance and semantic segmentation, pose, image classification, oriented boxes, monocular depth, diagnostic plots, structural condensation, ONNX export | api, core, data, gpu, nn | `FoloModel`, `FoloV2Model`, `Detector`, `detection_loss`, `Evaluator`, `Trainer`, `LocalSwarmTrainer`, `LocalExchange`, `Predictor`, `MultiObjectTracker`, `ObbTracker`, `FoloSegmentModel`, `FoloPoseModel`, `FoloSemSegModel`, `classify::FoloClassifier`, `obb::FoloObbModel`, `FoloDepthModel`, `condense`, `export::onnx` | [VISION.md](VISION.md), [MODEL.md](MODEL.md), [README](../crates/folo-vision/README.md) |
| folo-world | flow-matching world models (`folo-world-n/s/m`, `DiTWorldModel`), ODE sampler, single & batched rollout engines, GPU MPC planner suite, trainer, evaluator | api, core, data, gpu, nn | `FlowWorldModel`, `DiTWorldModel`, `WorldModel`, `SpatialCodec`, `FlowObjective`, `RolloutEngine`, `BatchedRolloutEngine`, `WorldPlanner`, `WorldTrainer`, `WorldEvaluator` | [WORLD.md](WORLD.md), [README](../crates/folo-world/README.md) |
| folo-omni | unified Vision + World models (`folo-omni-n/s/m`), bidirectional perception–dynamics bridges, single/batched rollout, tiled high-res, adaptive motion-crop & temporal detection engines (`engine/`), Object-Aware & Policy-Guided GPU MPC planner (`planner/`), native DreamerV3 / TD-MPC2 imagination Actor-Critic RL (`rl/`), `.folo` (`omni` / `omni-rl`) IO | api, core, data, gpu, nn, vision, world | `FoloOmniModel`, `LatentOmniModel`, `OmniModelConfig`, `OmniPerceptionContext`, `FuturePyramid`, `OmniRolloutEngine`, `TemporalDetectEngine`, `TemporalConfidenceFilter`, `BatchedOmniRolloutEngine`, `detect_image_tiled`, `AdaptiveCropProposer`, `AdaptiveCropRunner`, `OmniPlanner`, `ObjectAwareBranchScorer`, `OmniActorCritic`, `OmniRlTrainer`, `OmniWeightsMeta` | [OMNI.md](OMNI.md), [README](../crates/folo-omni/README.md) |
| folo-bench | stress conditions, plans and scores of vision benchmarks, plus the 4-axis world-model and 6-axis unified Vision-World (`omni`) benchmark suites | api, core, data, vision | `Condition`, `plan`, `score`, `ENGINE_VERSION`, `world`, `WORLD_BENCH_ENGINE_VERSION`, `omni`, `OMNI_BENCH_ENGINE_VERSION` | [BENCH.md](BENCH.md), [README](../crates/folo-bench/README.md) |
| folo-wasm | detectors, instance and semantic segmentation, pose, oriented boxes, classification, monocular depth, trackers, world models, and unified FOLO-Omni models in the browser (wasm-bindgen) | api, core, data, gpu, nn, omni, vision, world | `FoloDetector`, `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg`, `FoloDepth`, `FoloTracker`, `FoloWorld`, `FoloOmni` (JS), `detector::Detector`, `tasks::Segmenter`, `tasks::PoseEstimator`, `tasks::ObbDetector`, `tasks::Classifier`, `tasks::SemSegmenter`, `tasks::DepthEstimator`, `world::WorldRuntime`, `omni::OmniRuntime` | [WASM.md](WASM.md), [README](../crates/folo-wasm/README.md) |
| folo-ffi | versioned, panic-safe C ABI shared library (`cdylib` + `rlib`, `include/folo.h`) for C/C++ and native bindings | api, core, data, gpu, nn, vision | `folo_abi_version`, `folo_devices_json`, `folo_model_inspect_task`, `folo_detector_load`, `folo_detector_predict_*`, `folo_detector_profile_*`, `folo_postprocess`, `folo_segment_*`, `folo_pose_*`, `folo_classify_*`, `folo_obb_*`, `folo_semseg_*`, `folo_depth_*`, `folo_tracker_*`, `folo_export` | [FFI.md](FFI.md), [README](../crates/folo-ffi/README.md) |
| folo-api | the serde types of API.md and the error codes, shared by every service and Desktop | none | `TrainConfig`, `Run`, `RunEvent`, `codes::CODES` | [API.md](API.md), [README](../crates/folo-api/README.md) |
| folo-server | the HTTP + SSE server, the `Store` trait and the services behind it | api, bench, client, cloud, core, data, gpu, nn, omni, vision, world | `Server`, `Store`, `RealStore`, `MockStore` | [SERVER.md](SERVER.md), [README](../crates/folo-server/README.md) |
| folo-client | blocking HTTP client of API.md; transfers in parts | api | `Client`, `transfer` | [SERVER.md](SERVER.md), [README](../crates/folo-client/README.md) |
| folo-cloud | cloud compute providers behind one trait | api, client | `Provider`, `providers()`, `runpod`, `colab`, `gcp`, `remote`, `bootstrap` | [CLOUD.md](CLOUD.md), [README](../crates/folo-cloud/README.md) |
| folo-mcp | the MCP server (rmcp, stdio) over the server's `Store`; the labeling and benchmark operations `folo label` and `folo bench` share | api, client, data, nn, omni, server, world | `build`, `serve_stdio`, `Backend`, `proxy::HttpStore`, `label::Labels`, `bench::Benchmarks` | [MCP.md](MCP.md), [README](../crates/folo-mcp/README.md) |
| folo-cli | the `folo` binary | api, bench, client, core, data, gpu, mcp, nn, omni, server, vision, world | `cli::Command`, `main.rs` (`run`) | [CLI.md](CLI.md), [README](../crates/folo-cli/README.md) |
| folo-test-support | test-only helpers (a dev-dependency) | none | `FixtureRng`, `TestDir`, `TestFile`, `ChildGuard`, `FOLO_TEST_TMP` | [CI.md](CI.md#test-temp-dirs), [README](../crates/folo-test-support/README.md) |

FOLO Desktop (`apps/desktop/`, crate `folo-desktop`) depends on folo-ui, folo-api, folo-bench, folo-core, folo-data,
folo-gpu, folo-nn and folo-vision by path.

Desktop shares each model evaluation through an `Arc`. The detail screen caches the current evaluation’s
precision–recall curves, confusion rankings and row totals in `screens/models/eval_cache.rs`. Replacing the
evaluation or changing servers invalidates that work. The class table renders the visible rows, its keyboard
entry points and the focused row’s neighbours. Accessibility clients can request the complete table.
The confusion matrix uses the same cell geometry for painting and pointer selection.

## How things flow
Each step names the file and the function or type that does it. Paths are under `crates/` unless they start with
`apps/`.

### `folo train`
1. `folo-cli/src/main.rs`: `parse` (also records which flags were given explicitly), then `run` →
   `train::train` (`folo-cli/src/train/mod.rs`), which registers the selected GPU backend(s) via
   `engine::init_train_device` (`folo-cli/src/engine.rs`) for `auto`, `gpu:<n>`, `gpu:0,1,...`, or `gpu:all`.
2. `train::start`: `open_dataset` (`engine.rs`), `config_of` + `apply_sets` (`train/config.rs`), `cfg.validate()`
   before the run folder is created, then `reserve_dir` (`<project>/<name>`, or `<name>2`, ...), which takes the
   folder's `train.lock` and writes `folo-train.json` (`train/stop.rs`: what `folo stop` checks).
3. `TrainOptions { run_dir, events: progress_sink(..) }` → when `resolve_devices` yields a single device,
   `folo_vision::Trainer::new` (`folo-vision/src/train/setup.rs`) → `Trainer::run` (`train/run.rs`); when it yields
   2–8 local GPUs, `folo_vision::LocalSwarmTrainer::new` (`folo-vision/src/train/local_swarm/mod.rs`) spawns one
   rank per GPU over in-process `LocalExchange` (`train/local_swarm/exchange.rs`) with partitioned CPU loader
   workers, a single shared `folo_data::RamCache` under `--cache ram`, and shared per-GPU `auto_batch` probing.
   Epochs run in `train/epoch/` and rank 0 writes `config.json`, `metrics.jsonl`, `weights/{last,best}.folo` and
   `samples/` (`train/writer/`). With `start_record`, the dataset is opened with `folo_data::open_recorded`, and
   `train/start_record/` writes `start/` before the first step or compares a resumed run with it.
4. Every `RunEvent` reaches `progress_sink` (`folo-cli/src/train/progress.rs`): a progress view, or JSON lines with
   `--json`; `finish` prints the summary.

### `folo predict`
1. `main.rs` `run` → `infer::predict` (`folo-cli/src/infer/predict/mod.rs`).
2. `open_model`: resolves the weights (`weights::resolve`), the device (`resolve_device`, `can_place`) and the
   precision, starts the GPU precompile (`folo_vision::precompile`), then `Detector::from_file_for_inference`.
3. `Predictor::from_resolved` (`folo-vision/src/predict/mod.rs`) with optional `--budget-ms` profiling, calibrated
   `--thresholds`, and ByteTrack `--track` (`predict/track.rs`).
4. Sources (`predict/input.rs`): expands glob patterns, then tells images from streams.
5. Static images, folders and image URLs (`predict/images.rs`): plan optional annotation paths (`predict/save/`) →
   `folo_data::read_image` → `run_batch` → optional annotated copies made on worker threads and published in input
   order, with labels and crops (`predict/saver.rs`, `predict/sidecar.rs`) → a `prediction` record; a `done` record
   at the end.
6. Streaming & video inputs (`predict/stream.rs`, its reading thread in `predict/reader.rs`, `--stdin-rgb24` in `predict/rgb24.rs`, pure-Rust HTTP/HTTPS MJPEG in
   `predict/mjpeg/`, video files, webcams & `rtsp(s)://` / HTTP video decoding via `ffmpeg` in `predict/video/`, atomic
   `--save-video` export in `predict/video_writer.rs`): reads frames with `--vid-stride` / `--max-frames`, RAII child
   process cleanup, and Ctrl+C graceful stop, flushes one compact JSON `prediction` line per processed frame
   immediately, writes optional per-frame annotated PNGs (`--save`) and/or an annotated video (`--save-video`), and
   ends with a streaming `done` summary (`frames`, `fps`, `tracks`, `stopped_early`, `saved_video`).

### A training run started from Studio
1. `apps/studio/src/lib/api/client.ts` `createRun` → `POST /api/runs`.
2. `folo-server/src/routes/runs.rs` `create_run` (also handles `resume_run_id` and `checkpoint`) → `Store::create_run`
   on the blocking pool.
3. `RealStore::create_run` (`real/store.rs`) → `RealStore::start_run` (`real/training.rs`: checks, then the target)
   → `Runs::create` (`runs/queue.rs`): register the run, enqueue it, start the worker if needed.
4. The `folo-runs` worker thread (`Runs::work`) takes the run, `RunEntry::claim` and `RunEntry::execute` →
   `runs/train.rs` `execute` → `build` → `Trainer::new` (or `Trainer::resume` from `weights/last.folo`) with
   `events` set to `RunEntry::on_event` → `Trainer::run`.
5. `RunEntry::on_event` (`runs/entry.rs`) updates and persists the run and sends each event on the run's broadcast
   channel.
6. The page follows: `client.ts` `runEvents` → `openEventStream` (`apps/studio/src/lib/api/client.ts`, `fetch` read as SSE, reopened when silent for 45 s) →
   `GET /api/runs/{id}/events` → `routes/runs.rs` `run_events` → `Runs::subscribe` (`runs/history.rs`): the run's
   `status` first, then live events. `apps/studio/src/lib/api/live.ts` keeps the open run's view current from them.

### An MCP tool call
1. `folo mcp` (`folo-cli/src/mcp.rs`) picks a `folo_mcp::Backend`: `Real` (embedded), `Mock` or `Proxy` (`--server`);
   an embedded start becomes `Proxy` when a `folo serve` already owns the data dir (`serve_lock.rs`) and `--confine`
   is off. `folo_mcp::build` → `serve_stdio`.
2. `FoloMcp::call_tool` (`folo-mcp/src/server.rs`) → `Inner::call` (`tools/dispatch.rs`: read-only and
   unknown-argument checks, then a match on the tool name) → for `train`, `Inner::train` (`tools/runs.rs`) →
   `Store::create_run` on the blocking pool.
3. Embedded, that is `RealStore::create_run` and the rest of the Studio flow from step 3; a local run is remembered
   and stopped when the client disconnects. With `--server`, `proxy::HttpStore::create_run` (`folo-mcp/src/proxy.rs`)
   sends `POST /runs` through folo-client to the running server, whose runs outlive the session.

### In-browser inference
1. `scripts/build-wasm.sh` builds `crates/folo-wasm` into `apps/studio/public/folo-wasm/`; a server whose web app includes
   it lists the `web_wasm` feature in `GET /api/system`.
2. Studio's Playground (`apps/studio/src/routes/Playground.tsx`) uses `BrowserEngine` (`apps/studio/src/lib/inference/browser.ts`),
   which imports `folo-wasm/folo_wasm.js` and gets the weights with `client.ts` `modelWeights`
   (`GET /api/models/{id}/weights?format=f16`).
3. `FoloDetector.load` (`folo-wasm/src/lib.rs`) → `Detector::load` (`detector/mod.rs`): parse the `.folo` file, build
   the fused eval-mode model, place it on WebGPU or the CPU (`auto` checks WebGPU with one small forward pass).
4. `FoloDetector.detect` / `detectTiled` / `detectTta` / `profile` → `Detector` (`detector/mod.rs`, `gpu.rs`,
   `profile.rs`, `tiled.rs`, `tta.rs`): resolves `fast` / `balanced` / `accurate` presets via
   `folo_vision::preset::resolve_inference`; on WebGPU, strips RGBA into a reusable RGB scratch buffer, runs
   `Predictor::prepare` (batched for tiles and TTA views, with OOM half-splitting) + forward +
   `folo_gpu::detect_candidates_with_stats` / `Tensor::detect_candidates_with_iou`, awaits the compact candidate
   readback (with inline DFL moments/entropy when SEBF / DFL-Loop / DFL-Rank is active, or dense fallback with
   `folo_gpu::detect::dfl_stats`), and applies optional single-pass RGB edge refinement; on the CPU,
   crops/flips/letterboxes RGBA directly into planar `f32` (`folo-wasm/src/simd/`, WASM SIMD128 with reusable
   `RgbaScratch`), runs candidate-first / sparse decode, and applies optional planar-`f32` edge refinement. Results
   match `/api/predict` (including `effective`) and `/api/models/{id}/profile`, plus `backend`.

### A cloud run
1. `POST /api/runs` with `compute` → `RealStore::start_run` → `run_settings`: `cloud::check_device` and
   `Cloud::target` (`folo-server/src/cloud/mod.rs`) choose the connection and the offer.
2. `Runs::create_cloud` registers the run, claimed and outside the queue → `RealStore::start_cloud` → `Cloud::start`
   (takes the run's `cloud.lock`) → `executor::spawn` (`cloud/executor/mod.rs`): a `folo-cloud-<id>` thread runs
   `Exec::drive` inside `RunEntry::execute`.
3. `Exec::start` (`executor/launch.rs`): `open_dataset` (before anything is rented) → `provision` (a ledger record,
   then the provider's launch) → `boot` (the instance, its worker, the worker check) → `sync` (`executor/sync.rs`:
   dataset and starting weights) → `start_worker_run` → `train` (`executor/train.rs`: the worker's run mirrored into
   the local run folder, then `collect`, `executor/mirror.rs`).
   For `compute.swarm_size > 1`, `executor/swarm.rs` prepares all paid Colab workers in parallel and joins them
   under one deadline. `src/swarm/` handles authenticated, direct worker exchanges. Each trainer reads its
   `DataLoader::epoch_shard` and calls `folo-vision/src/train/swarm.rs` to average the model and training state.
   The controller mirrors only rank zero.
4. A `Release` guard terminates the instance or group through the ledger on every way out, except one: when the server shuts
   down while the worker already trains, the instance keeps running and the next `folo serve` on the data dir
   follows the run again (`Exec::drive`, `executor/mod.rs`). The run's events reach Studio exactly as for a local
   run.

## Where do I change ...?
Paths are under `crates/` unless they start with `apps/` or `site/`. Each row follows an existing example.

| task | change | test | docs |
|---|---|---|---|
| add a tensor op | `folo-core/src/ops/<area>.rs` (the `Tensor` method, its checks and its backward), `backend.rs` (a `Backend` method or an op enum such as `UnaryOp`), the CPU kernel in `folo-core/src/cpu/`; for the GPU, `folo-gpu/src/backend/ops.rs` and `convert.rs` | a finite-difference check in `folo-core/tests/grad.rs`; `tests/determinism.rs` for a reduction or scatter; `folo-gpu/src/tests/backend/` against the CPU | [CORE.md](CORE.md), [GPU.md](GPU.md) |
| add a GPU kernel | `folo-gpu/src/shaders/<name>.wgsl` or a generator such as `folo-gpu/src/kernels/conv/halo.rs`, a `KernelDef` (listed in the module's `DEFS`) and entry point in `folo-gpu/src/kernels/<area>.rs`, a `GpuTensor` method if tensor-level | `folo-gpu/src/tests/<area>.rs` against a CPU loop | [GPU.md](GPU.md#adding-a-kernel) |
| change the top-down detector projection | `folo-vision/src/model/blocks.rs`, `folo-core/src/cpu/pyramid.rs`, `folo-gpu/src/kernels/vision/project.rs` and `shaders/project_upcat2x.wgsl` | CPU and GPU module tests, `cargo bench -p folo-gpu --bench project` | [GPU projection](GPU.md#projecting-coarse-detector-features) |
| add a layer | `folo-nn/src/layers/<file>.rs` (`Module`, plus `Forward` for one-in, one-out), re-exported from `layers/mod.rs` and `lib.rs` | `folo-nn/tests/modules.rs` | [NN.md](NN.md) |
| add an optimizer | `folo-nn/src/optim/<name>.rs` (as `sgd.rs`, `adamw.rs`, `musgd.rs`) and `OptimKind` in `optim/mod.rs`; to make it selectable: `Optimizer` / `ResolvedOptimizer` in `folo-api/src/runs.rs`, `OptimizerChoice` in `folo-vision/src/train/config/mod.rs` and the constructor match in `train/optim.rs`, the CLI's value in `folo-cli/src/cli.rs` and its match in `config_of` (`folo-cli/src/train/config.rs`), `train_command` in `folo-server/src/cli.rs`, Studio's `apps/studio/src/lib/api/types.ts`, `apps/studio/src/routes/run/runModel.ts` and `apps/studio/src/routes/runnew/`, Desktop's exhaustive matches in `apps/desktop/src/api/mod.rs`, `apps/desktop/src/api/mock/training.rs`, `apps/desktop/src/screens/runs/mod.rs` and `compare_data.rs`, and `OPTIMIZERS` in `apps/desktop/src/app/forms.rs`; its state tensor names in `folo-nn/src/io/checkpoint.rs`; the optimizer match in `apps/desktop/src/overlays/new_run.rs` | `folo-nn/tests/optim/`; also update the exhaustive optimizer matches in `folo-cli/tests/studio_cli.rs`, `folo-nn/tests/folo_io/` and `folo-nn/tests/gpu/main.rs` | [NN.md](NN.md), [FORMAT.md](FORMAT.md) (`folo.optim`), [MODEL.md](MODEL.md) §8.2 |
| change LoRA fine-tuning | `folo-nn/src/lora/` (`layers.rs`, `adapters.rs`, `target.rs`, `file.rs`), `folo-nn/src/io/checkpoint.rs` for the `lora.*` namespace; the trainer's side in `folo-vision/src/train/lora.rs` and the `lora_*` keys in `train/config/mod.rs` | `folo-nn/tests/lora/`, `folo-nn/tests/gpu/lora.rs`, `folo-vision/tests/train/lora.rs` | [NN.md](NN.md), [MODEL.md](MODEL.md) §8.10, [FORMAT.md](FORMAT.md) |
| change which data a run trains on, or its batches | `folo-data/src/dataset/view.rs` (`DatasetView`, `ClassMap`), `folo-data/src/loader/rect.rs`; the trainer's side in `folo-vision/src/train/view.rs`, `class_weights.rs` and `time_limit.rs` | the tests in those files and `folo-vision/src/train/tests/` (`view.rs`, `rect.rs`, `class_weights.rs`, `time_limit.rs`) | [MODEL.md](MODEL.md) §7.4, §8.6, §8.7, [DATA.md](DATA.md#views-of-a-dataset) |
| add an experiment tracker | a `TrainTracker` in `folo-vision/src/train/trackers/`, its key in `TrackerConfig` and `TrackerSet::build` (`trackers/mod.rs`) | `folo-vision/src/train/trackers/tests.rs` | [Experiment trackers](VISION.md#experiment-trackers) |
| add an augmentation | `folo-data/src/augment/` (the transform, its knob in `AugmentConfig` and `validate`, the chain in `pipeline.rs`); `Augment` in `folo-api/src/runs.rs`, `AugmentConfig` use in `folo-vision/src/train/config/mod.rs`, the flag in `folo-cli/src/cli.rs` and `train/config.rs`, `folo-server/src/cli.rs` | `folo-data/tests/augment.rs`; `train_defaults_match_the_api` in `folo-cli/src/main.rs` | [DATA.md](DATA.md), [API.md](API.md), [CLI.md](CLI.md) |
| add a dataset format | a reader in `folo-data/src/dataset/` (as `yolo.rs`, `coco/`), `Format` and `detect_format` in `dataset/mod.rs`, `check.rs`, `convert/`; `DatasetFormat` in `folo-api/src/datasets.rs`; `FormatArg` in `folo-cli/src/cli/dataset.rs` with `format_of` and `format_name` in `folo-cli/src/dataset/mod.rs`; in folo-server, `data_format` in `index.rs` and `runs/mod.rs`, the `ds.format` match in `index.rs` (its `_ => Yolo` arm would label a new format YOLO) and the format match in `cli.rs`; the `DatasetFormat` match in `server_cli_commands_train_the_servers_config` (`folo-cli/src/train/tests.rs`); for a format that can be written, `TargetFormatArg` in `folo-cli/src/cli/dataset.rs` and its match in `convert` (`folo-cli/src/dataset/mod.rs`); `Label for DatasetFormat` in `apps/desktop/src/api/mod.rs`; Studio's `DatasetFormat` in `apps/studio/src/lib/api/types.ts` | `folo-data/tests/formats.rs` | [DATA.md](DATA.md), [API.md](API.md) |
| change the detector | `folo-vision/src/model/` (`blocks.rs`, `head.rs`, `mod.rs`, `v2/` for FOLO v2-Iso, `quant/` for int8 inference); ONNX graphs mirror `forward` in `export/onnx/blocks.rs` (v1), `export/onnx/v2.rs` (v2) and `export/onnx/v2_convnext.rs` (its ConvNeXt backbone) | `folo-vision/tests/model/` (`v1.rs`, `v2.rs`, `v2_e2e.rs`, `o2o.rs`, `onnx.rs`), `folo-vision/tests/detect/` (`int8.rs`, `int8_v2.rs`); CLI ONNX parity `folo-cli/tests/onnx.rs` | [MODEL.md](MODEL.md) (normative), [VISION.md](VISION.md) |
| change classification or oriented boxes | `folo-vision/src/classify/` and `src/obb/` (each with its training loop in `train.rs`), their files and `FitConfig` in `src/tasks/`, optimizer steps in `src/task_head/step.rs`, ONNX in `src/export/onnx/obb_classify.rs`; the commands in `folo-cli/src/task/{classify,obb,fit}.rs`; datasets and augmentation in `folo-data/src/dataset/{classify,obb}*`; in the browser `folo-wasm/src/tasks/{classify,obb}.rs` | `classify/tests/`, `obb/tests/` and `tests/model/onnx_tasks.rs` in folo-vision; `dataset/{classify,obb}/tests.rs` in folo-data; `folo-wasm/tests/tasks/`, `folo-cli/tests/task_classify_obb.rs` | [Classification](VISION.md#image-classification-classify), [oriented boxes](VISION.md#oriented-boxes-obb), [commands](CLI.md#classification-and-oriented-boxes), [datasets](DATA.md#yolo-obb-rotated-boxes), [files](FORMAT.md#classification-and-oriented-box-metadata-folotask--classify-obb) |
| change object tracking | `folo-vision/src/track/`: the algorithms (`mod.rs`, `botsort.rs`, `ocsort.rs`), masks and keypoints (`tasks.rs`, `smooth.rs`), rotated boxes (`obb.rs`, `turned.rs`), filters, camera motion and appearance | `folo-vision/tests/detect/` (`track_advanced.rs`, `track_skip.rs`, `track_tasks.rs`, `track_thresholds.rs`), `cargo bench -p folo-vision --bench tracking` | [Multi-object tracking](VISION.md#multi-object-tracking) |
| fit a compact Nano box head | `folo-vision/examples/compact_box.rs`, `src/model/head.rs`, `src/train/auto_batch/footprint.rs`, `folo-nn/src/io/meta.rs` | `folo-vision/tests/model/v1.rs`, `folo-vision/src/train/tests/recipe.rs` | [Compact Nano](notes/compact-nano.md) |
| match validation padding to prediction | `folo-vision/src/val/rect.rs`, `src/train/feed.rs`, `folo-cli/src/infer/mod.rs` | `val/rect.rs`, `folo-cli/tests/engine/score.rs` | [Vision](VISION.md#the-predictor), [CLI](CLI.md) |
| predict from borrowed RGB, RGBA, BGR or BGRA frames | `folo-vision/src/predict/view/` (`mod.rs`, `host.rs`, `kernel.rs`), `src/predict/letterbox.rs` | `predict/view/tests.rs`, `folo-vision/tests/detect/borrowed.rs`, `tests/gpu/borrowed.rs`, `cargo bench -p folo-vision --bench ingest` | [Borrowed frames](VISION.md#borrowed-frames) |
| combine several detectors | `folo-vision/src/predict/ensemble/` (`mod.rs`: the models, their classes and the settings; `fuse.rs`: Weighted Boxes Fusion and NMS over the boxes of all models) | `folo-vision/tests/detect/ensemble.rs`, fixture `folo-vision/tests/fixtures/fusion/wbf.json` | [Model ensembles](VISION.md#model-ensembles) |
| fit a single pass to a pixel budget | `folo-vision/src/predict/area.rs`, `src/val/rect.rs`, `folo-data/src/loader/mod.rs` | `predict/area.rs`, `folo-data/tests/loader.rs`, `folo-cli/tests/engine/score.rs` | [Choice of canvas](VISION.md#fitting-one-view-to-a-pixel-budget) |
| select one detector size from RGB | `folo-vision/src/predict/auto_size/`, `src/val/views.rs`, `folo-data/src/loader/canvas.rs`, `bench/sizing/fit.py` | `predict/auto_size/mod.rs`, `folo-data/tests/loader.rs`, `folo-cli/tests/engine/score.rs` | [Single-pass sizing](notes/auto-size.md) |
| change paired image inference | `folo-vision/src/tta/paired.rs` (matching and scoring), `predict/paired.rs`, `val/paired.rs`, `folo-cli/src/infer/` | `folo-vision/tests/detect/tile_tta.rs`, `folo-cli/tests/engine/score.rs` | [Paired views](notes/paired-views.md) |
| adjust box edges after one detector pass | `folo-vision/src/edges/`, `src/val/`, `folo-cli/src/infer/`, `bench/fusion/train_edges.py` | `folo-vision/src/edges/tests.rs`, `src/val/tests.rs`, `folo-cli/tests/engine/score.rs` | [RGB box edges](notes/box-edges.md) |
| change inference presets or device profiling | `folo-api/src/{presets,inference,validation}.rs`, `folo-vision/src/preset/` (`bindings.rs`, `coco.rs`, `resolve.rs`, `profile.rs`, `mod.rs`), `folo-cli/src/cli/infer.rs`, `folo-cli/src/infer/` (`mod.rs`, `predict/`, `profile.rs`), `folo-server/src/{store.rs,store_diag.rs,routes/infer.rs,models/profile.rs,models/eval.rs,models/export.rs,models/weights.rs,real/store.rs,mock/models.rs}`, `folo-mcp/src/{types.rs,proxy.rs,tools/models.rs}`, `folo-wasm/src/{lib.rs,ts_types.rs,detector/{mod,gpu,options,profile,tiled,tta}.rs}`, `folo-ffi/src/postprocess.rs` and `python/folo/_balanced.py` for exported models, `apps/studio/src/lib/{api/{types,client,mock/{server,index}}.ts,inference/{options,browser}.ts}`, `apps/studio/src/routes/playground/{PresetProfile.tsx,predict.ts,playgroundState.ts,session.ts,InferenceOptions.tsx,TimingBar.tsx,Rail.tsx,ImagePanel.tsx,tracking.ts,useCompare.ts,useBatchSession.ts}`, `apps/desktop/src/{api/{mod,http/mod,mock/{backend,presets}}.rs,local.rs,store/mod.rs,app/{playground,playground_batch,playground_compare}.rs,screens/playground/{profile,inference,side,page,compare,batch,batch_export}.rs}` | `folo-api/src/tests.rs`, `folo-vision/tests/detect/presets/` (`mod.rs`, `profile.rs`), `folo-cli/tests/engine/presets.rs`, `folo-server/tests/api/presets.rs`, `folo-cli/tests/mcp/presets.rs`, `folo-wasm/tests/detector/presets.rs`, `folo-wasm/demo/api-check.ts`, `apps/studio/src/routes/playground/presets.test.tsx`, `apps/studio/src/lib/inference/browser.test.ts`, `apps/studio/src/routes/video/beforeAfterEffective.test.tsx`, `apps/desktop/src/screens/playground/profile.rs` | [VISION.md](VISION.md#inference-presets-and-device-profiling-preset), [CLI.md](CLI.md), [API.md](API.md), [MCP.md](MCP.md), [WASM.md](WASM.md), [apps/studio/README.md](../apps/studio/README.md), [apps/desktop/README.md](../apps/desktop/README.md) |
| change prediction with segmentation, pose, oriented-box or classification models on the server and over MCP | `folo-api/src/inference.rs` (response fields), `folo-server/src/tasks/` (`mod.rs` runs the network, `options.rs` checks what a request asks for, `masks.rs`, `obb.rs`), `folo-server/src/engine.rs` (the cache of loaded models), `folo-server/src/routes/infer.rs`, `folo-mcp/src/{types,proxy}.rs`, `folo-mcp/src/tools/models.rs` | `folo-api/src/tests.rs`, `folo-server/tests/real/predict_tasks.rs`, `folo-mcp/src/tools/task_tests.rs` | [API.md](API.md#inference), [MCP.md](MCP.md) |
| change four-view image inference | `folo-vision/src/tta/pyramid.rs` (grouping, scoring and refinement), `tta/pyramid/readout/` (optional score and edge corrections), `tta/paired.rs` (matching and fourth-view decision), `predict/paired.rs`, `val/paired.rs`, `folo-cli/src/infer/` | `folo-vision/tests/detect/tile_tta.rs`, `folo-cli/tests/engine/score.rs` | [Four image views](notes/pyramid-views.md), [learning from four views](notes/pyramid-readout.md), [selective fourth view](notes/pyramid-readout.md#selective-fourth-view), [adaptive pair](notes/pyramid-readout.md#choosing-the-second-view) |
| change World and Omni point forecasts | `folo-world/src/sampler/endpoint.rs`, `folo-omni/src/engine/sampler.rs`, `folo-omni/src/model/dynamics/ode_hoist.rs`, `folo-gpu/src/kernels/vision.rs`, `bench/forecast_controls.py` | `folo-world/tests/model_and_sampler/forecast.rs`, `folo-omni/tests/engine_and_planner/sampler_and_hoist.rs`, `folo-omni/tests/engine_and_planner/twolane_looped_kalman.rs`, `folo-cli/tests/{world,omni}.rs`, `folo-world/benches/endpoint.rs`, `folo-omni/benches/twolane_bench.rs` | [Opposite-noise forecasts](notes/opposite-noise.md) |
| change the learned RGB feedback loop | `folo-world/src/sampler/motion/`, `folo-gpu/src/kernels/vision/`, `folo-gpu/src/shaders/motion_feedback.wgsl` | `folo-world/tests/gpu.rs`, `folo-omni/tests/engine_and_planner/rollout_and_temporal.rs` | [Motion feedback](notes/motion-feedback.md) |
| change semantic segmentation | `folo-vision/src/semseg/` (decoder, loss, mIoU, trainer), `task_head/{encoder,io,step}.rs` for the encoder, files and optimizer steps, `export/onnx/semseg.rs`; masks in `folo-data/src/dataset/semseg.rs`; the commands in `folo-cli/src/task/semseg.rs`; in the browser `folo-wasm/src/tasks/{semseg,paint}.rs` | `folo-vision/src/semseg/{tests,loss_tests}.rs`, `folo-vision/tests/model/task_onnx.rs`, `folo-data/src/dataset/semseg_tests.rs`, `folo-wasm/tests/tasks/semseg.rs`, `folo-cli/tests/task_semseg.rs`; `FOLO_BENCH_SEMSEG=1 cargo bench -p folo-vision --bench loss` | [VISION.md](VISION.md#semantic-segmentation), [CLI.md](CLI.md#semantic-segmentation), [DATA.md](DATA.md#semantic-segmentation-masks), [FORMAT.md](FORMAT.md#semantic-segmentation-metadata), [METRICS.md](METRICS.md#mean-iou) |
| change the world model, latent VAE codec, ODE rollout engine, or MPC planner | `folo-world/src/model/` (`blocks.rs`, `memory.rs`, `delta_memory.rs`, `unet.rs`, `latent.rs`, `dit/`, `sampling.rs`, `value_head.rs`, `mod.rs`), `folo-world/src/vae/` (`config.rs`, `augment.rs`, `model.rs`, `loss.rs`, `io.rs`, `train.rs`), `flow/` (`mod.rs`, `config.rs`, `shortcut.rs`, `meanflow.rs`), `sampler.rs`, `sampler/color.rs`, `sampler/endpoint.rs`, `rollout.rs`, `batched_rollout/` (`mod.rs`, `state.rs`, `helpers.rs`), `planner/` (`mod.rs`, `lanes.rs`, `scoring.rs`, `value_bootstrap.rs`, `exhaustive.rs`, `beam.rs`, `cem.rs`, `mppi.rs`), `io.rs`, `train/` (`config.rs`, `batch.rs`, `latent/`, `source.rs`, `window.rs`, `memory/`, `trainer/`, `value/`), `eval/` (`mod.rs`, `env.rs`, `dataset.rs`, `accum.rs`) | `folo-world/tests/` (`deltanet_meanflow_unipc/`, `dit/`, `model_and_sampler/`, `eval_and_rollout.rs`, `memory/`, `io_and_resume.rs`, `latent_trainer.rs`, `self_forcing_curriculum.rs`, `shortcut_and_df.rs`, `convergence.rs`, `gpu.rs`, `vae/`, `vae_generalization.rs`, `batched_rollout/`, `planner/`, `value_head/`); `cargo check --target wasm32-unknown-unknown -p folo-world`; `cargo bench -p folo-world --bench sampling`, `cargo bench -p folo-world --bench feedback`; `cargo bench -p folo-world --bench rollout`; `cargo bench -p folo-world --bench latent_rollout`; `cargo bench -p folo-world --bench batched_rollout`; `cargo bench -p folo-world --bench planner`; `cargo bench -p folo-world --bench deltanet_ab`; `cargo bench -p folo-world --bench training` | [WORLD.md](WORLD.md) |
| change FOLO-Omni (unified Vision + World model, engines, planner, imagination RL, objective, or trainer) | `folo-omni/src/` (`config.rs`, `io.rs`, `model/`, `engine/` including `adaptive_crop/` and [causal temporal confidence](OMNI.md#strictly-causal-temporal-confidence-accumulation-temporal_confidence), `uncertainty/` including [forecast box refinement](OMNI.md#forecast-box-refinement) and [information-filter Kalman box fusion](OMNI.md#information-filter-temporal-box-fusion-kalman_fusion), `planner/`, `rl/`, `objective/`, `train/` including `train/diagnose.rs`), wire types in `folo-api/src/omni.rs`, 6-axis suite, readiness suite & 1–30s long-horizon memory suite in `folo-bench/src/omni/` (`readiness/`, `long_memory/`), browser wrapper in `folo-wasm/src/omni/` and `folo-wasm/src/omni_js.rs`, CLI in `folo-cli/src/cli/omni.rs` and `folo-cli/src/omni/` (`detect/{mod.rs,adaptive.rs}`, `diagnose.rs`) | `folo-omni/tests/` (`model.rs`, `gpu.rs`, `engine_and_planner/`, `rl/`, `train/`, `trainer_and_rl_perf/`, [`realworld/`](../crates/folo-omni/tests/realworld/)), `folo-bench/tests/` (`omni.rs`, [`omni_suites/`](../crates/folo-bench/tests/omni_suites/)); `cargo check --target wasm32-unknown-unknown -p folo-omni`; `cargo bench -p folo-omni --bench omni_speed`; `cargo bench -p folo-omni --bench twolane_bench`; `cargo run --release --bin omni-arena -- --fast-smoke` (in `folo-examples`) | [OMNI.md](OMNI.md), [BENCH.md](BENCH.md) |
| change RL & agent-generated RL environments | `folo-data/src/world/env/procedural/` (`ProceduralEnvSpec`, `ProceduralEnv`, physics, render), wire types in `folo-api/src/rl.rs`, server service & routes in `folo-server/src/rl/` (`base_models.rs`, `envs.rs`, `generate.rs`, `runs.rs`, `train_exec.rs`, `policies.rs`) and `folo-server/src/routes/rl.rs` (plus `mock/rl/`), CLI in `folo-cli/src/cli/rl.rs` and `folo-cli/src/rl/`, Studio in `apps/studio/src/routes/Rl.tsx`, `apps/studio/src/routes/rl/`, and `apps/studio/src/lib/api/rlTypes.ts`, Desktop in `apps/desktop/src/rl/`, `apps/desktop/src/screens/rl/`, `apps/desktop/src/api/http/rl.rs`, and `apps/desktop/src/api/mock/rl/` | `folo-data/src/world/env/procedural/tests.rs`, `folo-api/src/rl.rs`, `folo-server/tests/rl/`, `apps/studio/src/routes/rl/rl.test.tsx`, `apps/desktop/src/app/rl_tests.rs` | [API.md](API.md#reinforcement-learning--agent-generated-environments-apirl), [OMNI.md](OMNI.md#agent-generated-rl-environments--universal-base-model-rl), [CLI.md](CLI.md#reinforcement-learning-folo-rl) |
| change segmentation or pose | `folo-vision/src/segment/`, `pose/`, `task_head/` (branch, anchor-to-object link, AP, files, `TaskTrainer`), `export/onnx/task.rs`; the commands in `folo-cli/src/task/` and `--task` in `folo-cli/src/cli/task.rs`; labels in `folo-data/src/dataset/{seg,pose,task}.rs`, synthetic data in `folo-data/src/synthetic/{polygons,stick}.rs`; in the browser `folo-wasm/src/tasks/`; reference AP in `bench/parity/task_reference.py` | the `tests.rs` of the three folders, `folo-vision/tests/model/task_onnx.rs`, `folo-wasm/tests/tasks/`, `folo-cli/tests/task_seg_pose.rs` | [VISION.md](VISION.md#instance-segmentation-and-pose), [CLI.md](CLI.md#segmentation-and-pose), [DATA.md](DATA.md#segmentation-and-pose-labels), [FORMAT.md](FORMAT.md#segmentation-and-pose-metadata), [METRICS.md](METRICS.md#mask-and-keypoint-ap) |
| change monocular depth | `folo-vision/src/depth/`, `task_head/{encoder,step}.rs` for the encoder and optimizer steps, `export/onnx/depth.rs`; depth maps, batches and synthetic rooms in `folo-data/src/dataset/depth.rs`; the commands in `folo-cli/src/task/depth.rs`; in the browser `folo-wasm/src/tasks/{depth,paint}.rs` | `folo-vision/src/depth/tests.rs`, `folo-vision/tests/model/depth_onnx.rs`, `folo-data/src/dataset/depth/tests.rs`, `folo-wasm/tests/tasks/depth.rs`, `folo-cli/tests/task_depth.rs` | [VISION.md](VISION.md#monocular-depth), [CLI.md](CLI.md#depth), [DATA.md](DATA.md#depth-maps), [FORMAT.md](FORMAT.md#depth-metadata), [METRICS.md](METRICS.md#depth-metrics) |
| change the loss or assigner | `folo-vision/src/loss/` (`mod.rs`, `assignment.rs`, `terms/`, `device.rs`, `distill/`) and `assign.rs`; the GPU path in `folo-gpu/src/detect/` (`mod.rs`, `aux_loss.rs`) / `distill.rs`, `kernels/detect.rs` (with `detect/candidates.rs`) / `detect_aux.rs` / `distill.rs` and the `det_*` / `tal_*` / `kd_*` / `detect_lanes.wgsl` / `dfl_stats.wgsl` shaders | `folo-gpu/tests/gpu/detect_aux.rs`, `folo-vision/tests/train/` (`assign_loss.rs`, `wave7.rs`, `distill.rs`, `distill_weights.rs`), `folo-vision/tests/gpu/` (`loss.rs`, `loss_math.rs`, `distill.rs`) | [MODEL.md](MODEL.md) §7, §8.9, [VISION.md](VISION.md) |
| pack fused weights | `folo-nn/src/io/lut/` (`mod.rs`, `fast.rs`, `avx2.rs`, `pack.rs`, `fit.rs`), `folo-vision/examples/lut_calibration.rs`, `bench/lut/` | `folo-nn/src/io/lut/{tests,fit_tests}.rs`, `folo-vision/tests/model/v2_frontier_lut1.rs`, `folo-server/src/models/meta.rs` | [Packed detector weights](FORMAT.md#packed-detector-weights) |
| change the `.folo` format | `folo-nn/src/io/` (`safetensors.rs`, `meta.rs`, `file.rs`, `lut/`, `checkpoint.rs`, `checksum.rs`, `export.rs`); the trainer's side in `folo-vision/src/train/` (`checkpoint.rs`, `checksum.rs`) | `folo-nn/tests/folo_io/`, `folo-vision/src/train/{checksum,tests/checksum,tests/damaged_start}.rs` | [FORMAT.md](FORMAT.md), [NN.md](NN.md) |
| add a metric | `folo-vision/src/metrics/` (`Evaluator`), `cocoeval.rs` for COCOeval numbers, `eval/tiny/` (`TinyEvaluator`) and `eval/assign_diag/` (`AssignDiagAccumulator`) for tiny-object metrics and assignment / pre-NMS diagnostics | `folo-vision/tests/detect/metrics_coco.rs`, `folo-vision/src/eval/{tiny,assign_diag}/tests.rs` | [METRICS.md](METRICS.md) |
| add or change a diagnostic plot | `folo-vision/src/plots/` (`curves.rs`, `confusion.rs`, `labels.rs`, `mosaic.rs`, `task_mosaic.rs`; file names and what is written together in `mod.rs`), drawn on `canvas.rs` with the colours in `palette.rs` | `folo-vision/src/plots/tests.rs`, `folo-vision/tests/detect/plots.rs`, `cargo bench -p folo-vision --bench plots` | [Diagnostic plots](VISION.md#diagnostic-plots-plots) |
| add a CLI command | a variant and `Args` in `folo-cli/src/cli.rs` (its help is the `folo describe` output), dispatch in `main.rs` `run`, a module of its own | the name in `describe_covers_every_command` (`main.rs`); `folo-cli/tests/cli.rs` | [CLI.md](CLI.md#adding-a-command) |
| add an HTTP route | the wire type in `folo-api` (a `FEATURE_*` constant in `system.rs` if clients must detect it, listed in `routes/system.rs`); the handler in `folo-server/src/routes/<area>.rs`, wired in `routes/mod.rs` (routes outside `/api` for monitoring, such as `/healthz`, `/readyz` and `/metrics`: `routes/ops.rs`); a `Store` method in `store.rs` with `real/store.rs` and `mock/mod.rs`; `HttpStore` in `folo-mcp/src/proxy.rs` must implement a `Store` method that has no default (for one with a default, forward it there only when MCP needs it); Studio: `apps/studio/src/lib/api/client.ts`, `types.ts`, `mock/`, `share.ts`; Desktop: `apps/desktop/src/api/mod.rs` (including its `pub use folo_api::{…}` re-exports), `http/mod.rs`, `mock/backend.rs`. `folo-client::Client` has generic request methods; upload-protocol changes also touch `folo-client/src/transfer.rs` | `folo-server/tests/api/` | [API.md](API.md) |
| add an SSE run event | a `RunEvent` variant in `folo-api/src/run_events.rs` (`name`, `data_json`, `from_sse`); emit it from `folo-server/src/runs/` and `mock/runs.rs`; the exhaustive matches in `runs/entry.rs` and `folo-cli/src/train/progress.rs`; `RUN_EVENTS` in `apps/studio/src/lib/api/client.ts` and `RunEventMap` in `apps/studio/src/lib/api/types.ts`; `apps/desktop/src/store/live.rs` | `folo-server/tests/api/` (SSE) | [API.md](API.md) |
| add an error code | `c(code, status, exit, meaning)` in `CODES` (`folo-api/src/codes.rs`); raise it with `Error::new(status, code, message).hint(..)` | `folo-cli/tests/codes.rs` fails until it is listed | [API.md](API.md#errors), [CLI.md](CLI.md) |
| add an MCP tool | a `ToolDef` in `TOOLS` (`folo-mcp/src/tools/mod.rs`), its types in `types.rs` or `folo-api`, a match arm in `tools/dispatch.rs`, a handler in `tools/<area>.rs`; `ALL_TOOLS` in `folo-cli/tests/mcp/harness.rs` | `folo-mcp/src/tools/tests.rs` checks the tool count and list stated in README.md, QUICKSTART.md, MCP.md and `llms.txt`; `folo-cli/tests/mcp/` compares `tools/list` with `ALL_TOOLS` | [MCP.md](MCP.md) |
| change the labeling tools or `folo label` | the operations in `folo-mcp/src/label/` (`ops.rs`; `compact.rs` for boxes in pixels of a view; `view.rs` for the drawn view; `hints.rs` for each front end's hints), the tool handlers in `folo-mcp/src/tools/label.rs` and types in `types/label.rs`, the CLI in `folo-cli/src/cli/label.rs` and `folo-cli/src/label/`; a new server filter, provenance check or split strategy in `folo-server/src/label/{images.rs,splits/,export.rs,validate.rs}` and `routes/bench_label.rs`, with a `FEATURE_*` and the fallback in `Labels` (`label/mod.rs`); Studio's video active-learning engine in `apps/studio/src/lib/video/` and screens in `apps/studio/src/routes/VideoActiveLearning.tsx`, `apps/studio/src/routes/video/`, `apps/studio/src/routes/LabelJob.tsx`, and `apps/studio/src/routes/label/` | `folo-mcp/src/tools/label_tests.rs`, `folo-cli/tests/label.rs`, `folo-server/tests/label/`, `apps/studio/src/lib/video/`, `apps/studio/src/routes/label/provenance.test.tsx`, `apps/studio/src/routes/video/videoWorkflow.test.tsx` | [MCP.md](MCP.md), [CLI.md](CLI.md#labeling), [LABELING.md](LABELING.md) |
| change `folo bench`, the benchmark tools or their operations | the calls in `folo-mcp/src/bench/mod.rs` (one per `/api/bench` endpoint, in process or through a server), the operations in `bench/ops.rs` (compact results, a file of predictions, following an entry), hints in `bench/hints.rs`, types in `folo-mcp/src/types/bench.rs`, the tool handlers in `folo-mcp/src/tools/bench.rs`, the CLI in `folo-cli/src/cli/bench.rs` and `folo-cli/src/bench/` | `folo-mcp/src/bench/` unit tests, `folo-mcp/src/tools/bench_tests.rs`, `folo-cli/tests/bench.rs`, `folo-cli/tests/mcp/bench.rs` | [CLI.md](CLI.md#vision-benchmarks), [MCP.md](MCP.md#benchmarks), [BENCH.md](BENCH.md) |
| change local multi-GPU or Colab swarm training | `folo-vision/src/train/swarm.rs` (local SGD and `Exchange`), `folo-vision/src/train/local_swarm/` (`exchange.rs` in-process `LocalExchange`, `mod.rs` `LocalSwarmTrainer`, worker partitioning, shared `RamCache`, per-GPU `auto_batch`), `folo-vision/src/train/device.rs` (`parse_device_list`, `resolve_devices`, hardware adapter discovery), `folo-cli/src/engine.rs` (`init_train_device`) and `folo-cli/src/train/{mod.rs,resume.rs}`, `folo-data/src/{loader/mod.rs,ram_cache.rs}` (shards and shared `RamCache`); for Colab swarms: `folo-cloud/src/colab/` (balance and bootstrap), `folo-server/src/cloud/executor/swarm.rs` and `src/swarm/` (group lifecycle and HTTP exchange) | `folo-vision/src/train/tests/{local_swarm.rs,swarm.rs}`, `folo-vision/src/train/device.rs`, `folo-cli/tests/cli.rs`, `folo-server/tests/cloud/swarm.rs` | [VISION.md](VISION.md#synchronous-local-sgd), [CLI.md](CLI.md), [CLOUD.md](CLOUD.md#train-one-detector-on-a-colab-gpu-swarm) |
| add a cloud provider | a type implementing `Provider` in `folo-cloud`, listed in `providers()` (`lib.rs`); mock offers in `folo-server/src/mock/`; Desktop's demo list in `apps/desktop/src/api/mock/cloud.rs` | the provider id lists asserted in `folo-cloud/src/lib.rs`, `folo-cli/tests/cloud.rs`, `folo-server/tests/api/runs.rs` | [CLOUD.md](CLOUD.md#adding-a-provider) |
| add a labeling agent | a `LabelAgentId` variant with its entries in `ALL`, `as_str` and `display_name` (`folo-api/src/label.rs`); an `Agent` (`folo-server/src/label/agent.rs`) as `claude.rs` / `codex/` / `antigravity/`, added in `label/mod.rs`; `AgentArg` in `folo-cli/src/cli/label.rs` and `folo-cli/src/label/mod.rs`; Desktop's exhaustive `agent_name` in `apps/desktop/src/screens/bench/format.rs`; Studio's `LabelAgentId` in `apps/studio/src/lib/api/types.ts`, `AGENT_NAME` in `apps/studio/src/lib/label.ts` and `DEFAULT_BATCH` in `apps/studio/src/lib/api/mock/label.ts` | `folo-server/tests/label/` (scripted agents) | [LABELING.md](LABELING.md), [API.md](API.md) |
| change the leaderboard chart export | `tools/charts/leaderboard.mjs` for rendering, `tools/charts/export.mjs` for JSON input and `apps/studio/src/routes/Benchmark.tsx` for Studio | `node --test tools/charts/leaderboard.test.mjs`, `cd apps/studio && npm run check && npm test` | [BENCH.md](BENCH.md#export-a-leaderboard-chart) |
| update a published benchmark | `bench/baselines/` for the predictor runs, `tools/charts/` for data and figures, `site/scripts/detectors.ts` and `site/src/detectors.ts` for the interactive comparison | `python -m unittest discover -s bench/baselines`, `node tools/charts/render.mjs --check`, `cd site && npm run check && npm run check:charts && npm run build && npm run check:detectors` | [BENCHMARKS.md](BENCHMARKS.md#charts), [charts README](../tools/charts/README.md) |
| add a benchmark condition | `Condition` and its parameter table in `folo-bench/src/conditions/mod.rs`, `transform.rs`, `catalog.rs`; bump `ENGINE_VERSION` (`lib.rs`); the mock catalogs in `apps/studio/src/lib/api/mock/benchCatalog.ts` and `apps/desktop/src/api/mock_bench/` | `folo-bench/tests/golden.rs`; `conditions/tests.rs` checks BENCH.md's table; update the condition-count and default-plan assertions in `folo-bench/src/plan.rs`, `folo-server/tests/bench/benchmarks.rs`, `apps/studio/src/lib/api/mock/benchLabel.test.ts`, `apps/studio/src/lib/bench/bench.test.ts`, `apps/studio/src/routes/bench/results.test.tsx`, and the ignored `real_server_bench_calls` test in `apps/desktop/src/api/http/tests.rs` | [BENCH.md](BENCH.md) |
| add a Studio screen | `RouteName` and its pattern in `apps/studio/src/lib/router.ts`, a line in `ROUTES` (`apps/studio/src/routes.ts`), `apps/studio/src/routes/<Name>.tsx`; `apps/studio/src/lib/shell/nav.ts` for a top-level entry | `apps/studio/src/routes/<Name>.test.tsx` | [apps/studio/README.md](../apps/studio/README.md), `design/UNIFIED.md` |
| add a Desktop screen | `app_routes!` and `Route::parse` in `apps/desktop/src/app/navigation.rs`, the exhaustive `breadcrumbs` match in `app/chrome.rs`, a module in `apps/desktop/src/screens/` | a `--scenario` state in `apps/desktop/src/scenario.rs` and its screenshot (`apps/desktop/tools/shoot.ps1`) | [apps/desktop/README.md](../apps/desktop/README.md), `design/UNIFIED.md` |
| add a theme | an entry in `themes` of `design/tokens.json` (id, name, mode, description, the colours it overrides); `node design/contrast.mjs` until every check passes; `npm run tokens` in `apps/studio/` (Studio's `tokens.css` / `tokens.ts`, and the data line of `apps/studio/index.html`'s first-paint script); Desktop picks it up through `apps/desktop/build.rs` at the next build | `design/contrast.mjs` checks it; the built-in id lists in `design/contrast.test.mjs`, `apps/studio/src/lib/libDom.test.ts`, `apps/studio/src/routes/settings/settings.test.tsx`, `apps/studio/src/routes/settings/unit.test.ts` and `apps/desktop/src/theme/mod.rs`; `npm run check` fails while the first-paint data is stale and `apps/studio/src/lib/design/design.test.ts` holds it to `tokens.ts`; the rest of Studio's (`apps/studio/src/lib/design/design.test.ts`, `apps/studio/scripts/scripts.test.mjs`) and Desktop's (`apps/desktop/src/theme/`, `app/theme_tests.rs`) theme tests run unchanged | `design/THEMES.md` (the table of built-in themes) |
| add a docs page | `docs/<NAME>.md`, its entry in `NAV` (`site/scripts/config.ts`), the docs table of `docs/HOME.md`, `docs/README.md`, `llms.txt` | `npm run check` in `site/` (links, anchors, images) | [site/README.md](../site/README.md) |
| change the C ABI (`folo-ffi`) | `folo-ffi/include/folo.h` and `folo-ffi/src/` (`lib.rs`, `types.rs`, `ingest.rs`, `results.rs`, `error.rs`, `options.rs`, `detector.rs`, `postprocess.rs` for boxes from another runtime, `task/` for every task but detection, `tracker.rs`, `device.rs`, `export.rs`) | `folo-ffi/tests/ffi/` (`header.rs`, `soundness.rs`, `predict.rs`, `postprocess.rs`, `tasks.rs`, `classify_obb.rs`, `semseg_depth.rs`, `rect.rs`, `trackers.rs`, `tracker_export.rs`, `real_models.rs`) | [FFI.md](FFI.md), [folo-ffi README](../crates/folo-ffi/README.md) |
| change the Python SDK (`python/folo`) | `python/folo/` (`__init__.py`, `types.py`, `maps.py` for class and depth maps, `errors.py`; the native handles: `_ffi.py`, `_images.py`, `_pillow.py`, `_decode.py`, `detector.py`, `tasks.py`, `tracker.py`; `folo.Folo`: `model.py`, `results.py`, `_sources.py`, `_weights.py`, `_draw.py`; the `folo --json` bridge: `_cli.py`, `_video.py`; training: `callbacks.py`, `_training.py`; export formats: `export_formats.py`, `_converters.py`, `_serving.py`, `_templates/`; exported models: `runtimes.py`, `_canvas.py`, `_letterbox.py`, `_select.py`, `_balanced.py`, `_evaluate.py`, `_dataset.py`, `benchmark.py`; video analytics: `solutions/`) and `python/pyproject.toml` | `PYTHONPATH=python python -m unittest discover -s python/tests -p "test_*.py"` (`python/tests/`) | [PYTHON.md](PYTHON.md), [python/README.md](../python/README.md) |

## The engine crates

### folo-core
The tensor engine: `Tensor` is a cheap `Arc` handle over shared storage plus a `Layout`; views do not copy; ops return
`Result` with errors that name the op and both shapes. Kernels sit behind the `Backend` trait, and the CPU backend
(BLIS-style GEMM with 4× K-unrolled `2×16`/`4×16`/`6×16` AVX2/FMA and runtime-dispatched `6×32` AVX-512F twin-column micro-kernels with fused epilogues, im2col-free
convolution, AVX2 + Wasm SIMD128 Winograd F(2×2, 3×3) and F(4×4, 3×3) for 3×3 inference convs, int8 `q8/` inference
convs, AVX2 + Wasm SIMD128 elementwise and depthwise kernels, pure AVX-512F 16-wide elementwise / binary / conditioned AdaGN-FiLM-GELU & LayerNorm kernels (x86-64), plus AVX2 softmax / pooling / upsampling / reduction / transpose
and F16C cast kernels, a two-level TLS + shared buffer cache, a dedicated rayon pool)
is built in. Autograd is define-by-run with dense slot-indexed reverse traversal and `Grads` keyed by tensor id;
`autocast` adds f16 mixed precision on backends that compute in f16.
- **Backend integration contract, in short:** implement `Backend` and register it with `register_backend`; only
  `name` and the memory methods are required, every compute op and fused hook defaults to `NotSupported` so a
  backend grows op by op, and the CPU backend is the reference each GPU kernel is tested against. Full text:
  [CORE.md](CORE.md#backend-integration-contract).
- Determinism, autograd, in-place updates, custom ops and the RNG: [CORE.md](CORE.md).

### folo-gpu
The wgpu backend ([GPU.md](GPU.md)).
- One `GpuContext` per adapter (Vulkan / DX12 / Metal natively; WebGPU in the browser through wasm), with an
  `FxHash`-indexed size-class buffer pool to avoid allocation churn and command batching with compute-pass pipeline
  deduplication, so a forward pass is a few submissions, not hundreds. Natively, full batches are encoded and submitted
  in stream order by two submission threads while the caller goes on. Forward plans (`folo_gpu::ForwardPlans`) record
  an inference call once (a forward, or the whole device side of candidate-first prediction) and replay it as a flat list
  of dispatches over buffers the plan owns, bit-identically, retired when a listed tensor changes; `Predictor` turns
  them on for its model.
- Kernels in WGSL: tiled GEMM (shared-memory tiles, vec4 loads, compact low-occupancy tiles, thin-`M` warp-per-column
  `gemm_thin`, and plain-GEMM split-K) and native 16×16×16 f16 tensor-core cooperative
  matrices, convolution as implicit GEMM (no im2col buffer) with direct depthwise forward/backward and candidate-first
  site kernels, pruned `vec4` contiguous/broadcast elementwise + fused activations, `vec4` strided copies / 32×32
  tiled transpose / branchless `vec4` `f16 ↔ f32` cast, ceiling-division split-K reductions, online softmax (single
  global read for rows `≤ 1024`, register-cached small-`D` columns; 1-barrier 32-wide subgroup reductions natively with
  a portable shared-memory fallback), workgroup-parallel bitonic/selection top-k, value-only inference max pooling,
  native f16 `avg_pool2d` and backward, `2×2` `vec4` upsample, concat, zero-barrier warp-per-row LayerNorm/RMSNorm/AdaLN (`layer_norm_warp_fwd.wgsl` with 256-thread portable fallback), fused gated-residual `norm_res_fwd` (8 buffers) and `gated_res_add` (5 buffers), zero-subgroup WebGPU-portable single-dispatch `adagn_act` (6 buffers) and `qk_rmsnorm_rope2d` (7 buffers), fused detection/distillation losses, and grouped
  Muon / multi-tensor optimizer updates. Each kernel is tested against the CPU reference. f16 storage and compute when
  the adapter supports `shader-f16`, with f32 accumulation.
- `folo_gpu::GpuBackend` implements folo-core's `Backend`: `folo_gpu::init()` registers the default adapter as
  `Device::Gpu(0)`, after which `tensor.to_device(Device::Gpu(0))` keeps data and every op (forward and the gradient
  ops autograd records) on the GPU. It also implements the fused hooks: Conv + bias + activation in the conv epilogue,
  train-mode BatchNorm + activation forward / backward kernels, and in-place optimizer updates. Work is encoded into
  the context's open batch and only waits on readback, so a forward + backward pass is a handful of queue
  submissions. Every dtype is stored (`u8` / `f16` packed into words, `i64` as word pairs); strided views are read in
  place by elementwise ops, copies and matmul.
- A standalone `GpuTensor` over the same kernel layer stays for kernel-level work. Kernel list, layout conventions,
  the backend's op mapping, GEMM tuning notes and benchmarks: [GPU.md](GPU.md).

### folo-nn
Layers and training utilities ([NN.md](NN.md)).
- `Module` trait: `parameters()` / `named_parameters()` / `named_buffers()` (stable, dotted names like
  `backbone.stem.conv.weight`), `train()` / `eval()` mode, a submodule visitor, `to_device()` (in place, identities
  kept; optimizers and EMAs have their own `to_device`); `Forward` adds `forward` for one-in, one-out layers.
- Layers: `Conv2d` (groups, stride, padding, dilation), `BatchNorm2d` (running stats, momentum; fused into the conv
  for inference), `Linear`, `GroupNorm`, `LayerNorm`, `RmsNorm`, `MultiHeadAttention`, `DiffMultiHeadAttention`,
  `ManifoldHyperConnect` (`sinkhorn_birkhoff`), `LoopedStepModulator`, `RoPE2d`, activations (SiLU, GELU, ReLU,
  LeakyReLU, Sigmoid, Hardswish, ...), `MaxPool2d`, `Upsample` (nearest), `Concat`, `Sequential`.
- Init: Kaiming / Xavier uniform / normal, seeded. Optimizers: SGD (momentum, Nesterov, weight decay), AdamW and
  MuSGD (with opt-in `NorMuon` neuron-wise second-moment normalization and `ParamGroup::cautious` sign-agreement masking), with
  parameter groups (no decay for BN, norm/router/lambda weights, and bias) and non-FMA AVX2 CPU vector kernels
  (`optim/simd/`).
  Schedules: warmup + linear, cosine, WSD or cosine-with-restarts decay; EMA of weights.
- `.folo` weight files ([FORMAT.md](FORMAT.md)): a safetensors-compatible layout (u64 header length, JSON header, raw
  little-endian tensor data) with a `__metadata__` block holding the model config, class names and training info, so
  standard safetensors tools can read FOLO weights.

### folo-data
The data pipeline ([DATA.md](DATA.md): formats, augmentation parameters, determinism).
- Formats: YOLO txt (`images/` + `labels/`, `data.yaml`), COCO JSON, and Pascal VOC XML; auto-detected. Dataset statistics (class counts,
  box-size distribution, empty images, broken labels) for Studio and `folo dataset stats`; a line-level checker
  (`check`) for `folo dataset check` and YOLO / COCO conversion (`convert`).
- Image IO through `image` / `zune-jpeg`, and for baseline JPEGs a bit-exact AVX2 decoder of only the visible pixels
  (`src/jpeg/`), decoded straight to `u8` RGB, on several threads for the large images of requests
  (`src/decoder.rs`), and an AVX2 encoder that writes the bytes `image` does
  (`src/jpeg_enc/`). Bit-exact AVX2/FMA SIMD resize, warp, HSV and planar conversion kernels (`src/simd/`). Letterbox
  resize with exact box remapping, `.folo-unfinished` write markers, and an optional process-wide read guard
  (`guard.rs`, used by `folo mcp --confine`).
- Augmentation (all box-aware, seeded): mosaic (4-image), random affine (scale / translate / shear / rotate) and
  perspective, HSV jitter, horizontal flip, mixup, CutMix, box-level copy-paste, photometric/occlusion jitter (blur,
  grayscale, random erasing, red and blue swapped), and per-batch multi-scale sampling. Closing-mosaic turns off mosaic,
  mixup, CutMix, and copy-paste for the last N epochs.
- `DataLoader`: worker threads that decode + augment ahead, a bounded channel, batches as contiguous `NCHW f32`
  (`0..1`) plus targets `[batch_idx, class, cx, cy, w, h]` (normalised). folo-data does not depend on folo-core; the
  trainer wraps the buffers in tensors.
- `dataset::classify` (image folders) and `dataset::obb` (rotated boxes with YOLO-OBB labels) have their own loaders.
  `dataset::semseg` (class masks), `dataset::seg` and `dataset::pose` share the loader in `dataset/task.rs`.
- `synthetic`: procedurally generated shapes datasets (circles / squares / triangles / stars on textured backgrounds,
  random colour, scale, occlusion) for tests, demos and benchmarks with no downloads.

### folo-vision
The detector ([VISION.md](VISION.md) for the implementation, [MODEL.md](MODEL.md) for the normative spec). A CSP-style
backbone, SPPF, C2PSA, a PAN-FPN neck and an anchor-free decoupled head on strides 8 / 16 / 32, per scale
`n/s/m/l/x` (plus FOLO v2-Iso in `model/v2/` with opt-in `v2_plus`, `v2_iou_head`, `LoopedFdrHead`, and
`BirkhoffNeckMix`); `head = "o2o"` adds the NMS-free one-to-one branch. The loss is TAL (with opt-in STAL tiny-object
rescue) + BCE + CIoU/RPIoU + DFL (plus opt-in GO-LSD and distillation in `loss/distill/`), on folo-core ops on the CPU
and as folo-gpu kernels on a GPU. Box ops, NMS, box fusion (`vote`, `dfl`, `sebf`, and exact 2-Wasserstein `w2`), the
optional [DFL-Rank scorer](notes/rank-decoder.md)
(`nms/`, `fusion/`, `fusion/rank/`) and metrics work on plain slices
([METRICS.md](METRICS.md) defines mAP). The `Trainer` runs MODEL.md §8 end to end and reports through docs/API.md's
event types; the `Predictor` evaluates the head candidate-first on both devices; `condense/` (`condense_file`,
`condense_bytes`, `condense_model_file`) slims trained `.folo` checkpoints structurally without a teacher;
`export::onnx` writes an opset-17 graph that mirrors `forward`. `segment/` and `pose/` add mask and keypoint heads to
any detector, `obb/` an angle branch, and `classify/` puts a classification head on the same backbones, each with its
own losses, metrics and trainer. `semseg/` puts a decoder on a detector's backbone and neck that gives every pixel a
class, and `depth/` one that gives every pixel a depth. `plots/` draws the diagnostic images of a run, an evaluation and
a dataset.

### folo-world
Action-conditioned flow-matching world models ([WORLD.md](WORLD.md)), built as a sibling to `folo-vision` (no dependency
on `folo-vision` or any service crate). `FlowWorldModel` (4-level AdaGN UNet, routing eligible GroupNorm/AdaGN blocks through hardware-aware `folo_gpu::group_norm_film_act` during GPU inference) and `DiTWorldModel` (patchified DiT with
opt-in `diff_attn`, `mhc_streams`, and `loop_steps`) provide 2-D RoPE QK-RMSNorm attention (using hardware-aware
`folo_gpu::qk_rmsnorm_rope2d` during GPU inference), sinusoidal flow-time (`t`) and context-noise
(`tau`) conditioning, discrete/continuous action encoders, Rectified-Flow x1-residual output, optional ConvGRU
`SpatialMemoryCell` or DeltaNet `DeltaMemoryCell` recurrent bottleneck memory, optional symlog reward & done heads, and
optional activation checkpointing. `FlowObjective` implements Linear Rectified Flow with
logit-normal time sampling, context noise augmentation, CFG action dropout, shortcut distillation, and Split-MeanFlow interval-splitting consistency. `sampler` (Euler / UniPc2 / Midpoint / Heun) and
`RolloutEngine` run zero-upload GPU inference compiled into `folo_gpu::ForwardPlans::run_many` with O(1) counterfactual
state branching (including recurrent memory state); the inference & byte-loading path compiles cleanly to
`wasm32-unknown-unknown`. `WorldTrainer` (native) trains with WSD + `PC-PEMA` + AMP/`GradScaler`, optional multi-step
truncated BPTT (`bptt_steps`), and bit-exact `.folo` (`TaskKind::World`) checkpoint resume; `WorldEvaluator` scores
horizon, counterfactual ACS, entity tracking, and reward/done metrics.

### folo-omni
Unified Vision + World models ([OMNI.md](OMNI.md)): `FoloOmniModel` and `LatentOmniModel`, coupling `folo-vision` detection with
`folo-world` Rectified Flow dynamics inside a single pure GroupNorm + SiLU architecture (`wasm32`-clean, no service
dependencies). A shared `OmniPerceptionEncoder` + `OmniNeck` (`SPD-P2 -> P3`) feeds `OmniDetectHead` (`HeadOutputV2`,
optional `iou_head` and `PeakSuppress` O2O) and the zero-init Vision → World `ObjectPriorInjector` into the 4-level
AdaGN + 2-D RoPE `OmniDynamicsCore` (with opt-in `DiffBottleneckAttnBlock`, hardware-aware `folo_gpu::group_norm_film_act` /
`folo_gpu::qk_rmsnorm_rope2d` GPU inference, `SpatialMemoryCell`, and object-grounded `OmniRewardDoneHead`). In
the reverse direction, `FuturePyramidAdapter` projects the dynamics bottleneck into a 3-scale `FuturePyramid` decoded
by `OmniDetectHead` or blended into current neck features through the zero-init `PredictiveFusionGate` (with opt-in
`bridge_loops` equilibrium relaxation and `BridgeStepModulator`). Implements
`folo_world::WorldModel` for drop-in `RolloutEngine` interop and serialises to unified `.folo` (`folo.task = "omni"`)
containers. On top of the models, `engine/` provides `OmniRolloutEngine` (once-per-step perception extraction, two-lane
GPU opposite-noise execution, compiled into cached `folo_gpu::ForwardPlans::run_many` plans), `TemporalDetectEngine`
(GPU-plan-compiled streaming prior-fused detection with `set_emit_anticipated(false)` fast path,
O(1)-forked `anticipate`, and opt-in `cut_guard` auto-reset via `StreamCutGuard`), `OmniReflexRunner` (zero-dynamics
60+ Hz System-1 reflex runner with opt-in `StreamCutGuard` and `observe_external_frame`), `BatchedOmniRolloutEngine`
(`B`-branch counterfactual rollouts with on-device `select_branches`, 100% plan replays, and single-pass batched
`FuturePyramid` detection decoding), `detect_image_tta` (multi-scale centered-crop & horizontal-flip Test-Time
Augmentation with crop-visibility-aware Weighted Box Fusion), `diverse_rollout` (`sample_diverse_noise`,
`sample_diverse_futures` for variance-reduced `Antithetic` / `Orthogonal` / `AntitheticOrthogonal` multi-future
ensembles), and `venue_adapt/` (unsupervised photometric LUT calibration and GroupNorm-affine test-time adaptation),
`uncertainty/` provides DFL edge-spread calibration, forecast box refinement, and Information-Filter Kalman temporal
box fusion (`kalman_fusion`), `planner/` implements `OmniPlanner` and `ObjectAwareBranchScorer` for
Object-Aware and TD-MPC2 Policy-Guided GPU MPC (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi` with opt-in QMC Halton
action sampling, zero-shot goal switching, and optional `WorldValueHead` or `OmniActorCritic` terminal bootstrapping), `rl/` implements native DreamerV3/TD-MPC2 imagination
Actor-Critic RL (`OmniRlTrainer` and Dyna collection), direct fitting from recorded motion and rewards
(`OmniActorCritic::fit_from_motion`), and `.folo` `folo.task = "omni-rl"` persistence,
and `train/` implements pixel-space and latent-space (`WorldVae`) `OmniTrainer` with `OmniObjectiveConfig::sota()`,
interleaved static-image co-training (`with_aux_vision_dataset`), `freeze_encoder_epochs`, differential LR scales,
composite `val_psnr_1step + val_map50` checkpoint selection (`OmniBestMetric`), and fast batched GPU validation.

### folo-bench
Vision benchmarks ([BENCH.md](BENCH.md)): a pure library (no files, no server types) that folo-server's `/api/bench`
builds on.
- `conditions`: the twelve stress conditions (`Condition`, ids as in the catalog), each a deterministic, size-keeping
  change at severities 1 to 5, with pixel sizes given at a 640 px long side and scaled with the image; `apply` makes a
  variant (only `distance` moves the true boxes), `render` goes from an image file (decoded as datasets are,
  `folo_data::decode`) to the canonical quality-95 JPEG.
- Pixels touch only IEEE basic operations (the sRGB curve and Gaussian weights come from tables built without libm;
  `pixels.rs` runs register-tiled `u8` separable/sparse convolution and vertical resampling passes with a fused haze
  epilogue, and `low_light` uses 256-entry linear-gain and noise-σ lookup tables) and noise is seeded per row, so a
  variant has the same bytes on every machine and thread count: `tests/golden.rs` pins a digest of every condition,
  two canonical JPEGs and a score, on the Linux and Windows CI runners. `ENGINE_VERSION` names what the crate computes
  and goes into every benchmark's fingerprint; a change the golden tests catch is a bump.
- `plan`: the catalog, the default plan, `check_plan` (docs/API.md's rules) and `variants`. `score`: every number of
  BENCH.md's *Definitions* from plain per-image truths and detections, returned as the `folo_api` wire types. Headline
  AP uses chunked parallel `folo-vision` `Evaluator` (with chunked parallel `CocoEval` for `map75` and the size
  buckets), while calibration, localization, self-labeling and per-image outcomes use class-indexed per-image matching
  in `score.rs`; the 200-resample bootstrap interval (`score/bootstrap.rs`) precomputes per-image greedy matching once
  in parallel, then weighs the detections for eight seeded resamples per pass and computes all ten IoU thresholds' AP
  together, reproducing `Evaluator`'s `mAP@0.5:0.95` bit-identically. It overlaps with the `CocoEval` report.
- `world`: pure in-memory, zero-`libm` 4-axis world-model benchmark suite (`WORLD_BENCH_ENGINE_VERSION`,
  `WorldEntry`, `WorldBenchConfig`, `evaluate_world_entry`, `evaluate_world_suite`, `WorldBenchReport` with
  deterministic 128-bit `fingerprint()`) over `folo-data::world`'s deterministic synthetic environments (`arena`,
  `breakout`, `drive`).
- `omni`: pure in-memory, zero-`libm` 6-axis unified Vision-World benchmark suite (`OMNI_BENCH_ENGINE_VERSION`,
  `OmniEntry`, `OmniBenchConfig`, `OmniStressCondition`, `apply_stress`, `evaluate_omni_entry`, `OmniOracleEntry`,
  `CopyLastOmniEntry`, `StatelessOracleVisionEntry`), producing fingerprinted `folo_api::OmniEvalReport`s across clean
  detection, temporal stress/occlusion recovery, anticipatory future forecasting, world fidelity + Pixel/Object ACS +
  entity tracking + reward/done, speed, and optional closed-loop MPC, plus `omni::readiness`
  (`OMNI_READINESS_ENGINE_VERSION`, `OmniReadinessConfig`, `DetectorKalmanTrackerEntry`, `evaluate_omni_readiness`,
  `folo_api::OmniRealWorldScorecard`) probing lighting shifts, sustained blackouts, frames-only passive streams,
  scene cuts, paired multi-resolution scaling, and head-to-head comparison against a Kalman detector+tracker, and
  `omni::long_memory` (`LONG_MEMORY_BENCH_VERSION`, `LongMemoryConfig`, `LongMemoryEntry`, `evaluate_long_memory`,
  `OmniEntryLongMemoryAdapter`, and 3 reference baselines) for 1, 5, 10, and 30 second anti-shortcut occlusion retention
  curves.

### folo-wasm
FOLO in the browser ([WASM.md](WASM.md): JS API, build and limits). `crates/folo-wasm` (wasm-bindgen) loads `.folo`
files from bytes and runs `folo_vision::Predictor`, `folo_vision::segment`, `folo_vision::pose`, `folo_vision::obb`,
`folo_vision::classify`, `folo_vision::semseg`, `folo_vision::depth`, `folo_vision::track::MultiObjectTracker`,
`folo_world::RolloutEngine` (`world::WorldRuntime`), and `folo_omni` (`omni::OmniRuntime`, exposed to JS as `FoloOmni`) on
WebGPU (folo-gpu's browser backend, async device creation, candidate-compacted async readback via
`Tensor::detect_candidates`, and batched async world/Omni frame/reward/done readback via `download_many_async`) or on
folo-core's CPU kernels compiled to wasm (single-threaded, built with SIMD128, including direct SIMD128
RGBA→planar-`f32` letterboxing in `src/simd/` and candidate-first decode). `FoloDetector.detect` resolves to
`/api/predict`'s response shape plus the backend, `FoloWorld.step` resolves to tight RGBA `Uint8Array` frames (plus
optional shadow environment frames for Real vs Model split-screen), and `FoloOmni` adds browser temporal detection,
rollouts, anticipation, and MPC planning, so Studio and web pages can run detection, world models, and Omni in the
browser. `scripts/build-wasm.sh` builds it into `apps/studio/public/folo-wasm/`.

### folo-ffi
Versioned, panic-safe native C99/C++ ABI shared library ([FFI.md](FFI.md): `include/folo.h`, ownership rules, JSON
schemas and C example). `crates/folo-ffi` compiles as `cdylib` + `rlib` with zero CPython or external ML framework
linker dependencies, wrapping `folo_vision::Predictor`, `folo_vision::preset` profiling, the instance segmentation,
pose, classification, oriented-box, semantic segmentation and depth models, `folo_vision::MultiObjectTracker`
(ByteTrack, BoT-SORT, OC-SORT), `folo_gpu` device discovery/registration, and `.folo`/ONNX export behind
`catch_unwind` FFI guards, thread-local errors, and thread-safe opaque handle registries (`FoloDetector`,
`FoloSegmentModel`, `FoloPoseModel`, `FoloClassifyModel`, `FoloObbModel`, `FoloSemsegModel`, `FoloDepthModel`,
`FoloTracker`). RGB, RGBA, BGR and BGRA frames are read in place.

## The service crates
How they fit together, with the server's internals: [SERVER.md](SERVER.md).

### folo-api
The request and response types of [API.md](API.md), a dependency-light crate (serde and serde_json, with schemars
behind its `schema` feature for the MCP tool schemas) that folo-server, folo-cli, folo-mcp, folo-vision (its run
events) and FOLO Desktop share. `codes::CODES` lists every error code with its HTTP status and the CLI's exit code.

### folo-server
axum + tokio, implementing [API.md](API.md): datasets, models, training runs with live SSE metrics, inference, cloud
compute, agent labeling, vision benchmarks, world models (`/api/world/*`: episode datasets, training runs with SSE,
checkpoints, evaluation, interactive rollout sessions and bounded Omni policy experiments), and reinforcement learning
with agent-generated procedural environments (`/api/rl/*`, using `folo-omni` for universal base-model RL and policy
training). The real store's `world/rl/` worker fits a pixel world, freezes it for actor-critic training and tests the
policy in held-out simulations. Studio and Desktop request snapshots through the same API.
Handlers sit on a `Store` trait: `MockStore` for `--mock`, `RealStore`
for the engine, and folo-mcp's HTTP-backed store. The real store trains with folo-vision's `Trainer` on one background
worker thread (a FIFO queue, one run at a time), fans the trainer's events out to SSE subscribers through a per-run
broadcast channel and persists each run under `<data dir>/runs/<id>/`. `folo serve` runs it and serves the built
Studio; `folo serve --mock` serves realistic synthetic data for UI work before or without a trained model.
Internals, the data dir, cloud compute, labeling and benchmarks: [SERVER.md](SERVER.md).

### folo-client
The blocking HTTP client of [API.md](API.md), with uploads and downloads in parts (`transfer`). It knows nothing about
individual routes. `folo mcp --server` (through `proxy::HttpStore`) and the cloud control plane (talking to a worker)
use it.

### folo-cloud
Cloud compute providers behind one trait ([CLOUD.md](CLOUD.md)): `Provider` (check credentials, list offers, launch,
look up, find by name, terminate), with `RunPod` (pods rented per run and started with a bootstrap script), `Colab`
(Google Colab API GPU runtimes and paid GPU swarms), `Gcp` (Google Cloud Compute Engine GPU VMs with native TLS and
Spot support), and `Remote` (a FOLO server that already runs). `providers()` lists them. The control plane that uses
them is `folo_server::cloud`.

### folo-mcp
`folo mcp` ([MCP.md](MCP.md)): an MCP server over stdio on the official `rmcp` SDK, with 57 tools covering datasets and
curation (`audit_dataset`, `merge_datasets`, `filter_dataset`, `dataset_export`), training, runs, validation,
prediction, device profiling (`profile_model`), export, cloud compute, labeling, benchmarks, world models (9 world tools
plus `folo://world/*` resources), and FOLO-Omni inspection (`inspect_omni_model`, `check_omni_dataset_compat`), plus
`folo://` resources and prompts. It sits on the same `Store`
trait as the HTTP handlers: the embedded `RealStore` / `MockStore`, or `proxy::HttpStore`, which forwards to a running
`folo serve` (`--server`).

### folo-cli
The `folo` binary ([CLI.md](CLI.md)): `serve`, `describe`, `doctor`, `train`, `stop`, `val`, `predict`, `profile`, `export`,
`quantize`, `bench`, `dataset check|stats|synth|convert|split|merge|filter|export`, `weights list|pull|tables|soup|condense`, `cloud`,
`label`, `world` (`envs|synth|stats|check|pack|split|import|vae|train|eval|bench|rollout|plan|export|inspect`), `omni`
(`synth|train|rl-train|rl-fit|detect|diagnose|rollout|plan|bench|readiness|export`), `rl`
(`agents|base-models|register|envs|generate|train|runs|stop|policies`), and `mcp` (Model Context Protocol server over
stdio so agents can train and run models); `bench` and `label` run folo-mcp's benchmark and labeling operations. Every
command takes
`--json` (one JSON object per line on stdout, human text on stderr; `folo mcp` keeps stdout for the protocol, also
with `--json`) and uses stable exit codes. `cli.rs` is the clap tree and `main.rs` dispatches. Most commands have a
module of their own; `val`, `predict`, `profile` and `export` share `infer/`, `dataset` is `dataset/`, `stop` shares
`train/`, and `weights`, `label`, `bench`, `world`, `omni`, and `rl` are folders (`src/weights/`, `src/label/`,
`src/bench/`, `src/world/`, `src/omni/`, `src/rl/`).
`task/` has the models other than detectors (`train --task segment|pose|classify|obb|depth`): `train`, `val`, `predict`,
`export` and `describe` ask it first, and go on with the detector when the run or the `.folo` file is not one of its
tasks.

### folo-test-support
This dev-dependency provides `FixtureRng` for reproducible GPU, raster and detection fixtures.
`TestDir` and `TestFile` keep test data under `FOLO_TEST_TMP`. `ChildGuard` stops spawned processes so
the scratch files can be removed even if a test fails ([CI.md](CI.md#test-temp-dirs)).

## Front ends

Studio and Desktop share the [wordmark and section icons](../design/README.md#logo-and-navigation).
Their Workspace group has Overview, Datasets, Runs and Models. Tools has Benchmarks, Playground, Labeling,
World Models and RL. Labeling opens with `G L` in Studio or `Ctrl+7` in Desktop (RL opens with `G E` or `Ctrl+9`). On phones Labeling stays under
Datasets. Playground, World Models and RL share a phone tab with links to the sections the server supports.
Search, keyboard shortcuts and a Dark → Light → System switch sit in the apps' title bars.
Studio offers the sidebar command and its `[` shortcut only while the sidebar is on screen.
In the phone layout, the bottom tab bar takes its place.

### FOLO Studio
`apps/studio/`: TypeScript + Vite on fw, FOLO's own UI framework (`apps/studio/framework/`: JSX compiled at build time into
deduplicated cloned DOM templates with fine-grained signals, keyed list reconciliation, tree-order effect flushing
without per-job path allocations, and scoped CSS; it replaced Svelte 5), a custom design system (tokens, components)
and no UI kit.
With Save-Data enabled, Studio loads screens on navigation and skips speculative requests for other screens.
It talks only to [API.md](API.md); `apps/studio/src/lib/api/` holds the typed client and a dev mock, `apps/studio/src/routes/` the
screens. Each route has its own chunk, with separate shared chunks for video tools and benchmark dialogs.
List screens use one responsive DOM tree and the shell loads `CommandPalette` on demand.
Key UX and performance features include `G`-chord navigation and `?` keyboard shortcuts (plus `1`–`4`/`B`
in Compare, `1`–`9` quick classes and 200-step undo/redo in Labeling, arrow keys and Home/End for the visible RL
base models, and modal/popover focus return with ARIA live
regions), URL-synced list views and filters, guided setup in `overview/GettingStarted.tsx`, interactive Dataset
class-balance chips with windowed grid preloading and
decode cancellation, persisted Run chart smoothing/log-Y with synced crosshair, CSV/JSON table exports for Models and
Benchmarks, Web Worker external benchmark prediction parsing, Playground zoom/pan with quick JSON copy, and a Settings
diagnostics panel with live ping latency and sanitized report copy. The dataset image grid keeps a visible,
focused image in view when the window resizes. If you scroll past that image, resizing leaves your scroll position alone.
While an input method is composing text,
the command palette leaves arrow keys, Enter and Ctrl/Cmd+K to the input method. See [apps/studio/README.md](../apps/studio/README.md).

### FOLO Desktop
`apps/desktop/`: a native Rust app on folo-ui, its own UI framework (below), with the same design language and main
screens as Studio (Overview, Datasets, Runs, Models, Benchmarks, Playground, Agent Labeling, World Models, RL and Settings).
Both compare runs, trained models and benchmark entries and support importing external predictions.
On Desktop, a Runs table taller than the viewport keeps every row in the focus order. It builds the cells
and requests missing trend history when a row enters the visible area. Short tables use a single layout pass.
Trained model comparison (`apps/studio/src/routes/modelCompare/` and `apps/desktop/src/screens/models/compare/`) combines
saved model metrics with per-class AP from each model's `/eval` report. Both apps check dataset revisions before and
after evaluation. They show AP differences only for the same revision, split and image count. Desktop talks to
a local `folo serve` over the same API
(it can spawn one), so the engine and the UI stay decoupled, and Settings provides a direct Studio handoff alongside a
themes-folder shortcut and saved server URL. Keyboard navigation covers `Ctrl+K` palette, `Ctrl+1–9` screens (`Ctrl+5`
Benchmarks, `Ctrl+6` Playground, `Ctrl+7` Agent Labeling, `Ctrl+8` World Models, `Ctrl+9` RL), `Ctrl+,` Settings, `Ctrl+B` manual sidebar collapse, and `Alt+←/→` back/forward.
The Desktop command palette opens with the first 48 entries. Typing searches the full list, including
themes, and shows up to 40 matches. Ranking counts characters consistently across UTF-8 names.
When lists refresh, a selected run, model, dataset, benchmark or labeling job stays selected by ID
even if another result has the same name.
The dataset grid shows **Test** only for datasets with test images. If that split disappears when you switch
datasets or refresh the current one, the split selector falls back to **All**.
Screen capabilities include dataset sorting, image search and clickable class bars, the image inspector (`B`/`L` box
and label toggles, click-to-zoom, and Try in Playground), run throughput charts with loss smooth/log-y toggles,
sortable per-class model metrics with export progress guards, and searchable/filterable Benchmarks with plan severity
chips, leaderboard sorting/baseline pinning, and an entry image inspector. Its Playground can also run a model in
process ("Run on: Local GPU / Local CPU"): it fetches the f16 weights from `GET /api/models/{id}/weights` (revalidated
by ETag) and runs folo-vision's `Predictor` on folo-gpu or the CPU. Its Benchmarks screens use `folo-bench` only in the
built-in demo, to grade its fixtures as the server would. It is a separate cargo workspace (the app and folo-ui) so the
main workspace does not build the UI. See [apps/desktop/README.md](../apps/desktop/README.md).

### folo-ui — FOLO Desktop's UI framework
`apps/desktop/ui` (crate `folo-ui`, a member of the desktop workspace; design record
[ui/DESIGN.md](../apps/desktop/ui/DESIGN.md), how to work on it [ui/README.md](../apps/desktop/ui/README.md)). Its
public API is GPUI 0.2.2's for exactly the subset the app uses (same names, signatures and behaviour, re-exported flat
from the crate root), so the app reads as it did on GPUI; the engine under it is its own. Layers, bottom up:
platform, raster (the renderer), text, the app runtime, the window, the elements and styles.
- Runtime (`app/`): one UI thread; `App` in an `Rc<RefCell<…>>` holds entities, globals, observers and the effect
  queue, flushed after every platform callback. Tasks are `async-task` runnables on the platform's dispatcher, so an
  idle app has no timer and no thread awake.
- Window (`window/`): a frame renders the root view, lays the elements out with taffy (pinned to the version and the
  style mapping GPUI used, so every box lands where it did, reusing unchanged subtrees from a compact `SmallVec`-backed
  `LayoutTree`), prepaints (bounds, precomputed hitbox bounds, scroll offsets, deferred draws, the tooltip), paints a
  `Scene` and dispatches input through the hitboxes and the key-context tree. Steady frames intern `GlobalElementId`
  `Arc`s across two generations, reuse resolved `Interactivity` styles across layout/prepaint/paint, cull off-screen
  quads/text/hitboxes early, pool `UniformList` scratch buffers, re-fade `with_opacity_animation` opacity groups
  without re-running layout/paint, and skip redraws on clamped wheel input. A window draws only when something made it
  dirty, at most once per display refresh; while nothing changes nothing runs.
- Renderer (`raster/`): the scene (quads, shadows, glyph and SVG sprites, images, paths, underlines, each with its
  clip) is binned into 64 px tiles; each tile's ordered primitives are hashed, cut at the topmost opaque cover, and
  only tiles whose hash changed are rasterized (with unboxed dirty-tile prep, single-thread tile fast paths, stepped
  MSAA edges, vectorized `fill_span` including NEON, fast opaque image resampling, SIMD RGB blit, and precomputed SVG
  axis transforms), on the calling thread or on the renderer's own small pool (not rayon's, which belongs to the
  engine). Coverage formulas are GPUI's; blending is 8-bit source-over in gamma space as GPUI's DX11 renderer did.
  Rendering frame A then B into one buffer gives the same bytes as B into a fresh one, for every thread count (tested
  on random scenes). Caches (shadows, paths, resampled images, glyph masks) use borrowed lookup keys, throttled idle
  sweeps, and byte bounds. Large color resizes share the pool across rows. Exact copies and grayscale jobs
  can run in parallel across images. Clipped images keep the full image's sampling origin so scrolling
  cannot shift the colors of pixels that stay in view. Frame and raster benchmarks report warm-up-excluded
  p50/p95 timings. No GPU device, swap
  chain or shader: the GPU stays with training and inference.
- Text (`text/`): line layout, wrapping, truncation and glyph mask lookup with GPUI's rules (using borrowed cache keys
  and steady-state fast paths that avoid per-call allocations), a per-window line layout cache, pre-resolved text-style
  stacks, and shared static default `FontFeatures`; glyphs from DirectWrite on Windows (as GPUI used it: same masks,
  subpixel variants, contrast and gamma) and from cosmic-text elsewhere and in deterministic tests (feature
  `portable-text`).
- Platforms (`platform/`): Win32 (own window class and message loop, custom title bar through `WM_NCCALCSIZE` /
  `WM_NCHITTEST`, IME, clipboard, file dialogs, per-monitor DPI, presenting damage rectangles with GDI); winit +
  softbuffer on Linux and macOS (also built on Windows with feature `winit`); headless, driven by `HeadlessApp` (fake
  clock, synthetic input, a framebuffer to read back), which the tests and `folo-desktop --shot <png>` use. Windows is
  where it runs; Linux runs the headless tests in CI; macOS is type-checked (`apps/desktop/tools/cross-check.sh`).

## Agent-first design
- Machine-readable everything: `--json`, JSON Schemas for configs, `folo describe` prints the CLI surface as JSON.
- `folo mcp` (crate `folo-mcp`, on the official `rmcp` SDK) is an MCP server over stdio with 57 tools covering datasets
  and curation, training, runs, validation, prediction, device profiling (`profile_model`), export, cloud compute,
  labeling, benchmarks, world models, and Omni inspection, plus `folo://` resources and prompts ([MCP.md](MCP.md)). It sits on
  the same `Store` trait as the HTTP handlers: the embedded `RealStore` / `MockStore`, or an HTTP-backed store that
  forwards to a running `folo serve` (`--server`). Tool schemas come from the `folo-api` types through schemars (the
  crate's `schema` feature), so they match the HTTP API.
- Errors carry a stable `code`, a human message and a hint.
- `llms.txt` at the repo root summarises the project for agents.
