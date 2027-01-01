# folo-server

The HTTP + SSE server behind FOLO Studio: it implements the contract of [docs/API.md](../../docs/API.md) on axum and
serves the built Studio. Handlers sit on the `Store` trait, with two implementations: `RealStore` (datasets on disk,
training runs, models, inference, cloud runs, agent labeling and vision benchmarks on the FOLO engine) and
`MockStore` (deterministic synthetic data). It depends on folo-api (the wire types), folo-core, folo-gpu, folo-nn,
folo-data, folo-vision, folo-world and folo-omni (the engine), folo-bench (benchmark conditions and scores), folo-cloud (cloud providers)
and folo-client (to reach cloud workers). folo-cli (`folo serve`, `folo cloud`) and folo-mcp (`folo mcp`) depend on
it.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | `Server` (the router and its middleware: token, origin, `Host`, CORS, compression, logging; `serve` and `serve_tls`), `Options`, `WebSource` |
| `src/request_id.rs` | `X-Request-Id`: keeps a caller's valid id or makes one, for every response and the request's log lines |
| `src/metrics.rs` | Request counters by method, route template and status, active runs of the store, and the Prometheus text of `GET /metrics` |
| `src/tls.rs` | Native TLS (`rustls` + `aws-lc-rs`): `TlsConfig` upfront PEM cert/key validation and the HTTPS accept + graceful drain loop (`serve_tls`) |
| `src/routes/` | The `/api` router (`mod.rs`: `api()`, `blocking()`, `/uploads*`, `/cloud/*`, shared `ETag`/SSE helpers, `OriginalUri` in `404`/`405` fallbacks), `large.rs` (serializes answers and compresses large ones on the blocking pool), and handler files grouped by area: `system.rs` (`Preparation`, health, system, throughput, benchmark probes), `assets.rs` (datasets + `serve_image` with strong `ETag` / `304` / `412`, models, weights downloads + shared `serve_weights`), `infer.rs` (`POST /api/models/{id}/profile`, `POST /api/val`, `POST /api/predict`, `/api/predict/stream`), `runs.rs` (runs + `/runs/estimate` + SSE lag resync), `bench_label.rs` (agent labeling + vision benchmarks), `world.rs` (`/api/world/*`: envs, datasets, runs + SSE, models, sessions and RL Lab), `rl.rs` (`/api/rl/*`: agents, base models, procedural envs, agent env generation, RL runs + SSE, policies), and `ops.rs` (`/healthz`, `/readyz` and `/metrics`, outside `/api`) |
| `src/store.rs`, `src/store_diag.rs`, `src/store_tests.rs` | The `Store` trait (everything a handler can ask, with `501 not_implemented` defaults for optional parts), validation diagnostics, calibrated per-class threshold / prediction workload / `folo2` architecture helpers, independent ONNX dynamic-axis helpers, and pre-serialized `SseFrame` payloads |
| `src/real/` | `RealStore`: `mod.rs` (the struct, `open_with_cloud`, parallel startup indexing, the data dir layout), `store.rs` (its `Store` impl), `datasets.rs`, `registry.rs` (`datasets.json` + stat-validated cache), `thumbs.rs` (bounded LRU thumbnail cache), `deletion.rs`, `training.rs`, `models.rs`, `uploads.rs`, `gpu_idle.rs`, `tests.rs` |
| `src/mock/` | `MockStore`: `mod.rs` (`MockStore`, `MockTensorCores`, its `Store` impl), `seed.rs` (seeded catalog, throughput table, estimates, probes), `runs.rs` (simulated runs, ticker, queue), `curve.rs` (metric curves, arch specs), `datasets.rs` (scenes + procedural datasets), `models.rs` (static models, detections, val, weights), `cloud.rs` (`MockCloud`, simulated cloud runs), `world/` (`MockWorlds`, seeded world datasets/runs/models + live interactive env sessions), `rl/` (`MockRl`, mock agents, base models, generated procedural envs, simulated RL runs + SSE, mock policies) |
| `src/runs/` | The real store's training runs: `mod.rs`, `queue.rs` (FIFO queue, worker thread), `train.rs` (one run on the trainer), `entry.rs` (a run's record and event sink), `history.rs` (typed incremental `metrics.jsonl` cache), `logs.rs` (`/logs` pages through a bounded index of line positions), `follow.rs` (reading an append-only file on from where the last read stopped), `registry.rs`, `resume.rs`, `tests.rs` |
| `src/swarm/` | Private Colab worker protocol. `mod.rs` owns single-job assignments and HTTP routes, `mailbox.rs` holds a pending block on a follower, `reduce.rs` averages and broadcasts on the leader. |
| `src/cloud/executor/swarm.rs` | Provisions a paid Colab group, assigns ranks and releases all its instances. `tests/cloud/swarm.rs` exercises the lifecycle over loopback. |
| `src/cloud/` | The cloud control plane (docs/CLOUD.md): `Cloud` in `mod.rs`, `background.rs` (threads that shutdown waits for with a deadline and without polling), `connections.rs`, `ledger.rs`, `reaper.rs`, `worker.rs`, `state.rs`, `files.rs`, `world.rs` (cloud GPU world training), and `executor/` (a cloud run's thread: `mod.rs`, `launch.rs`, `sync.rs`, `train.rs`, `mirror.rs`, `swarm.rs`) |
| `src/label/` | Agent labeling: `Labeler` in `mod.rs`, the `Agent` trait (`agent.rs`), `ask.rs` (one batch's calls: two at most, usage kept whatever the outcome), `faults.rs` (passing faults and limits in a CLI's failure), `claude.rs`, `codex/` (`mod.rs`, `catalog.rs`, `parse.rs`, `tests.rs`), `antigravity/` (`mod.rs`, `protocol.rs`, `process.rs`, `acp/`, `tests/`), `labeling.rs` (starting and stopping a run), `run.rs`, `prompt.rs`, `job.rs`, `images.rs`, `splits/` (`mod.rs`, `luma.rs`, `tests.rs`: leakage-safe 3-way temporal/clip splits, guard gaps, `dHash` + `64x36` local luminance video deduplication and split previews), `export.rs`, `dataset.rs`, `tree.rs`, `validate.rs` |
| `src/bench/` | Vision benchmarks: `Benches` in `mod.rs`, `state.rs`, `benchmarks.rs`, `entries.rs`, `model.rs`, `agent.rs`, `external.rs`, `results.rs`, `images.rs` (single-flight rendered-variant and decoded-base-image LRU caches), `source.rs`, `design.rs`, `loops.rs` |
| `src/world/` | World models (`/api/world/*`): `WorldStore` trait and `Worlds` in `mod.rs`, `envs.rs`, `rl/` (bounded in-memory Omni policy training, paired simulator evaluation and replay), `datasets.rs`, `runs/` (`mod.rs`, `queue.rs`, `exec.rs`: FIFO `WorldTrainer` queue + SSE), `models.rs` (eval, F16/F32 export, weights streaming, delete), `sessions.rs` (bounded interactive `RolloutEngine` pool + non-mutating counterfactual branching) |
| `src/rl/` | Reinforcement learning and agent-generated RL environments (`/api/rl/*`): `RlStore` trait and `RlService` in `mod.rs`, `base_models.rs` (unified catalog across `detect`/`world`/`omni`/`omni-rl` + local `.folo` registration), `envs.rs` (built-in + persisted procedural envs + PNG previews), `generate.rs` (Claude Code / Codex / Antigravity batch env synthesis), `runs.rs` (FIFO RL run queue + SSE), `train_exec.rs` (transfer + dynamics adaptation + `OmniRlTrainer` Dyna training + greedy eval), `policies.rs` (saved `omni-rl` `.folo` policies) |
| `src/throughput/` | The measured throughput table and run-time estimates: `mod.rs`, `recording.rs`, `api_table.rs`, `reference.rs`, `run_estimate.rs`, `tests.rs` |
| `src/engine.rs` | Device selection, GPU info, `engine_error` (engine errors to API errors), the single-flight cache of loaded models of `/api/predict` |
| `src/tasks/` | `POST /api/predict` with models of other tasks: `mod.rs` (`PredictTask`, `TaskModel` runs the network), `options.rs` (`OutputOptions`: classes, `top_k` and mask options, and which of them a task takes), `masks.rs` (run lengths and outlines), `obb.rs` |
| `src/index.rs` | A dataset's `Index` of images and boxes, its `Fingerprint`, thumbnails (`src/index/links.rs` for dangling symlink / Windows junction diagnostics; tests in `src/index/tests.rs`) |
| `src/models/` | The real store's models: `mod.rs` (`Models`, bounded LRU caches, `<data dir>/models` scan and `by_id` index, published weights), `meta.rs` (`.folo` header metadata of detectors and of the other vision tasks, `require_detector`, `ModelRef`, FLOPs), `weights.rs` (cached derived `/weights?format=...` with per-`(model, variant)` locks), `eval.rs` (single-flight bounded `/eval` cache and `POST /api/val`), `profile.rs` (preset profiling helper for `POST /api/models/{id}/profile` and mock `CheckpointProfile`), `export.rs` (`/export` publishing and ONNX export), `tests.rs` |
| `src/uploads/` | Upload sessions (`/api/uploads`): `mod.rs` (sessions into `<data dir>/uploads/<id>/`, condvar-gated expiry sweeper), `fingerprints.rs` (cached `uploads.json` fingerprints), `pipe.rs` (streaming part bridge), `unpack.rs` (tar extraction and path validation), `tests.rs` |
| `src/error.rs` | `Error` (status + `{ "error": { code, message, hint } }`), `ApiJson`, `ApiPath`, `ApiQuery`, `ApiBytes` |
| `src/web.rs` | The Studio compiled in by the `embed-web` feature and how it is served |
| `src/probe.rs` | `POST /api/system/benchmark`: a short training and inference probe |
| `src/cli.rs`, `src/cli/tests.rs` | The `folo train` command of a run (`GET /api/runs/{id}/cli`) and its unit tests |
| `src/cli/sources.rs` | The warning with that command when it would not load the weights files the run used |
| `src/system.rs`, `src/stats.rs`, `src/raster.rs`, `src/util.rs` | Host CPU and memory (the CPU counters are set up on a thread of their own, so `serve` listens without waiting ~150 ms for them; the first `/api/system` starts a preparation of its slow parts, side by side, that the server owns and every request waits for, so a request that goes away cancels nothing; no CPU reading is measured over less than sysinfo's minimum interval: one asked sooner gives the last again), dataset statistics, the mock's rasteriser, small helpers (`Flight` single-flight deduplication, FNV-1a, RFC 3339 timestamps) |
| `build.rs` | With `embed-web`: writes the table of the built Studio's files (`apps/studio/dist` or `$FOLO_WEB_DIST`) |
| `tests/` | Integration tests (see below) |

Every folder's `mod.rs` starts with a doc comment that lists its files.

## Start here

1. `Server::with_embedded` (`src/lib.rs`): how the router is put together around a `Store`.
2. `routes::api` (`src/routes/mod.rs`): every path and the handler it calls; the handler file is named for the
   docs/API.md section.
3. `Store` (`src/store.rs`): what handlers can ask. `folo serve` picks `MockStore::new()` with `--mock`, else
   `RealStore::open(data_dir)` (crates/folo-cli/src/serve.rs).
4. `RealStore::open_with_cloud` (`src/real/mod.rs`): opens the data dir and builds the services the real store uses
   (`Runs`, `Models`, `Uploads`, `Cloud`, `Labeler`, `Benches`, `Worlds`, `RlService`). Its module doc lists every file under the data dir
   (`$FOLO_HOME`, else `~/.folo`, unless `--data-dir` names another).
5. `src/runs/mod.rs`: the layout of a run folder and how live events reach SSE subscribers.

## A training run, end to end

1. `POST /api/runs` reaches `create_run` (`src/routes/runs.rs`), which calls `Store::create_run` on the blocking pool.
2. `RealStore::start_run` (`src/real/training.rs`) checks the config against the dataset's index and resolves where
   it trains (`run_settings`): a local device, or a cloud connection when `TrainConfig.compute` is set.
3. `Runs::create` (`src/runs/queue.rs`) registers the run (folder `<data dir>/runs/<id>/`, `run.json`) and queues
   it; `enqueue` starts the `folo-runs` worker thread when it is not running.
4. The worker (`Runs::work`) takes runs one at a time in FIFO order and calls `execute` (`src/runs/train.rs`), which
   builds a folo-vision `Trainer` (or resumes one from `weights/last.folo`) with the run folder and an event sink.
5. The sink is `RunEntry::on_event` (`src/runs/entry.rs`): it updates the run, persists it and sends each event on
   the run's broadcast channel.
6. `GET /api/runs/{id}/events` (`run_events` in `src/routes/runs.rs`) subscribes through `Store::subscribe_sse`
   (`Runs::subscribe_sse`, `src/runs/history.rs`) and streams a `status` event, then shared pre-serialized live frames,
   as SSE (recovering broadcast lag with a warning log and fresh `status` snapshot).
7. The run folder ends up with `run.json`, `log.jsonl`, `config.json`, `metrics.jsonl`, `weights/{last,best}.folo`
   and `samples/epoch_NNN.json`.

A cloud run takes the same first two steps, then `Runs::create_cloud` registers it outside the queue and
`src/cloud/` executes it on a thread of its own through the same `RunEntry::execute`.

## Where other things hang off

- **Cloud, labeling, benchmarks, worlds, RL**: `RealStore` holds a `Cloud` (`src/cloud/`), a `Labeler` (`src/label/`),
  `Benches` (`src/bench/`), `Worlds` (`src/world/`) and `RlService` (`src/rl/`). Handlers reach the optional services
  through `Store::labeler`, `Store::benches`, `Store::worlds` and `Store::rl`, and the cloud through the cloud methods
  of `Store` (`cloud_providers`, `cloud_offers`, `terminate_instance`, ...). The mock store simulates the cloud
  (`src/mock/cloud.rs`), world models (`src/mock/world/`) and RL (`src/mock/rl/`), and has no labeler and no benches
  (`501 not_implemented`).
- **The web app**: outside `/api` the router serves `WebSource::Dir` (`folo serve --web-dir`, else `apps/studio/dist` when
  it has an `index.html`) or `WebSource::Embedded` (built with the `embed-web` feature, `src/web.rs` and `build.rs`).
  A folder's file is kept for a year only under Vite's hashed name while the folder's `index.html` is a Vite page;
  everything else is `no-cache` (docs/SERVER.md, *Router*).
- **Probes and metrics**: `src/routes/ops.rs` serves `/healthz`, `/readyz` (asks `Store::ready`) and `/metrics` beside
  `/api` (docs/SERVER.md, *Monitoring*).
- **Errors**: handlers return `error::Error`, which answers with its status and the JSON envelope (`IntoResponse` in
  `src/error.rs`). The `Api*` extractors turn axum's rejections into the same envelope, `engine::engine_error` maps
  engine errors, and `routes/mod.rs` answers unknown paths with `route_not_found`. Every code is listed in
  `folo_api::codes::CODES`.

## Common changes

| To do this | Touch these files |
|---|---|
| Add an endpoint | The request / response types in `crates/folo-api/src/<section>.rs`; a `Store` method in `src/store.rs` (a default that answers `501` if not every store has it); its implementations in `src/real/store.rs` and `src/mock/mod.rs`, and in `crates/folo-mcp/src/proxy.rs` (`HttpStore`) when it has no default; the handler in `src/routes/<area>.rs` and its path in `routes::api`; tests in `tests/api/` (mock) and the real-store test binary of the area; the section in `docs/API.md`; `apps/studio/src/lib/api/types.ts` |
| Announce an optional API feature | A `FEATURE_*` constant in folo-api; list it in `system` (`src/routes/system.rs`) or in the store's `Store::features` |
| Add an error code | `CODES` in `crates/folo-api/src/codes.rs`; raise it with `Error::new(status, "code", message).hint(..)`; the Errors table in `docs/API.md` (`crates/folo-cli/tests/codes.rs` fails on a code that is not listed) |
| Add a labeling agent | The variant and its names in `LabelAgentId` (`crates/folo-api/src/label.rs`); an `Agent` implementation next to `src/label/claude.rs`, `src/label/codex/` and `src/label/antigravity/`; the `agents` list in `Labeler::open` (`src/label/mod.rs`); `AgentArg` in `crates/folo-cli/src/cli/label.rs` and `crates/folo-cli/src/label/mod.rs`; `agent_name` in `apps/desktop/src/screens/bench/format.rs` (an exhaustive match); Studio's `LabelAgentId` in `apps/studio/src/lib/api/types.ts`, `AGENT_NAME` in `apps/studio/src/lib/label.ts` and `DEFAULT_BATCH` in `apps/studio/src/lib/api/mock/label.ts`; docs/LABELING.md |
| Add a file under the data dir | The code that writes it, and the data dir list in the module doc of `src/real/mod.rs` |

## Tests and benchmarks

Run them as CI does: `bash tools/test-tmp.sh cargo test -p folo-server` (or `cargo test -p folo-server`). Unit tests
live next to the code (`src/**/tests.rs` and `mod tests` blocks). Each folder under `tests/` is one test binary
(`main.rs` plus topic files); each single file is one binary too. Select one with `--test <name>`.

| Binary | What it covers |
|---|---|
| `api` | Every endpoint across mock and real stores through `tower::ServiceExt::oneshot` (`http.rs`, `runs.rs`, `datasets_models.rs`, `presets.rs`; `ops.rs`: `/healthz`, `/readyz`, `/metrics` and `X-Request-Id`), plus SSE, mock cloud, static files, CORS, compression, `--token`, and native TLS (`Server::serve_tls`) |
| `real` | The real store end to end on tiny synthetic datasets (CPU, 64 px): datasets, index cache and re-indexing, `/issues`, `/api/uploads`, `folo_client::transfer`, `/weights`, worker cursors/checkpoints, models of other vision tasks (`tasks.rs`) and their predictions (`predict_tasks.rs`), uploaded images that never show in another answer (`predict_images.rs`), training runs, queue, CLI reproduction, published weights, and hardware/throughput (`queue_hw.rs` trains on a GPU and skips without one) |
| `cloud` | The cloud control plane against in-process workers (`lifecycle.rs`, `recovery.rs`, `swarm.rs`, `folo2.rs`, `damaged.rs`): `/api/cloud` routes, lifecycle, remote servers, failures, lost-instance watchdogs, spot/preemption auto-resume, damaged checkpoints, Colab swarms, and end-to-end FOLO v2 scratch/frontier-transfer/capability-gating |
| `label`, `label_live` | Agent labeling with scripted agents (`label`: `jobs.rs`, `runs.rs`, `video_splits.rs`, `video_holdout_guards.rs`); the real Claude Code, Codex and Antigravity CLIs (`label_live`) |
| `bench` | Vision benchmarks end to end with tiny datasets, untrained models, external entries, loops and scripted agents |
| `world` | World models end to end (`/api/world/*`) across both `MockStore` and `RealStore` (`TestDir`, CPU, 32 px; `main.rs`, `regressions.rs`, `cloud_and_knobs.rs`, `cloud_sse_fallback.rs`, `latent_and_augment.rs`): environments, datasets, episodes/frames, local & cloud training runs + SSE/REST fallback, latent VAE & augmentation knobs, models/eval/export/weights, interactive sessions + non-mutating counterfactual rollouts, and restart recovery |
| `rl` | Reinforcement learning and agent-generated RL environments end to end (`/api/rl/*`) across `MockStore` and `RealStore` (`TestDir`, CPU, 32 px): scripted Claude/Codex/Antigravity env generation + retry + failure handling, PNG previews, and real multi-env RL training from `omni`, `detect`, and `world` base models producing loadable `omni-rl` `.folo` policies |
| `confined_diagnostics`, `real_system`, `serving_limits` | Isolated single-file binaries: failed dataset registration hints honouring the `folo mcp --confine` process-wide read guard; `/api/system` `capabilities` (checked before the shared GPU context exists); the memory stalled uploads hold, dataset checks while the global rayon pool is busy, and the buffers an idle server gives back |

The tests in `label_live.rs` are `#[ignore]`d: they need the CLI installed and signed in, and they spend tokens.
Run one with `cargo test -p folo-server --test label_live -- --ignored --nocapture claude` (or `codex` /
`antigravity`).

`cargo bench -p folo-server --bench serving` (`benches/serving/`) times live events, `/predict` uploads, JSON answers,
dataset images and checks, long run histories, cold thumbnails, a large labeling job and dataset uploads over loopback
sockets; append `-- recheck json` for some of the sections. Set
`FOLO_BENCH_MODEL` to a `.folo` file and `FOLO_BENCH_DEVICE` to a device to predict with something other than an
untrained folo-n on the CPU. Results: [docs/SERVER.md](../../docs/SERVER.md#serving-latency).

The crate's one example, `examples/label_eval.rs`, measures agent labeling with the real CLIs on 60 COCO
val2017 photos (found, right, IoU, tokens, cost and time per setting: docs/LABELING.md, How good the labels are).

## Further reading

- [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [docs/SERVER.md](../../docs/SERVER.md): the server's internals.
- [docs/API.md](../../docs/API.md): the HTTP contract this crate implements.
- [docs/CLOUD.md](../../docs/CLOUD.md), [docs/LABELING.md](../../docs/LABELING.md),
  [docs/BENCH.md](../../docs/BENCH.md): cloud runs, agent labeling and vision benchmarks.
- [folo-api](../folo-api/README.md): the wire types.
