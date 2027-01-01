# folo-server: the HTTP server and its services

`crates/folo-server` (axum + tokio) implements [API.md](API.md): datasets, models, training runs with live SSE
metrics, inference, cloud compute, agent labeling and vision benchmarks. This file covers its internals and how
folo-cli and folo-mcp sit on it. The contracts live elsewhere and are not repeated here: [API.md](API.md) (HTTP),
[CLOUD.md](CLOUD.md), [LABELING.md](LABELING.md), [BENCH.md](BENCH.md) and [MCP.md](MCP.md);
[ARCHITECTURE.md](ARCHITECTURE.md) shows where the crate sits. The crate's file map and its common changes are in
[crates/folo-server/README.md](../crates/folo-server/README.md).

```text
lib.rs             Server: the router and its middleware, Options, AppState, serve / serve_tls
tls.rs             native TLS (rustls + aws-lc-rs): TlsConfig PEM validation and HTTPS accept / graceful drain loop
request_id.rs      X-Request-Id: keeps the caller's id or makes one, on every response and request log line
metrics.rs         request counters by method, route and status, and the Prometheus text of GET /metrics
routes/            handler modules grouped by area (`mod.rs`, `system.rs`, `assets.rs`, `infer.rs`, `runs.rs`,
                   `bench_label.rs`, `world.rs`, `rl.rs`, and `ops.rs` for `/healthz`, `/readyz` and `/metrics`
                   outside `/api`); `routes::blocking` runs a Store call on tokio's blocking
                   pool; `mod.rs` reports full request paths via `OriginalUri` on 404/405; `assets.rs` serves weak-ETag
                   conditional JSON responses
store.rs, store_diag.rs   the Store trait (everything a handler needs, whatever the data source, plus pre-serialized
                   SseFrame) and validation diagnostics, threshold calibration, prediction guards, and preset helpers
real/              RealStore: the glue between the trait and the services below
mock/              MockStore: deterministic data for `folo serve --mock` (`mock/runs.rs` simulates training; `mock/world/`
                   and `mock/rl/` back world models and RL)
runs/              the run registry, the FIFO queue and its worker thread, incremental metrics cache, streaming /logs,
                   history and resume
swarm/             private Colab worker exchange protocol (`mod.rs`, `mailbox.rs`, `reduce.rs`)
engine.rs          device selection, GPU info, engine error mapping, single-flight LRU cache of the models of /api/predict
tasks/             /api/predict with segmentation, pose, oriented-box and classification models, and the options that
                   choose classes and the form of masks (mod, options, masks, obb)
index.rs           dataset indexes, single-pass split-sliced image paging, single-pass issue paging, and their Fingerprint
models/            models: finished runs' weights, <data dir>/models, published weights, bounded LRU caches,
                   single-flight /eval, per-(model, variant) derived weights, preset profiling, exports
                   (mod, meta, weights, eval, profile, export)
uploads/           upload sessions (/api/uploads): cached uploads.json, condvar sweeper, streaming tar unpacker
                   (mod, fingerprints, pipe, unpack)
cloud/             the cloud control plane: connections, ledger, reaper, world.rs, executor/ (one thread per cloud run),
                   background.rs (threads whose work shutdown can wait for with a deadline)
label/             agent labeling: jobs, parallel image probes, the Agent trait, claude.rs, codex/, antigravity/, splits/
bench/             vision benchmarks: storage, single-flight variant render caches, entries, scheduling and loops
world/             world models (/api/world/*): envs, datasets, FIFO training runs + SSE, models, interactive sessions and RL Lab
rl/                reinforcement learning (/api/rl/*): base models, procedural envs, agent generation, FIFO RL runs + SSE, policies
throughput/        the measured throughput table and run-time estimates
cli.rs             the `folo train` command of a TrainConfig (GET /api/runs/{id}/cli)
probe.rs           POST /api/system/benchmark
system.rs, web.rs, error.rs   host information, the embedded Studio (`embed-web`), the error envelope
```

`models/` / `real/models.rs` and `uploads/` / `real/uploads.rs` are not duplicates: the top-level folder is the
service, the file under `real/` connects it to `RealStore`.

## Router
`Server::new(store, options)` builds the router (`Server::with_embedded`), from the inside out:
1. `routes::api()` nested under `/api`, behind the token check (`require_token`) when the server has a token
   (`folo serve --token`), and beside it `routes::ops`: `/healthz` and `/readyz` without a token check, `/metrics` with it;
2. the web app as the fallback: a built `apps/studio/dist`-style folder, or the copy compiled in by the `embed-web` feature;
   both cache the same way (`web::cache_control`): Vite's content-hashed `assets/` for a year (`public,
   max-age=31536000, immutable`), and `no-cache` (stored, revalidated before every use) for `index.html`, the SPA
   fallback for any other path (an asset name that is no file included), source maps (any case of `.map`) and the
   unhashed files of `public/`, so a new build shows on the next load. The embedded copy assumes `assets/` holds only
   Vite's hashed output (`apps/studio/public` has no `assets/` folder) and revalidates by `ETag`. On the folder, a `200` or
   `206` gets the year only for a plain path (its leading `/`s trimmed: ASCII letters, digits, `.`, `_`, `-` and `/`
   only, no empty, `.` or `..` segment, none ending in `.`), so the file sent is the one the path names, also on a
   case-insensitive volume, whose name is Vite's hashed form (`assets/<name>-<8 characters>.<ext>`), while the
   folder's current `index.html` is a Vite page: a whole module script tag with such a name within its first 64 KiB
   (`web::VITE_HEAD_BYTES`), read only for a hashed name whose file exists. A name merely shaped like a hash, in a
   folder whose page loads such a module, is trusted. Any other file is `no-cache`. Other answers (a redirect to a
   folder's `/`, an error) carry no `Cache-Control`. The folder ignores `If-Modified-Since`, since a date from another file (the
   fallback's, a newer build's before a rollback) could get a `304` for this one;
3. the origin guard, compression (not for `application/octet-stream`: weights files are sent as they are), and CORS
   (loopback origins only unless the server was started to allow any);
4. the Host guard when the server listens on loopback (no bind address given, or a loopback one), so nothing runs for
   a foreign Host;
5. the request counters (`metrics::observe`), which see the final status of every request, also the refused ones;
6. the request log and trace layer (without headers other than the request id, so a token never reaches the log);
7. the request id (`request_id::assign`), outermost, so every response has one, whichever layer answered.

Handlers are thin: they parse the request and call the `Store`, through `routes::blocking` for calls that may touch
the disk or burn CPU (including `list_datasets` and `label_logs`). All five SSE streams (`GET /api/runs/{id}/events`,
`GET /api/label/jobs/{id}/events`, `GET /api/bench/benchmarks/{id}/events`, `GET /api/world/runs/{id}/events`,
`GET /api/rl/runs/{id}/events`) broadcast shared pre-serialized `SseFrame`
payloads so events are serialized once regardless of subscriber count. Each stream sends an initial state snapshot
first, then live frames from a broadcast receiver, with a keep-alive comment every 15 s (`KEEP_ALIVE`), ending when
the resource is deleted or the server shuts down. When a slow subscriber lags, the stream atomically snapshots current
state and resubscribes at the live tail so stale buffered transitions cannot arrive after the snapshot: detector and
world runs send a warning `log` frame followed by a fresh `status` snapshot; RL runs send a fresh `status` snapshot;
labeling jobs send `reload` followed by a fresh `job` snapshot; benchmarks send a fresh `bench` snapshot.

```text
  HTTP / SSE client (Studio, Desktop, folo-client, folo mcp --server)
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ Middleware (outer → inner, Server::with_embedded in lib.rs)          │
  │  request_id::assign → TraceLayer (id, no other header, no query)     │
  │  → log_request → metrics::observe → guard_host (loopback)            │
  │  → CorsLayer → compress_large → CompressionLayer (skip octet-stream) │
  │  → guard_origin                                                      │
  └───────────────────┬──────────────────────────────┬───────────────────┘
                      │ /api/*, /metrics             │ /* (fallback)
                      │                              │ /healthz, /readyz: routes::ops, no token
                      ▼                              ▼
           require_token (--token;             Studio web app
           /api/health & OPTIONS open)         (WebSource::Dir / Embedded)
                      │
                      ▼
           routes::api() handlers
             ├── request/response ──► routes::blocking (spawn_blocking): the Store call and its JSON
             ├── SSE streams (/runs/{id}/events, /label/jobs/{id}/events, /bench/benchmarks/{id}/events,
             │      /world/runs/{id}/events, /rl/runs/{id}/events)
             │      └── subscribe via Store / service ──► initial snapshot + tokio::sync::broadcast
             │                                            + 15 s KEEP_ALIVE + shutdown watch
             ▼
           Arc<dyn Store> (RealStore / MockStore)
             ├── Datasets  ◄── folo-index
             ├── Runs      ◄── folo-runs (FIFO local trainer)
             ├── Models / Predictors ◄── folo-gpu-idle
             ├── Uploads   ◄── folo-uploads + folo-<upload_id>
             ├── Cloud     ◄── folo-cloud-reaper, folo-cloud-<run_id>,
             │                 folo-cloud-copy-<run_id>, folo-cloud-world-<run_id>
             ├── Labeler   ◄── folo-label-<job_id> (agent CLI calls)
             ├── Benches   ◄── folo-bench-models, folo-bench-expiry,
             │                 folo-bench-agent-<id>, folo-bench-loop-<id>
             ├── Worlds    ◄── folo-world-runs, folo-rl-lab
             └── RlService ◄── folo-rl-runs
```

## The Store trait
`store.rs` defines `Store`, the one interface behind every handler. Its methods are synchronous. Implementations:
- `RealStore` (`real/`): the engine (the sections below).
- `MockStore` (`mock/`): deterministic synthetic data for `folo serve --mock`, for UI work before or without a
  trained model.
- `folo_mcp::proxy::HttpStore` (in folo-mcp): forwards the request / response calls to a running `folo serve` over
  HTTP. `subscribe` (a run's event stream) answers `not_implemented`, and it has no labeler or benchmarks.

The services hang off the real store, all built in `RealStore::open_with_cloud`: `Runs` (training), `Models`,
`Predictors`, `Throughput`, `Uploads`, `Cloud`, `Labeler`, `Benches`, `Worlds` and `RlService`. The store hands out
the optional services through `Store::labeler`, `Store::benches`, `Store::worlds` and `Store::rl`; the mock implements
`MockWorlds` and `MockRl`, and has neither labeler nor benches.

## Datasets, models and inference
- The real store's datasets are read with folo-data (YOLO, COCO, and Pascal VOC auto-detected under `format: "auto"`)
  and indexed into a JSON cache under the data dir, invalidated by
  file mtimes (`index.rs`, `Fingerprint`: file sizes and modification times under the dataset folder). The first
  request for a dataset last checked over 5 s ago takes its fingerprint again before it answers; requests that arrive
  meanwhile get the index as it is. Folders of 64 entries or more are read on up to 16 threads of their own
  (`folo-probe-*`), 4,096 entries at a time, and hashed in path order, so the hash does not depend on the threads. On
  startup `folo-index` checks and rebuilds registered datasets in parallel via rayon; image listings slice directly by
  split range and page in a single pass, and issue listings filter and count in a single pass.
- Finished runs' checkpoints, `.folo` files under `<data dir>/models` and pulled published weights are its models
  (`models/`); in-memory metadata, file-ID, skipped-file and `/eval` caches use exact bounded LRU eviction
  (`MAX_META_CACHE = 4096`, `MAX_FILE_ID_CACHE = 4096`, `MAX_SKIPPED_CACHE = 512`, `MAX_EVAL_CACHE = 128`).
  `/eval` runs folo-vision's validator with single-flight deduplication per `(model, key)` (disk-cached under
  `cache/eval/`), derived `/weights?format=…` exports serialize per `(model, variant)` (with versioned cache keys and
  verified `folo.coco_fit` propagation on `f16` exports for both v1 and v2 models), and `GET /api/models`,
  `GET /api/models/{id}` and `GET /api/models/{id}/eval` support conditional weak-`ETag` (`304` / `412`) caching.
- A `.folo` file of another vision task (`folo.task` = `segment`, `pose`, `classify`, `obb`, `semseg` or `depth`) is a
  model too: `models/meta.rs` reads its `task`, `arch`, `classes` and `imgsz` from `folo.config` through
  `FileMetadata::from_map`, without the detector's own checks. The server lists such a model and hands out its file.
  `tasks::TaskModel` predicts with the first four of them, and `require_detector` refuses what needs a detector
  (evaluation, profiling, export, conversion, fine-tuning, a benchmark entry, an RL base) with `501 not_implemented`.
  A file whose `folo.config` has no `imgsz`, or whose task is none of these, is skipped with a warning like any
  unreadable file.
- `POST /api/predict` and `POST /api/label/jobs/{id}/images` accept multipart requests up to 64 MiB.
  Both handlers consume each buffered `image` field as a `Vec<u8>`. This lets `Bytes` reuse the field's
  allocation when uniquely owned and copy when necessary. The buffer grows with the bytes that arrive: nothing is
  reserved from `Content-Length`, so a stalled upload holds about what it has sent. Label metadata has a separate 4 MiB
  limit.
- `/predict`, `/val`, and `/models/{id}/profile` (`routes/infer.rs`) share centralized checkpoint-aware preset
  resolution (`folo_vision::preset::resolve_inference` via `InferenceSpec`), keeping a single-flight LRU of loaded,
  fused `Predictor`s (`engine.rs`, `PREDICTOR_CACHE` models). `/api/health` and `/api/system` advertise
  `inference_presets` and `inference_profile` alongside `predict_options`: `POST /api/predict` accepts mutually
  exclusive optional `tile` (SAHI) and `tta` (test-time augmentation) objects over both JSON and multipart requests,
  treats top-level `max_det` as a hard response cap, enforces server workload budgets (`MAX_PREDICT_TILES = 256`,
  `MAX_PREDICT_TILE_BATCH = 32`, `MAX_PREDICT_CROP_BYTES = 256 MiB`, `MAX_PREDICT_TTA_VIEWS = 16`) before acquiring
  the predictor lock, and returns `effective` settings. `POST /api/models/{id}/profile` (`models/profile.rs`) guards
  hardware access with `Runs::probe_gate` (`409 run_active` while training or another probe is active).
- Predictions run in f32 by default. `--precision f16` (or `FOLO_PRECISION=f16`) switches `POST /api/predict` and
  `POST /api/val` to f16 where the GPU supports it. Elsewhere they stay in f32, with a warning in the log. The metrics of
  `GET /api/models/{id}/eval` are always measured in f32. A plain prediction is one picture, so it
  [can gain less from f16](GPU.md#how-much-fp16-saves) than tiles or a validation, which run in batches.
- A model of another task shares that cache, the device, the precision and the checks of the request, but not presets:
  `tasks::TaskModel` runs the network and folo-vision's own post-processing on the host. `check_predict_model` refuses
  options that say nothing to the model's task, so that none is silently ignored. Masks are drawn on a grid of at most
  `mask_size` cells per side, one bit per cell, and `max_det` of them may take at most 512 MiB. The run lengths
  or outlines made from them may have at most 16 Mi numbers in one response. These calls are no throughput samples,
  because `GET /api/system/throughput` is about detectors.
- Devices go through folo-vision's `resolve_device` / `can_place` (`auto` is the GPU when folo-gpu finds one, else the
  CPU, also with [only a software adapter](GPU.md#device-gpucontext)) and GPU info comes from folo-gpu.
- The request and response types live in `folo-api`, a dependency-light crate (serde and serde_json; schemars behind
  its `schema` feature) that the CLI, folo-mcp and FOLO Desktop reuse.

## Training runs
`runs/` holds the real store's runs:
- A registry persisted under `<data dir>/runs/<id>/`, a FIFO queue and one background worker thread (`folo-runs`,
  started by `Runs::ensure_worker`) that trains one run at a time with folo-vision's `Trainer` (`runs/train.rs`,
  `execute` and `build`).
- Each run folder holds `run.json` (the API `Run` plus what the server needs to restart it), `log.jsonl`, and what the
  trainer writes: `config.json`, `metrics.jsonl`, `weights/{last,best}.folo` and `samples/epoch_NNN.json`. At start a
  folder whose `run.json` cannot be read is skipped with a warning, and so is a copy of a run folder (a `run.json` with
  an id already loaded: the folder named after the id is the run). Labeling jobs (`label/`) and benchmarks (`bench/`)
  skip copies the same way, picked by the id in `job.json` / `bench.json` before anything loads them
  (`util::folders_by_id`): a copy whose record the loader takes wins over an original it refuses. A file in place of
  `runs/`, `label/`, `bench/`, `datasets/`, `models/`, `uploads/`, `world/` or `rl/` would be read as an empty folder: `folo serve`
  refuses to start instead, naming it (`RealStore::check_layout`).
- The trainer's event sink is `RunEntry::on_event` (`runs/entry.rs`): it updates the run, persists what matters and
  forwards each event to SSE subscribers through a per-run broadcast channel (`Runs::subscribe`, `runs/history.rs`).
- `GET /runs/{id}/metrics` and `/logs` answer from the files. Both remember per run how far they read and go on from
  there (`runs/follow.rs`); a file that was replaced or cut short is read again from its start. FOLO only appends to
  them: an edit in place by another program is only noticed in the first or last 512 bytes read, or while the file keeps
  its length. The same goes for a longer replacement where the system has no reliable file ID (such as Windows on ReFS).
  Metrics stay parsed in memory. Of a log only every 64th line's position is kept (`runs/logs.rs`; at most 4,096
  positions, 32 KiB per run: longer logs keep every 128th, 256th, ...), and the lines of the asked page are read from
  disk.
- `RunEntry::execute` is the one claim-execute-publish path, shared by local and cloud runs.
- A stop (`Runs::stop`) sets the run's flag, which the trainer checks after each batch and before each epoch, and logs
  `runs::STOP_REQUESTED`. One that comes after the last batch changes nothing (the run ends `completed` with all its
  results), so that line names both outcomes.
- On open, **local** runs a previous process left `queued`, `running` or `stopping` become `stopped`;
  `Runs::resume` continues one from `weights/last.folo`. An active cloud run is left for `crate::cloud` to follow
  again or end (`runs/registry.rs`, `Runs::open`).

## The data dir
`real/mod.rs` documents the layout in full. In short:

| path | what |
|---|---|
| `datasets.json`, `datasets.removed.json` | the dataset registry and the tombstones of unregistered datasets |
| `cache/datasets/<id>.json`, `cache/thumbs/`, `cache/eval/`, `cache/weights/` | dataset indexes, thumbnails, cached `/eval` results, f16 exports |
| `datasets/<name>/` | synthetic datasets made by the server, and finished dataset uploads |
| `runs/<id>/` | training runs |
| `models/`, `exports/` | `.folo` files listed as models; export output |
| `throughput.json` | the measured throughput table |
| `uploads/<id>/`, `uploads.json` | upload sessions in progress |
| `cloud/connections.json`, `cloud/instances/` | cloud connections and the instance ledger |
| `label/<id>/` | labeling jobs |
| `bench/<id>/` | vision benchmarks |
| `world/datasets.json`, `world/datasets/`, `world/runs/<id>/`, `world/models/` | world episode datasets, training runs, and trained/exported world models (plus `.eval/` and `.vae/` / `vae_links.json`) |
| `rl/base_models.json`, `rl/envs/`, `rl/runs/`, `rl/policies.json`, `rl/policies/` | RL base models, persisted procedural environments, RL training runs, and saved `omni-rl` policies |
| `serve.lock`, `serve.json` | the lock of the one store that owns the data dir, and the address of the server that holds it |

## Cloud compute
`folo_server::cloud` ([CLOUD.md](CLOUD.md)): a run with `TrainConfig.compute` trains on another machine's GPU and stays
a run of this server.
- The worker is an ordinary `folo serve` reached through `folo-client` with the public API: a token (`--token`),
  uploads in parts (`/api/uploads`, a dataset as the tar stream `folo_data::pack` writes), cursors on a run's history
  and `Range` downloads of its weights are all it needs, so any FOLO server can be one.
- `folo-cloud` holds the providers behind one trait (`Provider`: check credentials, list offers, launch, look up, find
  by name, terminate): `RunPod` (`runpod`) rents a pod per run and starts the worker with a bootstrap script; `Colab`
  (`colab`) provisions Google Colaboratory GPU runtimes (single-GPU and multi-GPU swarms); `Gcp` (`gcp`) launches
  on-demand or Spot Google Compute Engine GPU VMs with native per-instance TLS; and `Remote` (`remote`) is a server
  that already runs.
- `Cloud` is the control plane of a data dir: connections (`cloud/connections.json`, owner-only, never served), the
  instance ledger (`cloud/instances/<id>.json`, written before the provider is called), a reaper thread that retries
  terminations and cleans up after crashes, and one executor thread per cloud run through the phases provisioning →
  booting → syncing → training → collecting → releasing.
- A cloud run shares the run registry, folder and event sink with local runs (`RunEntry::execute` is the one
  claim-execute-publish path) but not the queue or the device; its worker's history is mirrored poll by poll into the
  same `metrics.jsonl`, `log.jsonl` and `samples/`, so everything downstream of a run is unchanged.
- A guard releases the instance on every way out, including a panic; a run that trains survives this server
  (`runs/<id>/cloud.json` and an OS lock on `cloud.lock` let the next process follow it again). When a provisioned
  worker is preempted or unexpectedly disappears mid-training after an incomplete `weights/last.folo` has synced, the
  executor automatically releases the dead instance, rolls local metrics/progress back to the checkpoint, folds prior
  instance cost into `Run.cloud.cost_usd`, and re-provisions a replacement worker under the remaining `max_hours`
  deadline (up to `Tuning::max_preemption_retries = 3` attempts, honoring stop requests immediately during backoff).
- Tests drive the whole lifecycle against an in-process worker (`tests/cloud/`, including preemption recovery in `recovery.rs`).

## Agent labeling
`folo_server::label` ([LABELING.md](LABELING.md)): labeling jobs under `<data dir>/label/<id>/` (unlabeled images,
classes, instructions, boxes so far), labeled by a coding-agent CLI on the server's machine and exported as a YOLO
dataset that the store registers.
- `Labeler` is the service behind `/api/label` (the store hands it out through `Store::labeler`; the mock has none).
- Agents sit behind the `Agent` trait (`label/agent.rs`): `ClaudeCode` runs `claude -p`, `Codex` runs `codex exec`,
  and `Antigravity` runs `agy acp` as child processes, one model request per batch of images with tools, config files
  and sessions switched off (and any ACP permission request rejected), so a call costs little more than its images.
- A run thread feeds batches to a few workers, checks each reply (JSON shape, class names, boxes clipped to the image)
  before storing it, and ends the run at once on a failure that another call would repeat. A provider's passing
  fault (overloaded, a 5xx, a dropped stream, a short rate limit: `label/faults.rs`) or an unreadable reply is
  asked once more, a batch making two calls at most whatever the reason (`label/ask.rs`, which benchmark agent
  entries, plan design and the eval use too, with the same pause); `faults.rs` also words a limit's hint from the
  CLI's message and the status it reported.
- Events (`job`, `image`, `removed`, `reload`, `log`: `folo_api::LabelEvent`) fan out to SSE subscribers through a
  per-job broadcast channel, as for runs.
- Tests script the agents; `tests/label_live.rs` (ignored by default) runs the real CLIs against synthetic shapes,
  and `examples/label_eval.rs` measures them on COCO photos.

## Vision benchmarks
`folo_server::bench` ([BENCH.md](BENCH.md)): benchmarks under `<data dir>/bench/<id>/` (the definition with every
image's SHA-256 and truth, the copied images, one file per entry and per loop), made from a dataset split or a
labeling job read through the `Store` and graded by folo-bench. `Benches` is the service behind `/api/bench`
(`Store::benches`; the mock has none); its handlers are in `routes/bench_label.rs`.
- **Model entries** queue for one worker thread that runs them on the store's inference device with validation's
  predictor settings, a preparing thread making the next batch of variants (decode, condition, canonical JPEG,
  decode) on the rayon pool while one is predicted, each variant graded (to its mAP pair) as soon as its pass ends.
- **Agent entries** ask the labeler's agents (so scripted agents script them too) with the benchmark confidence
  prompt/schema (`label::prompt::BENCH_SYSTEM` / `bench_reply_schema`, falling back to unscored grading if an agent
  omits confidences) and the labeling batching and failure policy, a thread each.
- **External entries** come in one request or in parts (an open entry: each part checked whole and taken, repeats of
  the same content ignored, a variant graded and dropped once all its images are in; a sweeper thread fails open
  entries that get no part for 30 minutes).
- Every contestant is graded by the same code (`bench::results`).
- A **self-improvement loop** is a thread of its own that drives everything else through what exists: its entries go
  through the model queue, its datasets and training runs through the `Store` (held weakly, so a loop never keeps the
  store alive), so the student's run is an ordinary run.
- Events (`bench`, `entry`, `loop`, `removed`) fan out through a per-benchmark broadcast channel; shutdown fails the
  active entries and loops and joins their threads.

## Locks, background threads, and shutdown order

### Locks
| lock | kind & location | what it guards |
|---|---|---|
| `<data dir>/serve.lock` | Exclusive OS file lock (`folo-cli/src/serve_lock.rs`) | Single-owner access to a data dir by `folo serve` or embedded `folo mcp` (`serve.json` records the bound address). |
| `<data dir>/cloud/.lock` | Exclusive OS file lock (`cloud/files.rs`) | Read-modify-write serialization of `cloud/connections.json` and `cloud/instances/<id>.json` across `folo serve`, `folo cloud` and in-process threads. |
| `<data dir>/runs/<id>/cloud.lock` | Non-blocking OS file lock (`cloud/files.rs`, `try_lock_run`) | Exclusive ownership of an active cloud run by one executor; `folo-cloud-reaper` skips locked runs and another process returns `409 run_active` on stop. |
| `RealStore::files` | `RwLock<()>` (`real/mod.rs`) | Shared during dataset registration and run creation/resume; exclusive during dataset unregister and `DELETE /api/datasets/{id}?files=true` so tombstones and file deletion cannot race run admission. |
| `RunEntry::state` → `Runs::queue` | `Mutex` lock order (`runs/queue.rs`) | `move_queued` and `stop_as` always lock the run's `state` before `Runs::queue` so queue moves, starts, stops and deletes cannot deadlock. |
| `WorldRunEntry::state` → `WorldRuns::queue` | `Mutex` lock order (`world/runs/queue.rs`) | `create` and `stop` always lock the world run's `state` before `WorldRuns::queue`, and `list` snapshots queue positions before reading entry state so queue operations and stops cannot deadlock. |
| Service registries & slots | `RwLock` + per-item `Mutex` (`real/`, `label/`, `bench/`) | Read locks on `entries`, `jobs` and `benches` are held briefly for lookups to clone an `Arc`; write locks serialize additions/removals (including registry writes). Per-item locks (`Entry::{reg, slot, deleted}` + `Condvar`, `Job`, `Slot`) guard state mutations and atomic saves. |
| Upload sessions | `Mutex` + per-session `Mutex` (`uploads/`) | `Uploads::sessions` (`Mutex<HashMap<…>>`) guards session creation (including staging folder creation with rollback guard and tar unpacker startup), lookup and expiry; per-session `Session::state` serializes parts of one upload. |

### Background threads
| thread name | started by | lifecycle & job |
|---|---|---|
| `folo-system-probe` | `SystemProbe::default()` (`system.rs`) | One-shot setup of `sysinfo` CPU counters so `folo serve` binds without waiting ~150 ms. |
| `folo-index` | `RealStore::open_with_cloud` (`real/mod.rs`) | Checks fingerprints and loads or rebuilds index caches for registered datasets in parallel (via rayon) on startup; exits once done. |
| `folo-probe-<n>` | the first check of a folder with 64 entries or more (`index.rs`, `probe_pool`) | Up to 16 threads (one per CPU at most) that read file metadata for dataset fingerprints, apart from the global rayon pool so that a check never waits for CPU inference or indexing. They sleep between checks and live as long as the process. |
| `folo-runs` | `Runs::ensure_worker` (`runs/queue.rs`) | Spawned lazily on the first local run; trains queued local runs one at a time in FIFO order. |
| `folo-world-runs` | `WorldRuns::ensure_worker` (`world/runs/queue.rs`) | Spawned lazily on the first world training run; trains queued world runs one at a time in FIFO order. |
| `folo-rl-runs` | `RlRuns::ensure_worker` (`rl/runs.rs`) | Spawned lazily on the first RL training run; trains queued multi-environment Dyna RL runs one at a time in FIFO order. |
| `folo-rl-lab` | `Lab::start` (`world/rl/mod.rs`) | One CPU experiment per real store. The worker fits a 32×32 Omni world on four synthetic episodes, freezes it, then trains and evaluates an actor. It checks for cancellation between training steps and simulator transitions. Shutdown closes admission and requests cancellation. No weights or episodes are written to disk. |
| `folo-gpu-idle` | `RealStore::open_with_cloud` (`real/gpu_idle.rs`) | Holds `Weak` refs; when idle, releases GPU pool buffers and the memory kept for uploaded images (`IMAGE_MEMORY`) after 30 s (`GPU_IDLE_RELEASE`), and clears cached predictors after 300 s (`PREDICTOR_IDLE`). With them, or later, it frees the CPU buffers that the engine keeps for reuse, once no request or training run has come and their total size has not changed for as long. For other work, such as exports, only that size is seen, so the time after it is best effort. On Linux with glibc it then also asks the C library to return freed memory to the system (`malloc_trim`). Other C libraries may keep some of it. Exits when `RealStore` drops. |
| `folo-uploads`, `folo-<upload_id>` | `Uploads::open` / `Unpacker::start` (`uploads/`) | Condvar-gated sweeper expires idle upload sessions (`UPLOAD_IDLE` = 1 h; zero idle wakeups, exits immediately on shutdown; holds `Weak` ref). Each dataset tar upload spawns one streaming unpacker thread `folo-<id>` joined on session close/drop. |
| `folo-cloud-reaper`, `folo-cloud-<run_id>`, `folo-cloud-copy-<run_id>`, `folo-cloud-world-<run_id>` | `Cloud::recover_and_reap` / `executor::spawn` / `Exec::start_copy` / `cloud::world::spawn` (`cloud/`) | Reaper sweeps every 30 s (`reaper_every`) for unfollowed/terminating/unseen instances; one executor thread per active cloud detector run (`folo-cloud-<run_id>`) or cloud world-model run (`folo-cloud-world-<run_id>`); optional background checkpoint-download thread (`Exec::start_copy`) during `training`. |
| `folo-label-<job_id>` | `Labeler::start` (`label/labeling.rs`) | One thread per active labeling job, driving `parallel` worker calls in a thread scope and child CLI processes. |
| `folo-bench-models`, `folo-bench-expiry`, `folo-bench-agent-<id>`, `folo-bench-loop-<id>` | `Benches::open` / `entries.rs` / `bench/mod.rs` | Persistent FIFO model-entry worker and condvar-gated open external-entry expiry sweeper (30 min timeout; sleeps the full tick up to 60 s and wakes immediately on timeout updates or shutdown); one thread per active agent entry or self-improvement loop. |

### Shutdown order
When `Ctrl+C` or `SIGTERM` resolves `shutdown_signal()`:
1. `Server::serve` (`lib.rs`) / `Server::serve_tls` (`tls.rs`) sets the `watch` shutdown channel (`shutdown.send_replace(true)`), ending all open SSE streams and any pending TLS handshakes, and lets `axum::serve` (or `hyper-util` `GracefulShutdown` for HTTPS) drain in-flight HTTP requests.
2. `Server::serve` runs `Store::shutdown()` on tokio's blocking pool (`RealStore::shutdown` in `real/store.rs`):
   1. `uploads.shutdown()` — closes and deletes in-progress upload sessions and joins their unpacker threads.
   2. `cloud.shutdown()` — sets `Halt`, lets `training` runs keep training on their workers and leaves `collecting` runs' instances alive so the next server recovers them and finishes collecting weights (earlier phases release their instances), stops `folo-cloud-reaper`, and waits up to `cloud::SHUTDOWN_WAIT` (30 s) in all for the work of tracked executors and the reaper. Each of them is a `cloud::background::Background`, whose channel closes when its work ends, so the wait is over with the last of them instead of at the next poll. The threads are not joined, because a join has no deadline (in-flight `folo-cloud-copy-*` threads are cancelled separately and may outlive their executor).
   3. `benches.shutdown()` — sets `closing`, fails open external entries, cancels active entries and loops, drains the model queue, unparks `folo-bench-expiry` and joins benchmark threads (before `runs`, because a loop may stop the run it follows).
   4. `labeler.shutdown()` — cancels active labeling jobs (killing in-flight agent CLI process trees) and joins `folo-label-*` threads.
   5. `rl.shutdown(Some(SHUTDOWN_WAIT))` — rejects new RL runs (`503 shutting_down`), cancels queued/active RL runs and waits up to `SHUTDOWN_WAIT` (60 s) for the active RL run to finish.
   6. `worlds.shutdown(Some(SHUTDOWN_WAIT))` — rejects new world runs (`503 shutting_down`), marks queued world runs `stopped` (`interrupted`), signals the active world run to stop and waits up to `SHUTDOWN_WAIT` (60 s) for the active-run slot to clear.
   7. `runs.shutdown(Some(SHUTDOWN_WAIT))` — rejects new runs (`503 shutting_down`), marks queued runs `stopped` (`interrupted`), signals the active local run to stop after its current batch (keeping its last checkpoint) and waits up to `SHUTDOWN_WAIT` (60 s) for the active-run slot to clear (the `folo-runs` thread's handle is not retained or joined).
   8. `throughput.flush()` — writes buffered throughput measurements to `throughput.json`.
3. Dropping `RealStore` lets weak-referenced sweepers (`folo-gpu-idle`, `folo-uploads`) exit; `Drop for RealStore` (and `Drop for Cloud`) also run `benches`, `labeler`, `cloud` and non-waiting `rl`, `worlds` and `runs` shutdown as a safety net when a store is dropped without `Server::serve`.

## Monitoring
Three endpoints outside `/api` serve orchestrators and monitoring ([API.md](API.md#system) has the contract):
- `/healthz` answers as long as the process serves requests. Restart the server when it fails.
- `/readyz` also asks the store (`Store::ready`) and answers `503` while the server shuts down or its data folder
  cannot be read. It writes nothing, so it does not notice a full disk. Send no work while it fails. One check runs at a time and a probe waits 5 s at most, so a disk that
  hangs holds one thread rather than one per probe. The answer names no paths; the log has the cause, once per outage.
- `/metrics` is the Prometheus text format. The counters live in memory, so they start again at 0 with the server.
  Labels hold route templates and never ids, so the number of series is bounded by the routes.

A server started with `--token` wants it for `/metrics` too, and leaves the two probes open:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: folo
    authorization: { credentials_file: /etc/prometheus/folo-token }
    static_configs: [{ targets: ["folo.internal:7878"] }]
```

```yaml
# Kubernetes container
livenessProbe:  { httpGet: { path: /healthz, port: 7878 } }
readinessProbe: { httpGet: { path: /readyz, port: 7878 }, timeoutSeconds: 6 }
```

Both reach the server under a name or address that is not loopback, so bind it beyond loopback (`--host 0.0.0.0` with
`--token`): a server on loopback refuses any other `Host` (`403 forbidden_host`) unless `--allow-host` names it.

Every request has an id, the caller's `X-Request-Id` or a new one. It is on the response and, as `request_id`, on
the log lines written while the request is handled, those of its `Store` calls included. Work that the server keeps
for itself has none: runs and jobs, the services' own threads, and the one-time preparation of `/api/system`, which all
requests share. To find what a failed call did, search the log for the id of its response.

## folo-cli on the server
- `folo serve` (`crates/folo-cli/src/serve.rs`) opens `RealStore` on the data dir (or `MockStore` with `--mock`) and
  runs `Server`. It serves Studio from `--web-dir` when given, else from the copy compiled into the binary by the
  `embed-web` feature (release builds, [RELEASE.md](RELEASE.md)), else from `apps/studio/dist`.
- `serve_lock.rs` keeps one owner per data dir: `folo serve` (real store) and an embedded `folo mcp` hold an
  exclusive OS lock on `<data dir>/serve.lock`, and a server writes its local address to `serve.json` (wildcard binds
  `0.0.0.0` and `::` become loopback `127.0.0.1` and `[::1]`, and legacy wildcard records are normalized on read;
  specific binds, including scoped IPv6 addresses, stay as bound).
- `folo cloud` (`cloud.rs`) opens `folo_server::cloud::Cloud` on the data dir directly, so it works with or without a
  server running.
- `GET /api/runs/{id}/cli` comes from `folo_server::cli`, which turns a `TrainConfig` back into `folo train`
  arguments; folo-cli's tests parse the result with the real CLI.

## folo-mcp on the Store
`folo mcp` (`crates/folo-cli/src/mcp.rs`) builds `folo_mcp::FoloMcp` over one of three stores (`folo_mcp::Backend`):
the embedded `RealStore` on the data dir, `MockStore` (`--mock`), or `proxy::HttpStore` (`--server URL`). When an
embedded start finds a `folo serve` that owns the data dir (and `--confine` is off), it goes through that server
instead. Tool calls go through the same `Store` methods as the HTTP handlers, and the tool schemas come from the
`folo-api` types through schemars, so they match the HTTP API. `HttpStore` does not follow event streams: the MCP
layer polls runs instead. The tools, resources and prompts are in [MCP.md](MCP.md).

## Serving latency
`cargo bench -p folo-server --bench serving` starts servers on loopback ports and times whole requests from a plain
socket client. Name sections to run only those: `-- sse predict json images recheck
logs metrics thumbs label upload`. Medians of five runs, each
alternated with the revision before the change (Windows 11, 28 hardware threads, built with `--profile fast`, on a PC
that other builds were using too, so read the ratios rather than the milliseconds):

| Request | Before | After |
|---|---:|---:|
| page of images, dataset due for a check, 10,000 images and label files | 745 ms | 100 ms |
| the same with 1,000 images and label files | 76 ms | 15 ms |
| run metrics, gzip (888 KB of JSON) | 26.8 ms, 112 KB | 12.0 ms, 116 KB |
| page of 1,000 images, gzip (340 KB of JSON) | 14.3 ms, 50.7 KB | 6.9 ms, 53.4 KB |

Long histories and busy servers, medians of four alternated pairs (same PC, again shared with other builds):

| Request | Before | After |
|---|---:|---:|
| run log of 100,000 lines: newest 500 | 23.9 ms | 1.2 ms |
| the same: 500 lines from the middle | 21.1 ms | 1.1 ms |
| the same: poll that finds nothing new | 20.9 ms | 0.2 ms |
| the same: append one line and poll for it | 24.3 ms | 4.5 ms |
| metrics of 100,000 steps, `every=100` | 3.3 ms | 1.5 ms |
| the same: poll while the last line is half written | 1.4 ms | 0.2 ms |
| `/health` while 4 clients load all 100,000 steps with gzip | 51.5 ms | 0.3 ms |
| `/health` while 4 clients read a 10,000-image labeling job and one edits it | 4.2 ms | 0.3 ms |
| dataset upload, 8,001 files in 411.7 MB, all parts (one of the four pairs was slower) | 3.8 s | 3.1 s |

`POST /api/predict` with an uploaded JPEG and a warm `folo-n` (`-- predict`), median / p95. Medians of alternated rounds
on the same PC, which was compiling other things too, 3 to 12 rounds for each image. With the model on the CPU, single
rounds with four clients differ a lot:

| Model on | Image | Clients | Before | After |
|---|---|---:|---:|---:|
| RTX 4080 SUPER | 640x480, 73 KB | 1 | 2.9 / 3.7 ms | 3.0 / 3.9 ms |
| | | 4 | 5.4 / 7.7 ms | 5.4 / 8.0 ms |
| | 1080p, 583 KB | 1 | 8.9 / 11.2 ms | 5.2 / 6.7 ms |
| | | 4 | 10.3 / 13.6 ms | 8.6 / 12.6 ms |
| | 4K, 2.5 MB | 1 | 33.3 / 60.2 ms | 14.1 / 16.6 ms |
| | | 4 | 41.5 / 48.4 ms | 23.4 / 34.8 ms |
| CPU (i7-14700KF) | 640x480 | 1 | 12.0 / 13.9 ms | 11.7 / 13.3 ms |
| | | 4 | 41.5 / 53.5 ms | 40.5 / 45.2 ms |
| | 1080p | 1 | 17.7 / 20.8 ms | 13.4 / 18.6 ms |
| | | 4 | 38.8 / 46.6 ms | 38.8 / 46.5 ms |
| | 4K | 1 | 41.0 / 50.4 ms | 20.7 / 23.3 ms |
| | | 4 | 49.6 / 60.6 ms | 46.5 / 61.0 ms |

- **Large JPEGs** took longer to decode than to run through a model on the GPU. They are now decoded on several threads,
  into memory that earlier uploads gave back, with the same pixels (`folo-data`'s `ImageDecoder`). Images below 2 MiB of
  RGB, such as 640x480, are decoded on one thread as before. One thread decodes while a training run is active, and
  while a model on the CPU, which uses every core, may run for another request. At most 64 MiB is kept (`IMAGE_MEMORY`),
  until 30 s after the last request.
- **Logs** are read through an index of line positions (`runs/logs.rs`). The first request for a run still reads the
  whole file.
- **Busy servers**: handlers make their JSON on the blocking pool, and answers of 64 KiB or more are compressed there too
  (`routes/large.rs`), one per CPU thread at a time. Before, both ran on the async workers, which then answered nobody
  else. The large answers themselves take as long as before with gzip and about 6% longer without it. The thread switch
  adds at most about 0.05 ms to small ones that used to skip it, such as `GET /label/jobs/{id}`.
- **Dataset uploads** no longer check a file's folders again when the archive already has a file there.
- **Checks** gain from parallel file system calls. The files were in the system's cache; a cold disk or a network share
  was not measured.
- **gzip** runs at level 4 (`GZIP_LEVEL` in `lib.rs`). The table times whole requests, including the query, the JSON and
  the socket. Compressing alone took 8.7 ms instead of 31.3 ms for the metrics and 4.4 ms instead of 12.4 ms for the
  page of images, measured separately. Level 1 was faster still, but 48-64% larger than level 6.
- **Uploads** (`-- predict`) include the client's own work: it copies the file into one request and sends it with
  `TCP_NODELAY` on. Reserving the server's buffer from `Content-Length` made a 25 MB BMP 8-20% faster, but let a
  stalled client hold memory it had not paid for. Collecting the chunks instead was safe and no faster than before.
- **Live events** are sent at once: the plain HTTP listener sets `TCP_NODELAY`, as HTTPS does. Without it, a small
  event that just missed the write before it waited one round trip. In one run on a simulated link of 80 ms this
  happened to 14 of 210 log lines, which follow their epoch at once. Some answers of `/logs` (15 of 396) then held a
  line whose live event came later, so Studio could show it twice. With the option, neither happened in that run (0 of
  211 lines, 0 of 397 answers). Nothing got slower beyond the noise, measured with equal servers side by side: on
  loopback, answers from 0.7 to 559 kB stayed within about 2%, and a 20 MB file and a 20 MB upload within about 5%.
  With a round trip of 20 ms the answers also stayed within about 2%, but the large transfers varied by about 15%.

## Tests
`crates/folo-server/tests/` holds the integration tests, grouped into seven multi-file binaries plus four focused single-file binaries:
- `api/` (`http.rs`, `ops.rs`, `runs.rs`, `datasets_models.rs`, `presets.rs`): HTTP/API endpoints across mock and real stores through `tower::ServiceExt::oneshot` (including real-store dataset, validation, preset/profile and prediction checks in `datasets_models.rs` and `presets.rs`, and real-store `folo2` training, validation, prediction and export in `runs.rs`), plus SSE, cloud mock offers, auth tokens, TLS, static files, CORS and compression, and the probes, metrics and request ids of `ops.rs` (labeling and benchmark endpoint suites live in `label/` and `bench/`);
- `real/` (`runs.rs`, `datasets.rs`, `queue_hw.rs`, `tasks.rs`, `predict_tasks.rs`, `predict_images.rs`, `uploads.rs`, `weights_worker.rs`): the real store's runs, datasets, models (`tasks.rs`: those of other tasks than detection; `predict_tasks.rs`: their predictions; `predict_images.rs`: no uploaded image shows in another one's answer), uploads, weights, worker transfers and inference end to end on tiny synthetic datasets;
- `cloud/` (`lifecycle.rs`, `recovery.rs`, `swarm.rs`, `damaged.rs`, `harness.rs`): the cloud control plane against in-process workers, including preemption recovery and Colab swarm lifecycles;
- `label/` (`jobs.rs`, `runs.rs`, `video_splits.rs`, `video_holdout_guards.rs`) and `bench/` (`benchmarks.rs`, `external_loops.rs`, `agents_restarts.rs`): agent labeling (including video provenance and leakage-safe temporal splits) and vision benchmarks over HTTP, with scripted agents;
- `world/` (`main.rs`, `regressions.rs`, `cloud_and_knobs.rs`, `cloud_sse_fallback.rs`, `latent_and_augment.rs`): world models end to end (`/api/world/*`) across mock and real stores, including cloud world training, SSE-to-REST fallback, latent VAE/augmentation knobs, and concurrency, budget, cache, PNG/JSON validation, and deletion regressions;
- `rl/` (`main.rs`, `training.rs`): reinforcement learning and agent-generated procedural RL environments (`/api/rl/*`) across mock and real stores;
- single files: `confined_diagnostics.rs`, `real_system.rs`, `serving_limits.rs` (the memory of stalled uploads, dataset checks while the global rayon pool is busy, and the buffers an idle server gives back) and the ignored `label_live.rs`.
