# The `folo` CLI

`folo` is the single binary for training, evaluation, inference, export, the Studio server and the MCP server. It is
built for people and for agents: every command follows the conventions below, and `folo describe --json` prints the
whole command surface (generated from the clap command tree, so it never drifts from the code).

```sh
cargo run -p folo-cli -- serve --mock     # mock Studio API on http://127.0.0.1:7878
cargo folo --help                         # alias for: cargo run --release -p folo-cli --
folo describe --json                      # every command, argument, type, default and help string
folo describe train --json                # one command (about 7 KB instead of the whole surface)
folo doctor                               # version, OS, CPU/SIMD, memory, paths, GPU adapters, web app build
folo --version                            # folo 0.1.0 (1a2b3c4d5e6f 2026-11-08): version, commit, build date
```

`folo --version` prints the workspace version (`[workspace.package] version` in the root `Cargo.toml`, the single
source of truth), the 12-character commit and the UTC build date, baked in by `crates/folo-cli/build.rs`.
For an ordinary checkout, the build script asks Git for the commit, branch and watch paths in one call (pinned
builds skip Git). Incremental builds follow the current commit in linked worktrees and after Git packs branch
refs. Repositories using reftable track changes to the table list. Cargo rechecks the revision on every build if
Git reports an ambiguous, indirect or non-branch symbolic name, or a path that cannot be watched reliably because
of line breaks, invalid UTF-8 or trailing whitespace.
Outside a Git checkout the commit is `unknown` unless `FOLO_GIT_SHA` is set. Set `SOURCE_DATE_EPOCH` to pin
the date for reproducible builds.

`--release` (thin LTO, one codegen unit) is what releases and benchmark numbers use, and it takes minutes to build,
also after a small edit. For iterating on the CLI or the server, `cargo build --profile fast -p folo-cli` (the
`fast` profile in the root `Cargo.toml`: no cross-crate LTO, 16 codegen units, incremental) builds `target/fast/folo` in about
half the time from clean and in seconds after an edit, with CPU inference speed within noise of `--release`.

### The embedded Studio (`embed-web`)
Release binaries are built with `cargo build --release -p folo-cli --features embed-web`, which compiles the built
Studio into the binary (about 1 MB), so `folo serve` works anywhere. The feature needs a built `apps/studio/dist`
(`npm ci && npm run build` in `apps/studio/`), or `FOLO_WEB_DIST` pointing at one (relative paths are resolved against the
repository root); the build fails with a hint otherwise. Because of that, `cargo test --workspace --all-features`
also needs a built web app. Without the feature, `folo serve` serves `apps/studio/dist` from disk as before.

## Conventions (every command)

### Caches
Every command keeps two caches under `$FOLO_CACHE_DIR`, else `<FOLO_HOME or ~/.folo>/cache`: compiled GPU pipelines
and the lists of kernels each kind of run used, which the next such run compiles on worker threads before its first
step (`gpu/`, docs/GPU.md Pipeline cache) and dataset scans (`scan/`, docs/DATA.md Scan cache). They only make a second
start faster (COCO `folo train` reaches its first step in seconds instead of a minute) and do not change a result
as long as every change to a dataset file changes its length or modification time (the dataset is the one found
when the open starts); a missing, corrupt or stale entry is rebuilt silently. Both are bounded: the GPU cache is one file per adapter, at most 256 MB (a larger one is neither written
nor loaded), plus at most 64 kernel lists of at most 1 MB; the scan cache keeps one file per large folder or COCO annotation set (each at most 1 GiB, COCO
train + val take 30 MB) and at most 2 GiB in all, deleting the least recently written past that and anything not
written for 60 days. You can delete the cache folder safely.

`folo train --cache disk` also stores decoded training images in `images/`. For COCO at 640 px this takes about
100 GB. FOLO reserves 10 GiB of free space and drops entries older than 60 days (docs/DATA.md, Disk cache of decoded
images). Set `FOLO_CACHE_DIR` to put the cache on another drive.

`FOLO_NO_CACHE=1` disables the GPU and scan caches. With this setting, `folo train --cache disk` exits with a
usage error before training starts. Unset `FOLO_NO_CACHE` to use the disk cache or omit `--cache disk` to train
without it.

### `--json`
A global flag. With it, **stdout carries only JSON, one object per line** (JSON Lines), and all human text (progress,
tables, hints, logs) goes to **stderr** (except `--help` and `--version`, which still print plain text to stdout and
exit 0). Without it, human text goes to stdout and errors to stderr. Logs from the
server (`tracing`) always go to stderr; tune them with `RUST_LOG` (default `info`).

Paths in records use `/` separators (also on Windows, which accepts them; `serve`, `doctor` and `predict` keep a
`\\?\` path as it is where it would name something else without that prefix, such as `\\?\Volume{GUID}\`, or where
the rest of it is 248 UTF-16 units or longer; off Windows a name that starts with `\\?\` keeps its spelling), and
floats are written as they were stored: `0.01`, not the `0.009999999776482582` an f32 widened to f64 would print.

Long-running commands emit one record per event, each with an `"event"` field (e.g. `folo serve --json` prints
`{"event":"listening","url":"http://127.0.0.1:7878","bind":"127.0.0.1:7878","api":"http://127.0.0.1:7878/api",...}` once bound and
`{"event":"stopped"}` on shutdown). One-shot commands print one object.

### Errors
A failing command prints its error as the last stdout line in `--json` mode, and always in human form on stderr
(`folo mcp` excepted: its stdout is the protocol's, so its errors, bad flags included, are on stderr only):

```json
{"error":{"code":"bench_not_found","message":"benchmark 'bn_3f9a' does not exist","hint":"`folo bench list` lists the benchmarks"}}
```

`code` is a stable snake_case identifier, `message` is for humans (engine errors are cut to 500 characters), `hint`
says what to do next and is `null` when there is nothing to add. For argument or flag parse failures (`code: "usage"`,
exit 2), `--json` preserves clap's suggestions (`did you mean ...?` for mistyped flags, subcommands or enum values) in `hint` and scopes the help pointer to the matched subcommand (e.g. `` run `folo train --help` or `folo describe train --json` ``).
The codes are one vocabulary with the HTTP API and `folo mcp`: `folo_api::codes` lists each with its HTTP status and
exit code, and the same failure has the same code everywhere (a bad `--model` arch is `invalid_config`, an empty split
`invalid_dataset`, a `--device gpu:7` this machine lacks `device_not_found` with the devices it has in the hint, a GPU
out of memory `gpu_out_of_memory` with "lower --batch or --imgsz, or use a smaller --model"). `predict` and `val`
suggest `--half` too if they ran in f32 on a GPU that can calculate in f16. Then they name `--batch` only if it was above 1.

### Exit codes
| code | name | meaning |
|---|---|---|
| 0 | `ok` | success (also `--help` / `--version`) |
| 1 | `runtime_error` | the command ran and failed (IO, bind failure, bad data, ...) |
| 2 | `usage_error` | invalid arguments or flags (error code `usage`) |
| 3 | `not_found` | a named file, dataset, model, run or device does not exist |
| 4 | `not_implemented`, `not_supported` | the command exists but is not implemented yet; `not_supported`: valid, but this machine cannot run it (`train --amp` without GPU tensor cores) |

## Commands

Use `folo val --model folo-s --data DATA --imgsz 512 --batch 1 --rect` to measure the
input shapes used by single-image prediction. The longest side stays at 512 pixels.
The shorter side rounds up to a multiple of 32. A larger batch keeps its square shape
when the images need different canvases, so batch size and order can affect the score.
The validation record includes `"rect":true` when requested. Square validation remains
the default. This option works with `--refine-edges` and conflicts with paired and
pyramid views.

Use [`--fit-area`](VISION.md#fitting-one-view-to-a-pixel-budget) on `predict` or
`val` to fit one view to a pixel budget. With this option the nominal size,
including a model default, must be a multiple of 32 from 32 through 8192.
For example, `--imgsz 480 --fit-area`
allows a rectangle with at most 230,400 pixels. The long side can grow to 1.5
times the requested size, capped at 8192. Combine it with `--refine-edges` if desired.
It conflicts with `val --rect`, paired and pyramid views, tiling and TTA.
Use `val --batch 1` to choose a target per image. The validation record or final
prediction record includes `"fit_area":true` when enabled.

Use [`--auto-size`](notes/auto-size.md) on `predict` or `val` to pick one canvas
from the image before detection. It supports v1 Nano, v2 Small and v2 Large.
Large uses Small's decision rule with larger target sizes. Leave out `--imgsz`,
`--fit-area`, `--rect`, `--square`, paired or pyramid views, tiling and multi-scale
`--tta`. The detector runs once unless you add `--tta-hflip`, which uses the
same canvas for a second, mirrored view. Both commands default to batch one
in this mode and reject larger batches. In `folo describe val --json`,
the `--batch` entry keeps its ordinary default of `"32"`. When `--auto-size` is
present, use that entry's `when_present["--auto-size"]` overrides for `default`
and `bounds`. Both commands check the architecture when opening the model,
before reading the images.

Each prediction includes `selected_canvas` as `[width, height]`. The final
prediction record and the validation record include `"auto_size":true`,
`mean_input_pixels` and a `canvases` list of `{width, height, images}` counts.
Validation reports `"imgsz":null`. In both commands, `effective.imgsz` is the
largest nominal side. The chosen pixel budget uses the same rectangle fitting
as `--fit-area`. Nano can use up to 960² pixels with a longest side of 1,440,
Small up to 640² with a longest side of 960, and Large up to 896² with a
longest side of 1,344. The mean counts one canvas per image, even with
`--tta-hflip`, and depends on the images. For a hard 640² limit on Large,
use `--fit-area --imgsz 640`.

`predict` and `val` accept `--preset fast|balanced|accurate` (default `balanced`; [VISION.md](VISION.md#inference-presets-and-device-profiling-preset)) across single-pass and multi-view runs (multi-view modes keep the preset's box fusion / score rule / IoU while skipping single-pass RGB edge refinement with a note). Presets choose checkpoint-aware post-processing without conflating `predict` defaults (`conf 0.25`, rectangular letterboxing, single-label NMS) with `val` defaults (`conf 0.001`, square letterboxing, multi-label NMS) or blindly applying COCO-fitted `dfl-rank` / RGB edge refinement to custom, `iou_head`, or `o2o` checkpoints. When a checkpoint embeds `folo.rank_table` or `folo.edge_table` metadata, `balanced` and `accurate` auto-activate them out of the box (including `score=dfl-rank`, `fusion=sebf`, `iou=0.78`, `iou_alpha=0.0` for 27-feature IoU tables, and single-pass `refine_edges=true`) unless `--no-embedded-tables`, `--preset fast`, or a conflicting explicit override is passed. Explicit flags (`--iou`, `--fusion`, `--score`, `--refine-edges`, `--no-refine-edges`, `--square`, `--rect`, `--conf`, `--head`) always override the preset, and `--json` reports the resolved `preset` and `effective` settings (including `checkpoint_profile`, `overrides`, and `notes`). Use `folo profile --model W [--budget-ms MS]` (or `folo predict --budget-ms MS`) to benchmark `fast`, `balanced`, and `accurate` on the actual device and checkpoint with warmup and interleaved repeats.

By default, `folo predict` keeps only the highest-scoring class per anchor.
Use `--multi-label` to keep candidates for multiple classes per anchor as `folo val` does.
The extra candidates can increase latency, especially at low confidence thresholds.
The flag leaves the confidence and canvas defaults unchanged. To match validation's
candidate selection, confidence and canvas, use `--multi-label --conf 0.001 --square`.
With `--multi-label`, `--conf` filters candidates before rescoring or merging paired
or pyramid views, so final scores can fall below it. `--budget-ms` profiles every
preset with the flag applied. The `--json` summary reports `effective.multi_label`.

For one detector pass, `predict` and `val` accept [`--refine-edges`](notes/box-edges.md),
optionally paired with `--edge-max-area-frac FRAC` (`(0, 1]`) and `--edge-table FILE`
(a runtime Box-Edges v1 JSON coefficient table emitted by `bench/fusion/train_edges.py --json`,
replacing the built-in COCO table without recompilation).
It uses local RGB pixels to adjust coordinates for up to 32 boxes with scores of at least
0.02, preserving scores, class IDs and order. Use it on its own or with a score rule
and fusion. It conflicts with tiling, TTA, paired and pyramid views. When enabled,
the validation record and prediction summary include `"refine_edges":true` (plus
`"edge_max_area_frac"`, `"edge_table"`, and `"edge_table_fingerprint"` when those flags are set).

`--optimizer auto` and `--optimizer musgd` are not the same for a CNN detector trained from scratch. Both
run MuSGD, but `auto` uses the step weights 0.5 / 0.5 and `musgd` uses 0.2 / 1. In short tests 0.5 / 0.5
did better ([MODEL.md](MODEL.md#82-optimizer-and-parameter-groups)). To keep your own `--lr0` with them, use
`--optimizer musgd --set musgd.muon=0.5 --set musgd.sgd=0.5`. A new run that names `musgd` without them says so
at the start of its log.

For the [compact Nano box head](MODEL.md#compact-nano-box-head), use
`folo train --data DATA --model folo-n --set compact_box=true` (and optionally `--set cls_channels=80` on v1 models to pin the classification branch width across class counts such as Objects365 to COCO transfer). A compact
`--weights` checkpoint selects it automatically on FOLO-n. Set
`--set compact_box=false` to transfer the matching layers into the standard
head. Prediction, validation and export take the architecture from the file.

| command | status | what it does |
|---|---|---|
| `serve [--mock] [--host 127.0.0.1] [--port 7878] [--web-dir DIR] [--data-dir DIR] [--device auto] [--precision f32] [--tensor-cores] [--cors-any] [--token SECRET] [--allow-host NAME]... [--tls-cert PATH --tls-key PATH]` | works | Runs the HTTP API (`docs/API.md`) and serves the built Studio with an SPA fallback: from `--web-dir` when given, else the Studio embedded in the binary (`embed-web` builds), else `apps/studio/dist`. Once bound, it prints the listening URL (`https://...` when TLS is enabled, `http://...` otherwise; for wildcard binds `0.0.0.0` or `::`, a clickable loopback URL alongside the bound address: e.g. `http://127.0.0.1:7878 (bound to 0.0.0.0:7878)` or `http://[::1]:7878 (bound to [::]:7878)`), API health URL, Studio source, data dir (outside `--mock`), TLS status when enabled, and a token notice when `--token` is configured; in `--json` mode the `listening` record carries `url` (loopback for wildcard binds, bound host otherwise), `bind` (the actual bound socket address), `api`, `mock`, `web_source` (`dir` or `embedded`), `web_dir`, `web_ready`, `data_dir`, `token` and `tls`. `--tls-cert PATH` (env `FOLO_TLS_CERT`) and `--tls-key PATH` (env `FOLO_TLS_KEY`) enable native TLS (`rustls` + `aws-lc-rs`, no OpenSSL): both flags must be passed together (passing only one or an empty path is a `usage` error, exit 2), and credentials are validated upfront before locking the data dir or binding a port — missing files fail with `path_not_found` (exit 3), and unreadable, empty, malformed, or mismatched PEM cert/key pairs fail immediately with `serve_failed` (exit 1) rather than falling back to plain HTTP. Bind errors exit 1 with `bind_failed` and a cause-specific hint: unresolved `--host` names, non-local `--host` addresses (`AddrNotAvailable`), occupied ports (`AddrInUse`, suggesting another `--port` or `0`), and `PermissionDenied` (distinguishing privileged ports `1–1023` from reserved or exclusively bound ports). `--mock` serves deterministic mock data. `--port 0` picks a free port. `--data-dir` (env `FOLO_DATA_DIR`, default `$FOLO_HOME` or `~/.folo`) holds the dataset registry, index and thumbnail caches, generated synthetic datasets, training runs, models and exports (see `docs/API.md`, Real mode); it is created when missing, and a path that is not a folder is a `usage` error (exit 2), as for `mcp` and `cloud`. One process owns a data dir at a time (the mock uses none): `folo serve` and an embedded `folo mcp` hold the OS lock on `serve.lock` there, and a server writes its local address to `serve.json` as soon as it is bound (wildcard binds `0.0.0.0` and `::` are written as loopback `127.0.0.1` and `[::1]`, and legacy wildcard records are normalized on read; specific binds, including scoped IPv6 addresses, stay as bound). A second `folo serve` prints a `data_dir_in_use` record with that `url` and `data_dir` and fails with `data_dir_in_use` (exit 1), so it never stops the first one's active runs; a data dir that cannot be locked at all is `data_dir_lock_failed`. `--device` (env `FOLO_DEVICE`: `auto`, `cpu`, `gpu:<n>`) is where `/api/predict` and `/eval` run; each training run has its own `device`. `--precision` (env `FOLO_PRECISION`: `f32`, `f16`) is the precision of `/api/predict` and `/api/val` (docs/API.md); `f16` falls back to f32, with a warning in the log, where the device has no f16 compute. `--tensor-cores` (env `FOLO_GPU_TENSOR_CORES=1`) asks for the GPU's tensor cores, which are on by default on NVIDIA GPUs that have them, such as RTX, with Vulkan driver 580 or newer (docs/GPU.md, Tensor cores; `FOLO_GPU_TENSOR_CORES=0` turns them off). That f16 inference runs on them, or on the regular kernels where they are off; training runs with `"amp": true` need them (`POST /api/runs` answers `not_supported` without). The published weights pulled with `folo weights pull` list as models whose id is the published name (see [Weights](#weights)). A finished run gives its GPU memory back to the driver, and so does inference after 30 s idle (`/api/system`'s `gpu_pool`), so the server does not hold gigabytes between jobs. Requests that change something or fail are logged at `info`; successful reads (Studio polls `/api/runs` every 2 s) at `debug` (`RUST_LOG=folo_server=debug` shows them). `--token` (env `FOLO_TOKEN`; empty is a usage error) requires `Authorization: Bearer <token>` on every `/api` request but `GET /api/health`, and on `GET /metrics` (`401 unauthorized` without; `/healthz` and `/readyz` stay open; docs/CLOUD.md, Securing a server): use it whenever `--host` is not loopback, which the server otherwise warns about once in its log. The token is never logged or printed; the `listening` record's `token` says whether one is set. A server on loopback (the default `--host`, also with `--mock`) answers only requests whose `Host` is `localhost`, `127.x.y.z` or `[::1]` (any port), against DNS rebinding: any other `Host` is `403 forbidden_host` (docs/API.md, Conventions). `--allow-host NAME` (repeatable; a port in it is ignored) adds a name for a tunnel or reverse proxy that keeps its own `Host`; a server on a non-loopback `--host` checks no `Host`. Ctrl+C shuts down gracefully: open SSE streams are closed, then an active training run stops after its current batch (keeping its last epoch's checkpoint, status `stopped`), and upload sessions in progress are dropped. |
| `describe MODEL.folo\|NAME` | works | Inspect detection weights or a checkpoint, or a [segmentation, pose](#segmentation-and-pose), [classification or oriented-box](#classification-and-oriented-boxes) model, or one for [depth](#depth) or [semantic segmentation](#semantic-segmentation). Returns the path, task, architecture, kind, image size, classes, dtype, fusion, packing, and EMA. A detector also has the booleans `rank_table` and `edge_table`; presence does not imply schema validation. `coco_fit` says whether it carries the [COCO mark](#coco-mark), and `start_record` is the SHA-256 of the [start record](FORMAT.md#start-record-of-a-run) of its run, if it has one. A training checkpoint (`last.folo` or `best.folo` of a detector) also has `epochs_completed` and `epochs`, the planned number. Fewer completed epochs do not say why: the run can be broken off or still going, or it stopped on purpose, for example through `--patience` or `--max-hours`, and `best.folo` holds the best epoch, which need not be the last. Weights files have neither. The other models have their `metrics` and the settings of their head, such as `num_protos`, `kpt_shape`, `embed` or `max_depth`, instead. `NAME` is a [published model](#weights) such as `folo-n`: it shows the downloaded file and never downloads it. |
| `describe [COMMAND...] [--no-mcp-tools]` | works | `folo describe train` (or `dataset check`; resolves visible command aliases too) prints just that command (`name`, `aliases`, `path`, `about`, `groups`, `args`, `subcommands`); `--no-mcp-tools` leaves out the MCP tool schemas, which are most of the full output. Prints the CLI surface as JSON: `architectures` (the built-in `folo-n..folo-x` and `folo2-n..folo2-x` detector scales with `family`, `scale`, `depth`, `width`, `max_channels`), `global_args`, `conventions` (exit codes, error shape) and `commands` (recursive, each with `name`, `aliases`, `path`, `about`, `groups`, `args` and `subcommands`). Each `groups` entry describes a constraint group (`name`, `required`, `exclusive`, `args`). Each argument has `name`, `long`, `short`, `aliases`, `positional`, `type` (`string`, `path`, `integer`, `number`, `boolean`, `enum`, `count`), `value_name`, `required`, `multiple`, `default`, `possible_values` (each `{value, aliases, help}`), `bounds` (`null` or `{minimum?, exclusive_minimum?, maximum?, exclusive_maximum?, multiple_of?, allowed_values?}`), `env`, `conflicts_with` (symmetric conflicts from `conflicts_with` and exclusive groups), `requires` (peer flags required whenever the argument is supplied) and `help`. Pretty-printed without `--json`, one line with it. |
| `doctor [--web-dir apps/studio/dist] [--tensor-cores]` | works | Version (`version`, `git_sha`, `build_date`), OS, CPU name, threads and SIMD readiness (`cpu.simd`: `avx2`, `avx_vnni`, `avx512_vnni`, `neon`, `int8_fast`, `int8_kernel`; the human `simd` line lists the detected ISAs — including `avx512-vnni` — and the active INT8 Q8 kernel tier such as `AVX-512 VNNI (512-bit)`, `AVX-VNNI`, `AVX-512 VNNI`, `AVX2`, or `portable`, noting `FOLO_Q8_SCALAR`, `FOLO_Q8_NO_VNNI`, or `FOLO_Q8_NO_AVX512` when set), memory, resolved absolute directories (`paths`: `data_dir`, `weights_dir`, `cache_dir`, `cache_enabled`, reflecting `FOLO_DATA_DIR`, `FOLO_WEIGHTS_DIR`, `FOLO_CACHE_DIR`, `FOLO_HOME` and `FOLO_NO_CACHE`; printed as human `data`, `weights` and `cache` lines), every wgpu adapter (`gpus`: `index`, `name`, `backend`, `device_type`, `vendor`, `device`, `driver`, `driver_info`, `memory_bytes` (as in `/api/system`: 0 where the backend cannot say; the human line names the size when known), `shader_f16`, `tensor_cores` (16×16×16 f16 → f32 cooperative matrices), buffer and workgroup limits, `subgroup_size` as `[min, max]`), the adapter FOLO picks (`gpu_selected`, honouring `FOLO_GPU_ADAPTER` / `FOLO_GPU_BACKEND`; `software` says that it runs on the CPU, like llvmpipe, and then `--device auto` uses it only when `FOLO_GPU_ADAPTER` picks it, docs/GPU.md; its `tensor_cores` is `on` or says why they are off), what runs with `device: auto` can use (`capabilities`: `device`, `shader_f16`, `tensor_cores`, `amp` with the reason when unavailable; the same object `folo serve` reports in `/api/system`, docs/API.md, given the same `--tensor-cores`; the human `amp` line says when the GPU has tensor cores that are only turned off or not on by default: `folo train --amp` asks for them itself, `folo serve` and `folo mcp` need `--tensor-cores`), whether the web app is built (`web_dist`: `path`, `exists`, `index_html`, `folo_wasm`), whether one is embedded (`web_embedded`: `present`, `files`, `folo_wasm`), which one `folo serve` would use (`web_source`) and whether that one includes folo-wasm (`web_folo_wasm`: its Playground can run models in the browser, docs/WASM.md; release builds always do). |
| `train --data D [--task detect\|segment\|pose\|classify\|obb\|depth] [--format auto\|yolo\|coco\|voc] [--model folo-n\|...\|folo2-n\|... \| --weights W] [--recipe standard\|frontier\|vit\|convnext] [--teacher T] [--vfm-dir DIR[,DIR2]] [--epochs 100] [--batch 16\|auto] [--auto-batch-target 0.80] [--imgsz 640] [--device auto] [--workers N] [--cache none\|ram\|disk] [--optimizer auto\|sgd\|adamw\|musgd] [--lr0 0.01] [--lrf 0.01] [--cos-lr] [--lr-schedule linear\|cosine\|wsd\|one_cycle\|cosine_restarts] [--warmup-epochs 3] [--patience 100] [--amp] [--head o2m\|o2o] [augmentation flags] [--seed 0] [--max-hours H] [--classes LIST] [--single-cls] [--fraction 1.0] [--rect] [--cls-weights LIST \| --auto-cls-weights[=P]] [--set KEY=VALUE]... [--project runs] [--name NAME] [--resume RUN_DIR\|CKPT] [--cloud CONN [--offer ID] [--swarm-size 1] [--hybrid] [--max-hours 12] [--disk-gb GB] [--max-preempt-retries 3] [--data-dir DIR \| --server URL [--token SECRET] [--tls-ca PATH]]] [--json-events all\|epoch]` | works | Trains a detector (docs/MODEL.md §8), or with `--task` a [segmentation, pose](#segmentation-and-pose), [classification or oriented-box](#classification-and-oriented-boxes), or [depth](#depth) model. These five tasks accept fewer flags. The rest of this row is about detectors, supporting both v1 (`folo-n`..`folo-x`) and v2-Iso (`folo2-n`..`folo2-x`) architectures locally, or v1 (`folo-n`..`folo-x`) with explicit integer `--batch` on a connected cloud provider (`--cloud <CONNECTION_ID>`, docs/CLOUD.md). `--recipe standard\|frontier\|vit\|convnext` selects a built-in zero-teacher training recipe (local runs only; conflicts with `--cloud` and `--resume`): `standard` (default) keeps the unified `for_arch` defaults; `frontier` (`folo2-*` only) enables the full zero-teacher FOLO v2 CNN breakthrough stack (Looped-FDR `2` loops + cls-context + 4-edge bilinear sampling, mHC neck, IoU head, FullPAD-Lite, `SparseQueryRefiner` `K=300` / `2` layers + CDN `1.0` + aux `0.5`, MAL `gamma=1.5`, DFL-OT `0.25`, GoLSD `0.5`, eps-free STAL `16 px`, LSJ `0.1..=2.0` with 6-epoch taper, multi-scale `0.25` interval `16`, `keep_last_epochs=5`, Power EMA, cosine LR); `vit` (`folo2-*` only) builds on `frontier` with a scale-matched ViT+STA backbone (`vit_t` on `n`/`s`, `dinov2_s_reg4` on `m`/`l`/`x`), Rich-STA detail refinement (`v2_sta_rich=true`), `grad_checkpoint=true`, and `optimizer=auto` (which resolves to AdamW + LLRD under rule 7); `convnext` (`folo2-*` only) is the same with a ConvNeXt backbone instead (`convnext_t` on `n`/`s`/`m`, `convnext_s` on `l`, `convnext_b` on `x`), meant to start from `--weights` of `scripts/convert_backbone.py`. Both keep the backbone of `--weights` that have one of that kind. Explicit flags and `--set` always apply after `--recipe` and cleanly override any recipe field; passing `frontier`, `vit` or `convnext` on a v1 `folo-*` model is `invalid_config` (exit 2). With `--cloud`, `--offer` picks a GPU offer (default: cheapest in-stock offer), `--max-hours` (`0.25..=720`, default `12`) bounds wall time, `--disk-gb` (`10..=4096`) sets instance disk size, and `--max-preempt-retries` (`0..=20`, default `3`; `0` disables automatic spot-preemption recovery) configures spot auto-resume; all of these but `--max-hours` require `--cloud`, `--cloud` conflicts with local `--resume` and explicit local-only flags (`--recipe`, `--project`, `--workers`, `--cache`, `--teacher`, `--vfm-dir`, `--set`, `--device`, `--lrf`, `--cos-lr`, `--lr-schedule`, `--warmup-epochs`, `--patience`, `--auto-batch-target`) as well as `--format voc`, `--batch auto`, and `folo2-*` models, and explicit `--server`/`--data-dir`/`--token`/`--tls-ca` without `--cloud` are refused; cloud progress and `done` records surface `cloud_preemption` (`retries`, `max_retries`, `recovering`, `preempted_instances`). Arguments mirror `TrainConfig` in `docs/API.md` (the server builds this command from a run's config: `GET /api/runs/{id}/cli`); `--batch auto` probes live GPU VRAM and per-buffer `wgpu::Limits` at startup (`--auto-batch-target` sets the utilization fraction in `0.25..=0.95`, default `0.80`, and requires `--batch auto` or `--set auto_batch=true`), choosing the largest safe micro-batch and matching gradient accumulation (on CPU, falls back to the default batch size with a log line); with `--json` it emits an `{"event":"auto_batch", ...}` record and attaches `"auto_batch"` to the final `"done"` record with `probed`, `chosen_batch`, `grad_accum`, `effective_batch`, `target_utilization`, `fallback: "cpu"` on fresh CPU runs, `resumed: true` when continuing an auto-batch checkpoint with `--resume`, and (on fresh GPU runs) full VRAM/headroom diagnostics. `--format` reads `--data` as YOLO or COCO when a folder has both (default `auto`: detect); `--workers` (default: the logical CPU count, at most 16; also for `val`) sets the loader threads, which never change the batches; `--cache ram` keeps the training images decoded and resized in memory between epochs (the same batches; refused before training starts, with the sizes, when it needs more than 80% of the available memory; a resume may change it), and `--cache disk` keeps them in files under `$FOLO_CACHE_DIR/images` (default `~/.folo/cache/images`), shrunk to the training size, for datasets that do not fit in memory (the same batches; the next run on the same images starts with them; see [Caches](#caches)); `--hsv` takes `h,s,v` or three values; `--arch` is an alias of `--model`, which accepts `folo-n..folo-x`, `folo2-n..folo2-x` for scratch training, or a local `.folo` file for transfer. Pass a published name with `--weights`. `--weights W` (a `.folo` file or a published name such as `folo-n`, see [Weights](#weights)) starts from those weights and takes their architecture (with an explicit `--model` it is a usage error); tensors whose shape or class list differ (the class outputs, for another dataset) keep their fresh initialisation, and the run logs `transferred N of M tensors`. Runs go to `<project>/<name>/` (default name `<dataset>-<arch suffix>`, numbered when it exists): `folo-train.json` and `train.lock` (what `folo stop` checks, see `stop`), `config.json`, `metrics.jsonl` (every event, every step), `weights/last.folo` and `weights/best.folo` (full checkpoints: EMA, optimizer, schedule), `weights/step.folo` (opt-in mid-epoch weights snapshot with live + `ema.*` weights when `--set save_every_steps=N` is set; leaves `last.folo` untouched), `weights/epoch_NNN.folo` (opt-in rolling unfused epoch weights snapshots with live + `ema.*` weights when `--set keep_last_epochs=N` is set, retaining the `N` most recent epochs for `folo weights soup --recalibrate-data`), `samples/epoch_NNN.json`. Live view: epoch bar, losses, img/s, ETA and one table row per epoch (P, R, mAP50, mAP50-95). `--json` prints every event as a record: `{"event":"status"\|"step"\|"epoch"\|"log", ...}` with the API.md payload fields (`step`s throttled to about 10 per second, the last batch of each epoch always sent, so a slow run gets one per batch; `metrics.jsonl` has every step), then `{"event":"done", "status", "run_dir", "epochs_completed", "epochs", "early_stopped", "best", "best_metrics", "weights", "resolved"}` (`best_metrics` is API.md's `Epoch.val`, with `best_f1_conf`; `resolved` is API.md's `Run.resolved`: the optimizer, effective `lr0`, momentum / betas, MuSGD's step weights, scaled weight decay, accumulation and warmup the run trained with). `--json-events epoch` leaves the `step` records out (status, epoch, log and done only: about 1 KB per epoch instead of one record per batch; a 15-epoch run of 50 batches drops from about 140 KB to 15 KB). `--resume runs/<name>` continues the run in that folder from its `weights/last.folo`, which can also be given itself, with the stored settings (bit-exactly when the data, the device, the distillation settings and the teacher's weights are the same as before): only `--workers`, `--device`, `--data`, `--format`, `--cache`, `--project`, `--json-events`, `--max-hours`, `--teacher`, `--vfm-dir` and `--set distill.*` (below) may differ (left out, `--workers`, `--device`, `--data`, `--format` and stored distillation settings keep the run's; if the dataset has moved, pass its new path with `--data`), any other flag given must repeat the run's value (a changed one is `invalid_config`, exit 2, naming the flag and both values; `--weights` and `--recipe` are refused: the run continues from its checkpoint), and a run that completed (all epochs, or stopped early) is `run_not_resumable` (exit 1) with the command that trains further (`--model <run>/weights/best.folo`; as in every command a hint prints, a path with anything but ASCII letters, digits and `-_./:`, such as a space, is in double quotes, so the command pastes into PowerShell, cmd or a POSIX shell when the path has none of `"`, `$`, `` ` ``, `%`, `!`, `\`, a typographic double quote or a control character; a path with one of those is not put in the command: it shows `<model>` there and gives the path after it, for the person to quote for their shell), as MCP and `POST /api/runs` answer. Stopping: Ctrl+C, on Windows also Ctrl+Break (what a script can send to a child started in its own process group), or `folo stop <run_dir>` from another process stops after the current batch, keeps the last epoch's checkpoint and ends with `status: stopped` and the `done` record (`completed` when the request comes after the last batch); a second interrupt exits at once. A new run that fails before its first checkpoint (a bad device, a GPU out of memory) removes its run folder. `--optimizer auto` (the default; `auto` rule 7, docs/MODEL.md §8.2 & §11.5) picks AdamW (`lr0 = 5e-4`, `β1 = 0.9`, `warmup_bias_lr = 0`, `weight_decay = 0.05`, and default `backbone_lr_scale = 0.5` + `backbone_layer_decay = 0.85` when untouched) for `folo2-*` runs with a ViT or ConvNeXt backbone (from scratch or inherited via `--weights`), and picks MuSGD at `lr0` 0.012 on CNN `folo2-*` from scratch and `lr0` 0.01 otherwise, momentum 0.937 and a bias warmup LR of 0.1, with Muon / SGD step weights 0.5 / 0.5 from scratch and 0.2 / 1.0 with `--weights` (rule 6 used MuSGD for ViT too; rule 5 used 0.01 for every run; rule 4 used 0.2 / 1.0 for every run; rule 3 picked MuSGD only over 10,000 optimizer steps and AdamW below; rules 1 and 2 SGD for long runs; a run resumes with the rule it started with), scaling for the batch with gradient accumulation, so `--lr0` only matters with `--optimizer sgd`, `adamw` or `musgd` (MuSGD: SGD plus Ultralytics 8.4's Muon update on every conv weight, the head's class branches at 3x the LR; docs/MODEL.md §8.2); the run's `config.json` has what is used (`optimizer.type`, `optimizer.lr0`, `accumulate`, and all of it as `resolved`, API.md's `Run.resolved`; `train` holds the settings as given) and its first log line says the same. A run too short to learn (from scratch with fewer than 200 optimizer steps, or a warmup over half of the run; docs/MODEL.md §8.4) gets a `warning:` line right after the first log line (a `log` record with `level: warn` under `--json`; `warnings` in `config.json`). `--device auto` (the default; also for `val` and `predict`) uses the GPU when folo-gpu finds one (the model, its optimizer state, EMA, gradient buffers and the detection loss all run there; batches are staged on a thread and uploaded as `u8`), else the CPU, also with [only a software adapter](GPU.md#device-gpucontext); `--device gpu:<n>` without a usable adapter is `device_not_found` (exit 3; the hint lists the devices this machine has). GPU ordinals count this machine's hardware GPUs best first, each card once. When `FOLO_GPU_ADAPTER` picks a card, that card becomes `gpu:0` and the others keep their order, so `gpu:0` is the same card for `--device auto`, `--device gpu`, `--device gpu:0`, `--device gpu:0,1`, `folo serve` and the Python SDK. For local multi-GPU training on a multi-GPU workstation or server (2 to 8 GPUs), pass comma-separated GPU ordinals (`--device gpu:0,1`, `--device gpu:0,1,2,3`, or `--device gpu:0,gpu:1`) or `--device gpu:all` (every top-tier local hardware GPU under those same ordinals; when a machine has only one hardware GPU, `--device gpu:all` takes the standard single-GPU `Trainer` path with zero swarm overhead and records the resolved `gpu:<n>` ordinal in checkpoints). With 2 or more GPUs, `folo train` automatically runs synchronous local SGD in-process over `LocalExchange` (zero networking, deterministic rank-ordered `f64` weighted averaging, partitioned `--workers` across ranks with full `--workers` kept for rank-0 validation), supporting `--weights`, `--resume` (remembering the multi-GPU device list in the checkpoint when `--device` is omitted, or overriding with any matching-width device list), `--amp`, per-GPU `--batch auto` (selecting the tightest safe micro-batch across all participating GPUs), Ctrl+C / `folo stop`, and `--json` progress from rank 0; duplicate GPU ordinals (`gpu:0,0`), mixed CPU/GPU lists (`cpu,gpu:0`), empty entries, or more than 8 GPUs fail with `invalid_config` (exit 2). `--amp` trains in mixed precision (docs/MODEL.md §8.8: f16 activations, convolutions and matrix products on the GPU's tensor cores, f32 master weights, optimizer state, loss, BatchNorm statistics and EMA, dynamic loss scaling; about 1.6x (folo-n) to 1.85x (folo-s) the f32 training step and 40% less memory, docs/BENCHMARKS.md). It asks for tensor cores itself (as `--tensor-cores` does for `predict`), also when resuming a mixed-precision run; without them (the CPU, another GPU) the run is `not_supported` (exit 4) before anything is written. Each epoch logs the loss scale and the optimizer steps skipped for gradient overflow (the first few steps of a run usually are). A new run without `--amp` at 640 px or more prints one `note:` line if the GPU's tensor cores are on, so that `--amp` would work; `--set amp=false` turns the note off. Smaller images get no note, because `--amp` saved no time at 320 px, though it needs less memory at every size. `--head o2o` (alias `end2end`; `TrainConfig.head`; default: the `--weights` file's head, else `o2m`) adds the NMS-free one-to-one head and trains with dual assignment (docs/MODEL.md §6.6: the one-to-many loss plus the one-to-one loss, weighted from 0.8 / 0.2 to 0.1 / 0.9 over the run; the reported losses are the weighted sums); validation, `best.folo`, `val` and `predict` then use the one-to-one head without NMS. Fine-tuning such a model from `o2m` weights (`--weights`) starts the one-to-one branch as a copy of the one-to-many head. `--teacher T` (a `.folo` file, a published name such as `folo-s`, see [Weights](#weights), or a comma-separated ensemble `t1.folo,t2.folo`) distils from that frozen teacher (docs/MODEL.md §8.9: the student also learns the teacher's class probabilities and DFL distributions at the shared anchors; training only, the weights and their format do not change): it sets the `train` key `distill` to `{"teacher": T, "cls_gain": 0.5, "dfl_gain": 1.5, "temperature": 4.0}` (a file is stored as an absolute path, a published name as given), which `--set distill.<key>=<value>` then changes (e.g. `--set distill.temperature=2`, or `--set distill.teacher_weights=[0.5,0.35,0.15]` for non-uniform multi-teacher ensembles; the gains must lie in 0 to 1e6, temperature in 0.05 to 100, and `teacher_weights` finite strictly positive with length matching the teacher list, else `invalid_config`). `--vfm-dir DIR[,DIR2]` enables VFM feature distillation from one or more compatible `.fvfm` banks with or without `--teacher` (docs/MODEL.md §8.9, docs/DATA.md). The CLI enables P5 cosine with `distill.vfm_gain=1.0`. Set it to zero to disable that term. Add `--set distill.vfm_p4_gain=0.5`, `--set distill.vfm_p3_gain=0.25` or `--set distill.vfm_rel_gain=0.5` for P4 cosine, P3 cosine or unprojected P5 patch affinity respectively. All three default to zero. Each uses the same bank at every batch resolution, including with `--set multi_scale=0.25`. Every detector teacher needs the student's number of classes, `reg_max` and strides (any scale: folo-s for folo-n), else the run fails before training (`invalid_config`); a published name that is not downloaded is `weights_not_found` with the pull hint. It runs on the training device (f16 with `--amp`) and runs once per batch while distillation is active. Each active epoch logs `distillation cls … dfl … [cwd … ][vfm … ][vfm_p4 … ][vfm_p3 … ][vfm_rel … ][iou … ]` (or `distillation [vfm … ][vfm_p4 … ][vfm_p3 … ][vfm_rel … ]` for standalone VFM; weighted terms, also for the first and last quarter of the epoch). With `--head o2o` the detector teacher term is part of the one-to-many loss, so the dual loss weights it by that branch's 0.8 to 0.1 (the logged terms are not weighted). Distillation settings are stored with the run: `--resume` loads them again (a run whose teacher or VFM bank is gone fails, and so does one whose teacher file has changed, until `--teacher` names it again: [FORMAT.md](FORMAT.md#weights-files-a-run-used)), and `--resume CKPT [--teacher T] [--vfm-dir DIR[,DIR2]] [--set distill.<key>=<value>]...` is a resume override: distillation is on (or its teacher, VFM bank or gains changed) from the resumed epoch on, and the run's `config.json` and later checkpoints record it (with `--teacher` or `--vfm-dir`, a run that already distilled keeps its other stored gains unless `--set distill.*` changes them; `--set distill.*` alone changes a distilling run's gains, or enables standalone VFM when `distill.vfm_dir` is set). The teacher is not part of the optimizer state and `distill_adapter.*` parameters are cleanly added/replaced/dropped on resume while preserving live model weights, EMA, and model optimizer state; without these flags a resumed run keeps what its config stored. `--set KEY=VALUE` (repeatable) sets any other key of the run's `config.json` `train` object (docs/MODEL.md §8.1), nested keys dotted, after the other flags: e.g. `--set momentum=0.9`, `--set loss.cls_gain=1.0`, `--set loss.tal.topk=13`, `--set augment.degrees=5`, `--set auto_rule=4`, `--set warmup_floor=100` (the 100-iteration warmup floor of runs made before the key; default 0), `--set ema_run_fraction=0` (a fine-tune's EMA averages over the default 10,000-step window instead of a quarter of its optimizer steps, docs/MODEL.md §8.5; the configuration log line names the window), `--set musgd.muon=0.5` (MuSGD's step weights, docs/MODEL.md §8.2), `--set o2o_attached_epochs=10` (`--head o2o` only: the one-to-one loss also trains the backbone for the first 10 epochs, §6.6), `--set loss.tal.beta=4` (with `--head o2o`, `loss.tal.alpha`, `beta`, `eps` and `min_box_size` apply to both branches unless `o2o_keeps_tal` is `false`, `topk` and `topk2` to the one-to-many branch only, §6.6), and the opt-in Wave-7 and math-suite recipe keys (`loss.mal_gamma`, `loss.nwd_weight`, `loss.cls_loss=vfl|qfl`, `loss.vfl_alpha`, `loss.vfl_gamma`, `loss.qfl_beta`, `loss.box_loss=rpiou|saeiou|inner_ciou|wiou_v3`, `loss.rpiou_beta`, `loss.rpiou_kappa`, `loss.rpiou_delta`, `loss.dfl_ot_weight`, `loss.dfl_crps_weight`, `loss.tal.nwd_weight`, `loss.tal.stal_min_px`, `loss.tal.eps_free`, `loss.golsd_weight`, `loss.golsd_temp`, `loss.pseudo_weight_gamma`, `loss.pseudo_ignore_below`, `musgd.ortho=polar4|polar5|polar3_cs9|ns5`, `musgd.geo=geo`, `musgd.normuon_beta2`, `musgd.cautious`, `ema_mode=power`, `decoupled_wd`, `cautious_wd`, `wd_eff`, `gauge_norm`, `bn_freeze_close_mosaic` (freezes BatchNorm running stats on closed-mosaic epochs and automatically skips `ema_bn_recalibrate_batches` on those epochs), `cls_lr_close_scale`, `backbone_lr_scale`, `backbone_layer_decay`, `freeze_backbone_epochs`, `lr_schedule=linear|cosine|wsd|one_cycle|cosine_restarts`, `wsd_decay_fraction`, `wsd_tail=cosine|linear|sqrt`, `restarts_cycles`, `dfl_margin`, `tiny_box_prior`, `v2_plus`, `v2_iou_head`, `v2_spd_stem`, `v2_fullpad`, `v2_fdr_loops`, `v2_mhc_neck`, `v2_wide_p5`, `v2_spatial_pe`, `v2_area_attn`, `v2_aifi_layers`, `v2_fdr_cls_ctx`, `v2_fdr_edge_sample`, `v2_vit_backbone` (`dinov2_s\|dinov2_s_reg4\|dinov2_b\|dinov2_b_reg4\|dinov2_l_reg4\|vit_t`), `v2_sta_rich` (`true` adds Rich-STA P2/P3 detail refinement; needs a ViT backbone), `v2_convnext_backbone` (`convnext_t\|convnext_s\|convnext_b`; not together with `v2_vit_backbone` or `v2_sta_rich`), `v2_sparse_refine_k`, `v2_sparse_refine_layers`, `v2_sparse_refine_iter`, `sparse_aux_gain`, `sparse_cdn_gain`, `sparse_cdn_groups`, `iou_loss_gain`, `aux_head_gain`, `transfer_load_ema`, `transfer_match_classes`, `transfer_bias_lr_cap`, `ema_bn_recalibrate_batches` (clean-batch EMA BatchNorm recalibration at close-mosaic and final epochs; automatically skipped on closed-mosaic epochs when `bn_freeze_close_mosaic=true`, and keeps `backbone.*` BatchNorms frozen in eval mode while `epoch < freeze_backbone_epochs`), `multi_scale`, `multi_scale_interval`, `save_every_steps` (opt-in mid-epoch progress log and atomic `weights/step.folo` snapshot every `N` global optimizer steps; `0` disables), `keep_last_epochs` (opt-in rolling retention of the last `N` in `0..=100` unfused `weights/epoch_NNN.folo` snapshots for SWA model soups; `0` disables), `repeat_factor_t` (opt-in class-balanced Repeat-Factor Sampling threshold in `0.0..=1.0`, e.g. `0.001`; `0` disables), `grad_checkpoint` (opt-in per-block gradient checkpointing for ViT and ConvNeXt backbones during training, cutting peak VRAM (~60% measured on ViT) with zero inference or `.folo` model-config change; no-op on CNN/v1), `augment.scale_min`, `augment.scale_max`, `augment.decay_epochs`, `augment.copy_paste`, `augment.copy_paste_min_weight`, `augment.blur_prob`, `augment.gray_prob`, `augment.erasing_prob`, `augment.bgr_prob`, `augment.cutmix`, `augment.perspective`, and with `--teacher` (single file, published name, or comma-separated ensemble `path1.folo,path2.folo`) and/or `--vfm-dir` (single `.fvfm` folder or comma-separated folders): `distill.teacher_weights`, `distill.bckd_gamma`, `distill.background_cls_scale`, `distill.gt_verify`, `distill.cross_kd_gain`, `distill.cwd_gain`, `distill.cwd_temperature`, `distill.iou_gain`, `distill.vfm_dir`, `distill.vfm_gain`, `distill.vfm_p4_gain`, `distill.vfm_p3_gain`, `distill.vfm_rel_gain`, `distill.close_scale`, `distill.anneal`, docs/MODEL.md §7.2 / §7.4 / §8.1 / §8.2 / §8.4 / §8.5 / §8.9 / §11.5 / §11.6 / §11.7 / §11.8); the value is read as JSON when it parses, else as a string; an object value is merged into the key's object (`--set 'loss={"cls_gain":1.0}'` leaves the other loss keys as they were). An unknown key (at any depth, also inside an object value) or a value of the wrong type is `invalid_config` (exit 2, listing the keys there are), and so is `--set` with `--resume` (a resumed run keeps its settings; only `distill.*`, the resume override above, may change) and a key whose flag does more than set it (`name`, `dataset`, `data_format`, `arch`, `device`, `amp`: the message names `--name`, `--data`, `--format`, `--model`, `--device` or `--amp`; only `amp=false` is taken, in a run without `--amp`, and turns off the note about it). |
| `stop RUN_DIR` | works | Asks the `folo train` that owns `RUN_DIR` (its `run_dir`) to stop after its current batch: writes `RUN_DIR/stop`, which the trainer polls every 200 ms and removes when the run ends. Returns at once with `{"event":"stop_requested","run_dir","stop_file"}`; the training process then ends with `status: stopped`, or `completed` when the request comes after its last batch (during the final validation or the last checkpoint: completion wins, as for `POST /api/runs/{id}/stop`). Asking again while it runs is the same answer, and a stop file already there is left as it is. `folo stop` reads no training output: a run folder is one with `folo-train.json`, which `folo train` writes when it reserves (or resumes) the folder, and the run is live while its `folo train` process holds the OS lock on `train.lock` there (from that moment through setup, training and the final validation until the process ends; the OS releases it when the process is killed). A folder without `folo-train.json` (any other folder, and run folders of FOLO versions before it) is `run_not_found` (exit 3): a run of an older FOLO gets the file when it is resumed with this version (`folo train --resume <run_dir>`), and a finished one needs no stop. A run folder whose lock nobody holds (the run ended, or its process died) is `run_not_active` (exit 1), and a stop file left there is removed (also the one `folo stop` wrote if the run ended as it asked). A FOLO server's run folder (its `run.json`) is the CLI's to stop while a `folo train` process holds it (a server run resumed in place with `folo train --resume`), else the server's: `run_owned_by_server` (exit 1), with the hint to stop it in Studio or with `POST /api/runs/{id}/stop`. None of these writes anything. `folo train --resume` never overwrites a `folo-train.json` that FOLO did not write: it is `usage` (exit 2), naming the file to move or rename, and changes nothing. A second `folo train --resume` of a run that is training is `run_active` (exit 1). The portable way for a script to stop training, on Windows too. |
| `val --model W --data D [--preset fast\|balanced\|accurate] [--split val] [--batch 32] [--imgsz <model's>] [--rect \| --fit-area \| --auto-size] [--refine-edges [--edge-max-area-frac FRAC] [--edge-table FILE] \| --no-refine-edges] [--paired-imgsz PX] [--pyramid-sizes A,B,C,D] [--refine-pyramid] [--adaptive-pyramid \| --adaptive-pair] [--tta-hflip] [--conf 0.001] [--iou N] [--agnostic-nms] [--max-det 300] [--fusion none\|vote\|dfl\|sebf\|w2] [--fusion-iou 0.75] [--score none\|consensus\|elc\|dfl-consensus\|dfl-repulse\|dfl-cgr\|dfl-cgr-diou\|dfl-loop\|dfl-rank] [--rank-table FILE] [--no-embedded-tables] [--iou-alpha 0.5] [--iou-rank-blend 0.0] [--head o2m\|o2o] [--device auto] [--half \| --precision f32\|f16\|int8] [--tensor-cores] [--workers N] [--coco] [--save-json FILE] [--save-thresholds FILE] [--diagnostics] [--worst N] [--diag-conf 0.25] [--diag-tp-iou 0.50] [--diag-bg-iou 0.10]` | works | mAP@0.5, mAP@0.5:0.95, precision and recall (docs/METRICS.md) of the weights' EMA (fused) on a split, overall and per class. Defaults to `--preset balanced` (checkpoint-aware: SEBF + DFL-Rank at IoU `0.78` on verified COCO `o2m` checkpoints, model-free SEBF on custom/`iou_head` `o2m`, top-k on `o2o`; use `--preset fast` for legacy plain NMS at IoU `0.70`, or `--preset accurate` to add RGB edge refinement on verified COCO `o2m` and analytical `dfl-loop` on custom `o2m`), keeping square validation canvases (`--rect` opts in) and `conf 0.001` unless overridden. Thresholds and sizes are validated before the model or dataset is opened: `--fusion-iou` outside `0..=1` is `usage` (exit 2), and `--conf` / `--iou` / `--iou-rank-blend` outside `0..=1`, `--iou-alpha` outside `[0, 1)`, `--edge-max-area-frac` outside `(0, 1]`, an invalid `--edge-table` JSON file, `--iou-rank-blend > 0` or a 27-feature `--rank-table` with `--iou-alpha > 0`, `--rank-table` with `--score` other than `dfl-rank`, `--max-det 0`, `--batch 0` or `--imgsz` not a positive multiple of 32 is `invalid_config` (exit 2). Calibrated global and per-class F1 confidence thresholds are always computed and emitted in `--json` as `thresholds: {"global":{"best_conf","best_f1","precision","recall"},"macro_f1","per_class":[{"class","name","best_conf","best_f1","precision","recall","truths","preds"}]}` (and summarized concisely in human output); `--save-thresholds FILE` writes that calibration JSON atomically together with `calibration_settings` (`preset`, `head`, `fusion`, `score`, `rank_table` when a custom `--rank-table` is active, and `edge_table` when a custom `--edge-table` is active) so `folo predict --thresholds FILE` can detect score-rule, rank-table, edge-table, or head mismatches (creating parent folders after validation, refusing collisions with `--model`, `--save-json`, `--rank-table`, or `--edge-table`, and emitting `thresholds_saved` in `--json`). Passing `--diagnostics` or `--worst N` (implies `--diagnostics`; default 10) diagnoses every evaluated image into true positives, false negatives, localization errors, class confusions, duplicate detections, and background false positives, prints a worst-failing-images table, and adds a `diagnostics` object (`conf`, `tp_iou`, `bg_iou`, `images_diagnosed`, `failing_images`, `summary`, `worst_images`) to the `--json` output (configurable with `--diag-conf`, `--diag-tp-iou`, `--diag-bg-iou`). Only that split is opened and checked (`folo_data::open_splits`: COCO's val2017 without probing the 118 287 train2017 images; with the other `val` changes of the same release, `folo val` of the original Nano checkpoint on COCO val2017 takes 8.9 s instead of 29.6 s on a quiet machine, and 10.8 s instead of a median 92 s with 20–24 cores busy elsewhere: docs/BENCHMARKS.md, docs/notes/hill/trainer-data.md); its classes are the full dataset's. `W` is a `.folo` file or a published name (see [Weights](#weights)). One JSON object with `--json`: `{"model","data","split","imgsz","images","skipped_images","boxes","map50","map50_95","precision","recall","best_f1_conf","thresholds","thresholds_saved"?,"per_class":[{"class","name",...}],"device","dtype","head","preset","fusion","score","rank_table"?,"rank_table_features"?,"edge_max_area_frac"?,"edge_table"?,"edge_table_fingerprint"?,"iou_alpha","iou_rank_blend"?,"agnostic_nms"?,"effective","seconds","coco","diagnostics"?}` (`dtype`: `f32`, `f16` with `--half` or `--precision f16` where the GPU computes in it, or `int8` with `--precision int8`; `head`: the branch evaluated, the model's unless `--head` says otherwise: `o2o` (top-k, no NMS, docs/MODEL.md §6.6) for a model trained with `--head o2o`, where `--head o2m` evaluates its one-to-many branch with NMS; `--head o2o` on an `o2m` model is `invalid_config`). `skipped_images` counts the images of the split that are missing, unreadable or have a broken label: they are not part of the result, and a warning says how many there are, where possible with one of them as an example. Other splits do not count. Only detectors and models for [depth](#depth) and [semantic segmentation](#semantic-segmentation) report it so far: for the other tasks, the missing key does not mean that every image was used. On a COCO dataset, `--coco` adds the pycocotools-exact evaluation (docs/METRICS.md, Full COCOeval: original-image boxes, crowd regions, annotation areas) as `coco: {"ap","ap50","ap75","ap_small","ap_medium","ap_large","ar1","ar10","ar100","ar_small","ar_medium","ar_large","images","truths","crowd","detections","missing_images","annotations","per_class":[{"class","name","truths","ap","ap50"}]}` (`null` without `--coco`) and prints `COCOeval.summarize()`'s table; GT images the loader skipped count with no detections (`missing_images`). `--save-json FILE` writes the detections as a COCO results file (`[{"image_id","category_id","bbox":[x,y,w,h],"score"}]`, original-image pixels, full f32 precision) for pycocotools; its folder is created once the split, model config and COCO category mapping pass validation and before the evaluation runs, and a folder that cannot be created or a folder in the file's place is refused then (whether the file itself can be written shows only after the evaluation). Both `--coco` and `--save-json` need exactly one COCO annotation file for the split (usage error otherwise) and validate the ground truth up front before inference: the model's classes must match the dataset's full class order, `categories` must be non-empty, and every annotation's `category_id` must be declared in the split's `categories` (a split JSON declaring a valid non-empty subset of the dataset's categories is accepted and only evaluates/writes those declared categories; mismatches fail with `invalid_dataset`, exit 1). `--half` (also for `predict`): half-precision inference, f16 weights and activations with f32 accumulation, on a GPU with `shader-f16` (an f16 export is uploaded as it is; other files are fused in f32 and converted); elsewhere it runs in f32 and prints a `note:` on stderr. On trained models f16 mAP is within 0.002 of f32 (docs/BENCHMARKS.md). `--precision` (also for `predict`) is `f32` (default), `f16` (the same as `--half`, which it excludes) or `int8`: the backbone and neck in int8 on the CPU (docs/MODEL.md §9.6) with the calibration `folo quantize` stored in the file (a file without one is `invalid_weights` with a hint; `--device auto` picks the CPU and a GPU device is a usage error); `dtype` reads `int8`. int8 is fastest on a CPU with AVX-512 VNNI or AVX-VNNI; CPUs with AVX2 only (or AVX2+VNNI CPUs when `FOLO_Q8_NO_VNNI` is set in the environment) use the AVX2 path, and other CPUs (or whenever `FOLO_Q8_SCALAR` is set, which takes precedence over `FOLO_Q8_NO_VNNI` and `FOLO_Q8_NO_AVX512`) take the portable path — a `note:` on stderr names the active kernel and any override when running outside the VNNI fast path. `--tensor-cores` (also for `predict`; the same as `FOLO_GPU_TENSOR_CORES=1`) runs the `--half` model's convolutions and matrix products on the GPU's tensor cores (wgpu's experimental cooperative matrices, docs/GPU.md) also on GPUs and drivers where that is not the default; where they are not available, or without `--half`, it prints a `note:` and runs the regular kernels. `--half` alone prints one only when the tensor cores should run on this GPU but failed to start, which makes it slower. Same mAP bound. `--agnostic-nms` (also for `predict`) lets a box suppress overlapping boxes of every class and adds `agnostic_nms: true` to the record; the `o2o` head runs no NMS, so there it only applies where several views or tiles are merged, and a `note:` says so. `--max-det N` keeps the `N` best detections per image (COCO's AP reads the best 100 of each class's; more lets low-scoring boxes of busy images count). `--fusion` (also for `predict`, resolved from `--preset` unless passed explicitly; recorded as `fusion`) refines each box NMS keeps from the candidates it suppressed (docs/MODEL.md §9.4): `vote` moves each edge to the score-weighted mean over the kept box's cluster (its class's candidates with IoU `>= --fusion-iou` with it; outside `0..=1` is a usage error), `dfl` weighs each member's edge by its score times the certainty of its DFL distribution on that side, `sebf` (Student-t Exclusive Box Fusion) restricts fusion to exclusively owned cluster members weighted by `score · IoU^4 · precision` with 1-step Student-t (`ν = 3`) IRLS outlier rejection, and `w2` computes a closed-form Wasserstein-2 Gaussian Box Barycenter over NMS-owned clusters; scores, classes and which boxes are kept do not change. On COCO val2017, `--fusion dfl --iou 0.65 --max-det 1000` adds about 0.002–0.004 AP (folo-s, folo-n; intervals in docs/notes/hill/r3-fusion.md). `--score consensus` (also for `predict`, resolved from `--preset` unless passed explicitly; recorded as `score` by `val`) scales each kept box's score by the score mass of the candidates of its class at IoU at least 0.75 with it (a fixed cutoff, not `--fusion-iou`) and re-sorts (docs/MODEL.md §9.4); boxes, classes and which boxes are kept do not change, with or without `--fusion`. **The score scale changes**: a box that fired alone is divided by up to 3.16, so a threshold on the returned score, and `val`'s precision, recall and best-F1 confidence, mean something else with it on. `--conf` and `--max-det` still act on the class score, before it, so `--max-det` picks the boxes and the rule only re-ranks them. On COCO val2017 it adds 0.001–0.002 AP (folo-s, folo-n v5; intervals in docs/notes/hill/r6-consensus.md). `--score elc` (exclusive logit-space consensus), `--score dfl-consensus` (adding scale-free fused DFL precision), `--score dfl-repulse` (power-weighted exclusive consensus with DFL Shannon entropy, cross-stride agreement, and greedy log-survival soft repulsion on output boxes; best with `--fusion dfl --iou 0.75 --max-det 1000`), `--score dfl-cgr` / `dfl-cgr-diou` (confidence-gated greedy repulsion weighting each suppressor by `p_m^{0.25}` with `γ = 3.0`, using plain IoU or `max(0, DIoU)` respectively; best with `--fusion sebf --iou 0.78 --max-det 1000`, adding `+0.0076` AP on the historical Nano v5 checkpoint and `+0.0065` AP on the original Small checkpoint over default NMS), `--score dfl-loop` ([four rounds of support and duplicate competition](notes/loop-decoder.md) on the final boxes, tested with `--fusion sebf --iou 0.78 --max-det 1000`) and `--score dfl-rank` ([loop plus a frozen COCO-trained scorer](notes/rank-decoder.md)) restrict each cluster to candidates exclusively suppressed by that kept box and preserve the `[0, 1]` score scale (docs/MODEL.md §9.4). `--rank-table FILE` (also for `predict`) loads a runtime JSON DFL-Rank readout table emitted by `bench/fusion/train_rank.py` (`25`-feature base or `27`-feature IoU-aware); it requires `--score dfl-rank`, and a `27`-feature IoU table additionally requires `--iou-alpha 0.0` and a FOLO v2 `iou_head` model (failing closed otherwise). `--iou-alpha` (also for `predict`, default `0.5`, in `[0, 1)`) controls FOLO v2 `iou_out` pre-NMS score fusion `p_cls^(1 - alpha) * p_iou^alpha`; passing `--iou-alpha 0.0` cleanly skips pre-NMS IoU score fusion (and skips downloading `iou_raw` on the GPU when `--iou-rank-blend 0.0` and no 27-feature `--rank-table` is active) so `--score dfl-rank` sees unshifted class probabilities. `--iou-rank-blend` (also for `predict`, default `0.0`, in `[0..=1]`, requires `--iou-alpha 0.0`) applies opt-in post-rescoring logit calibration `sigmoid(logit(p_rank) + beta * (logit(p_iou) - logit(p_cls)))` on IoU-head models without disturbing `DFL-Rank`'s inputs. `--head o2o` ignores `--fusion` and `--score`. Score both views together with [`--paired-imgsz PX`](notes/paired-views.md) and return `paired_imgsz` in JSON. [`--pyramid-sizes A,B,C,D`](notes/pyramid-views.md) replaces `--imgsz` and `--paired-imgsz` with four square passes. Views two and four are mirrored. The result reports `pyramid_sizes` and uses the first side for `imgsz`. Add [`--refine-pyramid`](notes/pyramid-readout.md) with `--pyramid-sizes` to adjust confidence and box edges after matching and before final filtering. [`--adaptive-pyramid`](notes/pyramid-readout.md#selective-fourth-view) requires `--pyramid-sizes` with the fourth size strictly largest. It includes refinement and uses small boxes and confidence in the first two views to decide whether to run the fourth. The first three always run. This adds `adaptive_pyramid` (true) and `fourth_view_images` (image count). [`--adaptive-pair`](notes/pyramid-readout.md#choosing-the-second-view) requires four strictly increasing `--pyramid-sizes` and conflicts with `--adaptive-pyramid`. It runs A then one of B, C or D per image. B and D are mirrored. JSON adds `adaptive_pair` (true) and `second_view_images` (counts for B, C, D). All refined modes set `refine_pyramid` to `true` in the JSON result. Add `--tta-hflip` to evaluate both original and horizontally mirrored views (`2` views on single-scale, `4` views with `--paired-imgsz`, or `8` views `4 scales × 2 flips` with `--pyramid-sizes`, composing with `--refine-pyramid`, `--refine-edges`, `--fusion`, and `--score`; sets `"tta_hflip": true` in JSON). For a training checkpoint, the JSON result has `epochs_completed` and `epochs`, as in `describe MODEL.folo`, and the text says `12 of 30 epochs completed`. [Depth models](#depth) have their own metrics, `--depth-scale STEPS` and `--median-scaling`. So do models for [semantic segmentation](#semantic-segmentation), without flags of their own. |
| `predict --model W (SOURCES... \| --stdin-rgb24 WxH [--reset-tags]) [--vid-stride 1] [--max-frames N] [--every-frame] [--preset fast\|balanced\|accurate] [--budget-ms MS] [--conf 0.25 \| --thresholds FILE] [--multi-label] [--iou N] [--agnostic-nms] [--classes LIST]... [--max-det 300] [--batch 1] [--fusion none\|vote\|dfl\|sebf\|w2] [--fusion-iou 0.75] [--score none\|consensus\|elc\|dfl-consensus\|dfl-repulse\|dfl-cgr\|dfl-cgr-diou\|dfl-loop\|dfl-rank] [--rank-table FILE] [--no-embedded-tables] [--iou-alpha 0.5] [--iou-rank-blend 0.0] [--head o2m\|o2o] [--imgsz <model's>] [--square \| --rect \| --fit-area \| --auto-size] [--refine-edges [--edge-max-area-frac FRAC] [--edge-table FILE] \| --no-refine-edges] [--paired-imgsz PX] [--pyramid-sizes A,B,C,D] [--refine-pyramid] [--adaptive-pyramid \| --adaptive-pair] [--tta-hflip] [--device auto] [--half \| --precision f32\|f16\|int8] [--tensor-cores] [--tile PX [--tile-overlap 0.2] [--no-tile-full-image] [--tile-batch 8] [--tile-merge ios\|iou] \| --tta [--tta-scales 0.83,1.0,1.17] [--no-tta-hflip]] [--track [--track-high-thresh 0.5] [--track-low-thresh 0.1] [--track-new-thresh 0.6] [--track-match-iou 0.2] [--track-buffer 30] [--track-min-hits 1] [--track-class-agnostic]] [--save DIR [--save-txt [--save-conf]] [--save-crop] [--save-maps [--depth-scale 1000]]] [--save-video PATH] [--ffmpeg PATH]` | works | Inference on images, folders (recursive; directory links are followed; a link whose resolved path is a folder already being walked is skipped, so a link cycle ends, while two links to one folder are both walked; a folder whose real path cannot be resolved, as on some network shares, is walked without that check), glob patterns, `http(s)://` image URLs, webcam numbers (see [Globs, image URLs and webcams](#globs-image-urls-and-webcams)), video files (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.m4v`), `rtsp://` / `rtsps://` / video `http(s)://` streams (decoded via `ffmpeg`, configurable with `--ffmpeg PATH` or `FOLO_FFMPEG`; missing `ffmpeg` exits 3 with `ffmpeg_not_found`), raw RGB24 stdin streams (`--stdin-rgb24 WxH`, with optional `--reset-tags`), or direct HTTP/HTTPS `multipart/x-mixed-replace` MJPEG stream URLs (pure-Rust parser, no `ffmpeg` required; see [Live streaming in `folo predict`](#live-streaming-in-folo-predict)), defaulting to `--preset balanced` and rectangular stride-32 letterboxing (`--square` switches to a square `--imgsz × --imgsz` canvas, which is the default of [models for other tasks](#input-of-the-other-models) unless they get `--rect`; `--batch N` defaults to `1` and decodes/runs `N` images or stream frames per GPU/CPU batch across single-pass, `--refine-edges`, `--paired-imgsz`, `--pyramid-sizes`/`--refine-pyramid`, `--tile`, and `--tta` while preserving input and `--track` order; docs/MODEL.md §9). `--vid-stride N` (`>= 1`, default `1`) processes every `N`th frame, `--max-frames N` (`>= 1`) stops cleanly after emitting at most `N` processed frames, and `--save-video PATH` streams annotated frames (including `#<track_id>` when `--track` is active) into an `.mp4`, `.mkv`, or `.webm` video atomically via a sibling temp file and rename. Passing `--budget-ms MS` profiles decoded-image `fast`, `balanced`, and `accurate` latency (`preprocess + inference + postprocess`, excluding image file decoding and `--save` writing) on the actual device and checkpoint (using the first readable input image, else a synthetic probe), emits an `{"event":"profile","profile":...}` record in `--json` mode, and runs with the recommended feasible preset (or honors an explicit `--preset` override while still reporting the recommendation); `--budget-ms` conflicts with multi-view modes, `--thresholds`, and `--track`. Thresholds and sizes are validated before the model is loaded: `--fusion-iou` outside `0..=1` is `usage` (exit 2), and `--conf` / `--iou` / `--iou-rank-blend` outside `0..=1`, `--iou-alpha` outside `[0, 1)`, `--edge-max-area-frac` outside `(0, 1]`, an invalid `--edge-table` JSON file, `--iou-rank-blend > 0` or a 27-feature `--rank-table` with `--iou-alpha > 0`, `--rank-table` with `--score` other than `dfl-rank`, `--batch 0` (or `--batch > 1` with `--auto-size`), `--max-det 0`, `--budget-ms <= 0`, `--imgsz` not a multiple of 32 in `32..=8192`, `--tile 0`, `--tile-overlap` outside `[0, 1)`, `--tile-batch 0`, invalid `--tta-scales`, or invalid `--track-*` thresholds is `invalid_config` (exit 2). `--thresholds FILE` (mutually exclusive with `--conf` and `--budget-ms`) loads a calibrated per-class F1 thresholds JSON file saved by `folo val --save-thresholds`, validates finite `0..=1` thresholds, unique class ids, and model class bounds, detects mismatches against `calibration_settings` (or legacy threshold files calibrated before presets when an active calibrated score rule like `dfl-rank` runs — pass `--preset fast` for files calibrated with the previous plain-NMS defaults), applies them across single-image, directory batch, `--tile`, `--tta`, and `--track` (gating stage-1 association and new track admission by the calibrated class thresholds while still permitting stage-2 recovery of active tracks down to `--track-low-thresh`) paths, and emits `"thresholds": {"path","active","global_conf","macro_f1","per_class_count","calibration_settings"?,"mismatch"?}` in the `done` record. `--tile PX` enables SAHI tiled inference (slices images into overlapping `PX×PX` crops, runs an optional full-image pass unless `--no-tile-full-image`, and merges detections with `--tile-merge ios\|iou`); `--tta` enables Test-Time Augmentation (multi-scale `--tta-scales` plus horizontal flips unless `--no-tta-hflip`). `--tile` and `--tta` are mutually exclusive (`usage`, exit 2). `--track` enables ByteTrack multi-object tracking across multi-image / directory inputs in deterministic path order: detections are gathered down to `min(--conf, --track-low-thresh)` for two-stage high/low-confidence Kalman-filter association, each box in `--json` includes `track_id`, `age`, and `hits`, each `prediction` record adds `frame_index`, `done` adds `tracked: true`, `unique_tracks`, and `track_det_conf`, human output and `--save` draw `#<track_id>` labels, and tracker thresholds can be tuned with `--track-high-thresh`, `--track-low-thresh`, `--track-new-thresh`, `--track-match-iou`, `--track-buffer`, `--track-min-hits`, and `--track-class-agnostic`. One `{"event":"prediction", "file", "image", "boxes": [ScoredBox], "timing", "device", "dtype", "saved"}` record per image (`dtype` as for `val`) (an unreadable image gives an `error` record and is skipped), then `{"event":"done", "preset", "effective", ...}` with `mean_timing` over the images after the first and `first_timing` (the first image, which includes pipeline compilation and the first allocations; with one image the mean is that image's) (`timing` as docs/API.md's `/api/predict`: on a GPU each stage waits for its own device work, so `inference_ms` is the whole forward pass). `--classes` keeps only the named classes, and `--save-txt` / `--save-crop` write label files and crops below `--save` (see [Class filters, labels and crops](#class-filters-labels-and-crops)). `--save` writes annotated copies (boxes coloured by class, tagged with the class id and score, e.g. `0 0.84`, or `#1 0 0.84` with `--track`) in `DIR`, which must be a non-empty path (not an existing file) lying outside the input folders: an empty `--save`, an existing file at `--save`, or a `--save` folder that is a source folder or lies inside one (at any depth, also before it exists), or that holds a source, is a `usage` error before the model is loaded, on the first run as on every later one (the copies would be read as images on the next run; paths are compared after resolving links, `.`, `..` and, on Windows, letter case; `.` and `..` are folded before links are followed). A copy that would replace a source image (e.g. through a link) is a `usage` error too, found after the model is loaded and before anything is written. Each annotated image is written through a short temporary file (`.folo-<pid>-<n>.tmp`, skipping any name colliding with the destination), synced (`sync_all`), and atomically renamed over the destination so existing files (including hard links) are replaced cleanly without overwriting in place and failed writes leave no temporary files behind. In single-label mode with the `o2m` head and `--score elc`, `dfl-consensus`, `dfl-repulse`, `dfl-cgr`, `dfl-cgr-diou`, `dfl-loop` or `dfl-rank`, when `--conf > 0.10`, supporting anchors are gathered down to `0.10` before final calibrated scores are filtered by `--conf` (for `--conf <= 0.10`, calibrated scores below `--conf` are kept in full). A model trained with `--head o2o` predicts end to end (its one-to-one head, up to `--max-det` top-scoring detections above `--conf`, no NMS, so `--iou`, `--fusion` and `--score` are unused); `--head o2m` uses its one-to-many branch with NMS instead. [`--paired-imgsz PX`](notes/paired-views.md) uses two square views with reciprocal matching. In single-label mode each view gathers candidates down to the lower of `--conf` and 0.10, then the merged scores are filtered at `--conf`. Lowering the threshold and filtering the result later can change the matches. It conflicts with `--tile`, `--tta` and their sub-options and adds `paired_imgsz` to the final JSON record. [`--pyramid-sizes 576,640,832,1152`](notes/pyramid-views.md) matches four square passes, mirroring the second and fourth. It uses the same two confidence cutoffs and conflicts with `--imgsz`, `--paired-imgsz`, `--tile`, `--tta` and their sub-options. The final JSON record includes `pyramid_sizes`. Add [`--refine-pyramid`](notes/pyramid-readout.md) with `--pyramid-sizes` to adjust confidence and box edges after matching and before final filtering. [`--adaptive-pyramid`](notes/pyramid-readout.md#selective-fourth-view) requires `--pyramid-sizes` with the fourth size strictly largest. It includes refinement and uses small boxes and confidence in the first two views to decide whether to run the fourth. The first three always run. This adds `adaptive_pyramid` (true) and `fourth_view_images` (image count). [`--adaptive-pair`](notes/pyramid-readout.md#choosing-the-second-view) requires four strictly increasing `--pyramid-sizes` and conflicts with `--adaptive-pyramid`. It runs A then one of B, C or D per image. B and D are mirrored. JSON adds `adaptive_pair` (true) and `second_view_images` (counts for B, C, D). Each prediction with `--adaptive-pair` includes `second_imgsz` in pixels. All refined modes set `refine_pyramid` to `true` in the `done` record. Add `--tta-hflip` to evaluate both original and horizontally mirrored views (`2` views on single-scale, `4` views with `--paired-imgsz`, or `8` views `4 scales × 2 flips` with `--pyramid-sizes`, composing with `--refine-pyramid`, `--refine-edges`, `--fusion`, and `--score`, while conflicting with `--tile`, `--tta`, and `--budget-ms`; sets `"tta_hflip": true` in `done`). Instead of boxes, [depth models](#depth) give a depth map, and models for [semantic segmentation](#semantic-segmentation) the class of every pixel. `--save-maps` writes either. |
| `profile --model W [--image PATH]... [--budget-ms MS] [--preset fast\|balanced\|accurate] [--task predict\|val] [--imgsz PX] [--rect \| --square] [--conf SCORE] [--max-det N] [--head o2m\|o2o] [--warmup N] [--repeats N] [--device auto] [--half \| --precision f32\|f16\|int8] [--tensor-cores]` | works | Benchmarks decoded-image `fast`, `balanced`, and `accurate` latency (`preprocess + inference + postprocess`, excluding image file decoding) directly on the active device and checkpoint ([VISION.md](VISION.md#inference-presets-and-device-profiling-preset)). Runs warmup passes per distinct execution tier (default 3 on CPU, 5 on GPU) to warm GPU shaders and `ForwardPlans`, followed by interleaved rotating measurement rounds (default 10 on CPU, 20 on GPU) over `--image` files or a deterministic 640×480 synthetic probe image. Reports median, p90, p95, min, max, stage splits (`preprocess_ms`, `inference_ms`, `postprocess_ms`), mean detections, budget feasibility, `recommended`, `selected`, `overridden`, `meets_budget`, and `reason` in one `InferenceProfileReport` JSON object with `--json` (and an aligned table in human output). Explicit `--preset` overrides `selected` while keeping `recommended` intact. |
| `quantize --model W --data D [--split train] [--images 512] [--seed 0] [--method percentile\|minmax\|mse] [--tail 0.0001] [--f32-policy auto\|p5-tail\|none] [--max-f32-macs 0.05] [--sqnr-threshold 35.0] [--no-p5-head-out] [--no-pair-bottlenecks] [--f32-conv NAME]... [--imgsz <model's>] [--batch 8] [--workers N] [--output FILE]` | works | Calibrates int8 inference (docs/MODEL.md §9.6) on the CPU for both v1 (`folo-*`) and v2-Iso (`folo2-*`) models: `--images` images of the split drawn at random by `--seed`, letterboxed to `--imgsz`, two passes of the `f32` model; each boundary's range is the `--tail`, `1 − --tail` quantiles (`percentile`), the minimum and maximum (`minmax`) or the range of least expected squared error (`mse`). Selective-`f32` layer skipping defaults to `--f32-policy auto` (sensitivity-ranked promotion within `--max-f32-macs` in `0..=1`, default `0.05`, and `--sqnr-threshold` in dB, default `35.0`, keeping the P5 head-out conv unless `--no-p5-head-out` and pairing residual bottlenecks unless `--no-pair-bottlenecks`); `--f32-policy p5-tail` keeps the P5 tail in `f32`, `--f32-policy none` quantizes every eligible conv unless named with `--f32-conv NAME` (repeatable or comma-separated; validated against the model's eligible convs, and auto-only tuning flags fail with `usage` when `--f32-policy != auto`). Writes the fused `f32` weights (EMA when present) with the calibration (`folo.quant`, docs/FORMAT.md), propagated verified `folo.coco_fit` metadata when applicable, and the calibration size as the file's `folo.imgsz` to `--output` [default `<name>-int8.folo` next to `W`, `-2`, `-3`, ... when taken; never overwrites, as `export`], checks that the file loads with it, and records `{"path","bytes","images","imgsz","method","tail","boundaries","f32_policy","sensitivity_policy","f32_convs","f32_mac_fraction","f32_layers","seconds"}`. Use the file with `val` / `predict --precision int8`. About 2 minutes for folo-n on 512 COCO images. |
| `export --model W [--format folo-f16\|folo\|weights\|onnx] [--output FILE] [--imgsz N] [--frame WxH] [--batch N] [--dynamic] [--dynamic-batch] [--dynamic-hw] [--half\|--project-neck] [--decode] [--max-det 300] [--head o2m\|o2o]` | works | Fused EMA weights (FORMAT.md export). `W` is a `.folo` file (v1 `folo-*` or v2-Iso `folo2-*`, across all four formats) or a published name (see [Weights](#weights)). Flag combinations and bounds (`--batch 0`, `--max-det 0`, `--batch` with `--dynamic` or `--dynamic-batch`, `--frame` with `--dynamic` or `--dynamic-hw`, ONNX-only flags on non-ONNX formats, and `--imgsz` outside multiples of 32 in `32..=8192` for ONNX) are rejected upfront with `usage` (exit 2) before resolving or opening `W`. `folo-f16` (default) and `folo` write a `weights` file in f16 / f32; `weights` writes the EMA weights **unfused** in f32 with no optimizer state (`fused: false` in the record), preserving `folo.metrics`, `folo.created`, verified `folo.coco_fit` eligibility (never granting it to unmarked custom checkpoints), and unknown `folo.*` keys while dropping checkpoint-only keys and stamping `folo.version` with this writer's version (matching `folo` and `folo-f16`): a small file to fine-tune from (`train --weights`) or to publish (a fused input is a usage error); `onnx` writes an ONNX graph (opset 17) for onnxruntime, TensorRT, OpenVINO or the CoreML converters, see [ONNX export](#onnx-export) (`--imgsz`, `--frame`, `--batch`, `--dynamic`, `--dynamic-batch`, `--dynamic-hw`, `--half`, `--project-neck`, `--decode`, `--max-det` and `--head` are a usage error otherwise). Default output next to the input: `<name>-f16.folo` / `<name>-fused.folo` / `<name>-weights.folo` / `<name>.onnx` / `<name>-f16.onnx` (`--half`) / `<name>-decoded.onnx` (`--decode`) / `<name>-decoded-f16.onnx` (both). `--project-neck` adds `-projected` before `.onnx`. If the name is taken, the exporter adds `-2`, `-3`, and so on. Like MCP `export`, it never overwrites (an existing `--output` is `output_exists`, exit 1). The file is written directly into a single temporary file in the output's folder, `.folo-<pid>-<n>.tmp`, synced (`sync_all`), and moved to its name in one step once complete, a move that fails when the name exists by then (`output_exists` for `--output`, the next free name otherwise). An export that fails or is stopped at any moment therefore leaves its name either absent (a retry works) or holding the complete file, never an empty or partial one. A failed export removes its temporary file (best effort); a killed one can leave in that folder at most `.folo-<pid>-<n>.tmp`, which nothing reads and which is safe to delete. On Linux file systems without `RENAME_NOREPLACE` and on macOS the move is a hard link and then the temporary name's removal; when that removal fails, `.folo-<pid>-<n>.tmp` stays as a second name of the finished file (also safe to delete). A file system without hard links is `io_error` saying so, never an overwrite. `quantize` writes its file the same way. A file that is not `.folo` weights is `invalid_weights` saying so. With `--json`, `.folo` exports print `{"path","bytes","format","dtype","fused","source","arch","classes","seconds"}` (ONNX adds graph metadata; see [ONNX export](#onnx-export)). |
| `bench catalog\|list\|create\|show\|delete\|run\|status\|stop\|compare [--data-dir DIR] [--server URL [--token SECRET] [--tls-ca PATH]]` | works | Vision benchmarks (docs/BENCH.md): frozen labeled images with a plan of stress conditions, run by FOLO models or by predictions made elsewhere and scored on five axes; through the data dir's `folo serve`, or in this process. See [Vision benchmarks](#vision-benchmarks). The speed numbers of docs/BENCHMARKS.md come from `cargo bench`. |
| `dataset synth OUT_DIR [--images 1000] [--classes circle,square,triangle] [--imgsz 640] [--seed 0] [--val-frac 0.2] [--image-format jpeg\|png] [--vary-aspect]` | works | Writes a synthetic shapes dataset (YOLO layout). New output folders are staged into a short sibling temporary folder (`.folo-synth-<pid>-<n>.tmp`) and atomically renamed into place when complete (and pre-existing empty folders such as `.` roll back generated files on failure), so a failed write leaves no half-written dataset behind. See [Datasets](#datasets). |
| `dataset stats PATH [--format auto\|yolo\|coco\|voc]` | works | Class counts, box sizes, boxes per image: a table with bar charts, or the `stats` object of `docs/API.md` with `--json`. |
| `dataset check PATH [--format auto\|yolo\|coco\|voc] [--fix-dry-run] [--headers-only] [--min-severity error\|warning\|info] [--perceptual] [--dhash-threshold 6]` | works | Every problem in a dataset, one issue per bad line / image (`warn` is accepted as an alias for `warning`; `--min-severity` filters both human output and `--json`). Flags dangling symlinks (and Windows directory junctions) in dataset paths, image/label folders and COCO annotations, flags intra-split duplicates and cross-split duplicate leakage (`counts.split_leakage`), optionally runs 64-bit `dHash` perceptual near-duplicate and cross-split leakage detection (`--perceptual` / `--dhash-threshold`, conflicting with `--headers-only`), and reconciles COCO box checks against actual image dimensions when JSON-declared `width`/`height` disagree with the image header. Exit 0 when clean, 1 with errors or warnings. |
| `dataset convert IN OUT --to yolo\|coco\|voc [--from auto\|yolo\|coco\|voc]` | works | Converts between YOLO, COCO and Pascal VOC; images are copied unchanged. |
| `dataset split PATH --out DIR --val RATIO [--test RATIO] [--seed 0] [--from auto\|yolo\|coco\|voc] [--to yolo\|coco\|voc]` | works | Deterministic multi-label stratified split into `train` (`1 - val - test`), `val`, and optional `test` splits; keeps the input format unless `--to` is set. See [Datasets](#datasets). |
| `dataset merge INPUTS... --out DIR [--normalize exact\|case-and-whitespace] [--remap SRC=DST]... [--drop-class NAME]... [--drop-unmapped] [--drop-empty-images] [--splits preserve\|pool-to-train\|stratified] [--val RATIO] [--test RATIO] [--seed 0] [--collisions prefix-on-collision\|always-prefix] [--prefix NAME]...` | works | Merges one or more datasets (any mix of YOLO, COCO, Pascal VOC) into a unified YOLO dataset with class unification/remapping, split policies, and collision-safe filenames. See [Datasets](#datasets). |
| `dataset filter PATH --out DIR [--from auto\|yolo\|coco\|voc] [--to yolo\|coco\|voc] [--include-class NAME]... [--exclude-class NAME]... [--normalize exact\|case-and-whitespace] [--keep-all-classes] [--split train\|val\|test]... [--min-box-area F] [--max-box-area F] [--min-box-width PX] [--min-box-height PX] [--max-box-width PX] [--max-box-height PX] [--min-image-width PX] [--min-image-height PX] [--max-image-width PX] [--max-image-height PX] [--drop-empty-images]` | works | Filters a dataset by class whitelist/blacklist, splits, box area/dimensions, and image size, writing YOLO, COCO, or Pascal VOC output. See [Datasets](#datasets). |
| `dataset export PATH --out DIR [--format coco] [--from auto\|yolo\|coco\|voc] [--split train\|val\|test]... [--images copy\|link\|reference] [--pretty] [--description TEXT]` | works | Exports a YOLO, COCO, or Pascal VOC dataset to COCO Detection JSON (`annotations/instances_<split>.json`) with selectable split filtering, image materialization (`copy`, `link`, or zero-copy `reference`), and pretty-printing. See [Datasets](#datasets). |
| `weights list` | works | Every published weights name (see [Weights](#weights)), whether it is downloaded, and its cache path, with a note when the cached file is not the published one. One record per name with `--json`: `{"name","release","asset","path","cached","official","about"}` (`official`: whether the cached file is the published one, `null` when it is not downloaded or cannot be read). |
| `weights pull NAME [--force] [--repo himent12/folo]` | works | Downloads a published weights file and its release's `SHA256SUMS` over plain HTTPS, without credentials (`https://github.com/<repo>/releases/download/<tag>/<file>`, redirects followed; `$FOLO_WEIGHTS_BASE_URL` downloads `<base>/<tag>/<file>` instead). Transient HTTP (`408`/`429`/`5xx`), transport/IO, or truncated-body failures retry up to 3 times (4 total attempts) with exponential backoff (base `500 ms`, capped at `10 s`, honoring numeric and HTTP-date `Retry-After` headers; `FOLO_WEIGHTS_RETRY_DELAY_MS` adjusts the base delay, `0` disables sleeping). When HTTPS is refused (`404`, as for a private repository's release, a draft or a missing release, or `401`/`403`), it does not retry and falls back to the GitHub CLI (`gh release download`, which needs `gh auth login` and access to the repository). It checks the SHA-256 against `SHA256SUMS`, verifies that the file opens as a `.folo` file, syncs it to disk (`sync_all`), and atomically renames it into the cache (`rename_over`, preserving any existing cached file until the replacement is ready); on any failure nothing is installed. Already cached: nothing is downloaded unless `--force`. `--json`: `{"event":"done","name","path","downloaded","sha256","official","bytes","via"}` (`official`: whether the file is the published one; `via`: `https`, `gh`, or `null` when nothing was downloaded). Unknown name: `weights_not_found` (exit 3); refused and then `gh` missing or failing: `gh_failed` (the message says both); no network, a timeout, a server error or a cut download: `download_failed` (no fallback to `gh`); bad hash: `checksum_mismatch` (exit 1). |
| `weights tables INPUT.folo -o OUTPUT.folo [--rank-table JSON] [--edge-table JSON] [--coco-fit] [--clear-rank-table] [--clear-edge-table] [--clear-coco-fit] [--overwrite]` | works | [Attach or strip detector calibration tables](#detector-calibration-tables) and the [COCO mark](#coco-mark). |
| `weights soup INPUTS... --output PATH [--weights W1,W2,...] [--no-ema] [--fuse-bn] [--recalibrate-data DIR] [--greedy-data DIR [--greedy-min-delta 0.0\|--top-k K] [--half]] [--format auto\|yolo\|coco\|voc] [--recalibrate-batches 64] [--batch 16] [--imgsz PX] [--device auto] [--workers N] [--seed 0]` | works | Weighted linear averaging ("model soup") of two or more compatible `.folo` checkpoints or weights files in `f64`, with optional SWA BatchNorm running-statistics recalibration (`--recalibrate-data`) and opt-in Greedy Validation-Guided Model Soup (`--greedy-data`, Wortsman et al. ICML 2022) before optional `--fuse-bn`, writing a clean `F32` weights file atomically with provenance in `folo.soup`. See [Weights](#weights). |
| `weights condense MODEL -o OUTPUT.folo [--sparse-k N] [--sparse-layers N] [--fdr-loops N] [--drop-o2o] [--fuse-bn] [--dtype f32\|f16] [--overwrite]` | works | Zero-teacher structural model condensation for trained `.folo` detectors: prunes outer `SparseQueryRefiner` layers (`--sparse-layers`), reduces or strips `SparseQueryRefiner` top-K (`--sparse-k`), trims or strips `LoopedFdrHead` iterations (`--fdr-loops`), drops the `o2o` head branch (`--drop-o2o`), folds `Conv+BN` / `WsQARepConv3x3` (`--fuse-bn`), and converts floating weights to `f16` or `f32` (`--dtype`), emitting clean `FileKind::Weights` atomically with stale calibration/checkpoint state stripped. See [Structured model condensation](#structured-model-condensation). |
| `cloud providers\|connect\|connections\|check\|disconnect\|offers\|instances\|terminate [--data-dir DIR]` | works | Cloud compute on the data dir, with or without a server running: see [Cloud](#cloud). |
| `label agents\|jobs\|create\|add\|start\|stop\|status\|images\|view\|set\|review\|export [--data-dir DIR] [--server URL [--token SECRET] [--tls-ca PATH]]` | works | Agent labeling (docs/LABELING.md): a job of images labeled by Claude Code, Codex or Antigravity, reviewed and corrected, exported as a dataset; through the data dir's `folo serve`, or in this process. See [Labeling](#labeling). |
| `world envs\|synth\|import\|pack\|split\|stats\|check\|vae\|train\|eval\|bench\|rollout\|plan\|export\|inspect` | works | Action-conditioned flow-matching world models ([WORLD.md](WORLD.md)): 10 built-in environments (core `arena`/`breakout`/`drive`, 2D arcade `pong`/`snake`/`shooter`/`pacman`, 3D `fps3d`/`flight3d`/`racer3d`), synthetic episode generation, custom dataset import (`frames+log`, `video+log`, `episodes.jsonl`), `.fep` packing & episode splitting, dataset inspection and validation, `WorldVae` training/export/inspect, pixel & latent `FlowWorldModel` training (`--size WxH`, `--memory-channels`, `--bptt-steps`, `--self-forcing`, `--self-forcing-steps`, `--self-forcing-ramp-epochs`, `--shortcut-weight`/`--shortcut-dt`/`--shortcut-fraction`, `--context-noise`/`--context-noise-prob`, `--schedule`, `--cfg`, `--cfg-rescale`, `--terminal-oversample`, `--cache none\|ram`, `--flip-augment`, `--vae`), batched GPU evaluation (`--eval-batch-size`, `--schedule`, `--cfg-rescale`), 4-axis benchmarking, autoregressive rollout with PNG filmstrips, GPU/CPU MPC planning (`beam`, `cem`, `mppi`, `exhaustive`, `--compare-random`), F16/F32 weight export, and `.folo` header inspection. See [World models](#world-models). |
| `omni synth\|train\|rl-train\|rl-fit\|detect\|diagnose\|rollout\|plan\|bench\|readiness\|export` | works | Unified Vision + World models (`FoloOmniModel` & `LatentOmniModel`): box-annotated synthetic world dataset generation, joint/vision-only/world-self-supervised training (with `--p2-head`, `--sota`, `--subcell-weight`, `--dfl-margin`, `--stal-min-px`, `--cls-loss`, `--motion-flow-weight`, `--jepa-cosine-weight`, `--jepa-use-ema-target`, `--context-corrupt-prob`, `--freeze-encoder-epochs`, `--encoder-lr-scale`, `--dynamics-lr-scale`, `--best-metric`, `--aux-vision` co-training, `--vae` latent-space training/resuming, `--steps`, `--rare-class-oversample`, `--resume`, `--transfer-from`, `--amp`), direct replay fitting (`rl-fit`), native DreamerV3/TD-MPC2 imagination Actor-Critic RL (`rl-train` over pixel or `--vae` latent models), single-frame and streaming temporal predictive detection (`--predictive-fusion on\|off`, `--temporal-confidence`, `--anticipate`, `--no-anticipate`, `--overview-roi`, `--adaptive-crops`), single-pass tiny-object and TAL assignment / pre-NMS diagnostics (`diagnose`), action-conditioned unified rollouts with per-step anticipated detections and optional PNG saving, Object-Aware & TD-MPC2 Policy-Guided MPC planning (`exhaustive`, `beam`, `cem`, `mppi`, `--policy`) over repeatable `--objective` specs, 6-axis `folo-bench::omni` evaluation (`OmniEvalReport`), synthetic 8-probe readiness grading (`omni readiness` → `OmniRealWorldScorecard`), and F16/F32 weight export / header inspection. See [Unified Vision-World models (`folo omni`)](#unified-vision-world-models-folo-omni). |
| `rl agents\|base-models\|register\|envs\|generate\|train\|runs\|stop\|policies [--data-dir DIR] [--server URL [--token SECRET] [--tls-ca PATH]]` | works | Reinforcement learning and agent-generated procedural RL environments ([API.md](API.md#reinforcement-learning--agent-generated-environments-apirl)): inspect coding agents (`claude`, `codex`, `antigravity`), list or register any base model (`detect`, `world`, `omni`, `omni-rl`), synthesize multi-environment curricula, launch/follow/stop multi-environment Dyna RL runs, and inspect trained policies; through the data dir's `folo serve`, or in this process. See [Reinforcement learning (`folo rl`)](#reinforcement-learning-folo-rl). |
| `mcp [--data-dir DIR] [--mock] [--read-only] [--confine] [--server URL [--token SECRET] [--tls-ca PATH]] [--device auto] [--tensor-cores]` | works | Model Context Protocol server over stdio (MCP 2026-07-28 and 2025-11-25), see `docs/MCP.md`. stdout carries protocol messages only (also with `--json`, also for a usage error); logs and errors go to stderr. By default it embeds the real store on `--data-dir` (env `FOLO_DATA_DIR`, default `$FOLO_HOME` or `~/.folo`): datasets, training, models, `val`, `predict` and `export` on the FOLO engine, the same data `folo serve` uses. Embedded, it owns the data dir as `folo serve` does; when a `folo serve` already owns it (FOLO Desktop's, say), it goes through that server as with `--server` (after checking that server's `/api/system` `data_dir` is this one), except with `--confine`, which then fails with `data_dir_in_use`. `--mock` serves mock data, `--server` (env `FOLO_SERVER`; empty is a usage error) forwards to a running `folo serve` (`http://` or `https://`; `--token`, env `FOLO_TOKEN`, is the token that server was started with; `--tls-ca PATH`, env `FOLO_TLS_CA`, trusts a custom PEM CA certificate for self-signed or private-CA `https://` servers), `--read-only` hides and rejects mutating tools, `--confine` only reads inside `--data-dir`, `--device` (env `FOLO_DEVICE`) is where inference and `val` run, `--tensor-cores` (env `FOLO_GPU_TENSOR_CORES=1`) asks for the GPU's tensor cores as `folo serve --tensor-cores` does (`train` with `"amp": true` needs them; with them off, it answers `not_supported` before starting anything). Published weights pulled with `folo weights pull` are models (`train { "weights": "folo-n" }`). Exits 0 when the client closes stdin; the runs it started are stopped first (an active run after its current batch, keeping its last checkpoint). Recipes: `docs/AGENT_COOKBOOK.md`. |

`folo describe --json` is the authoritative list of arguments and defaults. Its `mcp_tools` array lists every
`folo mcp` tool (`name`, `description`, `mutating`, `inputSchema`, `outputSchema`) with the compacted schemas `tools/list`
publishes (under 144 KiB across all 57 tools, making up a large share of the full surface; `--no-mcp-tools` leaves them
out, `folo describe <command>` prints one command). Negative numbers are values (`--lr0 -1` reaches the range check and
is `invalid_config`).

### Large-scale jitter and augmentation decay

For local detector training, set both affine scale bounds to override `--scale`. Add `augment.decay_epochs`
to taper image mixing and scale jitter before `--close-mosaic`. Either feature can be used independently.

```sh
folo train --data data.yaml --epochs 100 --close-mosaic 10 \
  --set augment.scale_min=0.2 --set augment.scale_max=2.0 --set augment.decay_epochs=15
```

The bounds must satisfy `0.05 ≤ scale_min ≤ scale_max ≤ 4`. With the settings above, zero-based epoch 75 uses
full strength (15/15) and epoch 76 uses 14/15. At epoch 90 the scale is 1 and mosaic, mixup and copy-paste stop.
See [Augmentation](DATA.md#augmentation) for the defaults and box filters.
If the long side of your images is already exactly `--imgsz`, see
[how to finish on unresampled images](DATA.md#images-that-already-have-the-training-size).

### Updating the weights after every batch

`--set nbs=16` updates the weights after every batch of 16 instead of after every fourth one. It can help when you
fine-tune on a small dataset with many boxes per image, and it can lower AP on others. See
[when to use it](DATA.md#small-datasets-with-many-boxes-per-image).

### Scaling background classification distillation

With `--teacher`, use `--set distill.background_cls_scale=0.25` to retain a quarter of the classification
distillation loss and gradient on anchors left unassigned by the student's one-to-many TAL assigner.
The scale must be finite and between 0 and 1 inclusive. The default of 1 keeps dense classification KD.
Zero keeps only assigned anchors, including all competing classes at those anchors. Supervision and
box distillation stay unchanged. A resumed run keeps the scale unless you override it with `--set`.

### Reducing distillation at the end of training

With `--teacher` or `--vfm-dir`, use `--set distill.close_scale=0.25` to retain a quarter of the
[distillation gains](MODEL.md#89-distillation-distill-opt-in) in the final epochs after mosaic closes.
The value must lie between 0 and 1 inclusive. The default of 1 keeps the original gains. Zero skips
distillation during those epochs. With the default `distill.anneal=none`, the scale only applies when
mosaic closes. Add `--set distill.anneal=cosine` or `--set distill.anneal=linear` to reduce the gains
smoothly from epoch zero to the first closed epoch, or to the final epoch if mosaic never closes.

### Time limit, a part of the dataset, rectangular batches and class weights

These flags are for training on this machine. Without them nothing changes.

| Flag | What it does |
|---|---|
| `--max-hours H` | Stops before the epoch that would not end within `H` hours. The run keeps its last and best checkpoints, ends with `status: stopped` and exits with 0. The final record under `--json` has `"stopped_reason": "time_limit"`. `--resume` continues it, with a new limit if `--max-hours` is given |
| `--classes person,car` | Trains on these classes only (names or ids, `id:N` for a name with a comma). Other boxes are ignored, and their images stay as background |
| `--single-cls` | Trains with all classes as one, `object` |
| `--fraction 0.1` | Trains on this share of the training images, chosen by `--seed` |
| `--rect` | Puts images of a similar shape in one batch with less padding, which is faster for wide or tall images. The first run on a GPU starts slowly, and it needs more memory ([MODEL.md](MODEL.md) §8.6) |
| `--cls-weights 1,2,0.5` | Weights the classification loss of each class, one value per trained class |
| `--auto-cls-weights[=P]` | Weights the classes by the inverse of their number of boxes to the power `P` (1 if left out, 0.5 is milder) |

```sh
folo train --data data.yaml --classes person,bicycle --fraction 0.2 --max-hours 1.5
folo train --data data.yaml --rect --auto-cls-weights=0.5
```

A model trained with `--classes` or `--single-cls` has only those classes. To run `folo val` on it, write a dataset
with the same classes first (`folo dataset filter --include-class`). [MODEL.md](MODEL.md) §7.4, §8.6 and §8.7 have the details.
With `--cloud`, `--max-hours` limits the rented machine as before, and the other flags are refused. `--task segment`,
`pose`, `classify` and `obb` refuse all of these flags.

To fine-tune only small adapters and the detection head, start from `--weights` and use `--set lora_rank=8`. The run then
also writes `weights/best.lora.folo`, unless `--set lora_save_adapter=false` is given. [MODEL.md](MODEL.md) §8.10 explains
`lora_alpha`, `lora_target` and `lora_train_bn`. `--set trackers.csv=true`, `trackers.tensorboard=true`,
`trackers.jsonl=true` and `trackers.webhook=http://localhost:8080/hook` record the run for other tools
([VISION.md](VISION.md#experiment-trackers)). `--set plots=true` draws the training curves, the labels, the first batch,
and the precision-recall curve, F1 curve and confusion matrices of the best epoch into the run folder
([VISION.md](VISION.md#diagnostic-plots-plots)).

To be able to show later what a model was trained on, use `--set start_record=true`. Before the first step, the run
writes the SHA-256 of every image, label and weights file it uses into `start/`, and every weights file of the run names
that record. The run stops if an image has changed when it is read again, or an image or label at a resume. Images that
`--cache ram` holds in memory are not read again during the run.
[FORMAT.md](FORMAT.md#start-record-of-a-run) describes the files, what they cost and what they cannot show.

For pretrained detectors, `--set backbone_lr_scale=0.5 --set backbone_layer_decay=0.8` uses half the
base LR in the last backbone stage and multiplies it by 0.8 for each stage toward the input.
The decay must be greater than zero and at most one. The default of one keeps flat rates.

## Image folders in `folo predict`

`folo predict` processes sources in command-line order. Within each folder it sorts entries by name
and visits each subfolder before moving to the next entry. It follows directory links, skips links
back to an ancestor when the paths can be resolved, and keeps each link's name in the output tree.
Folder scans include `.jpg`, `.jpeg`, `.png`, `.bmp` and `.webp` files regardless of case.
For repeatable results, keep the input and output folders and their links unchanged during prediction.

`--vid-stride` and `--max-frames` apply to the combined list. For example, `--vid-stride 2 --max-frames 3`
selects the first, third and fifth images. `--save` preserves each source's subfolders. PNG inputs
produce `.png` copies and other images produce `.jpg` copies. If two annotations would share a name,
the later one gets `_2`, `_3`, and so on in selection order. This includes case differences and
two output subfolders linked to the same directory.

For regular files with ordinary names in a new or empty output tree, FOLO checks the tree once
before planning the copies. Otherwise it checks the destinations against all discovered inputs,
including images skipped by either flag. Copies may go through linked folders, but a copy cannot
replace a directory link itself. FOLO also protects input entries and the targets that dangling
input links could reach after output folders are created. These conflicts produce a `usage` error
naming the threatened input or directory link before any copies are written.
The [depth map](DATA.md#depth-maps) and the [mask](DATA.md#semantic-segmentation-masks) of an input are protected too,
because the copy of `images/val/a.png` has the same name as `depths/val/a.png` and `masks/val/a.png`. `predict` does not
read `data.yaml`, so it does not know another `masks_dir`. Existing unrelated output files can still be replaced. If an
I/O error prevents checking a write, the affected write fails with `io_error`. An image that fails to decode never
attempts a write.

### Class filters, labels and crops

```sh
# Only people and cars, by name or id
folo predict --model folo-n photos/ --classes person,car
# One box per object, whatever its class
folo predict --model folo-n photos/ --agnostic-nms
# Annotated copies, YOLO labels with confidences, and one picture per detection
folo predict --model folo-n photos/ --save out --save-txt --save-conf --save-crop
```

These options work for images, folders, videos, streams and webcams.

`--classes` takes comma-separated class names or ids and can be repeated. Names ignore letter case unless two
classes differ only in it. Write `id:N` or `name:NAME` where a class name is itself a number. A name or id that
the model does not have is a `usage` error that lists its classes. Boxes, labels, crops, tracks and copies all
use the filtered detections, and the `done` record adds the ids as `classes`. The other classes are dropped before
NMS, so they neither suppress a kept class nor use up `--max-det`. The same holds for an `o2o` head, which has no NMS
and picks its best `--max-det` boxes from the kept classes only. With `--score dfl-rank`, scores can differ slightly
from those of a full run, because it compares a box with its neighbors of other classes.

`--agnostic-nms` lets a box suppress overlapping boxes of every class. It also applies when views, tiles or scales
are merged. The default suppresses within a class only. The `done` record adds `agnostic_nms: true`.

`--max-det N` keeps the N best boxes by their final score, so after the score rule of the preset or of `--score`. With
`--tta`, each view is cut to N before they are merged, so a small N can give other or fewer boxes there than the first N
of the full list. With `--tile`, each tile gives at least 300 boxes to the merge, so an N up to 300 gives the first N
boxes of the default list.

| option (each needs `--save DIR`) | file | record field |
|---|---|---|
| `--save-txt` | `DIR/labels/<image>.txt` | `labels`: the path |
| `--save-crop` | `DIR/crops/<class>/<image>_<box>.png` | `crops`: the paths |

`<image>` is the input's name with its subfolders and without its extension, or `frame_000000` for streams. Inputs
with the same name get `_2`, `_3` and so on. The `done` record names the folders in `labels_saved_to` and
`crops_saved_to`.

A label line is `class cx cy w h`, in fractions of the image size, with the box clipped to the image. `--save-conf`
(needs `--save-txt`) appends the confidence. An image without detections gets an empty file, and an image that
cannot be read gets none. A `--save` folder where a label file would replace an input's own label is a `usage` error.

Crops show the input without annotations. `<box>` is the index of the box in the record's `boxes`, and a box outside
the image has no crop. Characters that are not valid in a file name become `_` in the class folder. Crops are never
written to a folder that holds inputs, or their labels, depth maps or masks: that is an `io_error`. Neither option
removes files of an earlier run, so use a new folder when the detections can change.

Each file appears only when complete, first the labels and crops and then the annotated copy. A folder that is in the
place of one of them stops the command before anything of that image is replaced. After another write error, such as a
file that a different program holds open, some of that image's files can already be new.

The labels of input images are protected, but a video or stream has none: do not save into a dataset that has its own
`labels/frame_000000.txt`.

### Measuring folder throughput

When more than one static image is selected on a GPU with `--batch 1` (the default), the CPU can decode
the next image while the GPU processes the current one. At most one image is decoded ahead. Predictions,
decode errors, tracking and saved copies follow input order. Single images, CPU runs, larger batches and
live streams keep their existing decode schedules.

With `--save` and more than one image, up to eight threads draw, encode and sync the copies while prediction
continues. A copy gets its name, and its record is printed, only after all earlier images are done, so a
record with `saved` always names a complete file. Finished records are printed as later images are submitted
or when the run finishes, and always before the command opens an input that can block, such as a named pipe.
If a copy fails, the command stops there: earlier copies stay and later ones are discarded. At most 16 copies,
or 256 MiB of pixels (always at least one image), wait at a time. A killed run can leave that many
`.folo-<pid>-<n>.tmp` files in the output folders, which are safe to delete. With `--device cpu` the copies
share the cores with prediction, so per-image times can rise a little while the whole run gets shorter.

For folder throughput, divide `images` by `seconds` in the `done` record from `--json`. If no image
decodes, a fatal error follows `done`. The interval includes the first prediction and any saves,
and starts after model setup and file selection. Per-image
`preprocess_ms` and `total_ms` include decode time even when it overlaps the previous prediction.
As a result, the sum of `total_ms` across images can exceed elapsed time.

A file that cannot be read gets an `error` record, and the other images still run. `failed` in the `done` record counts
these files. A JPEG that ends too early, for example after an interrupted copy or download, is still predicted: a
warning names it, its record has `"truncated": true`, and `truncated` in the `done` record counts such files. The
missing part of the picture is grey, or blurred in a progressive JPEG, so objects there can be missed. Without such a
file, the records have no `truncated` field.

## Globs, image URLs and webcams

```sh
folo predict --model folo-n "frames/**/*.jpg"
folo predict --model folo-n https://example.com/photo.jpg --save out
folo predict --model folo-n 0 --track --save-video webcam.mp4
```

**Glob patterns.** Quote a pattern to let FOLO expand it, which also works in shells that do not. `*`, `?` and
`[abc]` match within one folder and `**` matches across folders. Hidden names need an explicit dot. FOLO takes the
images and video files that match, in name order, and treats them like paths on the command line, so copies of equal
names from different folders are numbered. A file that exists under the literal name is used as it is. A pattern
without a matching image or video fails with `path_not_found` (exit 3).

**Image URLs.** An `http(s)://` URL whose path ends in an image extension is downloaded and handled like an image
file, so it can be mixed with files and folders. The download follows redirects. It shares the size limit
`FOLO_MJPEG_MAX_FRAME_BYTES` (32 MiB) and the read timeout `FOLO_STREAM_TIMEOUT_MS` (15 s) with streams, and ends
after eight times that timeout. A failed download is an `error` record with `stream_error` or `payload_too_large`,
and the other images still run. Every other HTTP URL is a stream, so a camera whose MJPEG stream ends in `.jpg`
needs a different URL. Records and messages show an image URL without its credentials, query values and fragment, so a
signed link stays private. With `--budget-ms` the first image can be downloaded twice, once to measure with.

**Webcams.** A number from 0 to 255 opens that camera through `ffmpeg`, unless a file or folder has this
name. It runs until Ctrl+C or `--max-frames` and is called `webcam:0`
in records. FOLO uses the system's capture input:

| system | `ffmpeg` input | camera `1` |
|---|---|---|
| Windows | `dshow` | the second camera in `ffmpeg -list_devices true -f dshow -i dummy` |
| macOS | `avfoundation` | device index 1, at 30 fps |
| Linux | `v4l2` | `/dev/video1` |

## Live streaming in `folo predict`

`folo predict` supports both zero-dependency live inputs and `ffmpeg`-backed video / RTSP decoding and annotated video export:

- **Raw RGB24 stdin (`--stdin-rgb24 WxH`)**: reads tightly packed 8-bit `R, G, B` frames (`width × height × 3` bytes,
  each side in `1..=8192`) until clean EOF, using the same wire protocol as `folo omni detect --stdin-rgb24`. Pass
  `--reset-tags` to prefix every frame with one byte (`0` = continue, `1` = reset ByteTrack before this frame and
  increment `clip_index`). A truncated frame or invalid tag fails with `image_decode_failed` (exit 1).
- **Direct HTTP/HTTPS MJPEG streams**: pass an `http://` or `https://` URL serving `multipart/x-mixed-replace` (or
  single-frame `image/*`) directly as `SOURCES` (a URL ending in an image extension is [downloaded as an
  image](#globs-image-urls-and-webcams) instead). The built-in pure-Rust parser handles both `Content-Length`-framed
  and boundary-delimited parts without `ffmpeg`, enforces a bounded frame-size limit (default 32 MiB, override via
  `FOLO_MJPEG_MAX_FRAME_BYTES`, failing with `payload_too_large` if exceeded), enforces connect/read timeouts (default
  15 s, override via `FOLO_STREAM_TIMEOUT_MS`), redacts embedded URL credentials (`user:pass@` → `***@` and sensitive
  query tokens such as `pwd`/`token`/`api_key`), and reports transport, HTTP status, timeout, or framing errors with
  `stream_error` (exit 1).
- **Video files & `rtsp(s)://` / HTTP video streams**: pass `.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, or `.m4v` files,
  `rtsp://` / `rtsps://` live camera URLs, or `http(s)://` video/HLS/DASH streams as `SOURCES`. `folo predict` probes
  resolution and frame rate via `ffprobe` (falling back to `ffmpeg -i`), enforces a decoded RGB24 frame-size limit
  (default 64 MiB, override via `FOLO_VIDEO_MAX_FRAME_BYTES`, failing with `payload_too_large` if exceeded), decodes
  RGB24 frames via `ffmpeg` (using `-protocol_whitelist file` for local files and `-rtsp_transport tcp` for RTSP),
  computes deterministic media timestamps (`source_frame / fps * 1000`) for video files and wall-clock timestamps for
  live streams (if the frame rate of a file varies, `ffmpeg` repeats or drops frames to keep a steady one. `fps` is
  that rate, so a time can be off by up to one frame. If `ffmpeg` does not name it in time, `fps` is the average rate,
  and the times can drift further. Without an average rate in the file it is the highest one, or 30), redacts URL
  credentials from logs and errors, and terminates/reaps child processes cleanly on completion, error, `--max-frames`,
  or Ctrl+C. Override the binary with `--ffmpeg PATH` or `FOLO_FFMPEG`; when `ffmpeg` is missing, `folo predict` fails
  with `ffmpeg_not_found` (exit 3) and an install/override hint.
- **Annotated video export (`--save-video PATH`)**: streams annotated RGB24 frames (boxes, class/score labels, and
  `#<track_id>` tags when `--track` is active) into an `.mp4`, `.mkv`, or `.webm` file via `ffmpeg` at
  `source_fps / vid_stride` (default `30 / vid_stride`; resolution and frame rate must stay uniform across frames),
  staging inside an exclusively created private sibling temporary folder and atomically renaming over `PATH` only
  after `ffmpeg` exits cleanly (`saved_video` in the `done` JSON record; cleaned up automatically on failure, and
  finalized cleanly on Ctrl+C graceful stop).

All streaming modes support `--vid-stride N` (process every `N`th source frame, skipping decoding on dropped frames),
`--max-frames N` (stop cleanly after emitting `N` processed frames without waiting for EOF), `--preset`, `--track`
(ByteTrack persistent IDs), `--thresholds`, `--classes`, `--save DIR` (atomic per-frame annotated PNGs
`frame_000000.png`, ...) with `--save-txt` and `--save-crop`, `--save-video PATH`, `--device`, and `--half`.
Pressing Ctrl+C (or Ctrl+Break on Windows) finishes the current frame, finalizes `--save-video` if active, terminates any reader subprocess cleanly, and emits a valid final `done` JSON
summary with `"stopped_early": true, "stop_reason": "interrupted"`; a second interrupt exits immediately (code 130).

For a video file, FOLO reads the next frame while it predicts the current one. With the model on the CPU both share the
cores, so the times of a single frame can rise a little even when more frames per second come out. Stdin and
`http(s)://` videos are read once the next frame is needed.

**Webcams, `rtsp(s)://` and MJPEG streams** are read all the time, and each prediction gets the newest frame. So if the
model is slower than the camera, the results stay current, and the frames that arrived during a prediction are left
out, except the last one. One line says so at the first result after a gap. In this mode:

- `dropped` in a record counts the frames that were left out since the one before, and in `done` all of them, also
  those after the last result. `source_frames` includes them. A broken picture that was left out counts as dropped, not
  as `failed`.
- With `--vid-stride N`, each prediction gets the newest of every `N`th frame.
- Frames are predicted one at a time, so `--batch` has no effect.
- With `--track`, the tracker counts every frame of the camera, also those that were left out. So an object can keep its
  ID over a short pause, and `--track-buffer 30` stays one second at 30 frames per second, with any `--vid-stride`.

`--every-frame` predicts every frame of such a stream instead. Then the results fall further and further behind if the
model is slower than the camera. `--save-video` also needs every frame, because the video has a fixed frame rate.

In all other cases the tracker counts processed frames and does not know the time between them. So with `--vid-stride N`,
a lost track waits `N` times as long for its object: divide `--track-buffer` by `N` (but keep at least 1) for about
the same time. Objects also move farther from one processed frame to the next. Until a track knows its object's speed,
the next box has to overlap the last one (`--track-match-iou`), so with the default settings an object that moves more
than about two thirds of its own width in between can lose its ID. At 30 frames per second, that is 20 widths per
second for `N = 1` and 4 for `N = 5`. A box that scores under `--track-high-thresh` needs an overlap of a half, so
there it is only a third of the width. An object that suddenly turns back can lose its ID at about half that speed.

With `--track`, an object is in the output only once its track has started. That takes a score of 0.6 in one frame, or
of `--track-high-thresh` if that is higher (`--track-new-thresh` changes it). With `--track-min-hits N`, the object has
to be found in `N` frames in a row, the first included. An object that never reaches the score is missing, even if it is
above `--conf` and the same command shows it without `--track`. Small objects are affected most. To start tracks at 0.4,
set `--track-high-thresh 0.4 --track-new-thresh 0.4`: more wrong boxes then get a track too. A higher `--conf` does not
remove weak boxes with `--track`, because the tracker needs them to follow an object that is partly covered. Without
`--thresholds`, only the `--track-...-thresh` options decide.

With `--json`, each processed frame is flushed immediately as one compact JSON line:
`{"event":"prediction","frame":0,"source_frame":0,"timestamp_ms":...,"source":"...","width":W,"height":H,"image":{"width":W,"height":H},"boxes":[...],"timing":{...},"device":"...","dtype":"...","saved":...}`
(with `track_id`, `age`, `hits` on each box and `frame_index` when `--track` is active, and `dropped` for a live stream
that uses only its newest frame), followed by a final summary
record `{"event":"done","stream":true,"source":"...","frames":N,"source_frames":M,"failed":F,"boxes":B,"fps":...,"tracks":T,"dropped"?:D,"stopped_early":false,"stop_reason":"eof"|"max_frames"|"interrupted","vid_stride":1,"preset":"...","effective":{...},"saved_video"?:...}`.
In `--json` mode, per-frame human lines are omitted from stderr so pipe clients reading only stdout never stall on a
full stderr buffer; if stdout closes, `folo predict` exits cleanly with `io_error` (exit 1).

```sh
# Pipe raw RGB24 frames from any producer with live ByteTrack and flushed JSON lines
folo predict --model folo-n --stdin-rgb24 640x480 --track --json

# Stream directly from an IP camera's HTTP MJPEG endpoint without ffmpeg
folo predict --model folo-n http://127.0.0.1:8080/video.mjpeg --track --vid-stride 2 --max-frames 100 --save out/ --json

# Run tracked detection directly on an MP4 video and export an annotated MP4
folo predict --model folo-n game.mp4 --track --preset fast --half --save-video annotated.mp4 --json

# Run live inference on an RTSP camera stream (TCP transport, credentials redacted)
folo predict --model folo-n rtsp://user:pass@192.168.1.50:554/stream --track --vid-stride 2 --json
```

## ONNX export

`folo export --model W --format onnx` loads the weights for inference (the EMA when present), fuses Conv+BN in f32
(docs/MODEL.md §9.1) and writes an ONNX model, opset 17 (IR version 8), default domain only. The protobuf is FOLO's
own encoder; no ONNX library is involved. The graph is FOLO's forward pass op for op: `Conv`, SiLU as `Sigmoid` ×
`Mul` (opset 17 has no SiLU; runtimes fuse the pair), `MaxPool`, `Resize` (nearest, asymmetric, floor) for the
upsamples, `Concat`, `Split`, `Add`, and for the attention block `Reshape`, `Transpose`, `MatMul`, `Mul`, `Softmax`
and `Shape`. A model part the exporter has no mapping for fails with `not_implemented` (exit 4) naming it, and
never writes a partial file. No FOLO v1 model has such a part.

| flag | default | effect |
|---|---|---|
| `--imgsz N` | the model's training imgsz (`folo.imgsz`) | square input size, or the longer side with `--frame`; a multiple of 32 in 32..=8192 |
| `--frame WxH` | off | size of your camera's pictures, such as `1280x720`: the graph gets their shape instead of a square (below). Excludes `--dynamic` and `--dynamic-hw` |
| `--batch N` | 1 | fixed batch size (excludes `--dynamic` and `--dynamic-batch`) |
| `--dynamic` | off | symbolic `batch`, `height`, `width` (any batch, any H and W that are multiples of 32); excludes `--batch` |
| `--dynamic-batch` | off | symbolic `batch` only, with static H/W (fixed anchor grid); excludes `--batch`; combine with `--dynamic-hw` for `--dynamic` |
| `--dynamic-hw` | off | symbolic `height` and `width` only, with fixed `--batch`; combine with `--dynamic-batch` for `--dynamic` |
| `--half` | off | f16 weights, input, activations and outputs (default name `<name>-f16.onnx`) |
| `--project-neck` | off | [Project before upsampling](VISION.md#project-before-upsampling) at two joins in the neck. F32 graphs only. The default filename ends in `-projected.onnx` or `-decoded-projected.onnx`. |
| `--decode` | off | decode in the graph (below) instead of the raw head outputs (default name `<name>-decoded.onnx`) |
| `--max-det N` | 300 | `--decode` of an `o2o` model: detections per image, `K = min(N, A)`. A `usage` error for every other graph |
| `--head o2m\|o2o` | the model's | the head branch to export: an `o2o` model (trained with `--head o2o`) exports its one-to-one branch, or with `--head o2m` its one-to-many branch; the other branch's tensors are left out |

**A graph in the shape of your camera (`--frame`).** A graph is a square by default. A 1280x720 picture fills only 640x360
pixels of a 640x640 square, and the graph computes the gray rest as well. With `--frame 1280x720`, width first, the input
of such a model is 640x384: `--imgsz` stays the longer side, and the other one ends at the next multiple of 32. For folo-n
that is 40% fewer multiplications. The command prints the size of the input.

- **Detectors:** `folo predict` puts a single picture on the same canvas, so the graph finds the boxes of
  `folo predict --preset fast` without `--fit-area`. A square graph finds slightly different ones.
- **Models for masks, poses, OBB, depth and semantic segmentation:** `folo predict --rect` puts a single picture on
  the same canvas ([below](#input-of-the-other-models)). Without the flag it runs them on a square, and the results of
  the graph differ slightly. Classifiers always see a square, so `--frame` is an error for them.
- **Use `--frame`** for one camera, or several with the same shape, and for runtimes that want fixed sizes, such as
  TensorRT or Core ML. **Use `--dynamic`** for pictures of different shapes, if your runtime can leave the sizes open.
- **A picture of another shape still fits, but can get smaller.** On a 640x384 input, an upright 720x1280 picture shrinks to
  216x384 pixels. On the square it would be 360x640. Small objects get lost that way.
- **If your own code feeds the graph,** scale a picture of the camera so that its longer side is `--imgsz`, round the other
  side, and only then add the gray. Fitting it into the finished input can lose a pixel: 1920x1153 has to become 640x384,
  not 639x384. FOLO's own runtimes in Python do it this way.

**Input** `images: [B, 3, H, W]`, RGB in `[0, 1]` (`u8 / 255`, no mean/std), letterboxed as docs/MODEL.md §9.2
says (gray 114 padding, and FOLO's resize: a box prefilter on 2× or larger reductions, then bilinear). Parity with
`folo predict` needs the same preprocessing: another resize changes the input pixels, so scores, and with them boxes
and which detections pass `conf`, can differ (on 1080p frames PIL's resize kept the boxes but moved scores by up to 0.15). **Outputs**, raw (default): `box_raw: [B, 64, A]` (DFL logits, channel `side · 16 + bin`,
sides left, top, right, bottom) and `cls_raw: [B, nc, A]` (class logits), docs/MODEL.md §6.3. With `--decode`, one
output `detections: [B, A, 4 + nc]`: per anchor `x1, y1, x2, y2` in input pixels, then the `nc` class scores after
the sigmoid (docs/MODEL.md §6.4: the DFL softmax expectation and the anchor decode run in the graph). NMS is not in
the graph: apply docs/MODEL.md §9.3 (class-aware, `iou 0.7`) and map the boxes back through the letterbox. That gives the
boxes of `--preset fast`. For most of what `balanced` adds, use the [Python SDK](PYTHON.md#balanced-for-exported-models) or
[`folo_postprocess`](FFI.md#boxes-from-another-runtime) in C. `A` is
the anchor count, `(H/8)(W/8) + (H/16)(W/16) + (H/32)(W/32)` (8400 at 640), level-major (stride 8 first), row-major
within a level; it is the symbolic `anchors` with `--dynamic`, where the decode builds its anchor grid from the
feature-map shapes. Weights are initializers under their `.folo` names (`backbone.stem.conv.weight`, ...).

**End to end (`o2o` head).** The raw outputs of an `o2o` export are its one-to-one branch's, laid out the same way.
With `--decode` the graph also does the NMS-free selection of docs/MODEL.md §6.6, so its one output
`detections: [B, K, 6]` (`K = min(--max-det, A)`, symbolic `max_det` with `--dynamic`) is final: rows
`x1, y1, x2, y2, score, class` (class as a float) sorted by descending score, the `K` anchors with the highest
max-class score, then the `K` best (anchor, class) pairs among them (`ReduceMax`, `TopK`, `GatherND`). Apply your
`conf` (keep rows with `score > conf`) and map the boxes back through the letterbox; there is no NMS to run. An
`--half` graph does the selection in f32 and its `detections` stay f32 (an f16 class id is exact only up to 2048).

`metadata_props` hold the model's `folo.*` metadata (`folo.arch`, `folo.config`, `folo.classes`, `folo.imgsz`,
`folo.dtype`, `folo.fused = "true"`, `folo.coco_fit` for a model with the [COCO mark](#coco-mark), and `folo.metrics` /
`folo.created` and unknown `folo.*` keys of the source),
`names` (`{"0": "<class 0>", ...}`) and `folo.onnx.*`: `outputs` (`raw`, `decoded`, or `end2end` for a decoded `o2o`
head), `head` (`o2m` or `o2o`, the exported branch), `max_det` (end to end only), `output_names`, `imgsz`
(`[H, W]`), `batch` (a number or `dynamic`), `dynamic`, `opset`, `strides`, `reg_max`.

With `--json`, one record: `{"path", "bytes", "format": "onnx", "dtype": "f32"|"f16", "fused", "source": "ema"|"model",
"arch", "classes", "opset", "imgsz", "height", "width", "batch", "dynamic", "dynamic_batch", "dynamic_hw", "project_neck", "decode", "head", "inputs": [{"name", "dtype", "shape"}],
"outputs": [...], "seconds"}` (symbolic dimensions are strings in `shape`; `imgsz` is the longer side; `height` and
`width` are `null` when they are symbolic). FOLO v2-Iso (`folo2-*`) checkpoints are
also supported with `--format onnx` (fusing Conv+BN and `WsQARepConv3x3` into inference form before writing opset 17).

**Parity.** `crates/folo-cli/tests/onnx.rs` exports folo-n and folo-s (f32 and f16, raw and decoded, plus dynamic
graphs at other batches and rectangular sizes, and a folo-n with `--frame`) and an `o2o` folo-n (raw, end to end in f32 and f16, dynamic, a small
`--max-det`, and its `--head o2m` branch), runs them in onnxruntime with `bench/parity/onnx_check.py` (which
also runs `onnx.checker.check_model` with `full_check`) and compares with FOLO's forward pass element-wise,
`|onnx − folo| ≤ tol · max(|onnx|, |folo|, 1)`: f32 within `1e-4` (max) and `1e-5` (mean), f16 within `1e-1` (max)
and `5e-3` (mean), since an f16 graph rounds every activation to half precision while FOLO computes in f32.
End-to-end outputs are compared row by row, so that near-equal scores may come out in either order (the score
columns must agree, every ONNX row must be one of FOLO's rows, the same class, score and box, and every FOLO row must be in the ONNX output unless it ties at the cutoff; `bench/parity/test_onnx_check.py` tests the comparison). The test
needs a Python with `onnx`, `onnxruntime` and `numpy` (set `FOLO_ONNX_PYTHON` to its interpreter, e.g. `python`, or
`FOLO_ONNX_VENV` to a venv folder) and skips without one, unless `FOLO_ONNX_REQUIRED=1`, which CI's
`rust (linux, apps)` job sets (docs/CI.md).

```sh
folo export --model best.folo --format onnx                            # best.onnx: f32, 1x3x640x640, box_raw + cls_raw
folo export --model best.folo --format onnx --decode --dynamic         # detections [batch, anchors, 4 + nc]
folo export --model folo-n --format onnx --decode --project-neck --output nano.onnx
folo export --model best.folo --format onnx --half --imgsz 320         # best-f16.onnx
folo export --model best.folo --format onnx --frame 1280x720           # 1x3x384x640, for a 1280x720 camera
folo export --model o2o.folo --format onnx --decode                    # o2o model: detections [1, 300, 6], no NMS
```

## Segmentation and pose

`folo train --task segment` trains a detector that also outlines each object with a mask, and `--task pose` one that
also finds keypoints ([VISION.md](VISION.md#instance-segmentation-and-pose)). The default, `--task detect`, trains the
detector of the rest of this page. The `.folo` files name their task, so `val`, `predict`, `export` and
`describe MODEL.folo` need no flag for it.

```sh
folo train --task segment --data my-shapes --model folo-n --epochs 100
folo val --model runs/my-shapes-n-segment/weights/best.folo --data my-shapes
folo predict --model runs/my-shapes-n-segment/weights/best.folo photos/ --save out
folo export --model runs/my-shapes-n-segment/weights/best.folo --format onnx --decode
# Keypoints, starting from the weights of a trained detector
folo train --task pose --data my-people --weights folo-n
```

**Data.** A YOLO dataset folder or its `data.yaml`, with polygon labels for `segment`, and with keypoint labels and
`kpt_shape` for `pose` ([DATA.md](DATA.md#segmentation-and-pose-labels)). COCO and VOC files are not read for these tasks.

**Training.** `--model` names the architecture to train from scratch (`folo-n` through `folo-x`, `folo2-n` through
`folo2-x`). `--weights`, or a `.folo` file as `--model`, starts from a detector or from a model of the same task: every
tensor that fits is taken. The class outputs stay fresh when the class names differ, and the keypoint outputs when
`kpt_shape` does, or `flip_idx` where both have one. The run writes `weights/last.folo` after each epoch and
`weights/best.folo` when the mask or keypoint mAP50-95 improves, both with the averaged weights and their metrics. As
for a detector, the average spans about a quarter of a run that starts from `--weights`, and stays close to the current
weights in a short run from scratch. `--set ema=false` turns it off. Without validation images it measures the training
split, with a warning.

- Flags: `--data`, `--format auto|yolo`, `--model`, `--weights`, `--name`, `--project`, `--epochs`, `--batch N`,
  `--imgsz`, `--device` (one device), `--optimizer auto|sgd|adamw` (`auto` is SGD), `--lr0`, `--lrf`,
  `--warmup-epochs`, `--patience`, `--fliplr`, `--seed`, `--set` and `--json-events`. Any other flag is a `usage` error
  that names it: mosaic, mixed precision, distillation, several GPUs and `--cloud` are for detectors.
- `--set KEY=VALUE` takes the keys of the run's `config.json` `train` object: the settings of `TaskTrainConfig`, such
  as `momentum`, `weight_decay` or `ema`, and those of the loss, such as `loss.mask.dice_gain` or
  `loss.keypoints.keypoint_gain`.
- `folo stop RUN` and Ctrl+C end the run after the current batch. The unfinished epoch is dropped. Such a run cannot be
  resumed: train on with `--weights RUN/weights/last.folo`.

With `--json`, a run prints the `status`, `log`, `epoch` and `done` records of a detector's run, but no `step` records.
`metrics.jsonl` holds the same lines without the last. A run that fails ends with an error `log` line and a
`status` record `failed` with `error` and `error_code`. As for a detector, a run that fails before its first checkpoint
removes its run folder. An `epoch` record, with a line break added:

```json
{"event":"epoch","epoch":3,"train_loss":{"box":2.1,"cls":1.4,"dfl":1.2,"mask_bce":0.9,"mask_dice":0.4,"total":6.0},
 "val":{"map50":0.61,"map50_95":0.38,"masks":{"map50":0.58,"map50_95":0.33}},"duration_s":4.2}
```

| key | `segment` | `pose` |
|---|---|---|
| loss terms in `train_loss`, after `box`, `cls`, `dfl` and `aux` (the extra terms of v2 detectors) | `mask_bce`, `mask_dice` | `keypoint`, `visibility` |
| own metrics in `val`, next to the box metrics of a detector | `masks` | `keypoints` (OKS) |
| `best.metric` in `done` | `masks.map50_95` | `keypoints.map50_95` |

The metrics of a task are `map50`, `map50_95`, `map_per_iou` (IoU or OKS 0.50 to 0.95), `recall` and `per_class`.

**`folo val`** takes `--split`, `--batch`, `--imgsz`, `--device`, `--half` and `--precision f32|f16`. It evaluates with
the thresholds of validation (confidence 0.001, IoU 0.7, 300 detections) and prints the box mAP next to the mask or OKS
mAP. Its record has the box metrics at the top level, as for a detector, and `masks` or `keypoints` beside them.

**`folo predict`** reads images, folders, globs and image URLs. It takes `--conf`, `--iou`, `--agnostic-nms`,
`--multi-label`, `--classes`, `--max-det`, `--batch`, `--imgsz`, [`--rect`](#input-of-the-other-models), `--device`,
`--half`, `--precision f32|f16`, `--vid-stride`, `--max-frames` and `--save`. Videos, webcams, streams, tracking, tiles,
test-time augmentation and presets are for detectors. Each `prediction` record lists its `boxes` with `x1`, `y1`, `x2`,
`y2`, `score`, `class` and `name`, in pixels of the image, and

- `mask` (`segment`): `{"area","size":[height,width],"counts"}`, COCO's uncompressed run lengths. `counts` alternates
  between unset and set pixels, down each column from the left, and starts with the unset ones. `area` is the number of
  set pixels. `pycocotools.mask.frPyObjects(mask, height, width)` reads it.
- `keypoints` (`pose`): `[x, y, confidence]` for each keypoint in the order of the dataset. The confidence is the
  probability that the keypoint is there, seen or hidden, and 1 for layouts without visibility.

`timing` has `decode_ms`, `predict_ms` and `total_ms`. `--save DIR` writes a copy of each image with tinted masks, or
with the keypoints of confidence 0.5 or more, joined to a skeleton for the 17 keypoints of COCO and the 13 of FOLO's
stick figures.

**`folo export`** writes the same formats as for a detector. The ONNX graph has the raw outputs of the detector plus
`coef_raw` and `proto_out`, or `kpt_raw`. With `--decode` its first output is `det_out`
([VISION.md](VISION.md#instance-segmentation-and-pose)). `--head` and `--project-neck` do not apply. The record names
the `task`.

## Classification and oriented boxes

`folo train --task classify` trains a model that names the class of a whole image, and `--task obb` a detector whose
boxes turn with their objects, as for aerial photos ([classification](VISION.md#image-classification-classify),
[oriented boxes](VISION.md#oriented-boxes-obb)). `val`, `predict`, `export` and `describe MODEL.folo` find the task in
the file, as for [segmentation and pose](#segmentation-and-pose). What that section says about the run folder,
`folo stop`, `--json` and averaged weights holds here too.

```sh
# A classifier on the backbone of a trained detector
folo train --task classify --data flowers --weights folo-n --epochs 50
folo val --model runs/flowers-n-classify/weights/best.folo --data flowers
folo predict --model runs/flowers-n-classify/weights/best.folo photos/ --max-det 3 --save out
# Rotated boxes, for objects seen from above
folo train --task obb --data ships --weights folo-n --set augment.degrees=180 --set augment.flipud=0.5
folo predict --model runs/ships-n-obb/weights/best.folo harbor.png --save out --save-txt
folo export --model runs/ships-n-obb/weights/best.folo --format onnx --decode
```

**Data.** `classify` reads a folder with `train/<class>/<image>`, and `val/` and `test/` alike
([DATA.md](DATA.md#image-folders-classification)). `obb` reads a YOLO dataset folder or its `data.yaml` with four corners
per object ([DATA.md](DATA.md#yolo-obb-rotated-boxes)).

**Training.** `--model` names the architecture to train from scratch. `--weights`, or a `.folo` file as `--model`,
starts from other weights:

- `classify` takes the backbone of a detector or of any model that `--task` trains. From a classifier it takes the head
  too, with its `embed` and `dropout`.
- `obb` starts from a detector or an oriented-box model, and keeps its head (`o2m` or `o2o`) unless `--head` names one.

Class outputs stay fresh when the class names differ. Both tasks take `--data`, `--model`, `--weights`, `--name`,
`--project`, `--epochs`, `--batch N`, `--imgsz`, `--device` (one device), `--optimizer auto|sgd|adamw|musgd` (`auto` is
MuSGD; AdamW needs a smaller `--lr0`, about 0.001), `--lr0`, `--lrf`, `--cos-lr`, `--warmup-epochs`, `--patience`,
`--fliplr`, `--hsv`, `--seed`, `--set` and `--json-events`. Any other flag is a `usage` error that names it.

| | `classify` | `obb` |
|---|---|---|
| image size without `--imgsz` | 224 | 640 |
| more flags | none | `--format auto\|yolo`, `--head`, `--mosaic`, `--scale`, `--translate`, `--close-mosaic` |
| own keys of `--set` | `label_smoothing`, `dropout`, `augment.*` (`min_area`, `max_stretch`, `fliplr`, `flipud`, `hsv`, `erasing`) | `loss.*` and `augment.*`, such as `augment.degrees` |
| loss terms in `train_loss` | `cls` | `box`, `cls`, `dfl`, `angle` |
| `best.metric` in `done` | `top1_acc` | `map50_95` |

Both also take the keys of `FitConfig` with `--set`, such as `momentum`, `weight_decay`, `nominal_batch` or `ema`. Color
changes for `classify` are weaker than a detector's unless `--hsv` is given.

**`folo val`** takes `--split`, `--batch`, `--imgsz`, `--device`, `--half` and `--precision f32|f16`.

- `classify`: `top1_acc`, `top5_acc`, `mean_class_acc` (the mean of the classes' own top-1 accuracy), `per_class`, and
  the 20 most frequent `confusions`, each `{"class","name","predicted","predicted_name","images"}`. The text output lists
  the first five. Folders are matched to the model's classes by name, so a dataset may have only some of them; a class
  that the model does not know is `invalid_dataset`.
- `obb`: `map50`, `map75`, `map50_95`, `recall50` and `per_class`, with the exact overlap of the rotated boxes, at
  confidence 0.001 and IoU 0.7. `boxes` counts the labelled objects.

**`folo predict`** reads images, folders, globs and image URLs. Both tasks take `--max-det`, `--batch`, `--imgsz`,
`--device`, `--half`, `--precision f32|f16`, `--vid-stride`, `--max-frames` and `--save`.

- `classify` looks at the central square of an image. A `prediction` record lists the best classes in `top`, each
  `{"class","name","score"}`, best first. `--max-det` says how many, 5 by default. `--save` writes them on the image.
- `obb` also takes [`--rect`](#input-of-the-other-models), `--conf`, `--iou` (0.45 by default), `--agnostic-nms`,
  `--multi-label` and `--classes`. With `--classes`, boxes of other classes neither suppress one nor count towards
  `--max-det`. Each of the `boxes` has `cx`, `cy`, `w`, `h`, `angle` and `corners` in pixels of the image, and `class`,
  `name` and `score`. The angle is in radians, from the x axis to the `w` side, clockwise on the screen, in `[0, π/2)`.
  `--save` draws the rotated boxes.
- `--save-txt` (`obb`, with `--save`) writes a label file per image with the lines of a YOLO-OBB dataset:
  `class x1 y1 x2 y2 x3 y3 x4 y4`, in fractions of the image size, and the score after them with `--save-conf`. Of a box
  that goes over the edge, it is the largest box at the same angle that fits inside both that one and the image. The
  record has the file in `labels`.

A record of `obb`, with line breaks added and numbers shortened:

```json
{"event":"prediction","task":"obb","file":"harbor.png","image":{"width":1024,"height":768},
 "timing":{"decode_ms":6.1,"predict_ms":21.4,"total_ms":27.5},"device":"gpu:0","dtype":"f32","saved":"out/harbor.png",
 "boxes":[{"cx":412.5,"cy":300.2,"w":96.0,"h":28.4,"angle":0.52,
           "corners":[[447.1,336.4],[461.2,311.7],[377.9,264.0],[363.8,288.7]],"class":0,"name":"ship","score":0.91}]}
```

**`folo export`** writes the same formats as for a detector. The ONNX graph of `classify` has the output `logits`, or
`probs` with `--decode`. The one of `obb` has `box_raw`, `cls_raw` and `angle_raw`, or `detections` with `--decode`.
`--head` and `--project-neck` do not apply.

## Depth

`folo train --task depth` trains a model that says how far away each pixel is
([VISION.md](VISION.md#monocular-depth)). `val`, `predict`, `export` and `describe MODEL.folo` find the task in the file.
What [segmentation and pose](#segmentation-and-pose) say about the run folder, `folo stop`, `--json` and averaged weights
holds here too.

```sh
# On images with measured depths up to 80 metres, from the backbone and neck of a trained detector
folo train --task depth --data kitti --weights folo-n --min-depth 0.001 --max-depth 80 --depth-scale 256 --name street
# How close the model comes to measured depths. KITTI stores 256 steps per metre
folo val --model runs/street/weights/best.folo --data kitti --depth-scale 256
# A colour picture of each photo, and its depths with 256 steps per metre. Millimetres, the default, end at 65 metres
folo predict --model runs/street/weights/best.folo photos/ --save out --save-maps --depth-scale 256
folo export --model runs/street/weights/best.folo --format onnx
```

**Data.** `--data` is a folder with images in `images/<split>/` and a grayscale PNG of the same name for each in
`depths/<split>/` ([DATA.md](DATA.md#depth-maps)). `--depth-scale STEPS` of `train` and `val` says how many steps of a
16-bit map are one metre, 1000 by default. Maps with 8 bits are read as depths from 0 to 1, with a warning, and do not go
with this flag.

**`folo train`** starts from the backbone and neck of a detector or from a depth model with `--weights`, or a `.folo` file
as `--model`. Otherwise, `--model` names the architecture to train from scratch.

- `--min-depth` and `--max-depth` are the smallest and the largest depth that the model can predict, 0.1 and 10 by
  default, which suits rooms. Measured depths outside this range are ignored, and a warning says so when they are most of
  them. A depth model keeps its own range unless these flags change it. It then has to learn the new scale first.
- Without the flags, `--epochs` is 50, `--lr0` 0.0005 and `--warmup-epochs` 1, not the values of a detector.
  `--optimizer` takes `auto`, which is AdamW, `adamw` and `sgd`. SGD needs a larger `--lr0`.
- It also takes `--data`, `--depth-scale`, `--name`, `--project`, `--batch N`, `--imgsz` (640 by default), `--device` (one
  device), `--lrf`, `--patience`, `--fliplr`, `--seed`, `--set` and `--json-events`. Any other flag is a `usage` error
  that names it. Mirroring is the only augmentation.
- `--set` takes the keys of `DepthTrainConfig`, such as `weight_decay`, `nbs`, `ema` or `median_scaling`, those of the
  loss, such as `loss.grad_gain`, and `min_depth`, `max_depth` and `depth_scale`.
- `train_loss` has `silog` and `grad`. `best.folo` is from the epoch with the highest `delta1`, the share of pixels within
  a factor of 1.25 of the measured depth. `val` in an `epoch` record has the metrics of `folo val` below without
  `skipped_images`: a warning at the start of the run covers the images that are left out.

`val` and `predict` run the model on a square of its own input size, with the image padded to fit, in `f32`. `--imgsz` and
`--half` change that, and [`--rect`](#input-of-the-other-models) for `predict`. Depths are in the unit of the training
data, which is metres for metric data.

**`folo val`** takes `--split`, `--batch`, `--imgsz`, `--device`, `--half`, `--precision f32|f16`, `--depth-scale` and
`--median-scaling`.

- Only depths between the smallest and the largest that the model can predict count. Without any, the command fails with
  `invalid_dataset`, most often because of a wrong `--depth-scale`.
- `--median-scaling` first multiplies each prediction so that its median is that of the measured depths. Use it for a
  model that knows which pixel is closer, but not how far away it is.

The record has the means over the images of the [depth metrics](METRICS.md#depth-metrics). An example with line breaks
added, whose numbers are not a measurement:

```json
{"task":"depth","model":"runs/street/weights/best.folo","data":"kitti","split":"val","imgsz":640,"images":652,
 "images_without_depth":0,"skipped_images":0,"abs_rel":0.072,"sq_rel":0.27,"rmse":2.84,"rmse_log":0.11,"silog":10.4,
 "delta1":0.941,"delta2":0.990,"delta3":0.998,"min_depth":0.001,"max_depth":80.0,"in_range_share":1.0,
 "depth_scale":256.0,"median_scaling":false,"device":"gpu:0","dtype":"f32","seconds":14.2}
```

| key | meaning |
|---|---|
| `images` | the images behind the metrics |
| `images_without_depth` | more images, without any measured depth that counts |
| `skipped_images` | images of the split that are unreadable or have no usable depth map. A warning says how many |
| `min_depth`, `max_depth`, `in_range_share` | the range of the model, and the share of the measured pixels inside it |
| `depth_scale` | as used, or `null` if all maps have 8 bits |

**`folo predict`** reads images, folders, globs and image URLs, and takes `--batch`, `--imgsz`, `--rect`, `--device`,
`--half`, `--precision f32|f16`, `--vid-stride`, `--max-frames`, `--save`, `--save-maps` and `--depth-scale`. A
`prediction` record has the smallest, mean and largest depth of the image, `"depth":{"min":1.92,"mean":7.31,"max":24.6}`,
in place of `boxes`.

- `--save DIR` writes the depths of each image as colours, from dark blue for the farthest pixel of the image to dark red
  for the nearest.
- `--save-maps`, with `--save`, also writes the depths to `DIR/depths/<image>.png`. That is a grayscale PNG with 16 bits
  and `--depth-scale` steps per metre, 1000 by default, so a map reaches 65.5 metres. For a model that predicts more, the
  command asks for a smaller scale before it starts. Each depth is rounded to the nearest step, and to step 1 if that
  would be 0, because 0 means not measured. The record has the file in `depth_map`, and the `done` record has
  `depths_saved_to` and `depth_scale`.

A `--save` folder where a picture or a map would replace the depth map an image was measured with is a `usage` error.
So is one where a link leads the maps to the pictures. Depths that are not finite numbers are an `internal` error: the
weights of the model are damaged, or too large for `f16`. `predict` checks every pixel, and `val` those it compares with a
measured depth.

The maps are files of a depth dataset, and `DepthMap.save` in [Python](PYTHON.md#semantic-segmentation-and-depth) writes
the same pixels.

**`folo export`** writes the same formats as for a detector. The ONNX graph has one output, `depth`, at a quarter of the
input size. `--frame` gives it the shape of your camera. `--decode`, `--max-det`, `--head` and `--project-neck` are
`usage` errors.

## Semantic segmentation

A model for semantic segmentation gives every pixel a class ([VISION.md](VISION.md#semantic-segmentation)). `val`,
`predict`, `export` and `describe MODEL.folo` find the task in the file. `folo train` does not support it yet: the Rust
API trains such a model. There are no published weights for this task.

```sh
# How well the model finds the classes of masks that it has not seen
folo val --model street.folo --data city/data.yaml
# A coloured picture of each photo, and the class of every pixel
folo predict --model street.folo photos/ --save out --save-maps
# A graph that gives the probability of each class for every pixel of the input
folo export --model street.folo --format onnx --decode
```

**`folo val`** reads a dataset with [one mask per image](DATA.md#semantic-segmentation-masks), and takes `--split`,
`--batch`, `--imgsz`, `--device`, `--half` and `--precision f32|f16`. The dataset must have the classes of the model in the
same order and the same ignore index. Anything else is an `invalid_dataset` error that names the first difference. So is a
split whose masks have no pixel with a class.

The table for people has one line for the whole split and one per class: the IoU, the share of the true pixels that were
found (`accuracy`), and the share of all measured pixels that truly have the class. The record has the same numbers and
more. The formulas are in [METRICS.md](METRICS.md#mean-iou).

| key | meaning |
|---|---|
| `miou`, `mean_accuracy` | the mean IoU over the classes that are in the masks or predicted, and the mean accuracy over those in the masks |
| `fw_iou`, `pixel_accuracy` | the IoU weighted by how common each class is, and the share of all pixels with the right class |
| `pixels` | the measured pixels. Those with the ignore index do not count |
| `per_class` | for each class `class`, `name`, `pixels` (true ones), `iou` and `accuracy`, which are `null` where there is nothing to divide by |
| `classes_with_iou` | how many classes `miou` is the mean of |
| `confusion` | the pixels by true class (rows) and predicted class (columns) |
| `images`, `skipped_images` | the measured images, and those of the split that are unreadable or have no usable mask. A warning says how many |

- **Large pictures weigh more.** All pixels of the split are counted together, each picture at its own size.
- **Rare classes can move the mean.** A class that is in no mask has no IoU (`-` in the table) and does not count, until the
  model predicts it for a single pixel. From then on it counts as 0. The lines below the table name such classes. Compare
  two models on the same split, and look at the classes as well as at the mean.

**`folo predict`** reads images, folders, globs and image URLs, and takes `--batch`, `--imgsz`,
[`--rect`](#input-of-the-other-models), `--device`, `--half`, `--precision f32|f16`, `--vid-stride`, `--max-frames`,
`--save` and `--save-maps`. A `prediction` record has the classes of the image in place of `boxes`, the largest first:

```json
{"event":"prediction","task":"semseg","file":"photos/street.jpg","image":{"width":1280,"height":720},
 "semseg":{"classes":[{"class":0,"name":"road","pixels":552960,"fraction":0.6},
                      {"class":10,"name":"sky","pixels":368640,"fraction":0.4}]},
 "mask":"out/masks/street.png","device":"gpu:0","dtype":"f32"}
```

- `--save DIR` writes each image with every pixel tinted in the colour of its class, and a list of the classes.
- `--save-maps`, with `--save`, also writes the classes to `DIR/masks/<image>.png`. That is a grayscale PNG with 8 bits
  whose values are the class IDs of the model, so it looks almost black. The record has the file in `mask`, and the `done`
  record has `masks_saved_to`. `ClassMap.save` in [Python](PYTHON.md#semantic-segmentation-and-depth) writes the same
  pixels.

The files have the format of the masks of a dataset. A `label_mapping` in its `data.yaml` would change their values once
more, so leave it out for them. A `--save` folder where a picture or a mask would replace the mask of an input in `masks/`
is a `usage` error. `predict` does not know a `masks_dir` from `data.yaml`, so do not save to such a folder: its masks can
be replaced. Scores that are not finite numbers are an `internal` error: the weights of the model are damaged, or too
large for `f16`.

**`folo export`** writes the same formats as for a detector. The ONNX graph has one output. `logits` are the raw scores, at
an eighth of the input size (a quarter for `folo2-*`). With `--decode` it is `scores`, the probabilities of the classes at
the full input size. `--frame` gives the graph the shape of your camera. `--max-det`, `--head` and `--project-neck` are
`usage` errors.

## Input of the other models

`folo predict` pads an image to a square of `--imgsz` pixels for models that find masks, keypoints, oriented boxes, depths
or the class of every pixel. With `--rect` it leaves out the padding that the image does not need, as it does for detectors
by default:

```sh
# 1280x720 runs at 640x384 instead of 640x640
folo predict --model runs/street/weights/best.folo street.jpg --imgsz 640 --rect
```

That is 40% fewer input pixels. Results can change, and neither speed nor accuracy has been compared
([VISION.md](VISION.md#shape-of-the-input)). With `--batch` over 1, a batch whose images need different inputs gets the
square, so what is found in an image can depend on the others. The `done` record has the flag as `rect`. `folo val`
always uses the square for these models. Classifiers look at the central square of an image, so they refuse the flag.

## Datasets

`PATH` is anything `folo_data::open` accepts (docs/DATA.md): a dataset folder, a `data.yaml` or a COCO instances
`.json`. Shared error codes: `path_not_found` (exit 3), `unknown_format` (nothing there looks like a dataset, exit 1),
`invalid_dataset` (a malformed `data.yaml` or COCO file, exit 1), `dataset_unfinished` (below, exit 1),
`output_exists` (`synth` / `convert` into a folder that exists and is not empty, exit 1), `usage` (bad flag values
such as nine classes, exit 2).

`synth`, `convert`, `split`, `merge`, `filter` and `export` keep a `.folo-unfinished` file in the output folder until the dataset is complete. A command
stopped part way leaves it: `stats`, `check`, `convert`, `folo train` and registering in `folo serve` refuse the
folder with `dataset_unfinished`, and writing into it again stops with `output_exists`; both hint "delete the
folder and run the command again", which is the way to recover. FOLO never deletes it for you (docs/DATA.md,
Unfinished datasets).

### `folo dataset synth OUT_DIR`
Generates `--images` images with folo-data's shapes generator (deterministic in the flags) into `OUT_DIR/images/{train,val}`,
`OUT_DIR/labels/{train,val}` and `OUT_DIR/data.yaml`. `--classes` takes up to 8 distinct names: `circle`, `square`,
`triangle`, `star`, `ring`, `cross`, `hexagon` and `heart` get that shape, any other name the next shape no name has
claimed (`apple,square,pear` draws circles, squares and triangles); `data.yaml` keeps the names as given. Images
are square (`--imgsz` side) unless `--vary-aspect`. `--val-frac` (default 0.2) of the images go to `val`.

With `--json`: `{"event":"progress","done":N,"total":T}` records (at most 5 per second, always one with
`done == total`), then `{"event":"done","path","yaml","images","splits":{"train","val","test"},"boxes","classes",
"shapes","imgsz","seed","seconds"}`. Without it, progress is a `\r` line on an interactive stderr and a summary
goes to stdout.

### `folo dataset stats PATH`
`--json` prints one object: `{"name","path","root","format","classes","splits":{"train","val","test"},
"skipped_images","stats"}` where `stats` is exactly the `stats` object of `docs/API.md` (`boxes`, `empty_images`,
`broken_labels`, `class_counts`, `box_size_hist`, `boxes_per_image_hist`). The human form is a class table with numeric `id`, name (truncated to 24 characters with a trailing `…` when longer; `--json` always lists every class name in full), box count, share and bar (top 40 classes by count when there are more), plus both histograms as a sparkline and one bar per bin.

### `folo dataset check PATH`
Reads every label line and every image (fully decoded; `--headers-only` reads just the headers, faster but blind
to truncated image data) and hashes file contents. Each issue has a kind and a severity:

| kind | severity | what |
|---|---|---|
| `broken_label` | error | a line that is not `class cx cy w h` or a polygon of finite numbers; an unreadable or non-UTF-8 label file |
| `class_overflow` | error | a class id that is negative, fractional, `>= nc` (when names are declared) or `>= 65536` |
| `out_of_range_box` | error | coordinates clearly outside `[0, 1]` (pixels, not normalised) or a negative size |
| `corrupt_image` | error | an image that cannot be read or decoded, or a JPEG cut off mid-scan (no end-of-image marker after the scan data; decoders fill the missing rows with grey, so only the full check sees it) |
| `missing_image` | error | an image named by an image list or COCO JSON that does not exist; a YOLO label file whose image is gone (`labels/train/a.txt` with no `images/train/a.*`: training ignores it), in a label folder paired with an image folder that still holds an image the dataset reads |
| `clipped_box` | warning | a box up to 0.01 outside the image (the loader clips it) |
| `zero_size_box` | warning | a box with no area inside the image (the loader drops it) |
| `duplicate_label` | warning | the same box twice in one file |
| `duplicate_image` | warning | an image with the same bytes as an earlier one (128-bit content hash), including cross-split duplicate leakage (`split leakage (...)`, counted in `counts.split_leakage`) |
| `other` | warning | a split path that does not exist, a COCO image whose declared width / height differ from the file, ... |
| `empty_image` | info | an image without boxes (a background image; never makes the check fail) |

Errors make the loader skip the image (except a truncated JPEG, which decodes with grey rows: fix or remove it);
warnings are fixed up on load. `--min-severity warning` (alias `warn`), `error` or `info` filters listed issues in
both human output (default: `warning`, hiding `empty_image` infos unless `info` is passed, and noting hidden warnings
under `error`) and `--json` (default: `info`, listing every issue). The human summary always reports per-severity
counts (`error(s), warning(s), info(s)`). `--json` prints one report:
`{"path","root","format","classes","images","splits","clean","min_severity","counts":{"error","warning","info","total","split_leakage","by_kind":{kind: n}},"filtered_out","issues":[{"kind","severity","file","line","message","fix"?}],"seconds"}`
(`counts` always covers every issue regardless of `--min-severity`, and `filtered_out` counts the issues omitted from
`issues`). `file` is relative to `root` with `/`
separators; `line` is 1-based for label-line issues and `null` otherwise. Without `fix`, each issue is exactly the
object `GET /api/datasets/{id}/issues` returns. `--fix-dry-run` adds `fix` to each issue (what a
cleanup would do, e.g. `delete line 3`, `clip the box on line 2 to the image`, `remove this copy (and its label
file); keep images/train/a.jpg`) and prints it under each issue; nothing is ever modified.

`--perceptual` also compares what the images look like and reports near-duplicates as `duplicate_image`, with a message
that starts with `perceptual split leakage (` across splits and `perceptual near-duplicate` within one. It finds
recompressed, resized and slightly brighter or darker copies. Cropping can sharply reduce the matches, depending on how
much is removed and where. Different images with the same background, such as frames of a fixed camera, can match too:
look at them before you remove any ([measured](DATA.md#what-the-near-duplicate-check-finds)).

Exit code 0 when `clean` (no errors or warnings). Otherwise the report is followed by the error envelope with code
`dataset_issues` and the exit code is 1.

### `folo dataset convert IN OUT --to yolo|coco|voc`
Reads `IN` with folo-data and writes `OUT` (which must not exist or be empty): images are copied byte for byte to
`OUT/images/<split>/` (file stems made unique within a split, `a.jpg` + `a.png` → `a.jpg`, `a_1.png`; a name
without a readable extension, such as a COCO `file_name` of `a.bin`, gets one from the image content), plus
`labels/<split>/*.txt` and `data.yaml` for YOLO, `annotations/instances_<split>.json` (1-based category ids, pixel
`bbox`) for COCO, or `JPEGImages/`, `Annotations/*.xml` and `ImageSets/Main/*.txt` for Pascal VOC. Images the loader skips (corrupt, missing, broken labels) are left out and counted in
`skipped_images`. An input with no readable images, or YOLO output from a test-only dataset (the YOLO reader needs
a train or val split), fails with `invalid_dataset` (exit 1) before anything is written.
`--json`: `{"input","output","from","to","classes","splits","boxes","skipped_images","seconds"}`.

### `folo dataset split PATH --out DIR --val RATIO [--test RATIO] [--seed 0]`
Pools every readable image from `PATH` (YOLO, COCO or Pascal VOC) and assigns it deterministically into stratified
`train` (`1 - val - test`), `val`, and optional `test` splits using iterative multi-label stratification (`--seed`
controls tie-breaking). Ratios are validated upfront (`invalid_config`, exit 2) before opening the input; `DIR` must
lie outside the input dataset (`usage`, exit 2) and must not exist or be empty (`output_exists`, exit 1). Writes the
input dataset's format unless `--to yolo|coco|voc` is given.
`--json`: `{"input","output","from","to","classes","ratios":{"train","val","test"},"seed","splits","boxes","skipped_images","seconds"}`.

### `folo dataset merge INPUTS... --out DIR`
Merges one or more YOLO, COCO, or Pascal VOC datasets into a unified YOLO dataset at `DIR` (which must lie outside
every input dataset and must not exist or be empty). Class names are unified using `--normalize exact|case-and-whitespace`,
optional `--remap SRC=DST` and `--drop-class NAME` (or `--drop-unmapped`), and optional `--drop-empty-images`.
`--splits preserve|pool-to-train|stratified` controls split assignment (`stratified` requires `--val` and accepts
`--test` and `--seed`). Filename collisions are resolved via `--collisions prefix-on-collision|always-prefix` with
optional per-source `--prefix NAME` values.
`--json`: `{"inputs","output","format","classes","splits","boxes","renamed_collisions","skipped_images","seconds"}`.

### `folo dataset filter PATH --out DIR`
Filters a YOLO, COCO, or Pascal VOC dataset by class whitelist/blacklist (`--include-class`, `--exclude-class`,
`--normalize`, `--keep-all-classes`), split (`--split`), normalized box area (`--min-box-area`, `--max-box-area`),
pixel box dimensions (`--min-box-width`, `--min-box-height`, `--max-box-width`, `--max-box-height`), image dimensions
(`--min-image-width`, `--min-image-height`, `--max-image-width`, `--max-image-height`), and `--drop-empty-images`,
writing the input dataset's format unless `--to yolo|coco|voc` is passed.
`--json`: `{"input","output","from","to","classes","splits","boxes","skipped_images","seconds"}`.

### `folo dataset export PATH --out DIR`
Exports a YOLO, COCO, or Pascal VOC dataset to COCO Detection JSON (`--format coco`, writing
`DIR/annotations/instances_<split>.json` with 1-based category ids, pixel `[x, y, w, h]` bboxes, `area`, `iscrowd`,
and `info` metadata). `DIR` must lie outside the input dataset (`usage`, exit 2) and must not exist or be empty
(`output_exists`, exit 1). Use `--split train|val|test` (repeatable) to export a subset of splits (empty requested
splits are skipped, and failing when none of the selected splits have images returns `invalid_dataset`, exit 1),
`--images copy|link|reference` to choose between copying images
into `DIR/images/<split>/` (default), hard-linking with cross-filesystem copy fallback (`link`), or referencing the
original image files via relative paths without copying bytes (`reference`), `--pretty` for indented JSON, and
`--description TEXT` to set COCO `info.description`.
`--json`: `{"input","output","from","format","images","pretty","classes","categories","splits","boxes","skipped_images","exported_splits":[{"split","annotation_file","images","annotations","linked_images","copied_images","referenced_images"}],"seconds"}`.

## Weights

Published pretrained weights are assets of GitHub releases of this repository, next to a `SHA256SUMS` asset; weights
are never committed to git. `folo weights pull NAME` downloads one into the cache, `$FOLO_WEIGHTS_DIR` or else
`<FOLO_HOME or ~/.folo>/weights/`. Wherever a command takes weights (`train --weights`, `train --teacher`, `val --model`,
`predict --model`, `export --model`) and in `describe`, a published name resolves to its cached file (an existing
file of that name wins); a name that is not downloaded fails with `weights_not_found` (exit 3) and the hint `folo weights pull NAME`.
`folo serve` and `folo mcp` (embedded) list the downloaded ones as models too, with the published name as the model
id (`source: published`, docs/API.md Models): Studio's "Start from", `POST /api/runs` with `"weights": "folo-n"`
and MCP `train { weights }`, `predict`, `val` and `export` take the name as they take any model id. A file pulled
while the server runs lists at once; the server reads the same cache (`$FOLO_WEIGHTS_DIR` or `<FOLO_HOME or
~/.folo>/weights`) whatever its `--data-dir`.

| Name | File | Model |
|---|---|---|
| `folo-n` | [folo-n.folo](https://github.com/himent12/folo/releases/download/models-v2/folo-n.folo) | Nano with a compact localization head |
| `folo-s` | [folo-s.folo](https://github.com/himent12/folo/releases/download/models-v2/folo-s.folo) | Small with the v2 Plus backbone, Looped-FDR and Birkhoff neck mixing |

Both COCO detectors support prediction, export and transfer training from the same file.
Use a build with [packed initializer support](FORMAT.md#training-initializers). The names
stay short across updates. To replace a cached copy, pass `--force`. Files already on
disk remain available by path, including downloads from retired releases.

FOLO never replaces a cached file by itself. `folo weights list` and `folo weights pull` compare its SHA-256 with the
published file and print a note when they differ, offline too. That is not an error: the file can be from an earlier
release, from a mirror or your own, and commands go on using it. With `--json` the note goes to stderr and the records
say `"official": false`. There is no note when `--repo` names another repository or `FOLO_WEIGHTS_BASE_URL` a mirror.
Commands that run a model do not make this check.

When a distillation checkpoint names a retired teacher, resume uses its original
cached file. If you moved the file, supply its new path with `--teacher` when
resuming. A new model is never substituted automatically.

`train --model folo-n` always starts from scratch, even when `folo-n` is cached.
`train --weights folo-n` fine-tunes the downloaded model. `train --weights folo-s`
uses the checkpoint's v2 Plus configuration. Cloud training supports the v1 architecture only, so it
refuses weights with the v2 one, such as the published `folo-s`.

`folo weights pull` downloads the file and its [checksums](https://github.com/himent12/folo/releases/download/models-v2/SHA256SUMS)
over HTTPS without a GitHub account. Transient download failures (HTTP `408`/`429`/`5xx`,
retryable transport/IO errors, or a cut body) retry up to 3 times (4 attempts total) with exponential backoff (starting
at `500 ms`, capped at `10 s`, honoring numeric and RFC 9110 HTTP-date `Retry-After` headers). Only when HTTPS is
refused (`404` from a private fork or mirror or a draft, or `401`/`403`) does the pull fall back to `gh release
download`, which needs a logged-in [`gh`](https://cli.github.com) (`gh auth login`) with access to that repository. For
files of 1 MiB or more, an interactive terminal shows a live progress line with throughput (`KB/s` or `MB/s`, after
100 ms) and ETA, fitting narrow terminals cleanly. Each step has its own time limit, none the whole download: 15 s to
resolve the host name and 15 s to connect, 60 s to send the request and to get the answer's head, and 60 s for each
read of the file, so a stalled connection fails and a slow one does not.

- `FOLO_WEIGHTS_BASE_URL=<base>` downloads `<base>/<tag>/<file>` (and `<base>/<tag>/SHA256SUMS`) instead of the
  GitHub release: a mirror is a folder per release tag with the release's files, served over HTTP(S). A file the
  mirror answers `404` for falls back to `gh` as above.
- `FOLO_WEIGHTS_RETRY_DELAY_MS=<ms>` sets the initial retry backoff delay in milliseconds (default `500`, capped at
  `10000`; `0` disables sleeping between retries).
- `FOLO_GH=<program>` is the GitHub CLI the fallback runs (default `gh`, looked up on `PATH`).

A command that takes a published name that is not downloaded (`train --weights`, `--model` of `val` / `predict` /
`export`, `describe`) does not download it: it stops at once with `weights_not_found` (exit 3) and the hint
``run `folo weights pull NAME`, then this command again``, so a run never starts on a download it did not ask for. A
first fine-tune is two commands ([QUICKSTART](QUICKSTART.md#fine-tune-from-pretrained-weights)):
`folo weights pull folo-n` (or `folo-s`), then `folo train --data <dataset> --weights folo-n`. Without `folo`,
`gh release download models-v2 --repo himent12/folo --pattern 'folo-n.folo' --pattern SHA256SUMS` (or the
release URLs) then `sha256sum -c --ignore-missing SHA256SUMS` does the same by hand.

### Damaged checkpoints

A checkpoint of a detector run has [checksums](FORMAT.md#checksum-of-a-checkpoint). `export`, `quantize`,
`weights condense`, `weights soup` and `weights tables` compare them before they start, because the new file would have
the damage too. They stop with `invalid_weights` (exit 1) if the weights they need are not the ones that training wrote,
for example after a broken copy. Damage outside the averaged weights, such as in the state of the optimizer, stops only
`weights tables`, which copies everything, and `weights soup --no-ema`. It stops the others too if the checkpoint has no
averaged weights, no checksum for them alone, or tensors without an average, because then the whole file is compared.
Weights files and checkpoints of older versions have no checksum, and are accepted as before.

Training compares the files that it reads before its first step. A detector run does that before it caches images and
builds its model:
- `train --resume` needs the whole file.
- `train --weights` starts from the trained weights, and refuses a checkpoint if anything in it is damaged. If its
  averaged weights are whole, the message says how to start from those: with `--set transfer_load_ema=true`, or for
  another `--task` from the file that `folo export --format weights` writes.
- `train --teacher` and `omni train --transfer-from` use the averaged weights, so they follow the rule for exports.

If you changed a checkpoint on purpose, [give it new checksums](FORMAT.md#checksum-of-a-checkpoint). `predict` and `val`
do not compare.

### Detector calibration tables

Attach model-specific readouts to detection weights or a checkpoint to use the same calibration
on another machine without distributing separate JSON files.

```sh
folo weights tables best.folo -o calibrated.folo --rank-table rank.json --edge-table edges.json
folo describe calibrated.folo --json
folo val --model calibrated.folo --data shapes
folo predict --model calibrated.folo photo.jpg
folo weights tables calibrated.folo -o plain.folo --clear-rank-table --clear-edge-table
```

Specify at least one edit. Leave out a table to keep it, or clear it without parsing it. Each
new table must pass the same checks as a sidecar. The output must differ from the input and
table files. Use `--overwrite` to replace an existing output atomically. The `--json` record
includes `input`, `output`, `arch`, the resulting `rank_table`, `edge_table` and `coco_fit` booleans
and `notes`, a list of texts.

For `predict` and `val` under the default `--preset balanced` (or `--preset accurate`), embedded
calibration tables activate automatically out of the box unless `--no-embedded-tables` or a
conflicting explicit override is passed:
- An embedded `folo.rank_table` on an `o2m` DFL model auto-enables `score = dfl-rank`,
  `fusion = sebf`, and `iou = 0.78` for any unoverridden field. For a 27-feature IoU-aware table
  on a FOLO v2 `iou_head` model, `iou_alpha` is automatically set to `0.0` (with an advisory note)
  unless `--iou-alpha` was explicitly passed (explicit `--iou-alpha > 0` fails closed to avoid
  double-counting IoU).
- An embedded `folo.edge_table` on a single-pass 3-channel RGB model auto-enables
  `refine_edges = true` unless `--no-refine-edges` was passed (multi-view modes skip it with a note).
- Explicit `--preset fast` keeps fast plain inference without forcing embedded tables on.
- Explicit `--rank-table` and `--edge-table` always take precedence over embedded tables and
  built-in COCO coefficients; `--no-embedded-tables` skips both embedded tables while keeping
  explicit files. Invalid embedded tables raise `invalid_config` only when selected.

The JSON prediction summary and validation record report an active custom table as its file path
or `"embedded"`. Threshold calibration records the same fingerprint for the same coefficients in
either location. Exporting fused weights preserves calibration. `weights soup`, `train --weights`
and `quantize` discard it. So does `train --resume`, because the next epochs change the weights. Fit
new tables for the resulting weights and inference precision.

#### COCO mark

FOLO has a score table and an edge table that were fitted on COCO. `--preset balanced` and `accurate`
use them only for a model that is marked as trained on COCO. The published models count as marked. A
model that you train on COCO yourself does not, and the preset says so in a note. Mark a copy of it:

```sh
folo weights tables best.folo -o marked.folo --coco-fit
folo describe marked.folo --json                            # "coco_fit": true
folo weights tables marked.folo -o plain.folo --clear-coco-fit
```

- FOLO refuses the mark for a model that the tables do not fit: other classes than the 80 of COCO in
  their order, an `iou_head`, or another `reg_max`, other strides or another number of channels.
- FOLO cannot see what a model was trained on. If you fine-tuned a model with the 80 COCO classes on
  other images, compare both files with `folo val` on your own validation images before you use the mark.
- Tables of the model itself take precedence. With a score table but no edge table, `accurate` refines
  boxes with the built-in edge table.
- The mark has no effect with the NMS-free `o2o` head. It counts with `--head o2m`.
- Training drops the mark, both with `--weights` and with `--resume`. `export` and `quantize` keep it.

### `folo weights soup INPUTS... --output PATH [--weights W1,W2,...] [--no-ema] [--fuse-bn] [--recalibrate-data DIR ...] [--greedy-data DIR ...]`

Computes a weighted linear average ("model soup") of two or more compatible `.folo` checkpoints or weights files and
writes the resulting `weights` file atomically to `-o` / `--output`:

- **Inputs & compatibility.** Accepts local `.folo` files (or cached published names). Every input must share the same
  task, architecture, `folo.config`, class list (for detectors), fusion status (`folo.fused`), and logical tensor keys
  and shapes. LUT-packed (`folo.packing`) and int8-quantized (`folo.quant`) files are rejected (`invalid_weights`,
  exit 1) because linear averaging requires unpacked floating-point weights.
- **Weights.** Uniform averaging (`1/N`) by default. When `--weights W1,W2,...` is supplied, its count must equal the
  number of inputs, every value must be finite and strictly positive (`usage`, exit 2 otherwise), and the weights are
  normalized to sum to `1.0`. Conflicts with `--greedy-data`.
- **EMA & precision.** By default, each input uses its `ema.*` tensors when present and falls back to its model
  namespace otherwise (so checkpoints with EMA and plain weights files can be averaged together); pass `--no-ema` to
  average live model tensors instead. All floating-point tensors (`F32`, `F16`, `BF16`, `F64`) are accumulated in `f64`
  and written as `F32`; integer buffers (such as `num_batches_tracked`) take the element-wise maximum.
- **Opt-in SWA BatchNorm recalibration (`--recalibrate-data DIR`).** Linearly averaging `running_mean` and
  `running_var` leaves BatchNorm statistics biased for the averaged weights. Passing `--recalibrate-data DIR` (a YOLO,
  COCO, or Pascal VOC folder, `data.yaml`, COCO `.json`, or VOC `.xml`) opens the `train` split, soups the inputs
  unfused in memory, recomputes exact cumulative `running_mean` and `running_var` over clean (non-mosaic, letterboxed)
  batches on `--device` (`auto`, `cpu`, or `gpu:<n>`, default `auto`) leaving all conv weights and BN `γ`/`β`
  untouched, and runs optional `--fuse-bn` **after** recalibration (supporting both `folo-*` and `folo2-*`).
  `--recalibrate-batches N` (`>= 1`, default `64`) and `--seed U64` (default `0`) require `--recalibrate-data`; shared
  data/runtime flags (`--format auto|yolo|coco|voc`, default `auto`; `--batch N`, `>= 1`, default `16`; `--imgsz PX`,
  `64..=8192` multiple of 32 with `--recalibrate-data` or `32..=8192` multiple of 32 with `--greedy-data` alone,
  default: model `imgsz`; `--device`; `--workers N`, default `min(cores, 16)`) require `--recalibrate-data` or
  `--greedy-data`. Already-fused inputs, LUT-packed / int8-quantized files, non-detector tasks, empty `train` splits,
  and non-finite post-recalibration statistics fail closed before writing `--output` (and without overwriting an input
  in place).
- **Opt-in Greedy Validation-Guided Model Soup (`--greedy-data DIR`).** Implements Wortsman et al. (ICML 2022) to
  guarantee non-degradation on a held-out validation split:
  1. Scores every candidate checkpoint individually on `--greedy-data`'s `val` split (honoring EMA / `--no-ema`, plus
     optional `--recalibrate-data` in `F32` with the same deterministic `--seed` for apples-to-apples comparison) and
     sorts candidates descending by `mAP50-95` (breaking ties by original input index).
  2. Starts from the single highest-scoring candidate and greedily adds each subsequent candidate to an equal-weight
     average if and only if the trial soup (recalibrated when `--recalibrate-data` is set) strictly improves validation
     `mAP50-95` by more than `--greedy-min-delta` (`0..=1`, default `0.0`: `trial_ap > best_ap + min_delta`). If no
     addition improves `mAP50-95`, the single winning checkpoint is still written cleanly with optional recalibration,
     `--fuse-bn`, and provenance.
  3. Companion flags `--greedy-min-delta F64` (`0..=1`, default `0.0`) and `--half` (evaluate candidates and trials in
     `f16` on GPU with graceful `f32` fallback on CPU; BN recalibration and saved weights always stay `f32`) require
     `--greedy-data`. `--greedy-data` conflicts with `--weights`, accepts either all-unfused or all-fused detection
     checkpoints when `--recalibrate-data` is omitted, and validates compatibility upfront before scanning datasets or
     initializing the GPU.
- **Fixed top-K averaging.** With `--greedy-data DIR --top-k K`, score and rank the same candidates, then
  average exactly the first K with equal weights. K ranges from 1 through the number of inputs and requires
  at least K finite scores. K = 1 exports the highest-ranked candidate. For K > 1 the command evaluates the
  average once and keeps it even if it scores below the best single model. This option conflicts with
  `--greedy-min-delta`. The `greedy` report and provenance include `top_k` in place of `min_delta`, with
  an empty `trials` list.
- **Fusion & provenance.** Unfused inputs produce unfused `weights` files by default (ready for `folo val`,
  `folo predict`, `folo train --weights`, or LUT packing); pass `--fuse-bn` to fold Conv+BN pairs on export (`folo.fused
  = "true"`). Unfused `folo2-*` inputs take `--fuse-bn` only with `--recalibrate-data` or `--greedy-data`; without them,
  average first and fuse the result with `folo export`. Provenance (input file names, normalized weights, sources,
  flags, `bn_recalibrate` summary when recalibrated, and `greedy` candidate/trial/selection summary when
  `--greedy-data` is used) is recorded in `folo.soup`.
- **`--json`.** Emits one record: `{"event":"done","path","inputs","weights","sources","arch","task","tensors",
  "float_tensors","non_float_tensors","use_ema","fused","bytes","seconds"}`, plus `"recalibrated_layers"`,
  `"recalibrated_batches"`, `"recalibrated_images"`, and `"device"` when `--recalibrate-data` is used, and `"greedy"`
  (plus `"device"`, with `"inputs"` / `"weights"` / `"sources"` reflecting the selected subset) when `--greedy-data` is
  used.

```sh
folo weights soup runs/a/weights/best.folo runs/b/weights/best.folo -o soup.folo
folo weights soup ep41.folo ep42.folo ep43.folo --greedy-data ./coco_dev --top-k 2 -o soup-top2.folo
folo weights soup ckpt1.folo ckpt2.folo ckpt3.folo --weights 0.5,0.3,0.2 --fuse-bn -o soup-fused.folo --json
folo weights soup runs/a/weights/best.folo runs/b/weights/best.folo --recalibrate-data ./coco --recalibrate-batches 64 --fuse-bn -o soup-swa.folo --json
folo weights soup ep41.folo ep42.folo ep43.folo ep44.folo ep45.folo --greedy-data ./coco_dev --recalibrate-data ./coco_dev --half --fuse-bn -o soup-greedy.folo --json
```

### Structured model condensation

`folo weights condense MODEL -o OUTPUT.folo [--sparse-k N] [--sparse-layers N] [--fdr-loops N] [--drop-o2o] [--fuse-bn] [--dtype f32|f16] [--overwrite]`

Structurally slims a trained `.folo` detector (or training checkpoint, preferring `ema.*` weights when present) into a faster, lighter `FileKind::Weights` file with zero teacher pipelines:

- **Composable operations** (at least one flag is required; all combinations are validated upfront):
  - `--sparse-layers N` (`0..=current`, FOLO v2 only): prunes outer `SparseQueryRefiner` decoder layers `layer{N}..layer{L-1}` while keeping `layer0..layer{N-1}`, multi-scale projections, `out_norm`, and zero-init residual heads.
  - `--sparse-k N` (`0` or `16..=current`, FOLO v2 only): sets runtime top-K candidate proposals without changing weights, or `0` to strip `SparseQueryRefiner` completely.
  - `--fdr-loops N` (`0..=current`, FOLO v2 only): trims `LoopedFdrHead` refinement steps to `N` (preserving shared weights and `step0..step{N-1}`), or `0` to strip `LoopedFdrHead` along with its `fdr_cls_ctx` / `fdr_edge_sample` metadata.
  - `--drop-o2o`: drops the auxiliary `o2o` (`PeakSuppress` / dual-head) branch and switches `folo.config.head` to `o2m`.
  - `--fuse-bn`: folds `Conv+BN` (and FOLO v2 `WsQARepConv3x3`) training branches into compact fused inference weights (rejected on already-fused inputs).
  - `--dtype f32|f16`: converts floating-point weights to `f16` (~50% smaller storage) or keeps `f32` (leave unfused in `f32` for immediate recovery fine-tuning via `folo train --weights condensed.folo`).
- **Metadata hygiene & atomic safety.** Always drops training/checkpoint state (`folo.ema`, `folo.optim`, `ema.*`, `optim.*`, `folo.quant`) and strips stale embedded calibration tables (`folo.rank_table`, `folo.edge_table`) whenever structural condensation changes model outputs, recording provenance in `folo.condense`. Refuses to overwrite existing outputs unless `--overwrite` is passed, and always protects the input weights file (including canonical path aliases).
- **`--json`.** Emits one record: `{"event":"done","input","output","arch","before_params","after_params","before_bytes","after_bytes","fused","dtype","operations","stripped_tables","seconds"}`.

```sh
# Slim a FOLO v2 model trained with --recipe frontier --head o2o for short recovery fine-tuning (unfused f32)
folo weights condense runs/v2/weights/best.folo -o condensed-ft.folo --sparse-layers 1 --fdr-loops 1 --drop-o2o --dtype f32
folo train --data ./dataset --weights condensed-ft.folo --epochs 10

# Produce a compact fused f16 deployment model
folo weights condense runs/v2/weights/best.folo -o deploy-f16.folo --sparse-k 0 --fdr-loops 0 --drop-o2o --fuse-bn --dtype f16 --json
```

## Cloud

To train one detector on multiple paid Colab runtimes, use
`folo train --data ./data --model folo-n --cloud cc_example --offer L4 --swarm-size 2 --batch 16 --max-hours 2`.
Use an offer ID from `folo cloud offers cc_example`. The count defaults to 1 and must be between 1 and 8.
Each GPU gets its own batch of 16 and consumes compute units. The limit covers setup and training across the group.
Use `--hybrid` instead of `--swarm-size 2` to train on local GPU 0 and one paid Colab GPU. Run it on
the controller without `--server`. The local GPU saves checkpoints. On a slow link model averaging can take
longer than training. The JSON `started` event includes `swarm_size` and `hybrid`. See [Colab GPU swarms](CLOUD.md#train-one-detector-on-a-colab-gpu-swarm)
for account requirements, deployment, checkpoints and timing.


`folo cloud` looks after the cloud compute of a data dir (docs/CLOUD.md): the connections in
`cloud/connections.json` and the instance ledger in `cloud/instances/`. It works on the files through
`folo_server::cloud`, so it needs no server, and a running `folo serve` on the same data dir sees its changes at
once (both take the data dir's cloud lock around every change). Every command takes `--data-dir` (as `folo serve`:
`$FOLO_DATA_DIR`, else `$FOLO_HOME` or `~/.folo`) and `--json`, which prints one NDJSON record per item — the API's
objects (docs/API.md, *Cloud compute*), so an empty `connections`, `offers` or `instances` list writes zero stdout lines
and exits `0` (while the human message goes to stderr). Without `--json` each prints a small aligned table. Errors are the API's codes with
their exit codes (`connection_not_found` and `instance_not_found` exit 3, `cloud_auth_failed`, `cloud_unavailable`
and `connection_in_use` exit 1, `invalid_body` exit 2).

| command | what it does |
|---|---|
| `cloud providers` | The providers and the fields a connection to each takes (`[key]` optional, `key (secret)` a credential). |
| `cloud connect PROVIDER [--name NAME] [--set KEY=VALUE]... [--secret KEY=env:VAR \| KEY=file:PATH \| KEY=-]...` | Checks the values with the provider, then stores the connection (`POST /api/cloud/connections`). Values that are not secret go in `--set`; secrets come from an environment variable (`--secret api_key=env:RUNPOD_API_KEY`), a local file (`--secret credentials_key=file:"$HOME/.config/gcloud/application_default_credentials.json"`, ideal for multi-line Google ADC or Service Account JSON; up to 1 MiB), or one line of stdin (`--secret token=-`, once per command), never from the command line itself, which other processes and the shell history can read: a literal, or a secret field in `--set`, is a `usage` error (exit 2) that says so. The record shows each secret as `••••` and its last 4 characters (just `••••` below 8 characters); a `note` (an unencrypted `http://` URL, static OAuth token warning, or missing worker release) is printed too. |
| `cloud connections` | Every connection with what its last check found. |
| `cloud check ID` | Checks a connection's stored credentials again; a failed check is the record's `status: error` (exit 0). |
| `cloud disconnect ID` | Forgets a connection (`{"event":"disconnected","id"}`); `connection_in_use` while it has live instances or active runs. |
| `cloud offers CONNECTION [--refresh]` | What the connection can run on now, cheapest first. Each CLI call queries the provider live (the one-minute offers cache lives in memory in a `folo serve` or `folo mcp` process, so `--refresh` is a no-op here). |
| `cloud instances` | The instances FOLO launched: alive first, then those that ended in the last 7 days, newest first, each with its cost so far. |
| `cloud terminate ID` | Terminates an instance now, through the same path as `DELETE /api/cloud/instances/{id}`: `terminated` when the provider confirms, else `terminating` with the error (a server's reaper retries it). An instance that is gone answers its record. A run still using it fails with `cloud_instance_lost`. |

```sh
RUNPOD_API_KEY=rpa_... folo cloud connect runpod --secret api_key=env:RUNPOD_API_KEY
folo cloud connect colab --secret credentials_key=file:"$HOME/.config/gcloud/application_default_credentials.json"
folo cloud connect gcp --set project=my-folo-project --set zone=us-central1-a \
  --secret credentials_key=file:"$HOME/.config/gcloud/application_default_credentials.json"
folo cloud connect remote --set url=https://gpu-box.example.com:7878 --secret token=- < token.txt
folo cloud offers cc_4d2a --json
folo cloud instances
```

## Labeling

`folo label` labels a folder of images with a coding agent's model (Claude Code, Codex or Antigravity,
docs/LABELING.md), lets
a person or a script check and correct the boxes, and exports the result as a YOLO dataset. It is the command-line
form of the MCP labeling tools (docs/MCP.md, *Labeling*) and runs the same code, so `--json` prints the same
records as those tools' `structuredContent`. Every command takes `--data-dir` (as `folo serve`: `$FOLO_DATA_DIR`,
else `$FOLO_HOME` or `~/.folo`), `--server URL` (env `FOLO_SERVER`, empty is a usage error; a `folo serve`, e.g. on
another machine; `--token` or `FOLO_TOKEN` for one started with `--token`; `--tls-ca PATH` or `FOLO_TLS_CA` for a
self-signed or private-CA `https://` server, both with `--server` and when auto-proxying through `--data-dir`) and `--json`.

Where the jobs live: when a `folo serve` owns the data dir (FOLO Desktop starts one), the command goes through it,
so Studio shows the job and its run at once. Otherwise the command opens the data dir's labeling jobs itself (only
those; `export` also opens its dataset registry) and holds its lock while it runs, as `folo mcp` does. A run
belongs to the process that started it, so `start` without a server **waits** for the run to end (Ctrl+C stops it,
also while it starts; labeled images stay), while through a server it returns at once unless `--wait` is given.
Paths are read in place, on the server's machine: an absolute path (of any OS, the server's may be another) is
passed as given, a relative one is made absolute against the current folder (on Windows `\photos` is on the
current drive).

Boxes are `[class, x1, y1, x2, y2]` with the corners in **pixels of a view of the image**: the image scaled so its
long side is 1024 (`view --size`; never upscaled), the size `view` writes and states (a 1920×1080 photo's view is
1024×576). On the command line a box is `CLASS,X1,Y1,X2,Y2`, where `CLASS` is a class index or name. Each image's
boxes have a revision (`view` prints it); `set` needs it (`--expect`), and `set` and `review --expect` are refused with
`label_boxes_changed` (exit 1) when the boxes changed since, e.g. a run labeled the image again.

| command | what it does |
|---|---|
| `label agents` | The agent CLIs (`claude`, `codex`, `agy`): installed or not, version, suggested models, default model and effort, and how to install a missing one. |
| `label jobs` | The jobs, newest first: `{"jobs":[{id, name, status, classes, counts, dataset_id}]}`. |
| `label create NAME --classes A,B [--instructions TEXT] [--path P]...` | Makes a job and adds the images of each `--path` (folders searched recursively, or image files): `{job_id, images, added, skipped, skipped_first?}`. |
| `label add JOB PATH...` | Adds images to a job (same record). |
| `label start JOB --agent claude\|codex\|antigravity [--model M] [--effort low\|medium\|high] [--fast] [--images ID,...\|--all] [--note TEXT] [--batch N] [--parallel N] [--wait]` | Starts an agent run on the unlabeled images (pending and failed), on `--images` (e.g. again with a `--note` about what was wrong), or on `--all`; `--fast` asks for Codex's Fast tier (more of the plan's usage), only with a model that offers it; a server that does not list it for that model (one from before the Fast tier, which would ignore it) is refused before the start (`usage`). Waiting, it prints `{"event":"started","job_id","total","model"}`, a `{"event":"progress","done","failed","total"}` record when the counts change, and `{"event":"finished", ...}` with the `status` record of the run as it was seen to end (the review count and the log are read after it: each is left out when its read fails, e.g. the job was deleted, and both when the job's run is another one after those reads); a run that ends `failed` exits 1 with `label_run_failed` (the agent CLI's message and hint). The run is followed by its id (`run.id`), and the finished record and the exit code come from the same read. When the job's run is another one by then (the run ended and someone started the next), it prints `{"event":"superseded","job_id"}` and exits 0. Not waiting: `{job_id, total, model}`. |
| `label stop JOB` | Stops the job's run: `{job_id, status}`. |
| `label status JOB [--log 5]` | Counts (labeled, failed, reviewed), the last run with its outcome, the tokens of every run (`calls`, `input_tokens`, ...) and the last log lines. |
| `label images JOB [--status pending\|labeling\|labeled\|failed] [--reviewed true\|false] [--boxes] [--offset 0] [--limit 50]` | A page of the images (`{items, next_offset, total}`; `next_offset` is `null` on the last page): id, file, status, box count, `source` (`agent` / `manual`), reviewed, and with `--boxes` the view `size`, the `revision` and the boxes. `--status labeled --reviewed false` is what is left to review. |
| `label view JOB [IMAGE] [-o FILE] [--size 1024] [--from 1]` | Writes the view of the image (default: the next to review) as a JPEG with its boxes outlined and numbered and pixel ticks on the edges (default file `<job>-<image>.jpg`; never over one of the job's images, however its path is spelled: that is `usage`, and through a `folo serve` too old to say whether a file is one of them, an existing file is not replaced either; the server compares paths as it sees them, so when it reaches the photos under other paths than yours (a container, another machine) it cannot recognise them: do not point `-o` at a job photo there), and prints its size, its revision and its boxes (300 at most, from number `--from`); the record adds `path`. |
| `label set JOB IMAGE (--box B... \| --clear \| [--relabel N=CLASS]... [--remove N]... [--add B]...) --expect REV [--size WxH]` | Changes the boxes: all of them (`--box`, repeated; `--clear` for none; a box given as `view` lists it keeps its exact pixels), or by the numbers `view` shows (untouched boxes keep their exact pixels); `--expect` is the revision `view` printed. `--size` is the view the coordinates are in, as `view` printed it, required with `--box` and `--add`. When boxes that differ look the same in the `--size` view, `--box` must list that look once for each of them or not at all; fewer is a `usage` error (which ones to keep is unknown): remove them by number (`--remove`), or give the boxes of a larger view. Saved as a hand edit and marked reviewed, like Studio's Save: the record is the image as `view` shows it, with its new `revision`. |
| `label review JOB IMAGE... [--undo] [--expect IMAGE=REV]...` | Marks labeled images reviewed (their boxes are right), like Studio's "Looks right", each with `--expect` only if its boxes are still that revision: `{updated, failed?, failed_total?, to_review}`. When nothing was marked and something failed, it exits with the first failure's code. |
| `label export JOB [--name N] [--val-fraction 0.2] [--seed 0]` | Writes the labeled images as a YOLO dataset under the data dir and registers it: `{dataset_id, name, path, train, val}`; `folo train --data PATH` trains on it. |

Errors are the API's codes with their exit codes: `label_job_not_found` and `image_not_found` exit 3, an agent
that is not installed `not_supported` exit 4, a run already active `label_job_active` exit 1, boxes changed since
their revision `label_boxes_changed` exit 1, bad boxes, flags or requests `usage` exit 2 (the API's `invalid_body`
and the tools' `invalid_arguments` are `usage` here), and `data_dir_in_use` (exit 1) when another process owns the data dir without
serving it.

```sh
folo label create street --classes car,person,bicycle --path ~/photos/street
folo label start lb_3f9a --agent claude --images 1,2,3,4,5      # a sample first
folo label view lb_3f9a -o next.jpg                              # the next image to review, its revision
folo label set lb_3f9a 4 --expect 2-1c9e04aa --size 1024x576 --relabel 2=person --add car,120,80,340,400
folo label review lb_3f9a 1 2 3 5
folo label start lb_3f9a --agent claude                          # the rest
folo label export lb_3f9a --json
```

## Vision benchmarks

`folo bench` makes vision benchmarks ([BENCH.md](BENCH.md)), runs contestants on them and reads their scores without
Studio. It shares its operations with the MCP benchmark tools (`folo_mcp::bench`), not its records: the table below
gives what `--json` prints, docs/MCP.md (Benchmarks) what the tools return. Every command takes `--data-dir` (as
`folo serve`: `$FOLO_DATA_DIR`, else `$FOLO_HOME` or `~/.folo`), `--server URL` (env `FOLO_SERVER`, empty is a usage
error; a `folo serve`; `--token` or `FOLO_TOKEN` for one started with `--token`; `--tls-ca PATH` or `FOLO_TLS_CA` for a
self-signed or private-CA `https://` server, both with `--server` and when auto-proxying through `--data-dir`) and `--json`.

Where the benchmarks live: when a `folo serve` owns the data dir (FOLO Desktop starts one), the command goes through
it, so Studio shows the benchmark and its entries at once. Otherwise the command opens the data dir's store itself
and holds its lock while it runs, as `folo mcp` does. A model's entry runs in the process that started it, so
`run --model` without a server **waits** for the entry to end (Ctrl+C stops it; nothing of it is scored), while
through a server it returns at once unless `--wait` is given, and `status --wait` follows it later by its id (the
entry is the server's: it goes on when the command exits). A wait reads the entry every 100 ms in process and every
500 ms through a server.

| command | what it does |
|---|---|
| `bench catalog` | The conditions a plan can name (`id`, `group`, `description`), the highest severity, the default plan and the axes of the score with their weights. |
| `bench list` | The benchmarks, newest first: `{"benchmarks":[{id, name, source_name, images, num_classes, conditions, entries, best, active}]}`. |
| `bench create NAME (--dataset ID \| --data PATH \| --label-job ID \| --generated [--images 64] [--classes A,B,C] [--imgsz 640] [--vary-aspect]) [--split val] [--description T] [--max-images 500] [--seed 0] [--plan JSON\|FILE]` | Makes a benchmark: frozen copies of a dataset split's images and truth (`--data` registers the folder first, or finds the dataset it already is; a relative path is made absolute against the current folder), of a labeling job's labeled images, or of deterministic generated synthetic scenes (`--generated`, alias `--synthetic`; renders procedural shapes via `folo-data` with no dataset download; `--images` defaults to `64` and accepts `1..=5000`, `--classes` defaults to `circle,square,triangle`, `--imgsz` accepts `32..=4096` defaulting to `640`, and `--vary-aspect` mixes aspect ratios; `--split` is refused with `--generated`). `--plan` is a plan as JSON (`{"conditions":[{"condition":"haze","severities":[1,3],"weight":1}]}`) or a file of it, checked as the API checks it (an unknown condition, a severity outside 1 to 5, ... are `usage`); default: the catalog's default plan. The record is the benchmark as `show` prints it. |
| `bench show BENCH` | The benchmark (`id`, `name`, `description`, `source`, `source_name`, `classes`, `images`, `boxes`, `plan`, `seed`, `fingerprint`, `active`) and its `leaderboard`: one row per entry (`id`, `name`, `kind`, `status`, `score`, `partial`, `map50_95`, `ci95`, `stale`: graded on another fingerprint), ranked as `GET …/entries` ranks them. |
| `bench delete BENCH` | Deletes the benchmark with its entries (`bench_active`, exit 1, while one runs). |
| `bench run BENCH --model M [--name N] [--max-images N] [--no-conditions] [--wait] [--device D]` | Adds a model's entry. `M` is a model of the data dir by id or by name (a run's weights, a `.folo` file in `models/`, published weights pulled with `folo weights pull`, named as published); an unknown one is `model_not_found` (exit 3) listing the models there are. Waiting, it prints `{"event":"started", ...}` (the entry's state), a `{"event":"progress","done","total","condition","severity"}` record when it moves, and `{"event":"finished", ...}` with the state of the read that showed it over, its score included; an entry that ends `failed` exits 1 with `bench_entry_failed` (the entry's error and hint). Not waiting: the state. `--device` (default `$FOLO_DEVICE`, else `auto`) is for an entry run in this process: through a server it is `usage`, as the server runs entries on its own `--device`. |
| `bench run BENCH --predictions FILE --name N [--unscored]` | Adds an entry of predictions made elsewhere, read from `FILE` in this process: JSON Lines of the records [`bench_external.py`](https://github.com/himent12/folo-examples/blob/main/bench_external.py) sends (`{"image", "condition"?, "severity"?, "boxes": [{"class", "score", "x1", "y1", "x2", "y2"}]}`, `class` the index of a benchmark class (a number), in pixels of the image as the server serves it; [BENCH.md](BENCH.md#who-can-run) has the rules: every unchanged image answered, a condition answered for every image at every planned severity or left out), one record per line of at most 1 MiB and 1,000 boxes (not arrays or `{"predictions": [...]}` documents, which are refused without being read whole). The file is read as it is sent, in parts of at most 20,000 records, 200,000 boxes and 32 MiB of record JSON (the separators and the request's wrapper come on top), to an open entry that is then finished and scored; the record is its state with the score, and an entry the server failed to score is `bench_entry_failed` (exit 1). A file that does not parse, or a record the server refuses in any part, is `usage` naming the 1-based file line. Ctrl+C (`interrupted`, exit 1) is checked before each record is read and before each request; while a read from a pipe blocks, it waits for that read. After a failed part, or a finish the server refuses with a 4xx other than `409`, the command reads the entry and, if the server reports it still open, tries to stop and remove it (once closed or removed, any stale open-entry retry hint is replaced with guidance to fix the predictions file and run again). After a finish with no answer, a 5xx or a `409` it stops and removes nothing (the entry may be being scored): it reads the entry once, and a scored entry is the result. In every other case the error is reported and an entry may be left on the server: `folo bench status` shows it, `folo bench stop` ends it, and an open one that gets no further part expires (after 30 minutes by default). `--unscored`: the model gives no confidences. |
| `bench status BENCH ENTRY [--wait]` | The entry's state: `benchmark_id`, `entry_id`, `name`, `status`, `done` / `total` images over all passes, the pass running (`condition`, `severity`), `images`, `conditions`, `missing_classes`, `error`, `hint`, and once `done` its `result`: `score` (0 to 100), `partial`, the five `axes` (`axis`, `value` 0 to 1 or `null` when not measured, `weight`), `accuracy` (`map50_95` with its `ci95`, `map50`, `map75`, `precision`, `recall`, `best_conf`), `conditions` (per condition of the plan it ran: `condition`, `weight`, `retention`, `points` as `[severity, map50_95, retention]`), `ece`, `mean_iou`, `self_labeling` (`threshold`, `precision`, `recall`, `readiness`) and `ms_per_image` (a model's); [BENCH.md](BENCH.md#definitions) defines each. `--wait` follows the entry as `run --wait` does. The reliability bins, label curve, IoU histogram and per-image detections are the HTTP API's (`…/entries/{id}/result`, `…/images`). |
| `bench stop BENCH ENTRY` | Stops a queued or running entry and prints its state (`stopping`, then `stopped`); one that has ended is `bench_entry_not_active` (exit 1). |
| `bench compare BENCH BASELINE CANDIDATE [--format table\|markdown\|csv] [--out PATH] [--fail-on-regression [--min-delta POINTS]]` | Head-to-head comparison of two finished, scored entries (`candidate - baseline`) in local store or `--server` mode: overall score delta, clean-image accuracy deltas with 95% CI overlap, all five score axis deltas, ECE and mean IoU deltas, self-labeling recall delta, speed delta and speedup, per-condition robustness deltas across shared and unmatched conditions, and comparability warnings (stale fingerprints, partial scores, image-count or device mismatches). `--format` picks `table` (default), `markdown` (alias `md`), or `csv`; `--out` (alias `--output`) writes the formatted report atomically to a new file (never overwrites; existing file fails upfront with `output_exists`, exit 1); `--fail-on-regression` exits 1 with `bench_entry_failed` when `score_delta < --min-delta` (default `0.0`, accepts negative values such as `-0.5`) after emitting the JSON record and writing `--out`. Unfinished or unscored entries fail with `bench_entry_not_done` (exit 1). |

Errors are the API's codes with their exit codes: `bench_not_found`, `bench_entry_not_found` and `model_not_found`
exit 3; `bench_active`, `bench_entry_not_active`, `bench_entry_not_done`, `bench_entry_failed` and `bench_class_mismatch` exit 1; bad flags, plans and predictions
are `usage`, exit 2 (the API's `invalid_body` and the tools' `invalid_arguments` are `usage` here);
`not_implemented` (exit 4) comes from a `folo serve --mock` or a server from before benchmarks; `data_dir_in_use`
(exit 1) when another process owns the data dir without serving it. Agent contestants, plans designed by an agent
and self-improvement loops spend an agent's tokens: they are left to Studio, FOLO Desktop and the HTTP API.

```sh
folo bench create pond --data ~/data/pond --description "a camera in a murky pond" --max-images 300
folo bench run bn_3f9a0c1e5b7d --model folo-n                  # waits (no folo serve)
folo bench run bn_3f9a0c1e5b7d --predictions yolo.jsonl --name yolo26n
folo bench show bn_3f9a0c1e5b7d --json
```

`folo bench show` displays image coverage for entries that used a subset. In its JSON,
`images` at the top level counts all images in the benchmark. Each `leaderboard` row
has its own `images` count. An entry can cover every image and still be partial if
it skipped a condition or lacks a metric.

To [share the leaderboard as a chart](BENCH.md#export-a-leaderboard-chart), save that JSON.
From a FOLO source checkout with Node.js 22.12 or later, choose a new SVG filename.

```sh
folo bench show bn_3f9a0c1e5b7d --json > board.json
node tools/charts/export.mjs board.json board.svg
```

## World models

`folo world` drives FOLO's action-conditioned Rectified Flow world models ([WORLD.md](WORLD.md)) directly from the command line: synthetic episode dataset generation across all 10 built-in 2D/3D environments, custom video/frames/JSONL dataset import, `.fep` packing & splitting, dataset stats and validation, `WorldVae` spatial codec training/export/inspect, pixel & latent `FlowWorldModel` training (with rectangular `WxH`, recurrent memory/BPTT, multi-step ramped Self-Forcing, Shortcut self-consistency distillation, Diffusion Forcing context noise, ODE time schedules & CFG rescaling, RAM cache, and sequence augmentation; cloud GPU world runs are launched via Server API, Studio, Desktop, and MCP) and bit-exact resume, batched GPU evaluation, the 4-axis world benchmark suite (`folo-bench::world`), autoregressive rollouts with PNG filmstrips, weight export, and `.folo` header inspection.

| command | what it does |
|---|---|
| `world envs` | Lists all 10 built-in deterministic simulation environments (core 2D physics: `arena`, `breakout`, `drive`; 2D arcade: `pong`, `snake`, `shooter`, `pacman`; 3D games: `fps3d`, `flight3d`, `racer3d`) with description, default resolution (`64`), fps, default steps (`32`) and action space (`WorldEnvList` in `--json`). |
| `world synth --env ENV --out DIR [--episodes 32] [--steps 32] [--size 64] [--format packed\|frames] [--policy mixed\|expert\|random\|explore\|paired] [--val-fraction 0.2] [--seed 0] [--continuous]` | Generates a deterministic synthetic world episode dataset from any built-in environment (`folo world envs`) with `train` and `val` splits, staged atomically into a sibling temporary directory (or rolled back cleanly inside an existing empty directory) so failed writes leave no partial dataset. `--size` accepts square `N` or `WxH` (`32..=1024`). `--continuous` is supported by `arena`, `breakout`, `drive`, `pong`, `fps3d`, `flight3d`, and `racer3d` (rejected with `invalid_config` on discrete-only envs `snake`, `shooter`, `pacman`). `--format packed` writes `.fep` binary shards (`raw_rgb24`); `--format frames` writes loose `episodes/<split>/<id>/frames/*.png` + `steps.jsonl`. Existing non-empty outputs fail with `output_exists` (exit 1). [Paired exploration](WORLD.md#paired-exploration) varies continuous controls around a sustained command or repeats each discrete action twice. |
| `world import --src PATH --out DIR [--log PATH] [--mode auto\|frames\|video\|episodes] [--fps 15] [--size WxH] [--format packed\|frames] [--codec raw\|png\|jpeg] [--val-fraction 0.2] [--episode-len N] [--chunk-overlap N] [--seed 0]` | Imports custom recordings into a FOLO world dataset (`world.yaml` + `.fep` shards or loose `frames/`): single/multi-episode `frames/` + CSV/JSONL action logs (`import_frames_with_log`), MP4/MKV/WebM/AVI video + action log via `ffmpeg` with optional episode chunking (`import_video_with_log`), or Gymnasium/Atari/LeRobot episode exports (`import_episodes_jsonl`). Infers action space and horizontal-flip mappings (`infer_flip_action_map`) automatically when not overridden. Each recording or video becomes one episode, or several of a fixed length with `--episode-len`. None is split at `done`. An episode that goes on after `done`, so that a later step is not done, gives a warning (`steps_after_done` in `--json`): import separate games from their own folders or videos, because training mixes what comes before and after. If `done` only means a lost life, nothing has to change. |
| `world pack --data DIR --out DIR [--codec raw\|png\|jpeg] [--jpeg-quality 90]` | Packs a loose `frames/` world dataset (or re-packs `.fep` shards) into contiguous binary `.fep` shards (`pack_frames_to_fep`) for fast sequential training and cloud transfer. |
| `world split --data DIR --out DIR [--val-fraction 0.2] [--test-fraction 0.0] [--seed 0]` | Deterministically re-splits a world dataset at episode granularity into `train` / `val` / `test` without frame leakage across splits. |
| `world stats DATA` | Inspects a `packed` (`.fep`) or loose `frames` world dataset (`world.yaml` or folder), reporting storage layout, codec, resolution, fps, action space, per-split episode/frame/transition counts, action distribution (with discrete normalized entropy or continuous min/mean/std/max), rewards and done counts. |
| `world check DATA [--headers-only] [--skip-digests]` | Validates a world dataset (`world.yaml`, `.fep` headers and 64-bit FNV-1a digests, frame decoding, transition counts, action bounds, reward finiteness, duplicate IDs, cross-split leakage and degenerate actions). Warns about episodes that go on after `done` (`steps_after_done`, see `world import`): the text names the first three and the number of the others, `--json` has all. Exits 0 when there are no errors, or 1 (`dataset_issues`) when any error is found. |
| `world vae train\|export\|inspect ...` | Trains a native `WorldVae` spatial codec (`--downsample 4\|8`, `--latent-channels 8`, `--base-channels 32`, `--size WxH`, `--amp`, `--cache none\|ram`), calibrating `latent_scale = 1.0 / std(mu)` before saving weights and streaming per-epoch progress (`{"event":"epoch", ...}` in `--json` ending in `{"event":"done", ...}`), exports F16/F32 `.folo` (`folo.task = "world-vae"`), and inspects `WorldVaeMeta` headers. |
| `world train --data DIR [--val DIR \| --no-val] [--scale tiny\|folo-world-n\|folo-world-s\|folo-world-m] [--epochs 50] [--batch 16] [--grad-accum 1] [--size 64\|WxH] [--context 4] [--lr 0.0003] [--optimizer adamw\|musgd] [--device auto] [--amp] [--no-ema] [--reward] [--done] [--grad-checkpoint] [--memory-channels N] [--bptt-steps N] [--self-forcing F32] [--self-forcing-steps N] [--self-forcing-ramp-epochs N] [--shortcut-weight F32] [--shortcut-dt F32] [--shortcut-fraction F32] [--context-noise F32] [--context-noise-prob F32] [--terminal-oversample N] [--cache none\|ram] [--flip-augment] [--vae PATH] [--eval-every 5] [--eval-episodes 4] [--eval-horizon 8] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps 4] [--schedule uniform\|cosine\|shifted:S] [--cfg 1.0] [--cfg-rescale F32] [--resume RUN_DIR\|CKPT] [--seed 0] [--out DIR]` | Trains a pixel-space or VAE latent-space (`--vae`) `FlowWorldModel` via `folo_world::WorldTrainer`, supporting rectangular `--size WxH`, recurrent `SpatialMemoryCell` (`--memory-channels`) with truncated BPTT (`--bptt-steps`), multi-step ramped Self-Forcing (`--self-forcing`, `--self-forcing-steps`, `--self-forcing-ramp-epochs` / alias `--self-forcing-warmup-epochs`), Shortcut self-consistency distillation (`--shortcut-weight`, `--shortcut-dt`, `--shortcut-fraction`), Diffusion Forcing per-frame context noise (`--context-noise` / alias `--context-noise-std`) and `FlowObjective` scalar `tau` context noise probability (`--context-noise-prob`), ODE sampling `--schedule` (`uniform`, `cosine`, `shifted:<S>`), `--cfg`, and `--cfg-rescale` for validation rollouts, terminal oversampling (`--terminal-oversample`), RAM episode caching (`--cache ram`), and action-mapped horizontal flip augmentation (`--flip-augment`). Streams `step` and `epoch` events (`--json` emits NDJSON ending in `{"event":"done", ...}`). Ctrl+C or `folo stop DIR` stops cleanly; `--resume` with the run folder or its `weights/last.folo` preserves saved training settings unless overridden and restores model, EMA, optimizer, WSD schedule, RNG, VAE fingerprint, and AMP scaler state bit-exactly. |
| `world eval --model PATH [--vae PATH] [--forecast-noise MODE] [--color-feedback \| --motion-feedback] (--data DIR [--split val] \| --env ENV) [--horizon 8] [--episodes 4] [--eval-batch-size 4] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--schedule uniform\|cosine\|shifted:S] [--cfg 1.0] [--cfg-rescale 0.0] [--device auto] [--seed 42]` | Evaluates a `.folo` (`TaskKind::World`) pixel or latent (`--vae`) model via `WorldEvaluator` on a held-out dataset split or any built-in environment (`folo world envs`), with parallel batched rollouts (`--eval-batch-size`, `1` runs single-stream `RolloutEngine`), ODE time schedules (`--schedule`), and CFG variance rescaling (`--cfg-rescale`). Reports 1-step and per-horizon PSNR/SSIM/MSE/delta-L1, copy-last PSNR delta, counterfactual ACS accuracy/divergence, entity tracking (on built-in envs), reward/done calibration and wall-clock `step_ms` / `fps`. Choose `--color-feedback` for [local color matching](WORLD.md#local-rgb-feedback) or `--motion-feedback` for a [learned motion correction](notes/motion-feedback.md). Both feed corrected pixels into the next step, require RGB pixel models and conflict with `--vae`. `--forecast-noise` accepts `gaussian` (default), `zero` or [`antithetic`](notes/opposite-noise.md). The last averages two solves per forecast step. JSON reports `forecast_noise`, `color_feedback` and `motion_feedback`. |
| `world bench --model PATH [--envs arena,breakout,drive] [--horizon 16] [--episodes 4] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--cfg 1.0] [--device auto] [--seed 42]` | Runs the deterministic 4-axis `folo_bench::world` benchmark suite (horizon decay & motion fidelity, counterfactual ACS, entity tracking & permanence, optional reward/done calibration) over the core benchmark environments (`arena`, `breakout`, `drive`; use `world eval --env ENV` for arcade/3D envs), inferring compatible benchmark environments from the model's action space when `--envs` is omitted, and reporting all 4 axes, a 0–100 `composite_score`, `step_ms` / `fps` and deterministic `fingerprint`. |
| `world rollout --model PATH [--vae PATH] [--forecast-noise MODE] [--color-feedback \| --motion-feedback] (--env ENV [--policy mixed] \| --data DIR [--split val] [--episode 0]) [--actions SPEC] [--steps N] [--out PATH] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--schedule uniform\|cosine\|shifted:S] [--cfg 1.0] [--cfg-rescale 0.0] [--device auto] [--seed 0]` | Runs an autoregressive rollout seeded from any built-in environment (`folo world envs`) or dataset episode, with optional ODE `--schedule` (`uniform`, `cosine`, `shifted:<S>`) and `--cfg-rescale`. `--actions` accepts comma-separated discrete indices (`1,2,3`), action names (`up,right,down`), or a JSON action list (`[0,1,2]` or `[[0.5,0.2],[-0.5,0.2]]`); omitting `--actions` steps the scripted policy (`--env`) or logged episode actions (`--data`). Emits one `step` record per transition plus a final `done` record; `--out PATH` atomically writes a horizontal PNG filmstrip (ground-truth top row + predicted bottom row when ground truth is available). Choose `--color-feedback` for [local color matching](WORLD.md#local-rgb-feedback) or `--motion-feedback` for a [learned motion correction](notes/motion-feedback.md). Both feed corrected pixels into the next step, require RGB pixel models and conflict with `--vae`. `--forecast-noise` accepts `gaussian` (default), `zero` or [`antithetic`](notes/opposite-noise.md). The last averages two solves per forecast step. JSON reports `forecast_noise`, `color_feedback` and `motion_feedback`. |
| `world plan --model PATH [--vae PATH] [--env ENV \| --frames DIR] [--planner beam\|cem\|mppi\|exhaustive] [--horizon 6] [--branches B] [--beam-width K] [--iterations I] [--elites E] [--temperature 1.0] [--discount 0.99] [--terminal-penalty 0.0] [--action-repeat 1] [--no-warm-start] [--steps 16] [--episodes 1] [--compare-random] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--cfg 1.0] [--device auto] [--seed 0]` | Runs GPU/CPU Model Predictive Control planning via `folo_world::WorldPlanner` over pixel-space or VAE latent-space (`--vae`) `.folo` world models. Defaults `--planner` to `beam` on discrete action spaces and `cem` on continuous action spaces. Runs closed-loop MPC against any built-in environment (`folo world envs`, replanning from observed frames with zeroed recurrent memory per decision), or imagined MPC from `--frames DIR` or a deterministic synthetic initial frame (carrying recurrent memory forward through `RolloutEngine`). Each chosen macro-action executes for `--action-repeat` transitions within the `--steps` budget, matched by `--compare-random` (which reports both returns and `return_gain`). Emits per-episode `episode` records plus a final `done` summary (`planner`, `episodes`, `steps`, `mean_return`, `mean_planning_ms`, `decisions_per_sec`, `branch_factor`, `beam_width`, optional `random_mean_return` and `return_gain`) in `--json` mode and a compact summary table in text mode. |
| `world export --model PATH [--dtype f16\|f32] [--output PATH]` | Exports `.folo` world weights (EMA weights when exporting from a checkpoint) to unfused `f16` (`folo-f16`) or `f32` (`folo-f32`) `.folo` weights atomically without overwriting (`publish_new` / `publish_free`), reporting `path`, `bytes`, `format` and `dtype`. |
| `world inspect MODEL` | Inspects a `.folo` (`TaskKind::World`) file header without loading tensor payloads, reporting `kind`, `scale`, `image_size`, `context_len`, `memory_channels`, `latent_space`, `latent_channels`, `action_space`, `default_solver`, `default_denoise_steps`, `predict_reward_done`, `precision`, `has_ema`, `bytes` and `params` (use `world vae inspect MODEL` for `world-vae` files). Non-world `.folo` files fail with `invalid_weights` (exit 1). |

```sh
folo world envs
folo world synth --env arena --out ./arena-ds --episodes 32 --steps 32 --size 128x72
folo world check ./arena-ds
folo world train --data ./arena-ds --scale folo-world-n --size 128x72 --memory-channels 32 --bptt-steps 4 --cache ram --epochs 20 --out ./runs/arena-world
folo world eval --model ./runs/arena-world/weights/best.folo --env arena --horizon 8
folo world bench --model ./runs/arena-world/weights/best.folo --envs arena
folo world rollout --model ./runs/arena-world/weights/best.folo --env arena --actions up,right,down --out strip.png
folo world plan --model ./runs/arena-world/weights/best.folo --env arena --planner beam --horizon 6 --beam-width 4 --compare-random
folo world export --model ./runs/arena-world/weights/best.folo --dtype f16
folo world inspect ./runs/arena-world/weights/best-f16.folo
```

## Unified Vision-World models (`folo omni`)

`folo omni` drives FOLO's unified Vision + World architecture (`FoloOmniModel` & `LatentOmniModel` in `folo-omni`) from the command line: box-annotated synthetic world dataset generation, joint/vision-only/self-supervised pixel and latent (`--vae`) training with SOTA & SOTA v2 objectives (`--sota`, `--sota-v2`, `--adaptive-task-balance`), interleaved static-image co-training (`--aux-vision`), resume and transfer learning (with `< 25%` coverage warnings), DreamerV3/TD-MPC2/PPO/Expected-Q imagination Actor-Critic RL (`rl-train --sota` with `GeoSpatial + SimNorm + 65-bin Q-Critic`), single-frame and temporal predictive detection (`--temporal-confidence`, `--no-anticipate`, `--no-reward-done`), action-conditioned rollouts with anticipated boxes, Fast Object-Aware & Policy-Guided MPC planning (`--policy`, `--fast-future-prior`, `--fast-future-rl`), hardware GPU tensor cores (`--tensor-cores`), 6-axis unified benchmarking (`folo-bench::omni`), and F16/F32 weight export / inspection. Every subcommand honors `--json` and is described by `folo describe omni`.

| command | what it does |
|---|---|
| `omni synth --env ENV --out DIR [--episodes 32] [--steps 32] [--size 64] [--policy mixed\|expert\|random\|explore\|paired] [--val-fraction 0.2] [--seed 0] [--continuous]` | Generates a deterministic box-annotated synthetic world dataset (`WorldSynthConfig { include_boxes: true, .. }`) from any built-in environment (`arena`, `breakout`, `drive`, `pong`, `snake`, `shooter`, `pacman`, `fps3d`, `flight3d`, `racer3d`), staged atomically into `.fep` shards plus `<split>_boxes.json` sidecars. Reports dataset summary, class list, and per-split/per-class box counts (`--json`). Supports [paired exploration](WORLD.md#paired-exploration) for collecting trajectories without an expert. Existing non-empty folders fail with `output_exists` (exit 1). |
| `omni train --dataset DIR [--output DIR] [--scale tiny-test\|nano\|small\|medium] [--mode joint\|vision-only\|world-self-supervised] [--device auto\|cpu\|gpu] [--epochs N] [--steps N] [--batch 16] [--lr 0.0003] [--size WxH] [--context 4] [--memory-channels 0] [--dfl-margin 0] [--p2-head] [--rare-class-oversample 1] [--sota \| --sota-v2] [--adaptive-task-balance] [--subcell-weight W] [--stal-min-px PX] [--min-box-size PX] [--cls-loss bce\|vfl\|qfl] [--mal-gamma G] [--vfl-alpha A] [--vfl-gamma G] [--qfl-beta B] [--box-nwd-weight W] [--tal-nwd-weight W] [--iou-loss-weight W] [--motion-flow-weight W] [--laplacian-flow-weight W] [--flow-straightness-weight W] [--prior-grad-scale SCALE] [--small-entity-knockout-prob P] [--jepa-cosine-weight W] [--jepa-use-ema-target \| --no-jepa-use-ema-target] [--context-corrupt-prob P] [--freeze-encoder-epochs 0] [--encoder-lr-scale 1.0] [--dynamics-lr-scale 1.0] [--best-metric val-psnr\|val-det-loss\|val-map50\|joint-composite] [--aux-vision DIR [--aux-vision-every 4] [--aux-vision-weight 1.0]] [--vae PATH] [--no-ema] [--no-val] [--val-every 5] [--resume RUN_DIR\|CKPT \| --transfer-from PATH] [--seed 0] [--amp] [--tensor-cores]` | Trains `FoloOmniModel` (or latent-space `LatentOmniModel` when `--vae <WorldVae>` is supplied) via `OmniTrainer` in `joint` (box-annotated world dataset), `vision-only` (YOLO/COCO/VOC dataset), or `world-self-supervised` (unboxed world dataset) mode. `--p2-head` enables the opt-in stride-4 P2 neck & detection head (`[4, 8, 16, 32]` current-frame strides, keeping `FuturePyramid` at P3–P5; rejected on `--resume` if mismatched with the checkpoint, reported as `p2_head`). `--sota` enables `OmniObjectiveConfig::sota()`, while `--sota-v2` enables `OmniObjectiveConfig::sota_v2()` (extending `--sota` with 2-octave Laplacian pyramid flow loss, two-point Straight-Flow trajectory rectification, Vision → World soft prior gradient scaling, and small-entity knockout occlusion training) before applying explicit overrides; `--adaptive-task-balance` enables deterministic EMA running-scale balancing between flow and detection losses. `--dfl-margin PX` (`0..=4`, default `0`; emitted in `done` and `omni export --info`, refused if changed on `--resume`) adds symmetric DFL box-boundary expansion during detection training and matching shrinkage on decode for sub-stride objects; optional detection-loss overrides (`--stal-min-px`, `--min-box-size`, `--cls-loss bce\|vfl\|qfl`, `--mal-gamma`, `--vfl-alpha`, `--vfl-gamma`, `--qfl-beta`, `--box-nwd-weight`, `--tal-nwd-weight`, `--iou-loss-weight`) tune TAL/STAL assignment and BCE/MAL/VFL/QFL classification without altering defaults when omitted. `--subcell-weight W` adds location supervision for classes with only tiny boxes in the current image in joint or vision-only training (finite, nonnegative, default `0`, reported as `subcell_weight`). Supports encoder/neck freezing (`--freeze-encoder-epochs`), differential LR multipliers (`--encoder-lr-scale`, `--dynamics-lr-scale`), composite checkpoint selection (`--best-metric`), interleaved static-image YOLO/COCO/VOC co-training (`--aux-vision`, `--aux-vision-every`, `--aux-vision-weight`), deterministic minority-class window oversampling in `joint` mode (`--rare-class-oversample 1..=16`), first-class latent training and resuming (`--vae`), step-budgeted runs (`--steps N`; with `--resume`, up to N more steps, while `--epochs` is the length of the whole run), checkpoint resumption (`--resume` with the run folder or its `weights/last.folo`), partial weight transfer (`--transfer-from`, emitting `low_coverage_warning` when matched coverage is `< 25%` and skipping `box.*.{out,iou_out}` on `dfl_margin` mismatch), mixed precision (`--amp`), hardware GPU cooperative-matrix tensor cores (`--tensor-cores`), and cooperative Ctrl+C / `folo stop` shutdown. Streams `step`/`epoch` NDJSON records (including `val_map50`) ending in `{"event":"done", ..., "dfl_margin": ..., "p2_head": ..., "best_val_map50": ...}`. A resumed run that is past the end of its learning-rate schedule says so before its first step, with `--json` as `{"event":"log","level":"info","message":...}` ([details](OMNI.md#training-modes--omnitrainer)). |
| `omni rl-train --weights PATH [--vae PATH] --dataset DIR --output PATH [--resume PATH] [--objective SPEC]... [--sota \| --ranked] [--feature-mode legacy\|geospatial\|relations] [--q-critic \| --no-q-critic] [--simnorm-groups N] [--iterations 100] [--batch-size 16] [--horizon 8] [--gamma 0.99] [--lambda 0.95] [--actor-lr 0.0003] [--critic-lr 0.0003] [--offline-critic-weight 0.25] [--bc-weight 0.0] [--relation-weight 0.0] [--steps 1] [--solver euler\|midpoint\|heun\|unipc2] [--hidden-dim 256] [--critics 2] [--amp \| --no-amp] [--tensor-cores] [--seed 0] [--device auto]` | Trains or resumes a native DreamerV3/TD-MPC2/PPO/Expected-Q `OmniActorCritic` policy inside a frozen `FoloOmniModel` (or latent `LatentOmniModel` when `--vae` is passed; latent models require `--vae` and pixel models reject `--vae`) over repeatable imagination `--objective` specs (default `neural-reward`) and saves a unified `.folo` (`folo.task = "omni-rl"`, v1 or v2) policy file to `--output`. `--sota` activates `OmniActorCriticConfig::sota_for_model` (`GeoSpatial` coordinate-moment/dipole/quadrant/pairwise pooling, `SimNorm-8`, sharper 65-bin `SymlogTwoHot`, discrete `Q(s, a)` critics) + `OmniRlTrainConfig::sota()` (PPO-3, Exact Expected-Q, curiosity, prioritized replay, `FuturePyramid` imagination, and fast critic/actor LRs) before applying explicit overrides. [The `--ranked` preset](OMNI.md#ranking-actions-from-the-same-state) compares first actions from shared states with compact object relations, 48 branches, horizon 2 and gamma 0.95. Discrete policies use Q critics, imitation weight 0.1 and groups of three distinct actions (two for binary actions). Continuous policies use state-value critics, mirrored Gaussian pairs and no imitation by default. The batch size must be divisible by the group size. [`--relation-weight`](OMNI.md#learning-which-objects-matter-from-replay) adds an actor loss from motion and reward in replay. Continuous policies train the mean of each supported control and skip weak or one-sided signals. It requires `relations` features and at least two classes. For random replay, try `--ranked --relation-weight 3 --bc-weight 0`. The result includes `relation_weight` and `report.relation_prior_active`. Emits a structured `done` record containing the full `OmniRlTrainReport`, `ranked`, `feature_mode`, `use_q_critic`, `simnorm_groups`, `twohot_bins`, action space, and wall-clock elapsed time. |
| `omni rl-fit --weights PATH [--vae PATH] --dataset DIR --output PATH [--device auto] [--tensor-cores]` | [Fit a greedy actor](OMNI.md#fit-an-actor-from-recorded-motion-and-rewards) in one pass through recorded episodes using the frozen detector, actions and rewards. The world needs at least two object classes. Supply the matching `--vae` only for a latent world. Use varied actions and at least two episodes with logged rewards. The saved `omni-rl` file has a greedy actor and an untrained value critic. The `done` record includes `method`, `episodes`, `feature_mode`, `action_space`, `parameters`, `critic_trained`, `output` and `elapsed_s`. |
| `omni detect --model PATH [--vae PATH] (--image PATH \| --frames DIR \| --stdin-rgb24 WxH [--reset-tags] \| --dataset DIR [--split val] [--episode 0]) [--max-frames N] [--predictive-fusion on\|off] [--anticipate H] [--no-anticipate] [--no-reward-done] [--temporal-confidence] [--track] [--track-buffer N] [--overview-roi X1,Y1,X2,Y2] [--adaptive-crops 0] [--crop-size 480] [--crop-model PATH] [--crop-vae PATH] [--crop-classes CSV] [--crop-conf F] [--crop-track-crops N] [--actions SPEC] [--conf 0.25] [--iou 0.7] [--max-det 300] [--device auto] [--tensor-cores] [--seed 0]` | Runs stateless single-image detection (`detect_image`) on `--image`, or streaming temporal predictive detection (`TemporalDetectEngine`) on `--frames` / `--stdin-rgb24` / `--dataset` (or `--image` with `--anticipate > 0`, `--track`, or `--temporal-confidence`) over pixel-space `FoloOmniModel` or latent-space `LatentOmniModel` (pass `--vae PATH` for latent checkpoints; omitted for pixel models), toggling World → Vision `PredictiveFusionGate` fusion via `--predictive-fusion on\|off`, enabling strictly causal Bayesian temporal confidence accumulation and area-gated stationary-distractor suppression (`TemporalConfidenceFilter`, keeping candidates down to `0.05` reachable internally before final `--conf` filtering and emitting `"temporal_confidence": true` in `done`) via `--temporal-confidence`, attaching world-prior-guided multi-object tracking (`OmniTracker`, ByteTrack + previous-frame `FuturePyramid` motion priors) via `--track` (with `--track-buffer N` and clip-scoped `unique_tracks` across `--reset-tags`), anticipating `H` future steps via `--anticipate <H>`, skipping speculative null-action next-frame anticipation via `--no-anticipate` (conflicting with `--anticipate > 0`), or skipping reward/done & decoder upsampling during anticipation via `--no-reward-done` (`TemporalDetectEngine::with_emit_reward_done(false)`). Passing `--overview-roi X1,Y1,X2,Y2` crops the primary overview detector's input to that source-pixel rectangle and reprojects its detections, tracks, and forecasts back into full source coordinates while leaving `--adaptive-crops` free to search the full source frame. Passing `--adaptive-crops K` (`1..=16`, default `0` = off) enables [motion-guided adaptive high-resolution crops](OMNI.md#motion-guided-adaptive-high-resolution-crops-adaptivecroprunner) on full-resolution input frames (`--crop-size WxH\|N` in `16..=4096` defaulting to `480`, optional dedicated `--crop-model PATH` requiring complete unique class names on both models for exact name remapping, optional `--crop-vae PATH` for a latent `--crop-model` when pairing with a pixel overview or a distinct VAE, optional `--crop-classes CSV` primary allow-list by name or numeric ID applied before per-crop top-K, optional `--crop-conf F` defaulting to `--conf`, and `--crop-track-crops N` in `0..=K` defaulting to `min(1, K)` where `0` disables track-prior crops); companion crop flags require `--adaptive-crops >= 1` (`invalid_config`). When active, a source-frame scene-cut and resolution-change guard resets both the overview engine/tracker and adaptive proposer cleanly across shot boundaries, per-frame records add `adaptive_crops` (`[{"rect":[x,y,w,h],"origin":...,"salience":...}]`) and `crop_stats`, `done` adds `adaptive_crops_budget`, `total_crops`, and `mean_crops_per_frame`, and causal track-prior crops on frame `t` are seeded from frame `t - 1` (`--track` tracks, merged `--crop-classes` detections, or confirmed moving `TemporalConfidenceFilter::active_predictions()` when `--temporal-confidence` is combined with `--adaptive-crops`). Emits `frame`, optional `anticipate`, and final `done` NDJSON records. |
| `omni diagnose --model PATH [--vae PATH] --dataset DIR [--split val] [--conf 0.25] [--nms-conf 0.001] [--iou 0.7] [--max-det 300] [--center-radius 8.0] [--nwd-scale 12.8] [--iou-alpha F32] [--stal-min-px 0.0] [--min-box-size 16.0] [--nwd-weight 0.5] [--batch 8] [--max-images N] [--device auto] [--out PATH]` | Runs single-pass tiny-object evaluation (`TinyEvaluator`: per-class AP50, NWD-AP50, NWD-AP50:95, 1-to-1 center hits/recall/FP/error, unthresholded center recall, peak/near-GT score quantiles, and 4 scale buckets) and task-aligned assignment / pre-NMS diagnostics (`AssignDiagAccumulator`: `O2m` and optional `O2o` positive counts, conflict-stolen & starved GTs, STAL rescue counts, inside-anchor rates, `dfl_ceiling_iou`, positive plain-IoU / NWD / TAL-`u` / soft-target / `p_cls` / `p_iou` distributions, and global/GT-local pre-NMS scores) on a box-annotated world dataset or static YOLO/COCO/VOC dataset ([METRICS.md](METRICS.md#tiny-object-metrics-and-assignment-diagnostics)). Pass `--iou-alpha 0` to ablate `iou_head` fusion or `--stal-min-px 16` for counterfactual STAL assignment analysis. Emits `OmniDiagnoseReport` JSON (`--json`) and optionally writes it atomically to `--out PATH`. |
| `omni rollout --model PATH [--vae PATH] [--forecast-noise MODE] [--color-feedback \| --motion-feedback] [--refine-forecast-boxes] (--env ENV [--policy mixed] \| --image PATH \| --dataset DIR [--split val] [--episode 0]) [--actions SPEC] [--horizon N] [--out-dir DIR] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--cfg 1.0] [--conf 0.25] [--iou 0.7] [--device auto] [--tensor-cores] [--seed 0]` | Runs an action-conditioned unified rollout via `OmniRolloutEngine` (pixel `FoloOmniModel` or latent `LatentOmniModel` with `--vae PATH`) from an environment reset, single image, or dataset episode, emitting per-step `step` records with anticipated future detections (`ScoredBox`), predicted scalar rewards, done flags/probabilities, optional PSNR (when ground truth is available), and optional atomically saved PNG frames under `--out-dir` (`step_0001.png`, ...), followed by a `done` record with mean latency and FPS. Choose `--color-feedback` for [local color matching](WORLD.md#local-rgb-feedback) or `--motion-feedback` for a [learned motion correction](notes/motion-feedback.md). Both feed corrected pixels into the next step, require RGB pixel models and conflict with `--vae`. Optional `--refine-forecast-boxes` adjusts anticipated sizes, centers and scores from the second step using the [previous forecast](OMNI.md#forecast-box-refinement). The confidence cutoff applies before and after refinement. `--forecast-noise` accepts `gaussian` (default), `zero` or [`antithetic`](notes/opposite-noise.md). The last averages two solves per forecast step. JSON reports `forecast_noise`, `color_feedback`, `motion_feedback` and `refine_forecast_boxes`. |
| `omni plan --model PATH [--vae PATH] (--env ENV \| --image PATH) [--strategy exhaustive\|beam\|cem\|mppi] [--horizon 4] [--samples N] [--beam-width K] [--iterations I] [--elites E] [--objective SPEC]... [--policy PATH] [--policy-prior-fraction 0.25] [--policy-prior-weight 0.15] [--fast-future-prior] [--fast-future-rl] [--steps 1] [--discount 0.99] [--terminal-penalty 0.0] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--conf 0.25] [--iou 0.7] [--device auto] [--tensor-cores] [--seed 0]` | Runs Object-Aware (and optional TD-MPC2 Policy-Guided via `--policy`, supporting both v1 `LegacyPool`/`V`-critic and v2 `GeoSpatial`/`SimNorm`/`Q`-critic policies) MPC planning via `OmniPlanner` (pixel `FoloOmniModel` or latent `LatentOmniModel` with `--vae PATH`) over repeatable `--objective` specs: `neural-reward[:weight]`, `approach:<actor>:<target>[:weight]`, `avoid:<actor>:<target>[:weight\|<min_dist>:<penalty>]`, `align-axis:<actor>:<target>:<x\|y>[:weight]`, `keep-visible:<class>[:bonus]`, and `survive[:weight]`. Attaching `--policy <policy.folo>` seeds `--policy-prior-fraction` of `cem`/`mppi` trajectories from the Actor, adds `--policy-prior-weight * log_pi(a\|s)` to `beam` ranking, and enables ensemble critic terminal bootstrapping; `--fast-future-prior` (`BatchedPriorMode::FuturePyramidReuse`) and `--fast-future-rl` (`fast_future_rl_features`) skip encoder+neck re-encoding on steps `h >= 1`. Emits per-step `decision` records and a final `done` summary with `policy_guided`, `fast_future_prior`, `fast_future_rl`, `best_action`, return statistics, and planning rate (`plan_hz`). |
| `omni bench --model PATH [--vae PATH] [--env ENV] [--episodes 4] [--horizon 8] [--stress SPEC]... [--counterfactual-pairs N] [--mpc-episodes 0] [--eval-autonomous] [--eval-passive-stress] [--baseline none\|copy-last\|tracker] [--detector PATH] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--conf 0.001] [--iou 0.7] [--device auto] [--out PATH] [--seed 0]` | Evaluates a `.folo` omni checkpoint (pixel `FoloOmniModel` or latent `LatentOmniModel` with `--vae PATH`) across the deterministic 6-axis `folo-bench::omni` benchmark suite (clean detection, temporal stress recovery, anticipatory forecast, world fidelity + pixel/object ACS + reward/done, speed, and optional closed-loop MPC return). `--eval-autonomous` adds Axis 3b (unprivileged action-free autonomous causal forecasting and oracle-action mAP gap); `--eval-passive-stress` adds Axis 2b (action-free passive temporal stress detection recovery). `--stress` accepts repeatable/comma-separated `name[:severity]` (`occlusion`, `sustained_occlusion`, `noise`, `low_light`, `motion_blur` at severity `1..=5`, or `none`). Passing `--baseline tracker` (optionally pairing an external detector `.folo` checkpoint via `--detector PATH`) or `--baseline copy-last` runs a head-to-head `TrackerComparisonReport` on identical deterministic episodes comparing clean mAP, alternating & sustained occlusion mAP, linear vs nonlinear-event forecasts, Object ACS, and native tracking identity (IDF1, ID switches, post-occlusion re-ID). Emits `OmniEvalReport` (or `TrackerComparisonReport` when `--baseline` is set) JSON (`--json`) and optionally writes it atomically to `--out PATH`. |
| `omni readiness (--weights PATH \| --baseline oracle\|copy-last\|stateless\|tracker) [--env ENV] [--episodes 2] [--solver euler\|midpoint\|heun\|unipc2] [--denoise-steps K] [--conf 0.001] [--iou 0.7] [--device auto] [--out PATH] [--seed 0]` | Grades a saved `.folo` omni checkpoint (`--weights`) or built-in reference baseline (`--baseline`) across the deterministic synthetic 8-probe `folo-bench::omni::readiness` suite: clean detection, unseen lighting/palette shift, sustained multi-frame blackout prefix AP (`[1, 4, 8, 16]`), frames-only passive observation, frames-only neutral-action passive forecast, first-frame post-cut recovery, paired multi-resolution scaling (`[64x64, 128x128]`; `detect_ms` times fixed-size checkpoint inference after stretch resize), and head-to-head sustained-occlusion delta vs the simulator-truth-seeded Kalman detector+tracker baseline. Grades reflect configured synthetic probe thresholds (uncertainty calibration, multi-future diversity, and sample efficiency are evaluated by separate suites). Emits `OmniRealWorldScorecard` (`--json`) and atomically writes `--out PATH` without overwriting existing files (`output_exists`, exit 1). |
| `omni export --model PATH [--dtype f16\|f32] [--output PATH \| --info]` | Exports unfused `.folo` omni weights (EMA weights when present) in `f16` or `f32` atomically to `--output` (refusing to overwrite existing files with `output_exists`), or inspects `.folo` omni header metadata (`mode: "inspect"`, architecture, `dfl_margin`, `p2_head`, `OmniModelSummary`, precision, EMA presence, parameter count, and size) when `--info` is passed or `--output` is omitted. |

For `--mode vision-only`, `--size` accepts a single side or `WIDTHxHEIGHT`. Each side must be a
multiple of 32 in 32–2048 (with `--vae`, latent-perception training requires multiples of `32 * vae_downsample`,
e.g. 128 for a `d4` VAE; `pixel_perception = true` checkpoints with `% 32` resolutions such as `512x288`
or `640x384` are constructed programmatically via `OmniModelConfig::with_pixel_perception(true)` and
supported in `WorldSelfSupervised` latent training with `object_prior = false` and `obj_flow_weight = 0`,
plus auxiliary RGB vision co-training). For example, `folo omni train --dataset ./frames --mode vision-only --size 512x288`
uses a 16:9 canvas for both training and validation. The default is 64×64.

```sh
folo omni synth --env arena --out ./arena-omni --episodes 32 --steps 32 --size 64
folo omni train --dataset ./arena-omni --output ./runs/arena-omni --scale nano --mode joint --sota-v2 --adaptive-task-balance --best-metric joint-composite --tensor-cores --epochs 12 --val-every 1
folo omni rl-train --weights ./runs/arena-omni/weights/best.folo --dataset ./arena-omni --output ./runs/arena-omni/policy.folo --sota --tensor-cores --objective neural-reward:1.0 --objective approach:player:star:0.5 --iterations 200
folo omni detect --model ./runs/arena-omni/weights/best.folo --dataset ./arena-omni --predictive-fusion on --no-reward-done --tensor-cores
folo omni diagnose --model ./runs/arena-omni/weights/best.folo --dataset ./arena-omni --split val --center-radius 8.0 --out ./omni-diag.json
folo omni rollout --model ./runs/arena-omni/weights/best.folo --env arena --actions up,right,down --horizon 8 --tensor-cores --out-dir ./rollout-frames
folo omni plan --model ./runs/arena-omni/weights/best.folo --policy ./runs/arena-omni/policy.folo --env arena --strategy cem --horizon 6 --fast-future-prior --fast-future-rl --tensor-cores --objective approach:player:star:2.0 --objective avoid:player:obstacle:1.5
folo omni bench --model ./runs/arena-omni/weights/best.folo --env arena --episodes 4 --horizon 8 --out ./omni-report.json
folo omni readiness --baseline tracker --env arena --episodes 2 --out ./tracker-readiness.json
folo omni readiness --weights ./runs/arena-omni/weights/best.folo --env arena --episodes 2 --out ./omni-readiness.json
folo omni export --model ./runs/arena-omni/weights/best.folo --dtype f16 --output ./arena-omni-f16.folo
```

### Stream RGB24 frames into `omni detect`

Pipe a camera or decoder into a single detector process to keep the temporal prior between frames.
For example, this command samples six frames per second from a video.

```sh
ffmpeg -loglevel error -i clip.mp4 -vf fps=6,scale=640:360 -pix_fmt rgb24 -f rawvideo - |
  folo omni detect --model best.folo --stdin-rgb24 640x360 --json
```

Use the **input** width and height (each 1–8192). Each frame is exactly `width × height × 3` bytes,
in top-to-bottom rows of interleaved 8-bit R, G, B with no padding, header or delimiter. FOLO reuses
one input buffer, resizes for the model and reports boxes in the original pixel coordinates, as for
`--frames`. With `--json`, it flushes one `frame` line to stdout per complete frame before waiting
for the next. A client can write and flush one frame, then read one line while keeping stdin open.
JSON streams omit human progress lines for frames and forecasts. If a record cannot be written
or flushed, the producer exits with status 1 instead of continuing to read the camera.

For variable-length clips in one process, add `--reset-tags` and prefix **every** frame with one
binary byte. Send `0x00` to continue or `0x01` to start a new clip on that frame with the original
`--seed`. The first frame and each reset frame have `used_prior: false`. The zero-based `frame_index`
continues across clips. Omit this flag for unmodified raw video.

Close stdin between frames to finish, or pass `--max-frames N` to stop after N frames across all clips
without waiting for EOF. Any requested `--anticipate H` forecasts follow the last frame, then a single
`done` record reports `source: "stdin"`, `frames`, `total_detections` and timings. Empty input finishes
with zero frames and no forecasts. A partial frame (including a lone tag) or invalid tag ends the
stream with `image_decode_failed` (exit 1) in place of `done`. Earlier complete records remain valid.

## Reinforcement learning (`folo rl`)

`folo rl` drives FOLO's multi-environment RL and agent-generated procedural environment workflow
([API.md](API.md#reinforcement-learning--agent-generated-environments-apirl),
[OMNI.md](OMNI.md#agent-generated-rl-environments--universal-base-model-rl)) from the command line. Every command takes
`--data-dir` (env `FOLO_DATA_DIR`, default `$FOLO_HOME` or `~/.folo`), `--server URL` (env `FOLO_SERVER`, with optional
`--token` / `FOLO_TOKEN` and `--tls-ca` / `FOLO_TLS_CA`), and `--json` (printing the matching `/api/rl` JSON objects).
When a `folo serve` already owns the data dir, commands proxy through it so Studio and Desktop reflect generated
environments, live runs, and saved policies immediately; otherwise `folo rl` opens the data dir directly.

| command | what it does |
|---|---|
| `rl agents` | Lists the coding agent CLIs (`claude`, `codex`, `antigravity`) available for RL environment generation (`LabelAgentList`: installed status, version, models, default model and effort). |
| `rl base-models` | Lists every base model available to seed RL runs across `detect:<id>`, `world:<id>`, `omni:<id>`, and `omni-rl:<id>` (`RlBaseModelList`: kind, architecture, classes, resolution, action space, and `ready_for_direct_rl`). |
| `rl register PATH [--name NAME] [--vae PATH]` | Inspects a local `.folo` weights file (`detect`, `world`, `omni`, or `omni-rl`) and registers it as an RL base model (`POST /api/rl/base-models`), optionally pairing `--vae` for latent-space `omni` checkpoints. |
| `rl envs [--base ID] [--source builtin\|agent\|custom] [--difficulty easy\|medium\|hard\|adversarial]` | Lists persisted agent-generated and custom procedural RL environments alongside the 10 built-in simulation environments (`RlEnvList`), optionally filtered by `--base` model id, `--source`, or `--difficulty`. |
| `rl generate --agent claude\|codex\|antigravity --base ID_OR_PATH [--goal TEXT] [--count 4] [--spread curriculum\|uniform\|hard] [--model M] [--effort low\|medium\|high] [--fast]` | Invokes the chosen coding agent CLI (`POST /api/rl/envs/generate`) to synthesize `--count` (`1..=12`, default `4`) diverse, validated, smoke-tested `ProceduralEnvSpec` environments matched to `--base` (accepts a composite id such as `omni:...` / `detect:...` / `world:...` / `omni-rl:...` or a local `.folo` path, which is auto-registered), returning the created `RlEnv` list, curriculum rationale, and token/cost `usage`. |
| `rl train --base ID_OR_PATH [--envs ID,...] [--agent claude\|codex\|antigravity [--agent-model M] [--effort low\|medium\|high] [--fast] [--generate-envs 4] [--goal TEXT] [--spread curriculum\|uniform\|hard]] [--name NAME] [--preset fast\|balanced\|sota] [--iterations 20] [--episodes-per-env 4] [--dyna-rounds 2] [--horizon 6] [--batch-size 8] [--adapt-epochs 1] [--device auto] [--amp] [--ranked] [--seed 42] [--wait[=BOOL] \| --no-wait]` | Starts an RL training run (`POST /api/rl/runs`) across one or more action-space-compatible `--envs` (repeatable or comma-separated) from any `detect`, `world`, `omni`, or `omni-rl` base model (or auto-registered `.folo` path), optionally invoking `--agent` first to generate and append fresh environments (when combined with explicit `--envs`, generated environments inherit the first explicit environment's `action_space`). Automatically transfers weights and adapts dynamics for `detect` and `world` base trains. `--episodes-per-env` sets the initial episodes collected per environment before RL updates (`1..=500`, default `4`), and `--dyna-rounds` sets the number of Dyna collection/training rounds partitioning `--iterations` (`1..=100`, default `2`). Waits by default (`--wait`, matching `folo label start --wait --json`): with `--json`, polls the run and emits `generated_envs` (when `--agent` is passed), `started`, `progress` (whenever status, phase, iteration, return, or evaluation scores change), and `finished` JSON lines, saving an `omni-rl` `.folo` policy on completion (`--no-wait` or `--wait=false` prints the created `RlRun` and returns immediately when talking to `folo serve`). |
| `rl runs` | Lists RL training runs, newest first (`RlRunList`: id, status, phase, base model, iterations, mean/best return, and `policy_id`). |
| `rl stop ID` | Requests a cooperative stop on a queued or running RL run (`POST /api/rl/runs/{id}/stop`). |
| `rl policies` | Lists saved `omni-rl` `.folo` policies produced by RL runs (`RlPolicyList`: id, base model, trained environments, action space, mean return, and size). |

```sh
folo rl agents
folo rl register ./runs/arena-omni/weights/best.folo --name arena-omni
folo rl base-models
folo rl generate --agent codex --base omni:om_7a3c --goal "progressive obstacle evasion" --count 4 --spread curriculum
folo rl train --base omni:om_7a3c --envs rlenv_1a2b,rlenv_3c4d --preset sota --iterations 40
folo rl runs
folo rl policies
```

## Adding a command
1. Add the clap `Args` struct in `crates/folo-cli/src/cli.rs` with doc comments on every field (they become the help
   text and `describe` output) and accurate defaults, and its variant in the `Command` enum there.
2. Put the implementation in a module of its own, declare it in `crates/folo-cli/src/main.rs` and add its arm to
   `run` there. List the command in the [Commands](#commands) table above.
3. Return `Result<(), CliError>`; pick the exit code from the table above. Emit machine records with `Out::record`
   and human text with `Out::human`, never `println!` directly.
4. Add a test in `crates/folo-cli/tests/cli.rs` that runs it with `--json` and checks stdout parses line by line.
