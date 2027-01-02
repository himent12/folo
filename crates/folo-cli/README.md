# folo-cli

The `folo` binary: training, evaluation, inference, export, int8 calibration (`folo quantize`), dataset tools,
published weights, cloud compute, agent
labeling, vision benchmarks, world models (`folo world`), unified Vision + World models (`folo omni`), reinforcement learning and agent-generated RL environments (`folo rl`), the Studio server (`folo serve`) and the MCP server (`folo mcp`). It sits on top of the stack and depends on folo-api,
folo-bench, folo-client, folo-core, folo-data, folo-gpu, folo-nn, folo-omni, folo-server, folo-mcp, folo-vision and folo-world; no workspace crate depends on it.
Its contract is [docs/CLI.md](../../docs/CLI.md). The library target (`src/lib.rs`) holds only the clap command tree
and two constants, so tests can parse commands with the real parser; every command is a module of the binary
(`src/main.rs`).

## Where things are

| path | what it holds |
|---|---|
| `src/main.rs` | `main`: parses the command line, dispatches each subcommand (`run`), turns on the caches, resolves `--data-dir` |
| `src/lib.rs` | `VERSION` (`folo --version`), `WEIGHTS_REPO` (default of `weights pull --repo`), `pub mod cli` |
| `src/cli.rs` | The clap tree: `Cli`, `Command` and every `*Args` struct (`src/cli/infer.rs`: `val` / `predict` / `profile` / `export` / `quantize`; `src/cli/dataset.rs`: `folo dataset`'s; `src/cli/label.rs`: `folo label`'s; `src/cli/task.rs`: `--task`; `src/cli/bench.rs`: `folo bench`'s; `src/cli/world/` (`mod.rs`, `data.rs`, `model.rs`): `folo world`'s; `src/cli/omni.rs`: `folo omni`'s; `src/cli/rl.rs`: `folo rl`'s; `src/cli/bounds.rs`: shared numeric validation bounds). Help strings, bounds and defaults here are what `folo describe` prints |
| `src/output.rs` | `Out` (human text vs `--json` records), `CliError` and its JSON envelope, `ExitCode` |
| `src/describe.rs` | `folo describe`: the clap tree as JSON, plus the MCP tool schemas from folo-mcp. Each argument carries `"bounds"` (`null` when unbounded, or an object with any active subset of `minimum`, `exclusive_minimum`, `maximum`, `exclusive_maximum`, `multiple_of`, and `allowed_values`), `"requires"` (peer flags unconditionally required whenever the argument is supplied), and optional `"requires_any"` (disjunctive peer flags where at least one must be supplied), backed by `src/cli/bounds.rs` |
| `src/engine.rs` | Opening datasets, registering single or multi-GPU backends for `--device` (`init_device` / `init_train_device`), engine errors as `CliError` |
| `src/serve.rs` | `folo serve`; also tracing to stderr, the data-dir lock errors and where the Studio comes from |
| `src/serve_lock.rs` | One owner per data dir: the OS lock on `<data dir>/serve.lock` and the address in `serve.json` |
| `src/mcp.rs` | `folo mcp`: picks the folo-mcp backend (embedded, `--mock`, `--server`) and runs it on stdio |
| `src/doctor.rs` | `folo doctor`: host, GPU adapters, the adapter FOLO picks, the Studio build |
| `src/train/` | `folo train` and `folo stop`: `mod.rs` (flags, run folder, single-device `Trainer` vs local multi-GPU `LocalSwarmTrainer` dispatch), `amp_note.rs` (the note when a run could use `--amp`), `cloud.rs` (`--cloud` launch, `--max-preempt-retries`, and live preemption progress), `config.rs` (`--recipe` expansion and `--set` overrides), `resume.rs` (`--resume` for single-device, multi-GPU, and CPU swarm checkpoints), `progress.rs` (live view, JSON lines, summary), `stop.rs` (stop file, the run folder's marker and lock, Ctrl+C), `tests.rs` |
| `src/infer/` | `folo val`, `folo predict`, `folo profile` and `folo export`: `mod.rs` (shared model/arg helpers, `val` with `--preset`, [`--auto-size`](../../docs/notes/auto-size.md) for v1 Nano, v2 Small and v2 Large in `predict` and `val`), `diag.rs` (`val --diagnostics` / `--worst` per-image error diagnosis), `thresholds.rs` (calibrated per-class F1 threshold persistence and loading for `val --save-thresholds` / `predict --thresholds`), `tensor_cores.rs` (the note when `f16` runs without the GPU's tensor cores), `predict/` (`mod.rs` session setup, `input.rs` source classification & glob expansion, `inputs.rs` the images and `--save` copies of a `predict` run of `src/task/`, `classes.rs` `--classes` lookup, `images.rs` recursive image walking, image URLs and batch inference, `save/` (`mod.rs` names of annotated copies, `--save-txt` labels and `--save-maps` depth maps, and input protection, `resolve.rs` symlink/alias resolution & missing-path tracking, `tests.rs`), `saver.rs` background `--save` copies published in input order, `sidecar.rs` label, crop and depth files of `--save-txt` / `--save-crop` / `--save-maps`, `track.rs` ByteTrack `--track` & threshold gating, `stream.rs` streaming loop with `--max-frames` / Ctrl+C graceful stop, `reader.rs` the thread that reads its frames: `--vid-stride`, one frame ahead for a video file, only the newest one for a camera, `rgb24.rs` `--stdin-rgb24` / `--reset-tags` pipe reader, `mjpeg/` (`mod.rs` HTTP client, image download & URL redaction, `parser.rs` pure-Rust `multipart/x-mixed-replace` parser, `tests.rs`), `video/` (`mod.rs` `ffmpeg`/`ffprobe` video & RTSP decoder, `webcam.rs` capture arguments per system, `proc.rs` process-group isolation & RAII `ChildProcessGuard` / `CancelSlot`), `video_writer.rs` atomic `--save-video` encoder), `profile.rs` (`folo profile`: warmup + repeatable preset timing and latency-budget recommendation), `export.rs` (`.folo` and ONNX export with `--frame`, `--dynamic-batch`, `--dynamic-hw`, `--project-neck` and `folo2-*` checkpoint support) |
| `src/task/` | Models other than detectors, `--task segment`, `pose`, `classify`, `obb` and `depth` of `folo train`, and `val`, `predict`, `export` and `describe` of the files they write and of semantic segmentation models: `mod.rs` (the `Task` traits, the table of tasks, which flags they take), `setup.rs` (what the start of every training run shares: common flags, `--set`, the weights to start from, the plan), `run.rs` (the run folder, records and weights files of a training run), `infer.rs` (`val` and `export` of any task), `predict.rs` (`predict` of any task), `depth.rs` (depth models) with `depth/train.rs` (their training), `semseg.rs` (semantic segmentation models), `heads.rs` (training and evaluation of a detector with an extra head) with `segment.rs` and `pose.rs`, `fit.rs` (settings and epoch loop of the trainers that take a `FitConfig`) with `classify.rs` and `obb.rs`, `draw.rs` (masks, skeletons, rotated boxes, class maps and lists of classes), `visible.rs` (the part of a rotated box inside its image, for label files). `train`, `val`, `predict` and `export` check this module first and fall back to a detector when it returns `None`. [`tests.rs`](src/task/tests.rs) checks invalid flags and files, export formats, and validation on datasets containing only a subset of a classifier's classes. |
| `src/quantize.rs` | `folo quantize`: int8 calibration on sample dataset images, writing fused `f32` weights with `folo.quant` metadata |
| `src/output_file.rs` | Files that appear only when complete. `OutputFile`, for `export` and `quantize`: a temporary name, then one move to a free name (`folo_nn::io::publish_new`). `StagedFile`, for `predict --save`: a synced temporary file that replaces its destination, or is removed on drop. `write_atomic` does both steps at once, and `parent_dir` is the folder they use |
| `src/infer/full_card.rs` | The hint of `val` and `predict` when the GPU has no memory left: `--half`, or `--precision f16` in place of `--precision f32`, for a run in f32 on a GPU that can calculate in f16, and `--batch` only if it was above 1 |
| `src/coco.rs` | `val --coco` / `--save-json`: upfront category validation (including strict subset splits), pycocotools-exact evaluation and COCO results files |
| `src/draw.rs` | Annotated images for `predict --save` (class colours, a built-in digit font) |
| `src/dataset/` | `folo dataset check \| stats \| synth \| convert \| split \| merge \| filter \| export`, on folo-data: `mod.rs` (`stats`, `convert`, shared helpers), `check.rs` (`check`, COCO size-mismatch reconciliation, exact + `--perceptual` dHash cross-split duplicate leakage reporting, delegating dangling symlink diagnostics to `folo_server::index::links`), `synth.rs` (`synth`, atomic sibling-staging and rollback), `split.rs` (`split`, deterministic multi-label stratified splitting), `merge.rs` (`merge`, multi-dataset merging with class reconciliation and collision policies), `filter.rs` (`filter`, class/split/box/image filtering), `export.rs` (`export`, COCO Detection JSON export with split selection and `copy`/`link`/`reference` image modes) |
| `src/weights/` | `folo weights list \| pull \| tables \| soup \| condense` and published-name resolution (`mod.rs`); `tables.rs` edits and inspects [embedded calibration tables](../../docs/CLI.md#detector-calibration-tables); `download.rs` fetches a release over HTTPS, else with `gh`; `soup/` (`mod.rs`, `greedy.rs`) averages compatible `.folo` checkpoints/weights with opt-in SWA BatchNorm recalibration (`--recalibrate-data`) and opt-in Greedy Validation-Guided Model Soup (`--greedy-data`, `--greedy-min-delta`, `--half`) or fixed `--top-k` selection by validation score before optional `--fuse-bn`; `condense.rs` runs zero-teacher structural model condensation ([`folo weights condense`](../../docs/CLI.md#structured-model-condensation)) via `folo_vision::condense` with atomic output publishing and input protection |
| `src/cloud.rs` | `folo cloud ...` on the data dir, through `folo_server::cloud` |
| `src/label/` | `folo label ...`: `mod.rs` opens the data dir's `folo serve` (or `--server`, else the data dir's labeler in this process, holding its lock; the store only for `export`) and runs folo-mcp's labeling operations (`folo_mcp::label::Labels`) with CLI hints; `print.rs` is the human output |
| `src/bench/` | `folo bench ...`: `mod.rs` opens the data dir's `folo serve` (or `--server`, else the data dir's store in this process, holding its lock), resolves `--model` by id or name, follows an entry, and runs folo-mcp's benchmark operations (`folo_mcp::bench::Benchmarks`) with CLI hints; `compare.rs` formats `folo bench compare` (`table`, `markdown`, `csv`, `--out`, `--fail-on-regression`); `print.rs` is the human output |
| `src/world/` | `folo world ...`: `mod.rs` (`envs`, `stats`, `check`, ODE schedule parsing and shared helpers), `synth.rs` (atomic `packed` / `frames` synthetic episode generation across all 10 built-in 2D/3D envs), `prep.rs` (`pack`, `split`, `import`), `vae.rs` (`vae train \| export \| inspect` on `WorldVae`), `train.rs` (`WorldTrainer` pixel/latent + memory/BPTT/ramped Self-Forcing/Shortcut distillation/Diffusion Forcing context noise/ODE schedule/RAM cache/flip-augment + streaming events + Ctrl+C / `folo stop`), `eval.rs` (`WorldEvaluator` pixel/latent with batched GPU rollouts/ODE schedule/CFG rescale + 4-axis `folo-bench::world` suite), `rollout.rs` (autoregressive pixel/latent rollout with ODE schedule/CFG rescale + atomic PNG filmstrip), `plan.rs` (GPU/CPU MPC `WorldPlanner` over built-in envs, `--frames`, or synthetic seeds with `--compare-random`), `export.rs` (atomic `f16`/`f32` export + header inspection) |
| `src/omni/` | `folo omni ...`: `mod.rs` (dispatch, generic `SharedWorldModel<M>` `OmniModel` impl, `.folo` pixel/latent `--vae` & `omni-rl` policy loading & shared helpers), `synth.rs` (atomic box-annotated world dataset synthesis with `<split>_boxes.json` counts), `train/` (`mod.rs`, `config.rs`: `OmniTrainer` in `joint`, `vision-only`, and `world-self-supervised` modes with `--dfl-margin`, `--p2-head`, opt-in STAL/NWD/VFL/QFL/MAL loss overrides, `--sota`, `--best-metric`, `--freeze-encoder-epochs`, differential LR scales, `--aux-vision` co-training, `--vae` latent-space training/resuming, `--steps`, `--resume`, `--transfer-from`, and `--amp`), `rl.rs` (`folo omni rl-fit` fits a greedy actor from replay, `folo omni rl-train` runs DreamerV3/TD-MPC2 `OmniRlTrainer` imagination Actor-Critic training over pixel or `--vae` latent models), `detect/` (`mod.rs`, `adaptive.rs`: single-image `detect_image` & streaming `TemporalDetectEngine` over pixel or `--vae` latent models with RGB24 stdin, optional clip reset tags, `--predictive-fusion`, `--temporal-confidence`, `--track`, `--anticipate`, `--no-anticipate`, opt-in `--overview-roi`, and opt-in `--adaptive-crops` / `--crop-size` / `--crop-model` / `--crop-vae` / `--crop-classes` / `--crop-conf` / `--crop-track-crops`), `diagnose.rs` (`folo omni diagnose`: single-pass tiny-object evaluation metrics and assignment / DFL-ceiling / pre-NMS diagnostics over world or vision datasets), `rollout.rs` (`OmniRolloutEngine` over pixel or `--vae` latent models with optional `--out-dir` PNGs and per-step anticipated boxes), `plan.rs` (Object-Aware & TD-MPC2 Policy-Guided MPC `OmniPlanner` over pixel or `--vae` latent models, `exhaustive`/`beam`/`cem`/`mppi`, `--policy`, and repeatable `--objective` specs), `bench_entry.rs` & `bench.rs` (generic `FoloOmniBenchEntry<M>` adapter and 6-axis `folo-bench::omni` evaluation over pixel or `--vae` latent models with opt-in `--eval-autonomous`, `--eval-passive-stress`, and `--baseline` tracker comparison), `readiness.rs` (8-capability `folo-bench::omni::readiness` scorecard for built-in baselines or `.folo` checkpoints), `export.rs` (atomic `f16`/`f32` export + `--info` header inspection including `dfl_margin` and `p2_head`) |
| `src/rl/` | `folo rl ...`: `mod.rs` opens the data dir's `folo serve` (or `--server`, else an embedded `RealStore` in this process holding its lock), auto-registers local `.folo` `--base` paths, generates RL environments with coding agents, launches/monitors multi-environment RL runs (including one-shot `--agent` env generation + training), and manages runs and policies; `print.rs` is the human output |
| `build.rs` | Reads the commit via `../build_git.rs` and bakes `FOLO_GIT_SHA` and `FOLO_BUILD_DATE` into `folo --version` |
| `tests/` | Integration tests that run the built binary; see [Tests](#tests-and-benchmarks) |

### Subcommands

From the `Command` enum in `src/cli.rs` and the `run` match in `src/main.rs`.

| command | implemented in |
|---|---|
| `serve` | `src/serve.rs` |
| `describe` | `src/describe.rs` for commands, `src/weights/tables.rs` (`inspect`) for models (printed by `run` in `src/main.rs`) |
| `doctor` | `src/doctor.rs` |
| `train` | `src/train/mod.rs` |
| `stop` | `src/train/stop.rs` (`request_stop`) |
| `val`, `predict`, `profile`, `export` | `src/infer/` (`mod.rs`, `diag.rs`, `predict/`, `profile.rs`, `export.rs`) |
| `quantize` | `src/quantize.rs` |
| `bench catalog \| list \| create \| show \| delete \| run \| status \| stop \| compare` | `src/bench/`, on folo-mcp's `bench` module |
| `dataset check \| stats \| synth \| convert \| split \| merge \| filter \| export` | `src/dataset/` (`mod.rs`, `check.rs`, `synth.rs`, `split.rs`, `merge.rs`, `filter.rs`, `export.rs`) |
| `weights list \| pull \| tables \| soup \| condense` | `src/weights/mod.rs`, `src/weights/download.rs`, `src/weights/tables.rs`, `src/weights/soup/` (`mod.rs`, `greedy.rs`), `src/weights/condense.rs` |
| `cloud providers \| connect \| connections \| check \| disconnect \| offers \| instances \| terminate` | `src/cloud.rs` |
| `label agents \| jobs \| create \| add \| start \| stop \| status \| images \| view \| set \| review \| export` | `src/label/`, on folo-mcp's `label` module |
| `world envs \| synth \| stats \| check \| pack \| split \| import \| vae \| train \| eval \| bench \| rollout \| plan \| export \| inspect` | `src/world/`, on [folo-world](../folo-world/README.md), `folo_data::world` and `folo_bench::world`. `eval` and `rollout` accept [forecast noise modes](../../docs/notes/opposite-noise.md) and [RGB feedback](../../docs/WORLD.md#local-rgb-feedback). |
| `omni synth \| train \| rl-train \| rl-fit \| detect \| diagnose \| rollout \| plan \| bench \| readiness \| export` | `src/omni/`, on [folo-omni](../folo-omni/README.md), `folo_data::world` and `folo_bench::omni`. `rollout` accepts [forecast noise modes](../../docs/notes/opposite-noise.md), [RGB feedback](../../docs/OMNI.md#feedback-in-omni-rollouts) and [forecast box refinement](../../docs/OMNI.md#forecast-box-refinement). |
| `rl agents \| base-models \| register \| envs \| generate \| train \| runs \| stop \| policies` | `src/rl/`, on `folo_server::rl` (embedded `RealStore`) or `folo_client::Client` (`/api/rl/*`) |
| `mcp` | `src/mcp.rs`, on [folo-mcp](../folo-mcp/README.md) |

### The `--json` contract (`src/output.rs`)

- `--json` is a global flag. With it, `Out::record` writes one compact JSON object per line on stdout and
  `Out::human` writes to stderr; without it, `record` writes nothing and `human` writes to stdout.
- An error is `{"error":{"code","message","hint"}}`. `Out::error` writes it on stdout in `--json` mode, and always
  writes `error: <message>` and `hint: <hint>` on stderr.
- Exit codes (`ExitCode`): 0 `ok`, 1 `runtime_error`, 2 `usage_error`, 3 `not_found`, 4 `not_implemented`.
  `ExitCode::of` takes an error code's exit code from `folo_api::codes`, the vocabulary the CLI shares with the
  HTTP API and MCP.
- A clap parse error is a `usage` error (exit 2); `--help` and `--version` exit 0 (`usage_error` in `src/main.rs`).
- `folo mcp` never writes records on stdout, also with `--json`: stdout belongs to the protocol.

### Features and the cargo alias

- `embed-web` compiles the built Studio into the binary (it turns on `folo-server/embed-web`); see
  [docs/CLI.md](../../docs/CLI.md#the-embedded-studio-embed-web). It is the only feature.
- `.cargo/config.toml` defines `cargo folo` as `cargo run --release -p folo-cli --`.

## Start here

1. `Command` in `src/cli.rs`: every subcommand and its flags, in one file.
2. `run` in `src/main.rs`: which function each subcommand calls.
3. `Out` and `CliError` in `src/output.rs`: how every command reports results and failures.
4. `engine_error` in `src/engine.rs`: how engine errors get their code, exit code and hint.
5. `train` in `src/train/mod.rs` or `val` / `predict` in `src/infer/`: a full command on the engine.
6. `acquire` in `src/serve_lock.rs`, then `src/serve.rs` and `src/mcp.rs`: who owns a data dir.

## Common changes

| to do this | touch these files |
|---|---|
| Add a top-level command | A variant of `Command` and its `Args` struct (doc comment on every field) in `src/cli.rs`; a module in `src/` declared in `src/main.rs` and an arm in `run`; a `--json` test in `tests/cli.rs` (or a topic file in `tests/`); the Commands table of [docs/CLI.md](../../docs/CLI.md) |
| Add a flag | The field and its doc comment in the `*Args` struct in `src/cli.rs` (the help text is `folo describe`'s); the command's module; docs/CLI.md. For `train`, `train_defaults_match_the_api` in `src/main.rs` compares defaults with the API's `TrainConfig` |
| Add a `dataset`, `weights` or `cloud` subcommand | The variant in `DatasetCommand`, `WeightsCommand` or `CloudCommand` (`src/cli.rs`); the match in `src/dataset/mod.rs`, `src/weights/mod.rs` or `src/cloud.rs`; `tests/dataset.rs`, `tests/weights.rs` or `tests/cloud.rs`; docs/CLI.md |
| Add an error code | A `c(code, status, exit, meaning)` entry in `CODES` (`crates/folo-api/src/codes.rs`); `CliError::new(ExitCode::<exit>, "<code>", ...)` where it fails. `tests/codes.rs` fails when a code is missing from `CODES` or exits with another code |
| Change what `folo describe` prints | `src/describe.rs`; the `describe_covers_every_command` and `help_states_the_computed_defaults` tests in `src/main.rs` |

## Tests and benchmarks

```sh
cargo test -p folo-cli                      # unit tests and every integration test below
cargo test -p folo-cli --test mcp           # only the folo mcp end-to-end tests
bash tools/test-tmp.sh cargo test -p folo-cli   # as CI runs them: fails if a test leaves temp folders behind
```

The `dataset`, `omni` and `world` targets each compile the shared harness once for all their topics.
Use the former target name as a module filter with a trailing `::` to select just that topic.
For example, `cargo test -p folo-cli --test world world_plan::` runs the planner tests.
Append `-- --list` to see the matching test names.

| Target | Topic filters |
|---|---|
| `--test dataset` | `dataset_curate::`, `dataset_split_voc::` |
| `--test omni` | `omni_rl_sota::`, `omni_track::`, `omni_wave2::` |
| `--test world` | `world_plan::`, `world_ux::` |

| test | covers |
|---|---|
| `src/main.rs`, `src/train/tests.rs`, inline `mod tests` | Unit tests: the clap tree, `train` defaults against the API's `TrainConfig` and `describe` (`src/main.rs`), `--set` and `--resume` (`src/train/tests.rs`), the server's command for repeating a run (`src/train/tests/repeat.rs`), and the modules' own `mod tests` |
| `tests/common/mod.rs`, `tests/common/fixtures.rs` | Shared integration-test harness: binary spawning, JSON-line parsing, bounded execution, `folo serve` / MCP probes, directory links, and synthetic model/dataset fixtures |
| `tests/cli.rs`, `tests/tls.rs` | Global conventions: JSON lines on stdout, stable exit codes; native TLS (`folo serve --tls-cert / --tls-key`, `folo mcp --tls-ca`) |
| `tests/cli_values.rs` | Multi-value flags in every documented form |
| `tests/studio_cli.rs` | Studio's "CLI command" strings (`apps/studio/src/lib/trainCli.fixtures.json`) parse with the real tree |
| `tests/engine.rs` (+ `engine/disk_cache.rs`, `engine/infer.rs`, `engine/left_out.rs`, `engine/predict_rect.rs`, `engine/predict_save.rs`, `engine/predict_ux.rs`, `engine/presets.rs`, `engine/s12_features.rs`, `engine/s13_features.rs`, `engine/s14_folo2.rs`, `engine/s15_thresholds.rs`, `engine/score.rs`, `engine/start_record.rs`, `engine/step_weights.rs`, `engine/stream.rs`, `engine/video.rs`, `engine/weights.rs`) | `train`, `val`, `predict`, `profile`, `export`, `quantize`, `--preset`, `--budget-ms`, images left out of a dataset, `val --rect`, `predict --rect` for the other tasks, `--fit-area`, `--auto-size`, `--score`, `--track`, `--diagnostics`, `--batch auto`, `train --set start_record=true`, `folo2-*` parity, calibrated `--save-thresholds` / `--thresholds`, live streaming (`--stdin-rgb24`, `--reset-tags`, pure-Rust HTTP MJPEG, `--vid-stride`, `--max-frames`), direct video / RTSP decoding & `--save-video` export via scripted fake `ffmpeg`/`ffprobe`, class filters, `--agnostic-nms`, label & crop files, globs, webcams and image URLs, and the weights plumbing end to end on a tiny synthetic dataset |
| `tests/task_seg_pose.rs` | `train --task segment` and `--task pose` on generated datasets, then `val`, `predict --save`, `export` and `describe` of their files; starting from other weights, `folo stop`, and what is refused |
| `tests/task_depth.rs` | `train`, `val`, `predict --save-maps` and `export` of a depth model on a generated dataset. `val` gives the metrics of the last epoch. The scores are calculated again from the saved maps |
| `tests/task_semseg.rs` | `val`, `predict --save-maps` and `export` of a semantic segmentation model on a small dataset. The scores are calculated again from the saved masks, with a class that is nowhere and one that is only predicted |
| [`tests/task_classify_obb.rs`](tests/task_classify_obb.rs) | End-to-end CLI tests for `--task classify` and `--task obb` cover training, model descriptions, validation, prediction and ONNX export. The oriented-box test also checks class filtering and labels written with `--save-txt --save-conf`. |
| [`tests/engine/resume_folder.rs`](tests/engine/resume_folder.rs) | `train --resume` with the folder of a run trains the same model as with its `last.folo`, also from inside the folder. A folder without a checkpoint gives an error that says what to pass. Part of the `engine` test program |
| `tests/dataset.rs`, `tests/dataset/curate.rs`, `tests/dataset/split_voc.rs` | `dataset synth \| stats \| check \| convert \| split \| merge \| filter \| export`, Pascal VOC round-trip, and exact / `--perceptual` dHash duplicate & split-leakage detection end to end |
| `tests/weights/` | `main.rs` (binary), `damaged.rs` (which commands refuse a checkpoint that does not match its checksums), `full_disk.rs` (the message when an output cannot be written to the end, Linux), `tables.rs` (calibration edits, inspection and export), `pull.rs` (`weights pull` against a release server on loopback with `gh` fallback), `soup.rs` (`weights soup` weighted averaging, `--fuse-bn`, opt-in `--recalibrate-data` SWA BatchNorm recalibration on v1/`folo2-*`/Frontier v2, checkpoints/EMA, and error/temp hygiene), `greedy_soup.rs` (opt-in `--greedy-data` Greedy Validation-Guided Model Soup ranking, selection/rejection, `--greedy-min-delta`, `--half`, combined `--recalibrate-data` + `--fuse-bn`, single-winner in-place overwrite, `folo2-n`, and error/temp hygiene), `condense.rs` (`weights condense` human + `--json` output, structural pruning/fusion/f16, error codes, input-overwrite protection, and `folo describe weights condense`), `describe.rs` (`folo describe folo-n`, the downloaded file of a published name) |
| `tests/cloud.rs` | `folo cloud` against a `folo serve --token` child as a `remote` connection |
| `tests/label.rs` | `folo label`'s flags, JSON records and exit codes with a fake `claude` script, in process and through a `folo serve` child (found by its data dir, and with `--server`); every child has a deadline |
| `tests/bench.rs` | `folo bench`'s flags, JSON records and exit codes on a synthetic dataset and an untrained folo-n on the CPU, in process and through a `folo serve` child; a file of predictions, also one that is refused |
| `tests/world.rs`, `tests/world/ux.rs`, `tests/world/plan.rs` | `folo world` end to end on deterministic CPU fixtures: `envs`, `synth` (`packed` & `frames`), `stats`, `check`, `pack`, `split`, `import`, `vae` (`train` / `inspect` / `export`), `train` (+ `--resume`, `--vae`, `--memory-channels`, `--bptt-steps`, `--cache ram`, `--flip-augment`), `inspect`, `eval` (+ `--vae`), `bench`, `rollout` (+ `--vae`, PNG filmstrip), `plan` (`beam` / `cem` / `mppi` / `exhaustive`, `--env`, `--frames`, synthetic, `--vae`, `--compare-random`), `export` (`f16` & `f32`) and error exit codes |
| `tests/omni.rs` (+ `omni/adaptive_crops.rs` for `--adaptive-crops` / `--crop-size` / `--crop-model` / `--crop-vae` / `--crop-classes` / `--crop-conf` / `--crop-track-crops` / `--overview-roi`, `omni/diagnose.rs` for `omni diagnose` world & vision fixtures, `omni/latent.rs` for `--vae` latent inference/bench guards, `omni/p2_head.rs` for `--p2-head` train/resume/export-info checks, `omni/stream.rs` for incremental RGB24 stdin, reset tags and truncated input, `omni/sub_stride.rs` for `--dfl-margin`, STAL/VFL/QFL/MAL flags, resume rejection, and bounds, & `omni/temporal_confidence.rs` for `--temporal-confidence` streaming and default parity), `tests/omni/rl_sota.rs`, `tests/omni/track.rs`, `tests/omni/wave2.rs` | `folo omni` end to end on deterministic CPU (`tiny-test`, `32x32` & `128x128` latent) fixtures: `describe omni`, `synth` (box-annotated datasets), `train` (`joint`, `world-self-supervised`, `vision-only`, `--dfl-margin`, `--p2-head`, `--stal-min-px`, `--cls-loss`, `--mal-gamma`, `--sota`, `--sota-v2`, `--adaptive-task-balance`, `--best-metric`, `--freeze-encoder-epochs`, `--aux-vision`, `--vae` latent training & resume, `--resume`, `--transfer-from`), `rl-train` (pixel & latent `OmniActorCritic` + `--sota` + `--resume`), `detect` (pixel & `--vae` latent single image, `--frames`, `--dataset`, `--predictive-fusion on\|off`, `--overview-roi`, `--adaptive-crops`, `--temporal-confidence`, `--track`, `--anticipate`, `--no-anticipate`), `diagnose` (tiny-object metrics & assignment/pre-NMS diagnostics), `rollout` (pixel & `--vae` latent `--env`, `--image`, `--out-dir`, Euler/Heun), `plan` (pixel & `--vae` latent `beam`, `exhaustive`, `cem`, `mppi`, `--policy`, `--fast-future-*`, repeatable `--objective` specs), `bench` (pixel & `--vae` latent 6-axis `OmniEvalReport` + `--eval-autonomous`, `--eval-passive-stress`, `--baseline`, and `--out`), `readiness` (8-capability `OmniRealWorldScorecard` for `--baseline` & `--weights`), `export` (`--info`, `f16`, `f32`) and error exit codes |
| `tests/rl.rs` | `folo rl` end to end: `describe rl`, embedded `agents` / `envs` / `register` on `TestDir`, and `base-models` / `generate` / `train` (with `--wait`, `--no-wait`, and one-shot `--agent`) / `runs` / `policies` against `folo serve --mock` |
| `tests/codes.rs` | Every error code the CLI, server and MCP sources construct is in `folo_api::codes` |
| `tests/version.rs` | Checks repository versions against the workspace and runs [`../build_git.rs`](../build_git.rs) tests for Git revision parsing and Cargo watches, including packed branches and detached HEAD |
| `tests/onnx.rs` | ONNX export parity against onnxruntime (see below) |
| `tests/mcp/` | `folo mcp` over raw JSON-RPC: `main.rs` (the binary), `harness.rs` (client, schema checks, `ALL_TOOLS`), `protocol.rs`, `presets.rs` (CLI/HTTP/MCP preset and `profile_model` parity), `real_store.rs`, `bench.rs`, `world.rs` (world-model tools, MPC rollouts and `folo://world/*` resources), `proxy.rs`, `confine.rs` |

- No test needs a GPU: `tests/engine.rs` passes `--device cpu` to the engine commands.
- `tests/onnx.rs` needs a Python with `onnx`, `onnxruntime` and `numpy` (`FOLO_ONNX_PYTHON`, else the venv at
  `FOLO_ONNX_VENV`). Without one it prints why and passes, unless `FOLO_ONNX_REQUIRED=1`, which CI's `rust (linux, apps)`
  job sets.
- No test in this crate is `#[ignore]`d.
- The crate has no benchmarks.

## Further reading

- [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [docs/CLI.md](../../docs/CLI.md): every command, flag, record and error.
- [docs/MCP.md](../../docs/MCP.md) and [folo-mcp](../folo-mcp/README.md): what `folo mcp` serves.
- [docs/API.md](../../docs/API.md) and [folo-server](../folo-server/README.md): what `folo serve` serves.
- [docs/CLOUD.md](../../docs/CLOUD.md) and [folo-cloud](../folo-cloud/README.md): what `folo cloud` manages.
- [docs/CI.md](../../docs/CI.md): how CI runs these tests.
