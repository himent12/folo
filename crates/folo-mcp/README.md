# folo-mcp

`folo mcp`: a Model Context Protocol server over stdio, so agents can label images, build datasets, train,
evaluate, predict, export and benchmark models through FOLO. The protocol layer is the `rmcp` SDK; this crate adds the FOLO tools, `folo://` resources and
prompts on top of folo-server's `Store` trait. It depends on folo-api (with its `schema` feature), folo-server,
folo-data, folo-nn, folo-world, folo-omni and folo-client. folo-cli is the only crate that depends on it: `crates/folo-cli/src/mcp.rs` builds the
server from the `folo mcp` flags, `folo describe` includes the tool schemas, `folo label`
(`crates/folo-cli/src/label/`) runs the labeling operations of `src/label/`, and `folo bench`
(`crates/folo-cli/src/bench/`) the benchmark operations of `src/bench/`. The contract is
[docs/MCP.md](../../docs/MCP.md).

## Where things are

| path | what it holds |
|---|---|
| `src/lib.rs` | `Options` (the flags), `Backend` (`Real`, `Mock`, `Proxy`), `build`, `serve_stdio`, `describe_tools` |
| `src/server.rs` | `FoloMcp`, the rmcp `ServerHandler`: initialization `instructions` (tailored to `--read-only`), `tools/list` and `tools/call` (with fuzzy tool-name suggestions), resources and subscriptions (with doc/entity suggestions and bounded batch-cache reads), prompts, logging, stopping the session's runs on exit |
| `src/test_support.rs` | Test-only loopback server, HTTP request reader, shutdown guards and seeded benchmark fixtures shared by proxy, tool and upload tests. |
| `src/stdio.rs` | `ErrorIdWriter`: outgoing stdio frame wrapper ensuring `-32600` invalid-request error responses include `"id":null` per docs/MCP.md |
| `src/batch_cache.rs` | `BatchCache`: bounded LRU cache of recent `predict_batch` payloads served at `folo://predictions/{batch_id}` |
| `src/tools/` | The tools; see below |
| `src/types.rs` | Argument and result types only MCP has (paging, summaries, `run_status` extras); everything else is a folo-api type. `src/types/curate.rs`: validation diagnostics (`ValToolResult`) and `audit_dataset` / `merge_datasets` / `filter_dataset` / `dataset_export`; `src/types/label.rs`: those of the labeling tools (`PxBox`, compact jobs, images and views); `src/types/bench.rs`: the compact benchmark results (catalog, summaries, a benchmark with its leaderboard, an entry's state and score); `src/types/world.rs`: terse argument and result types of the nine world-model tools; `src/types/omni.rs`: argument and result types of `inspect_omni_model` and `check_omni_dataset_compat` |
| `src/label/` | Agent labeling for the tools and `folo label`: `Labels` (`mod.rs`, a store's or a bare labeler in this process, or `/api/label` of a `folo serve`, with fallbacks for servers without `label_image_filters` or `label_revisions`), the operations (`ops.rs`: status, review queue, views, box edits on a revision, review, export; errors without hints), the hints in each front end's words (`hints.rs`), the compact forms and the boxes in pixels of a view (`compact.rs`), and the view drawn on the image (`view.rs`: outlines, numbered tags, pixel ticks) |
| `src/bench/` | Vision benchmarks for the benchmark tools and `folo bench`: `Benchmarks` (`mod.rs`, a store's `Benches` in this process, or `/api/bench` of a `folo serve` that lists `vision_bench`), `ops.rs` (compact results, starting/uploading/following entries; tests in `ops_tests/`), `compare.rs` (head-to-head entry comparison), and `hints.rs` (front-end hints) |
| `src/resources.rs` | `folo://` URIs (`FoloUri`), the resource listing and templates, JSON snapshots |
| `src/fan_out.rs` | `map` and `both`: independent store calls at the same time, which over `--server` saves their round trips. Calls to the store in this process stay in turn (`Inner::is_remote`), except the images of a sample grid, whose decoding is worth the threads |
| `src/render.rs` | `folo://runs/{id}/samples/{epoch}`: an epoch's validation samples as one annotated JPEG grid |
| `src/prompts.rs` | The prompts `train_on_folder`, `label_folder` and `diagnose_run` |
| `src/proxy.rs`, `src/proxy_wire.rs`, `src/proxy_world.rs`, `src/proxy_tests.rs` | `HttpStore`: the `Store` + `WorldStore` of `--server`, forwarding the request / response calls (including `/api/world/*` when `world_models` is advertised) to a running `folo serve` through `folo_client::Client` (`proxy_wire.rs` holds multipart encoding and older-server header probing); `subscribe` / `subscribe_run_sse` answer `not_implemented` |
| `src/paths.rs` | `PathPolicy`: relative input paths resolve against `--data-dir`; with `--confine`, canonical paths must stay inside it (its tests are `paths_tests.rs`) |
| `src/confine.rs`, `src/confine_world.rs` | `--confine` for datasets (and world datasets): a read guard on every file the dataset reader opens, plus pre-read and local-proxy manifest/symlink verification (`confine_tests.rs`) |
| `src/errors.rs` | Tool errors: folo-server's error type, plus `invalid_arguments`, `read_only` and `not_implemented` |

### `src/tools/`

One `ToolDef` per tool in `TOOLS` (`src/tools/mod.rs`), dispatched by name in `src/tools/dispatch.rs`.

| file | what it holds |
|---|---|
| `mod.rs` | `TOOLS` (name, description, `mutating`, `OnceLock`-memoized compacted input and output schemas, and MCP `ToolAnnotations`) in docs/MCP.md order; `listed`, `find`, `describe` |
| `dispatch.rs` | `Inner::call`: the `--read-only` refusal, unknown-argument check, the match onto handlers, progress notifications, error-code mapping, fuzzy `"did you mean ...?"` hints on `*_not_found` errors |
| `schemas.rs` | Input and output schemas generated with schemars, then shrunk for `tools/list` |
| `arguments.rs` | Unknown argument names (with suggestions), shared fuzzy `closest_match` / `closest_named` helpers, parsing, names and `0..=1` values |
| `results.rs` | Size limits, one-line summaries and pages of a result |
| `info.rs` | `folo_info` |
| `datasets.rs` | `list_datasets`, `get_dataset` (error-bucket-first issue collection), `list_dataset_issues`, `list_dataset_images`, `register_dataset`, `create_synthetic_dataset`; all three paged list handlers validate paging upfront before store access |
| `curate.rs` | `audit_dataset` (exact + perceptual dHash leakage), `merge_datasets`, `filter_dataset` |
| `dataset_export.rs` | `dataset_export` (COCO Detection JSON export with split selection, `copy`/`link`/`reference` image modes, `--confine`, and `--mock`/remote guards) |
| `models.rs`, `models_tests.rs` | `list_models`, `val`, `predict`, `predict_batch`, `profile_model`, `export`, plus upfront validation, option-forwarding, and calibrated threshold tests |
| `runs.rs`, `runs_tests.rs` | `train` (and resume), `run_status`, `list_runs`, `stop_run`, `reorder_run`, `compare_runs` |
| `cloud.rs` | `cloud_connections`, `cloud_offers`, `cloud_instances`, `cloud_terminate` |
| `label.rs` | The ten labeling tools on `crate::label::Labels`: path handling, `--confine` of a job's images (and the refusals through a server), MCP hints, the `view_label_image` image content |
| `bench.rs` | The nine benchmark tools on `crate::bench::Benchmarks`: argument checks, the path of a predictions file, the refusal under `--confine`, `bench_entry`'s `wait` and fitted results, `compare_bench_entries`, MCP hints and one-line summaries |
| `world/` | The nine world-model tools on `Store::worlds()`, split by responsibility: `mod.rs` (shared limits, confinement & tracking helpers), `datasets.rs` (`world_synth`, `world_datasets`), `runs.rs` (`world_train` with deadline-bounded `wait` and `stop_run_id`, `world_runs`, `world_eval`, `world_models`), and `sessions.rs` (`world_session_open` open/reset/close with shutdown coordination & inline PNG budgets, `world_step`, and side-effect-free MPC lookahead `world_rollout`) |
| `omni/`, `omni_tests.rs` | FOLO-Omni real-world inspection (`mod.rs`: `inspect_omni_model`, header-only `.folo` inspection, sentinel tensor validation, stored vs runtime F32 footprint estimates, capabilities, readiness warnings without GPU init; `compat.rs`: `check_omni_dataset_compat`, pre-flight action space, recorded action bounds, box sidecar alignment, rewards/dones, per-split train/val episode readiness with fix hints; `world_inspect.rs`: bounded, handle-confined world-dataset and `.fep` header/index/action inspector without loading pixel payloads into RAM), plus deterministic unit & confinement tests |
| `tests.rs` | Unit tests, including the tool count the docs state |
| `label_tests.rs` | The labeling tools with a scripted agent: in process, through a loopback `folo serve` (also an older one without the image filters and revisions), revisions against a gated run, `--confine` |
| `bench_tests.rs` | The benchmark tools in process and through a loopback `folo serve` (a benchmark, a file of predictions scored, the refusals), and the mock without benchmarks |
| `world_tests.rs` | The nine world-model tools and `folo://world/*` resources against `MockStore`, `RealStore` (tiny 32×32 CPU MPC workflow), and loopback `folo serve` via `HttpStore`, plus `--read-only` side-effect invariance, embedded & local-proxy `--confine`, shutdown coordination, optional image fetch resilience, stalled `wait_seconds` deadline bounds, payload byte budgets, `oneOf` input schema validation, and non-finite reward handling |

### How the flags are applied

- **Backend.** `build` (`src/lib.rs`) opens a `RealStore` on the data dir (`Backend::Real`), a `MockStore`
  (`Backend::Mock`, `--mock`) or an `HttpStore` (`Backend::Proxy`, `--server`, which must be an `http://` or
  `https://` URL). folo-cli picks the backend, and switches an embedded server to `Proxy` when a `folo serve`
  already owns the data dir and `--confine` is off (`crates/folo-cli/src/mcp.rs`).
- **`--read-only`.** `tools::listed` leaves the `mutating` tools out of `tools/list`, `Inner::call` refuses them
  with the `read_only` error, `prompts::list` leaves out `train_on_folder` and `label_folder`, and
  `FoloMcp::get_info` returns read-only initialization `instructions` naming only read-only tools and `diagnose_run`.
- **`--confine`.** `build` installs the dataset read guard (`confine::install_read_guard`) whenever `--confine` is
  set (including `Proxy`, so local manifest validation runs guarded); `PathPolicy` checks every input path, label
  paths included, and the labeling tools that read a job's images check them all first (`confine_job`). The benchmark
  tools are refused (`bench::refuse_confined`): the store reads and writes a benchmark's files without these checks.
- **Schemas.** The tool types derive `schemars::JsonSchema`: those in `src/types.rs` directly, the folo-api types
  through its `schema` feature, which this crate's `Cargo.toml` turns on. `schemas.rs` generates each schema with
  rmcp's `schema_for_input` / `schema_for_output`, removes what does not help validation and marks every object
  `additionalProperties: false`; `train_input` makes `dataset_id` optional when `resume_run_id` is given, and
  `terse_input` (the labeling tools) also writes enums as `enum` without the variants' descriptions and drops empty
  defaults and `null` in optional types; `terse_output` drops every description and `required` list.

## Start here

1. `build` and `serve_stdio` in `src/lib.rs`: how a session starts and ends.
2. `TOOLS` in `src/tools/mod.rs`: every tool and its types.
3. `Inner::call` in `src/tools/dispatch.rs`: what happens to a `tools/call`.
4. A handler, for example `train` in `src/tools/runs.rs`: a tool on top of the `Store`.
5. `FoloMcp` in `src/server.rs`: the rest of the protocol surface (resources, subscriptions, prompts).
6. `HttpStore` in `src/proxy.rs`: the same `Store` over HTTP.

## Common changes

| to do this | touch these files |
|---|---|
| Add a tool | A `ToolDef` in `TOOLS` (`src/tools/mod.rs`); its argument and result types in `src/types.rs` (or a folo-api type); an arm in `Inner::call` (`src/tools/dispatch.rs`); the handler in `src/tools/<area>.rs`; `ALL_TOOLS` in `crates/folo-cli/tests/mcp/harness.rs`; the Tools table of [docs/MCP.md](../../docs/MCP.md); the "N tools" count in README.md, docs/QUICKSTART.md, docs/MCP.md and llms.txt, and llms.txt's tool list (`docs_name_every_tool` in `src/tools/tests.rs` checks them) |
| A tool that needs a new store operation | Also the `Store` trait (`crates/folo-server/src/store.rs`), folo-server's `RealStore` and `MockStore`, and `HttpStore` in `src/proxy.rs` |
| Add a resource | A `FoloUri` variant with its parse and display, and the listing or template, in `src/resources.rs`; `read_resource` in `src/server.rs`; the Resources section of docs/MCP.md |
| Add an error code | `CODES` in `crates/folo-api/src/codes.rs`; `crates/folo-cli/tests/codes.rs` scans this crate's sources too |

## Tests and benchmarks

```sh
cargo test -p folo-mcp                  # unit tests: schemas, arguments, paging, URIs, paths, an unreachable --server,
                                        # the labeling tools (scripted agent, loopback folo serve), the benchmark tools
cargo test -p folo-cli --test mcp       # end to end: spawns `folo mcp` and speaks raw JSON-RPC
cargo bench -p folo-mcp --bench tools   # latency of requests, embedded and through a server 10 ms away
```

- The end-to-end tests live in `crates/folo-cli/tests/mcp/` because they run the `folo` binary: `harness.rs`
  (JSON-RPC client, schema checks), `protocol.rs` (each supported revision, size limits), `presets.rs` (cross-surface CLI/HTTP/MCP preset and `profile_model` parity), `real_store.rs` (the
  real store on the CPU), `bench.rs` (a published model's benchmark entry, followed to its score), `world.rs` (world tools, MPC lookahead rollout, and `folo://world/*` resources over stdio), `proxy.rs` (against `folo serve --mock`, with a token), `confine.rs` (`--read-only`
  and `--confine`). docs/MCP.md, Tests, lists what they cover.
- Nothing needs a GPU; `real_store.rs` runs with `--device cpu`. No test is `#[ignore]`d.
- `benches/tools.rs` takes `[rounds] [round_trip_ms] [filter]` and prints one `name<TAB>median_us` line per case. To
  compare two versions, keep the first binary (`--no-run` prints its path) and run the two in turns.

## Further reading

- [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [docs/MCP.md](../../docs/MCP.md): the contract (tools, resources, prompts, limits, safety).
- [docs/AGENT_COOKBOOK.md](../../docs/AGENT_COOKBOOK.md): recipes for agents.
- [docs/API.md](../../docs/API.md): the HTTP API behind `--server` and the shared types.
- [folo-cli](../folo-cli/README.md), [folo-server](../folo-server/README.md),
  [folo-client](../folo-client/README.md).
