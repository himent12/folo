# AGENTS.md — how to work on FOLO

FOLO is built almost entirely by a team of specialized AI coding agents, and every change lands as a reviewed pull
request. These rules apply to every contributor, agent or human. Read this file, then
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), then the README of the crate or folder you are touching.
[CONTRIBUTING.md](CONTRIBUTING.md) is the short version for a first pull request.

## Finding your way
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the map of the repository and crates, the main execution flows, and
  the **"Where do I change ...?"** table from a change to the exact files it touches.
- [crates/README.md](crates/README.md): the crates in dependency order and the dependency rules; each
  `crates/<name>/README.md` maps that crate's modules to what they hold. Most top-level folders have a README too
  (listed under [Layout](#layout)).
- [docs/README.md](docs/README.md): every doc, grouped by what you want to do, with a reading order for newcomers.

## What FOLO is
A from-scratch, real-time vision framework in Rust (a YOLO-style object detector with its own tensors, autograd, CPU
and WGSL GPU kernels, training, evaluation, benchmarking, and export) with two front ends sharing one design language:
**FOLO Studio**, a web app (`web/`), and **FOLO Desktop**, a native app on its own UI framework, `folo-ui`
(`apps/desktop/`). It is built to be pleasant for people and effortless for agents to drive (`--json` everywhere,
`folo mcp`, stable exit codes).

## Agentic team & subagents

FOLO uses specialized agents in T3 Code. **GPT-6.3 Astra is the better choice than Gemini 4 Neon for all FOLO
work except extreme performance optimization.** Prefer Astra for planning, research, architecture, implementation,
debugging, UI, testing, design reviews and writing. Prefer Neon for work that pushes a measured performance limit,
such as optimizing a GPU kernel for maximum throughput. Routine performance work stays with Astra.

| Role | Preferred model | Responsibility |
|---|---|---|
| Main orchestrator | GPT-6.3 Astra | Plan focused PRs, coordinate agents, track CI and reviews, merge approved changes when authorized and update the roadmap. |
| Implementer | GPT-6.3 Astra, Gemini 4 Neon for extreme performance changes | Research, design, implement, test, open PRs to `main` and fix findings. |
| App play-tester | GPT-6.3 Astra | Exercise Studio, Desktop, CLI and MCP end to end, including failures and live states. |
| PR reviewers | GPT-6.2 Sol (high, fast) and Gemini 4 Neon (high) | Independently review every PR against `origin/main`. Both are required. |
| Writer | GPT-6.3 Astra | Improve documentation, guides, release notes and interface copy. |

Use Codex with `gpt-6.3-astra` (high reasoning, standard service) by default. Claude Opus 5.5 and Fable 5.2 remain
available as alternatives. Model preference leaves the independent Sol + Neon review requirement in place.

Subagent guidelines:
- **Always make a PR to `main` and dual-review it with GPT-6.2 Sol (`high`, fast) + Gemini 4 Neon (`high`) until good
  to merge:** every change opens a pull request against `main`, and every review round runs fresh, independent reviews
  on **both** **GPT-6.2 Sol (`reasoningEffort: high`, `serviceTier: priority` / fast)** **and** **Gemini 4 Neon
  (`thought_level: high`)**. Fix real findings and repeat fresh review rounds until CI is green and **both** reviewers
  have zero blocking findings — **with a pragmatic stop rule**: if **Gemini 4 Neon (`high`)** agrees (`NO BLOCKING
  FINDINGS`), you agree, CI is green, and **GPT-6.2 Sol** is only continuing to raise minor, low-impact, or contrived
  extreme edge cases rather than real correctness, soundness, or user-facing bugs, document why those remaining Sol
  items were declined in the PR comment and merge rather than looping indefinitely.
- **Never grade your own PR:** code review and app play-testing always run on fresh, independent reviewer subagents.
  An implementer checks the work it delegates. Only fresh, independent reviewers can sign off on the resulting PR.
- Keep worktrees disjoint when running subagents in parallel so two subagents never edit the same checkout or files.
- [docs/notes/PROCESS.md](docs/notes/PROCESS.md) has the exact T3 Code `delegate_task` target configs, prompts, and
  dual PR review loop.

## Ground rules
- **Rust stable, edition 2024.** `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace` must pass before you open a PR. CI runs the same on Linux and Windows.
- **Custom where it matters.** The ML stack is ours: tensors, kernels, autograd, layers, optimizers, the detector,
  losses, assigners, NMS, metrics, augmentation and the GPU kernels. Do **not** pull in ML frameworks (candle, burn,
  tch, ndarray-based NN crates, ort, ...). Commodity crates are fine for commodity jobs: `image`/`zune-jpeg`
  (decoding), `wgpu` (GPU access), `rayon` (threads), `serde`/`serde_json`, `axum`/`tokio` (server), `clap` (CLI),
  `bytemuck`, `thiserror`/`anyhow`. Add a dependency only to the crate that needs it and declare it in
  `[workspace.dependencies]`.
- **Fast is a feature.** No per-element allocations in hot loops, no needless clones of tensor storage, prefer
  contiguous `&[f32]` loops the compiler can vectorise, parallelise with rayon above a size threshold. Benchmarks live
  in `crates/<crate>/benches` (plain `harness = false` binaries are fine) and PRs that touch hot paths report numbers.
- **Correct first.** Every op has tests; every differentiable op has a finite-difference gradient check; GPU kernels
  are tested against the CPU reference within a stated tolerance. Tests must be deterministic (seeded RNG) and quick:
  about a second each at most (the smallest model, a few small images, a few steps, no fixed sleeps), and each one
  there because it protects something that matters (docs/CI.md, Keeping CI fast). `#[ignore]` is for a test that
  needs what CI does not have, or a documented manual acceptance run, not for a slow one.
- **Docs as you go.** Public items get a doc comment. When you change behaviour or an interface, update the matching
  file in `docs/` in the same PR. A change that adds, moves or removes a module updates that crate's (or folder's)
  README in the same PR, and `docs/ARCHITECTURE.md` when the map or the change table no longer matches. For any
  Markdown change, run `cd site && npm run check` to verify every link, anchor, and image.
- **No god files.** A source file stays under 1000 lines, every line counted (`bash tools/file-size.sh`, which CI runs
  on every pull request; docs and data are exempt). Before a file gets there, split it by responsibility
  into a folder of modules named for what they hold (`runs.rs` → `runs/mod.rs` + `runs/queue.rs`, a route's parts in
  its folder, an integration test as `tests/api/main.rs` + topic files so it stays one binary), never by line count
  into `part2` or `misc`.
- **No secrets in the repo, ever.** Keys live outside the repo (for example under `~/.folo/`). Never print them.

## Workflow (every change is a PR)
1. Work on a branch named `<area>/<short-topic>` (e.g. `core/autograd`, `ui/run-view`, `docs/readme-polish`), in your
   own git worktree when several agents share a machine.
2. Keep PRs focused and reviewable; a big feature can be a stack of PRs.
3. Commit messages and PR titles: `area: imperative summary` (e.g. `core: add broadcasting binary ops`).
4. Always open a PR against `main` (unless the owner explicitly asks for a direct push) with a description: what, why,
   how it was tested, benchmark numbers if relevant.
5. Play-test & dual review: app-facing changes are play-tested and every PR is reviewed by **both GPT-6.2 Sol (`high`,
   fast) and Gemini 4 Neon (`high`)** in fresh, independent reviewer passes before it merges; findings are fixed or
   answered and re-reviewed until CI is green and **both** reviewers have no blocking findings (or, if Neon reports
   `NO BLOCKING FINDINGS` and you agree that Sol's only remaining points are minor/contrived edge cases, those points
   are documented in a PR comment and the PR can merge).
6. The orchestrator or a maintainer merges (squash) once CI is green and reviews are satisfied per step 5. Do not
   merge your own PR unless your task says so.
7. Rebase on `main` if you fall behind; never force-push someone else's branch.

[docs/notes/PROCESS.md](docs/notes/PROCESS.md) has the exact T3 Code subagent procedure and dual review loop.

## Tests and temp dirs
- Tests put their scratch folders (`folo-*`) under `FOLO_TEST_TMP` when it is set, else the system temp dir, and
  remove them when they finish, also when they fail (`folo_test_support::TestDir`).
  A new test that needs a folder takes a `TestDir` (or `TestFile`), and a process it spawns goes in a `ChildGuard`
  declared after that folder; `crates/folo-test-support/tests/hygiene.rs` fails on a direct `std::env::temp_dir()`.
  `bash tools/test-tmp.sh cargo test --workspace` runs the tests the way CI does and fails if they leave anything
  behind (docs/CI.md, Test temp dirs).
- Keep the default `jobs = 8` from `.cargo/config.toml`, and don't run more than one heavy build at a time from one
  agent: when several agents build on one machine, they share its cores.
- GPU test runs should be short (< 2 min) unless your task says otherwise: a GPU is often shared.

## On the maintainers' machine
These apply to agents working on the maintainers' Windows machine (an RTX 4080 SUPER and an i7-14700KF, shared by
many agents); skip them anywhere else.
- The C: drive is small. Put build output on D:: `export CARGO_TARGET_DIR=D:/folo-build/<branch-name-with-dashes>`
  (PowerShell: `$env:CARGO_TARGET_DIR="D:\folo-build\<name>"`). Delete that directory when your PR is merged.
- Keep test scratch folders off C: too: `export FOLO_TEST_TMP=D:/folo-build/test-tmp`
  (PowerShell: `$env:FOLO_TEST_TMP="D:\folo-build\test-tmp"`).
- Offloading CPU-heavy work (Linux builds, long CPU benchmarks, dataset preprocessing) to boat.dev sandboxes is
  allowed: see `docs/notes/BOAT.md`.

## Layout
Every crate has a README, and so do `crates/`, `web/`, `apps/desktop/`, `design/`, `examples/`, `bench/`, `tools/`,
`scripts/`, `site/` and `docs/`; `crates/README.md` gives the crates' dependency edges and rules.
```
crates/              the root cargo workspace (members = crates/*), engine at the bottom, services on top
crates/folo-core     tensors, dtypes, shapes, CPU kernels, autograd tape, the Backend trait
crates/folo-gpu      wgpu device, buffer pool, WGSL kernels; implements the core Backend trait
crates/folo-nn       modules (Conv2d, BatchNorm2d, ...), init, optimizers, LR schedules, .folo weight files
crates/folo-data     image IO, YOLO/COCO dataset formats, augmentation, batching data loader, synthetic datasets
crates/folo-vision   FOLO detector (n/s/m/l/x), loss, task-aligned assigner, box ops, NMS, mAP, trainer, predictor,
                     val, ONNX export
crates/folo-api      serde types of docs/API.md, shared by folo-vision, the service crates, the CLI and FOLO Desktop
crates/folo-server   axum HTTP + SSE API used by Studio and by agents: the Store, the run queue, labeling, cloud
                     runs, benchmarks; serves the built web app; docs/SERVER.md
crates/folo-client   blocking HTTP client of docs/API.md: `folo mcp --server`, cloud workers; transfers in parts
crates/folo-cloud    cloud compute providers behind one trait (RunPod, a remote FOLO server), docs/CLOUD.md
crates/folo-bench    vision benchmarks, docs/BENCH.md: stress conditions, plans, every number of an entry's score
crates/folo-mcp      `folo mcp`: the MCP server (rmcp, stdio) over the server's Store, embedded or proxying folo serve
crates/folo-cli      the `folo` binary (serve / describe / doctor / train / stop / val / predict / export / bench /
                     dataset / weights / cloud / mcp), docs/CLI.md
crates/folo-wasm     FOLO detectors in the browser (wasm-bindgen; WebGPU or the wasm CPU), docs/WASM.md
crates/folo-test-support  test-only helpers (a dev-dependency): TestDir / TestFile / ChildGuard, FOLO_TEST_TMP
web/                 FOLO Studio (TypeScript + Vite on fw, our own UI framework in web/framework; custom design system, no UI kit)
apps/desktop/        FOLO Desktop (Rust, its own cargo workspace: the app and ui/ = folo-ui, its UI framework;
                     talks to folo-server over docs/API.md)
design/              the design system both apps share: tokens.json, fonts, the logo
examples/            pointer README to https://github.com/himent12/folo-examples (worked apps, PoE2 60+ Hz Co-Pilot,
                     dashcam, arena, shapes, COCO, Colab)
bench/               Python harnesses outside cargo; bench/README.md says what each folder holds:
bench/baselines/     incumbent (Ultralytics) benchmark scripts + raw results; numbers and FOLO targets in docs/BENCHMARKS.md
bench/finetune/      fine-tuning accuracy: folo-n vs yolo26n and folo-s vs yolo26s on small public datasets, one
                     pycocotools scorer
bench/...            fusion/, learn/, parity/, refine/, trainer/
tools/               CI and development helpers; tools/charts draws the charts of the README and docs
scripts/             build-wasm.sh / build-wasm.ps1 (the browser module), install.sh / install.ps1 (the release installers)
site/                the docs website, generated from docs/ and README.md
.github/             the CI workflows (docs/CI.md), the issue and pull request templates
docs/                README (the index), QUICKSTART, ARCHITECTURE, CORE, VISION, SERVER, MODEL (detector spec), API (HTTP
                     contract), CLI, MCP, FORMAT (.folo), ROADMAP, BENCHMARKS, WASM, CLOUD (training on rented or
                     remote GPUs), ...; docs/img holds the README's screenshots and charts; docs/notes holds the
                     engineering notebooks and the agents' process
```
