<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="design/logo-wordmark.svg">
    <img src="design/logo-wordmark-light.svg" alt="folo" width="207" height="93">
  </picture>
</p>

# FOLO

**Forecast Outcomes, Look Once.** A from-scratch, real-time vision and world-model framework in Rust: detect objects in
one pass and simulate interactive, action-conditioned futures from one native binary — with custom tensors, autograd,
CPU/WGSL GPU kernels, Studio, Desktop, browser WebGPU/Wasm, and first-class agent tooling.

- **One native binary, zero Python or CUDA.** Custom Rust engine and `wgpu`/WGSL shaders run on Vulkan, DX12, Metal,
  AVX2/AVX-VNNI/AVX-512 VNNI CPUs (including INT8), or WebGPU/Wasm in the browser (~14 ms on WebGPU for `folo-n` at
  640×640 in Chrome).
- **Real-time object detection.** Curate and agent-label YOLO/COCO/VOC datasets, train `folo` and `folo2` detectors
  (`folo-vision`) locally (or v1 `folo` detectors on YOLO/COCO datasets on cloud GPUs with RunPod spot auto-resume),
  evaluate with pycocotools-exact mAP and 5-axis vision benchmarks, run f32, GPU f16/tensor-core, or CPU INT8 inference
  with SAHI tiling, TTA, and ByteTrack, or export `.folo` and ONNX weights.
- **Interactive world models.** Train action-conditioned Rectified Flow world models (`folo-world-n/s/m`) with symlog
  reward/done heads, roll out at up to 856 FPS on an RTX 4080 SUPER via recorded GPU `ForwardPlans` (cached discrete
  actions, device-resident steps; or run in-browser via WebGPU/Wasm), fork counterfactual futures in O(1), and grade on
  the 4-axis world benchmark suite.
- **Unified Vision + World (`FOLO-Omni`).** Combine real-time object detection and action-conditioned Rectified Flow
  dynamics in one pure-GroupNorm model (`folo-omni-n/s/m`, SiLU perception + GELU AdaGN dynamics), adding
  zero-pixel-re-encode anticipatory box decoding, streaming temporal occlusion recovery (`+0.1283` mAP@0.50 on
  `arena`), and Object-Aware GPU MPC planning (`OmniPlanner`: `+3.062` vs `+1.000` standalone reward-only
  `WorldPlanner` on `arena`, 100% survival on `breakout`), natively (`folo omni`) or in the browser (`FoloOmni`;
  [docs/OMNI.md](docs/OMNI.md)).
- **Built for humans and agents.** Work through FOLO Studio (`folo serve`), FOLO Desktop (native CPU-rendered
  `folo-ui`), `--json` CLI commands with stable exit codes (`folo describe --json`), or `folo mcp` (54 tools covering
  detection, labeling, cloud, vision benchmarks, and interactive world sessions/rollouts).

> **Status: early (v0.1).** Trains detectors (with published COCO weights: `folo weights pull folo2-s-plus-coco` /
> `folo-n-coco-v6`) and action-conditioned flow world models on native CPU/GPU, and runs detector inference and
> interactive world rollouts natively or in the browser via WebGPU/Wasm. Faster than Ultralytics YOLO26 on every
> measured row and matches or beats `yolo26s` on all four small-dataset fine-tuning benchmarks; COCO accuracy is closing
> fast on COCO-only data, and interfaces may still change. See [Project status](#project-status).

**[Benchmarks](#why-folo-the-numbers)** · **[World models](#world-models)** · **[Quickstart](#quickstart)** ·
**[Studio](#folo-studio)** · **[Desktop](#folo-desktop)** · **[Agents & MCP](#use-folo-from-an-agent)** ·
**[Docs](#docs)**

## Why FOLO: the numbers

`folo-n` vs Ultralytics **yolo26n** (8.4.198, torch 2.11 + CUDA 12.8) on one machine (RTX 4080 SUPER, i7-14700KF) at
640×640, against each `yolo26n` row's fastest configuration (`folo-s` also beats `yolo26s` on every measured row). Full
method, `folo-s` numbers, and raw data: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/speed-dark.svg">
    <img src="docs/img/charts/speed-light.svg" alt="Speed and memory, folo-n against yolo26n at 640x640. Batch-1 latency (GPU on 0-7 ms scale, CPU on 0-25 ms scale): GPU forward 1.09 vs 4.95 ms (4.5x), GPU end to end 1.60 vs 6.92 ms (4.3x), CPU forward 12.7 vs 22.8 ms (1.8x), CPU end to end 13.6 vs 24.8 ms (1.8x). Batch-16 GPU inference: forward f32 2081 vs 1454 img/s (1.4x), forward f16 4159 vs 2370 img/s (1.8x), end to end f16 2428 vs 615 img/s (3.9x). Batch-16 training: step f32 380 vs 202 img/s (1.9x), step AMP 594 vs 252 img/s (2.4x), whole trainer f32 388 vs 199 img/s (1.9x), whole trainer AMP 613 vs 224 img/s (2.7x). Peak GPU memory: 3467 vs 4517 MiB in f32 (-23%), 2022 vs 2646 MiB in AMP (-24%)." width="840">
  </picture>
</p>

<details>
<summary>Full detection benchmark table and measurement notes</summary>

| metric (640×640) | folo-n | yolo26n (best config) | ratio |
|---|---:|---:|---|
| GPU forward, batch 1, f32 (median) | **1.09 ms** | 4.95 ms (6.04 ms default) | **4.5×** faster |
| GPU end to end, batch 1 (decoded image → boxes) | **1.60 ms** | 6.92 ms | **4.3×** faster |
| CPU forward, batch 1, f32 | **12.7 ms** (28 threads) | 22.8 ms (8 threads) | **1.8×** faster |
| CPU end to end, batch 1 | **13.6 ms** (28 threads) | 24.8 ms | **1.8×** faster |
| GPU forward, batch 16, f32 | **2081 img/s** | 1454 img/s (TF32) | **1.4×** faster |
| GPU forward, batch 16, f16 (tensor cores) | **4159 img/s** | 2370 img/s (fp16) | **1.8×** faster |
| GPU end to end, batch 16, f16 (tensor cores) | **2428 img/s** | 615 img/s (fp16) | **3.9×** faster |
| Training step, batch 16 (f32 / AMP) | **380** / **594 img/s** | 202 (TF32) / 252 img/s | **1.9× / 2.4×** faster |
| Whole trainer, sustained (mosaic, 8 workers) | **388** / **613 img/s** | 199 / 224 img/s | **1.9× / 2.7×** faster |
| Training step peak GPU memory, batch 16 | **3467** / **2022 MiB** | 4517 / 2646 MiB | **23% / 24%** less |

FOLO computes in strict f32 unless a row notes f16/AMP (~19% more FLOPs than `yolo26n`: 6.54 vs 5.5 GFLOPs). FOLO rows
are medians of alternated runs on `main` (2026-11-12/13; end-to-end rows on published COCO weights); `yolo26n` was
measured 2026-11-07. GPU batch-1 latency warms up 25 forward / 10 end-to-end calls on both sides, then FOLO keeps
warming until 1 s elapses ([method](docs/BENCHMARKS.md#method)).

</details>

### Accuracy

Trained from random weights on COCO alone (no Objects365 or external pretraining), **`folo-n-coco-v6`** (`2.62M`
params, 208 cumulative epochs with BCKD + GT-verified DFL distillation) reaches **0.383** val2017 AP (**0.392** with
opt-in `--fusion sebf --score dfl-cgr-diou --iou 0.78 --max-det 1000`), and **`folo2-s-plus-coco`** (`8.11M` fused
params — 15% smaller than `yolo26s`, 140 epochs from scratch) reaches **0.430** val2017 AP (**0.438** with
`SEBF + DFL-CGR-DIoU`). Out of the box on four small-dataset fine-tuning benchmarks (3-seed pycocotools means, 640 px,
100 epochs, AMP, against the archived A40 `yolo26s` baselines), `folo-s` averages **+0.018** AP (non-overlapping wins on
three datasets, level at `+0.004` on medical pills) and `folo2-s-plus-coco` averages **+0.016** AP with higher mean AP
on all four ([examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md),
[bench/finetune](bench/finetune/README.md)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/accuracy-dark.svg">
    <img src="docs/img/charts/accuracy-light.svg" alt="Accuracy, FOLO against YOLO26 (AP@[.5:.95], pycocotools, 0 to 1 shared scale). COCO val2017 (not like for like): folo-n v6 0.383 vs yolo26n 0.409 (-0.026; 0.392 with SEBF + DFL-CGR-DIoU), folo2-s plus 0.430 vs yolo26s 0.486 (-0.056; 0.438 with SEBF + DFL-CGR-DIoU, 8.1M fused). Fine-tuned on small datasets (folo-s vs archived A40 yolo26s, 3-seed mean): Blood cells 0.631 vs 0.621 (+0.010), Brain tumours 0.417 vs 0.367 (+0.051), Signatures 0.987 vs 0.980 (+0.007), Medical pills 0.809 vs 0.805 (level)." width="840">
  </picture>
</p>

<details>
<summary>Published COCO val2017 &amp; 3-seed small-dataset fine-tuning tables</summary>

| published weights (`folo weights pull ...`) | fused params | COCO val2017 AP (B0) | B0 AP50 / AP75 | `SEBF + DFL-CGR(-DIoU)` AP | training |
|---|---:|---:|---:|---:|---|
| **`folo-n-coco-v6`** (`weights-v7`) | 2.62 M | **0.383** | 0.541 / 0.412 | **0.392** (`dfl-cgr-diou`) | v5 + 80 ep cosine, BCKD + GT-verify |
| **`folo2-s-plus-coco`** (`weights-v7`) | **8.11 M** | **0.430** | 0.603 / 0.466 | **0.438** (`dfl-cgr-diou`) | 140 ep from scratch (SPD + FullPAD + RepConv) |
| `folo-n-coco-v5` (`weights-v6`) | 2.62 M | 0.370 | 0.525 / 0.400 | 0.378 (`dfl-cgr`) | 128 ep (96 distilled from `folo-s-coco`) |
| `folo-s-coco` (`weights-v3`) | 9.44 M | 0.416 | 0.580 / 0.452 | 0.423 (`dfl-cgr`) | 56 ep from scratch |

| small dataset (3-seed mean AP, pycocotools; YOLO26 = archived A40 baselines) | `yolo26s` | `folo-s` (default) | `folo2-s-plus-coco` | `yolo26n` | `folo-n` (`v5` / `v6`) |
|---|---:|---:|---:|---:|---:|
| Blood cells — BCCD (test) | 0.621 | **0.631** (+0.010) | **0.625** (+0.004) | 0.626 | **0.631** / 0.622 |
| Brain tumours — MRI (val) | 0.367 | **0.417** (+0.051) | **0.421** (+0.054) | 0.436 | 0.394 / 0.419 |
| Signatures (val) | 0.980 | **0.987** (+0.007) | 0.980 (+0.0003, level) | 0.982 | **0.986** / **0.987** |
| Medical pills (val) | 0.805 | **0.809** (+0.004, level) | **0.811** (+0.005) | 0.803 | **0.807** / **0.806** |

</details>

## World models

![FOLO Studio: interactive World Models Playground with Counterfactual Branching](docs/img/studio-world-playground.webp)

`folo-world` brings from-scratch, action-conditioned **Rectified Flow** world models to the same Rust + WGSL engine
(`FlowWorldModel`: 4-level AdaGN UNet with 2-D RoPE QK-RMSNorm bottleneck attention, discrete or continuous action
encoders, and optional symlog reward & done heads):

- **Zero-upload GPU rollouts (discrete actions).** `RolloutEngine` caches discrete actions on device and compiles
  multi-step ODE integration (`Euler`, `Midpoint`, `Heun`) plus context-window shifting into one cached GPU command list
  (`ForwardPlans::run_many`) — reaching **856.4 FPS** (**1.168 ms / step**) for `folo-world-n` (7.98M params, 64×64,
  device-resident steps without host frame readback) on an RTX 4080 SUPER; continuous actions upload their vector each
  step.
- **O(1) counterfactual branching.** Fork and restore immutable device-resident rollout states with zero GPU copies to
  compare candidate action sequences side by side in Studio, Desktop, `folo-world`'s `RolloutEngine` API, or `folo mcp`'s
  `world_rollout` MPC lookahead (`folo world rollout` renders single-sequence PNG filmstrips from the CLI).
- **Complete workflow, native & browser.** Generate deterministic `.fep` episode shards from built-in zero-`libm`
  environments (`arena`, `breakout`, `drive`) or your own recordings, train with WSD + `PC-PEMA` (with optional GPU AMP
  and bit-exact `.folo` `TaskKind::World` resume on CPU), grade on the 4-axis `folo-bench::world` suite via
  `folo world bench` or Rust, and run interactively in the browser via `folo-wasm` (`FoloWorld` on WebGPU or SIMD128 CPU).

| `folo-world-n` @ 64×64, RTX 4080 SUPER (`ForwardPlans`, cached discrete actions, device-resident) | ms / step | interactive FPS |
|---|---:|---:|
| F32 · 1-step Euler | **1.168 ms** | **856.4 FPS** |
| F16 · 1-step Euler | **1.291 ms** | **774.4 FPS** |
| F32 · 3-step Euler | **3.420 ms** | **292.4 FPS** |
| F32 · 2-step Midpoint | **4.646 ms** | **215.2 FPS** |

<details>
<summary>World model scales and links</summary>

| scale | `folo.arch` | channels | blocks/lvl | attn layers | heads | params (`64×64`, `L=4`, 9 actions) |
|---|---|---|---:|---:|---:|---:|
| `TinyTest` | `folo-world-tiny` | `[16, 32, 64, 64]` | 1 | 1 | 2 | 0.82M |
| `Nano` | `folo-world-n` | `[32, 64, 128, 256]` | 1 | 1 | 4 | 7.98M |
| `Small` | `folo-world-s` | `[64, 128, 192, 256]` | 2 | 1 | 4 | 16.27M |
| `Medium` | `folo-world-m` | `[96, 192, 256, 384]` | 2 | 2 | 6 | 35.25M |

Architecture, Rectified Flow objective, full RTX 4080 SUPER benchmarks, and CPU CI convergence gate:
[docs/WORLD.md](docs/WORLD.md) · runnable walkthrough: [examples/world-arena](https://github.com/himent12/folo-examples/blob/main/world-arena/README.md).

</details>

## Quickstart

### Install

Build from source on Linux, Windows, or macOS (requires Rust stable; `cargo folo` is a workspace alias for
`cargo run --release -p folo-cli --`):

```sh
git clone https://github.com/himent12/folo && cd folo
npm --prefix web ci && npm --prefix web run build          # build Studio once
cargo install --path crates/folo-cli --features embed-web  # or omit --features embed-web for CLI/API only
```

For in-browser WebGPU/Wasm detection and world rollouts in Studio, build `folo-wasm` before `npm --prefix web run build`
(`scripts/build-wasm.sh` / `scripts/build-wasm.ps1`, see [docs/WASM.md](docs/WASM.md)).

<details>
<summary>Prebuilt release installers (when a binary release is published on Releases)</summary>

Once a tagged binary release is published as `latest` on [Releases](https://github.com/himent12/folo/releases)
([docs/RELEASE.md](docs/RELEASE.md)), prebuilt `x86_64` binaries for Linux (glibc 2.35+) and Windows embed Studio out
of the box:

```sh
# Linux (~/.local/bin)
curl -fsSL https://github.com/himent12/folo/releases/latest/download/install.sh | sh
```

```powershell
# Windows (adds to PATH; save and pass -Desktop to also install FOLO Desktop)
irm https://github.com/himent12/folo/releases/latest/download/install.ps1 | iex
```

</details>

### Detect: train and predict in 4 commands

```sh
folo doctor                                                               # check GPU/SIMD readiness
folo dataset synth datasets/shapes --images 1000 --imgsz 320              # synthetic YOLO dataset (~1 s)
folo train --data datasets/shapes --model folo-n --imgsz 320 --epochs 30  # ~83 s on RTX 4080 SUPER (mAP50 0.955)
folo predict --model runs/shapes-n/weights/best.folo datasets/shapes/images/val --save runs/shapes-n/pred
```

### Simulate: train and roll out a world model in 4 commands

```sh
folo world synth --env arena --out datasets/arena --episodes 32 --steps 32 --size 64
folo world train --data datasets/arena --scale folo-world-n --epochs 20 --out runs/arena-world
folo world eval --model runs/arena-world/weights/best.folo --env arena --horizon 8
folo world rollout --model runs/arena-world/weights/best.folo --env arena --actions up,right,down --out strip.png
```

Or run the zero-download CPU walkthrough in ~5 s from [`folo-examples`](https://github.com/himent12/folo-examples): `cargo run --release --bin world-arena`.

### Launch Studio

Start the web UI with demo data (or copy `runs/shapes-n/weights/best.folo` into `<data dir>/models/` and
`runs/arena-world/weights/best.folo` into `<data dir>/world/models/`, default under `~/.folo/`, then run `folo serve`
without `--mock` to test your trained models in Studio):

```sh
folo serve --mock   # serves FOLO Studio at http://127.0.0.1:7878 (open in your browser)
```

See **[docs/QUICKSTART.md](docs/QUICKSTART.md)** for custom YOLO/COCO/VOC folders, fine-tuning from COCO weights
(`folo weights pull folo2-s-plus-coco` or `folo-n-coco-v6`), ONNX/INT8 export, and in-browser inference.

## FOLO Studio

![FOLO Studio: a live training run](docs/img/studio-run-live.webp)

`folo serve` hosts Studio at `http://127.0.0.1:7878` (built on `fw`, FOLO's own zero-VDOM TypeScript framework and
design system):
- **Datasets & Labeling** — inspect YOLO/COCO/VOC datasets, audit duplicates/leakage, generate CLI commands to
  filter/merge/export, or label raw images with Claude Code, Codex, or Antigravity ([docs/LABELING.md](docs/LABELING.md)).
- **Runs** — launch, compare, queue, stop, or resume runs with live SSE charts and validation grids, locally, on remote
  FOLO servers, or on RunPod with automatic spot-preemption checkpoint recovery ([docs/CLOUD.md](docs/CLOUD.md)).
- **Models** — inspect per-class PR curves, calibrated F1 thresholds, and confusion matrices; export `.folo` or ONNX.
- **Benchmarks** — freeze labeled images into 5-axis vision benchmarks across 12 stress conditions, inspect worst
  errors, compare entries head-to-head, and run self-improvement loops ([docs/BENCH.md](docs/BENCH.md)).
- **Playground** — test images, video, or live camera on the server or in-browser via WebGPU/Wasm
  ([docs/WASM.md](docs/WASM.md)), with A/B compare, per-class thresholds, and instant filtering.
- **World Models** — step interactive world models on the server or in-browser (`FoloWorld`), inspect episode datasets,
  follow flow-matching training runs, and compare counterfactual action rollouts side by side ([docs/WORLD.md](docs/WORLD.md)).

![FOLO Studio: the Detection Playground](docs/img/studio-playground.webp)

Frontend dev guide: [web/README.md](web/README.md).

## FOLO Desktop

![FOLO Desktop: a live training run](docs/img/desktop-run-live.webp)

A native Rust app on `folo-ui` sharing Studio's design system and screens (Overview, Datasets, Labeling, Runs & Compare,
Models, Benchmarks & Compare, Playground A/B & per-class thresholds, World Models, and Settings). The UI renders on the
CPU so your GPU stays 100% free for training and inference, includes a command palette and custom themes, and
auto-starts a local `folo serve` (or connect with `--server URL`, or `--mock` for demo data):

```sh
cd apps/desktop && cargo run --release -- --mock
```

![FOLO Desktop: interactive World Models Playground](docs/img/desktop-world.webp)

Lives in its own cargo workspace so engine builds stay fast ([apps/desktop/README.md](apps/desktop/README.md)).

## Use FOLO from an agent

**MCP.** `folo mcp` speaks [Model Context Protocol](https://modelcontextprotocol.io) over stdio with **54 tools**
covering datasets, curation/dedup, agent labeling, local & cloud training, evaluation, tiled/TTA inference with
calibrated thresholds, export, vision benchmarks, and interactive world models (including non-mutating counterfactual
MPC lookahead via `world_rollout`) — plus `folo://` resources and prompts.

```sh
claude mcp add folo -- folo mcp   # Claude Code
codex mcp add folo -- folo mcp    # Codex
agy mcp add folo -- folo mcp      # Antigravity
```

**CLI with `--json`.** `--json` is global: stdout emits pure JSON Lines and stderr carries progress (except `folo mcp`,
which reserves stdout for MCP, and `--help` / `--version`, which stay plain text). Errors return
`{"error":{"code","message","hint"}}` with stable exit codes (`0` ok, `1` runtime, `2` usage, `3` not found, `4`
unsupported), and `folo describe --json` dumps the full CLI and MCP schema.

```sh
folo train --data datasets/shapes --model folo-n --epochs 30 --json
folo val --model runs/shapes-n/weights/best.folo --data datasets/shapes --diagnostics --json
folo world bench --model runs/arena-world/weights/best.folo --envs arena --json
```

Guides: [docs/AGENT_COOKBOOK.md](docs/AGENT_COOKBOOK.md) · [docs/MCP.md](docs/MCP.md) · [llms.txt](llms.txt).

## Architecture at a glance

Every ML layer — tensors, autograd, CPU/WGSL kernels, layers, optimizers, detectors, flow world models, losses, assigner,
NMS, metrics, and augmentation — is written from scratch in Rust; commodity crates handle IO and serving (`wgpu`,
`rayon`, `serde`, `axum`, `clap`). Each row depends only on rows below it:

```text
 FOLO Studio (web/)   FOLO Desktop (apps/desktop/)     the apps: HTTP + SSE to folo-server (docs/API.md)
 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
 folo-cli      the `folo` binary: train, val, predict, export, quantize, bench, label, world, omni, serve, mcp, cloud
 folo-mcp      `folo mcp`: 54-tool MCP server over stdio (embedded or proxying `folo serve`)
 folo-server   axum HTTP + SSE: datasets, runs queue, models, labeling, cloud, benchmarks, /api/world; Studio
 folo-bench    vision, world & omni benchmarks   folo-cloud  RunPod, remote servers   folo-wasm  WebGPU / Wasm
 folo-client   blocking HTTP client with chunked resumable transfers
 folo-omni     unified Vision + World models (folo-omni-n/s/m), temporal fusion, Object-Aware GPU MPC
 folo-vision   detectors (folo / folo2), loss, assigner, NMS/fusion, tracking, mAP, trainer, predictor, ONNX
 folo-world    action-conditioned flow world models (folo-world-n/s/m), ODE rollout engine, trainer, evaluator
 folo-nn       layers, optimizers      folo-data     datasets, episodes, augment   folo-gpu    wgpu, WGSL
 folo-core     tensors, autograd, CPU/SIMD/INT8 kernels, Backend trait             folo-api    shared wire types
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (including **"Where do I change ...?"**) and
[crates/README.md](crates/README.md).

<details>
<summary>Repository layout (every folder's README)</summary>

| folder | what is there |
|---|---|
| [crates/](crates/README.md) | Root cargo workspace: engine and services, with a README per crate |
| [web/](web/README.md) | FOLO Studio (TypeScript + Vite) and `web/framework/` (`fw`, custom UI framework) |
| [apps/desktop/](apps/desktop/README.md) | FOLO Desktop and `folo-ui` (`ui/`), custom native CPU-rendered UI framework |
| [design/](design/README.md) | Shared design tokens, fonts, themes, contrast checks, and logos |
| [docs/](docs/README.md) | User guides, specs, and `docs/notes/` engineering notebooks |
| [examples/](examples/README.md) | Pointer to [`himent12/folo-examples`](https://github.com/himent12/folo-examples) (PoE2 60+ Hz Co-Pilot, dashcam, arena, shapes, COCO, Colab, external bench entry) |
| [bench/](bench/README.md) | Python harnesses: Ultralytics baselines, fine-tuning accuracy, parity |
| [tools/](tools/README.md) | CI/dev helpers and the zero-dep SVG chart generator (`tools/charts/`) |
| [scripts/](scripts/README.md) | WebAssembly build scripts and release installers |
| [site/](site/README.md) | Static documentation site generated directly from this repo's Markdown |
| [.github/](.github/) | CI workflows ([docs/CI.md](docs/CI.md)) and issue/PR templates |

</details>

## Project status

**Works today (v0.1):**
- **Detection (`folo-vision`):** `folo-n/s/m/l/x` and `folo2-n/s/m/l/x` training on CPU or GPU (`--amp`, `--batch auto`,
  `--head o2o`, `--teacher` distillation, MuSGD, bit-exact resume), GPU f16/tensor-core and CPU INT8 (`folo quantize`)
  inference, published COCO weights (`folo2-s-plus-coco` AP 0.430 / 0.438 with SEBF+DFL-CGR-DIoU, `folo-n-coco-v6` AP
  0.383 / 0.392; `folo-s` and `folo2-s-plus-coco` match or beat `yolo26s` across all four small-dataset fine-tuning
  benchmarks), YOLO/COCO/VOC curation & conversion, pycocotools-exact
  `val` with error diagnostics & per-class threshold calibration, SAHI/TTA/ByteTrack `predict`, and `.folo` / ONNX export.
- **World models (`folo-world`):** action-conditioned Rectified Flow models (`folo-world-n/s/m` + `tiny`) with ODE
  rollouts up to 856 FPS on RTX 4080 SUPER (`ForwardPlans::run_many`, cached discrete actions, device-resident steps),
  O(1) counterfactual state branching, `.fep` episode datasets & zero-`libm` environments (`arena`, `breakout`,
  `drive`), WSD + `PC-PEMA` training (with optional GPU AMP and bit-exact `.folo` `TaskKind::World` resume on CPU),
  4-axis `folo-bench::world` suite, `folo world` CLI, `/api/world/*`, in-browser `FoloWorld` (WebGPU/SIMD128), and 9 MCP
  world tools.
- **Apps & ecosystem:** FOLO Studio (`folo serve`), FOLO Desktop, `folo mcp` (54 tools), in-browser WebGPU/Wasm, agent
  labeling, cloud GPU training (v1 detectors, with RunPod spot auto-resume), vision benchmarks, and release tooling
  ([CHANGELOG.md](CHANGELOG.md)).

**Not yet:**
- COCO accuracy level with Objects365-pretrained incumbents or an equal-budget full-COCO run ([Accuracy](#accuracy));
- latent-space VAE / tokenizer codecs beyond pixel-space `PixelIdentityCodec` for high-resolution world models;
- a CLI speed-benchmark subcommand (speed numbers come from `cargo bench`, [docs/BENCHMARKS.md](docs/BENCHMARKS.md);
  `folo bench` runs vision benchmarks and `folo world bench` runs world-model quality benchmarks);
- prebuilt macOS release binaries (and published `latest` binary release artifacts).

Live checklist: [docs/ROADMAP.md](docs/ROADMAP.md).

## Docs

Browse by task in [docs/README.md](docs/README.md), try the examples ([shapes](https://github.com/himent12/folo-examples/blob/main/shapes/README.md),
[world-arena](https://github.com/himent12/folo-examples/blob/main/world-arena/README.md), [coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md)), or run the docs site locally
(`cd site && npm ci && npm run dev`).

<details>
<summary>All documentation</summary>

| doc | what it covers |
|---|---|
| [QUICKSTART](docs/QUICKSTART.md) | Walkthrough: your own data, fine-tuning, export, in-browser inference |
| [CLI](docs/CLI.md) | Every `folo` command, `--json`, exit codes, dataset and world-model tools |
| [LABELING](docs/LABELING.md) | Unlabeled images to a dataset with Claude Code, Codex or Antigravity |
| [BENCH](docs/BENCH.md) | Vision benchmarks from your own images: conditions, 5-axis scoring, loops |
| [CLOUD](docs/CLOUD.md) | Training on rented GPUs (RunPod) or remote FOLO servers with spot auto-resume |
| [AGENT_COOKBOOK](docs/AGENT_COOKBOOK.md) | Recipes for agents as MCP tool calls and `--json` commands |
| [MCP](docs/MCP.md) | The `folo mcp` contract: 54 tools, resources, prompts, errors |
| [API](docs/API.md) | The HTTP + SSE API behind Studio and Desktop |
| [SERVER](docs/SERVER.md) | Inside `folo-server`: router, Store, and background services |
| [BENCHMARKS](docs/BENCHMARKS.md) | FOLO vs Ultralytics on one machine: method, numbers, accuracy |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Repository map: crates, execution flows, where to change what |
| [MODEL](docs/MODEL.md) | Detector architecture, losses, and training recipe (normative spec) |
| [VISION](docs/VISION.md) | Tour of `folo-vision`: models, loss, assigner, trainer, predictor |
| [WORLD](docs/WORLD.md) | Flow-matching world models (`folo-world`), ODE rollout engine, trainer, benchmarks |
| [OMNI](docs/OMNI.md) | Unified Vision + World models (`folo-omni`), bidirectional bridges, Object-Aware MPC, benchmarks |
| [DATA](docs/DATA.md) | Dataset formats, augmentation, curation, and the data loader |
| [WASM](docs/WASM.md) | FOLO in the browser: build, JS API, WebGPU & SIMD128 performance |
| [CORE](docs/CORE.md) | `folo-core` in depth: tensors, CPU/SIMD/INT8 kernels, autograd |
| [GPU](docs/GPU.md) | The `wgpu` backend, buffer pool, and WGSL kernels |
| [NN](docs/NN.md) | Layers, optimizers, LR schedules, EMA, and `.folo` IO |
| [FORMAT](docs/FORMAT.md) | The `.folo` weights and checkpoint format |
| [METRICS](docs/METRICS.md) | How mAP, precision, recall, and COCOeval are computed |
| [ROADMAP](docs/ROADMAP.md) | What is done, in progress, and next |
| [RELEASE](docs/RELEASE.md) | How releases are cut, install scripts, and embedded Studio |
| [CI](docs/CI.md) | What each CI workflow runs and checks |
| [CHANGELOG](CHANGELOG.md) | What each release changed |

</details>

## Contributing & License

Issues, hardware measurements, and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md),
[SECURITY.md](SECURITY.md), and [AGENTS.md](AGENTS.md). Licensed under either [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE) at your option.
