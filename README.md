<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="design/logo-wordmark.svg">
    <img src="design/logo-wordmark-light.svg" alt="folo" width="207" height="93">
  </picture>
</p>
<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#why-folo-the-numbers">Benchmarks</a> ·
  <a href="#world-models">World models</a> ·
  <a href="#folo-studio">Studio</a> ·
  <a href="#folo-desktop">Desktop</a> ·
  <a href="#use-folo-from-an-agent">MCP</a> ·
  <a href="#docs">Docs</a>
</p>

# Forecast Outcomes, Look Once

FOLO brings real-time object detection and world models to Rust.

Watch the red car in the [dashcam example](https://github.com/himent12/folo-examples/tree/main/omni-dashcam).
FOLO-Omni gets four starting frames and the camera car’s motion for the next two seconds, estimated
offline from the recording. Compare the recorded frames in the top row with the predictions below.

![The top row shows recorded dashcam frames every half second. Below, FOLO-Omni predicts the red car and motorcycle from the same starting scene.](docs/img/omni-dashcam/rollout-strip.webp)

- **Detect objects.** Train on YOLO, COCO or VOC data, track objects across frames with ByteTrack and export to ONNX.
- **Simulate actions.** Branch a [world model](#world-models) at any step to compare turning left with going straight.
- **Learn a policy.** [FOLO-Omni](docs/OMNI.md) predicts future boxes and frames together. Fit a controller from recorded actions and rewards.
- **Run locally.** One binary includes the CPU and GPU engines, CLI and server. Run models in the [browser](docs/WASM.md) with WebGPU or Wasm.

> **FOLO v0.1 is in development.** Interfaces can change. See the [project status](#project-status) and [roadmap](docs/ROADMAP.md).

## Why FOLO: the numbers

### Object detection

Choose **Nano** for a 1.80 MB download and the lowest latency, or **Small** for higher accuracy
in 4.93 MB. Both [`models-v2` downloads](https://github.com/himent12/folo/releases/tag/models-v2)
support prediction and fine-tuning.

The optional [`--refine-edges`](docs/notes/box-edges.md) step adjusts boxes from the same image
without a second detector pass. Each row pairs COCO AP with the [median CPU time](#prediction-latency)
measured separately for that setting.

| FOLO v2 | Edges | AP ↑ | CPU ms ↓ |
|---|---|---:|---:|
| [`folo-n`](https://github.com/himent12/folo/releases/download/models-v2/folo-n.folo) | On | 40.36 | 49.96 |
| [`folo-n`](https://github.com/himent12/folo/releases/download/models-v2/folo-n.folo) | Off | 40.14 | 49.79 |
| [`folo-s`](https://github.com/himent12/folo/releases/download/models-v2/folo-s.folo) | On | 45.73 | 154.83 |
| [`folo-s`](https://github.com/himent12/folo/releases/download/models-v2/folo-s.folo) | Off | 45.58 | 154.97 |

Run `folo weights pull folo-n` or `folo weights pull folo-s`. Add `--force` to refresh a cached file.
All four rows use SEBF and DFL-Rank at IoU 0.78. The [fused networks](docs/BENCHMARKS.md#download-size-and-computation)
have 2.36 million parameters for Nano and 8.17 million for Small.

[Compare all four detectors](docs/BENCHMARKS.md#compare-detectors) ·
[Get the interactive chart for offline use](site/README.md#compare-detectors-offline)

### Accuracy

**FOLO v2 Nano with edge refinement scored 40.36 AP** on [COCO val2017](docs/BENCHMARKS.md#one-pass-at-640-pixels),
**0.08 points above YOLO26n’s default end-to-end head** (40.28). YOLO26n’s alternative
non-maximum suppression (NMS) head scored 40.89. At Small, FOLO with refinement scored 45.73,
behind YOLO26s end-to-end (47.73) and NMS (48.50).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="docs/img/charts/accuracy-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="docs/img/charts/accuracy-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/accuracy-dark.svg">
    <img src="docs/img/charts/accuracy-light.svg" alt="COCO AP for Nano and Small. Prior FOLO scored 38.66 and 43.56. FOLO v2 scored 40.14 and 45.58, or 40.36 and 45.73 with edge refinement. YOLO26 scored 40.28 and 47.73 end-to-end, or 40.89 and 48.50 with NMS." width="800">
  </picture>
</p>

We measured average precision across IoU thresholds from 0.50 to 0.95 on all 5,000 images.
Each detector saw one 640×640 square input in FP32 at confidence 0.001.
With refinement off, v2 improved on the previous release by **1.48 AP** for Nano and **2.02 AP**
for Small. The 0.08-point lead is a measured difference on this split.
[Training data and budgets differed](docs/BENCHMARKS.md#model-provenance).

<details>
<summary>Compare accuracy with download size and computation</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="docs/img/charts/models-v2-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="docs/img/charts/models-v2-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/models-v2-dark.svg">
    <img src="docs/img/charts/models-v2-light.svg" alt="COCO AP versus download size. With edge refinement, folo-n scores 40.36 at 1.80 MB and folo-s scores 45.73 at 4.93 MB. With the default end-to-end head, YOLO26n scores 40.28 at 5.54 MB and YOLO26s scores 47.73 at 20.42 MB." width="800">
  </picture>
</p>

Small’s download is smaller than YOLO26n’s (4.93 vs 5.54 MB), but it takes 20.56 GFLOPs per pass
to YOLO26n’s 5.48. Nano takes 5.49 GFLOPs. The [packed weights](docs/FORMAT.md#training-initializers)
expand in memory. [See all model costs](docs/BENCHMARKS.md#download-size-and-computation).

</details>

### Prediction latency

We ran both predictors on the same decoded photos, one thread at a time on the
same Intel Core i7-14700KF performance core. Each bar shows the median time to resize an image, run the detector and
return boxes. The line extends to the 90th percentile (p90).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="docs/img/charts/prediction-latency-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="docs/img/charts/prediction-latency-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/prediction-latency-dark.svg">
    <img src="docs/img/charts/prediction-latency-light.svg" alt="FP32 prediction on one i7-14700KF performance core. Median and p90 in milliseconds. Nano took 49.79 and 55.35, or 49.96 and 55.05 with edges. YOLO26n took 69.05 and 74.11 with NMS, or 69.69 and 75.55 end-to-end. Small took 154.97 and 162.10, or 154.83 and 163.76 with edges. YOLO26s took 217.61 and 229.31 with NMS, or 216.83 and 226.61 end-to-end." width="800">
  </picture>
</p>

Each row covers 512 calls on 64 COCO images at confidence 0.25, batch one in FP32.
We timed FOLO in Rust and Ultralytics in Python with PyTorch, including both YOLO26 heads,
NMS and end-to-end (E2E). The [round-by-round results](docs/BENCHMARKS.md#prediction-latency) show how much the timings varied.

On an [RTX PRO 6000 Blackwell](docs/BENCHMARKS.md#gpu-results), Nano processed all
5,000 COCO validation images in **3.37 s** and Small in **6.61 s**. This separate test
used batches of 32 in FP32 with edge refinement off.

[Single-thread CPU results](docs/BENCHMARKS.md#prediction-latency) ·
[Reproduce the run](bench/baselines/README.md#matched-prediction-latency) ·
[Earlier Colab measurements](docs/notes/colab-detection.md) ·
[Training and memory](docs/BENCHMARKS.md#summary)

### Forecasting objects with FOLO-Omni

When objects disappear behind an obstacle, earlier frames help. On **Arena** with severity-3 occlusion,
`folo-omni-n` scored **0.7041 mAP@0.50** from a single frame and **0.9249** with temporal fusion.
On **Breakout** the gain was smaller, from **0.8057** to **0.8204**.

The [forecast test](docs/OMNI.md#verified-rtx-4080-super-benchmarks) gives the model the same sequence of
actions as the simulator, one step at a time. It compares predicted boxes with the simulator’s ground
truth on 24 test episodes per environment. Four steps ahead, the model scored at least
0.94 mAP@0.50 in both environments. At sixteen steps it scored 0.4713 on Arena and 0.7105 on Breakout.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="docs/img/charts/omni-forecast-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="docs/img/charts/omni-forecast-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/omni-forecast-dark.svg">
    <img src="docs/img/charts/omni-forecast-light.svg" alt="Forecast mAP at IoU 0.50 for 1, 2, 4, 8 and 16 steps ahead. Arena scores 0.9918, 0.9851, 0.9518, 0.7519 and 0.4713. Breakout scores 0.9377, 0.9235, 0.9400, 0.7157 and 0.7105." width="800">
  </picture>
</p>

### Learning to steer

In the **Drive simulator**, a controller trained on 256 random episodes earned a mean return of **−2.260**.
Using 61 of those episodes and up to 195 trials to test steering commands raised the mean to **6.534**.
The shorter replay alone scored −2.184. The [steering experiment](docs/OMNI.md#learning-to-steer-from-simulator-rewards)
used the same 256 held-out starts for all six combinations of three frozen Nano models and two policy seeds.

## World models

A world model takes recent frames and an action and predicts the next frame. In Studio you can pause at
a turn, fork the simulation and try two routes from the same state. On the GPU, creating a branch shares
the existing state without copying its tensors.

![Studio compares two action sequences from one starting state in the World Models playground.](docs/img/studio-world-playground.webp)

### Rollout speed

On an RTX 4080 SUPER, `folo-world-n` advanced a single 64×64 simulation at **968.4 frames/s** with
one FP16 Euler step per frame. With three steps per frame it reached **320.1 frames/s**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="docs/img/charts/world-rollout-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="docs/img/charts/world-rollout-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/world-rollout-dark.svg">
    <img src="docs/img/charts/world-rollout-light.svg" alt="Frames per second with FP16 and FP32 on an RTX 4080 SUPER. Euler with one step reached 968.4 and 890.6, three steps reached 320.1 and 313.6, and midpoint with two steps reached 240.6 and 235.3." width="800">
  </picture>
</p>

The [December 2026 measurements](docs/WORLD.md#december-2026-rollout-measurements) are medians of three
runs with batch 1, cached GPU commands and seeded random weights. Frames stay on the GPU, so these
numbers exclude copying frames to the CPU and displaying them.

<details>
<summary>Latent models and diffusion transformers</summary>

The [earlier RTX 4080 SUPER benchmarks](docs/WORLD.md#benchmarks-rtx-4080-super) also cover diffusion
transformers (`folo-dit-n`) and latent models. The latter work at 32×32 and include the time to decode
a 256×256 image with `WorldVae`.

| Model · one Euler step | Output | FP32 | FP16 |
|---|---:|---:|---:|
| `folo-world-n` · latent + PixelShuffle | 256×256 | 3.227 ms | 3.235 ms |
| `folo-dit-n` · pixels | 64×64 | 1.659 ms | 1.685 ms |
| `folo-dit-n` · latent + VAE | 256×256 | 4.195 ms | 4.362 ms |

</details>

[Model sizes](docs/WORLD.md#model-scales) · [Training recipe](docs/WORLD.md#training-recipe-worldtrainer) ·
[Run the Arena example](https://github.com/himent12/folo-examples/tree/main/world-arena)

## Quickstart

### Install

Build with stable Rust on Linux, Windows or macOS. For Studio, install Node.js and npm too.

```sh
git clone https://github.com/himent12/folo
cd folo
npm --prefix web ci
npm --prefix web run build
cargo install --path crates/folo-cli --features embed-web
folo doctor
```

For just the CLI and API, skip both npm commands and omit `--features embed-web`.
For [in-browser inference](docs/WASM.md), build `folo-wasm` before running the Studio build.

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

### Detect objects in a photo

Replace `photo.jpg` with a local image. The first command downloads [COCO weights](docs/CLI.md#weights).
The second prints the boxes and saves an annotated copy in `predictions/`.

```sh
folo weights pull folo-s
folo predict --model folo-s photo.jpg --save predictions
```

### Train a detector

Generate 1,000 images of coloured shapes, train a nano detector and inspect its predictions on the validation set.

```sh
folo dataset synth datasets/shapes --images 1000 --imgsz 320
folo train --data datasets/shapes --model folo-n --imgsz 320 --epochs 30
folo predict --model runs/shapes-n/weights/best.folo datasets/shapes/images/val --save runs/shapes-n/pred
```

The [reference run](docs/QUICKSTART.md#2-a-first-model-on-synthetic-data) took 83 seconds on an RTX 4080 SUPER
and reached 0.955 mAP@0.50. To use your own images, follow the [fine-tuning guide](docs/QUICKSTART.md#5-fine-tune).

### Simulate an episode

Train on synthetic Arena episodes, evaluate eight steps ahead and save a filmstrip to `strip.png`.

```sh
folo world synth --env arena --out datasets/arena --episodes 32 --steps 32 --size 64
folo world train --data datasets/arena --scale folo-world-n --epochs 20 --out runs/arena-world
folo world eval --model runs/arena-world/weights/best.folo --env arena --horizon 8
folo world rollout --model runs/arena-world/weights/best.folo --env arena --actions up,right,down --out strip.png
```

For detection and simulation together, follow the [FOLO-Omni walkthrough](docs/OMNI.md#cli-quickstart-folo-omni).
It covers joint training, action planning and evaluation.

### Launch Studio

```sh
folo serve --mock
```

Open [127.0.0.1:7878](http://127.0.0.1:7878) for demo data. To use the COCO weights you downloaded, run
`folo serve` without `--mock`. [Add your own checkpoints](docs/QUICKSTART.md#7-folo-studio) to try them in the Playground.

## FOLO Studio

Watch training as it happens. Studio plots loss, throughput and validation scores as each run progresses.
Compare two runs, inspect errors by class and export the model you want to keep.

![Studio shows a running training job with live performance charts.](docs/img/studio-run-live.webp)

- [Label images](docs/LABELING.md) with Claude Code, Codex or Antigravity and review the boxes before training.
- [Train remotely](docs/CLOUD.md) or on your own machine on RunPod, Google Colab (including GPU swarms), Google Cloud Compute Engine (with Spot VMs), or a remote FOLO server, including NVIDIA Blackwell GPUs and automatic preemption resume.
- [Stress-test a model](docs/BENCH.md) under 12 conditions, including blur, low light and occlusion.
- Try a photo, video or live camera in the Playground. Run inference on the server or [in your browser](docs/WASM.md).

![Studio’s detection playground displays predicted boxes and class scores.](docs/img/studio-playground.webp)

[Studio development guide](web/README.md)

## FOLO Desktop

Desktop connects to the same server as Studio. Its native Rust interface draws on the CPU, leaving the GPU
available for training and inference. Inspect datasets, compare models and step through simulations offline.

```sh
cd apps/desktop
cargo run --release -- --mock
```

![FOLO Desktop shows training metrics and validation results for a live run.](docs/img/desktop-run-live.webp)

<details>
<summary>World models in Desktop</summary>

![The Desktop world playground with a simulated episode.](docs/img/desktop-world.webp)

</details>

[Desktop setup and shortcuts](apps/desktop/README.md) · [How the native renderer works](apps/desktop/ui/README.md)

## Use FOLO from an agent

`folo mcp` exposes 57 [Model Context Protocol](https://modelcontextprotocol.io) tools over stdio. An agent can
label a dataset, launch a training run, inspect failed predictions or try several actions from the same world state.
Register FOLO with the command for your client.

```sh
claude mcp add folo -- folo mcp   # Claude Code
codex mcp add folo -- folo mcp    # Codex
agy mcp add folo -- folo mcp      # Antigravity
```

For scripts, add `--json` to get one JSON record per line on stdout. Progress goes to stderr.
Use `folo describe --json` to discover the CLI and MCP schemas.

```sh
folo val --model runs/shapes-n/weights/best.folo --data datasets/shapes --diagnostics --json
folo world bench --model runs/arena-world/weights/best.folo --envs arena --json
```

[Agent cookbook](docs/AGENT_COOKBOOK.md) · [MCP reference](docs/MCP.md) · [CLI exit codes](docs/CLI.md#exit-codes) · [llms.txt](llms.txt)

## Architecture at a glance

FOLO implements tensors, autograd, training loops and CPU kernels in Rust, with GPU kernels in WGSL.
It runs without Python or CUDA. The [architecture guide](docs/ARCHITECTURE.md) maps each feature to
its source files. The [crate map](crates/README.md) shows the dependencies.

| Layer | Where to start |
|---|---|
| Interfaces | [CLI](docs/CLI.md), [Python SDK](docs/PYTHON.md), [C ABI](docs/FFI.md), [MCP](docs/MCP.md), [Studio](web/README.md) and [Desktop](apps/desktop/README.md) |
| Services | [HTTP and SSE](docs/API.md), [run queue](docs/SERVER.md), [cloud](docs/CLOUD.md) and [benchmarks](docs/BENCH.md) |
| Models | [Detection](docs/VISION.md), [world simulation](docs/WORLD.md) and [Omni](docs/OMNI.md) |
| Engine | [Tensors and autograd](docs/CORE.md), [GPU kernels](docs/GPU.md), [layers](docs/NN.md) and [data](docs/DATA.md) |

<details>
<summary>Repository layout (every folder's README)</summary>

| folder | what is there |
|---|---|
| [crates/](crates/README.md) | Root cargo workspace: engine and services, with a README per crate |
| [python/](python/README.md) | Native Python 3.9–3.13 SDK (`folo`) over `folo-ffi` (`ctypes`, zero required deps, optional zero-copy NumPy & Pillow) |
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

FOLO is at **v0.1**. You can train detectors and world models locally, run pixel or latent simulations,
and [fit a controller directly from detector outputs](docs/OMNI.md#control-directly-from-a-folo-detector).
The [Omni CLI](docs/CLI.md#unified-vision-world-models-folo-omni) supports both replay fitting and policy training.

- Local training supports both detector generations (`folo-*` and `folo2-*`). `folo train --cloud` currently supports v1 detectors (`folo-n..folo-x`); `folo-server` cloud workers gate `folo2-*` runs via `FEATURE_FOLO2_ARCH` ([docs/CLOUD.md](docs/CLOUD.md)).
- The [COCO comparison](#accuracy) uses different training budgets. An equal-budget full-COCO comparison remains open.
- [Export a leaderboard chart](docs/BENCH.md#export-a-leaderboard-chart) for your own images in Studio or from
  `folo bench show --json`.
- Use the [matched predictor benchmark](bench/baselines/README.md#matched-prediction-latency) or
  [Cargo benchmarks](docs/BENCHMARKS.md#running-folos-own-benches) to measure speed.
  `folo bench`, `folo world bench` and `folo omni bench` evaluate models.

[Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Release builds](docs/RELEASE.md)

## Docs

Start with the [documentation index](docs/README.md) or pick a worked example from
[shapes](https://github.com/himent12/folo-examples/tree/main/shapes),
[COCO](https://github.com/himent12/folo-examples/tree/main/coco),
[Omni Arena](https://github.com/himent12/folo-examples/tree/main/omni-arena) or
[dashcam](https://github.com/himent12/folo-examples/tree/main/omni-dashcam).
You can also [run the docs site locally](site/README.md).

<details>
<summary>All documentation</summary>

| doc | what it covers |
|---|---|
| [QUICKSTART](docs/QUICKSTART.md) | Walkthrough: your own data, fine-tuning, export, in-browser inference |
| [CLI](docs/CLI.md) | Every `folo` command, `--json`, exit codes, dataset and world-model tools |
| [LABELING](docs/LABELING.md) | Unlabeled images to a dataset with Claude Code, Codex or Antigravity |
| [BENCH](docs/BENCH.md) | Vision benchmarks from your own images: conditions, 5-axis scoring, loops |
| [CLOUD](docs/CLOUD.md) | Training on RunPod, Google Colab (with GPU swarms), Google Cloud Compute Engine (with Spot VMs), or remote FOLO servers, including Blackwell GPUs and preemption auto-resume |
| [AGENT_COOKBOOK](docs/AGENT_COOKBOOK.md) | Recipes for agents as MCP tool calls and `--json` commands |
| [MCP](docs/MCP.md) | The `folo mcp` contract: 57 tools, resources, prompts, errors |
| [API](docs/API.md) | The HTTP + SSE API behind Studio and Desktop |
| [SERVER](docs/SERVER.md) | Inside `folo-server`: router, Store, and background services |
| [BENCHMARKS](docs/BENCHMARKS.md) | FOLO and YOLO26 on COCO, matched prediction times, model sizes and training results |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Repository map: crates, execution flows, where to change what |
| [MODEL](docs/MODEL.md) | Detector architecture, losses, and training recipe (normative spec) |
| [VISION](docs/VISION.md) | Tour of `folo-vision`: models, loss, assigner, trainer, predictor |
| [WORLD](docs/WORLD.md) | Flow-matching world models (`folo-world`), ODE rollout engine, trainer, benchmarks |
| [OMNI](docs/OMNI.md) | Unified Vision + World models (`folo-omni`), bidirectional bridges, Object-Aware MPC, benchmarks |
| [DATA](docs/DATA.md) | Dataset formats, augmentation, curation, and the data loader |
| [WASM](docs/WASM.md) | FOLO in the browser: build, JS API, WebGPU & SIMD128 performance |
| [FFI](docs/FFI.md) | Native C99/C++ ABI shared library (`folo-ffi`): inference, profiling, ByteTrack, export |
| [PYTHON](docs/PYTHON.md) | Native Python SDK (`python/folo`): zero-dep `ctypes` binding over `folo-ffi`, optional NumPy/Pillow interop |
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
