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

On Google Colab, the `models` release detectors ([Colab benchmark](docs/notes/colab-detection.md)) took less time than the
corresponding Ultralytics predictors to turn a decoded image into boxes.
YOLO26 (with NMS) scored higher on COCO at both sizes, while the current `models-v2` `folo-n` download exceeds `yolo26n`'s default end-to-end head with edge refinement. These timings include resizing,
the model, postprocessing and returning the detections to the host.

| One image at 640×640 | `folo-n` | `yolo26n` | `folo-s` | `yolo26s` |
|---|---:|---:|---:|---:|
| T4 GPU · FP16 | 3.76 ms | 23.07 ms | 6.07 ms | 21.82 ms |
| T4 GPU · FP32 | 5.01 ms | 27.09 ms | 12.48 ms | 22.66 ms |
| Two CPU threads · FP32 | 132.29 ms | 164.80 ms | 394.65 ms | 510.56 ms |

Each time is the median of 512 predictions on 64 images at confidence 0.25.
FOLO used SEBF and DFL-Rank. YOLO26 used its NMS head.

We separately timed graph execution on the T4 with FP16 enabled in TensorRT.
Inputs and outputs stayed on the GPU. The pre-NMS one-to-many exports of Nano
and YOLO26n both took 2.12 ms. YOLO26n's end-to-end graph took 1.98 ms,
including its own box selection. [See the Colab measurements](docs/notes/colab-detection.md)
for the other heads, training, memory and the limits of these comparisons.

<details>
<summary>Earlier RTX 4080 SUPER and desktop CPU results for the original detectors</summary>

The November benchmark used the original Nano and Small architectures.
The current downloads have a narrower Nano head and a deeper Small backbone.

On an RTX 4080 SUPER, the original `folo-n` took **1.60 ms** to turn a decoded 640×640 image into boxes on the host,
including non-maximum suppression. Ultralytics `yolo26n` took **6.92 ms** on the same machine.
At batch 1, FOLO used strict FP32. The YOLO26 run allowed cuDNN to use TF32 for convolutions.
The benchmark has no strict FP32 end-to-end result for YOLO26.

| 640×640 images | `folo-n` | `yolo26n` | `folo-s` | `yolo26s` |
|---|---:|---:|---:|---:|
| GPU end to end · batch 1 · FP32 (YOLO26 allows TF32) | **1.60 ms** | 6.92 ms | **2.65 ms** | 8.59 ms |
| CPU end to end · FP32 · batch 1 | **13.6 ms** | 24.8 ms | **29.4 ms** | 51.1 ms |
| GPU end to end · FP16 · batch 16 | **2,428 img/s** | 615 img/s | **1,372 img/s** | 446 img/s |

The [November 2026 benchmarks](docs/BENCHMARKS.md#folo-targets) used trained weights and an i7-14700KF.
Both GPU batch-1 tests warmed up with ten predictions. FOLO continued warming up until a second elapsed.

[Measurement method](docs/BENCHMARKS.md#method) · [YOLO26 raw results](bench/baselines/results-rtx4080s.json)

**Training speed, memory and forward passes for the original Nano models**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/speed-dark.svg">
    <img src="docs/img/charts/speed-light.svg" alt="Speed and memory, folo-n against yolo26n at 640x640. Batch-1 latency (GPU on 0-7 ms scale, CPU on 0-25 ms scale): GPU forward 1.09 vs 4.95 ms (4.5x), GPU end to end 1.60 vs 6.92 ms (4.3x), CPU forward 12.7 vs 22.8 ms (1.8x), CPU end to end 13.6 vs 24.8 ms (1.8x). Batch-16 GPU inference: forward f32 2081 vs 1454 img/s (1.4x), forward f16 4159 vs 2370 img/s (1.8x), end to end f16 2428 vs 615 img/s (3.9x). Batch-16 training: step f32 380 vs 202 img/s (1.9x), step AMP 594 vs 252 img/s (2.4x), whole trainer f32 388 vs 199 img/s (1.9x), whole trainer AMP 613 vs 224 img/s (2.7x). Peak GPU memory: 3467 vs 4517 MiB in f32 (-23%), 2022 vs 2646 MiB in AMP (-24%)." width="840">
  </picture>
</p>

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

FOLO used strict FP32 unless marked FP16 or AMP. The baseline used Ultralytics 8.4.198, PyTorch 2.11 and
CUDA 12.8, with the fastest configuration tested for each row. Forward passes skip preprocessing and box
decoding. For GPU batch-1 forward passes the initial warm-up was 25 calls on both sides, with the same
one-second minimum for FOLO.

</details>

### Accuracy

[Download the COCO detectors](https://github.com/himent12/folo/releases/tag/models-v2)
with `folo weights pull folo-n` or `folo weights pull folo-s` (add `--force` to refresh an existing cache). Each download includes the
weights for prediction and fine-tuning. Choose Nano for the smaller network or Small
for higher accuracy.

| Model | Download | Fused parameters | GFLOPs at 640 | COCO AP | With edge refinement |
|---|---:|---:|---:|---:|---:|
| [`folo-n`](https://github.com/himent12/folo/releases/download/models-v2/folo-n.folo) | 1.80 MB | 2.36 M | 5.49 | 40.14 | 40.36 |
| [`folo-s`](https://github.com/himent12/folo/releases/download/models-v2/folo-s.folo) | 4.93 MB | 8.17 M | 20.56 | 45.58 | 45.73 |

These are [single-pass results](docs/BENCHMARKS.md#one-pass-at-640-pixels)
on all 5,000 COCO val2017 images at 640×640 and confidence 0.001 (`pycocotools`). We used
FP32 inference and SEBF plus DFL-Rank for FOLO.
The last column adds [`--refine-edges`](docs/notes/box-edges.md)
to adjust box coordinates from image pixels. Distilled on COCO alone from a from-scratch `folo2-l-plus` teacher (`49.91 AP`, [campaign report](docs/notes/coco-superkd-campaign.md)), `models-v2` gains **+1.48 AP** on `folo-n` and **+2.02 AP** on `folo-s` over the previous `models` release (unpacked `+edges` checkpoints reach `40.44 AP` and `45.92 AP`).

On the same images, YOLO26n scored `40.28 AP` end-to-end and `40.89 AP` with NMS, and YOLO26s scored `48.50 AP` with NMS (both pretrained on Objects365; FOLO trained on COCO alone). With edge refinement, `1.80 MB` `folo-n` exceeds `yolo26n`'s default end-to-end head (`40.36` vs `40.28 AP`) and beats `yolo26n` NMS on `AP50` (`57.17` vs `56.85`), `AP small` (`21.04` vs `20.75`), and `AR100` (`61.36` vs `60.49`). Each FOLO download is smaller than
the original YOLO26n checkpoint (`5.54 MB`, `3.08×` smaller for Nano and `4.14×` smaller than YOLO26s for Small). Small uses 14% fewer fused parameters than YOLO26s.
The [packed files](docs/FORMAT.md#training-initializers) expand into
floating-point weights in memory.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/models-v2-dark.svg">
    <img src="docs/img/charts/models-v2-light.svg" alt="FOLO models-v2 vs YOLO26 footprint and Nano COCO val2017 wins. Download size: folo-n 1.80 vs 5.54 MB (3.1x smaller), folo-s 4.93 vs 20.42 MB (4.1x smaller). Fused parameters: folo-n 2.36M vs 2.41M (-2%), folo-s 8.17M vs 9.50M (-14%). Nano COCO val2017 wins (pycocotools, SEBF + DFL-Rank + edges, COCO-only): AP vs yolo26n E2E 40.36 vs 40.28 (+0.08), AP50 vs NMS 57.17 vs 56.85 (+0.32), AP small vs NMS 21.04 vs 20.75 (+0.29), AR100 vs NMS 61.36 vs 60.49 (+0.87)." width="840">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/accuracy-dark.svg">
    <img src="docs/img/charts/accuracy-light.svg" alt="Accuracy, FOLO against YOLO26 on a 0-1 AP scale. COCO val2017 (models-v2 packed with SEBF + DFL-Rank + edges vs Objects365-pretrained YOLO26): folo-n vs yolo26n E2E 0.404 against 0.403 (+0.001), folo-n vs yolo26n NMS 0.404 against 0.409 (-0.005), folo-s vs yolo26s NMS 0.457 against 0.485 (-0.028). Fine-tuned AP on four small datasets (folo-s vs archived A40 yolo26s, 3-seed mean): blood cells 0.631 against 0.621 (+0.010), brain tumours 0.417 against 0.367 (+0.051), signatures 0.987 against 0.980 (+0.007), medical pills 0.809 against 0.805 (level)." width="840">
  </picture>
</p>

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
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/omni-forecast-dark.svg">
    <img src="docs/img/charts/omni-forecast-light.svg" alt="Forecast mAP at IoU 0.50 for 1, 2, 4, 8 and 16 steps ahead. Arena scores 0.9918, 0.9851, 0.9518, 0.7519 and 0.4713. Breakout scores 0.9377, 0.9235, 0.9400, 0.7157 and 0.7105." width="840">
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

| Solver · 64×64 | FP32 per frame | FP16 per frame |
|---|---:|---:|
| Euler · 1 step | 1.123 ms | **1.033 ms** |
| Euler · 3 steps | 3.189 ms | 3.124 ms |
| Midpoint · 2 steps | 4.249 ms | 4.157 ms |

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
- [Train remotely](docs/CLOUD.md) or on your own machine. RunPod can resume a run after a spot interruption.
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

`folo mcp` exposes 54 [Model Context Protocol](https://modelcontextprotocol.io) tools over stdio. An agent can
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
| Interfaces | [CLI](docs/CLI.md), [MCP](docs/MCP.md), [Studio](web/README.md) and [Desktop](apps/desktop/README.md) |
| Services | [HTTP and SSE](docs/API.md), [run queue](docs/SERVER.md), [cloud](docs/CLOUD.md) and [benchmarks](docs/BENCH.md) |
| Models | [Detection](docs/VISION.md), [world simulation](docs/WORLD.md) and [Omni](docs/OMNI.md) |
| Engine | [Tensors and autograd](docs/CORE.md), [GPU kernels](docs/GPU.md), [layers](docs/NN.md) and [data](docs/DATA.md) |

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

FOLO is at **v0.1**. You can train detectors and world models locally, run pixel or latent simulations,
and [fit a controller directly from detector outputs](docs/OMNI.md#control-directly-from-a-folo-detector).
The [Omni CLI](docs/CLI.md#unified-vision-world-models-folo-omni) supports both replay fitting and policy training.

- Local training supports both detector generations. [Cloud training](docs/CLOUD.md) supports v1 detectors.
- The [COCO comparison](#accuracy) uses different training budgets. An equal-budget full-COCO comparison remains open.
- Use [Cargo benchmarks](docs/BENCHMARKS.md#running-folos-own-benches) for speed measurements.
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
| [CLOUD](docs/CLOUD.md) | Training on rented GPUs (RunPod) or remote FOLO servers with spot auto-resume |
| [AGENT_COOKBOOK](docs/AGENT_COOKBOOK.md) | Recipes for agents as MCP tool calls and `--json` commands |
| [MCP](docs/MCP.md) | The `folo mcp` contract: 56 tools, resources, prompts, errors |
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
