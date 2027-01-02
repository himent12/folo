<p align="center">
  <a href="https://getfolo.net/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="design/logo-wordmark.svg">
      <img src="design/logo-wordmark-light.svg" alt="FOLO — Forecast Outcomes, Look Once" width="156" height="70">
    </picture>
  </a>
</p>
<p align="center">
  <a href="https://getfolo.net/#detector"><strong>Try the detector</strong></a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="https://github.com/himent12/folo-examples">Examples</a> ·
  <a href="docs/README.md">Docs</a>
</p>

# Real-time vision and world models in Rust

FOLO tracks objects in video and predicts how a scene will change when you take an action.
One binary trains and runs object detectors and world models on your CPU or GPU without Python or CUDA.

![Dashcam footage above and FOLO-Omni’s predictions below, at half-second intervals. The red car stays in view as the predicted motorcycle drifts toward the center.](docs/img/omni-dashcam/rollout-strip.webp)

In this [dashcam example](https://github.com/himent12/folo-examples/tree/main/omni-dashcam),
FOLO-Omni gets four frames and an estimate of how the camera car moves over the next two seconds.
[Watch the motorcycle](https://getfolo.net/#world) drift to the right in the forecast (bottom) compared with the recording (top).

## Quickstart

[Try your own image in the browser](https://getfolo.net/#detector) or install the CLI.
On Linux and Windows, [use an installer](docs/QUICKSTART.md#1-get-folo). On macOS, or for the newest features, build it with [stable Rust](https://rustup.rs/):

```sh
git clone https://github.com/himent12/folo
cd folo
cargo install --locked --path crates/folo-cli
```

On a computer with few cores, add `--profile fast`. On a Mac with 3 cores the build then took 18 minutes instead of 33.

Download the pretrained Nano detector and run it on the dashcam image above.
If you used an installer, replace the `.webp` path with your own photo: the dashcam image is only in the repository.

```sh
folo weights pull folo-n
folo predict --model folo-n docs/img/omni-dashcam/rollout-strip.webp --save runs/demo
```

Open the picture in `runs/demo/` to see the boxes.

## Choose a detector

Start with **Nano** for speed. For higher accuracy, use `folo-s` in both commands.
You can [fine-tune either model](docs/QUICKSTART.md#fine-tune-from-pretrained-weights) on a YOLO, COCO or Pascal VOC dataset.

| Detector | Download | COCO AP ↑ | CPU latency ↓ |
|---|---:|---:|---:|
| Nano (`folo-n`) | 1.80 MB | 40.36 | 49.96 ms |
| Small (`folo-s`) | 4.93 MB | 45.73 | 154.83 ms |

We [measured both models](docs/BENCHMARKS.md#current-detector-downloads) at 640×640 with the optional `--refine-edges` flag.
Average precision (AP) covers all 5,000 COCO val2017 images. Latency is the median time from decoded pixels to boxes on one i7-14700KF core, [measured on December 22, 2026](docs/BENCHMARKS.md#prediction-latency) with the engine code of `fcef92dbc`.

On a GPU, add `--half` to ask for FP16. On supported NVIDIA cards with NVIDIA's Vulkan driver 580 or newer, FOLO then uses
[tensor cores](docs/GPU.md#tensor-cores-cooperative-matrices) by default, after a short self-test.
FP16 saves the most time with several pictures at once. In our tests with earlier Nano models and pictures in memory, batches
at 640×640 were 2.3 times as fast as in FP32 on a Tesla T4 (`--batch 8`) and 1.6 to 1.9 times on an RTX 4080 SUPER
(`--batch 16`). One picture at a time was 1.1 to 1.3 times as fast. Photos read from disk can gain less.
[How much FP16 saves](docs/GPU.md#how-much-fp16-saves) also covers Small and runs without tensor cores.

## What to try next

- **Track objects.** Use [`folo predict --track`](docs/CLI.md#live-streaming-in-folo-predict) to follow the same car across video frames with ByteTrack. [Python](docs/PYTHON.md#multi-object-tracking) also has BoT-SORT and OC-SORT.
- **Find masks and keypoints.** Train with [`folo train --task segment` or `--task pose`](docs/CLI.md#segmentation-and-pose). [`--task classify` and `--task obb`](docs/CLI.md#classification-and-oriented-boxes) train image classifiers and oriented boxes, and [`--task depth`](docs/CLI.md#depth) learns how far away each pixel is. From Rust, you can also train semantic segmentation. [See where each task runs](docs/VISION.md#vision-tasks).
- **Try another backbone.** Train the new [V2 architecture](docs/MODEL.md#model-names-and-architectures), for example `--model folo2-n`, with [`--recipe vit` or `--recipe convnext`](docs/QUICKSTART.md#4-train-on-your-own-data) for a vision transformer or a ConvNeXt.
- **Simulate a turn.** Pause a [world model](docs/HOME.md#world-models) in Studio and compare turning left with driving straight from the same point.
- **Train a controller.** [FOLO-Omni](docs/OMNI.md#cli-quickstart-folo-omni) predicts frames and bounding boxes together. Use simulator rewards to [learn a steering policy](docs/OMNI.md#learning-to-steer-from-simulator-rewards).
- **Inspect a run.** Review labels and compare checkpoints in [FOLO Studio](docs/QUICKSTART.md#7-folo-studio) or [FOLO Desktop](apps/desktop/README.md).
- **Automate training.** [`folo mcp`](docs/MCP.md#client-setup) gives agents 57 tools to label data, train models and inspect results. For scripts, add `--json` to [CLI commands](docs/CLI.md).

## Use FOLO in your project

- **Python.** The [SDK](docs/PYTHON.md) predicts, tracks and trains without PyTorch, and exports to ONNX and [other formats](docs/PYTHON.md#deployment-formats). [`folo.solutions`](docs/PYTHON.md#video-analytics-folosolutions) counts objects that cross a line, times visits to a zone and estimates speed.
- **C and C++.** A [shared library with one C99 header](docs/FFI.md) runs models on image files or camera frames in memory.
- **Browser.** [WebGPU or Wasm](docs/WASM.md) runs detection, instance and semantic segmentation, pose, oriented boxes, classification and monocular depth in the page.
- **Rust.** [Fuse the boxes of several detectors](docs/VISION.md#model-ensembles), or save [precision–recall curves and confusion matrices](docs/VISION.md#diagnostic-plots-plots) as images.
- **Server.** `folo serve` has an [HTTP API](docs/API.md), with [health checks for Kubernetes and metrics for Prometheus](docs/SERVER.md#monitoring).

[ONNX export](docs/QUICKSTART.md#6-export) · [Docker](docs/DOCKER.md) · [Architecture](docs/ARCHITECTURE.md)

## Contributing

FOLO is in early development (0.x); interfaces can change. See the [roadmap](docs/ROADMAP.md),
[contribution guide](CONTRIBUTING.md) and [security policy](SECURITY.md).

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
