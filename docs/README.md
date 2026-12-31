# FOLO documentation

Every file in `docs/`, grouped by what you want to do, with the question each one answers. The same pages, with
search, are the [docs website](../site/README.md). The [README](../README.md) covers your first prediction.
The [docs home page](HOME.md) has the benchmark charts, walkthroughs and app screenshots.

## Use FOLO

| doc | what it answers |
|---|---|
| [QUICKSTART](QUICKSTART.md) | How do I install FOLO, train on my own YOLO, COCO or Pascal VOC folder, fine-tune, evaluate, export and run in the browser? |
| [CLI](CLI.md) | What does each `folo` command do, with which flags, `--json` records and exit codes? |
| [LABELING](LABELING.md) | How do I turn unlabeled images into a dataset with Claude Code, Codex or Antigravity, and what does it cost? |
| [CLOUD](CLOUD.md) | How do I train on RunPod, Google Colab (compute units), Google Cloud (Compute Engine GPU VMs), or another FOLO server, and how are instances never left behind? |
| [DOCKER](DOCKER.md) | How do I build and run the FOLO container image, with or without a GPU? |
| [BENCH](BENCH.md) | How do I build a vision benchmark from my own images and score any model on it? |

The examples are worked runs: [shapes](https://github.com/himent12/folo-examples/blob/main/shapes/README.md) (the convergence test),
[world-arena](https://github.com/himent12/folo-examples/blob/main/world-arena/README.md) (the world-model walkthrough),
[omni-arena](https://github.com/himent12/folo-examples/blob/main/omni-arena/README.md) (6-axis Vision + World head-to-head showdown),
[omni-dashcam](https://github.com/himent12/folo-examples/blob/main/omni-dashcam/README.md) (real-world urban dashcam perception, 2.0 s imagination, blackout recovery, and TD(λ) RL+MPC HUD),
[omni-poe2](https://github.com/himent12/folo-examples/blob/main/omni-poe2/README.md) (Path of Exile 2 ARPG perception, imagination, DreamerV3/TD-MPC2 RL & GPU MPC bot, pure-Rust boss simulator, and Tactical Brain HUD video),
[world-game-player](https://github.com/himent12/folo-examples/blob/main/world-game-player/README.md) (2D & 3D game-playing world model runner with GPU MPC and HTML5 viewers),
[coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md) (pretraining on COCO 2017), and
[colab](https://github.com/himent12/folo-examples/blob/main/colab/README.md) (one-click Google Colab GPU worker notebook).

## Drive FOLO from an agent or a program

| doc | what it answers |
|---|---|
| [AGENT_COOKBOOK](AGENT_COOKBOOK.md) | How does an agent do a common task, as MCP tool calls and as `folo ... --json` commands? |
| [MCP](MCP.md) | What are `folo mcp`'s tools, resources, prompts and errors? |
| [API](API.md) | What is the HTTP + SSE contract of `folo serve`, used by Studio, Desktop and `folo mcp --server`? |
| [PYTHON](PYTHON.md) | How do I run all seven vision tasks (detection, instance and semantic segmentation, pose, oriented boxes, classification and depth), track (ByteTrack, BoT-SORT, OC-SORT), train and export from Python with zero ML framework dependencies? |

[llms.txt](../llms.txt) is an index of these docs written for agents.

## Use the apps

- [FOLO Studio](../apps/studio/README.md): the web app that `folo serve` hosts; its dev server, checks and tests.
- [FOLO Desktop](../apps/desktop/README.md): the native app; running it, connecting it to `folo serve`, `--mock`.

Both apps talk to `folo serve` over the HTTP API, so [API](API.md) is the contract they share.

## Understand the internals

Read [ARCHITECTURE](ARCHITECTURE.md) first: it is the map the others hang from.

| doc | what it answers |
|---|---|
| [ARCHITECTURE](ARCHITECTURE.md) | Which crates and folders exist, how a request or a training run flows through them, and where do I change X? |
| [CORE](CORE.md) | How do folo-core's tensors, CPU kernels and autograd work? |
| [GPU](GPU.md) | How does the wgpu backend work: the buffer pool, the WGSL kernels, adapter selection, testing? |
| [NN](NN.md) | What do folo-nn's layers, init, optimizers, LR schedules, EMA and `.folo` IO do? |
| [DATA](DATA.md) | How are YOLO, COCO and Pascal VOC datasets read, checked, converted, augmented and loaded, and what labels do the other vision tasks take? |
| [VISION](VISION.md) | Where in folo-vision do the model, loss, assigner, trainer, predictor and plots live, and [which vision tasks](VISION.md#vision-tasks) run from the CLI, Python, C and the browser? |
| [Single-pass box edges](notes/box-edges.md) | Can local RGB contrast improve box coordinates after one pass? |
| [Single-pass sizing](notes/auto-size.md) | Can I spend more input pixels on images that benefit from them? |
| [Four image views](notes/pyramid-views.md) | How much accuracy and speed do I trade by matching the same objects across four resolutions? |
| [Learning from four views](notes/pyramid-readout.md) | Can I improve box edges and confidence without adding a fifth detector pass? |
| [Opposite-noise forecasts](notes/opposite-noise.md) | When do two World or Omni trajectories make a better point forecast? |
| [WORLD](WORLD.md) | How do FOLO's flow-matching world models (`folo-world`), ODE rollout engine, trainer and evaluator work? |
| [OMNI](OMNI.md) | How does FOLO-Omni (`folo-omni`) unify object detection, Rectified Flow world modeling, temporal occlusion recovery, and Object-Aware GPU MPC? |
| [MODEL](MODEL.md) | What exactly is the detector: blocks, head, loss, assigner, training recipe, inference path (the normative spec)? |
| [METRICS](METRICS.md) | How are mAP, precision, recall and the confusion matrix computed, how do they match pycocotools, and how are masks, keypoints and depth scored? |
| [FORMAT](FORMAT.md) | What is in a `.folo` weights or checkpoint file? |
| [SERVER](SERVER.md) | How is folo-server built: the router, the Store and the services behind the API? |
| [WASM](WASM.md) | How does folo-wasm run detection, segmentation, pose, oriented boxes, classification and depth in the browser: the build, the JS API, performance? |
| [FFI](FFI.md) | How do I run all seven vision tasks (detection, instance and semantic segmentation, pose, oriented boxes, classification and depth) from C, C++, or foreign language bindings over the native `folo-ffi` shared library? |

## Measure and compare

| doc | what it answers |
|---|---|
| [BENCHMARKS](BENCHMARKS.md) | Compare the released FOLO and YOLO26 detectors by COCO accuracy, prediction latency, download size and compute. Includes raw timings and reproduction steps. |

The [predictor benchmark](../bench/baselines/README.md#matched-prediction-latency) times the Rust and
Python predictors on identical photos. The other [measurement scripts](../bench/README.md) cover
accuracy, training and export. Use `cargo bench` for individual Rust operations or [vision benchmarks](BENCH.md)
to grade models on your own images.

## Contribute and release

| doc | what it answers |
|---|---|
| [CONTRIBUTING](../CONTRIBUTING.md) | How do I build FOLO, and what must a pull request pass? |
| [AGENTS](../AGENTS.md) | What rules every contributor follows, how the agentic subagent team is organized, and what is the repo layout? |
| [CI](CI.md) | What does each CI workflow run, on which runners, and how are the tests kept fast? |
| [RELEASE](RELEASE.md) | How is a release cut: versioning, the tag to draft release workflow, the install scripts? |
| [ROADMAP](ROADMAP.md) | What is done, in progress and next? |
| [CHANGELOG](../CHANGELOG.md) | What did each release change? |

## The engineering notebooks

[notes/](notes/README.md) holds the maintainers' agent process, active technical notes, and the optimisation notebooks
behind the benchmark numbers, negative results included. They are not needed to use FOLO.

## A reading order for a new contributor

1. Start with the [README](../README.md) to try FOLO and choose a detector.
2. [CONTRIBUTING](../CONTRIBUTING.md), then [AGENTS](../AGENTS.md): the build, the checks and the rules.
3. [ARCHITECTURE](ARCHITECTURE.md): the map, the flows and the "Where do I change ...?" table.
4. [crates/README.md](../crates/README.md), then the README of the crate or folder you will change.
5. The doc for that part: [CORE](CORE.md), [GPU](GPU.md), [NN](NN.md), [DATA](DATA.md), [VISION](VISION.md) with
   [MODEL](MODEL.md), [WORLD](WORLD.md), [OMNI](OMNI.md), [SERVER](SERVER.md) with [API](API.md), or [WASM](WASM.md).
