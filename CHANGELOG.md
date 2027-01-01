# Changelog

All notable changes to FOLO. Versions follow [Semantic Versioning](https://semver.org); the release process is in
[docs/RELEASE.md](docs/RELEASE.md). Between releases, the newest entries are files in [changelog.d/](changelog.d/README.md).

## Unreleased

### Fixed
- `folo predict` and Python: video files with a varying frame rate, as many screen recordings have, got wrong times in
  `timestamp_ms`, and `--save-video` played too slowly. A made-up clip of 2.0 seconds ended at 6.7 seconds. The frames,
  boxes and tracks stay the same. Times change only for files whose average and highest frame rate differ, and a little
  for some short clips with a steady rate. If you corrected these times yourself, stop doing so
  ([docs/CLI.md](docs/CLI.md#live-streaming-in-folo-predict)).
- `--half` ran slower without a word when the GPU's tensor cores failed to start: because its memory was full, the
  driver refused them or their self-test gave a wrong result. `folo` now prints a note with the reason
  ([docs/GPU.md](docs/GPU.md#tensor-cores-cooperative-matrices)).
- Studio's run page stood still when a run went back to its last checkpoint unseen: stopped and resumed while the page was
  disconnected, or a cloud run that lost its worker. It kept the steps of the lost attempt until training had passed them.
  It now shows the new attempt.
- `folo train --resume` with a damaged or half-copied checkpoint named neither the file nor a next step, and neither did a
  run continued in Studio or through the API. The message now has both. If the run's dataset has moved, the hint says to
  pass its new path with `--data`.
- `--device auto`, the default of the CLI and of `folo serve`, took a software GPU adapter such as llvmpipe or WARP on a
  machine without a GPU. `folo predict` with `folo-n` then took about 13 s for its first image and 0.8 s in later runs,
  instead of 0.1 s. `auto` now uses the CPU. `--device gpu` (with a note) and `FOLO_GPU_ADAPTER` still select the software
  adapter, and `folo doctor` says when there is no other ([docs/GPU.md](docs/GPU.md#device-gpucontext)).
- Python: a process that was forked after its parent had used a model waited forever at its first prediction, for example
  in `multiprocessing.Pool` or under gunicorn with `--preload`. It now gets a `FoloNotSupportedError` that names the ways
  out. A child of a process that had only followed a camera with BoT-SORT gets it too, although its predictions worked
  ([docs/PYTHON.md](docs/PYTHON.md#resource-management-types-and-errors)).
- Python: with `lib=` or `FOLO_LIB` set, video files, training, validation and export could start a `folo` program from
  another, older build without a message. The program of the same build now comes first. `cli=` and `FOLO_CLI` still
  decide when they are set ([docs/PYTHON.md](docs/PYTHON.md#native-library-discovery-order)).
- FOLO Desktop could not open a model or run that had left the server's list and come back, for example because the
  model's file was moved away and back. It said that the model was deleted until the app was restarted.
- Training on a Linux machine with several processes on one NVIDIA GPU could run many times slower from start to end,
  because its upload memory was mapped uncached ([docs/GPU.md](docs/GPU.md)).
- A small `--max-det` / `max_det` gives the best objects. The presets `balanced` (the default) and `accurate` and every
  `--score` rule cut the list before they computed the final scores. So `max_det=1` could give another object than the
  first of the full list, and `max_det=10` fewer than ten although there were more. Results with the default of 300 or
  more do not change. `folo val` with a `--max-det` under 300 can give slightly other numbers
  ([docs/CLI.md](docs/CLI.md#class-filters-labels-and-crops)).
- FOLO Desktop kept the steps, epochs and sample pictures of the lost attempt when a cloud run lost its machine and went
  back to its checkpoint. It now loads them again at that moment. After a resume in the app, the charts no longer leave
  out steps of the unfinished epoch.
- The command that Studio and the server show to repeat a run (`GET /api/runs/{id}/cli`) left out many recorded
  settings, such as `nbs`, `clip_grad_norm` and `musgd.ortho`. This changed the training when repeating older runs, or
  runs continued from a checkpoint. For a continued run, `--model`, `--epochs`, `--batch`, `--imgsz` and other flags
  could be wrong too ([docs/API.md](docs/API.md)).
- `folo predict` gave no warning when a JPEG was cut off, for example by an interrupted download, and missed the objects
  in the lost part. It still predicts such a file, but now a warning names it and its record has `"truncated": true`.
  The last line also counts these files and the ones that could not be read
  ([docs/CLI.md](docs/CLI.md#image-folders-in-folo-predict)).
- Windows: `folo.exe` and `folo-desktop.exe` from the release archives start without the Visual C++ runtime, which is
  not part of Windows. The Python wheel never needed it.
- Python: exported ONNX and OpenVINO models no longer start a thread for every core of the computer when the process may
  use fewer. In a container with a CPU limit that made them several times slower: with `folo-n` on one core of a laptop,
  an image now takes about 0.5 s instead of 2 s or more. `RAYON_NUM_THREADS` now limits them too, and ONNX Runtime stays
  on the cores that `taskset` allows ([docs/PYTHON.md](docs/PYTHON.md#exported-models-onnx-openvino-tensorrt)).
- The label of two objects close to each other no longer hides the line between them in `DistanceCalculator.draw`
  ([docs/PYTHON.md](docs/PYTHON.md)).
- The line that `install.sh` prints for `PATH` works in zsh, the default shell on macOS: it names `~/.zshrc` there. zsh
  does not read `~/.profile`, so `folo` was not found. The line also works when the folder name has an apostrophe, a
  dollar sign, a backtick or a double quote ([scripts/README.md](scripts/README.md)).
- A run that was training when the server shut down was shown as stopped by a user if the server exited before the run
  had ended, for example during a long validation. It is now `interrupted`, like the runs that were waiting, and its
  log says how to resume it ([docs/API.md](docs/API.md)).
- Browser, CPU backend: a page that predicts pictures of many shapes needs much less memory: 140 MiB instead of 712 MiB
  for `folo-n` at 640 after all 39 shapes that the letterbox can give, at the same speed. `free()` now makes a model's
  memory usable for the next model ([docs/WASM.md](docs/WASM.md#how-it-works)).

### Changed
- `main` now has the development version `0.2.0-dev` (`0.2.0.dev0` in Python wheels) and no longer calls itself 0.1.0.
  pip installs its wheels over the released one. Cloud training from such a build needs a worker download URL, because
  a development version has no release; FOLO says so before it rents anything ([docs/CLOUD.md](docs/CLOUD.md)). Colab
  swarms don't need one: they build the worker from the same public commit.
- Python: `predict` reads NumPy frames given as `frame[..., ::-1]` (three channels) or `rgba[..., :3]` where they are
  and no longer copies them. With `folo-n` on a cloud CPU (AMD EPYC, 8 virtual CPUs), such a 1080p frame takes 9 to
  10 ms instead of 16 to 17 ms, with the same results. As with other arrays, do not change the frame until the call
  returns
  ([docs/PYTHON.md](docs/PYTHON.md#accepted-image-sources-source)).
- Python: the optional Pillow has to be 9.5 or newer. Before 9.5, drawing and saving class maps and depths failed, and
  before 9.2 everything that writes text into an image, such as `result.plot()`.
- `POST /api/predict` answers faster for large JPEGs, with the same results: on an RTX 4080 SUPER with `folo-n` in 5 ms
  instead of 9 ms at 1080p, and 14 ms instead of 33 ms at 4K. With the model on the CPU, it helps while there is one
  request at a time. The server keeps up to 64 MiB of image memory until 30 s after the last request
  ([docs/SERVER.md](docs/SERVER.md#serving-latency)).
- Training does less work on the CPU for JPEG files: with the default mosaic, the loader needs about 13% fewer
  instructions and clock cycles per sample (`folo-n` at 640, COCO photos). The batches are the same bit for bit. This
  helps when loading images slows training down. `--cache ram` and runs without mosaic gain nothing
  ([docs/DATA.md](docs/DATA.md#dataloader-and-determinism)).
- On the GPU, `f32` training steps take 8–9% less time and detector inference in `f32` 6–10% less (measured on an RTX
  4080 SUPER). Browsers use the same kernels. Training with `amp` on tensor cores is as fast as before
  ([docs/GPU.md](docs/GPU.md#choosing-a-tile)).
- Detectors with a ConvNeXt backbone run faster in `amp` and `f16` on GPUs with 32-wide subgroups, such as NVIDIA's.
  With `folo2-s` and ConvNeXt-T on an RTX 4080 SUPER, an `amp` training step takes 11% less time and the model's `f16`
  inference 14 to 20% less. `f32` is as fast as before ([docs/GPU.md](docs/GPU.md#layernorm-from-planes-to-tokens)).
- `f16` inference and `folo serve` / `folo mcp` runs with `amp` use the GPU's tensor cores by default on NVIDIA
  GPUs that have them (such as RTX), with Vulkan driver 580 or newer. If such a run crashes or misbehaves,
  `FOLO_GPU_TENSOR_CORES=0` turns them off. Rust programs: `GpuOptions::tensor_cores` is now an `Option<bool>`, and
  `GpuContext::device()` returns `None` while they are on ([docs/GPU.md](docs/GPU.md)).
- Training on a GPU waits less between epochs: the copy of the model that is validated reads its weights back together,
  not layer by layer: once instead of 405 times for `folo-n`, and in pieces of about 128 MiB for large models. This
  matters most for small datasets, whose epochs are short.
- The Linux download of the `folo` program is less than half as large (about 43 instead of 110 MB), because it no longer
  contains debug info. After a crash, `RUST_BACKTRACE=1` still names the functions, but not their files and lines.
- Semantic segmentation turns logits into class masks much faster, with the same class for every pixel. For 80 classes at
  1280×720 it is about 20 to 100 times faster where regions are clear, and 2 to 6 times on pure noise.
- Published `models-v2` COCO detector weights (`folo weights pull folo-n` → `1.80 MB`, `40.14 AP` / `40.36 AP` with `--refine-edges`; `folo weights pull folo-s` → `4.93 MB`, `45.58 AP` / `45.73 AP` with `--refine-edges`; see [docs/notes/coco-superkd-campaign.md](docs/notes/coco-superkd-campaign.md)). The previous `models` release remains online for older builds; use `folo weights pull <name> --force` to refresh an existing cache.
- Published detectors now have two names, `folo-n` and `folo-s`. Each
  [download](docs/CLI.md#weights) works for both prediction and fine-tuning.
  Replace versioned download names in scripts and update FOLO before loading
  the new files. Existing local checkpoints still work by path.
- Use `folo train --weights folo-n` to fine-tune. The same name passed to
  `train --model` selects a scratch architecture, even if weights are cached.
- `folo weights list` and `folo weights pull` say when the cached `folo-n` or `folo-s` is not the published file, for
  example after an earlier release. They never replace it without `--force`, and scripts can read `official` with `--json`
  ([docs/CLI.md](docs/CLI.md#weights)).
- `folo world import` and `folo world check` warn when an episode goes on after `done`, for example because one folder holds
  several games. World-model training then mixes the end of one game with the start of the next. The warning says what to
  do, and the data stays as it is ([docs/CLI.md](docs/CLI.md)).

### Added
- **Which weights a run used**: detector training records the SHA-256 of its start weights and of every teacher in
  `config.json` and in its checkpoints. Resuming with a teacher file that has changed now stops with an error;
  name it again with `--teacher` to continue with the new one. Rust programs: `ResumeOverrides` has the new field
  `new_teacher` ([docs/FORMAT.md](docs/FORMAT.md#weights-files-a-run-used)).
- **LoRA fine-tuning**: `folo train --weights W --set lora_rank=8` trains low-rank adapters and the detection head and
  keeps the rest of the pretrained model frozen. `best.folo` has merged weights, and `best.lora.folo` only what was trained
  ([docs/MODEL.md](docs/MODEL.md) §8.10).
- **Training controls**: `folo train` gets `--max-hours` (stops with a checkpoint and exit code 0), `--classes`,
  `--single-cls` and `--fraction` (train on a part of a dataset without copying it), `--rect` (batches of similar shapes with
  less padding), and `--cls-weights` or `--auto-cls-weights` (class weights for the classification loss)
  ([docs/CLI.md](docs/CLI.md#time-limit-a-part-of-the-dataset-rectangular-batches-and-class-weights)).
- **Disk cache for training images**: `folo train --cache disk` decodes each training image once and keeps it in files, shrunk
  to the training size, for datasets that do not fit in memory. The batches are the same as without it, and later runs reuse
  the files ([docs/DATA.md](docs/DATA.md#disk-cache-of-decoded-images)).
- **Experiment trackers**: a YOLO-style `results.csv`, TensorBoard event files, JSON lines and an HTTP webhook for
  training runs, all off by default ([docs/VISION.md](docs/VISION.md#experiment-trackers)).
- **Several cameras on one model**: `Folo.track(frame, tracker=...)` also takes a `folo.Tracker`. With one for each camera,
  their frames can share one loaded model in any order or from several threads, with the same tracks as with a model for
  each. `persist=True` alone mixes the cameras ([docs/PYTHON.md](docs/PYTHON.md#track)).
- **FOLO v2-Iso & frontier detector stack**: clean-sheet `folo2-n/s/m/l/x` detector family with `HyperContext`, `FullPadGate`, `LazyAlignHead` (`iou_head`), `LoopedFdrHead`, `BirkhoffNeckMix`, spatial-PE, P4 `AreaAttention`, P5 `AIFI`, wide-P5, cls-aware FDR, fused Looped-FDR and Birkhoff mHC inference paths, configurable `iou_alpha`, IoU-aware DFL-Rank, and pseudo-label tooling (#424, #560, #1211, #1217, #1234, #1251, #1255).
- **FOLO-World**: action-conditioned Rectified Flow pixel and latent world models (`FlowWorldModel`, `DiTWorldModel`, `WorldVae`), `SpatialMemoryCell` / `DeltaMemoryCell`, `Split-MeanFlow`, `UniPc2`, single & batched GPU rollout engines, GPU MPC planners (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`), 2D/3D built-in environments, `folo world` CLI, `/api/world/*`, `folo-wasm` `FoloWorld`, 9 MCP world tools, and Studio/Desktop World Playgrounds (#933–#985, #1212, #1216).
- **FOLO-Omni & RL**: unified Vision + World models (`folo-omni-tiny/n/s/m`, `LatentOmniModel`), bidirectional perception–dynamics bridges, `OmniRolloutEngine`, `TemporalDetectEngine` with strictly causal temporal confidence filtering, motion-guided adaptive high-resolution crops, opt-in stride-4 `P2` detection head, `dfl_margin` & sub-stride assignment controls, tiny-object diagnostics (`folo omni diagnose`), Object-Aware & Policy-Guided GPU MPC, native DreamerV3/TD-MPC2 imagination Actor-Critic RL (`folo omni rl-train` / `rl-fit`), agent-generated procedural RL environments (`folo rl`, `/api/rl`, Studio & Desktop RL workspaces), and browser `FoloOmni` (#990–#1015, #1115, #1213, #1218, #1237, #1240, #1245, #1250, #1256).
- **C API for segmentation, pose, BGR frames and more trackers**: `folo_segment_*` with packed masks, `folo_pose_*` with
  flat keypoints, `folo_model_inspect_task`, BGR and BGRA frames read without a converted copy, and
  `folo_tracker_new_kind` / `folo_tracker_update_pixels` for BoT-SORT and OC-SORT with camera motion compensation. All
  existing symbols and structs are unchanged ([docs/FFI.md](docs/FFI.md)).
- **C API for image classification and oriented boxes**: `folo_classify_*` with the best classes by name and every
  probability, and `folo_obb_*` with rotated boxes, their corners and a class filter that applies before NMS. All
  existing symbols and structs are unchanged ([docs/FFI.md](docs/FFI.md)).
- **C API for semantic segmentation and depth**: `folo_semseg_*` with the class of every pixel and how much of the image
  each class covers, and `folo_depth_*` with the depth of every pixel. The C API now runs models of all seven vision
  tasks. All existing symbols and structs are unchanged ([docs/FFI.md](docs/FFI.md)).
- **Tracking of masks, keypoints and rotated boxes** (Rust API): `MultiObjectTracker::update_segments` and `update_poses`
  keep an object's mask or keypoints with its track, `PoseSmoother` steadies keypoints, and `ObbTracker` follows rotated
  boxes with ByteTrack, BoT-SORT and OC-SORT ([docs/VISION.md](docs/VISION.md#multi-object-tracking)).
- **Instance segmentation and pose** (`folo train --task segment|pose` and the Rust API): `FoloSegmentModel` and `FoloPoseModel` add YOLO-seg masks or YOLO-pose keypoints to any FOLO detector, with YOLO label readers, synthetic data, `TaskTrainer`, mask and OKS mAP, `.folo` files and ONNX export. `folo val`, `predict` and `export` find the task in the file ([docs/CLI.md](docs/CLI.md#segmentation-and-pose), [docs/VISION.md](docs/VISION.md#instance-segmentation-and-pose)).
- **Image classification and oriented boxes in the CLI**: `folo train`, `val`, `predict`, `export` and `describe` work
  with image classifiers (`--task classify`) and oriented-box detectors (`--task obb`)
  ([docs/CLI.md](docs/CLI.md#classification-and-oriented-boxes)).
- **Segmentation, pose and more trackers in Python**: `folo.Folo`, `folo.Segmenter` and `folo.PoseEstimator` give masks and
  keypoints, `track` takes `botsort` and `ocsort`, and OpenCV frames are read without a copy. `Folo.export` writes
  segmentation and pose models in every format but DeepStream, and the W&B, MLflow, ClearML and CSV callbacks log the
  accuracy and losses of masks and keypoints ([docs/PYTHON.md](docs/PYTHON.md#segmentation-and-pose)).
- **Image classification and oriented boxes in Python**: `folo.Folo` and the new `folo.Classifier` and `folo.ObbDetector` give
  class probabilities and rotated boxes with their corners. `plot`, `summary`, `save_txt` and `to_df` know both, and `track`
  follows rotated boxes ([docs/PYTHON.md](docs/PYTHON.md#classification-and-oriented-boxes)).
- **Semantic segmentation and depth in Python**: `folo.Folo` and the new `folo.SemanticSegmenter` and `folo.DepthEstimator`
  give the class or the distance of every pixel, as a NumPy array that is not a copy or without NumPy. `plot` paints both,
  and `save` writes them as PNG labels to train on. Python now runs models of all seven vision tasks
  ([docs/PYTHON.md](docs/PYTHON.md#semantic-segmentation-and-depth)).
- **Which detection a track has**: `folo_tracker_update*` reports the index of every track's detection in this frame
  (`sources` in its JSON), and Python has it as `TrackResult.sources`. `Folo.track` uses it, so tracks keep their masks,
  keypoints and rotated boxes when detections have exactly the same score ([docs/FFI.md](docs/FFI.md),
  [docs/PYTHON.md](docs/PYTHON.md#track)).
- **Queues, distances and repetitions in Python**: `folo.solutions` gets `QueueManager` (who is waiting, for how long, and an
  alert when that is too much), `DistanceCalculator` (pixels or metres between objects, and one alert when two come too close)
  and `RepCounter` (repetitions per person from the keypoints of a pose model)
  ([docs/PYTHON.md](docs/PYTHON.md#video-analytics-folosolutions)).
- **Plots**: `folo_vision::plots` draws training curves, precision-recall and F1 curves, confusion matrices, label statistics and batches annotated with boxes, masks, poses, rotated boxes or classes, without a plotting library. Validation writes the plots of its report when `ValConfig::plots_dir` is set, and `folo train --set plots=true` draws the labels, the first batch, the training curves and the best validation of a run into its folder ([docs/VISION.md](docs/VISION.md#diagnostic-plots-plots)).
- **Semantic segmentation** (Rust API): `FoloSemSegModel` gives every pixel a class, with the backbone and neck of any FOLO detector and a light feature pyramid decoder. With PNG masks and synthetic data, a cross-entropy and Dice loss, `SemSegTrainer`, mean IoU, `.folo` files and ONNX export ([docs/VISION.md](docs/VISION.md#semantic-segmentation)).
- **Server monitoring**: `folo serve` answers `/healthz`, `/readyz` and Prometheus `/metrics`, gives every response an `X-Request-Id` that its log lines share, and shuts down as soon as its cloud threads end ([docs/SERVER.md](docs/SERVER.md#monitoring)).
- **Models of other vision tasks on the server**: `.folo` files with `folo.task` `segment`, `pose`, `classify`, `obb`, `semseg` or `depth` are listed with their `task`, classes and input size instead of being skipped. Studio and Desktop show them and offer only detectors where one is needed ([docs/API.md](docs/API.md#models)).
- **Monocular depth estimation** (Rust API): `FoloDepthModel` puts a DPT-style decoder on the backbone and neck of any FOLO detector, with a reader for 16-bit and 8-bit depth PNGs, synthetic rooms with exact depth, scale-invariant log and gradient-matching losses, `DepthTrainer`, the usual depth metrics, colour maps, `.folo` files and ONNX export ([docs/VISION.md](docs/VISION.md#monocular-depth)).
- **ConvNeXt backbones and Rich-STA detail for FOLO v2** (opt-in): `folo train --recipe convnext` trains a `folo2-*` detector on a ConvNeXt with pretrained stages at strides 4 to 32, which classification, semantic segmentation and depth models can use too (Rust API). `v2_sta_rich` refines the P2, P3 and P4 detail of the ViT backbones, and `--recipe vit` now turns it on. `scripts/convert_backbone.py` turns HuggingFace and timm ConvNeXt or DINOv2 weights into a `.folo` file for `--weights`. Accuracy is not measured yet ([docs/MODEL.md](docs/MODEL.md) §11.7 and §11.8).
- **More vision tasks in the browser**: folo-wasm runs segmentation, pose, oriented-box, classification, semantic
  segmentation and depth models on WebGPU or the wasm CPU, with the results of native prediction: `FoloSegmenter`,
  `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg` and `FoloDepth`. The last two also paint their
  masks and depth maps, and `inspectModelTask` tells which class loads a file ([docs/WASM.md](docs/WASM.md)).
- **Prediction with models of other tasks over HTTP and MCP**: `POST /api/predict` and the `predict` and `predict_batch` tools of `folo mcp` run segmentation, pose, oriented-box and classification models and return their masks, keypoints, turned boxes or class probabilities. `classes` keeps only some classes and `agnostic_nms` merges boxes across them, also for detectors, whose response is unchanged ([docs/API.md](docs/API.md#inference)).
- **Inference presets & device profiling**: checkpoint-aware `fast` / `balanced` / `accurate` inference presets across `folo-api`, `folo-vision`, `folo-cli` (`folo profile`), `folo-server`, and `folo-mcp` (`profile_model`) (#1243, #1247, #1257).
- **Cloud compute expansion**: Google Colab runtimes and paid GPU swarms (sharded local SGD), Google Cloud Compute Engine GPU VMs with native TLS and Spot preemption auto-resume, and NVIDIA Blackwell GPU registration across Colab, GCP, and RunPod (#1248).
- **Training, distillation, post-processing, and ensembling**: `NorMuon` and cautious `MuSgd` (including GPU-fused updates), multi-scale GPU buffer pool stabilization (`--set scale_interval`), `CWD` feature distillation, cross-scale `CrossKD` adapters and multi-teacher ensembles, `SEBF` + `DFL-Rank` / `DFL-Loop` / `--refine-edges` / paired & four-view pyramid TTA, `folo weights soup` checkpoint averaging, and multi-model Weighted Boxes Fusion (`bench/distill/wbf_ensemble.py`) for pseudo-labeling (#1181–#1206, #1210, #1214, #1249, #1252, #1253, #1254, #1259).
- **Data curation, video active learning, and Antigravity agent**: Antigravity (`agy`) support for labeling, benchmarks, and RL env generation; video provenance tracking, leakage-safe splits, and Studio's end-to-end active learning from video workflow (`#/datasets/label/video`) (#423, #1236, #1238, #1241, #1246).
- **CPU AVX-512F & WGSL GPU kernel waves**: runtime-dispatched AVX-512F 16-wide ops and `6×32` SGEMM, generalized polyphase stride-2 conv, fused `StemV2`, `q8` / Wasm / GEMM / Winograd optimizations, WebGPU-portable `adagn_act` & `qk_rmsnorm_rope2d`, F16 tensor-core & direct halo convs, coalesced `space_to_depth_2x2`, inlined DFL decode stats, and faster RGB edge refinement & SEBF+DFL-Rank post-processing (#1207, #1209, #1215, #1228–#1235).
- **Interactive detector comparison & leaderboard export**: online/offline interactive detector plot and table in `site/` (`folo-detectors.html`) and SVG leaderboard chart export from Studio and saved CLI results (#1225, #1226).
- **`folo bench`**: vision benchmarks from the command line, in process or through a `folo serve` (catalog, list,
  create, show, delete, run a model or a file of predictions, follow an entry, stop it; docs/CLI.md, Vision
  benchmarks). It replaces 0.1.0's placeholder, which answered `not_implemented` (#387).
- **Examples split**: worked examples moved to the standalone [`himent12/folo-examples`](https://github.com/himent12/folo-examples) repository (#1032).

## 0.1.0 (2026-11)

The first public release: a from-scratch Rust vision framework with a YOLO-style detector, its own tensors, autograd,
CPU and GPU kernels, training, evaluation and export, driven from one `folo` binary, an HTTP API, an MCP server, FOLO
Studio (a web app) and FOLO Desktop (a native app).

Headline numbers, folo-n against Ultralytics yolo26n on an RTX 4080 SUPER and an i7-14700KF at 640×640
([docs/BENCHMARKS.md](docs/BENCHMARKS.md); FOLO in strict f32 unless noted):

| | folo-n | yolo26n (best configuration) |
|---|---:|---:|
| GPU forward, batch 1 (median) | **1.09 ms** | 4.95 ms |
| GPU forward, batch 16 | **2081 img/s** | 1454 img/s (TF32) |
| GPU end to end, batch 1 / batch 16 | **1.60 ms** (f32) / **2428 img/s** (f16 on tensor cores) | 6.92 ms / 615 img/s (fp16) |
| Training step, batch 16, f32 / AMP | **380** / **594 img/s** | 202 (TF32) / 252 img/s |
| Training step peak memory allocated, f32 / AMP | **3467** / **2022 MiB** | 4517 / 2646 MiB |
| CPU forward, batch 1 | **12.7 ms** | 22.8 ms |
| CPU end to end, batch 1 | **13.6 ms** | 24.8 ms |
| COCO val2017 AP, from scratch on COCO alone (`folo-n-coco-v5`, 128 epochs, 96 of them distilled from folo-s) | 0.370 | 0.409 (Objects365 + 245 COCO epochs) |

The end-to-end rows are on trained weights (the published `folo-n-coco`, 50 epochs) since the third optimisation
round: random weights pass no candidate, so candidate-first prediction would skip the box branch. The CPU row's 13.1
ms before it was on random weights; on trained weights the round's starting build (e5a6ccf0) reads 13.58 ms and `main`
13.57 at 60 calls per run, a tie, and 13.88 and 13.04 at 200 calls (−6%).

The entries are in two groups. **The foundation** is what the first internal build of 0.1.0 had. **Since the first
build** is what landed after it and before the release went public; where it replaces something in the foundation
(Studio's and Desktop's UI frameworks, the `auto` optimizer rule, the speed numbers) the later entry is the current
one.

### Since the first build


#### Stress round of Studio and Desktop
Sixteen agents used one area each of Studio, FOLO Desktop and the server as a hard user would and fixed what broke,
with regression tests.
- **Desktop and the server it talks to**: Desktop opened before `folo serve` catches up once it answers on every
  screen; a run's event stream that goes silent ends instead of freezing the run page; a `FOLO_TOKEN` in the
  environment no longer locks Desktop out of the server it starts; pages and images that failed while the server
  was away load again once it is back, in Studio too.
- **Big datasets and long sessions**: Desktop's image cache has a byte budget (the inspector held every full-size
  image it showed), failed images are retried, and tiles in view load first after a fast scroll; Studio cancels the
  thumbnails scrolled past and no longer refetches every run's metrics on each visit past 200 runs.
- **Bad state has a way out**: corrupt Studio preferences are put back to their defaults; in Studio a screen that
  throws and answers of the wrong shape show an error instead of a blank or frozen page; one bad value in Desktop's
  `desktop.json` no longer throws away the whole file; a damaged `datasets.json` is shown as such, not as "No
  datasets yet".
- **Registering datasets**: a folder that is not a dataset is refused without first walking its whole tree, and
  without holding up dataset deletion meanwhile; the folder above a dataset points to it, Windows device names such
  as `NUL` can be dataset names, and a copied run folder no longer lists its run twice.
- **Desktop text fields and keys**: Shift+Home/End, Ctrl+Shift+arrows and Ctrl+Delete work, an IME message no longer
  deletes the selection, and Esc, Enter and Ctrl+Enter work in the Benchmarks forms.
- **Studio and Desktop agree**: chart axes, ages, an unreadable dataset and the samples' starting confidence read
  the same in both apps; with no dataset yet, Studio's empty pages and Desktop's New run lead to Add dataset; Studio
  says how many epochs an early-ended run's model trained.

#### Usability pass
Testers used Studio, FOLO Desktop and the server as people would and wrote down what got in the way; these are the
fixes.
- **Lists that stay current**: the models list catches up on every screen (Models, the Playground, a model page,
  Overview's Best models) when a run ends or is deleted, and when the tab is shown again; the Datasets list reads
  again after a change; Overview reads the sidebar's run list, so the two never disagree.
- **Runs**: Remove from queue deletes a run that never started (`DELETE /api/runs/{id}`, Studio and Desktop) instead
  of leaving a "Stopped" run with Resume; a run stopped before its first epoch says so and offers Start again; a run
  the server's shutdown stopped says "Interrupted" (`error_code: "interrupted"`); a failed run says what went wrong in
  plain words; "Epoch 1 of 5" everywhere, with no time left shown until the first epoch is done; run names are tidied
  as typed and capped at 64 characters (server, Studio and MCP); the Runs list sorts, keeps its state on Back, shows
  durations, row menus and its compare checkboxes; the log has one line per epoch.
- **A removed dataset is still named**: runs record their dataset's name and classes (`Run.dataset`), so their pages
  and every list say "shapes (removed)" instead of an id or "deleted dataset".
- **Datasets**: a folder that was moved is marked "Folder missing" with Remove from FOLO, never as deleted; pasted
  paths in quotes are taken and relative ones refused (datasets and labeling); default names are tidy and unique;
  removing a generated sample set can delete its images too (`?files=true`, refused while any run is active, another
  dataset reads them (also through a folder link) or what another dataset reads cannot be checked); a dataset registered again while runs use it gets its id back, and an id never moves to another
  dataset (tombstones in `datasets.removed.json`, so `datasets.json` stays the list older versions read); a folder of
  unlabeled images points to Label images; health guidance and counts that are true ("1 class").
- **Not found and errors**: one not-found state for every deleted run, model, dataset, benchmark and labeling job;
  error states name what could not be loaded; a real offline state that recovers by itself, its notice in the top bar;
  Studio no longer falls back to demo data by itself: a server that is slow to answer or not there shows "Server
  offline" and is asked again until it answers (demo data only with `?mock=1` or Settings › Use demo data), and an
  address that answers but not as FOLO (another program, a 404 page, a sign-in wall) says so instead; server
  hints written for agents stay out of people's way; messages that start with an identifier keep its case.
- **Dialogs and small things**: a double-click that opens a dialog no longer closes it; closing a dialog after its
  notice changed tone no longer throws; toasts expire and never stack; Back and Forward restore the scroll position;
  New run keeps its draft (for the server it was made on), follows a changed link and never starts on Enter alone; a
  dataset whose folder is missing cannot be picked to train; the Playground keeps its image, follows an edited URL,
  opens on the best model, marks a model's first (cold) prediction and lists one set of image formats; labeling has a
  reviewed state (Looks right, Enter; with changes, Enter or Ctrl+S saves).
- **FOLO Desktop**: delete runs and datasets with a confirmation; says when `folo serve` is lost; empty Runs and
  Models say what to do first; picks the best model by default; Studio's wording for learning rate, loss, plurals and
  stopped runs; a removed dataset by name.
- **GPU memory**: the server reports a Vulkan GPU's memory size (`/api/system` `memory_bytes`), and `folo doctor`
  prints it.

#### Studio on fw
- FOLO Studio no longer runs on Svelte: it runs on **fw**, our own UI framework (`web/framework/`): JSX compiled at
  build time into cloned DOM templates with one fine-grained binding per dynamic part, on a push-pull signal graph,
  with Svelte 5's semantics where Studio relied on them (scoped CSS with Svelte's exact selector rewriting, event
  delegation, `bind:`, transitions, effect and creation order). Every screen and state looks exactly as before: all
  1193 screenshot states of the Svelte app were matched pixel for pixel, and the DOM too (ids included) except where
  the Svelte app had a bug (the command palette kept a page's commands after leaving it) or was not deterministic.
- Faster and lighter, measured on the production build against the Svelte app (`scripts/perf.mjs`, in-browser mock):
  first paint 36–52% sooner on every main screen, 18–67% less script on a cold load, 21–30% less JS heap, 33–43% fewer
  DOM nodes, startup JS 58 KB instead of 430 KB gzipped (each screen is a chunk of its own, the first one requested
  before anything else runs), and on a live run 55% less script per second (83% less on Overview).
- Each screen's chunk loads when it is first needed (or ahead: a link hovered, the palette opened, idle time).
- Tooling: `npm run check` is `tsc` (strict) instead of svelte-check, plus the token, contrast, icon and spacing
  checks; `scripts/parity.mjs` compares a shoot of the app with a stored one, and `scripts/perf.mjs --ref <git ref>`
  measures the app against another version's build. The lucide icons Studio draws are vendored
  (`web/framework/icons/lucide.json`); Svelte, svelte-check and @lucide/svelte are no longer dependencies.

#### Pretrained weights
- The weights releases `weights-v1` (`folo-n-coco`) and `weights-v2` (`folo-n-coco-v2`) are published.
- **folo-s COCO weights**: `folo-s-coco` and `folo-s-coco-f16` (release `weights-v3`), folo-s trained from scratch
  on COCO train2017 for 56 epochs on one rented GPU, val2017 **AP 0.416 / AP50 0.580** (pycocotools-exact,
  cross-checked with pycocotools; f16 the same), 0.05–0.06 AP behind the published YOLO11s / YOLO26s
  ([examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md#folo-s-56-epochs-on-a-rented-gpu)). `folo weights pull folo-s-coco`.
- **MuSGD validated at scale**: that run is the first in which `auto` resolved to MuSGD (rule 3: lr0 0.01,
  momentum 0.9, warmup_bias_lr 0) at full scale; it trained without a non-finite batch. One run with no SGD twin:
  it shows the recipe works, not how much it gains over SGD on full COCO.
- The 300-epoch folo-n COCO run stays paused at epoch 62 (`folo-n-coco-v2`, AP 0.317); it can be resumed from its
  checkpoint.
- **folo-n COCO weights v3**: `folo-n-coco-v3` and `folo-n-coco-v3-f16` (release `weights-v4`), `folo-n-coco-v2`
  annealed for 16 more epochs (SGD, learning rate decayed linearly to 1%, mosaic off for the last 8), 78 epochs in
  all: val2017 **AP 0.340 / AP50 0.487** (pycocotools-exact; f16 0.339), the best folo-n weights at that publication
  ([examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md#v3-v2-annealed-for-16-epochs)). `folo weights pull folo-n-coco-v3`.
- **folo-n COCO weights v4**: `folo-n-coco-v4` and `folo-n-coco-v4-f16` (release `weights-v5`), folo-n from random
  init on COCO train2017 for 64 epochs (`auto` rule 5, MuSGD, AMP), epochs 33–64 distilled from the frozen
  `folo-s-coco` (`folo train --teacher`): val2017 **AP 0.356 / AP50 0.509** (pycocotools-exact), +0.016 over v3 by a
  paired bootstrap, the best folo-n weights at that publication. One seed; no data beyond COCO train2017 in student or teacher
  ([examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md#v4-64-epochs-the-second-half-distilled-from-folo-s)).
  `folo weights pull folo-n-coco-v4`.
- **folo-n COCO weights v5**: `folo-n-coco-v5` and `folo-n-coco-v5-f16` (release `weights-v6`), `folo-n-coco-v4`
  continued for 64 more epochs on COCO train2017 with the frozen `folo-s-coco` teacher (`folo train --weights
  folo-n-coco-v4 --teacher folo-s-coco`, the fused distillation kernel, `auto` rule 5, AMP; 128 epochs in all):
  val2017 **AP 0.370 / AP50 0.525** (pycocotools-exact; f16 0.370), +0.014 over v4 by a paired bootstrap, the best
  folo-n weights. No teacher-free continuation was run, so the gain is the 64 epochs and the teacher together; one
  seed; no data beyond COCO train2017 in student or teacher
  ([examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md#v5-v4-continued-for-64-epochs-with-the-folo-s-teacher)).
  `folo weights pull folo-n-coco-v5`.
- **Fine-tuning benchmark** (`bench/finetune/`, docs/BENCHMARKS.md, Fine-tuning on small datasets): FOLO's COCO
  weights against Ultralytics' YOLO26 of the same size on four small public datasets, three seeds each, both trained
  on the same rented GPU type and scored by one pycocotools scorer. folo-n is level with YOLO26n on three of them
  and 0.020 AP behind on BCCD; folo-s is 0.020 behind YOLO26s on BCCD, level on pills, and ahead on signatures
  (0.012) and brain-tumor (0.080, where YOLO26s does worse than YOLO26n).
- `folo weights pull` downloads over plain HTTPS first, without credentials (streamed, redirects followed, a stalled
  connection fails after 60 s, a progress line on a terminal), so it needs nothing but the `folo` binary. A refused
  download (`404`: a draft, a missing release, a private fork) falls back to `gh release download`. When `gh` is
  missing or fails then, one `gh_failed` error says both. No network, a
  timeout, a server error or a cut download is the new `download_failed`, without a fallback. The checksum and
  `.folo` checks are unchanged: nothing is installed unless both pass. `--json` adds `via` (`https`, `gh`, `null`).
- `FOLO_WEIGHTS_BASE_URL` downloads from a mirror (`<base>/<tag>/<file>`), `FOLO_GH` names the GitHub CLI program.
- The QUICKSTART has the two-command path to a first fine-tune (`folo weights pull folo-n-coco-v5`, then
  `folo train --weights folo-n-coco-v5`); `train` still never downloads by itself, and its hint says what to run.

#### Vision benchmarks
- Make a benchmark from your own labeled images and run **any vision model** on it: a FOLO model, Claude Code or
  Codex looking at the images, or predictions from a model that runs anywhere else
  ([docs/BENCH.md](docs/BENCH.md); HTTP API under `/api/bench`, feature `vision_bench`; **Benchmarks** in
  Studio). A benchmark is frozen (images and truth copied in, a fingerprint over all of it) and carries a plan of
  stress conditions: twelve deterministic image changes (low light, overexposure, low contrast, defocus, motion
  blur, sensor noise, haze, colour cast, JPEG compression, low resolution, distance, occlusion) at severities 1
  to 5, served as the same bytes to every contestant. A coding agent can design the plan from the benchmark's
  description and a few of its images (one request).
- Every entry gets a score from 0 to 100 made of five axes with exact definitions: accuracy (mAP@0.5:0.95 with a
  bootstrap interval), robustness (the accuracy kept under the plan's conditions), self-labeling (the share of
  objects it labels by itself while 9 in 10 labels are right), calibration (1 − ECE) and localization. Studio
  shows the leaderboard with every entry's interval on one scale, and per entry where the score comes from, the
  accuracy kept per condition and severity, the reliability diagram, the label curve and the images it gets most
  wrong; two to four entries compare side by side.
- **Self-improvement loops** test whether a model can teach its successor: the model labels a pool of images by
  itself, a student (the same or a larger architecture) trains on those labels alone, the benchmark grades the
  student, and the student is the next generation's teacher. No true label enters training or the choice of the
  best checkpoint; the verdict is read against the first teacher's interval.
- New crate `folo-bench` (conditions, plans, scoring): pure, deterministic for every thread count, each number
  tested against a hand-worked case.

#### Engine: third optimisation round
- New algorithms, measured against the build before them with the two alternated run by run
  ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#hill-climb-3-2026-11-13), notebooks `docs/notes/hill/r3-*.md`; #253 to
  #260).
- **Candidate-first prediction** (CPU and GPU): the class branches run on every pixel, the box branch only where a
  class passes `conf`, with the same detections bit for bit. On trained weights: on the GPU a batch of 16 is 4–11%
  faster end to end (folo-n's f32 batch of 640×640 images ties); on the CPU 1280×720 frames 5% and a batch of 16
  images 8–14%, while folo-n's 640×640 batch-1 row ties at 60 calls per run and is 6% faster at 200.
- **Forward plans** on the GPU: a `Predictor` records its prediction once per input shape and replays it as a flat
  list of dispatches (`FOLO_GPU_NO_PLAN=1` turns it off). With candidate-first, folo-n end to end at batch 1 on
  640×640 images: 1.77 → 1.60 ms in f32, 1.51 → 1.33 ms in f16 on tensor cores (trained weights); the batch-1
  forward on tensor cores 0.94 ms with plans off, 0.845 ms with them.
- **`predict_batch` on a rect canvas** when every image shares one: 16 frames of 1280×720 run at 640×384, 25–32%
  faster on the GPU for folo-s, 27–36% on the CPU (both with candidate-first). Batches of mixed canvases are padded
  square as before.
- **Box fusion, opt-in** (`--fusion vote|dfl`, `--fusion-iou` on `folo val` and `folo predict`): moves each kept
  box's edges to a weighted mean of the candidates of its class that overlap it (IoU at least `--fusion-iou`),
  `dfl` weighting each side by the certainty of its DFL distribution. `--fusion dfl --iou 0.65 --max-det 1000` adds
  0.0025 to 0.0043 COCO AP on the published weights (`folo-n-coco-v3` 0.340 → 0.343). Off by default.
- **Consensus score, opt-in** (`--score consensus` on `folo val` and `folo predict`, with or without `--fusion`): scales
  each kept box's score by the score mass of its same-class cluster. +0.0021 COCO AP on `folo-n-coco-v5` (+0.0019 on top
  of the fusion), +0.0012 on `folo-s-coco`, whose AP_L falls. The returned scores are on a new scale: `--conf` still
  filters the class score, but a threshold on the returned score means something else with it on. Off by default.
- The validation metrics score boxes clipped to the image (the trainer's internal mAP; COCO numbers unchanged).
- **The CPU buffer cache evicts lengths that have gone unused** when it is full. Before, a process that had filled it
  (1 GiB) allocated every buffer of a later workload fresh on each call: with the rect batches, folo-s single
  1280×720 frames ran 24–29% slower after another model's `predict_batch` in the same process. Now 26.4 → 21.3 ms for
  those frames, and a batch of 16 such frames after other batches 264 → 195 ms (folo-n 89 → 69 ms)
  (docs/BENCHMARKS.md, Rows worse than e5a6ccf0).

#### Engine: second optimisation round
- Faster again, measured against the build before it with the two alternated run by run
  ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#hill-climb-2-2026-11-12), notebooks in `docs/notes/hill/`; #181 to #207):
  folo-n batch-1 GPU forward 2.13 → 1.14 ms in f32 and 1.85 → 0.95 ms in f16 on tensor cores, batch 16 1619 → 2081
  img/s (f32) and 3081 → 4159 (tensor cores); the training step 333 → 380 img/s in f32 and 544 → 594 with `--amp`; a
  whole `folo train` epoch 358 → 388 and 553 → 613 img/s; CPU forward at batch 1 15.2 → 12.7 ms. folo-s now beats
  yolo26s at batch 16 too (819 and 1799 img/s; both were ties).
- **`auto` picks MuSGD for every run** (rules 4 and 5, docs/MODEL.md §8.2): lr0 0.01, momentum 0.937, a bias warmup
  from 0.1, and for runs from scratch step weights 0.5 / 0.5. On the COCO subset used to compare trainers it reaches
  AP 0.123 where the rule before reached 0.076. MuSGD's Muon step runs in fused kernels, so with `--amp` its
  step-time overhead over SGD fell from about 23% to under 1% for folo-n, and from 21% to 8% for folo-s. A resumed
  run keeps the rule it started with.
- **Start-up**: `folo train` on COCO reaches its first optimizer step in 1.3 s with warm caches (was 36.5 s): the
  dataset scan and the compiled pipelines are cached, and pipelines compile on worker threads from a recorded kernel
  list. `folo val` on COCO val2017 takes 4.5 s (was 8.0 s).
- **`--cache ram`** keeps decoded images in memory: 6.5× the loader's throughput on 1080p JPEGs.
- Checkpoints are written on a writer thread; the epoch event still waits for the files.
- CPU inference: 3×3 stride-1 convolutions run as Winograd F(2×2, 3×3) where that measured faster, conv weights are
  read in place, and max pooling makes no index tensor in inference.
- Slower: the very first mixed-precision epoch on a machine (no kernel list yet and a cold driver shader cache) takes
  about 1.6 s longer (23 s instead of 21 s); every later run compiles in the background.

#### Engine: first optimisation round
- Faster everywhere the GPU is used, measured against the previous build on the same machine
  ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#hill-climb-2026-11-09), notebooks in `docs/notes/hill/`): folo-n
  batch-1 GPU forward 2.88 → 2.09 ms, end to end at batch 16 960 → 1898 img/s on tensor cores, the training step 242
  → 327 img/s in f32 and 345 → 537 with `--amp` (folo-s 121 → 151 / 194 → 273), a whole `folo train` epoch 216 → 347
  img/s (f32) and 302 → 500 (AMP), `folo val` on COCO val2017 29.6 → 8.9 s with the same mAP. On the CPU the training
  step is 25% faster and `predict_batch` 32–47%; batch-1 latency is unchanged.
- **`--optimizer musgd`** (Ultralytics 8.4's MuSGD: a Muon-orthogonalised update plus SGD) and two `auto` rule
  changes: rule 2 floors the AdamW LR of short runs at 0.001 (80-class runs from scratch learned almost nothing at
  the old 0.000119), rule 3 picks MuSGD for runs over 10,000 iterations (its +0.031 AP over SGD on the COCO proxy was measured with `--optimizer musgd` at momentum 0.937 and warmup_bias_lr 0.1; rule 3 ships momentum 0.9 and warmup_bias_lr 0, and no measured run has resolved `auto` to MuSGD (the proxy's 6,260 iterations and the shapes gate resolve AdamW), so the shipped rule-3 recipe itself had not been validated by a run when this merged; the folo-s COCO run under Pretrained weights, above, has since run it at full scale). Checkpoints resume with the rule they were
  started with (`TrainConfig.auto_rule`; a missing field is rule 1), so resumed runs keep their optimizer;
  `--set auto_rule=2` keeps SGD for a new long run. `--set KEY=VALUE` sets any `train` config key.
- The data loader defaults to up to 16 workers (was 8); the next epoch's loader starts once the previous epoch has taken
  its last batch (it works during validation and the checkpoint writes), and checkpoints download in one transfer
  per dtype and 128 MiB chunk.
- The GPU submits its command batch every 64 dispatches (was 1024), starting at 16 after an idle wait so the GPU
  starts early (`FOLO_GPU_FLUSH_EVERY` overrides it); `FOLO_GPU_PROFILE=1` turns on the per-kernel GPU timer
  (docs/GPU.md, Profiling).
- Gradient clipping runs in three multi-tensor kernels. A GPU run resumed from a checkpoint written by an earlier
  build continues normally, but not bit-identically to how that build would have continued while clipping is active
  (the sum of squares adds in another fixed order); resume within one build stays bit-exact.
- CPU `predict_batch` runs a batch as concurrent forwards of two images; each image's predictions are those it gets
  alone.

#### Cloud compute
- Train a run on a GPU that is not in this machine: one rented from **RunPod** for the length of the run, or
  another FOLO server of yours (`remote`). The run stays a run of this server, with the same metrics, logs,
  samples and models ([docs/CLOUD.md](docs/CLOUD.md); `TrainConfig.compute`, HTTP API under `/api/cloud`,
  feature `cloud`; `folo cloud`; MCP `cloud_*` tools; Settings → Cloud and New run → Run on in Studio and
  Desktop).
- Nothing rented is left behind: every instance is written to a ledger before the provider is asked for it,
  released on every way out of a run (also a crash or a bug), terminated with retries until the provider confirms,
  and bounded by the run's time limit (`compute.max_hours`), which the instance also enforces on itself.
- A cloud run that trains does not need this server: close the laptop, and the next `folo serve` follows it again
  and fetches what it missed. A stopped or failed one resumes on a new instance from the checkpoint copied here.
- `folo serve --token` (bearer auth for a server that listens beyond loopback), `/api/uploads` (datasets and
  weights in retryable parts), cursors on a run's metrics and logs, `Range` on weights downloads and `checkpoint`
  on `POST /api/runs`: what makes any FOLO server usable as a worker, and useful on their own. `folo mcp --server`
  takes `--token` and `https://`.
- **RunPod checked against the real service** (2026-11-10, docs/CLOUD.md, *Checking a provider against the real
  service*): runs trained on rented A40 pods from launch to the weights in the local run folder, and what the real
  pods showed was fixed:
  - A pod found no GPU: the Vulkan manifest the NVIDIA runtime mounts names the driver's GLX library, which gives
    no device without an X server. The worker's setup now checks `folo doctor` and falls back to the driver's EGL
    library.
  - A worker that cannot be downloaded (a release that is not published, a private repository) is found before a
    pod is rented: the run fails with `cloud_boot_failed` at once, and the connection says so in Settings → Cloud
    and `folo cloud connections`. Before, the pod was rented and the run waited 15 minutes.
  - A pod whose setup fails terminates itself; the run now says so within seconds instead of at the boot timeout.
  - `weights/last.folo` could not be copied while epochs were shorter than its download (every attempt met a
    newer file), and each attempt held up the live metrics and a stop by about 10 seconds. A download now takes
    the rest of a file in one request when it fits (a file replaced in between: all of it in one), the copy runs
    on a thread of its own, and a failed one is tried again a minute later.
  - RunPod's proxy answered an upload with its own `404` a second after the worker had answered; such an answer
    is now tried again instead of failing the run with `cloud_sync_failed`.
  - A run whose pod ended while nothing followed it fails with `cloud_instance_lost` (it can be resumed), not
    `cloud_sync_failed`, and the cost of an instance that was gone when FOLO looked again is counted to when it
    should have terminated itself, not to the next start.
  - `Run.cloud.cost_usd` is there from the first phase (it was empty for the first minute of training), and a
    run's log says when its worker stops answering and when it answers again.
- New run's GPU menu lists the offers that can start first (a provider's cheapest are mostly out of stock), in
  Studio and Desktop.
- **FOLO Desktop**: the sidebar counts the runs that train as a chip (`Runs  2`) instead of a pulsing dot and
  "2 live", live marks breathe instead of throwing rings, and a connection's warning wraps under its row.
  **Studio**: Settings → Connection says `Connected` with a check, as its cloud connections do, instead of a
  ringed dot and "Live".

#### Agent labeling
- Unlabeled images to a dataset: `folo serve` hands a set of images to **Claude Code** or **Codex** on the
  server's machine, Studio shows every box for review and correction, and the labeled images become a
  registered YOLO dataset ([docs/LABELING.md](docs/LABELING.md); HTTP API under `/api/label`, feature
  `agent_labeling`).
- Built to be cheap: one model request per batch of images with the agent's tools, config, MCP servers and
  session switched off (a Claude Code call's fixed cost is a few hundred tokens; Codex's drops from about
  20000 to about 8000), images scaled to at most 1024 px, and a run that ends on the first failure another call
  would only repeat. On 24 COCO photos the default (Claude Code, Haiku) found 79% of the objects with 92% of its
  boxes right for under a cent.
- From an agent or a script: ten MCP tools (`create_label_job`, `start_labeling`, `label_status`,
  `view_label_image`, `set_label_boxes`, `review_label_images`, `export_label_dataset`, ...; about 13 KB of
  `tools/list`) and the `label_folder` prompt let Claude Code or Codex run the whole loop, including the review:
  `view_label_image` returns the image with its boxes drawn and numbered, boxes are in pixels of that view, and
  edits name the revision of the boxes they were made on. `folo label` does the same from the command line with
  `--json` (docs/CLI.md, Labeling). `GET /api/label/jobs/{id}/images` takes `reviewed` and `ids` (feature
  `label_image_filters`); `PUT /api/label/jobs/{id}/images/{image_id}` takes `expect` and
  `POST /api/label/jobs/{id}/review` marks many images in one save (feature `label_revisions`, `409
  label_boxes_changed`). A label run has a unique `id`, and `GET /api/health` lists the `features` without
  `/api/system`'s hardware probe.

#### Desktop
- The window works on Windows: Minimize, Maximize and Close in the title bar, dragging and double-clicking the
  title bar (and the sidebar's FOLO row) did nothing, so the window could not be maximized. They work now, and so
  does resizing from the top edge; also with the command palette or a dialog open, which stays open.
- Full screen: `F11`, or Toggle full screen in the command palette; the title bar's buttons work in full screen
  too (Restore leaves it).
- The window opens where it was closed: its size, place and maximized or full-screen state, and the theme, are
  kept in `~/.folo/desktop.json` (not for `--scenario`, `--width` or `--height`). It reopens on the display it
  was on, also with displays at different scales; a place on a display that is gone opens centred on the main one.
- FOLO Desktop runs on its own UI framework, **folo-ui** ([apps/desktop/ui/README.md](apps/desktop/ui/README.md)),
  instead of GPUI. Nothing you see changes: the same screens, layout, text, colours, keys and window behaviour.
  It is lighter: the UI renders on the CPU and redraws only what changed. Measured against the GPUI app on the
  same PC ([apps/desktop/ui/PERF.md](apps/desktop/ui/PERF.md)): the first frame in 70 ms instead of 442 ms, no
  GPU memory or GPU load (GPUI held 48–93 MB and kept 34 % of the GPU busy on a live run), a working set of
  58–69 MB instead of 90–100 MB and private memory of 42–53 MB instead of 153–166 MB, a live training run's page
  at 9 % of one core instead of 103 %, a smaller binary (the shipped build 30.4 MB instead of 33.9 MB) from 168
  crate versions instead of 465, and a clean release build in 140 s instead of 194 s.
- For developers: folo-ui keeps GPUI's API for what the app uses, so the app's code reads as before; the
  vendored GPUI and its patch are gone. `tools/shoot.ps1` and `shoot-all.ps1` render headless through
  `folo-desktop --shot` (no window, no cursor; all 98 shots in a few seconds, `-Scale` instead of the display's);
  `capture.ps1`, `capture-all.ps1` and `perf.ps1` check the real window off screen. CI now also builds and tests
  the app on Linux, renders a headless screenshot there, and type-checks folo-ui for macOS.

#### Server
- DNS rebinding: a server on loopback (the default `--host 127.0.0.1`, also `--mock`) answers only requests whose
  `Host` is `localhost`, `127.x.y.z` or `[::1]` (any port, any case). A website whose name re-resolves to 127.0.0.1
  could read every dataset, image and weights file and start agent labeling from a visitor's browser; such requests
  are now `403 forbidden_host` before any handler runs, GETs, SSE and Studio's files included.
  `folo serve --allow-host NAME` (repeatable) adds a name for a tunnel or reverse proxy that keeps its own `Host`. A
  server bound beyond loopback (`--host 0.0.0.0`, cloud workers) is not checked: use `--token` there.

#### Repository map
A map for newcomers to the code, and two moves that make the code match it.
- `docs/ARCHITECTURE.md` is now a short map: the repository, the crates, the main flows and a "Where do I change
  ...?" table. `docs/CORE.md`, `docs/VISION.md` and `docs/SERVER.md` take folo-core, folo-vision and folo-server in
  depth, and `docs/README.md` indexes every doc by task.
- Every crate has a README, and so do `crates/`, `bench/`, `tools/`, `scripts/` and `examples/`. The README's
  architecture diagram shows all 14 crates, and a table links each top-level folder.
- folo-server's `/api/bench` handlers moved from `bench/http.rs` to `routes/bench.rs`, next to the other areas;
  `folo serve`, `folo mcp` and `folo doctor` moved out of folo-cli's `main.rs` into modules of their own.

### The foundation

#### Engine
- folo-core: tensors, views, dtypes, autograd with finite-difference gradient checks, CPU kernels (GEMM about
  1 TFLOPS, AVX2 epilogues, pack-free conv, deterministic reductions) and a backend registry (#11, #39, #55, #137).
- folo-gpu: wgpu compute (Vulkan, DX12, Metal, WebGPU) with its own WGSL kernels: tiled SGEMM (about 31 TFLOPS),
  implicit-GEMM conv, fused Conv+BN+SiLU, BatchNorm and optimizer kernels, a buffer pool, whole models on the GPU
  (#10, #31, #38). f16 inference (#80) and opt-in tensor-core f16 GEMM and conv on cooperative matrices (#89).
- folo-nn: layers, init, SGD and AdamW, LR schedules, EMA, `.folo` weight files (a safetensors-compatible format,
  docs/FORMAT.md) (#1, #21).
- folo-vision: the folo-n/s/m/l/x detector family (#4, #28), box ops, IoU family, NMS, decode, task-aligned assigner,
  mAP and confusion matrix with pycocotools parity (#5, #15, #20), the NMS-free one-to-one head, `--head o2o` (#109).
- CPU end to end under the yolo26n bar: fused letterbox, a direct stem conv, in-place parallel decode (#127); per-core
  conv efficiency (B packing, stride-2 phase split, register epilogue) (#137).

#### Training
- Detection loss (TAL + BCE + CIoU + DFL), the trainer and predictor; the shapes gate passes on CPU and GPU
  (#27, #33). Resume (bit-exact), EMA, mosaic and the usual augmentations; the folo-data pipeline with YOLO and COCO
  readers, statistics, checks, conversion and synthetic datasets (#8, #29).
- GPU training end to end with the loss and assigner on the device (#46); mixed-precision training, `--amp`, on
  tensor cores with dynamic loss scaling (#101).
- COCO 2017 support with 6x less loader memory, a pycocotools-exact COCOeval and `folo weights` to pull pretrained
  weights (#72); `folo-n-coco`, val2017 AP 0.314 / AP50 0.455 after 50 epochs from scratch, in the release
  `weights-v1` (#128; a draft when 0.1.0 was cut, published on 2026-11-11).
- Short-run schedules, timing split and other dogfooding fixes (#69, #99).

#### Inference and export
- `folo predict` and `folo val` on CPU or GPU, `--half` and `--tensor-cores` for f16 (#33, #80, #89).
- Export to `.folo` (f32 or f16) and to ONNX (opset 17, f32 or f16, raw or decoded, static or dynamic shapes),
  parity-tested against onnxruntime in CI (#87).
- folo-wasm: the detectors in the browser on WebGPU or the wasm CPU, about 14 ms for folo-n at 640 in Chrome (#51);
  shipped inside the release builds' Studio (#78) and, from this release, as the `folo-wasm.tar.gz` asset.

#### Server, API and MCP
- `folo serve`: an axum HTTP + SSE API (docs/API.md, types in folo-api) with real datasets, runs, models, evaluation,
  export and predict, plus `--mock` demo data (#7, #42, #60).
- Capability reporting in `/api/system` (f16, tensor cores, AMP) (#108); `head`, `trained_with`, `precision` and
  `fused` on models (#117, #123); operating-point confidence, the resolved optimizer, queue control and ONNX download
  (#129); measured throughput, run estimates and a benchmark probe (#130); evaluation provenance (#138).
- `folo serve` releases a run's GPU memory when it ends and an idle model's after inference, lists published weights
  as models and refuses `--amp` up front where it cannot run (#140).
- `folo mcp`: an MCP server (rmcp, stdio) with 18 tools, `folo://` resources and prompts, embedded or proxying a
  running `folo serve`, able to drive real training end to end (#2, #36, #49).
- The CLI is agent-friendly: `--json` everywhere, stable exit and error codes, `folo describe --json`, `folo doctor`
  (#69).

#### Studio
- FOLO Studio (Svelte 5, its own design system) embedded in the `folo` binary: Overview, Datasets, Runs (live
  metrics over SSE, compare, resume), Models (evaluation, export) and the Playground, which runs models on the server
  or in the browser (#3, #6, #13, #19, #57, #70).
- Design-review rounds 1 to 23; one responsive system from phone to desktop, with blank-section and overflow QA in CI
  (#126, #135, #141).

#### Desktop
- FOLO Desktop, a native GPUI app with the same screens, a command palette, keyboard navigation and dark and light
  themes. It talks to `folo serve` over HTTP + SSE, starts `folo serve --mock` when no server answers, and runs local
  GPU or CPU inference in its Playground (#9, #32, #73).
- Design-review rounds 3 to 51 (#26 to #142).

#### Docs
- README, QUICKSTART, CLI, API, MCP, MODEL, FORMAT, DATA, GPU, NN, WASM, METRICS and BENCHMARKS, an agent cookbook
  and `llms.txt` (#71); a static docs site generated from the Markdown with search and link checking (#122).
- Three dogfooding reports and their fixes (#59, #93, #134).
- Release builds for Windows and Linux with the embedded Studio, install scripts, checksums and a draft-release
  workflow on self-hosted runners (#22, #78, #104).

### Known issues
- No macOS build yet: `install.sh` stops on macOS. Build from source there.
- COCO accuracy is behind the incumbent's published models, which had more data and longer schedules
  ([Accuracy](docs/HOME.md#accuracy)); a comparison at an equal COCO budget has not been run.
- `folo bench` exists but answers `not_implemented` in this release (it runs vision benchmarks since; see
  Unreleased); the speed numbers come from `cargo bench` ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
