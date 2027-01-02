# FOLO quickstart

This walkthrough takes you from installing FOLO to a trained detector: on synthetic data first, then on your own
YOLO or COCO folder. After that it covers fine-tuning, evaluation, export, FOLO Studio, and running the model in a
browser. The timings come from the reference machine (Windows 11, RTX 4080 SUPER, i7-14700KF). For the full flag lists, see
[CLI.md](CLI.md) or `folo describe --json`.

## 1. Get `folo`

On Linux and Windows (x86_64), install the [latest release](https://github.com/himent12/folo/releases/latest). It includes
FOLO Studio and needs neither Rust nor CUDA nor PyTorch.

```sh
# Linux with glibc 2.35 or newer, such as Ubuntu 22.04: installs ~/.local/bin/folo
curl -fsSL https://github.com/himent12/folo/releases/latest/download/install.sh | sh
```

```powershell
# Windows: also adds folo to your PATH
irm https://github.com/himent12/folo/releases/latest/download/install.ps1 | iex
```

- On Linux, the installer tells you if `~/.local/bin` is not on your `PATH` yet, and how to add it from the next login on.
  For the terminal that is open now, run `export PATH="$HOME/.local/bin:$PATH"`.
- If Windows says that `VCRUNTIME140.dll` was not found, install Microsoft's
  [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). Release 0.1.0 needs it. The current
  release workflow links it into the programs.
- For FOLO Desktop too, download
  [`install.ps1`](https://github.com/himent12/folo/releases/latest/download/install.ps1) and run
  `powershell -ExecutionPolicy Bypass -File install.ps1 -Desktop`.

This guide describes the current source, which can be ahead of the release. If `folo` does not know an option shown here,
look for it under [Unreleased](../CHANGELOG.md#unreleased) and in the newest entries, the files in
[changelog.d](https://github.com/himent12/folo/tree/main/changelog.d). What is listed there needs a build from source.

**Build from source** on macOS, or for the newest features. You need Rust stable:

```sh
git clone https://github.com/himent12/folo && cd folo
cargo folo doctor        # builds the CLI on first use (a few minutes), then prints the machine report
```

`cargo folo ...` is an alias for `cargo run --release -p folo-cli -- ...` (`.cargo/config.toml`). Every `folo`
command below works as `cargo folo` from the checkout. You can also put the built binary on your `PATH`
(`target/release/folo`, or `cargo install --locked --path crates/folo-cli`). See
[how to build with Studio](HOME.md#install).

On a computer with few cores the build takes much longer, and its last step can look as if it hangs. Use
`cargo install --locked --path crates/folo-cli --profile fast` there instead of `cargo folo`. It skips the optimisation
across crates. On a Mac with 3 cores and 7 GB of memory it took 18 minutes instead of 33. Then run `folo doctor` and the
other commands as `folo`: `cargo folo` would build everything a second time, the slow way.

**Check your GPU** with `folo doctor`. Training at speed needs a GPU with Vulkan, DX12 or Metal. The GPU kernels are
FOLO's own WGSL on wgpu. Without a usable GPU, `--device auto` falls back to the CPU, which is about 25× slower to train.
`folo doctor` lists your GPU adapters and the one FOLO picks (`FOLO uses [0] NVIDIA GeForce RTX 4080 SUPER
(Vulkan)`). To choose a different one, set `FOLO_GPU_ADAPTER=<index or name substring>`, or limit the backends with
`FOLO_GPU_BACKEND=vulkan,dx12,metal` ([GPU.md](GPU.md)).

If `folo doctor` shows only a software adapter, such as llvmpipe or WARP, and you use release 0.1.0, add `--device cpu` to
`folo train`, `folo predict`, `folo val` and `folo serve`. Otherwise they use that adapter, which is much slower than
FOLO on the CPU.

## 2. A first model on synthetic data

```sh
folo dataset synth datasets/shapes --images 1000 --imgsz 320
folo dataset stats datasets/shapes
folo train --data datasets/shapes --model folo-n --imgsz 320 --epochs 30
```

- `dataset synth` writes a labelled YOLO dataset of circles, squares and triangles: 800 train and 200 val images,
  in about 1 s. `--classes` takes up to 8 names, and `circle`, `square`, `triangle`, `star`, `ring`, `cross`,
  `hexagon` and `heart` each get their own shape.
- `train` uses the GPU when it finds one. Each epoch shows a progress bar (losses, img/s, ETA) and then one row of
  validation metrics. On the reference machine this run took 83 s and ended at **mAP50 0.955, mAP50-95 0.823** (two runs
  a day apart gave the same numbers; with the GPU shared with other jobs it took up to 139 s).

The run folder is `runs/<dataset>-<size>/`, here `runs/shapes-n/`. If that folder already exists, a numeric suffix
is added (`--project` and `--name` override both parts). It contains:

| file | what |
|---|---|
| `weights/best.folo` | the checkpoint with the best validation mAP50-95: EMA weights, optimizer and schedule |
| `weights/last.folo` | the latest epoch's checkpoint, for `--resume` |
| `metrics.jsonl` | every event of the run: each step's losses, each epoch's metrics, the logs |
| `results.csv`, `events.out.tfevents.*` | one row per epoch and TensorBoard scalars, if you ask for them with `--set trackers.csv=true` and `--set trackers.tensorboard=true` |
| `results.png`, `PR_curve.png`, `confusion_matrix.png`, `labels.png`, `train_batch0.jpg`, ... | plots of the training, the best validation and the data, if you ask for them with `--set plots=true` |
| `start/` | which files the run read and what it started from, if you ask for it with `--set start_record=true` ([FORMAT.md](FORMAT.md#start-record-of-a-run)) |
| `config.json`, `samples/` | the resolved settings, and validation predictions per epoch |
| `folo-train.json`, `train.lock` | marks the folder as a `folo train` run, and is held by the training process (what `folo stop` checks) |

On Windows, a copy or ZIP of a run that is still training must leave out `train.lock`: the training process holds it
open.

If you stop a run with Ctrl+C, it stops after the current batch and keeps the last finished epoch. Continue it,
bit-exactly, with `folo train --resume runs/shapes-n`.

## 3. Predict and evaluate

```sh
folo predict --model runs/shapes-n/weights/best.folo datasets/shapes/images/val --save runs/shapes-n/pred
folo predict --model folo-n video.mp4 --track --preset fast --half --save-video annotated.mp4 --json
folo val --model runs/shapes-n/weights/best.folo --data datasets/shapes
```

`predict` takes images, folders (searched recursively), video files (`.mp4`/`.mkv`/`.mov`/`.webm`/`.avi`/`.m4v`),
`rtsp://` or HTTP MJPEG camera streams, or `--stdin-rgb24 WxH` pipes and prints the boxes for each frame
([CLI.md](CLI.md#live-streaming-in-folo-predict)).
`--save DIR` writes annotated image copies, and `--save-video PATH` exports an annotated `.mp4`/`.mkv`/`.webm` video
with class labels, scores, and `#<track_id>` tags when `--track` is enabled (`ffmpeg` required for video/RTSP decoding
and video export; HTTP MJPEG and `--stdin-rgb24` work with zero external tools). Both `predict` and `val` default to `--preset balanced` ([VISION.md](VISION.md#inference-presets-and-device-profiling-preset)): when a checkpoint embeds `folo.rank_table` or `folo.edge_table` calibration metadata, `balanced` (and `accurate`) activate them automatically out of the box (including `iou_alpha = 0` for 27-feature IoU tables) without extra flags; otherwise `balanced` uses SEBF + DFL-Rank at IoU `0.78` on published COCO `o2m` models, SEBF at IoU `0.70` on custom `o2m` checkpoints (and plain top-k on `o2o` models), with `predict` defaults `--conf 0.25 --max-det 300` (`val` uses `--conf 0.001`). Pass `--preset fast` for plain NMS at IoU `0.70` (skipping embedded tables) or `--preset accurate` for higher accuracy (`folo profile` recommends a preset for your device and latency budget). On the 200 val images above, the mean was 9.2 ms per image end to end.

`val` reports mAP50, mAP50-95, precision and recall, overall and per class, computed as pycocotools does
([METRICS.md](METRICS.md)). Add `--split test` to evaluate on a test split. On a COCO dataset, `--coco` adds the
full COCOeval table (AP small / medium / large, AR); a YOLO dataset converts with `folo dataset convert`.

`--half` runs `val` and `predict` in f16 on GPUs that support it (`folo doctor` shows `shader-f16 yes`). On the CPU and on
other GPUs they stay in f32 and print a note. In our tests mAP stayed within 0.002 of f32. NVIDIA cards with tensor cores
use them by default (Vulkan driver 580 or newer). `predict` takes one picture at a time unless you pass `--batch`, and
`--half` [saves the most time](GPU.md#how-much-fp16-saves) with both, for example `--half --batch 16`. `val` already takes
32 at a time. Our published AP is measured in f32, so leave `--half` out when you compare with it.

On the CPU, `folo quantize` writes fused f32 weights with int8 calibration metadata (`<name>-int8.folo`) that `val`
and `predict` run with `--precision int8` ([MODEL.md](MODEL.md) §9.6).

`folo val` does not draw plots yet. From Rust, `ValConfig::plots_dir` saves a detector's precision–recall and F1 curves
and confusion matrices as images ([VISION.md](VISION.md#diagnostic-plots-plots)).

## 4. Train on your own data

FOLO reads YOLO, COCO, and Pascal VOC datasets as they are, including Roboflow exports. You can pass a folder, a
`data.yaml`, or a COCO instances `.json` ([DATA.md](DATA.md) has the detection rules). Images but no labels yet? Studio
can have Claude Code, Codex or Antigravity draw the boxes for you to review ([LABELING.md](LABELING.md)).

**YOLO**: images, plus one `.txt` per image holding `class cx cy w h` lines (normalised to 0–1):

```
my-data/
  data.yaml            # names: [cat, dog]   (optional: path, train, val, test)
  images/train/*.jpg   images/val/*.jpg
  labels/train/*.txt   labels/val/*.txt     # same file stems as the images; a missing file = background image
```

**COCO**: `annotations/instances_<split>.json` with the images under `images/<split>/`, next to the JSON, or in a
folder named after the split:

```
my-coco/
  annotations/instances_train.json   annotations/instances_val.json
  images/train/*.jpg                 images/val/*.jpg
```

Check the data before you spend GPU time on it:

```sh
folo dataset check my-data --fix-dry-run   # every broken label, corrupt image, duplicate, out-of-range box; exit 1 if any
folo dataset stats my-data                 # class balance, box sizes, boxes per image
folo dataset convert my-coco my-yolo --to yolo   # convert between YOLO, COCO, and Pascal VOC (images copied unchanged)
```

Then train. The defaults follow [MODEL.md](MODEL.md) §8: 100 epochs, batch 16, 640 px, `--optimizer auto`, mosaic
with the last 10 epochs mosaic-free, HSV, flips, scale and translate jitter, and early stopping after
`--patience 100` epochs:

```sh
folo train --data my-data --model folo-s --epochs 100 --imgsz 640
folo train --data my-data --model folo2-l --recipe frontier --amp          # zero-teacher V2 CNN frontier recipe
folo train --data my-data --model folo2-l --recipe vit --amp               # zero-teacher V2 ViT+STA + auto AdamW/LLRD
folo train --data my-data --recipe convnext --amp --weights convnext_s.folo   # V2 with a pretrained ConvNeXt backbone
```

Things to know:
- **Zero-teacher recipes (`--recipe`)**: pass `--recipe frontier` for V2's full zero-teacher CNN stack or `--recipe vit` for a scale-matched ViT+STA backbone (`vit_t` on `n`/`s`, `dinov2_s_reg4` on `m`/`l`/`x`) with gradient checkpointing and automatic `AdamW` + LLRD (`auto` rule 7). `--recipe convnext` does the same with a ConvNeXt backbone (`convnext_t` on `n`/`s`/`m`, `convnext_s` on `l`, `convnext_b` on `x`); [`scripts/convert_backbone.py`](../scripts/README.md#convert_backbonepy) writes its pretrained `--weights`. Any explicit flag or `--set key=val` cleanly overrides the recipe.
- **Training from scratch**: `--model folo-n` to `folo-x` train V1, the earlier architecture. `--model folo2-n` to
  `folo2-x` train V2, the new one. The recipes above work only with V2 ([names and architectures](MODEL.md#model-names-and-architectures)).
  The standard V1 Nano has 2.6 M parameters and 6.5 GFLOPs at 640, and Small has 9.5 M
  and 21.6 GFLOPs. The [pretrained downloads](CLI.md#weights) use different heads
  or backbones. Use `--weights` to inherit the downloaded architecture.
- **Small objects**: use a larger `--imgsz` (a multiple of 32) when targets are only a few pixels across at 640 px.
  The log of a new detector run says so if the median size of a class (the root of width times height) is below 5 px
  after scaling. That takes at least 10 boxes that the run learns from, in images of known size. In our tests folo-n
  had low AP (0.1 to 15.6) on four classes with median sizes of 3.0 to 4.3 px. A larger size may help, but we have not
  trained with one on such data.
- **Data loading**: with large JPEGs and mosaic, the data loader can set the pace. `--workers N` (default
  `min(cores, 16)`) adds decode threads, and `--cache ram` decodes and resizes each training image once into RAM
  between epochs (refused up front if it does not fit). `--cache disk` keeps them in files instead, for datasets that do
  not fit in memory.
- **Device**: `--device cpu` or `--device gpu:<n>` pins the device. `gpu:<n>` without a usable adapter fails with
  `device_not_found` (exit 3), and the hint lists the devices this machine has.
- **Mixed precision**: `--amp` trains with f16 activations on the GPU's tensor cores and f32 master weights, about
  1.6× (folo-n) to 1.85× (folo-s) faster per step with about 40% less memory ([MODEL.md](MODEL.md) §8.8). On a
  machine without tensor cores it fails with `not_supported` (exit 4) before anything is written.
- **NMS-free head**: `--head o2o` also trains a one-to-one head, so the model predicts end to end without NMS
  ([MODEL.md](MODEL.md) §6.6); `val`, `predict` and `export` use it automatically.
- **Masks and keypoints**: `--task segment` trains a model that also outlines each object, and `--task pose` one that
  also finds keypoints. Both read YOLO datasets with [labels of their own](DATA.md#segmentation-and-pose-labels).
  `val`, `predict` and `export` find the task in the file ([CLI.md](CLI.md#segmentation-and-pose)).
- **Classes and rotated boxes**: `--task classify` trains on a folder of images per class, and `--task obb` a detector
  whose boxes turn with their objects ([CLI.md](CLI.md#classification-and-oriented-boxes)).
- **Distances**: `--task depth` trains a model that says how far away each pixel is, on images with measured depth maps
  ([CLI.md](CLI.md#depth)). [One more task](VISION.md#vision-tasks), semantic segmentation, trains through the Rust API.
- **Watching a run**: add `--json` and read stdout line by line (`--json-events epoch` omits per-batch `step`
  records). Each `epoch` record carries the validation metrics, and the run ends with a `done` record that names the
  weights.

Two complete recipes with their results: [examples/shapes](https://github.com/himent12/folo-examples/blob/main/shapes/README.md) (the convergence gate, CPU
vs GPU) and [examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md) (folo-n and folo-s pretrained from scratch on COCO 2017). The
convergence gate is FOLO's convergence test: a synthetic shapes dataset that a correct trainer must learn to a fixed
mAP bar.

## 5. Fine-tune

Pass a `.folo` file instead of an architecture name to start from those weights:

```sh
folo train --data my-data --model runs/shapes-n/weights/best.folo --epochs 30 --imgsz 320
```

The tensors that match are loaded. If your dataset's class list differs from the weights' classes, the class outputs
are re-initialised. The log says how many tensors were loaded and why others were not. As a check: fine-tuning the
shapes model above on a new `star, ring, heart` dataset reached mAP50 0.32 after 2 epochs, while a from-scratch model is
near 0 at that point.

With the `folo-n` download, more than the class outputs starts fresh: its class branch is 80 channels wide for COCO, but
64 for a dataset with up to 64 classes, so its hidden class layers do not fit. To keep them, add
`--set cls_channels=80`. In our measurement this made no clear difference after 100 epochs
([details](MODEL.md#class-branch-width-when-fine-tuning)). `folo-s` keeps them anyway.

### Fine-tune from pretrained weights

Choose `folo-n` (Nano) for speed or `folo-s` (Small) for higher accuracy.
Each file contains COCO weights for prediction and fine-tuning. The CLI verifies
the release checksum and caches the file under `~/.folo/weights/` by default.

```sh
folo weights list
folo weights pull folo-n
folo predict --model folo-n photo.jpg
folo train --data my-data --weights folo-n
```

This trains for the default 100 epochs. For a quick first try, for example without a graphics card, add `--epochs 20`.
We have not measured how that changes the accuracy.

Use `--weights` to inherit the downloaded model's architecture. In a training
command, `--model folo-n` and `--model folo-s` start from scratch with the V1
architecture. The `folo-s` download is a V2 model, so `--model folo-s` and
`--weights folo-s` train [different networks](MODEL.md#model-names-and-architectures).
If the selected weights are missing, the CLI shows the [pull command](CLI.md#weights)
before starting any training.

Studio and MCP list downloaded published weights as models once pulled (`folo weights pull`), or you can copy a `.folo`
file into `<data dir>/models/` ([CLI.md, Weights](CLI.md#weights)).

`--resume` is different: it continues an *interrupted* run with its stored settings. To train further after a run
**completed**, start a new run with `--model .../best.folo`.

## 6. Export

```sh
folo export --model runs/shapes-n/weights/best.folo                  # → runs/shapes-n/weights/best-f16.folo
folo export --model runs/shapes-n/weights/best.folo --format folo    # → best-fused.folo (f32)
folo export --model runs/shapes-n/weights/best.folo --format onnx    # → best.onnx (ONNX opset 17, f32)
```

Export fuses BatchNorm into the convolutions and keeps only the EMA weights (`--format weights` writes unfused f32 EMA
weights without optimizer state, for fine-tuning and publishing). The default `folo-f16` stores them as
f16: 5.2 MB for folo-n, against 42 MB for the full checkpoint. Exports load anywhere a model is expected:
`folo predict`, `folo val`, `folo serve`'s model list and the browser. `.folo` files are valid safetensors files
([FORMAT.md](FORMAT.md)).

`--format onnx` writes an ONNX graph for other runtimes (onnxruntime, TensorRT, OpenVINO, the CoreML converters):
input `images: [1, 3, S, S]` (RGB in `[0, 1]`, `S` the model's imgsz), outputs the raw head `box_raw` / `cls_raw`.
`--decode` puts the box decode in the graph (one `detections: [B, A, 4 + nc]` output: `x1 y1 x2 y2` in input pixels,
then class scores; you still run NMS; for an `--head o2o` model it outputs end-to-end `[B, K, 6]` detections without
NMS), `--dynamic` makes batch, height and width symbolic, `--half` writes f16. For a camera, `--frame 1280x720` gives the
graph the shape of its pictures instead of a square, which is 40% less to compute at 640 pixels. Class names are in the
model's metadata (`names`). Details: [CLI.md, ONNX export](CLI.md#onnx-export).

```sh
folo export --model runs/shapes-n/weights/best.folo --format onnx --decode --output best-decoded.onnx
# the shapes model is 320 px and the graph is static, so the input is [1, 3, 320, 320]; this prints (1, 2100, 7)
pip install onnxruntime numpy   # the check below needs them
python -c "import onnxruntime as ort, numpy as np; s = ort.InferenceSession('best-decoded.onnx'); print(s.run(None, {'images': np.zeros((1, 3, 320, 320), np.float32)})[0].shape)"
```

## 7. FOLO Studio

Studio is the web app for datasets, runs, models and the Playground. An installed release includes it, so just start it:

```sh
folo serve                      # http://127.0.0.1:7878
```

**From source**, build it once in the checkout before you start it:

```sh
sh scripts/build-wasm.sh        # optional: the in-browser runtime for the Playground (PowerShell: scripts\build-wasm.ps1)
                                # it needs wasm-bindgen-cli at Cargo.lock's version; the script prints the install command
cd apps/studio && npm ci && npm run build && cd ../..
```

- **Data dir.** `folo serve` keeps its datasets, runs, models and exports in the data dir: `--data-dir`, or
  `FOLO_DATA_DIR`, default `$FOLO_HOME` or `~/.folo`.
- **First run.** On an empty Overview, choose **Add dataset** for a YOLO or COCO folder, or **Generate sample set**
  for labeled shapes. The bolt, nut and washer illustrate how boxes work. Switch **Show boxes** off to see the
  original image. Studio and Desktop both keep this example local and separate from your training data.
- **Server folders.** In Studio or Desktop, enter the path as the server sees it. Desktop’s **Browse**
  fills in a folder on this computer. Choose **Auto** (which detects YOLO, COCO, and Pascal VOC folders), **YOLO**, or
  **COCO**, and optionally give the dataset a name. A rejected path stays in the form so you can correct it.
- **Share an image in Studio.** Open a dataset image and copy the address from your browser. The link keeps
  the split and class filters. If Studio can't load the image list, choose **Retry** in the inspector to look
  for the same image again. If the search finishes without a match, Studio returns to the filtered grid.
- **Dataset statistics in Studio.** Open **Statistics** to check the number of images and boxes, class balance
  and label quality. On wider screens the image count includes the train, validation and test split below it.
  Long counts wrap onto a second line.
- **Browse dataset images.** In Desktop, open a dataset and use the arrow keys to move between thumbnails
  in **Images**. The focused thumbnail stays in view when you resize the window. Press **Enter** to inspect
  that image and **Esc** to return to the grid.
- **Track training in Studio.** If a run list refresh fails or takes more than twelve seconds, the sidebar
  shows **Last known** and retries automatically. Training can continue in the meantime. If the run's
  live stream is still updating, the sidebar keeps showing its progress.
- **Train and inspect.** Open a dataset and choose **Train on this dataset**. Follow validation scores on Overview.
  **So far** focuses on measured epochs. **All** shows the planned run. Open the run for validation samples,
  per-class mAP and logs, then try a saved model on a new image in the Playground.
- **Check run status.** If Studio cannot refresh **Runs**, it shows when the list last updated and marks
  active runs as **Last known**. Durations, their sort order and total training time stay at that update.
  Training may still be running. Studio retries automatically, or you can choose **Retry**.
- **Compare runs.** Select two to four runs and choose a baseline. Export a CSV or copy the comparison
  as Markdown. The baseline comes first. Check the effective batch size, warmup, seed and other
  settings before interpreting a difference. A blank metric means the value is unavailable.
  Compare scores only within the same dataset. If Studio loses access to the server or can't refresh
  the run list within 10 seconds, **Run updates paused** shows the last refresh time. Choose **Retry** to check
  again now, or wait for the next automatic refresh. After reconnecting, Studio keeps the warning
  until the run list loads successfully. Until then, the table and exports use the last successful
  refresh for elapsed time. Both reports flag the stale run list and include its refresh time in UTC.
  If a worker stops responding or a run's metrics fail to load within 10 seconds, its curve loses
  the live marker until updates resume.
- **Continue from Overview.** Select a labeling job, benchmark or loop below the chart to open it.
  Desktop refreshes the instance list every five seconds while Overview is open. If termination is
  unconfirmed, use the warning to check the instance in Cloud settings. A failed refresh leaves a warning
  until the server responds. After a connection error, Desktop checks the retry budget again while the run
  is open and when you reopen it.
  On larger screens, **Open image** takes a local image into the Playground. It uses the current
  inference settings, so a server model receives the selected image.
- **Review sample errors.** In **Samples**, choose **FP** for extra detections, **FN** for missed objects or
  **TP** for matches. Each count is the number of images with at least one such box. One image can appear
  in several filters. Both apps match boxes of the same class at an overlap (IoU) of at least 0.50.
  Sort by **Worst** to see the most errors first, then open an image and use the arrow keys to move through
  the filtered set. The server saves predictions with confidence of at least 0.25. Raise the slider to filter
  out lower scores. Hiding a box layer only changes the drawing.
- **Inspect an image.** In the Playground, use **Replace** beside the image to switch inputs. Open **Export**
  on a phone to save an annotated PNG or the detections as JSON. In **Compare A/B**, open **Models** to
  change either model or its compute location. After zooming in, focus the image and use the arrow keys to
  pan. Hold **Shift** for larger steps or press **Home** to centre the view. The two images move together.
  On phones, choose **Stacked** to see both images or **Split** to slide between them. Focus the split
  handle to adjust how much of the image each model covers. A and B count detections at the current
  settings. An extra detection might be a false positive, so check the boxes before choosing a model.
  In Studio, a class you hide stays hidden as you move through the batch, including classes only
  Model B detects. Loading a new batch shows all classes again.
- **Inspect a video frame.** Pause the video or step through it with **−1f** and **+1f**. Studio hides
  the previous frame's detections while it processes the new frame. You can move the timeline without
  waiting for the previous predictions. In **Compare A/B**, each model's results appear as soon as
  they arrive. If a model fails after playback advances, choose **Retry** or **Detect frame** to
  process the paused frame. With **Auto** on, switching the failed model or its compute location
  also runs detection on that frame. With **Auto** off, choose **Detect frame** after switching.
- **Choose an inference method.** In the Playground, expand **Inference** to try **SAHI** for small objects
  in large images or **TTA** to combine predictions from several scales or mirrored views. Both can take
  longer than **Standard**. Start with the same image and confidence so you can compare the boxes.
  Both apps merge the views before applying the overlap slider. The default view keeps at most 300 detections.
  A tile, a view or the merged result can reach 30,000 candidates and drop lower-confidence detections.
  Desktop can check the merged result only. It warns when that limit may affect your thresholds.
  JSON flags the prediction with `truncated: true`. The batch summary marks that image as `truncated`,
  and the detections CSV adds a `truncated` column if any image is flagged. A flagged image with no
  visible detections has blank box fields. Individual view limits are invisible after merging, so use
  a smaller region to double-check a dense scene even when no warning appears.
  On Desktop the method applies to both models in A/B and to the batch. After changing it, choose **Run All**
  to refresh all images. On older servers, choose a local device to use the extra methods.
- **World Models.** With an empty workspace, open **World Models** in Studio and choose **Generate dataset**.
  In Studio or Desktop, open **World Models → Datasets** and select a recording. Frame zero is the starting
  state. Move the slider to see which action led to each frame, the reward and whether the episode ended.
  **Return** adds up rewards for the whole episode. If a page, episode or frame fails to load, retry it in place.
  To train a model on the dataset, choose **New world run**. In Desktop, a red border marks an invalid
  frame size or cloud time limit. **UniPC-2** is available in both the run form and Playground.
  In both Studio and Desktop, if a run’s diagnostics fail to load, choose **Retry** to fetch its metrics again without leaving the run or restarting training.
  When a refresh fails, Desktop keeps the charts visible and warns that they may be out of date.
  Retry to see the final metrics even after training ends.
  If Desktop warns that some runs may be missing, choose **Retry** above the run list to reload the history.
  With a model ready, click or tab to the live frame in
  **Playground** to use the action keys. Press **Escape** to return focus to **Keyboard controls**.
  If **Previous frame** appears, the image is from the step shown in the warning. **Retry frame** tries
  to display the current step again without advancing the simulation. On a phone, **Back to frame**
  returns from **Session settings** to the simulation.
  **Compare branches** previews several choices from the same step without changing the live session.
  **Est. steps/s** estimates how many steps could run in a second using the last step's latency.
  For repeatable starts, enter a nonnegative whole number as the seed in **Session settings**.
- **RL Lab.** For a first experiment with no setup, open **World Models → RL Lab** or search for **Open RL Lab** in
  the command palette. Press **Play** or move the slider to inspect the action, reward and running total.
  The strip below the slider marks gains above the line and losses below it. **Next reward** jumps
  to the next nonzero reward and wraps to the first one at the end. On a server with `world_rl`,
  choose **Arena** or **Breakout**, set a seed and iteration count, then choose **Start experiment**.
  Each run builds a small world model on the CPU and trains an actor and critics in it. No dataset or
  checkpoint is required. **Stop experiment** cancels the current run.
  For a longer project with your own base model, generated environments and saved policies,
  open **RL** in the sidebar. Each model card tells you whether you can start RL directly or need
  to transfer weights and adapt the dynamics first. Select a model to see its full training path.
  The server advertises this workspace separately through `rl`.

  **Simulator returns** compares the trained actor, the same actor before training and random actions on
  the same three unseen starts. A change of zero or a decrease is possible with these short budgets.
  **Imagined return** comes from the learned model. Use the simulator results to judge actual play.
  **Export JSON** saves the configuration, curve, evaluation and replay. The server keeps results in
  memory for up to 30 minutes and retains at most eight experiments.
- **Models.** Models are the finished runs' weights, plus every `.folo` file under `<data dir>/models/`. To bring in
  a model you trained with the CLI, copy it there: `mkdir -p ~/.folo/models && cp runs/shapes-n/weights/best.folo
  ~/.folo/models/shapes-n.folo` (with `--data-dir D`, use `D/models/`).
  Segmentation, pose and [other vision models](VISION.md#vision-tasks) are listed with their task, but Studio and
  Desktop cannot run them yet. Use `folo predict` or the server's [API](API.md#inference) for masks and keypoints.
  On the Desktop model page, press **Tab** to focus the precision–recall chart. Use **←** and **→**
  to inspect precision at a recall value, hold **Shift** for larger steps and press **Esc** to clear the reading.
  If you replace a checkpoint in place and the model list reports changed metadata, Desktop reloads
  the evaluation on the model page. If you opened Playground with the model's cutoffs, it drops the old
  per-class cutoffs and uses the new best F1 threshold when available (otherwise 0.25). Cutoffs you edited
  or imported stay in place for matching classes. Choose **Calibrate thresholds** again for the new weights.
- **Compare models.** Choose **Compare** on Models to see two to four checkpoints side by side. Start from a
  model's own page to use it as the baseline. Choose another baseline or press **B** to cycle through them.
  Desktop puts **Best** or **Last** before the run name in the picker so you can distinguish checkpoints
  even when the name is cut short. The tables and exports keep the full model names.
  The first model in `#/models/compare?ids=a,b` is the baseline. Selecting **AP50** adds `&ap=50` to the link.
  On phones the arrows page through the other models. Studio remembers the visible pair in the link
  (for example, `#/models/compare?ids=a,b,c&peer=c`), so Back and Forward restore it.
  **Saved metrics** come from the weights. **Per-class AP** matches class names across current evaluations.
  Studio and Desktop recheck the group when you add or replace a checkpoint. Both show per-class differences only
  for the same dataset revision, split and image count. If a revision cannot be verified, the individual
  scores are still available. Runs record the dataset name but omit historical split counts. Both apps label
  those saved scores **split unverified**. Only the current evaluation confirms which split it used. The CSV
  includes model IDs and unrounded scores and differences. Markdown rounds numbers for reading.
  **Export** in Studio and the **Copy** and **Save** buttons in Desktop include every selected model and both AP measures in CSV or Markdown.
  For engine speed measurements, open **Engine benchmarks** below the Models list.
- **Mock mode.** `folo serve --mock` serves deterministic demo data. If Studio cannot reach the server, choose
  **Use demo data** on Overview to explore the app locally. Return with **Settings → Connection → Leave demo data**.
  When you scroll through a demo dataset, Studio generates thumbnails locally in the background where the
  browser supports it. Full-size images use the same renderer.
- **Ports.** If port 7878 is taken, `folo serve` says so and exits; `--port 0` picks a free one. Its first line
  (`FOLO 0.1.0 … serving the real store on http://127.0.0.1:<port>`), or with `--json` the `listening` record's
  `url`, shows the address.

[FOLO Desktop](../apps/desktop/README.md) connects to the same server. It is a native workspace with the same training,
labeling, comparison and World Models workflows. On Windows, [`install.ps1 -Desktop`](#1-get-folo) installs it. From
source, run `cargo run --release` in `apps/desktop`.

## 8. Run the model in a browser

`crates/folo-wasm` compiles the predictor to wasm. It runs on **WebGPU** (folo-n at 640 in about 14 ms in Chrome)
or, without WebGPU, on the wasm CPU (single-threaded, about 0.5 s) ([WASM.md](WASM.md)).

- **In Studio**: the Playground's "Run on" switch offers **WebGPU** and **CPU** next to **Server**. An installed release
  includes the wasm module. From source, build it (`sh scripts/build-wasm.sh`) *before* `npm run build`. Studio downloads the model's f16
  export from `GET /api/models/{id}/weights?format=f16` once and runs every image in the page.
- **In your own page**:

  ```js
  import init, { FoloDetector } from "/folo-wasm/folo_wasm.js";
  await init();
  const bytes = new Uint8Array(await (await fetch("shapes-n-f16.folo")).arrayBuffer());   // any .folo file
  const det = await FoloDetector.load(bytes, { backend: "auto" });                       // WebGPU, else CPU
  const res = await det.detect(imageData, undefined, undefined, { conf: 0.25 });          // /api/predict's shape
  ```

- **Other tasks**: `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg` and
  `FoloDepth` load the models of [their tasks](VISION.md#vision-tasks). `inspectModelTask(bytes)` tells which class a
  file needs.

- **Check it against the native predictor** (in a source checkout). The page should find the same boxes as `folo predict`:

  ```sh
  folo predict --model runs/shapes-n/weights/best.folo img.jpg --imgsz 640 --device cpu --json > native.json
  node crates/folo-wasm/demo/test.mjs --model runs/shapes-n/weights/best.folo --image img.jpg --imgsz 640 --expect native.json
  ```

  `test.mjs` serves the wasm module that `sh scripts/build-wasm.sh` builds and uses `playwright-core` from
  `apps/studio/node_modules`, so run both (the script, then `npm ci` in `apps/studio/`) first.

## 9. From Python or C/C++

Install a [release wheel](PYTHON.md#install-a-release-wheel) for Python, or build the native C-ABI shared library
(`cargo build --release -p folo-ffi`) to drive FOLO directly from Python
([PYTHON.md](PYTHON.md)) or C/C++ ([FFI.md](FFI.md)) without PyTorch, ONNX Runtime, or CUDA:

```python
import folo

with folo.Detector("runs/shapes-n/weights/best.folo", device="auto") as det:
    res = det.predict("photo.jpg", preset="balanced")
    for box in res:
        print(box.class_name, f"{box.conf:.3f}", box.xyxy)
    print(det.profile(budget_ms=15.0).recommended)
```

`folo.Folo` also opens [models of other tasks](PYTHON.md#models-of-the-other-tasks-directly): masks, keypoints, image
classification, oriented boxes, and a [class or a distance for every pixel](PYTHON.md#semantic-segmentation-and-depth). The
[C ABI](FFI.md) runs all of them too.

## 10. From an agent

Everything above is also available to agents in two ways:
- **MCP**: `folo mcp`, with 57 tools, `folo://` resources and prompts. It keeps its datasets and runs in the same
  data dir as `folo serve` (`~/.folo` by default, `--data-dir` to change it), or forwards `Store`-backed tools to a
  running server with `--server http://127.0.0.1:7878` (or `FOLO_SERVER`; local Omni file-inspection tools inspect
  files on the MCP host subject to `--confine`). Pass `--read-only` to hide mutating tools and `--confine` to
  restrict local input paths to `--data-dir`. To register it:
  `claude mcp add folo -- folo mcp` (or `codex mcp add folo -- folo mcp` / `agy mcp add folo -- folo mcp`).
- **CLI**: any command with `--json`. stdout then carries JSON Lines only, and the exit codes are stable.

[AGENT_COOKBOOK.md](AGENT_COOKBOOK.md) has the recipes in both forms. [MCP.md](MCP.md) is the contract.

## Troubleshooting

In **Settings → Diagnostics**, check which tools the server reports. In Desktop, choose **Refresh**
to measure a new system request. The built-in demo makes no network request. Choose **Copy diagnostics**
to include the app version, system response time and supported tools in a bug report. Desktop leaves
out server addresses, paths, device names, credentials and raw error messages.

| symptom | fix |
|---|---|
| `folo serve` says the web app is not built (source builds only) | `(cd apps/studio && npm ci && npm run build)` from the repo root, or pass `--web-dir` |
| `folo serve` cannot bind its port | another server holds port 7878: `--port 0` picks a free port |
| `data_dir_in_use` (exit 1) | another `folo serve`, FOLO Desktop's local server, or local `folo mcp` / `folo label` / `folo bench` already owns `--data-dir`; for commands that accept `--server` (`folo mcp` without `--confine`, `folo label`, `folo bench`, Desktop), pass the URL reported in the error when an HTTP server owns it — otherwise (including `folo mcp --confine`) stop the existing process or pass a separate `--data-dir` on CLI commands that take it |
| Playground shows "does not include the in-browser runtime" (source builds only) | run `scripts/build-wasm.sh` (or `scripts\build-wasm.ps1`), then rebuild Studio |
| `scripts/build-wasm.sh` fails on `wasm-bindgen-cli` version | install the exact `wasm-bindgen-cli` version pinned in `Cargo.lock` (the script prints the exact `cargo install` command) |
| training is on the CPU | `folo doctor`: is a GPU listed, and not only a software adapter such as llvmpipe? Try `FOLO_GPU_BACKEND=dx12` or `vulkan`, or `FOLO_GPU_ADAPTER=<index or substring>` |
| `--amp` fails with `not_supported` (exit 4) | mixed-precision training requires GPU tensor cores (`folo doctor` shows whether your adapter supports them); drop `--amp` for f32, or start `folo serve --tensor-cores` / `folo mcp --tensor-cores` when running through Studio or MCP |
| `weights_not_found` (exit 3) on `--weights` | `train` never downloads weights automatically; run `folo weights pull <name>` first (`folo weights list` shows published names) |
| `gpu_out_of_memory` (exit 1) | lower `--batch` or `--imgsz`, or pick a smaller scale (`folo-n`). `train` can also need less memory with `--amp` (when tensor cores are available), `predict` and `val` with `--half` (on GPUs that calculate in f16) |
| Windows cannot copy or zip a live run folder | exclude `train.lock` while training is active (the training process holds it open) |
| a command failed in a script | the last stdout line of `--json` is `{"error":{"code","message","hint"}}` (except `folo mcp`, which reserves stdout for protocol messages and writes CLI errors to stderr); exit codes are 1 runtime, 2 usage, 3 not found, 4 not implemented or not supported |

## Go further

| goal | where to read |
|---|---|
| Tune architecture, loss, optimizer, EMA, or AMP | [MODEL.md](MODEL.md) |
| Find masks, keypoints, rotated boxes, classes or depth | [VISION.md](VISION.md#vision-tasks) |
| Train and roll out flow-matching world models | [WORLD.md](WORLD.md) |
| Unified Vision + World models, temporal detection, MPC, and RL | [OMNI.md](OMNI.md) |
| Dataset formats, checks, and augmentation knobs | [DATA.md](DATA.md) |
| Label raw images with Claude Code, Codex, or Antigravity | [LABELING.md](LABELING.md) |
| Stress-test and compare detectors on vision benchmarks | [BENCH.md](BENCH.md), [BENCHMARKS.md](BENCHMARKS.md) |
| Train on a rented cloud GPU or remote FOLO server | [CLOUD.md](CLOUD.md) |
| Run models in the browser (WebGPU / wasm CPU) | [WASM.md](WASM.md) |
| Call FOLO from Python or C/C++ (`folo-ffi`) | [PYTHON.md](PYTHON.md), [FFI.md](FFI.md) |
| Drive FOLO from an agent (MCP tools & `--json` CLI recipes) | [MCP.md](MCP.md), [AGENT_COOKBOOK.md](AGENT_COOKBOOK.md) |
| Full CLI flags, HTTP/SSE contract, or repo architecture | [CLI.md](CLI.md), [API.md](API.md), [ARCHITECTURE.md](ARCHITECTURE.md) |
