# Python SDK (`folo`)

The native FOLO Python SDK (`python/folo/`) gives Python 3.9–3.13 applications direct, typed access to FOLO's Rust
object detection, instance and semantic segmentation, pose estimation, image classification, oriented boxes, depth
estimation, hardware preset profiling, multi-object tracking (ByteTrack, BoT-SORT, OC-SORT), and `.folo`/ONNX export engine
over [`folo-ffi`](FFI.md) (`ctypes`).

There are three ways to use it:

- [`folo.Folo`](#one-object-for-everything-folofolo) (also `folo.YOLO`): one object that predicts, tracks, validates,
  trains, profiles and exports. It also [runs exported models](#exported-models-onnx-openvino-tensorrt). Start here.
- [`folo.solutions`](#video-analytics-folosolutions): counting, zones, queues, speed, distances, repetitions, heat maps and
  anonymization on top of its results.
- [`folo.Detector`](#the-detector-directly), [`folo.Segmenter`, `folo.PoseEstimator`, `folo.Classifier`,
  `folo.ObbDetector`, `folo.SemanticSegmenter`, `folo.DepthEstimator`](#models-of-the-other-tasks-directly) and
  [`folo.Tracker`](#multi-object-tracking): the native handles that `Folo` is built on, with nothing in between.

- **Zero required dependencies**: installs and runs on Python 3.9–3.13 stdlib alone — no PyTorch, ONNX Runtime,
  CUDA, or CPython C-extension build toolchain (`python3-dev` / `maturin`).
- **Optional NumPy & Pillow interop**: pass C-contiguous or row-strided HWC `uint8` RGB, RGBA, BGR or BGRA
  `numpy.ndarray` buffers and, with Pillow 13 or newer, most `PIL.Image.Image` objects directly to Rust with zero extra
  buffer copy, or pass file paths or raw byte buffers.
- **Exact parity with `folo predict`**: shares the same `folo-vision` engine, `fast` / `balanced` / `accurate`
  presets, `folo.coco_fit` metadata rules, and `folo profile` hardware benchmarking.

## Install a release wheel

A [release](https://github.com/himent12/folo/releases) with programs has the wheels that were built successfully, at
most one for each platform. A wheel holds the SDK, the native library and the `folo` program with Studio embedded, so it
needs no Rust and no other package:

```sh
pip install https://github.com/himent12/folo/releases/download/v0.1.0/folo-0.1.0-py3-none-manylinux_2_28_x86_64.whl
python -c "import folo; print(folo.devices())"
folo doctor
```

| system | end of the wheel's name |
|---|---|
| Windows x64 | `win_amd64.whl` |
| Linux x86_64, glibc 2.28 or newer | `manylinux_2_28_x86_64.whl` |
| Linux arm64, glibc 2.28 or newer, when the release has it | `manylinux_2_28_aarch64.whl` |
| macOS 11 or newer on Apple silicon, when the release has it | `macosx_11_0_arm64.whl` |

This page describes `main`. For a release's wheel, read it at the release's tag, such as
[v0.1.0](https://github.com/himent12/folo/blob/v0.1.0/docs/PYTHON.md).

The version is in the file name, so there is no `latest` link: take the address from the release page. Add extras as
`pip install "folo[numpy] @ https://github.com/..."`. The wheels are not on PyPI, so `pip install folo` does not get
them. Alpine Linux (musl) has no wheel.

To build the wheel of your own machine from a checkout, see [scripts/README.md](../scripts/README.md#build_wheelpy).
All builds of `main` between two releases have the same version, so pip keeps the installed one. To replace it with a
newer build, use `pip install --force-reinstall <wheel>`.

## Setup from a checkout

```sh
# 1. Build the native C-ABI shared library
cargo build --release -p folo-ffi

# 2. For training, validation, videos, downloads, int8 weights, and exports of segmentation and pose models,
#    build the folo program too
cargo build --release -p folo-cli

# 3. Install the Python package (editable), or set PYTHONPATH=python
pip install -e python
```

Optional runtime extras:

```sh
pip install -e "python[numpy]"     # optional NumPy interop
pip install -e "python[pillow]"    # optional Pillow interop, and drawing
pip install -e "python[pandas]"    # optional Results.to_df()
pip install -e "python[all]"       # NumPy, Pillow and pandas
pip install -e "python[onnx]"      # run .onnx models: ONNX Runtime for the processor, NumPy and Pillow
pip install -e "python[openvino]"  # run OpenVINO models, and export them
pip install -e "python[tensorrt]"  # run TensorRT .engine files, and export them, on an NVIDIA GPU
```

The last three are for [exported models](#exported-models-onnx-openvino-tensorrt). The extras `ncnn` and `mnn` install the
converters of those [export formats](#deployment-formats).

### Native library discovery order

`folo` locates `folo_ffi.dll` (Windows), `libfolo_ffi.so` (Linux), or `libfolo_ffi.dylib` (macOS) automatically in
this order and verifies `folo_abi_version() == 1` on load:

1. Explicit `lib="/path/to/libfolo_ffi.so"` keyword argument on `Detector`, `Tracker`, `devices`, or `export`.
2. `FOLO_LIB` environment variable (exact file path or directory containing the library).
3. Bundled wheel locations (`folo/_libs/` or `folo/`).
4. `CARGO_TARGET_DIR/{release,fast,debug}/` and repository `target/{release,fast,debug}/`.
5. Platform system library search path.

The `folo` program is looked up in a similar order: the `cli=` argument of `Folo`, `FOLO_CLI`, the build of the library that
`lib=` or `FOLO_LIB` names, the package (`folo/_bin/`), the same `target` folders, then `PATH`. So for a build of your own,
`FOLO_LIB=target/debug` is enough for both.

## One object for everything: `folo.Folo`

```python
import folo

model = folo.Folo("folo-n", auto_download=True)  # or a file: folo.Folo("runs/train/weights/best.folo", device="gpu:0")

result = model("photo.jpg", conf=0.3)            # the same as model.predict(...)
print(result.verbose())                          # 2 person, 1 dog, 14.2 ms
for box in result.boxes:
    print(box.class_name, box.conf, box.xyxy)
result.save("photo-boxes.jpg")                   # needs Pillow

metrics = model.val("data.yaml")
print(metrics.map50_95, metrics.per_class[0].name)

run = model.train("data.yaml", epochs=50, on_event=print)
print(run.best_weights, run.metrics.map50_95)    # and `model` now uses the best weights

model.export("onnx", dynamic=True)
model.close()                                    # or: with folo.Folo("folo-n") as model:
```

`weights` is a `.folo` file or a published name (`folo weights list`). A name that is not in the weight cache is only
downloaded with `auto_download=True`, which runs `folo weights pull`. `pretrained=False` takes an architecture such as
`folo2-n` instead and trains it from scratch. The network is loaded the first time this process needs it, so an object
that only trains, validates or exports takes no memory for it.

The file decides what the model does: detection, [instance segmentation or pose](#segmentation-and-pose),
[image classification or oriented boxes](#classification-and-oriented-boxes). `model.task` tells which.

### Predict

`model.predict(source, conf=, iou=, preset=, batch=1, stream=False, save=False, save_dir=)` takes every
[image source](#accepted-image-sources-source) and every option of `Detector.predict`, and also:

| `source` | Returns |
|---|---|
| one image | one `Results` |
| a folder (searched recursively, in name order), a list, or an `(N, H, W, C)` array | a list |
| an iterator of frames | a list, or with `stream=True` a generator that holds one batch in memory at a time |
| a video file, or an `http(s)://` or `rtsp(s)://` stream | the same, one `Results` per frame |

Videos run through the `folo` program and ffmpeg, without the native library. They also take the options of
`folo predict`, such as `vid_stride=2` or `max_frames=100`. Their results hold no pixels, so `plot()` does not work on
them, but `save=True` writes one annotated MP4. A camera has no end, so a URL needs `stream=True` or `max_frames`,
unless it is an `http(s)://` one that names a video file. If the model is slower than an RTSP or MJPEG camera, each
result is for its newest frame, and the older ones are left out. The first result after a gap comes with one warning.
`every_frame=True` predicts all of them, and so does `save=True`, but then the results fall behind
([CLI.md](CLI.md#live-streaming-in-folo-predict)).

The program runs until the last frame, or until the generator is closed. That happens by itself when you leave a loop
written as `for result in model.track(..., stream=True)`. If you keep the generator in a variable, close it:

```python
from contextlib import closing

with closing(model.track("clip.mp4", stream=True)) as results:
    for result in results:
        if 7 in result.boxes.id:
            break                                # the program finishes its frame and stops here
```

`save=True` writes annotated copies to a new `runs/predict` or `runs/track` folder, `save_dir=` to a folder of your
choice. No input image is ever replaced. Frames without a name become `image_000000.jpg` and so on, always with a number that is
still free, also when you pass one frame per call. With `batch` over 1, images of different shapes share a square canvas,
which can move scores slightly.

Images in memory are [borrowed](#accepted-image-sources-source). Frames of an iterator are copied when a list or a batch
has to keep them. With `stream=True` and `batch=1` each result holds the iterator's own frame.

### Results

| | |
|---|---|
| `result.boxes` | A sequence of `DetectionBox` with one list per column: `.xyxy`, `.xywh` (centre and size), `.xyxyn`, `.xywhn` (fractions of the image), `.conf`, `.cls`, `.id` (`None` unless tracked), `.data`, and `.numpy()`. |
| `result.masks`, `.keypoints` | What [segmentation and pose models](#segmentation-and-pose) add to each box, else `None`. |
| `result.obb`, `.probs` | The rotated boxes of an oriented-box model and the class probabilities of a [classification model](#classification-and-oriented-boxes), else `None`. |
| `result.class_map`, `.depth` | The class and the distance of every pixel, from a model for [semantic segmentation or depth](#semantic-segmentation-and-depth), else `None`. |
| `result.names`, `.orig_shape`, `.speed`, `.path` | Class names by id, `(height, width)`, milliseconds per stage, and the source file. |
| `result.summary()`, `.to_json()`, `.to_df()` | One entry per box, with its `polygons`, `keypoints` or `corners`, or one per class of a classification or a class map. `normalize=True` gives fractions. `to_df()` needs pandas. |
| `result.plot()`, `.save(path)` | The image with its boxes, masks, skeletons, class names, class colours or depths, as a `PIL.Image` or a file. `boxes=False`, `masks=False`, `keypoints=False`, `probs=False`, `class_map=False` and `depth=False` leave them out. Needs Pillow. |
| `result.save_txt(path, save_conf=False)` | YOLO labels of the task: `class cx cy w h [keypoints] [conf] [track id]`, `class` and an outline for masks, or `class` and four corners for rotated boxes. Replaces an existing file. |
| `result.save_crop(folder)` | Each box as an image, in one folder per class. Needs Pillow. |
| `result.prediction`, `.tracks` | The native `PredictionResult`, `ClassifyResult`, `SemsegResult` or `DepthResult` and, when tracked, `TrackResult`. |

The columns are plain Python lists. One image gives one `Results`, not a list, and it is true even when nothing was
found. It keeps the image you passed, not a copy, so draw before you change it.

### Segmentation and pose

```python
model = folo.Folo("shapes-seg.folo")
result = model("photo.jpg", conf=0.3)
for box, outline, mask in zip(result.boxes, result.masks.xy, result.masks.data):
    print(box.class_name, mask.area, len(outline))
result.masks.numpy()                             # (N, height, width) bool
result.plot().save("photo-masks.jpg")

pose = folo.Folo("people-pose.folo")("photo.jpg")
print(pose.keypoints.xy[0], pose.keypoints.conf[0])
```

| | |
|---|---|
| `masks.data` | The pixels of each object as an `InstanceMask`: a window of the image (`x`, `y`, `width`, `height`), its `area` in pixels, and `numpy()`. It holds one bit per pixel. |
| `masks.xy`, `.xyn` | One outline per object, around its largest part, in pixels or as fractions of the image. |
| `masks.polygons` | All outlines of each object, the largest first. Holes and separate parts have their own. Filling all of them with the even-odd rule gives the mask. |
| `keypoints.xy`, `.xyn`, `.conf` | The points of each object, in the order of the training data. `conf` is the probability that a point is there, or `None` for a model that does not predict it. |
| `keypoints.data`, `.numpy()` | Both together, as rows `(x, y, conf)`. |

`mask_threshold=` (0.5) decides how sure a pixel has to be. `polygons=False` does not trace the outlines, for when you only
need the pixels. `plot()` leaves out points under 0.5, and draws limbs for people with 17 points in the order of COCO, or
with 13 (the same without eyes and ears). `save_txt` writes such points as `0 0 0`, and one row per object with its
largest outline.

These models take one image at a time, by default in a square of `imgsz` pixels. `rect=True` leaves out the padding that
the image does not need: 1280x720 runs at 640x384 instead of 640x640, which is 40% fewer input pixels. Results can
change, and neither speed nor accuracy has been compared ([VISION.md](VISION.md#shape-of-the-input)). `rect=` also works
with the models below, except for classification. They have no presets, so `preset=`, `fusion=` and the other
options for detectors are errors. They do not read video files or streams: decode the
frames and pass an iterator. `profile` and `benchmark` are for detection models. `export` works, with
[outputs of its own](#export-of-segmentation-and-pose-models).

`task=` trains such a model from the weights of a detector ([CLI.md](CLI.md#segmentation-and-pose)):

```python
model = folo.Folo("folo-n", auto_download=True)
model.train("my-shapes/data.yaml", task="segment", epochs=100)    # and `model` now finds masks
metrics = model.val("my-shapes/data.yaml")
print(metrics.map50_95, metrics.masks.map50_95)                   # boxes, masks. For pose: metrics.keypoints
```

### Classification and oriented boxes

```python
scene = folo.Folo("scenes-cls.folo")("photo.jpg", top_k=3)
print(scene.names[scene.probs.top1], scene.probs.top1conf)
for best in scene.prediction.top:                # the 3 most likely classes
    print(best.class_name, best.conf)

ships = folo.Folo("harbor-obb.folo")("aerial.jpg", conf=0.4, classes=["ship"])
for (cx, cy, w, h, angle), corners in zip(ships.obb.xywhr, ships.obb.xyxyxyxy):
    print(cx, cy, w, h, angle, corners)
ships.plot().save("ships.jpg")
```

| | |
|---|---|
| `probs.top1`, `.top1conf`, `.top5`, `.top5conf` | The most likely class ids and their probabilities. |
| `probs.data`, `.numpy()` | The probability of every class, by class id. |
| `obb.xywhr` | Centre, sides and angle of each box in pixels and radians. The width lies along the angle, which is from 0 to under π/2 and turns clockwise on the screen, as in OpenCV. |
| `obb.xyxyxyxy`, `.xyxyxyxyn` | The four corners in the order that draws the box, in pixels or as fractions of the image. They can lie outside the image. |
| `obb.xyxy` | The upright box around each rotated one. |
| `obb.conf`, `.cls`, `.id` | Scores, class ids, and track ids (`None` unless tracked). |
| `obb.data`, `.numpy()` | Rows `(cx, cy, w, h, angle, [track id,] conf, class)`. |

**Classification.** `top_k=` (5) is how many classes `prediction.top`, `summary()`, `plot()` and `save_txt` name. The model
sees the square in the middle of the image, as in validation. To classify an object in it, pass that part, such as
`frame[y1:y2, x1:x2]`. `result.boxes` is empty, so there is no `conf=` or `iou=`, and `track` refuses such a model.
`save_txt` writes a line `probability name` per class.

**Oriented boxes.** `conf=` (0.25), `iou=` (0.45) and `max_det=` (300) work as for detectors, but boxes are compared by their
rotated shapes and a score of exactly `conf` counts. `classes=` are the ids or names of the only classes to look for, and
`agnostic_nms=True` lets boxes of different classes drop each other. `result.boxes` has the upright box around each rotated
one, in the same order, so [`track`](#track), `save_crop` and [`folo.solutions`](#video-analytics-folosolutions) work with
those. A label file cannot have corners outside the image: for a box over the edge, `save_txt` writes the largest box at the
same angle that fits inside both that one and the image.

Like the models above, these take one image at a time, have no presets and do not read videos. `Folo` does not train, validate
or export them yet: use the [`folo` program](CLI.md#classification-and-oriented-boxes).

### Semantic segmentation and depth

A model for semantic segmentation gives every pixel a class, and a depth model tells how far away every pixel is. Both maps
have the size of the image.

```python
street = folo.Folo("street-semseg.folo")("photo.jpg")
for part in street.prediction.shares:            # the classes in the image, the largest first
    print(part.class_name, part.pixels, f"{part.fraction:.0%}")
print(street.names[street.class_map.pixels[400, 320]])     # the class of the pixel at x=320, y=400
street.save("street.jpg")                        # every class in its colour
street.class_map.save("masks/photo.png")         # the class ids, as a mask to train on

depth = folo.Folo("street-depth.folo")("photo.jpg").depth
print(depth.min, depth.max, depth.mean)
for box in folo.Folo("folo-n")("photo.jpg").boxes:
    x, y, _, _ = box.xywh
    print(box.class_name, depth.pixels[int(y), int(x)])    # how far away the middle of each object is
```

| | |
|---|---|
| `class_map.pixels[y, x]`, `depth.pixels[y, x]` | One value: a class id, or a distance in the unit of the training data, which is metres for metric data. `pixels` is a read-only `memoryview` and needs no other package. The first use copies the map once. |
| `class_map.numpy()`, `depth.numpy()` | All values as a `(height, width)` array of `uint8` or `float32`. Read-only and not a copy: take `.copy()` to change it. Arrays stay valid when the model is closed. A part of one keeps the whole map in memory. |
| `class_map.save(path)` | A gray PNG with the class ids, as in [datasets for semantic segmentation](DATA.md#semantic-segmentation-masks). It looks almost black. Needs Pillow. |
| `depth.save(path, scale=1000)` | A gray PNG with 16 bits and `scale` steps per metre, as in [datasets for depth](DATA.md#depth-maps). 1000 gives millimetres and reaches 65.5 metres. Needs Pillow. |
| `depth.min`, `.max`, `.mean` | The nearest and the farthest pixel, and the mean of all. |

With NumPy, `street.class_map.numpy() == 3` is the mask of class 3, and `depth.numpy()[y1:y2, x1:x2]` are the depths in a
box. `plot()` paints near pixels red and far ones blue, from the nearest to the farthest pixel of that image. Give the frames of
a video the same colours with fixed ends: `result.plot(depth_range=(0, 20))`.

The only options are `imgsz=`, `bgr=` and `detailed_timing=`. `result.boxes` is empty, so `track` refuses these models, and `save_txt` does too: a
label file has no place for a value per pixel. Lists and folders of images work. Video files do not: decode the frames
yourself, for example with OpenCV, and pass each with `bgr=True`. Train these models with the Rust API, for
[semantic segmentation](VISION.md#semantic-segmentation) or [depth](VISION.md#monocular-depth).

### Track

```python
import cv2                                       # pip install opencv-python

for result in model.track("clip.mp4", stream=True):
    print(result.boxes.id, result.boxes.xyxy)

camera = cv2.VideoCapture(0)                     # your own loop, here with OpenCV: one frame per call
while (frame := camera.read()[1]) is not None:
    result = model.track(frame, persist=True, bgr=True)      # for one camera, see below for several
```

`track` takes what `predict` takes and gives every box an `id`. `persist=True` continues the tracks of the previous call,
and `reset_tracker()` ends them. Leave `conf` out unless you want weak boxes gone: a tracker uses them to keep a track
through an occlusion. With `conf`, only boxes that score over it are tracked, or at least that much for
[oriented boxes](#classification-and-oriented-boxes). A tracked frame without boxes has an empty `id` list, not `None`.
Masks, keypoints and rotated boxes belong to the tracked boxes, one for each: every track has those of the very detection that
it was matched to. With an older native library, which one that is stays unknown when detections of one class have exactly
the same score. For that frame, such a track gets an empty mask, a rotated box of NaN, or keypoints with probability 0. From a
model without probabilities it gets no keypoints.

`tracker=` is the name of a [tracker](#multi-object-tracking), or a dict with its options and, unless it is ByteTrack, its
`kind`:

```python
model.track(frames, tracker="botsort", stream=True)                                 # a camera that moves
model.track(frames, tracker={"kind": "botsort", "with_reid": True}, stream=True)     # and compare colors
model.track(frames, tracker={"track_buffer": 60}, stream=True)                       # ByteTrack with a longer memory
```

Video files and streams are tracked with ByteTrack. For the others, decode the frames and pass them. The tracker
counts the frames it gets, not the time. So with `vid_stride=N` for a video, or when you pass only every `N`th frame,
divide `track_buffer` by `N` to remember a hidden object for about the same time. It has to stay a whole number, such as
`tracker={"track_buffer": max(1, round(30 / N))}` for the default of 30. An RTSP or MJPEG URL needs no such change
without `every_frame=True` and `save=True`, because there the tracker also counts the frames that were left out. Fast
objects need a small `N` to keep their `id` ([CLI.md](CLI.md)).

`persist=True` is for one camera: frames of a second one would continue the tracks of the first and mix them. Several
cameras can share one model if each has its own [`folo.Tracker`](#multi-object-tracking):

```python
import itertools
import cv2

cameras = {"door": cv2.VideoCapture(0), "yard": cv2.VideoCapture(1)}
trackers = {name: folo.Tracker("botsort") for name in cameras}
for name in itertools.cycle(cameras):            # the cameras in turns, or any other order
    ok, frame = cameras[name].read()
    if not ok:
        break
    result = model.track(frame, tracker=trackers[name], bgr=True)
```

Such a tracker continues its tracks with every call, with or without `persist`, and may be used from a thread for each camera.
It is yours: `reset()` and `close()` it yourself. The results are those of a model for each camera.

If your program has to drop frames, for example because the camera is faster than the model, tell the tracker how many.
Then an object that moved on in the meantime can keep its `id`:

```python
tracker, last = folo.Tracker(), None
for number, frame in numbered_frames:            # your own loop: each frame with the number that the camera gave it
    if number == last:                           # the same frame again: leave it out, since every update counts as a frame
        continue
    if last is not None:                         # the frames in between, without this one. 0 if the camera counts anew
        tracker.skip_frames(max(0, number - last - 1))
    last = number
    result = model.track(frame, tracker=tracker, bgr=True)
```

- `track_buffer`, `age` and `frame_id` then count the frames of the camera, so `frame_id` is no index of your results.
- If you pass only every `N`th frame, call `skip_frames(N - 1)` before each one **or** divide `track_buffer` by `N` as
  above. Both together forget a hidden object `N` times too early. For a video file with `vid_stride`, only dividing works.
- `model.track(frames, tracker=tracker, stream=True)` works too, if the iterator calls `skip_frames` right before it yields
  a frame. Keep `batch=1`: a larger batch is read completely before its first frame is tracked, so the number would count
  too early.
- The number is an `int`. Anything else is an error, also the `float` that OpenCV's `camera.get()` returns: convert it with
  `int()`.
- `RegionCounter`, `QueueManager` and `SpeedEstimator` of [`folo.solutions`](#video-analytics-folosolutions) count the frames
  that they get when they have `fps=`, so their times and speeds are wrong after a gap. Leave `fps` out and pass
  `timestamp=` in seconds with every `update`.

### Validate and train

`val` and `train` run `folo val` and `folo train`. Their named arguments cover the common settings, and every other flag
of the command works as a keyword with underscores: `patience=20` is `--patience 20`, `cos_lr=True` is `--cos-lr`.

- `val(data, split=, imgsz=, batch=, conf=, iou=, preset=)` returns `ValMetrics`: `map50`, `map50_95`, `precision`,
  `recall`, `per_class`, and the whole record in `raw`. These are the numbers of the boxes. A segmentation model also has
  `masks` and a pose model `keypoints`, each with `map50`, `map50_95`, `map_per_iou` and `recall`. That `recall` is COCO's
  average over the thresholds from 0.50 to 0.95, not the recall at one confidence that the boxes have.
- `train(data, epochs=, imgsz=, batch=, recipe=, project=, name=, resume=, overrides=)` starts from the object's weights
  and returns `TrainResult`: `best_weights`, `last_weights`, `metrics`, `run_dir`, `history`. `resume` takes the folder
  of a run or a checkpoint in it. `overrides` sets any other training key (`--set KEY=VALUE`). `on_event` gets every progress record while it runs (`status`, `step`, `epoch`, `log`,
  `done`), and [callbacks](#training-callbacks) get them as objects. An exception from either, or Ctrl+C, stops the run
  after its current batch. The call returns when the run has ended. A run that needs over a minute for that is ended by
  force, and so is any run when you press Ctrl+C again.

A failed command raises `FoloCliError` with the program's message, `.code`, `.hint` and `.exit_code`.

**LoRA.** `lora_rank` above 0 trains low-rank adapters and the detection head, and keeps the rest of the pretrained weights
([MODEL.md](MODEL.md) §8.10):

```python
result = model.train("data.yaml", epochs=30, lora_rank=8, lora_target=["neck", "backbone.*.cv1"])
result.best_weights                              # with the adapters merged in: opens like any other weights
result.lora_adapter                              # best.lora.folo: only what was trained
```

| Argument | Default | Meaning |
|---|---|---|
| `lora_rank` | 0 | rank of the adapters. 0 trains the whole model |
| `lora_alpha` | 16 | the update is scaled by `lora_alpha / lora_rank` |
| `lora_target` | `backbone_and_neck` | also `all_conv1x1`, `all_linear`, `attention_qkv_proj`, or a list of layer patterns |
| `lora_train_bn` | `False` | also train the BatchNorm layers |
| `lora_save_adapter` | `True` | write `best.lora.folo` |

**Records for other tools.** `csv=True` writes `results.csv` into the folder of the run, `tensorboard=True` a TensorBoard
event file and `jsonl=True` `tracker.jsonl`. `webhook="http://..."` posts the same records
([VISION.md](VISION.md#experiment-trackers)). The `folo` program writes all of these itself. A resumed run keeps the
settings that it was started with, so none of them, and no LoRA setting, goes together with `resume=`.

### Training callbacks

A callback is told what happens while a run trains. Derive a class from `TrainCallback` and override what you need:

```python
from folo.callbacks import TrainCallback, WandbCallback

class Notify(TrainCallback):
    def on_epoch_end(self, run, epoch):
        print(f"{epoch.epoch}/{run.epochs}", epoch.metrics.map50_95, "new best" if epoch is run.best else "")

    def on_train_end(self, run):
        print(run.status, run.result or run.error)

model.train("data.yaml", epochs=50, callbacks=[Notify(), WandbCallback("shapes")])
```

| Method | Called |
|---|---|
| `on_train_start(run)` | when the dataset and the model are ready |
| `on_step_end(run, step)` | after a batch, up to about ten times per second: a fast run skips some. One update of the weights can take several batches |
| `on_val_end(run, metrics)` | after the validation of an epoch, with its `ValMetrics` |
| `on_epoch_end(run, epoch)` | right after that, once the checkpoint is on disk: `train_loss`, `metrics`, `duration_s`, `lr` |
| `on_train_end(run)` | when the run has `completed`, was `stopped` or has `failed` |

`run` is the same object in every call. It has `epochs`, `history`, `best`, `last_step`, `settings`, `status`, and at the end
`result` or `error`. An exception from a callback stops the run after its current batch, and `train` raises it.
`on_train_end` is still called for every callback that had started. `epoch.scalars()` has all numbers under the names that
YOLO tools use, and the loggers below send exactly these:

| Model | Losses | Accuracy |
|---|---|---|
| every model | `train/box_loss`, `train/cls_loss`, `train/dfl_loss` | `metrics/precision`, `metrics/recall`, `metrics/mAP50`, `metrics/mAP50-95` of the boxes |
| segmentation, also | `train/seg_loss`, `train/dice_loss`, and `train/aux_loss` on a v2 detector | `metrics/mAP50(M)`, `metrics/mAP50-95(M)`, `metrics/AR50-95(M)` of the masks |
| pose, also | `train/pose_loss`, `train/kobj_loss`, and `train/aux_loss` on a v2 detector | `metrics/mAP50(P)`, `metrics/mAP50-95(P)`, `metrics/AR50-95(P)` of the keypoints |

`AR50-95` is the average recall described [above](#validate-and-train). MLflow does not allow parentheses in names, so there
it is `metrics/mAP50-95M`. For these models `run.best` is the epoch with the best masks or keypoints, whose weights are also
`best.folo`. Their runs report epochs only: `on_step_end` is not called, and there is no `lr`.

Four loggers are ready to use. Each package is only imported when you make the object, and a missing one raises
`FoloMissingToolError` with the `pip` command:

| Callback | Needs |
|---|---|
| `WandbCallback(project)` | `wandb` and its login |
| `MlflowCallback(experiment, tracking_uri=)` | `mlflow` |
| `ClearmlCallback(project)` | `clearml` and its settings |
| `CsvCallback(path)` | nothing. For a file anywhere: `csv=True` writes into the folder of the run |

- **What is sent:** the name of the run, the architecture, losses, accuracy, learning rate, and those settings of `train` that
  are numbers, switches or known choices such as `optimizer`. No path, dataset name, address or error message, and
  patterns in `lora_target` are only called `custom`. Add your own with `config=` (`params=` for MLflow).
  `upload_weights=True` also sends the best weights.
- **What the packages add on their own:** W&B and ClearML record the machine, the program and its output: see their settings.
  MLflow tags a run with the path of the program, its git repository, branch and commit, and your login name. Your own values
  replace them: `MlflowCallback(tags={"mlflow.source.name": "train", "mlflow.user": "me"})`, and in the same way
  `mlflow.source.git.repoURL`, `mlflow.source.git.branch` and `mlflow.source.git.commit`.
- **Failures:** a logger that cannot start stops the run, so that no long run goes unrecorded by mistake. After that a
  failure is a warning, and the epochs that are missing are sent with the next one.
- **A run of yours that is active** (`wandb.init`, `mlflow.start_run`, `Task.init`) is used and stays open.
- When FOLO loads MLflow, it turns off its report to its makers with `MLFLOW_DISABLE_TELEMETRY=1`, unless you set the
  variable or imported the package yourself.

### Deployment formats

`model.export(format, output=None, half=False, int8=False, dynamic=False, imgsz=None, frame=None, batch=None, ...)` writes
any format in `folo.SUPPORTED_EXPORT_FORMATS`:

| Format | Output | Needs | `int8` | Validated |
|---|---|---|---|---|
| `folo` | fused `.folo` weights | `folo` program for `int8` | with `data=` | yes |
| `onnx` | ONNX opset 17 | | | yes |
| `triton` | model repository with `config.pbtxt` and `labels.txt` | | | no |
| `deepstream` | `nvinfer` config, labels, box parser source and `Makefile` | | | no |
| `tensorrt` (`engine`) | `.engine` for this GPU, and its `.metadata.json` | `trtexec` or `tensorrt` | | no |
| `openvino` | IR folder | `openvino` | | no |
| `coreml` (`mlpackage`) | `.mlpackage` | `coremltools onnx2torch "torch==2.7.*"` | | no |
| `tflite` (`litert`) | `.tflite`, NHWC input | `onnx2tf` | | no |
| `ncnn` | `.param` and `.bin` folder | `pnnx`, or `onnx2ncnn` without `half` | | no |
| `mnn` | `.mnn` | `MNN` | weights only | no |
| `rknn` | `.rknn` for `target="rk3588"` | `rknn-toolkit2` | with `data=` | no |

Everything but `folo` starts from FOLO's own ONNX export. **Validated** means that FOLO's tests run the exported file and
compare its boxes. The other formats follow the documentation of their tools, so compare a converted model with `model(...)`
on a few images before you rely on it. `ExportResult.validated` says the same in code. For ONNX, OpenVINO
and TensorRT, [`benchmark`](#compare-formats-before-you-deploy) does it on a whole dataset.

```python
print(model.export("tensorrt", half=True, dry_run=True))  # the plan: every command, and what is not installed
model.export("onnx", frame=(1280, 720))                   # for a 1280x720 camera: 640x384 instead of a square
model.export("triton", "repo", name="shapes", max_batch_size=8)
model.export("deepstream", "ds", batch=4, conf=0.3)       # then run `make` in ds/ on the DeepStream machine
```

- **For a camera, pass `frame=(width, height)` of its pictures.** A graph is a square by default, and a wide picture leaves
  almost half of it empty: 1280x720 fills 640x360 of 640x640 pixels. With `frame=(1280, 720)` the input is 640x384, which
  is 40% less to compute. `imgsz` stays the longer side. It works for every format but `folo`, whose weights have no fixed
  size. Pictures of another shape still fit but can get smaller, and an upright one in a wide graph gets very small. If your
  own code feeds the graph, [CLI.md](CLI.md#onnx-export) says how to fit a picture in.
- `dynamic=True` is for pictures of different shapes. Only `onnx` and `openvino` then leave the height and width open, so
  `frame` is an error there. In `tensorrt` and `triton` only the batch stays open, and both fit together.
  [CLI.md](CLI.md#onnx-export) says more about the choice.
- TensorRT 11 no longer has a switch for FP16 and takes the types from the graph. With `half=True` it therefore gets FOLO's
  FP16 graph, and TensorRT 8 to 10 get the FP32 graph and the switch, as before. An engine that TensorRT 11 builds with
  `half=True` takes and gives `float16`, for Triton with `backend="tensorrt"` too, so your own code has to send and read that
  type. Corners above 512 pixels are multiples of 0.5 there, above 1024 of 1. Only the final boxes of a one-to-one head
  (`head="o2o"`) stay `float32`, without these steps. The `input_type` in `.metadata.json` says what the engine takes, and
  `Folo` converts by itself. Triton with `tensorrt=True` keeps `float32`.
- `dry_run=True` returns the `ExportPlan` and writes nothing. A missing converter raises `FoloMissingToolError` with the
  install command, also before anything is written. If TensorRT is installed but does not start, a dry run with `half=True`
  raises the same error as the export.
- The graph decodes its boxes by default, unlike `folo.export`: one `detections` output with corners in input pixels and a
  score per class, before NMS. A one-to-one head gives final `x1 y1 x2 y2 score class` rows. `decode=False` keeps the raw
  outputs. ncnn always gets the raw outputs, because `pnnx` converts the decode step wrongly. rknn gets them by default
  with `int8=True`, because boxes and scores cannot share one int8 scale.
- `data=` is a dataset for `folo`, as in `val`. For rknn it is a folder of images, or a text file with one image per line.
- An existing file is replaced, and a folder keeps its other files. When a file cannot be replaced, the export fails and
  all old ones stay. A Core ML package is replaced as a whole, so only over an empty folder or another package without
  files of yours in it.
- Images go in as RGB in 0..1, centred on a gray (114) canvas. DeepStream pads with black instead, which can move scores
  near the edges slightly.
- Triton options: `name`, `version`, `backend` (`onnxruntime` or `tensorrt`), `max_batch_size` (0 turns batching off),
  `preferred_batch_sizes`, `max_queue_delay_us`, `instances`, `gpus`, `cpu`, and `tensorrt=True` to run the ONNX file
  through TensorRT. DeepStream options: `conf`, `iou`, `gpu_id`, `interval`, `gie_unique_id`.

#### Export of segmentation and pose models

```python
folo.Folo("shapes-seg.folo").export("onnx", "shapes-seg.onnx", dynamic=True)
folo.Folo("people-pose.folo").export("openvino", half=True)
```

The [`folo` program](CLI.md#segmentation-and-pose) writes the graph for them, so they need it for every format.
Their outputs are:

| | `decode=True`, the default | `decode=False` |
|---|---|---|
| segmentation | `det_out`: a row `x1 y1 x2 y2`, a score per class, and the mask coefficients (32 by default) for every anchor. `proto_out`: as many prototypes, at a quarter of `imgsz` | `box_raw`, `cls_raw`, `iou_raw` if there is one, `coef_raw`, `proto_out` |
| pose | `det_out`: a row `x1 y1 x2 y2`, a score per class, and `x y` or `x y visibility` per keypoint for every anchor | `box_raw`, `cls_raw`, `iou_raw` if there is one, `kpt_raw` |

- Boxes and keypoints are in input pixels, and may lie outside the image. Scores and visibility are from 0 to 1. NMS is left
  to you: these models have no one-to-one head.
- Read raw outputs by name. v2 models with an IoU head have `iou_raw` in between, and `box_raw` has `4 * reg_max` channels,
  which is 64 unless the model was made with another `reg_max`.
- The mask of a box: multiply its coefficients with the prototypes and add them up, take the sigmoid, resize that to the input
  bilinearly, and keep the pixels over 0.5 inside the box. FOLO's tests do this with ONNX Runtime and get the masks and
  keypoints of the weights.
- `deepstream`, `int8` for `folo`, `head=`, `max_det=` and `project_neck=` are for detection models, and an error here.
- The `metadata.json` of an OpenVINO folder has the `task`, and for pose the `kpt_shape`. `Folo` does not run exported
  segmentation and pose models: it says so instead of taking them for detectors.

### Exported models: ONNX, OpenVINO, TensorRT

`Folo` opens an exported detection model like weights, and `predict`, `track` and `val` return the same types:

```python
model.export("onnx", "folo-n.onnx")              # pip install onnxruntime numpy pillow
exported = folo.Folo("folo-n.onnx")              # or a folder with OpenVINO IR, or a TensorRT .engine
print(exported("photo.jpg").boxes.xyxy)
print(exported.val("data.yaml").map50_95)
```

| File | Needs | Device |
|---|---|---|
| `.onnx` | `onnxruntime`, or `onnxruntime-gpu` for a GPU | `auto` takes a GPU when the package has one |
| folder with OpenVINO IR | `openvino` | `auto` takes an Intel GPU, else the processor |
| `.engine` | `tensorrt` and `polygraphy` | the first NVIDIA GPU |

All of them need NumPy, and Pillow for image files. The extras `onnx`, `openvino` and `tensorrt` install everything
([setup](#setup-from-a-checkout)). A missing package raises `FoloMissingToolError` with the command.

- **By default, an exported model runs as `fast`.** `.folo` weights run as `balanced` by default. To compare the two, run
  the weights with `model(..., preset="fast", rect=False)`, or with `model(..., preset="fast")` if you exported with
  `frame=` and the picture has that shape.
- **`preset="balanced"` refines the boxes of an exported model**, in `predict`, `track` and `val`.
  [What it does](#balanced-for-exported-models) depends on the model. `accurate` also needs the picture, and is an error.
- Resizing, box selection and scoring follow FOLO's own code. FOLO's tests compare the boxes and the accuracy of ONNX
  Runtime and OpenVINO with the weights. TensorRT has only been tested with a stand-in, not on a GPU, so run `benchmark`
  before you rely on it.
- JPEG files are decoded by Pillow, which rounds some pixels differently from FOLO's decoder. On 40 COCO photos that moved
  mAP50-95 by up to 0.0015. With PNG copies of them the difference was 0.00000001.
- `half=True` stores ONNX numbers in 16 bits, so scores move by about 0.0001 and corners by a fraction of a pixel.
- **In a container with a CPU limit**, ONNX Runtime and OpenVINO never get more threads than FOLO's own engine uses. By
  themselves they start one for every core of the computer, and under a limit of one core that is several times slower. On
  Linux, FOLO reads the processors that the process may use (`taskset`) and the CPU quota, which `docker run --cpus` sets
  (cgroup v2 only). `RAYON_NUM_THREADS` comes before both, and on Windows and macOS only that variable counts. Without a
  limit FOLO changes nothing.
- FOLO only ever lowers the number of threads, as long as it knows how many cores there are. On Windows and macOS, and on
  Linux without the lists of cores in `/sys`, it only knows the processors. With 8 cores and 16 processors,
  `RAYON_NUM_THREADS=12` then gives 12 threads, although ONNX Runtime would start 8 by itself. On such a Linux, a CPU
  quota of 12 cores does the same.
- A graph of a fixed size takes only its own `imgsz`, always sees its whole canvas, and fills up a fixed batch by itself.
  `dynamic=True` leaves both open.
- `val` works on a graph with `frame=` too, and warns: photos of other shapes can get smaller on it than on a square, so do not
  compare its accuracy with that of a square graph.
- The graph of a one-to-one head gives its 300 best pairs of box and class (`max_det` in the export). With a `conf` so low
  that boxes have several classes each, there can be fewer different boxes than the weights give.
- An engine does not say what its outputs are, so `export("tensorrt")` writes `folo-n.metadata.json` next to
  `folo-n.engine`. Keep the two together. An engine from another tool works without that file when it gives decoded or final
  boxes and you pass `names=model.names`. Where the outputs could mean two things, you get an error and no wrong boxes.
- Outputs that do not fit the model are an error too: other sizes, unknown class ids, or fewer results than images.
- `predict_batch` copies the images of a generator, which may reuse one buffer. It borrows those of a list.
- `train`, `profile`, `export` and `benchmark` need the `.folo` weights. So do video files and stream addresses: give an
  exported model the frames.
- ONNX Runtime and OpenVINO report their use to their makers by default. When FOLO loads one of them, it turns that off
  with `ORT_DISABLE_TELEMETRY=1` or `OPENVINO_TELEMETRY_OPTOUT=1`, unless you set the variable or imported the package
  yourself. ONNX Runtime for Windows does not read its variable, so FOLO also calls `disable_telemetry_events()` right after
  the import. What it sends while it loads can still go out there.

#### Balanced for exported models

```python
result = exported("photo.jpg", preset="balanced")
print(result.prediction.effective.score)         # "dfl-loop" for a COCO model, "none" for most others
print(result.prediction.effective.notes)         # what was different from .folo weights, and why
```

| Exported model | What `preset="balanced"` does |
|---|---|
| fitted to COCO, such as `folo-n` | fuses overlapping boxes, scores each box by its neighbours, and runs NMS at 0.78 |
| any other, and models with an IoU head | fuses overlapping boxes, keeps the scores, and runs NMS at 0.70 |
| `reg_max` below 2, or a file that does not say its `reg_max` | the same as `fast` |
| one-to-one head | nothing: its boxes are final |

- **It gains less than with weights.** Weights also know how sure the network is of each side of a box, and a graph does not
  give that. On COCO val2017, the weights of `folo-n` score 38.93 AP with `fast` and 40.14 with `balanced`, and those of
  `folo-s` 44.67 and 45.58. Expect an export to end up in between, and check with `exported.val(data, preset="balanced")`.
- **Scores change for COCO models.** A box with many neighbours that agree gets a higher score, and a lone box a lower one.
  So choose your `conf` again.
- **It needs FOLO's native library.** Without it, or with an older one, the model runs as `fast`. `effective` and the record
  of `val` then say `fast`, and a note gives the reason.
- **Older exports:** ONNX files and OpenVINO folders work as they are. Export a TensorRT engine again, because its old
  `.metadata.json` does not have `reg_max`. Do the same if `exported.info.coco_fit` is `False` for a published model.
- **If you trained on COCO yourself,** [mark the weights](CLI.md#coco-mark) before you export them.
- Programs that run a graph with their own NMS, such as DeepStream, get the plain scores as before. C and C++ programs can
  call [`folo_postprocess`](FFI.md#boxes-from-another-runtime).

### Compare formats before you deploy

```python
report = model.benchmark("data.yaml", formats=["folo", "onnx", "openvino"], imgsz=640)
print(report)
assert report.passed                             # for a check in CI
print(report["onnx"].latency_ms, report.summary())
```

`benchmark` exports each format, runs it on the whole split and compares it with the weights. `report` has one row per
format, with `format`, `size_mb`, `latency_ms`, `inference_ms`, `map50`, `map50_95`, `delta_map_vs_folo`, `validated`,
`device` and `error`. `summary()` gives dictionaries for JSON and `to_df()` a pandas table.

- `validated` means that the format ran on every image and label, and its mAP50-95 is within `tolerance` (0.01) of the
  weights. A split without labels is an error, because it says nothing about accuracy.
- The weights run with `preset="fast"` on square images, as the exports do. So their row can be a bit below
  `model.val(...)` with its default preset.
- `latency_ms` is the median time of one image from pixels to boxes, over `runs` images that are already in memory.
  `inference_ms` is the network's part of it. Compare rows with the same `device`, on a machine that does nothing else.
  Pillow decodes these images, so `benchmark` always needs it, and says so before anything runs.
- Without `formats` it takes all that can run here. A format that fails gets a row with its `error`.
- The exports are deleted at the end. Pass `output="exports"` to keep them, and `half=True` to measure 16-bit exports.

## Video analytics: `folo.solutions`

These classes turn tracked boxes into answers. They need nothing but Python, and Pillow to draw. Use one object per camera.

```python
import cv2                                       # pip install opencv-python
from folo import Folo, solutions

model = Folo("folo-n", auto_download=True)
door = solutions.ObjectCounter([(100, 400), (900, 400)], classes=["person"])

camera = cv2.VideoCapture(0)                     # its frames are BGR, hence bgr=True below. Leave that out for RGB
while (frame := camera.read()[1]) is not None:
    result = model.track(frame, persist=True, bgr=True)      # one camera; for several see "Track" above
    for crossing in door.update(result):
        print(crossing.track_id, crossing.direction)
    door.draw(result.plot()).save("now.jpg")
print(door.in_count, door.out_count, door.per_class)
```

| Class | Answers | `update` returns |
|---|---|---|
| `ObjectCounter(region)` | How many objects crossed a line, or entered and left a polygon, per class and direction | the `Crossing`s of this frame |
| `RegionCounter(regions, fps=)` | How many objects are in each zone, and how long each one stays | a `RegionStatus` per zone |
| `QueueManager(queues, fps=)` | How many are waiting, for how long, and whether that is too much | a `QueueStatus` per queue |
| `SpeedEstimator(fps=, ...)` | How fast each object moves, in `km/h`, `mph` or `m/s` | the speed per track id |
| `DistanceCalculator()` | How far objects are from each other, and when two come too close | a `Distance` per pair, the closest first |
| `RepCounter(keypoints)` | How many repetitions of an exercise each person did, with a pose model | a `RepStatus` per track id |
| `Heatmap()` | Where objects are most of the time | nothing: read `grid`, or `draw` it |
| `ObjectBlurrer(classes)` | Pictures without recognizable faces, number plates or screens | `apply(result)` returns the image |

All of them take `classes` as ids or names. A name that the model does not have is an error, so that a typo cannot switch off
a privacy filter or a count. That works for every result of FOLO, whose `names` or `class_names` say what the model knows. A
plain list of boxes does not, so check your spelling there, or use ids. `draw(image)` returns a new `PIL.Image`, so calls can be chained. `reset()` starts again.
Tracks that are gone are forgotten, so a stream can run for months.

**Counting.** Two points make a line. Crossing to its right-hand side, seen from the first point to the second, is `in`: for
a line drawn from left to right, that is down. Swap the points to swap the directions. Only the piece between the points
counts, and `margin=5` ignores objects that wobble on it by up to 5 pixels. Three or more points make a region. An object
that is inside from the start did not enter. `anchor="bottom"` counts by the feet instead of the middle of the box. Frames
that you pass to `track` one by one need `persist=True`. Without it ids start again at 1 with every frame, and one object
looks like another that jumped.

**Zones.** `regions` maps names to polygons, which may overlap. A `RegionStatus` has `count`, `per_class`, `peak`, `dwell`
(seconds so far per track id), the visits that just `finished`, and `visits`, `mean_dwell` and `max_dwell` over all of them.
A visit ends with the first frame that shows that its object has been gone for more than `patience` seconds. Call
`finish()` at the end of a video to end the visits that are still going on. Occupancy also works with `model.predict`.

**Queues.** `RegionCounter` says who is in a zone in this frame, and `QueueManager` who is waiting in it:

```python
tills = solutions.QueueManager({"till 1": area}, fps=30, anchor="bottom", min_wait=5, max_length=4, max_wait=180)
status = tills.update(result)["till 1"]
print(status.length, status.waiting)              # 2 {7: 41.5, 12: 8.0}: seconds per track id, the first in the queue first
if status.alert:                                  # more than 4 are waiting, or one of them for more than 3 minutes
    open_another_till()
```

With `min_wait`, people who only walk through do not count. Somebody whom the model misses for up to `patience` seconds
keeps the place and the time. Somebody who is seen outside is not waiting from that frame on, but gets both back when they
return within `patience` seconds. When the tracker gives somebody a new id, their time starts again. A `QueueStatus` also has
`peak`, those who were gone for too long and lost their place in this frame (`finished`), and `visits`, `mean_wait` and
`longest_wait` over all of them.

Where people are often hidden, such as behind a pillar, raise `patience` together with the memory of the tracker. `patience`
is in seconds, and the tracker counts frames: at 30 processed frames per second, `patience=3` goes with
`tracker={"track_buffer": 90}` in `model.track`. Somebody who is hidden for longer, or whom the tracker does not recognize,
still starts again. A vehicle that the model calls a car in one frame and a truck in the next can get a second id, and then
it waits twice. `tracker={"class_aware": False}` lets a track go on under another class, which can prevent that.

**Speed.** Say how large things are in one of two ways:

```python
solutions.SpeedEstimator(fps=30, pixels_per_meter=22)                         # a camera that looks straight down
solutions.SpeedEstimator(fps=30, lines=(line_a, line_b), distance=12)         # two lines across the road, 12 m apart
```

One scale is wrong for a camera at an angle, where close objects look larger. Use two lines there. An estimate is no
replacement for a certified instrument.

`fps` is the number of frames per second that reach `update`: with every second frame of a 30 fps video, that is 15. For a
camera with an unsteady rate, leave it out and pass `timestamp=` in seconds with every `update`.

**Distances.** `DistanceCalculator` measures every two objects between their `anchor` points, in pixels, or in metres with
`pixels_per_meter`:

```python
gaps = solutions.DistanceCalculator(pixels_per_meter=22, min_distance=2, classes=["person", "forklift"], anchor="bottom")
for pair in gaps.update(result):
    if pair.alert and pair.first.class_id != pair.second.class_id:    # not for two people, or two forklifts
        print(pair.first.track_id, pair.second.track_id, pair.value)
```

`pair.close` is set in every frame in which two objects are closer than `min_distance`, and `pair.alert` only in the first
one. The same two give another alert after they were apart for more than `cooldown` frames. Results of `model.predict` have
no track ids, so there every close frame is an alert. One scale only fits a camera that looks straight down: at an angle,
people behind each other look closer than they are. Do not use it as a safety device.

**Repetitions.** `RepCounter` takes the angle at the second of three keypoints, and needs a model that finds keypoints:

```python
model = Folo("people-pose.folo")
squats = solutions.RepCounter((11, 13, 15), up_angle=160, down_angle=100)    # hip, knee and ankle in COCO's order
for result in model.track(frames, stream=True):
    for person, status in squats.update(result).items():
        print(person, status.count, status.stage, status.angle)
```

From `up_angle` degrees on somebody is `up`, and up to `down_angle` they are `down`. The way to the other stage and back is
one repetition. A frame in which a keypoint has a probability under `min_conf=0.5` changes nothing. Everybody has a count
of their own, `counts` has all that are remembered, and `total` adds up everybody so far. The angle is that in the image, so
place the camera at the side of the joint.

**Heat maps.** Every box adds 1 to the 8-pixel cells under it. `radius=20, anchor="bottom"` adds a spot at the feet
instead, and `decay=0.999` lets old visits fade. `draw(image, opacity=0.6)` paints `turbo`, `inferno` or `jet` colours.

**Anonymization.** `mode` is `blur`, `pixelate` or `fill`. It covers what the model finds, so use a low `conf`, and with
tracked results `hold=10` to keep covering a place for 10 frames after its object was lost. A tracker starts to follow an
object when it scores 0.6 (`new_track_thresh`). `apply` also covers every detection below that, down to your `conf`, or to
0.1 without one, but `hold` does not work for those: a weak face that is missed in one frame is visible in that frame. To
follow weaker objects too, lower both thresholds, as in `tracker={"high_thresh": 0.3, "new_track_thresh": 0.3}`. Check the
output before you publish it. Only `fill` surely leaves nothing of the pixels.

```python
from pathlib import Path

Path("out").mkdir(exist_ok=True)                 # apply() returns a Pillow image, whose save() needs the folder
blurrer = solutions.ObjectBlurrer(["face", "license_plate"], hold=10)
for i, result in enumerate(faces.track(frames, stream=True, conf=0.1)):
    blurrer.apply(result).save(f"out/{i:06}.jpg")
```

Results of a video file hold no pixels. Read the frames yourself, or pass one as `apply(result, image)`. For a file,
`predict("clip.mp4")` gives every detection, but `track("clip.mp4")` only the objects that it follows. `apply` warns about
that.

## The detector directly

```python
import folo

# Inspect available CPU / GPU devices
report = folo.devices()
print("default:", report.default_device)
for dev in report.devices:
    print(f"  {dev.id}: {dev.name} ({dev.backend}, f16={dev.shader_f16})")

# Load a v1 (folo-n) or v2 (folo-s / folo2-*) .folo checkpoint
with folo.Detector("folo-n.folo", device="auto", precision="f32") as det:
    print(det.info.family, det.info.checkpoint_profile, len(det.classes))

    # Single-image prediction (defaults to preset="balanced")
    res = det.predict("photo.jpg", preset="balanced", conf=0.25)
    print(f"{len(res)} detections in {res.timing.total_ms:.2f} ms")
    for box in res:
        print(f"  {box.class_name} ({box.class_id}): {box.conf:.3f} xyxy={box.xyxy} xywh={box.xywh}")

    # Shorthand call syntax
    fast_res = det("photo.jpg", preset="fast")

    # Batched prediction (homogeneous path or buffer batches run as one native batch call)
    batch = det.predict_batch(["a.jpg", "b.jpg"], preset="balanced")
```

## Accepted image sources (`source`)

`Detector.predict`, `Detector.predict_batch`, and `Detector.profile` accept any of:

| Source type | Notes |
|---|---|
| `str` / `pathlib.Path` | Image file decoded natively by `folo-data` (JPEG, PNG, BMP, WebP). |
| `numpy.ndarray` | HWC `uint8` RGB (`C=3`) or RGBA (`C=4`), or with `bgr=True` BGR or BGRA, as OpenCV has them. C-contiguous and row-strided slices (such as `img[y1:y2, x1:x2]`) pass a borrowed pointer to Rust with **zero extra copy**. So do views of three colors that turn them around (`img[..., ::-1]`). Views that leave out the alpha (`rgba[..., :3]`) do so for plain NumPy arrays that are not views of another type. From other types, such as `np.memmap`, such a view is copied. |
| `PIL.Image.Image` | Uses `RGB` / `RGBA` directly; other modes (e.g. `L`, `P`) convert automatically, and 16-bit gray is scaled to 8 bits, as in a file. Pillow 13.0 and newer lend their pixels with **zero extra copy**, except images over Pillow's 16 MiB block size (about 4 megapixels), which are copied. Older versions always copy: their export can crash the process. |
| `folo.ImageInput(data, width, height, channels=3, stride_bytes=0, bgr=False)` | Raw `bytes`, `bytearray`, or `memoryview` buffer with explicit geometry and optional row stride. |
| `(buffer, width, height[, channels[, stride_bytes]])` | Compact tuple shorthand for `ImageInput`. |

For OpenCV, pass the frame as it is: `det.predict(frame, bgr=True)`. The library reads blue and red in that order, so
nothing is swapped or copied, for whole frames and for crops. For a frame with three channels,
`det.predict(frame[..., ::-1])` does the same. With alpha, use `bgr=True`: turned around, the alpha would come first and
be read as red.

**Zero extra copy** holds for `predict`, and for `predict_batch` under the conditions below. `profile` copies images in
memory before it measures.

**A JPEG can give different results as a path than when you open it with Pillow**, for two reasons:

- **Orientation.** For a path, FOLO turns a JPEG upright by its EXIF tag, which phones often set. Pillow leaves the
  pixels as they are stored. Pass the image that `ImageOps.exif_transpose(image)` returns, or an array made from it. FOLO
  turns no other format.
- **Rounding.** The two decoders round some pixels differently. On 59 COCO photos with `folo-n` and the default
  settings, 90% of the matched scores changed by less than 0.003, and 7 of about 830 objects were found only one way,
  with scores of about 0.25 to 0.30. The same pixels saved as PNG gave identical results as a path and as an array.

Use one way for a comparison.

**Do not change a borrowed image until the call returns**, also not from another thread. The SDK reads a copy of arrays
and views whose pixels are not next to each other in a row, such as `img[:, ::-1]`, of masked arrays (with their fill
value), of read-only `memoryview`s unless NumPy is imported, and of Pillow images as the table says. Everything else is
borrowed:

- in `predict`, always.
- in `predict_batch`, when you pass a list or tuple of only paths, plain NumPy arrays, Pillow's own image types,
  `ImageInput`s and buffer tuples. From any other iterable, or next to an object of another type, every image is copied
  as it is read: a capture loop may read every frame into the same array, iterators such as `PIL.ImageSequence` decode
  every frame into the same image, and a custom object's `tobytes()` may change an image before it in the list.

## Hardware latency-budget profiling

`Detector.profile(...)` mirrors [`folo profile`](CLI.md) — measuring `fast`, `balanced`, and `accurate` on the
detector's live CPU or GPU and recommending the highest-accuracy preset that fits `budget_ms`:

```python
with folo.Detector("folo-s.folo", device="auto") as det:
    prof = det.profile(budget_ms=15.0)  # source=None uses FOLO's deterministic synthetic probe
    print(f"recommended={prof.recommended} meets_budget={prof.meets_budget}: {prof.reason}")
    for entry in prof.presets:
        print(f"  {entry.preset:8s} median={entry.median_ms:.2f} ms ({entry.fps:.1f} FPS)")
```

## Models of the other tasks directly

`folo.Segmenter`, `folo.PoseEstimator`, `folo.Classifier`, `folo.ObbDetector`, `folo.SemanticSegmenter` and
`folo.DepthEstimator` open like `folo.Detector` and take the same images. `folo.inspect_task("model.folo")` says which of them
a file needs, without loading its weights.

```python
with folo.Segmenter("shapes-seg.folo", device="auto") as seg:
    found = seg.predict("photo.jpg", conf=0.3, polygons=True)
    for box, mask, outlines in zip(found.boxes, found.masks, found.polygons):
        print(box.class_name, mask.xyxy, mask.area, len(outlines))

with folo.PoseEstimator("people-pose.folo") as pose:
    print(pose.info.kpt_shape)                   # (17, 3): 17 points with a visibility score
    for points in pose.predict(frame, bgr=True).keypoints:
        x, y, conf = points[0]

with folo.Classifier("scenes-cls.folo") as scenes:
    shown = scenes.predict("photo.jpg", top_k=3)
    print(shown[0].class_name, shown[0].conf, shown.probs[shown[0].class_id])

with folo.ObbDetector("harbor-obb.folo") as harbor:
    for box in harbor.predict(frame, classes=["ship", 4], agnostic_nms=True, bgr=True):
        print(box.class_name, box.conf, box.xywhr, box.corners)

with folo.SemanticSegmenter("street-semseg.folo") as street:
    ground = street.predict(frame, bgr=True)
    print(ground[0].class_name, ground[0].fraction, ground.class_map.pixels[-1, 0])

with folo.DepthEstimator("street-depth.folo") as street:
    print(street.info.min_depth, street.info.max_depth)    # no depth is outside these
    print(street.predict(frame, bgr=True).depth.min)
```

Here the outlines are only traced with `polygons=True`. `Folo` asks for them by default. An `OrientedBox` is a
`DetectionBox` whose `xyxy` is the upright box around it.

## Multi-object tracking

Feed the boxes of every frame into one `folo.Tracker`:

```python
with folo.Detector("folo-n.folo") as det, folo.Tracker(track_buffer=30, min_hits=1) as trk:
    for frame in frames:  # paths, NumPy arrays, or PIL images
        pred = det.predict(frame, preset="fast")
        tracked = trk.update(pred)
        for obj in tracked:
            print(f"id={obj.track_id} {obj.class_name} hits={obj.hits} box={obj.xyxy}")
    trk.reset()
```

| `folo.Tracker(kind)` | For | Options of its own |
|---|---|---|
| `"bytetrack"`, the default | a camera that stands still | |
| `"botsort"` | a camera that moves: it finds the motion in the pixels. `with_reid=True` also compares the colors of objects | `gmc`, `fuse_score`, `with_reid`, `proximity_iou`, `appearance_dist`, `appearance_momentum`, `duplicate_iou` |
| `"ocsort"` | objects that turn, cross and are hidden for a while. `gmc="sparse_block_flow"` makes it follow the camera too | `gmc`, `delta_t`, `inertia`, `use_low_scores` |

How they work and what their options do: [VISION.md](VISION.md#multi-object-tracking). An option of another tracker is an error.

BoT-SORT looks at the pixels, and OC-SORT does with `gmc`. Pass them the frame that the boxes were found in, in any form that
`predict` takes: `trk.update(pred, frame=frame, bgr=True)`. Without `frame`, they use the boxes only. `trk.uses_frames` tells
whether a tracker has a use for it. `Folo.track` does this for you. A file is opened with Pillow.

`Tracker.update` also accepts lists of `DetectionBox`, 6-tuples `(x1, y1, x2, y2, score, class_id)`, or dicts with
`x1/y1/x2/y2/score|conf/class_id|class`. If `notes` has one entry per detection in `found`, use
`tracks.sources` to look up each track's detection and note. Older native libraries omit the indices, so
`tracks.sources` is `None` and the example prints just the track IDs.

`tracks.sources` is also `None` when the library reports indices that cannot be right, such as one past the last detection.
The two cases differ for `folo.Results`. With an older library, it still looks for the only detection that has the class and
score of a track. Wrong indices say that the report cannot be trusted, so no track gets a mask, keypoints or a rotated box.

```python
tracks = trk.update(found)
sources = tracks.sources
for pos, track in enumerate(tracks):
    if sources is None:
        print(track.track_id)
    else:
        index = sources[pos]
        print(track.track_id, found[index], notes[index])
```

## Native export (`folo.coco_fit` preserved)

`folo.export` is the native export of detection models that `Folo.export` builds on. It writes raw head outputs unless you pass `decode=True`.

```python
import folo

# Fused FP16 .folo checkpoint (preserves folo.coco_fit metadata)
exp = folo.export("folo-n.folo", "folo-f16", "folo-n-f16.folo")
print(exp.bytes, exp.coco_fit)

# ONNX opset 17 with dynamic batch axis
onnx_exp = folo.export("folo-s.folo", "onnx", "folo-s.onnx", imgsz=640, dynamic_batch=True)
print(onnx_exp.opset, onnx_exp.bytes)
```

Supported formats: `"folo"` (fused `f32`), `"folo-f16"` (fused `f16`), `"weights"` (unfused `f32`), and `"onnx"`
(opset 17, with optional `imgsz`, `frame`, `batch`, `dynamic`, `dynamic_batch`, `dynamic_hw`, `half`, `project_neck`,
`decode`, `max_det`, and `head`). A checkpoint whose averaged weights do not match their
[checksum](FORMAT.md#checksum-of-a-checkpoint), for example after a broken copy, raises `FoloInvalidWeightsError`.

## Resource management, types, and errors

- **Deterministic cleanup**: use `with folo.Detector(...) as det:` and `with folo.Tracker(...) as trk:`, or call
  `.close()` explicitly (idempotent). Finalizers (`__del__`) also release native handles on GC. Every per-call
  native prediction/JSON buffer is freed before the call returns, except a class or depth map: that is freed when
  nothing uses it any more, also after `.close()`.
- **Several processes**: use a model for the first time in the process that needs it. A fork does not copy FOLO's worker
  threads. So if the parent process has loaded a model (reading `model.names` is enough), exported one or followed a
  camera with BoT-SORT, models raise `FoloNotSupportedError` in a child that was forked afterwards. Creating
  `folo.Folo("folo-n.folo")` before the fork is fine, since that loads nothing. Or start the processes with
  `multiprocessing.get_context("spawn")`. On Linux these fork: `multiprocessing.Pool`, `ProcessPoolExecutor` and the
  workers of PyTorch's `DataLoader`, all up to Python 3.13, and gunicorn with `--preload`. Tried with gunicorn 27.0.1: a
  model that the preloaded app only creates answers in every worker, one that it has loaded or used raises the error, and
  without `--preload` both answer.
  A tracker that another thread is using at the moment of the fork raises the error in the child too. If the fork lands
  in the short moment in which another thread creates, looks up or closes a tracker, a tracker call in the child can still
  wait forever. So with threads that track, use `spawn`. Exported models don't have this check, since ONNX Runtime or
  OpenVINO run them. With ONNX Runtime 1.31 one still answered in the child.
- **Typed results** (`folo/py.typed`): `DetectionBox` (`.xyxy`, `.xywh`, `.tlwh`, `.area`, `.conf`/`.score`,
  `.class_id`, `.class_name`, `.track_id`, `.age`, `.hits`), `Timing`, `EffectiveInference`, `PredictionResult`,
  `SegmentResult`, `InstanceMask`, `PoseResult`, `ClassifyResult`, `ClassScore`, `ObbResult`, `OrientedBox`, `SemsegResult`,
  `ClassShare`, `ClassMap`, `DepthResult`, `DepthMap`, `TrackResult`, `DeviceInfo`, `DevicesReport`, `DetectorInfo`,
  `PresetProfileEntry`, `ProfileReport`, `ExportResult`, and from `Folo` also
  `Results`, `Boxes`, `Masks`, `Keypoints`, `Probs`, `ObbBoxes`, `ValMetrics`, `ClassMetrics`, `TaskMetrics`, `TrainResult`,
  `ExportPlan` and `BenchmarkReport`. `.raw_json` of a prediction or track result is parsed the first time you read it, so a
  loop that only uses the typed fields does not pay for it.
- **Exception hierarchy**: every native error raises a typed subclass of `folo.FoloError` carrying `.status`
  (`FoloStatus`) and `.code` (snake_case): `FoloLibraryNotFoundError`, `FoloAbiMismatchError`,
  `FoloNullPointerError`, `FoloInvalidUtf8Error`, `FoloInvalidConfigError`, `FoloInvalidHandleError`,
  `FoloInvalidImageError`, `FoloInvalidWeightsError`, `FoloIoError`, `FoloDeviceNotFoundError`,
  `FoloGpuOomError`, `FoloNotSupportedError`, `FoloInternalError`, and `FoloPanicError`. The `folo` program adds
  `FoloCliError` and `FoloCliNotFoundError`. `FoloMissingToolError` is also an `ImportError`.
- **Memory in a container**: on the CPU, each process keeps up to 1 GiB of freed memory for the next picture, and under a
  memory limit a quarter of it, at least 64 MiB ([DOCKER.md](DOCKER.md#memory-limits)). Python has no setting for it.

## Testing

```sh
cargo build -p folo-ffi -p folo-cli
PYTHONPATH=python python -m unittest discover -s python/tests -p "test_*.py" -v
```

The tests of exported models skip without NumPy, Pillow, `onnxruntime` or `openvino`, and the others need none of them.
Without a built library most of the suite still runs, and the tests that call native code skip. With `FOLO_LIB` set, a
missing library is an error. [CI](CI.md) runs the suite on Linux and Windows, both with and without the library.

If you also have a `target/release/` build alongside a newer `target/debug/` build, set `FOLO_LIB` to the folder of the one
you want. The `folo` program is then taken from there too. Set `FOLO_REAL_CHECKPOINTS_DIR` to a folder containing
`folo-n.folo`, `folo-s.folo`, and `coco_139_rgb.png` to run the published `models-v2` CPU + GPU exact parity, tracking,
`folo.coco_fit` export, and 200-call soak tests too.

`python python/benchmarks/bench_sdk.py --baseline <other checkout>/python` compares the SDK's own time per frame (image
conversion, options, results, tracking) with another checkout, taking turns in one process. It needs only the standard
library, times NumPy, Pillow and OpenCV input when they are installed, and with `--weights` times real predictions.
