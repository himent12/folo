# The `.folo` file format (v1)

A `.folo` file stores model weights, or a full training checkpoint. It is byte-compatible with
[safetensors](https://github.com/huggingface/safetensors): every `.folo` file is a valid safetensors file, and FOLO adds
conventions for the metadata block and the tensor names. "Writers" below means FOLO's writer; "readers" means FOLO's
reader.

Two levels are distinguished: **container parsing** (the safetensors layer: any valid safetensors file parses) and
**model loading** (requires FOLO metadata). A plain safetensors file without `folo.*` metadata can be loaded only
through the explicit import path in Rust (`ModelFile::import(bytes, meta)` for detection, or
`FoloFile::import(bytes, file_meta)` for any task), where the caller supplies what the metadata would have said. Loading
then follows the same rules below.

## Layout
```
[8 bytes]  N: u64 little-endian, the length of the header in bytes, including any trailing padding
[N bytes]  header: a UTF-8 JSON object whose first byte is `{` (no leading whitespace or BOM), optionally followed
           by ASCII spaces (0x20). Writers pad so that 8 + N is a multiple of 8.
[rest]     data: raw tensor bytes, little-endian, row-major (C order)
```
Header entries:
```jsonc
{
  "__metadata__": { "folo.format": "1", "folo.kind": "weights", "...": "..." },
  "backbone.stem.conv.weight": { "dtype": "F32", "shape": [16, 3, 3, 3], "data_offsets": [0, 1728] }
}
```
Reader acceptance rules (identical to safetensors):
- `N <= 100_000_000` bytes. The header is a JSON object with no duplicate keys. `__metadata__`, if present, maps
  strings to strings.
- `data_offsets` are `[begin, end)` relative to the start of the data section, and `end - begin == numel × dtype size`.
  Taken together, the tensors must cover the data section exactly, with no overlaps and no holes (sorted by `(begin, end)`,
  each tensor starts where the previous one ended; the first starts at 0, and the last ends at the end of the file).
- Zero-sized tensors have `begin == end`. Scalars have `shape: []`. FOLO's reader also refuses a shape whose
  non-zero dimensions multiply past the address space, even when another dimension is 0 (no tensor can have it).
- Readers do not require any particular order of keys or any element alignment.

Writer conventions (always valid under the rules above):
- Tensors are laid out sorted by **descending dtype size, then by name**, which keeps every tensor naturally aligned
  with no padding between tensors (the data section starts at an 8-aligned offset).

## Dtypes
| dtype | bytes | used for |
|---|---|---|
| `F32` | 4 | parameters, buffers, optimizer state (training) |
| `F16` | 2 | parameters and buffers in exported inference files |
| `I64` | 8 | scalar counters in checkpoints (`*.__step`, `ema.__updates`, ...) |
| `U8`, `U32` | 1, 4 | masks and indices. `U8` also carries packed weight blocks |

Readers must support all five. `BF16` and other safetensors dtypes are readable with a clear "unsupported dtype" error
when FOLO cannot use them.

## Metadata (`__metadata__`)
All values are strings; structured values are JSON encoded into a string.

| key | required | value |
|---|---|---|
| `folo.format` | yes | `"1"`. Readers refuse any other major version with a clear message |
| `folo.task` | non-detect | Lowercase task identifier matching `[a-z][a-z0-9_-]*` (e.g. `"segment"`, `"pose"`, `"semseg"`, `"classify"`, `"obb"`, `"depth"`, `"world"`, `"world-vae"`, `"world-value"`, `"omni"`, `"omni-rl"`). Detection files (`folo`, `folo2`) omit `folo.task` on write so v1 detection files stay byte-for-byte identical; readers accept absent or `"detect"` as detection (`TaskKind::Detect`). Non-detection files require `folo.task` (never `"detect"`) and are opened with `FoloFile` (`ModelFile::open` rejects non-detection tasks with `Error::Metadata`) |
| `folo.kind` | yes | `"weights"` (inference / transfer) or `"checkpoint"` (resumable training state) |
| `folo.arch` | yes | family and scale, e.g. `"folo-n"`, `"folo2-n"`, or a custom task architecture such as `"folo-world-n"` or `"folo-omni-n"`. Informational; `folo.config` is authoritative |
| `folo.config` | yes | JSON: for detection (`folo.task` absent or `"detect"`), the full model config as specified in docs/MODEL.md (`family` `"folo"` with `spec: 1` or `"folo2"` with `spec: 3` — legacy pre-compaction `"folo2"` files with `spec: 2` remain supported for loading and resuming — `scale`, multipliers, `num_classes`, `reg_max`, head type `"o2m"` or `"o2o"` — the latter adds the `head.o2o.*` tensors of the NMS-free branch, MODEL.md §6.6; every earlier file is `"o2m"` and loads unchanged — plus optional `folo2`-only flags `iou_head`, `spd_stem`, `plus`, `fullpad`, `mal_bias_prior`, `fdr_loops`, `mhc_neck`, `wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_cls_ctx`, `fdr_edge_sample`, `vit_backbone`, `sta_rich`, `convnext_backbone`, `sparse_refine_k`, `sparse_refine_layers`, `sparse_refine_iter` omitted on `folo` files so v1 JSON stays byte-identical). Readers validate it against the schema of that version, and `num_classes` must equal `len(folo.classes)`. For non-detection tasks (`folo.task != "detect"`), a JSON object with a non-empty `"family"` without surrounding whitespace (never `"folo"` or `"folo2"`) and an integer `"spec"` in `1..=u32::MAX`, plus any task-specific configuration fields |
| `folo.classes` | detect | JSON array of class names, where the index is the class id. Omitted and forbidden on non-detection files |
| `folo.imgsz` | detect | training image size, e.g. `"640"`. Omitted and forbidden on non-detection files |
| `folo.fused` | no | `"true"` if Conv+BN are fused (an inference-only tensor set) |
| `folo.dtype` | no | `"F32"` (default) or `"F16"`: the floating dtype of parameters and buffers |
| `folo.train` | checkpoint | A [Colab swarm](CLOUD.md#train-one-detector-on-a-colab-gpu-swarm) adds `swarm_size` to the saved training config. Absence means one worker. A continuation must keep this count because it determines the schedule. `source_sha256` names the [weights files the run used](#weights-files-a-run-used), and `data_crc32` and `ema_crc32` are the [checksums](#checksum-of-a-checkpoint). JSON: the resolved TrainConfig (docs/API.md) with every default filled in (informational; the contracts below are authoritative for resuming; `LossConfig` and `TrainConfig` use `#[serde(default)]`, so older checkpoints deserialize cleanly to legacy defaults while checkpoints trained with opt-in fields such as `box_loss: "rpiou" \| "saeiou"`, `dfl_ot_weight > 0`, `dfl_crps_weight > 0`, `mal_gamma > 0`, `nwd_weight > 0`, `musgd.ortho: "polar3_cs9"`, or `ema_mode: "power"` must be resumed with a binary that supports those fields) |
| `folo.optim` | checkpoint | JSON: optimizer contract, see below |
| `folo.sched` | checkpoint | JSON: LR / momentum schedule contract, see below |
| `folo.ema` | checkpoint, if EMA | JSON: `{ "decay": 0.9999, "tau": 2000 }` in legacy mode (a fine-tune's shorter window has a smaller pair: docs/MODEL.md §8.5), or with an optional `"power": { "gamma_0": 6.94, "rho": 0.25, "lf_min": 0.01, "t_0": <f64> }` object for `PC-PEMA` (`EmaPowerConfig`, docs/MODEL.md §8.5). `power` uses `#[serde(default, skip_serializing_if = "Option::is_none")]`, so legacy `folo.ema` entries omit it and stay byte-identical while older checkpoints without `power` deserialize cleanly to legacy exponential ramp EMA (`decay × (1 − exp(−u / tau))`, `u = ema.__updates`). Both `EmaContract` and `EmaPowerConfig` reject unknown fields and validate all `power` parameters on open and resume |
| `folo.rng` | checkpoint | JSON: `{ "algo": "<generator name from folo_core::rng, e.g. xoshiro256pp>", "seed": <u64>, "streams": { "<stream name>": "<state as lowercase hex of the generator's state words, little-endian>" } }`. Stream names are defined by the trainer (e.g. `data`, `augment`, `init`) |
| `folo.epoch` | checkpoint | number of completed epochs in a checkpoint (`folo.kind = "checkpoint"`). In v1, checkpoints are written only at epoch boundaries, so no within-epoch loader position is stored. Opt-in mid-epoch `weights/step.folo` snapshots and rolling `weights/epoch_NNN.folo` snapshots (`folo.kind = "weights"`) also record the 1-based epoch here (`step.folo` alongside `folo.step`) |
| `folo.step` | no | global optimizer step count recorded in mid-epoch `weights/step.folo` snapshots (`save_every_steps > 0`, docs/MODEL.md §8.3) |
| `folo.metrics` | no | JSON object: for detection, best validation metrics `{ "map50", "map50_95", "precision", "recall", "best_f1_conf"? }` (`best_f1_conf`: the confidence precision and recall are taken at, docs/METRICS.md; absent in files written before it) on checkpoints and exported weights, or that epoch's validation metrics on rolling `weights/epoch_NNN.folo` snapshots (`keep_last_epochs > 0`); for non-detection tasks, any JSON object (non-object JSON values are rejected) |
| `folo.amp` | checkpoint, if `folo.train` has `"amp": true` | JSON: the loss scaler of a mixed-precision run (docs/MODEL.md §8.8), `{ "scale": 16384.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000, "growth_tracker": <finite steps since the last growth or backoff, below growth_interval>, "skipped_steps": <steps skipped for overflow in the run>, "skip_streak": <steps skipped in a row up to now, at most skipped_steps> }`. `scale` lies in `[2^-126, 2^126]` (it and its inverse are normal f32 values). Every scale the default factors reach from `2^16` is a power of two, so the number round-trips exactly and a resume continues bit-exactly, including a run of skipped steps that spans the checkpoint (it still fails at the trainer's limit). A mixed-precision checkpoint without it does not resume |
| `folo.best` | checkpoint | JSON: early-stopping state `{ "epoch": <best epoch, -1 if none>, "fitness": <best fitness, null if none> }`, see docs/MODEL.md (validation schedule) |
| `folo.rank_table` | no | Compact DFL-Rank JSON from `bench/fusion/train_rank.py` with `num_features` 25 or 27. The 27-feature variant requires a v2 IoU head and `iou_alpha = 0`. |
| `folo.edge_table` | no | Compact Box-Edges v1 JSON from `bench/fusion/train_edges.py --json` for RGB detectors. |
| `folo.coco_fit` | no | `"true"` on COCO-fitted detection checkpoints/weights (used by preset resolution to gate COCO-calibrated `DFL-Rank` rules; [`folo weights tables`](CLI.md#coco-mark) sets and removes it; `"false"` unmarks a published file; training never keeps it; preserved by `folo weights soup` only when every input carries `folo.coco_fit = "true"`) |
| `folo.wiou_iou_mean` | checkpoint, if `wiou_v3` | Decimal `f32` string holding the WIoU v3 running EMA `L_IoU_bar` for the one-to-many head |
| `folo.wiou_iou_mean_o2o` | checkpoint, if `wiou_v3` + `o2o` | Decimal `f32` string holding the WIoU v3 running EMA `L_IoU_bar` for the one-to-one head |
| `folo.nonfinite_streak` | checkpoint | Consecutive non-finite batch count at the end of the checkpoint's epoch (carried across resumes toward `MAX_NONFINITE_BATCHES = 10`) |
| `folo.packing` | no | `lut1` or `lut1-init` for [packed detector weights](#packed-detector-weights). Omit for ordinary files |
| `folo.soup` | no | JSON provenance written by `folo weights soup` (`folo_nn::io::soup::soup_files` / `soup_to_bytes` / `soup_to_bytes_allow_single`): `{ "inputs": ["a.folo", ...], "weights": [0.5, ...], "sources": ["ema" \| "model", ...], "use_ema": true \| false, "fuse_bn": true \| false, "bn_recalibrate"?: { "layers", "batches", "images", "imgsz", "batch", "seed" }, "greedy"?: { "min_delta" \| "top_k", "imgsz", "batch", "eval_dtype", "val_images", "candidates", "trials", "selected", "selected_indices", "best_single_map50_95", "final_map50_95", "delta_map50_95" } }` |
| `folo.condense` | no | JSON provenance written by `folo weights condense` (`folo_vision::condense::condense_file` / `condense_bytes` / `condense_model_file`): `{ "operations": ["sparse_layers:2->1", ...], "before_params": <usize>, "after_params": <usize>, "fused": true \| false, "dtype": "f32" \| "f16", "stripped_tables": ["folo.rank_table", ...] }` |
| `folo.quant` | no | JSON: the int8 calibration `folo quantize` stores in a fused `f32` weights file (docs/MODEL.md §9.6): `{ "version": 2, "method": { "kind": "percentile", "p": 0.0001 } \| { "kind": "min_max" } \| { "kind": "mse" }, "images": <calibration images>, "ranges": { "<boundary>": [lo, hi], ... }, "channel_ranges": { "<boundary>": [[lo, hi], ...], ... }?, "u8_stem": true, "f32_convs": ["<conv>", ...], "weights": "<fingerprint>"? }`. `version` defaults to `1` when absent; `folo quantize` / `Calibrator::finish` writes `version: 2`, and readers accept `1..=2` and reject any version outside that range (including `0` and unsupported future versions). `channel_ranges` (omitted when empty) and `u8_stem` (default `false` when absent; `true` from `Calibrator::finish`) are honoured whenever present in either version (missing `channel_ranges` entries fall back to per-tensor `ranges`); only per-part concat scale decoupling is gated on `version >= 2`. A boundary is named by its layer's tensor prefix (`backbone.stem`, `backbone.stage2.cv1`, `neck.out4.cv2`, `backbone.psa.block0.attn.proj.in`, ...); `min_max` is the CLI's `--method minmax`; `f32_convs` (default `[]` when absent) lists convs kept in `f32` (`folo quantize` / `calibrate_sample` selects them via `Calibration::with_sensitivity_f32` and `SensitivityPolicy::default()`, while `calibrate` / `Calibrator::finish` leave it empty); `weights` is a 64-bit FNV-1a hex fingerprint of the fused tensors (names, shapes, dtypes, `f32` bits) the ranges were measured on, and a reader refuses the calibration for other tensors. Rewrites keep it like any unknown key, so a file whose weights a tool changes must be quantised again |
| `folo.start_record` | no | SHA-256 (lowercase hex) of `start/record.json` of the training run that made the weights, see [Start record of a run](#start-record-of-a-run). Exporting and quantizing keep it. A file whose weights come from several runs (`folo weights soup`) or from another network (`folo weights condense`) must not have it |
| `folo.created` | no | RFC 3339 timestamp |
| `folo.version` | no | FOLO version that wrote the file |

Unknown `folo.*` keys must be preserved by tools that rewrite a file. Keys outside the `folo.` namespace are ignored.

A model config in `folo.config` with a setting that the reader does not know is refused, because the network would differ.
The message names the setting and compares `folo.version` with the reader's version.

For `folo` and `folo2` detectors, `folo.config.dfl_margin` is an optional integer from 0 to 4.
It defaults to zero and writers omit it at zero. A positive value changes the box coordinates
decoded from the same tensor shapes. Readers must apply the inset in [MODEL.md §6.4](MODEL.md#64-decode-inference)
or reject the model. The field also travels with raw ONNX heads in `folo.config`.

For `folo-n`, `folo.config.compact_box` is an optional boolean, omitted when false.
True selects [24 and 32 hidden box channels](MODEL.md#compact-nano-box-head) in
every detection level, including the one-to-one copy when present. The layer names
and 64 output channels stay the same. The field is invalid when true on other
families or scales. Readers must recognize these shapes or reject the file.
For `folo` (v1) detectors, `folo.config.cls_channels` is an optional integer
in `1..=4096` (omitted when unset) overriding the classification branch hidden
width `c_cls = max(C_P3, min(nc, 100))`; it is rejected on `folo2`.

### Weights files a run used

Detector training records which weights files it loaded, as `source_sha256` in `folo.train` and at the top level of the
run folder's `config.json`, next to `train_images`:

```json
"source_sha256": { "weights": "<sha256>", "teachers": ["<sha256>", "<sha256>"] }
```

Each value is the SHA-256 in lowercase hex of the file as it was loaded, the same number `sha256sum` prints.

- `weights`: the start weights (`--weights`), or `"none"` for random weights.
- `teachers`: one value per teacher, in the order of `distill.teacher`. Empty without a teacher.
- `earlier_teachers`: teachers of earlier epochs that a resume replaced or dropped. A teacher that stays is not listed,
  also when its place in the list changes. Omitted when there are none.

It is a record and not a setting: `--set` does not take it. A resume keeps it. If a teacher file has changed since, the
resume stops, because the training target would change halfway; naming the teacher again with `--teacher` continues with
the new file. A checkpoint without `source_sha256` did not record its sources: it is from an older version or from
training of another task. Resuming it does not add the record, as its start weights are no longer known. So a teacher
file that changed between two resumes of such a run goes unnoticed, and the log says so.

Cached teacher features (`distill.vfm_dir`) and the dataset are not covered. The start record below has them.

### Start record of a run

`folo train --set start_record=true` makes a detection run write down what it reads and what it starts from, before its
first step. Later you can check which pictures, labels and weights went into a file. The setting is off by default, and
then no file changes. The record is the folder `start/` of the run:

| file | content |
|---|---|
| `inputs.sha256` | the SHA-256 of every file that the dataset is made from, one line each, sorted by name. `sha256sum --check` in the dataset folder reads it |
| `train.txt`, `val.txt` | the images of the two splits, in the order of the dataset |
| `initial.folo` | the state before the first step, as a checkpoint of epoch 0 |
| `record.json` | the settings, the program, files from elsewhere, and the digests of the files above |

Names are relative to the dataset folder, with `/`. Of anything outside of it, the record has only the last part of the
path, and no user or computer name. That is also so for a path of another system in an image list. Files that FOLO only
looks at to find out what kind of dataset a folder has are not in the list.
Settings that name places (`dataset`, `trackers`, `distill.teacher`, `distill.vfm_dir`) are left out. The name of the
run, the classes and the file names are in it, so look at them before you publish a record.

`record.json` has `"format": "folo-start-record"`, `"version": 1` and these keys:

| key | value |
|---|---|
| `created`, `run` | when it was written, and the name of the run |
| `program` | `version`, and the `file` name and `sha256` of the program that ran. With the Python package that is the Python interpreter, which says nothing about FOLO |
| `seed`, `settings`, `classes` | the seed, all settings of the run, and the class names |
| `outside.weights`, `.teachers`, `.features` | `file` and `sha256` of the start weights, of each teacher, and of `meta.json` and `features.bin` of each feature folder. `"none"` if the run has none |
| `outside.matched_features` | how many training `images` have cached features, and the `sha256` of a text with one line for each image of `train.txt`: the number of the feature folder and of the record in it, both from 0, such as `0 17`, or `-` for an image without features. `"none"` if the run has none |
| `data.files`, `.inputs_sha256` | the number of lines and the SHA-256 of `inputs.sha256` |
| `data.images`, `.labels` | the number of `files` and the SHA-256 of only those lines of `inputs.sha256` that have images, or labels. So you can compare the pictures alone |
| `data.about` | the files about the whole dataset: `data.yaml`, COCO JSON, image lists, `soft_scores.jsonl`. One outside of the dataset folder has `"outside": true` and is only here |
| `data.train`, `.val` | the number of `images` and the SHA-256 of `train.txt` and `val.txt` |
| `data.left_out` | pictures that were found but not used: `image`, the `file` that is the cause, and the `reason`: `unreadable_image`, `missing_image`, `broken_label` or `repeated_image_id` |
| `start` | `epoch` (0), the SHA-256 of `initial.folo`, the number of `tensors`, and `tensors_sha256` |

Every weights file of the run has the SHA-256 of `record.json` as `folo.start_record`: `last.folo`, `best.folo`, the
files of single epochs and steps, and what `folo export` and `folo quantize` make of them. `folo describe MODEL.folo`
shows it, and `sha256sum start/record.json` has to print the same number.

**The data stays the same.** The first time the run reads a file, its SHA-256 is fixed. Every later read has to give the
same bytes, or the run stops and names the file. The digest is taken from the bytes that go to the decoder, so nothing
can change between the check and the use. With `--cache ram` a picture is checked when it enters the memory. Labels, start
weights and teachers are read once and stay in memory. The digests of the features are those of the files that the run
has open, also when others have taken their place.

**A resume keeps the record.** It reads the dataset again and compares everything with the record. It stops if a file,
the splits, a teacher or the features are not the same, or if a file in `start/` is missing or changed. It also stops if
an image gets other cached features than before. An image finds them by the end of its path, so that can happen when the
dataset is in another folder. It never writes a new record.

**The digest of the start.** `tensors_sha256` covers the tensors and not the header, which has the time. The same
program, settings, data and seed give the same value on the same kind of machine. So you can start the run again and
compare it. A file with trained weights that only claims to be the start has another value. To calculate it:

```python
import hashlib, json, struct

def tensors_sha256(path):
    file = open(path, "rb").read()
    size = struct.unpack("<Q", file[:8])[0]
    header = json.loads(file[8 : 8 + size])
    header.pop("__metadata__", None)
    digest = hashlib.sha256()
    for name in sorted(header, key=str.encode):
        tensor = header[name]
        dims = ",".join(map(str, tensor["shape"]))
        digest.update(f"{name}\0{tensor['dtype']}\0{dims}\0".encode())
        start, end = tensor["data_offsets"]
        digest.update(file[8 + size + start : 8 + size + end])
    return digest.hexdigest()
```

**Cost.** Measured with made-up pictures of 172 KB on a cloud machine with 8 virtual CPUs. Opening 20,000 pictures and
their labels (3.4 GB) took 2.6 to 2.9 s instead of 1.3 to 1.6 s. On a slow disk, expect the time it takes to read the
whole dataset once. The lists of these files take 4.4 MB, and the starting state of `folo-n` 42 MB. Without `--cache`,
the pictures are checked again in every epoch: training images took about 4% longer to load, and 13% in an earlier
measurement on another machine. With `--cache ram` each picture is checked once.

**Limits.** All images and labels have to be inside the dataset folder. `--cache disk` is refused, because it notices a
changed picture only by its length and time. A run uses one machine, with one or more devices: `folo train --cloud`
refuses `--set`, and the server cannot resume such a run.

**What it cannot show:**

- That the pictures are what their names say, or that you may use them. Compare the list with the one of the publisher.
- That the computer was honest. The record shows that files fit together, and somebody who controls the computer can
  write a false one.
- What was added to a file after training, such as `folo.rank_table`, `folo.edge_table` or the calibration in
  `folo.quant`, and which data that came from.
- Changes inside the feature files during the run. They are hashed at the start and at a resume only.
- That every part of the run compared itself with the record. FOLO 0.1.0 does not know the setting: it continues such a
  run without comparing anything, and keeps the entry. Its checkpoints have no `start_record` in `folo.train`. Later
  versions notice that when they resume the run, and remove the entry.

### Segmentation and pose metadata

Segmentation and pose models ([VISION.md](VISION.md#instance-segmentation-and-pose)) are detectors with extra tensors.
Their weight files use the custom-task contract:

- `folo.task`: `"segment"` or `"pose"`.
- `folo.arch`: the detector's with the task, for example `"folo-n-segment"`.
- `folo.config`: a JSON object with
  - `"family": "folo-segment"` or `"folo-pose"`, and `"spec": 1`;
  - `"arch"`: the detector's architecture (`"folo-n"`), `"classes"` (one name per class) and `"imgsz"`;
  - `"detector"`: the detector's own config, as `folo.config` of a detection file;
  - for `segment`, `"num_protos"`: the number of mask prototypes;
  - for `pose`, `"kpt_shape": [K, D]` with `D` 3 (`x y visibility`) or 2, and optionally `"flip_idx"`, the keypoint that
    takes each one's place in a mirror image.
- Tensors: the detector's under their usual names, then `proto.{cv1,cv2,out}.*` and `coef.{p3,p4,p5}.*`, or
  `kpt.{p3,p4,p5}.*`.

`folo.fused` and `folo.dtype` mean what they do for detectors. `FoloSegmentModel::open` and `FoloPoseModel::open` read
these files. So do `folo val`, `predict`, `export` and `describe`; commands for detectors only refuse them.

### Semantic segmentation metadata

Semantic segmentation models ([VISION.md](VISION.md#semantic-segmentation)) use the same keys:

- `folo.task`: `"semseg"`, and `folo.arch`: for example `"folo2-n-semseg"`.
- `folo.config`: `"family": "folo-semseg"`, `"spec": 1`, `"arch"`, `"classes"`, `"imgsz"` and `"detector"` as above, and
  `"ignore_index"`: the mask value of pixels without a class.
- Tensors: the detector's `backbone.*` and `neck.*` without its `head.*`, then `decoder.lateral{0,1,..}.*` from the
  finest level to the coarsest (three for `folo`, four for `folo2`), `decoder.fuse.*` and `decoder.out.{weight,bias}`.

### Classification and oriented-box metadata (`folo.task = "classify"`, `"obb"`)

Classifiers and oriented-box detectors ([VISION.md](VISION.md#image-classification-classify)) share one layout:

| Key | `classify` | `obb` |
|---|---|---|
| `folo.arch` | `"<detector>-classify"`, such as `"folo-n-classify"` | `"<detector>-obb"`, such as `"folo2-s-obb"` |
| `folo.config.family` | `"folo-classify"` | `"folo-obb"` |
| `folo.config.spec` | `1` | `1` |

The other keys of `folo.config` are:

- `"arch"`: the detector it is built on, such as `"folo-n"` or `"folo2-s"`.
- `"detector"`: that detector's full config, as a detection file has it in `folo.config`. Readers rebuild the model from
  it. Its `num_classes` must equal the length of `"classes"`, and its family and scale must agree with `"arch"`.
- `"classes"` and `"imgsz"`: what a detection file keeps in `folo.classes` and `folo.imgsz`.
- `classify` only: `"embed"`, the channels of the image embedding, and `"dropout"`.

The tensors keep the detector's names, so detection weights transfer to both tasks. A classifier has `backbone.*`,
`head.conv.*` and `head.linear.*`. An oriented-box model has every tensor of the detector and `angle.p3|p4|p5.*`; a
v1 model with `head = "o2o"` also has `o2o_angle.*`.

### Depth metadata

[Depth models](VISION.md#monocular-depth) have the backbone and the neck of a detector and their own decoder:

- `folo.task`: `"depth"`.
- `folo.arch`: the detector's with the task, for example `"folo-n-depth"`.
- `folo.config`: a JSON object with
  - `"family": "folo-depth"` and `"spec": 1`;
  - `"arch"`: the detector's architecture (`"folo-n"`), and `"imgsz"`;
  - `"detector"`: the detector's own config, as `folo.config` of a detection file. Its classes have no meaning here;
  - `"min_depth"` and `"max_depth"`: the smallest and the largest depth that the model predicts, in the unit of its
    training data.
- Tensors: the detector's `backbone.*` and `neck.*` under their usual names, then `depth.entry.*`,
  `depth.stage{i}.{lateral,fuse}.*` (from P4 to P3, and to P2 for `folo2` detectors), `depth.refine.*` and
  `depth.out.{weight,bias}`. There is no `head.*`.

`FoloDepthModel::open` reads these files; the detector commands refuse them.

### Unified Vision-World metadata (`folo.task = "omni"`)

Unified FOLO-Omni (`FoloOmniModel`, [OMNI.md](OMNI.md)) weights and checkpoints use the custom-task `.folo` contract:

- `folo.task`: `"omni"` (`TaskKind::Other("omni")`, `folo_omni::omni_task_kind()`).
- `folo.arch`: `"folo-omni-tiny"`, `"folo-omni-n"`, `"folo-omni-s"`, or `"folo-omni-m"`.
- `folo.config`: JSON object of `OmniWeightsMeta` (`crates/folo-omni/src/io.rs`):
  - `"family": "folo-omni"` (`OMNI_FAMILY`) and `"spec": 1` (`OMNI_FORMAT_SPEC`).
  - `"model"`: complete `OmniModelConfig` (`scale`, `image_size`, `num_classes`, optional `class_names`, `context_len`,
    `action`, optional `memory_channels` / `memory_horizon_steps` / `memory_object_gating`, `predict_reward_done`,
    `reg_max`, optional `dfl_margin`, `iou_head`, optional `o2o_head`, optional `p2_head`, `object_prior`, optional
    `normalize_scene_prior`, `predictive_fusion`, optional `bridge_loops` (omitted when `== 1`), optional
    `bridge_step_mod`, optional `diff_attn`, optional `action_prior_head`, optional `latent_channels` / `latent_space` /
    `latent_downsample`, optional `spd_stem`, optional `attn_window`, optional `pixel_perception`, `max_context_noise`,
    `max_grid_hw`, `grad_checkpoint`).
  - `"default_solver"` (`OdeSolver`), `"default_denoise_steps"` (`>= 1`, default `4`), optional `"action_space"`
    (validated against `model.action`), and optional `"calibration"` (`OmniCalibration` post-hoc temperature,
    horizon-decay, conformal, and OOD calibration parameters).
- `folo.omni.best_from_val` *(checkpoint only)*: `"true"` or `"false"`, recording whether `folo.best.fitness` came from
  validation (`val_psnr_1step`, `val_map50`, or `JointComposite` in `Joint`/`WorldSelfSupervised`, or `-val_det_loss` /
  `val_map50` in `VisionOnly`) rather than negative training loss (`crates/folo-omni/src/train/checkpoint/mod.rs`).
- `folo.omni.objective_rev` *(checkpoint only)*: integer revision string of `OmniObjective` calibration (`1` when absent
  on legacy checkpoints).
- `folo.omni.best_step` / `folo.omni.best_hash` *(checkpoint only, optional)*: optimizer step count at `folo.best.epoch`
  and 128-bit hex content digest of the paired `weights/best.folo` artifact, used during resume for two-phase crash
  recovery (`best.staging.folo` promotion), stale-artifact rejection, and exact-peak standalone recovery.
- `folo.omni.vae_fingerprint` / `folo.omni.vae_latent_scale` *(latent weights & checkpoints)*: 64-bit FNV-1a decimal `u64`
  fingerprint and exact `latent_scale` of the frozen `WorldVae` paired with a latent-space training run, verified
  fail-fast on `OmniTrainer::resume_latent` and `folo omni rl-train --vae` to reject mismatched VAEs or pixel-vs-latent
  cross-resumes.
- `folo.omni.aux_vision_state` *(checkpoint only, optional)*: JSON object (`AuxVisionResumeState`) persisting
  interleaved Vision + World co-training state (`used_aux_vision`, `epoch_cursor`, `batches_drawn_in_epoch`,
  `world_steps_since_aux`, and `augment`), enforced on resume so reattaching the auxiliary dataset reproduces the exact
  batch cursor, cadence, and augmentation configuration.
- `folo.omni.task_balance_state` *(checkpoint only, optional)*: JSON object persisting adaptive flow-vs-detection task
  balance state across resumes.
- `folo.omni.teacher_fingerprint` *(checkpoint only, optional)*: 64-bit decimal `u64` fingerprint of the frozen vision
  teacher when `vision_teacher.enabled = true` (verified on resume so teacher presence and identity match).
- Loading validates six core sentinel tensor shapes (`encoder.stem_spd.conv.weight` when `spd_stem = true`, else
  `encoder.stem_conv.conv.weight`; `encoder.p5_rope.cos_h`, `detect_head.cls.p3.out.weight`,
  `detect_head.box.p3.out.weight`, `dynamics.in_conv.weight`, `dynamics.out_conv.weight`, preferring `ema.*` when
  present) plus conditional sentinels for `p2_head` (`neck.out2_proj.conv.weight`, `detect_head.cls.p2.out.weight`,
  `detect_head.box.p2.out.weight`, and `detect_head.o2o.p2.cls.out.weight` when `o2o_head = true`), `bridge_step_mod`
  (`bridge_step_mod.n3.step_embed.weight`, `bridge_step_mod.n3.proj.weight`), `diff_attn` (`dynamics.mid.rope2d.cos_h`,
  `dynamics.mid.attn.0.attn.lambda_q1`), and `action_prior_head` (`action_prior.fc1.weight` plus
  `action_prior.logits_out.weight` for discrete or `action_prior.mean_out.weight` for continuous actions) before
  allocating model weights. Because `FoloOmniModel` uses `GroupNorm` throughout (zero `BatchNorm`), F16 exports
  (`export_omni_f16`) are always unfused (`fuse = false`, `folo.fused` omitted).

### Detector calibration tables

Each optional table is a JSON object encoded as a metadata string. Omit the key when absent.
The schema and numerical checks are identical to those for external tables in
[`LoadedRankTable`](../crates/folo-vision/src/fusion/rank/table.rs) and
[`LoadedEdgeTable`](../crates/folo-vision/src/edges/table.rs).
Readers can inspect the raw strings without parsing either table. Only DFL-Rank scoring and
RGB edge refinement select them, independently. Explicit tables take precedence.
Older files fall back to the built-in COCO coefficients.

[`folo weights tables`](CLI.md#detector-calibration-tables) edits the header and copies all tensor
bytes, including packed blocks, EMA and optimizer state. Detection weight export, Conv+BN
fusion and LUT packing preserve both keys. `folo train --weights`, `folo weights soup`,
structural `folo weights condense` and `folo quantize` discard them because transfer, averaging,
pruning and int8 inference can change the detector outputs. `folo train --resume` discards them too. Fit new tables for the resulting model.

## Packed detector weights

The optional `folo.packing` metadata key selects a storage encoding for
native detection weights. Both versions require `folo.kind=weights`
and `folo.dtype=F16`. The task is absent or `detect`. Use `lut1` for
fused inference weights (`folo.fused=true`) or `lut1-init` for
[unfused weights](#training-initializers) (`folo.fused` absent or false).
Checkpoints, plain imports, other tasks, `folo.quant` calibration and unknown
packing versions are rejected. Ordinary files without a marker use the
standard dtype rules, including for `U8` tensors.

All tensors belong to the model namespace. At least one must be a packed
weight. Keep small tensors (`< 4096` elements), 1-D parameters (biases,
LayerNorm, LayerScale `gamma1`/`gamma2`), depthwise convolutions
(`[C, 1, kH, kW]`, including `backbone.hyper.pe` and `backbone.area_attn.pe`),
and iterative FDR head weights (`head.fdr.*`, including `head.fdr.cls_proj`)
in F16. Store each packed `*.weight` (dense 4-D convolutions including
`backbone.area_attn.{qkv,proj,ffn1,ffn2}.conv.weight`, and dense 2-D linear
projections including `backbone.aifi*.{qkv,proj,ffn1,ffn2}.weight`,
`backbone.hyper.ffn*`, `neck.pad_*`, and `neck.mhc_mix.*`) as a
one-dimensional `U8` vector. The physical tensor length is the exact byte
count below. Multi-byte numbers are little-endian.

| Byte offset | Type | Meaning |
|---:|---|---|
| 0 | `u8` | Code width `b`, 3 through 8 bits |
| 1 | `u8` | Literal flag `e`, 0 or 1 |
| 2 | `u16` | Positive group length `g` |
| 4, 8 | two `u32` | Output and input widths `O` and `I`, both positive |
| 12, 16 | two `u32` | Kernel height `H` and width `W`. Both zero for a matrix or both positive for a convolution |

Let `N` be the element count of `[O,I]` or `[O,I,H,W]`. Groups partition
each flattened output row exactly, so `g` divides `N/O`. Follow the
20-byte header directly with these sections in order.

1. A table of `2^b − e` finite F16 values shared by the tensor.
2. `N/g` positive finite F16 scales, one per group in row-major order.
3. `ceil(N × b / 8)` bytes of unsigned indices. Write the least significant
   bit of the first index to bit 0 of byte 0. Continue in increasing bit
   order across bytes and group boundaries. Unused high bits are zero.
4. When `e=1`, append one finite F16 literal for each all-ones index in
   encounter order. When `e=0`, all indices address the table.

For a regular index multiply the selected value by its group scale in
F32 and round once to F16, nearest with ties to even. A literal replaces
that product directly. Reject nonfinite decoded values and missing or
excess literals. The loader checks the shape and section lengths before
allocating decoded storage. It checks numerical values and bit padding
when reading that tensor. Loading into an existing module first checks all
packed payloads selected for transfer, before copying any parameter. A
skipped matrix in a partial load needs no payload scan.

The fast path takes 4 and 5 bits with or without escapes, and 6 and 8
bits without. Groups need at least 16 weights on x86-64 with AVX2 and
F16C, and otherwise at least 64 that fill whole bytes. The loader checks
all coefficients and scales and bounds every product using the largest
coefficient magnitude and scale. If the bound overflows F16, the scalar
decoder checks the actual index sequence. An overflowing product matters
only if that group uses the coefficient. The loader counts escape codes
and checks the corresponding literals before expanding directly into
contiguous CPU F32 parameters, or into F16 tensors on demand. It rounds
each scaled entry to F16 before widening and keeps at most one group’s
table in scratch space. The processor changes how fast this is, not one
bit of the result. Other layouts and devices retain the ordinary tensor
decoding and copy rules.

`Container` exposes the physical safetensors data. `FoloFile` and `ModelFile`
report logical F16 shapes and physical byte offsets. They expand tensors
on demand and consume the packing key so an ordinary re-export contains
standard weights. Code using the raw container must handle packing itself.
The detector uses the usual inference arithmetic after loading. File size,
parameter count and device storage are separate measurements.

The [calibration recipe](../bench/lut/README.md) fits tables and scales
with unlabeled training images.

### Training initializers

`lut1-init` uses the same block format and lets one download support both
inference and transfer. It includes the actual BatchNorm tensors. The
model loads in the ordinary unfused layout. Training can update every
branch and exporting writes ordinary dense weights.

In addition to `*.weight`, an initializer can pack the `*.w3x3` branch of
a WS-QARep block. Its packed header must specify `[O,I,3,3]` even if
all sibling branches use dense storage. A sibling `*.w1x1`, `*.w1x3` or `*.w3x1` may be a U8
vector of length zero. Each such entry represents a zero F16 tensor whose
channel counts come from the same block's decoded `*.w3x3` of shape
`[O,I,3,3]`. Both channel counts must be positive. The suffix gives the
spatial dimensions. All three zero branches combined have at most seven
ninths of that kernel's element count. The entries still need distinct
names in the header, and empty strips alone do not count as a packed
weight. An optional `gamma_id` uses ordinary F16 storage.

See the [initializer recipe](../bench/lut/README.md#one-file-for-inference-and-transfer)
for the BatchNorm identity and checks on the folded detector.

## Tensor namespaces
Every tensor name falls into exactly one namespace, decided by its first dotted segment:

| namespace | contents |
|---|---|
| *(model)* | anything not starting with a reserved prefix: parameters and buffers from `Module::named_parameters()` / named buffers, e.g. `backbone.stage2.block0.cv1.conv.weight`, `...bn.running_mean`, `...bn.running_var`. BatchNorm `num_batches_tracked` is not stored |
| `ema.` | `ema.<model name>` for **every** model parameter and floating buffer (complete coverage), plus the scalar `ema.__updates: I64` (never includes `distill_adapter.*`, `aux_head.*` or `lora.*`) |
| `distill_adapter.` | checkpoint-only training projection adapters for CWD neck feature distillation, CrossKD across mismatched head widths/families (`folo2-*` teacher with `folo-*` or `folo2-*` student), and VFM P5/P4/P3 cosine distillation (`distill_adapter.{cwd,cross_box,cross_cls}.{p3,p4,p5}.{weight,bias}`, `distill_adapter.{vfm_p5,vfm_p4,vfm_p3}.{weight,bias}`, `F32`; docs/MODEL.md §8.9); persisted for bit-exact resume, forbidden in `weights` files, and excluded from `ema.` and inference exports |
| `aux_head.` | checkpoint-only training auxiliary backbone supervision head for FOLO v1 and v2 (`aux_head.{box,cls}.{p3,p4,p5}.{conv0.{conv.weight,bn.*},out.{weight,bias}}`, `F32`; docs/MODEL.md §11.6); persisted for bit-exact resume, forbidden in `weights` files, and excluded from `ema.` and inference exports |
| `lora.` | checkpoint-only state of a LoRA run (docs/MODEL.md §8.10), all `F32`. For each adapted layer: the factors `lora.<layer>.lora_a` and `lora.<layer>.lora_b`, the frozen pretrained weight `lora.<layer>.base` and, with EMA, the averaged factors `lora.<layer>.ema_a` and `lora.<layer>.ema_b`. The model namespace and `ema.` hold the merged weights as usual. Forbidden in `weights` files and left out of inference exports |
| `optim.` | `optim.<param name>.<state>` for every trained model, `distill_adapter.`, `aux_head.` and `lora.` parameter (`momentum_buffer` for SGD; `exp_avg`, `exp_avg_sq` for AdamW; `momentum_buffer` and, on the 2-D/4-D weights of the `decay` groups, `muon_buffer` plus optional `normuon_v` when NorMuon is enabled for MuSGD), plus `optim.__step: I64` |
| `sched.` | scheduler scalars, e.g. `sched.__step: I64` |
| `__` (top level) | reserved for future use. Readers ignore unknown `__*` tensors with a warning |

A `weights` file normally contains only the model namespace; an unfused, non-packed `weights` file (such as a mid-epoch `weights/step.folo` snapshot or a rolling `weights/epoch_NNN.folo` snapshot from `keep_last_epochs > 0`) may also include a complete `ema.` tensor set (matching every floating model tensor in shape and dtype, with no `ema.__*` counters). Fused weights files and LUT-packed weights files forbid `ema.`, and every `weights` file forbids `optim.`, `sched.`, `distill_adapter.`, `aux_head.` and `lora.`. A `checkpoint` contains the model namespace (the live training weights), optional `distill_adapter.` / `aux_head.` / `lora.` tensors when training-only distillation adapters, auxiliary backbone supervision or LoRA adapters are active, a complete `ema.` set when EMA is enabled, and `optim.` / `sched.`.

### EMA
The EMA tracks parameters and the floating buffers (such as BatchNorm `running_mean` and `running_var`), as Ultralytics does; non-floating buffers (such as `U32` / `I64` index buffers on custom-task models) stay in the model namespace only.
Coverage of the floating model tensors must be complete: a checkpoint with a partial `ema.` set is invalid. Inference and export use the EMA state when present (carrying any non-floating buffers from the model namespace). Resuming training restores the live model from the model namespace and the EMA from `ema.`
separately.

### LoRA adapter files (`folo.task = "lora"`)
An adapter file has what a LoRA run trained and not the base model: `weights/best.lora.folo` of a training run, or the
output of `folo_nn::lora::save_lora_adapters`. It is a `weights` file with `folo.task = "lora"`, and its
`folo.config` is

```jsonc
{ "family": "lora", "spec": 1,
  "lora": { "rank": 8, "alpha": 16.0, "dropout": 0.0, "target": "backbone_and_neck" },
  "base": "fnv1a64:0123456789abcdef",  // fingerprint of the frozen weights; without it the base cannot be checked
  "model": { "folo.arch": "folo-n", "...": "..." } }  // metadata of the merged model file; optional
```

| tensors | contents |
|---|---|
| `<layer>.lora_a`, `<layer>.lora_b` | the factors of a layer, always both: `[r, in]` and `[out, r]` for a linear layer, `[r, in, k, k]` and `[out, r, 1, 1]` for a convolution |
| any other name | a tensor that was trained in full, such as the detection head. It replaces the base model's |

If the model is a single layer, `<layer>.` is left out of the names.

To apply it, add `alpha / rank · B·A` to `<layer>.weight` of the base model in `F32`, before fusing. The product is
`B` times `A` with each flattened to a matrix. A reader must refuse:

- a file without factors, or with factors of another rank than `lora.rank` (the scale would be wrong),
- tensors that are not floats, or with NaN or infinite values,
- factors that give a weight of the base a NaN or infinite value,
- a tensor for `<layer>.weight` beside the factors of that layer,
- a base with other shapes.

`folo-nn` also refuses a base with another fingerprint, and a file without one, unless it is told not to check. A
detector loader refuses an adapter file, because it is not a detection model.

A build from before the `lora.` namespace cannot resume or open a LoRA run's checkpoints. Export the weights with
`folo export` to use them there.

### Optimizer contract (`folo.optim`)
```jsonc
{ "type": "sgd" | "adamw" | "musgd",
  "groups": [ { "name": "decay", "params": ["backbone.stem.conv.weight", "..."],
                "lr": 0.01, "momentum": 0.937, "nesterov": true, "weight_decay": 0.0005,
                "betas": [0.9, 0.999], "eps": 1e-8 } ],   // the fields that apply to `type`
  "step": 1234,                                            // number of optimizer.step() calls; equals optim.__step
  "musgd": { "muon": 0.5, "sgd": 0.5 },                    // MuSGD step weights; only when not the defaults
  "muon_ortho": "polar4" | "polar5" | "polar3_cs9",        // MuSGD ortho schedule; omitted for legacy "ns5"
  "muon_geo": "geo",                                       // MuSGD Conv-GeoMuon mode; omitted for legacy
  "muon_norm": { "mode": "normuon", "beta2": 0.95, "eps": 1e-10 }, // MuSGD NorMuon mode; omitted when disabled
  "muon_depthwise": ["..."],                               // Muon-group depthwise convs under "geo"; omitted when empty
  "param_steps": { "backbone.stem.conv.weight": 0 } }      // AdamW per-parameter step overrides (< step); omitted when empty
```
With layer-wise decay, `<group>.backbone.<distance>` records the base group and its distance from the
final stage (MODEL.md §8.1). The group's `lr` already includes both backbone multipliers. Resume restores
that value directly. Flat rates retain the original group names and order.

`musgd` holds MuSGD's step weights (docs/MODEL.md §8.2, `train.musgd.muon` / `train.musgd.sgd`): both finite and
`>= 0`, and only on a `"musgd"` contract. It is written only when the weights differ from the defaults 0.2 / 1.0, so a
checkpoint with the default weights is byte-for-byte what it was before the key existed. Resuming adopts the file's
weights when it has them, like the group hyperparameters; without the key the optimizer keeps the weights it was
built with (the trainer builds it from `folo.train`'s `musgd`, so a file that recorded custom weights only there
resumes with them; `MuSgd::new` means 0.2 / 1.0). `muon_ortho` holds MuSGD's orthogonalisation schedule (`"polar4"`, the default for new runs, `"polar5"`, or `"polar3_cs9"`; only on a
`"musgd"` contract) and is omitted for legacy `"ns5"`, so the `folo.optim` contract of `"ns5"` runs stays byte-for-byte
compatible with pre-Polar checkpoints (note that trainer checkpoints' informational `folo.train` adds `musgd.ortho`).
`muon_geo` holds MuSGD's optional geometric conditioning mode (`"geo"` for Conv-GeoMuon, docs/MODEL.md §8.2; only on a
`"musgd"` contract, omitted for legacy so existing checkpoints stay byte-for-byte identical and absent `muon_geo`
resumes in legacy mode). `muon_norm` holds MuSGD's optional neuron-wise second-moment normalisation mode
(`{ "mode": "normuon", "beta2": 0.95, "eps": 1e-10 }`; only on a `"musgd"` contract, omitted when disabled so existing
checkpoints stay byte-for-byte identical; when enabled, eligible Muon parameters store `optim.<model name>.normuon_v`
of shape `[dims[0]]` `F32`, and stray `normuon_v` tensors are rejected when disabled or on ineligible parameters). Group
contracts may also set `"cautious": true` on `"adamw"`, `"sgd"`, or `"musgd"` checkpoints (omitted when `false`). `muon_depthwise` lists the Muon-group parameter names routed to the zero-GEMM per-channel
Polar LMO under `"muon_geo": "geo"` (omitted when empty or in legacy mode; rejected on non-`"musgd"` or non-`"geo"`
contracts, on duplicates, on names outside Muon groups, or on shapes other than `[C > 1, 1, kH, kW]`), and resuming restores each group's depthwise mask from it.
`param_steps` holds per-parameter completed update counts on `"adamw"` contracts for parameters whose count differs from
`step` (for example backbone parameters kept frozen during `freeze_backbone_epochs`); it is omitted when every parameter
matches `step` so existing checkpoints stay byte-for-byte identical, and rejected on non-`"adamw"` contracts, unknown
parameter names, or values exceeding `step`. Older AdamW checkpoints without `param_steps` restore every parameter's
counter to `step`, except that the trainer restores `backbone.*` counters to `0` when resuming at or before
`freeze_backbone_epochs` (older checkpoints already past the freeze boundary keep the global-step fallback).
When `muon_ortho` is absent, resuming restores legacy `"ns5"` (5-step Newton–Schulz: equal to pre-Polar `"ns5"` within
`f32` rounding on the CPU, which no longer pads matrices with zero rows, and deterministic save/resume within the same
binary; GPU `"ns5"` runs through the current 4-aligned
symmetric `muon_gemm` kernel rather than preserving pre-Polar GPU tile reduction order or binding-limit boundaries),
while a reader that predates any of these keys rejects a file that has it (unknown field) rather than continuing with different
settings.
Every model parameter appears in exactly one group. `lr` is the group's base LR, before the scheduler multiplier.
Loaders must reject a checkpoint whose optimizer type or parameter set does not match the model being resumed.
State tensors must be complete: every parameter in a group has each state tensor its optimizer type uses
(`momentum_buffer` for SGD with momentum > 0; `exp_avg` and `exp_avg_sq` for AdamW; for MuSGD `momentum_buffer` on every parameter and `muon_buffer` on every rank-2/4 parameter of a `decay` / `decay.*` group, docs/MODEL.md §8.2; its groups carry `momentum` and `nesterov` like SGD's), with the parameter's shape and dtype
`F32`. Missing or mismatched state is an error on resume. The only exception is a checkpoint with `step == 0`, which may
omit state tensors (they are initialised to zero).

### Scheduler contract (`folo.sched`)
```jsonc
{ "type": "linear" | "cosine" | "wsd" | "cosine_restarts" | "polynomial" | "one_cycle",
  "unit": "iteration",                // the schedule advances once per optimizer.step()
  "epochs": 100, "steps_per_epoch": 250, // total length = epochs × steps_per_epoch iterations
  "lrf": 0.01,                        // final LR = base lr × lrf (in 0..=1 for one_cycle)
  "warmup_iters": 750,                // linear warmup length in iterations (0 = none; must be 0 for one_cycle)
  "warmup_bias_lr": 0.1,              // bias-group LR at iteration 0, ramping to its scheduled value
  "warmup_momentum": 0.8,             // momentum (SGD) / beta1 (AdamW) at iteration 0 (or min momentum for one_cycle)
  "step": 1234,                       // completed iterations; equals sched.__step; may exceed the total length
  // Optional type-specific fields (omitted when None; rejected on mismatched `type`):
  "decay_fraction": 0.2,              // `wsd`: decay-phase fraction in (0, 1]
  "wsd_tail": "linear" | "cosine" | "sqrt", // `wsd`: tail decay shape
  "restart_period": 8000,             // `cosine_restarts`: first post-warmup cycle length T_0 >= 1
  "restart_mult": 1,                  // `cosine_restarts`: cycle-length multiplier T_mult >= 1
  "poly_power": 1.0,                  // `polynomial`: decay exponent p > 0
  "one_cycle_pct_start": 0.3,         // `one_cycle`: rising-phase fraction in (0, 1)
  "one_cycle_div_factor": 25.0 }      // `one_cycle`: initial LR divisor >= 1
```
The exact formulas for all six decay shapes and warmup/momentum interpolation are defined in docs/MODEL.md §8.4.
Given this object and the optimizer groups, the LR and momentum of every group at any iteration are fully determined.

New detector runs with both `repeat_factor_t > 0` and `loss.pseudo_ignore_below > 0` store
`rfs_positive_epoch_len` in `folo.train`. This is the sample count after [repeat-factor sampling](DATA.md)
excludes ignore regions from its class counts, before sharding or batching. Resume uses the same rule and
checks this count even when a change would leave `steps_per_epoch` unchanged. Checkpoints without the key
keep counting all boxes on resume and subsequent saves. Use a binary that supports the key to resume new runs.

### Checksum of a checkpoint
The checkpoints of detector, World and omni runs store two checksums in `folo.train`, as JSON numbers. Both are the
CRC-32 of zip and PNG, which Python has as `zlib.crc32`:
- `data_crc32` covers the file's data section, every byte after the header.
- `ema_crc32` covers the bytes of all `ema.*` tensors, `ema.__updates` included, joined in the order of their offsets.
  A checkpoint without averaged weights does not have it.

Neither covers the header, with the epoch, the schedule and the random state in it. Both are optional, and a missing
one is no error: older versions of FOLO do not write them. Zeros or parts of another file leave the header and the
layout valid, so the acceptance rules above do not find them.
- **Resume** compares `data_crc32` before the run starts, and refuses the file if it differs. If `ema_crc32` of a
  detector still matches then, the message says how a new run starts from the averaged weights.
- **A command that writes the weights of a detector to a new file** compares before it starts, and refuses the file if
  the value differs. The new file would have the damage too, and nothing would show it there. `export`, `quantize`,
  `weights condense` and `weights soup` read only the averaged weights, so they follow the next rule. `weights tables`
  and `weights soup --no-ema` compare `data_crc32`.
- **A new run** compares the files that it starts from before its first step. A detector run does that before it caches
  images and builds its model, and a resumed one compares its teacher at the same point. `--weights` reads the trained
  weights, so `data_crc32` counts. With `transfer_load_ema`, as a teacher, and as the start of an omni model, a file is
  read for its averaged weights, so the next rule counts. If only the trained weights are damaged, the message says how
  to start from the averaged ones.
- **A reader that uses only the averaged weights** compares `ema_crc32`, if every tensor that it reads is in `ema.*`. A
  tensor that is not `F32` or `F16`, such as one of integers, can be missing there ([EMA](#ema)) and comes from the model
  namespace then. In every other case `data_crc32` is the one to compare.
- **Inference** compares neither.
- **A tool that changes tensor bytes or their order** must write new values or remove both keys. Otherwise an old value
  makes a good file look damaged, and a run does not start from it. A tool that changes only the metadata keeps them.

`step.folo` and the snapshots of single epochs are weights files. They have no checksum, so damage in them stays unseen.

This gives a checkpoint that you changed on purpose new values. Do not use it on a file that was damaged, because the
damage stays in it:

```python
import json, struct, zlib

with open("changed.folo", "rb") as file:
    raw = file.read()
size = struct.unpack("<Q", raw[:8])[0]
header, data = json.loads(raw[8 : 8 + size]), raw[8 + size :]
averaged = sorted(tensor["data_offsets"] for name, tensor in header.items() if name.startswith("ema."))

train = json.loads(header["__metadata__"]["folo.train"])
train["data_crc32"] = zlib.crc32(data)
train.pop("ema_crc32", None)
if averaged:
    train["ema_crc32"] = zlib.crc32(b"".join(data[start:end] for start, end in averaged))
header["__metadata__"]["folo.train"] = json.dumps(train)

text = json.dumps(header).encode()
text += b" " * (-len(text) % 8)
with open("new.folo", "wb") as file:
    file.write(struct.pack("<Q", len(text)) + text + data)
```

## Loading rules
1. Parse and validate the header (acceptance rules above). Partition tensors by namespace.
2. Choose the source: for inference or export, the EMA weights if present (every `ema.<model name>` tensor with the
   prefix stripped, plus any non-floating model buffers from the model namespace not present under `ema.`; the counter
   `ema.__updates` and any other `ema.__*` scalar are EMA state, never model tensors), otherwise the model namespace.
   For resume, the model namespace, with `ema.` / `optim.` / `sched.` routed to their owners.
3. **Strict** (the default) compares only the chosen source against the model's parameters and buffers. Missing names,
   unexpected names and shape mismatches are errors that list every offending name. When loading a detection file into
   an existing model that has its own class list, strict loading also requires `folo.classes` to be identical (same
   names, same order). `FoloModel::load` and `FoloV2Model::load` also require matching `dfl_margin` before copying
   any tensors. Use partial loading to transfer across class lists or margins. Passing a target class list when
   loading a non-detection file (`folo.task != "detect"`) is an error.
4. **Partial** (`strict: false`, used for transfer learning) loads a tensor only when the name matches, the shape is
   identical, and the dtype converts. Everything else is skipped and reported. For detection files, if `folo.classes`
   differs from the target model's classes (in count **or** order), the classification output layers of the head (named
   in docs/MODEL.md) are always skipped, even when the shapes happen to match, so weights for the wrong class order are
   never loaded silently.
5. Dtype conversion on load: `F16 → F32` is allowed (the model computes in F32), and identical dtypes load as they
   are. `F32 → F16` happens only in export. Half-precision inference (`folo predict --half`, folo-vision's
   `FoloModel::from_file_for_inference`) converts the model, not the file: a fused `F16` file loads into an `F16`
   model on the CPU with no `F32` copy. For GPU inference, each tensor is uploaded once after strict loading
   succeeds, including when the file uses LUT1 packing. Other files load and fuse in `F32` before conversion.
   On little-endian hosts the loader copies dense floating-point data directly into contiguous CPU tensors
   of the same dtype. It can also widen aligned `F16` data directly into `F32` destinations. Unaligned half
   data remains valid and uses the ordinary decoder when widening.
6. Files with `folo.fused = "true"` contain a different tensor set (no BatchNorm). They can be loaded for inference
   only; loading them for training is an error that says so.

## Export (`folo export`)
Take the EMA state (or the model namespace), fuse Conv+BN in **F32**, then optionally convert every floating tensor to
`F16`. Write a `weights` file with `folo.fused = "true"` and `folo.dtype` set accordingly. No `ema.`, `distill_adapter.`,
`aux_head.`, `optim.` or `sched.` tensors. Unfused export writes the same source weights (EMA or model namespace) without fusing (`folo.fused`
preserved from the source metadata, i.e. unset for unfused files): `folo export --format weights` always writes `F32`,
while the Rust `export_tensors_any` / `FoloFile::export` APIs with `fuse = false` support both `F32` and `F16` (for
models without BatchNorm; passing `fuse = true` on an unfused custom-task model requires at least one
`<prefix>.conv.weight` + `<prefix>.bn.{weight,bias,running_mean,running_var}` Conv+BN pair and honours optional
positive `f32`-finite `folo.config.bn_eps`, defaulting to `1e-3`). Every
weights export drops the checkpoint-only metadata keys listed above (`folo.train`, `folo.optim`, `folo.sched`,
`folo.ema`, `folo.rng`, `folo.epoch`, `folo.step`, `folo.best`, `folo.amp`), preserves `folo.metrics`, `folo.created` and unknown
`folo.*` keys, and stamps `folo.version` with the exporter's version.

## Implementation notes
Readers memory-map the file where possible. Writers compute all offsets up front from the shapes and dtypes, write
the header, then stream the tensors in layout order. How the bytes are produced (device transfers in batches, several
threads) never changes the file: a GPU run and a CPU run with the same values write the same bytes.
