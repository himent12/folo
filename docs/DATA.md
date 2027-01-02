# folo-data: datasets, augmentation, loading

`crates/folo-data` turns images and labels on disk into training batches. It does not depend on folo-core: it
produces plain buffers that the trainer wraps in tensors.

## Formats

`folo_data::open(path)` detects the format; `open_with(path, &OpenOptions { format, verify_images })` forces one.

| `path` | Detected as |
|---|---|
| `*.yaml` / `*.yml` file | YOLO `data.yaml` |
| `*.json` file | COCO instances JSON (one split, guessed from the name) |
| `*.xml` file | Pascal VOC `<annotation>` XML (one split, guessed from the parent folder) |
| directory with `data.yaml` / `dataset.yaml` (or any YAML with a `train` key; `.yaml` / `.yml` in any case) | YOLO (a YAML without split keys, e.g. only `names`, reads the `images/` + `labels/` layout next to it) |
| directory with `annotations/instances_*.json`, COCO JSON at the root, or `train|val|valid|test/*.json` (Roboflow) | COCO |
| directory with `Annotations/*.xml`, `train|val|valid|test/*.xml`, or colocated `<annotation>` XML files | Pascal VOC (`Format::Voc`) |
| directory with `images/` + `labels/` (or `train/images`, `valid/images`, ...) and no YAML | YOLO, names from `classes.txt` or `class0..` |

When exporting YOLO or COCO pseudo-label datasets, use
[`--forbidden-content-dir`](../bench/distill/README.md#checking-holdout-images-by-content)
with `--forbidden-content-mode rgb` (recommended for re-encoded or metadata-altered copies) to check
for renamed holdout images by exact bytes or decoded JPEG-oriented RGB pixels before training. For
Objects365 teacher generation (`super_teacher_tta.py`) and merge (`map_obj365_coco.py`), pass
`--dedup rgb` with `--val-root` and `--dev-root` to both stages to match exact decoded RGB pixels
across both raw and JPEG EXIF-oriented views
([Objects365 holdout checks](../bench/distill/README.md#objects365-human-labels-and-coco-teachers)).

### YOLO
- `data.yaml` keys: `path` (dataset root, relative to the YAML; default the YAML's folder), `train`, `val` (or
  `valid`), `test`: each a folder (searched recursively), a `.txt` image list, an image, or a list of those.
  Roboflow-style `../train/images` paths are resolved against the root too. `names` is a list or an `{id: name}` map;
  `nc` must agree with it when both are given.
- Image list lines: absolute, `./x` (relative to the list file), or relative to the root.
- Text files (`data.yaml`, image lists, `classes.txt`, label files) may start with a UTF-8 byte order mark, which
  is ignored, and may use CRLF line ends.
- Label path: the last `images` folder becomes `labels`, the extension `.txt` (`ds/images/train/a.jpg` →
  `ds/labels/train/a.txt`). With no `images` folder the label sits next to its image. An `images` folder at or above
  the dataset root counts only if the root's mirror exists (`x/labels/birds` for a root `x/images/birds`, `x/labels`
  for `x/images`); without it the labels sit next to the images, and another dataset's folder in `x/labels` changes
  nothing. With the mirror, a `.txt` beside an image is not its label. The `images` folder is looked for in the
  image's path as the dataset spells it: a dataset opened as a bare `data.yaml` from inside `x/images/birds` with
  relative split paths has none in its image paths and reads the labels next to the images, mirror or not (open
  it by a path that names the `images` folder to use the mirror). A missing label file means a background image.
- Label lines (`dataset/labels.rs`, parsed directly from byte/str slices without intermediate per-line allocations):
  `class cx cy w h` or a segment polygon `class x1 y1 x2 y2 ...` (normalised; the polygon's bounding box is used).
  Coordinates may exceed `[0, 1]` by up to 0.01 (clipped with a warning; within `1e-5` of the boundary, the clipping
  warning is suppressed for both polygons — whose bounding boxes are still clamped to `[0, 1]` — and non-degenerate
  5-token boxes, which also keep their original `cx cy w h`); exact duplicates are removed; zero-size boxes are
  dropped.
- A label file is **broken** (and its image skipped) if a value is not a finite number, a line has the wrong number of
  values, a class id is negative, fractional or `>= nc`, a size is negative, or coordinates are clearly not
  normalised.
- Optional **per-box soft pseudo-label scores** (`dataset/soft_scores.rs`): when `<dataset_root>/soft_scores.jsonl`
  exists (written by `bench/distill/make_pseudo_dataset.py --soft-scores`), each non-empty line is a JSON object
  `{"file": "...", "is_pseudo": bool, "scores": [f32, ...]}` matched against each image's lexically normalized
  root-relative path, `images/`-stripped relative path, or unambiguous basename. Duplicate keys, alias-key collisions
  matching the same image (e.g. both `images/train/a.png` and `train/a.png` or `a.png`), and basename keys matching a
  filename that appears more than once across any scanned split or subdirectory all fail closed with
  `DataError::Format`.
  Every score must be finite and in `(0.0, 1.0]`, and `scores.len()` must match the raw non-empty label line count of
  that image (aligned through any dropped zero-size or duplicate lines; mismatches fail closed with
  `DataError::Format`). Images absent from the sidecar (for example `val` splits or unlisted real images) stay
  unweighted (`None`), and datasets without `soft_scores.jsonl` pay zero overhead.

### COCO
- A file's split is the first of `train`, `val`, `test` found anywhere in its name, then in its folder's name
  (`instances_val2017.json`, `valsubset.json`, `valid/_annotations.coco.json`); with neither it is `train`. A short
  list of ordinary words that contain `val` or `test` (`valves`, `festival`, `latest`, `contest`, `protest`, ...) does
  not count when it is a whole run of letters; an unlisted word (`rival` is listed, `strain` is not) still matches.
- `images[].file_name` is resolved against the first folder that has the files: the JSON's folder, `images/<tag>`,
  `<tag>` (where `instances_train2017.json` has tag `train2017`), `images/<split>`, `<split>`, `images/`, the root.
- `bbox` is pixel `[x, y, w, h]`; boxes are clipped to the image and normalised. Crowd annotations (`iscrowd` of `1`, `1.0` or
  `true`) are skipped.
- Category ids (from all JSON files) are sorted and remapped to `0..n`; names come from `categories`. An integral
  float is its integer (`"category_id": 1.0` names `"id": 1`).
- An image with an annotation that has a bad `bbox` or an unknown category is skipped as a broken label.
- Image ids are numbers or strings; an integral float is its integer (`"image_id": 1.0` names `"id": 1`). Two
  `images` entries with one id: the first is kept with every annotation of the id, the second is left out and
  reported (`other`).
- COCO files are parsed in a single streaming pass (`dataset/coco/`: `mod.rs`, `parse.rs`) without
  building `serde_json::Value` trees for `images` or `annotations` and without double-scanning huge `segmentation`
  arrays — reading only `image_id`, `category_id`, `bbox`, `iscrowd`, and optional `score`, validating UTF-8 up front
  across the entire file, and isolating an overflowing numeric field in a single row via per-entry fallback so the rest
  of the split is retained. When any annotation carries `"score"` (e.g. from `make_pseudo_dataset.py --soft-scores`),
  every present score must be finite in `(0.0, 1.0]` (invalid scores fail with `DataError::Format`); omitted scores in
  a mixed real + pseudo split default to `1.0`, while splits with no `"score"` fields carry `None` with zero overhead.
  The official COCO folder (`annotations/`, `train2017/`, `val2017/`) opens directly; see examples/coco.
- `read_coco_ground_truth(json)` reads one instances file strictly, with what the loader drops (crowd regions, the
  `area` field and boxes in f64, image and category ids); `open_coco_ground_truth(path, split)` does that for a
  split's file and resolves every image's path exactly as the loader does, so dataset entries match COCO images by
  path. `coco_annotation_files(path)` lists a COCO dataset's annotation files per split. Entries and the top level
  are read as structs only when they are JSON objects (a positional array would otherwise fill one). `folo val --coco` uses them for pycocotools-exact evaluation (docs/METRICS.md).

### Pascal VOC
- Auto-detected (`Format::Voc`) from classic VOC directories (`Annotations/*.xml`, `JPEGImages/` or `images/`,
  optional `ImageSets/Main/{train,val,trainval,test}.txt`), split subdirectories (`train/`, `val|valid/`, `test/`
  holding `.xml` annotations), flat colocated folders, or a single `.xml` file.
- When `ImageSets/Main/` has `train.txt` or `val.txt`, those explicit split files are used (`trainval.txt` is used as
  `train` only when neither `train.txt` nor `val.txt` exists, avoiding duplicating train + val).
- XML is parsed by a strict, zero-dependency parser (`dataset/voc/xml.rs`) supporting UTF-8 BOM, comments, CDATA,
  self-closing tags, and standard + numeric XML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&#NNN;`,
  `&#xHHH;`) with line-numbered diagnostics on malformed markup.
- `<size>` (`<width>`, `<height>`) is validated against the actual image dimensions when `verify_images` is on (and
  probed from the image when absent or zero). `<object>` requires `<name>` and `<bndbox>` (`xmin`, `ymin`, `xmax`,
  `ymax`). By default (`VocCoordMode::OneBased`, the VOC2007/VOC2012 devkit convention), 1-based inclusive pixel
  coordinates `[1..=width]` map to 0-based edges `[(xmin - 1).max(0), (ymin - 1).max(0), xmax, ymax]` so a
  full-image box `(1, 1, width, height)` covers the whole image and a 1-pixel box `(x, y, x, y)` is preserved;
  `open_voc_with` also supports `VocCoordMode::ZeroBased` for zero-based exporters. Boxes are clipped to the image and
  zero-area boxes are dropped with a warning. `<difficult>` is parsed cleanly and kept by default in `open` /
  `open_with`; `open_voc_with(path, &VocOptions { include_difficult: false, .. })` excludes difficult objects.
- Class names follow `classes.txt` when present at the root, with any additional `<name>` values appended in sorted
  order across all splits (so `open_splits` produces the same class ids as `open`).

`open_splits(path, &opts, &[Split::Val])` opens some splits only: those come out exactly as `open_with` builds
them (same classes, entries and order) and the others empty, without reading or probing their images and labels.
COCO files of the other splits are still read for their categories (every file counts for the class ids); a YOLO
dataset without class names (counted from all labels then) is opened whole. `folo val` uses it, so COCO val2017
opens without checking train2017's 118 287 images (the probe of a file not opened before costs about 6 ms on the reference
machine (an i7-14700KF), 0.35 ms each at 28 threads: 40-50 s for train2017).

`open_recorded(path, &opts, &splits)` is `open_splits` for a run that has to show what it was trained on
([FORMAT.md](FORMAT.md#start-record-of-a-run)). It reads every file completely and keeps the SHA-256 of the bytes that
were parsed or decoded, in a `FileLog` (`Dataset::file_log`): the images, the labels, and files such as `data.yaml`. It
also lists the pictures that were left out, with the reason. From then on a picture has to have the same content each
time it is read, in `get` and in the loader. Otherwise that read fails with `DataError::Changed`, and the loader does not
put another picture in its place. The scan cache is not used, because it compares lengths and times only.

### Segmentation and pose labels

Two readers beside `open` keep more than the box of each object, for the models of
[VISION.md](VISION.md#instance-segmentation-and-pose). Both read the YOLO layout above.

| | `dataset::seg::open_seg` | `dataset::pose::open_pose` |
|---|---|---|
| label line | `class x1 y1 x2 y2 x3 y3 ...`, at least three vertices | `class cx cy w h` and `x y v` (or `x y`) per keypoint |
| `data.yaml` | nothing extra | `kpt_shape: [K, 3]` (or `[K, 2]`), and `flip_idx` for mirroring |
| label type | `SegLabel { class, polygon }` | `PoseLabel { bbox, keypoints }` |
| box | the smallest around the polygon | from the line |

- Values are normalised to the image. Up to 0.01 outside `0..=1` they are clipped with a warning, further out the file
  is broken, as for boxes. Objects without area and exact duplicates are dropped with a warning. An outline has no area
  when it runs along a line or back along itself. A box line in a segmentation file is an error, because it has no
  outline.
- Visibility `v` is 0 (not labelled, its position means nothing), 1 (hidden) or 2 (visible). With `[K, 2]`, a keypoint
  at exactly `0 0` is not labelled.
- `flip_idx[k]` is the keypoint that takes the place of `k` in a mirror image (`COCO_FLIP_IDX` for the 17 COCO person
  keypoints). Applied twice it must give the original order. Datasets without it are never mirrored.
- `rasterize_polygon(points, width, height)` fills a polygon by the even-odd rule. A pixel belongs to it when its centre
  is inside, so two polygons with a common edge share no pixel and leave no gap. `BitMask` holds one bit per pixel and
  counts intersections 64 pixels at a time. `SegLabel::mask` falls back to `trace_polygon`, the pixels that the outline
  passes through, for objects too small or too thin to contain a pixel centre.
- `dataset::task::epoch_batches` decodes, mirrors, letterboxes and stacks images for the trainer. The order and the
  mirroring depend only on the seed and the epoch. Mosaic, affine and colour augmentation are not available for these
  labels.

### YOLO-OBB (rotated boxes)

`dataset::obb::open_obb(path)` opens a dataset with rotated boxes, such as Ultralytics' export of DOTA. The folders
and `data.yaml` are those of [YOLO](#yolo). `open` does not detect it: a YOLO-OBB label is also a valid segment
polygon, which `open` turns into an upright box.

- A label line is `class x1 y1 x2 y2 x3 y3 x4 y4`: the four corners in order around the box, `x` divided by the image
  width and `y` by its height. A detection line, `class cx cy w h`, reads as an unrotated box.
- A corner up to 1% outside the image is clipped, and a warning is recorded. Duplicate lines are dropped. A line with
  another number of values, a value that is not finite, a class id out of range, or a corner further outside makes the
  file broken, and its image is skipped.
- `ObbLabel` keeps the normalised corners, because a rectangle in the image is a parallelogram in normalised
  coordinates unless the image is square. `ObbLabel::to_box` gives the pixel `ObbBox { cx, cy, w, h, angle }`.
- `angle` is in radians and turns the `w` side from the x axis towards the y axis, so clockwise on the screen.
  Every rectangle has four such descriptions. `ObbBox::canonical` picks the one with the angle in `[0, π/2)`, as
  Ultralytics' `regularize_rboxes` does, and `ObbBox::long_edge` the one with `w >= h`.
- Corners that do not form an exact rectangle become the smallest rotated rectangle around them, as with OpenCV's
  `minAreaRect`.

`ObbLoader` gives batches with one list of `ObbTarget { class, bbox }` per image, in pixels of the batch. It uses
`AugmentConfig` for mosaic, affine, flips and HSV; `aerial_augment()` is a preset with any rotation and both flips, for
overhead images. An augmentation that does not support rotated boxes yet (`mixup`, `cutmix`, `copy_paste`,
`perspective`, blur, grayscale, erasing and channel swap) is an error when it is on. A box stays when enough of its area
shows pixels of the image, and not the padding around it (measured on the exact rotated shape). It is not cut at the
border, because the visible part of a rotated box is not a rotated box. `ObbLoaderConfig::val` only letterboxes, and
`unletterbox` maps a box back.

`write_synthetic_obb` writes a dataset of rotated bars, ellipses, arrows and wedges, and `SyntheticObb` renders the same
images on demand.

### Image folders (classification)

`dataset::classify::open_image_folder(path)` reads `train/<class>/*`, `val/<class>/*` and `test/<class>/*`. Images may
be in subfolders of a class.

- The class table is the list of folder names in `train/`, sorted by their bytes, so class ids do not depend on the
  file system. The validation folder may be called `val`, `valid` or `validation`. Without one, `test` is used.
- A class folder in another split that `train/` does not have is an error, because its images would have no class id.
- Images that cannot be read are left out and recorded in the `LoadReport`.

`ClassifyLoader` trains on random crops with flips, HSV changes and random erasing (`ClassifyAugment`), and validates on
`center_crop`: the central square, resized. `write_synthetic_image_folder` and `SyntheticClassify` make shapes with one
class per image.

Both loaders build a batch from the seed, the epoch and the batch number alone, so the number of threads does not change
it.

### Semantic segmentation masks

`dataset::semseg::open_semseg` and `folo val` with a semantic segmentation model ([CLI.md](CLI.md#semantic-segmentation))
read one class mask per image, for the models of [VISION.md](VISION.md#semantic-segmentation):

```text
data.yaml                  or classes.txt with one name per line
images/{train,val}/a.jpg
masks/{train,val}/a.png    the same path and name, always a PNG
```

- A mask is a PNG with one channel, as large as its image. Its values are class IDs, and 255 stands for pixels without a
  class. Palette and gray PNGs of 1, 2, 4 and 8 bits work, and their stored values are the classes, whatever the colors.
  Masks with color channels, an alpha channel or 16 bits are refused, because their values are not class IDs.
- `data.yaml` has the keys of a YOLO dataset (`path`, `train`, `val`, `test`, `names`) and three optional ones:
  - `masks_dir`: the folder in the place of `images`, by default `masks`;
  - `label_mapping`: from the values in the files to class IDs or to `ignore_label`, as in Ultralytics'
    `cityscapes8.yaml`. Values without an entry stay as they are;
  - `ignore_index`: the value of pixels without a class, by default 255. It cannot be one of the classes.
- A `data.yaml` with images only under `test` is refused, also for `folo val --split test`. Give that folder as `val`
  instead, and leave out `--split`.
- An image without a mask, or with one that is broken or of another size, is left out and listed in
  `LoadedSemSeg::report`. `open_semseg_splits` opens only some splits. The values are checked when a mask is read: one
  that is neither a class nor the ignore index is an error with the file's name.
- `ClassMask` holds one byte per pixel. Mirroring and letterboxing move the values and never mix them: every pixel of a
  resized mask has the class of the nearest original pixel. The padding gets the ignore index.
- `epoch_batches` and `collate` give the trainer images and masks of the input size. Order, mirroring and unreadable
  images work as for the labels above.

### Depth maps

`dataset::depth::open_depth(folder, &units)`, `folo train --task depth` and `folo val` with a depth model
([CLI.md](CLI.md#depth)) read images that have a depth map each, for the models of
[VISION.md](VISION.md#monocular-depth):

```text
dataset/
  images/train/0001.jpg    images/val/...      any image format of the other readers, also in subfolders
  depths/train/0001.png    depths/val/...      the same path and name, always .png
```

- A depth map is a grayscale PNG. With 16 bits per pixel, a value is `depth_scale` steps per metre: 1000 by default
  (millimetres, as in NYU and ScanNet), 256 for KITTI, 5000 for TUM RGB-D. With 8 bits, 255 stands for `normalized_max`,
  1 by default, and `DepthEntry::normalized` is true. Colour PNGs and those with fewer than 8 bits are an error.
- 0 means that nothing was measured. `DepthMap::is_valid` is false for everything that is not finite and above 0, and the
  loss and the metrics skip such pixels.
- A map can have another resolution than its image, but must have the same aspect ratio up to one pixel. JPEG rotation
  (EXIF) applies to the image only, so rotate such images before use.
- `open_depth` reads the header of every file, and `open_depth_splits` those of some splits. Images without a usable map are
  left out and listed in the report.
- `epoch_batches` mirrors and letterboxes both, and gives one depth per `stride` (4) input pixels. A cell takes the depth
  at its centre, or else the measured one closest to it, so sparse LiDAR maps keep their points. Depths are never
  averaged: the mean of a person and the wall behind is a distance where nothing is. Padding is 0.
- `encode_depth` writes 16-bit maps.

### Scan cache
On a cache miss, `verify_images` checks each image even when COCO declares its dimensions. For common JPEGs,
`probe_size` reads one buffered block (currently 8 KiB), walks the marker lengths for EXIF and passes the header
through the first Start of Scan segment to the `image` decoder for validation and dimensions. If the header
doesn't fit, the marker sequence is unfamiliar or the decoder rejects the prefix, the probe retries with the
file reader. This can read the entire JPEG and finds EXIF even after large metadata segments.

Opening a large dataset costs a header probe per image (COCO train2017: 30-80 s on the reference machine when the files
were not opened since boot) and, for COCO, a parse of the JSON (5-8 s for train2017's 448 MB). With
`folo_data::set_scan_cache_dir(Some(dir))` (`folo` sets `<FOLO_HOME>/cache/scan`, docs/CLI.md Caches; off by default)
an open keeps what it learnt in `dir` and the next one reuses it (`dataset/cache/`):

- **Per folder** (`dir-<hash>.bin`, keyed by the folder's canonical path, links resolved; a folder that cannot be
  canonicalised or whose path is not UTF-8 is not cached): every image's probe result (its size, or
  the codec's message when it cannot be decoded) and every YOLO label's sidecar-independent raw parse (boxes,
  warnings, raw non-empty line count, and dropped line indices, or why it is broken, with the class count it was
  checked against), each with the file's length and modification time. One
  directory read gives those for every file of the folder (free on Windows, where a `stat` opens the file), and a
  file is reused only while both match. When `soft_scores.jsonl` is present, per-image sidecar alignment runs in
  memory after the cache lookup so editing or deleting `soft_scores.jsonl` takes effect immediately without
  re-reading `.txt` files or poisoning sibling images that share a label stem. IO errors are never cached, and files
  modified in the last 2 s are not cached (a same-tick rewrite could keep both).
- **Per COCO annotation set** (`coco-<hash>.bin`, keyed by the JSON paths as given and canonical, and the wanted
  splits): everything derived from the JSON files alone (classes, issues, each image's boxes and optional soft
  weights), reused only while
  every JSON file keeps its length and modification time. The image folder is still chosen and the images still
  checked against the disk (through the per-folder entries) at every open.

An open comes out exactly as without the cache (the same entries in the same order and the same issues and
messages) as long as every change to a file changes its length or modification time: a file rewritten under an
unchanged stamp is answered from the cache (tested, as are corrupt, truncated and stale cache files). The folder
listing is a snapshot taken when the open starts, so a file changed or deleted while the open runs may be seen as
it was then (without the cache an open is racy the same way; the dataset is the one at the open). A file listed but
gone when its header is probed is reported as missing, as without the cache. Every cache file is checked as a
whole (its length, at most 1 GiB and matching its header, then magic, format version, its key and an FNV-1a
checksum of its contents) and ignored when anything is off; writes are atomic (a temporary file
`.<name>.<pid>-<n>.tmp` + rename), and cache files (`dir-<16 hex>.bin`, `coco-<16 hex>.bin` and those temporary
files, never any other file of the folder) not written for 60 days are deleted when the next one is written, and so
are the least recently written ones while the folder's cache files take more than 2 GiB together (`MAX_TOTAL`; a
single file over 1 GiB is never written). Only folders holding at least `SCAN_CACHE_MIN_FILES` (256) files of a dataset
are listed and cached, and COCO sets with at least that many images. With a read guard installed nothing is listed
or cached. COCO train + val on the reference machine: 51 s cold, 0.3 s warm (docs/notes/hill/r2-trainer.md).

`LoadedDataset::sources` lists every file and folder a dataset was read from (description files, split folders and
image lists, folders of every candidate image and label, split paths that do not exist yet), so callers such as
the server can detect changes.

### Robustness
Nothing in a dataset panics the loader. While opening, every image header is read in parallel (`verify_images`,
default on): missing and undecodable images are skipped and recorded in `LoadedDataset::report` with an `IssueKind`
(`corrupt_image`, `missing_image`, `broken_label`, `label_warning`, `other`). `folo val` of a detector, a depth model
or a semantic segmentation model, `folo train --task depth`, and the training of detectors on this computer or on your
own server warn about the images that are left out (`LoadReport::left_out_warning`), and `folo dataset check` lists
them. JPEG EXIF orientation is applied on decode (and when probing sizes), so boxes refer to the upright image. If an
image still fails to decode during training, the loader records it (`DataLoader::failures`) and uses the next readable
sample in its place (`ImageMeta::index` names the image actually used).

### Read guard
`folo_data::guard::install(allow)` sets a process-wide check on every file and folder the dataset reader opens
(manifests, image lists, split folders, COCO JSON, images, labels, `check` included). A refused path fails like an
unreadable file, with a message containing `folo_data::guard::DENIED`; a refused folder is reported once and not
descended. `guard::installed()` tells callers to re-read instead of trusting caches (the server's `RealStore`
rebuilds its dataset indexes then). Nothing installs one by default; `folo mcp
--confine` does, to keep dataset reads inside `--data-dir` (docs/MCP.md).

### Statistics
`LoadedDataset::stats()` / `Dataset::stats()` return the `stats` object of `docs/API.md`: `boxes`, `empty_images`,
`broken_labels`, `class_counts`, `box_size_hist` (size = `sqrt(w * h)` of the normalised box, edges
`[0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]`) and `boxes_per_image_hist` (edges `[0, 1, 2, 4, 8, 16, 32]`). Bins are
`[lo, hi)`; values past the last edge count in the last bin.

## Validation, auditing, splitting and conversion
- `check::check(path, &CheckOptions { format, decode })` reads every label line (or COCO/VOC annotation) and every
  image (fully decoded unless `decode: false`) and returns a `CheckReport` with one `CheckIssue { kind, file, line,
  message, fix }` per problem: `broken_label`, `class_overflow`, `out_of_range_box`, `corrupt_image`, `missing_image`
  (errors: the loader skips the image), `clipped_box`, `zero_size_box`, `duplicate_label`, `duplicate_image` (exact
  byte duplicates via 128-bit content hash over each file's bytes; cross-split duplicates are flagged explicitly as
  `split leakage` between splits), `other` (warnings) and `empty_image` (info). A YOLO label file no image reads is a `missing_image`
  too when its folder is a label folder inside the dataset root that the loader pairs with a separate folder still
  holding at least one image the dataset reads (`labels/train` with `images/train`), and no file of its stem (any
  extension or case) is in those image folders; links to one folder count as one, `classes.txt` is not a label. Other
  folders are not visited, so a label folder whose last image is gone, or a label whose image is a dangling link, is
  not reported. It never modifies files; `fix` says what a cleanup would do. The YOLO line rules are the loader's
  (`dataset::labels::parse_line`), so the checker and the loader cannot disagree. `folo dataset check` prints it
  (docs/CLI.md).
- `LoadedDataset::audit()` / `audit::audit_dataset(&loaded)` hashes every readable image in parallel with constant
  per-thread memory and returns an `AuditReport` with `duplicate_groups`, `split_leakage` (images whose exact bytes
  appear in two or more splits, with `has_train_val_leakage()`), `unreadable`, `stats`, and `empty_classes`.
  `LoadedDataset::audit_with(&AuditOptions::perceptual(max_hamming_distance))` / `audit::audit_dataset_with` adds
  64-bit difference-hash (`dHash`) perceptual near-duplicate detection (`dhash_image`, `dhash_bytes`, `dhash_file`,
  `hamming_distance`) using anti-aliased `9x8` BT.601 luminance gradients, exact pigeonhole multi-index hashing, and
  per-run reuse of already-decoded hashes across byte-identical copies, populating `near_duplicate_groups`,
  `near_duplicate_leakage`, and `near_duplicate_image_count()` so recompressed, resized, brightened or EXIF-rotated
  cross-split leaks are caught alongside exact byte duplicates. Cropping can sharply reduce the matches, and different
  images can match ([What the near-duplicate check finds](#what-the-near-duplicate-check-finds)).
- `curate::remap_classes(&loaded, &RemapConfig)` / `LoadedDataset::remap_classes` renames, unifies, or drops classes
  with `ClassNormalize::Exact` or `ClassNormalize::CaseAndWhitespace`, compacting surviving class ids to `0..n` and
  optionally dropping images left empty.
- `curate::filter_dataset(&loaded, &FilterConfig)` / `LoadedDataset::filter` (and `write_filtered`) carves clean
  subsets by class whitelist/blacklist, split selection, normalised box area, pixel box/image dimensions (probing
  headers when `verify_images` was off), and optional empty-image dropping.
- `curate::merge_datasets(&[&a, &b, ...], &MergeConfig)`, `write_merged`, and `merge_paths` combine one or more
  datasets (any mix of YOLO, COCO, and Pascal VOC) into a unified YOLO dataset (`data.yaml` + split dirs) with
  automatic class-name unification, explicit class remap/drop mapping, split preservation / pooling / stratified
  re-splitting (`MergeSplitPolicy`), and deterministic case-insensitive filename collision resolution with exclusive
  file creation (`CollisionPolicy::PrefixOnCollision` or `AlwaysPrefix`).
- `curate::deduplicate_dataset(&loaded, &DedupOptions)` / `LoadedDataset::deduplicate`, `write_deduplicated`, and
  `deduplicate_path` prune exact byte duplicates and/or 64-bit `dHash` perceptual near-duplicates (reusing `audit.rs`'s
  hashing and exact pigeonhole multi-index clustering with no duplicate hash logic), returning a structured
  `DedupReport` (`dry_run` preview mode reports exact groups, kept item, and dropped items without creating or touching
  the output directory). Keep selection supports `DedupKeepPolicy::{KeepFirst, KeepLargestResolution, KeepMostBoxes}`
  and cross-split leakage resolution supports `CrossSplitPolicy::{PreferTrain, PreferVal, PreferTest, IgnoreSplit,
  WithinSplitOnly}`. When `dry_run` is `false`, `write_deduplicated` materialises a clean YOLO dataset into a new/empty
  output directory via `unfinished::claim` and collision-safe exclusive file creation without mutating source images.
  The perceptual comparison is on by default and can drop different images with the same background: look at a
  `dry_run` report first.
- `LoadedDataset::split_stratified(&cfg)` / `split::split_dataset(&loaded, &cfg)` (plus `split_indices` for any
  `Dataset` and `write_split` to materialise on disk) performs seeded iterative multi-label stratification across
  `train` / `val` / optional `test`, processing rarest classes first with relative-deficit scoring so rare classes and
  background images keep balanced representation across splits.
- `convert::convert(&loaded, out, Format::Yolo | Format::Coco | Format::Voc)` writes an opened dataset in the target
  format (images copied unchanged, stems made unique per split for YOLO/COCO and whitespace-free/unique across all
  splits for VOC, COCO category ids 1-based; YOLO export and curation writers emit `soft_scores.jsonl` and COCO export
  writes per-annotation `"score"` whenever entries carry soft weights, omitting both on unweighted datasets, while VOC
  export fails closed with `DataError::Config` if any exported entry carries soft weights; VOC export writes classic 1-based inclusive integer `<bndbox>`
  coordinates by rounding widths `>= 1` px to `[round(x1) + 1, round(x2)]` and collapsing sub-pixel boxes to a
  1-pixel box at `floor(midpoint) + 1`, and requires single-line trimmed non-empty class names; the CLI supports
  `--to yolo | coco | voc` on `folo dataset convert`, `folo dataset split`, and `folo dataset filter`).
- `convert::export_coco(&loaded, out, &CocoExportOptions)` (`src/convert/coco.rs`, also backing `convert(..., Format::Coco)`)
  exports any loaded dataset to spec-compliant COCO instances JSON (`annotations/instances_<split>.json`) with
  selectable splits (deduplicated into canonical `[train, val, test]` order), `CocoImageMode::Copy`, `Link` (resolving
  symlinks before hard-linking, with transparent copy fallback), or `Reference` (relative paths from `annotations/`, no
  image copies), deterministic sorted entry ordering, 1-based image/annotation/category IDs, `area = w * h`,
  `iscrowd = 0`, optional pretty-printing, and typed streaming atomic JSON writes (sibling `.tmp` + rename).
- `convert::export_voc(&loaded, out, &VocExportOptions)` (`src/convert/voc.rs`, also backing `convert(..., Format::Voc)`)
  exports any loaded dataset to Pascal VOC XML (`Annotations/*.xml`, `ImageSets/Main/<split>.txt`, optional
  `ImageSets/Main/trainval.txt`, and optional `classes.txt`) with selectable splits (deduplicated into canonical
  `[train, val, test]` order), `VocImageMode::Copy`, `Link` (symlink-resolved hard links with copy fallback), or
  `None` (annotations and split lists only, without creating `JPEGImages/`), `VocCoordMode::OneBased` (VOC2007/2012
  1-based inclusive integers) or `ZeroBased` (0-based continuous pixel edges), strict XML 1.0 escaping and input
  validation, deterministic ordering, and cross-split collision-safe names whose files are created exclusively.
- `detect_format(path, format)` finds the format without reading labels; a path with nothing recognisable fails with
  a `DataError::Format` whose message starts with `UNDETECTED`. A folder a writer has not finished (below) is refused
  as unfinished first, whatever it holds.

### What the near-duplicate check finds
`folo dataset check --perceptual`, `audit_with(&AuditOptions::perceptual(6))` and the MCP tool `audit_dataset` report
two images when at most 6 of the 64 bits of their hashes differ. Such pairs join into groups: if A matches B and B
matches C, all three are one group, even if A and C differ in more bits. So the `dHash max distance` of a group can be
above 6. `folo dataset check` names the first image of the group in each message, but the image that matched can be
another one of the group. The MCP tool returns the whole groups.

The hash sees brightness steps on a 9x8 grid, so it knows the layout of an image but not its details. The table shows
how many copies of 885 COCO photos, each with one change, matched their original at 6 bits. A Python version of the hash
compared them. In three folders it gave the same groups as FOLO 0.1.0.

| Copy | Found |
|---|---:|
| JPEG quality 75 / 50 / 30 / 10 | 100 / 99.9 / 99.8 / 98.1% |
| Resized to 75 / 50 / 25% | 100 / 99.9 / 99.3% |
| Brightness x0.7 / x1.2 / x1.5 | 100 / 98.4 / 88.8% |
| Cropped on all sides, 98 / 95 / 90 / 80% of width and height left | 98.1 / 68.2 / 14.2 / 0.8% |
| Cropped on the left by 2 / 5 / 10% | 89.7 / 28.5 / 1.4% |
| Mirrored | 0.2% |

**Different images can match.** Among these 885 photos no pair did, among 2,655 photos 9 of 3.5 million pairs. The
number of pairs grows with the square of the dataset, so expect more in a large one. Images with the same background
are the real risk: 50 made-up frames of a fixed camera, each with another object, were one group of near-duplicates,
and so were 50 different objects on plain white. A lower `--dhash-threshold` did not separate them, even at 4. Look at
the images before you remove any.

### Unfinished datasets
Every writer (`synthetic::write_yolo`, `convert::convert`, `curate::write_merged`, the server's sample sets) starts with
`unfinished::claim(dir)`: it creates `dir` when missing, then a `.folo-unfinished` file in it with `create_new`, then,
holding that file, checks that nothing else is in the folder; the writer removes the file as its last step
(`Claim::finish`), so a write stopped part way (killed, Ctrl+C, a crash) leaves it. The claim fails with a
`DataError::Io` saying the folder "exists and is not an empty folder" and leaves the folder as it was: of kind
`AlreadyExists` when the file was there (another writer's folder, running or stopped), `DirectoryNotEmpty` when
other files are (it removes the file it created). Only one writer can hold a folder, and FOLO never clears or deletes
a marked one. Every reader (`open`, `open_splits`, `detect_format`, `check::check`) refuses a dataset whose folder
holds the file, found from where the dataset's files are (the folder, its `data.yaml` and the root that file's `path:`
names, a COCO JSON's own folder and the one above it), with `DataError::Unfinished` (CLI `dataset_unfinished`, exit
1; HTTP 400). A YAML elsewhere whose split paths point into a marked folder without a `path:` is not refused. To
recover, delete the folder and run the command again. When only removing the file failed, the error says so: the
dataset is complete and that one file is to be deleted.

## Views of a dataset

`DatasetView` (`src/dataset/view.rs`) is a `Dataset` that shows a part of another one. It keeps a list of image indices and
the renumbered boxes. Images are read from the dataset behind it when they are needed, and nothing is written.

```rust
let map = ClassMap::new(&classes, Some(&["person".into(), "2".into()]), false)?; // or `true` for one class
let view = DatasetView::new(train).with_fraction(0.1, seed)?.with_classes(&map)?;
```

`ClassMap` numbers the kept classes from 0 in the order of the dataset. An image that loses all its boxes stays, as
background. Soft scores stay with their boxes. `with_fraction` keeps `max(1, round(fraction · N))` images in their order;
the same seed always picks the same ones. `folo train --classes`, `--single-cls` and `--fraction` use it
([MODEL.md](MODEL.md) §8.6). To write a filtered copy instead, use `folo dataset filter`.

## Packing
`pack::pack(&loaded, &mut out)` writes an opened dataset, of any format and layout, as one tar stream into any
`io::Write`, without temporary files: how FOLO sends a dataset to another FOLO server (`/api/uploads`, a cloud
worker; docs/CLOUD.md, Dataset). The stream is the canonical YOLO layout, as FOLO reads the dataset rather than as it
lies on disk:
- `data.yaml` first: the split folders that have images (`train: images/train`, ...) and `names` (every class, in
  order, as JSON-quoted strings);
- then for every split (train, val, test), every image in dataset order: `images/<split>/<index>.<ext>`, the source
  file's bytes and extension, followed by `labels/<split>/<index>.txt`, written from the parsed boxes (`class cx cy w
  h`, normalised, each `f32` in its shortest exact decimal; an empty file for an image without boxes). `<index>` is
  the image's 0-based place in its split, zero-padded to 7 digits (more for larger splits), so names sort in
  dataset order;
- `soft_scores.jsonl` (when any entry carries non-empty per-box soft weights, keyed by `images/<split>/<index>.<ext>`;
  omitted on unweighted datasets);
- ustar headers with mode `0644`, owner 0 and modification time 0, so the bytes depend only on the dataset; the
  end-of-archive marker last.

Images the loader skipped (corrupt, missing, broken labels) are not in the stream. `pack::packed_len(&loaded)` is
the stream's exact length from the image files' sizes (nothing is read), for progress. A dataset without training
or validation images is a `DataError::Config` before anything is written. The invariant (`tests/pack.rs`, from YOLO
and COCO sources): unpacked and opened again, the stream gives the same class names, split sizes, image order,
image bytes and sizes, and boxes (exactly). One exception: a COCO dataset with two identical boxes on one image
keeps one, as the YOLO reader drops duplicate label lines.

## Geometry
- Pixel `i` covers `[i, i + 1)`. Resize is bilinear with aligned pixel centres, so box edges scale exactly by
  `new / old`; shrinking by 2x or more first box-filters by an integer factor (no aliasing).
- `letterbox(img, w, h, opts)` keeps the aspect ratio, pads with grey 114 and centres (or top-left). `scale_up: false`
  never enlarges; `stride: Some(32)` pads only to the next multiple of the stride. The returned `Letterbox` holds
  `ratio = [new_w / w, new_h / h]` and `pad = [left, top]`: original `x` maps to `x * ratio[0] + pad[0]`.
  `unmap_xyxy` / `unmap_box` (and `ImageMeta::unmap_xyxy` on batches) map predictions back. Alongside full-canvas
  `apply`, `apply_planar_f32`, and `apply_rgb0_u8`, `Letterbox::apply_selected_rows` resizes only requested active
  rows (`0..resized[1]`) bit-exact to `apply` for sparse host consumers such as RGB edge refinement.
  When both dimensions shrink by exactly 2× or 3× (for example, 1920×1080 to 640×360 before padding),
  `apply_planar_f32` and `apply_rgb0_u8` on x86-64 with AVX2 average each box directly into the network input.
  They round to the nearest byte before scaling or packing. Active rows narrower than eight pixels use the
  general resize path. Run `cargo bench -p folo-data --bench letterbox` to time both layouts on decoded RGB
  frames with a 640×640 canvas and reused output buffers. Set `RAYON_NUM_THREADS` to fix the thread count.
- `warp_affine` inverts the matrix and steps through each output row in 16.16 fixed point with 11-bit bilinear
  weights; boxes go through the same matrix by their four corners. Without rotation or shear, as in the default
  augmentation, every output row reads the same source columns with the same weights. The warp then interpolates each
  source row along x once, straight from the image, and blends two of those rows per output row. The sums stay exact
  until the one rounding at the end, so the bytes are those of the general path. Resizing, letterboxing and
  copy-paste share that code (`src/simd/bilinear/separable.rs`). With rotation or shear the warp samples each tile
  along a slanted line, eight pixels at a time. On x86-64 CPUs with AVX2 all of this and horizontal flips run
  bit-exact 256-bit SIMD kernels (`src/simd/`, scalar elsewhere). Blending straight into planar `f32` also needs FMA.
- `warp_projective` does the same for a 3×3 matrix (`Projective`), dividing once per output pixel. Output pixels that
  look behind the viewer get the fill colour. A matrix without perspective takes the affine path.
- `encode` writes baseline JPEGs on x86-64 CPUs with AVX2 through `src/jpeg_enc/`, on several threads for larger
  images. The files are those of the `image` crate's encoder, byte for byte; other CPUs use that encoder.

## Augmentation
`AugmentConfig` deserialises from `TrainConfig.augment` (missing fields take the defaults):

| field | default | meaning |
|---|---|---|
| `mosaic` | 1.0 | probability of a 4-image mosaic (random centre in `[s/2, 3s/2)` of a `2s` canvas) |
| `mixup` | 0.0 | probability of blending in a second augmented sample (weight ≈ Beta(32, 32)) |
| `cutmix` | 0.0 | probability of replacing a random rectangle, with the boxes in it, by the same rectangle of a second augmented sample (see below) |
| `copy_paste` | 0.0 | probability of pasting up to half of a donor sample's box crops with IoA ≤ 0.5 guard (disabled during `close_mosaic` epochs) |
| `copy_paste_min_weight` | 0.0 | minimum per-box soft confidence weight in `[0, 1]` for a donor box to be pasted by `copy_paste` (unweighted donors have implicit weight `1.0` and always qualify) |
| `blur_prob` | 0.0 | probability of applying a separable 3×3 box blur |
| `gray_prob` | 0.0 | probability of luminance grayscale conversion (`(77*R + 150*G + 29*B + 128) >> 8`) |
| `erasing_prob` | 0.0 | probability of mild random erasing (1–2 grey-114 rectangles covering 2–10% of image area, dropping boxes with < 20% visible area) |
| `bgr_prob` | 0.0 | probability of swapping the red and the blue channel |
| `hsv` | `[0.015, 0.7, 0.4]` | hue shift (fraction of a turn), saturation and value gains: `1 ± U(-1, 1) * g` |
| `fliplr` / `flipud` | 0.5 / 0.0 | flip probabilities |
| `scale` | 0.5 | random scale `1 ± scale` |
| `scale_min` / `scale_max` | unset | large-scale jitter (LSJ) overrides `scale` with a uniform draw between two finite bounds, `0.05 ≤ scale_min ≤ scale_max ≤ 4` |
| `translate` | 0.1 | random translation, fraction of the output size |
| `degrees` / `shear` | 0.0 / 0.0 | rotation and shear ranges in degrees |
| `perspective` | 0.0 | random perspective, `± perspective` per pixel from the image centre in each axis, at most 0.01. As in YOLO it does not scale with the image; 0.0005 to 0.001 suit 640 px |
| `close_mosaic` | 10 | mosaic, copy-paste, mixup and CutMix are off for the last N epochs, at most half of the run (`min(N, floor(epochs / 2))`; needs `LoaderConfig::epochs`) |
| `decay_epochs` | 0 | linearly reduce mosaic, copy-paste, mixup, CutMix and scale jitter before mosaic closes |
| `min_box_px`, `min_area_ratio`, `max_aspect` | 2, 0.1, 100 | boxes narrower than 2 px, keeping < 10 % of their area, or thinner than 1:100 after a geometric op are dropped |

Set both LSJ bounds together. Equal bounds fix the scale. For example, `0.2` and `2.0` let the affine step
shrink the image to a fifth of its size or zoom in up to twofold. Pixels, boxes and VFM targets share the
same transform. The output dimensions and box filters stay unchanged. When the bounds exactly equal
`1 − scale` and `1 + scale` in `f32`, FOLO omits the redundant pair from saved configs and uses the
symmetric calculation throughout decay, so both recipes produce identical batches.

`cutmix` draws three rectangles of the image's shape around random points, each with a uniformly random share of
its area, and takes the one that hides the least of the sample's own boxes among those that show a box of the second
sample. If none shows one, the sample stays as it is. Boxes of the second sample are clipped to the rectangle and pass
the box filters of the last table row. Boxes of the first shrink to what is still visible, and are dropped below 20 %
of their area or when they fail the same filters.

`perspective` tilts the image about its centre before the affine step. A box becomes the smallest one around the
visible part of its four projected corners. `min_area_ratio` then counts the share of the original box that is still
in view. `perspective`, `cutmix` and `bgr_prob` draw no random number while they are 0, so a recipe
without them gives the same batches as before they existed.

With `decay_epochs = 0`, mosaic, copy-paste, mixup and CutMix stop abruptly and scale jitter continues.
With decay enabled, all four probabilities and the distance of each scale bound from 1 taper together.
For 20 epochs, `close_mosaic = 4` and `decay_epochs = 6`, zero-based epochs 10 through 15 use
`6/6, 5/6, 4/6, 3/6, 2/6, 1/6` of the original strength. Epochs 16 through 19 use zero and scale stays
at 1. Translation, rotation, shear, perspective, colour and flips keep their configured settings.
See [the training recipe](MODEL.md#86-data-and-augmentation-folo-data-implements-the-trainer-configures)
for the schedule on short runs.

`TrainTransform` runs, per sample: mosaic (4 images resized to long side `s`, with each image's boxes clipped to
its visible tile on the `2s x 2s` canvas) or letterbox to `s x s` → random affine (centre, perspective, rotate +
scale, shear, translate) to `s x s` → copy-paste → mixup → CutMix → HSV (integer hexcone HSV) → flips →
photometric jitter (box blur, luminance grayscale, random erasing, red and blue swapped). The mosaic and its
affine run as one step (`mosaic_affine`, matching `random_affine` of `mosaic4` pixel for pixel while carrying
pre-clip box areas into `min_area_ratio` filtering): the warp reads the four tiles where they lie on the `2s x
2s` canvas instead of painting the canvas first, also with rotation, shear or perspective. Inside
`TrainTransform`, tile resizing is deferred until after the affine matrix is sampled and cropped to the exact
warp viewport (`resize_region`), skipping off-viewport rows and columns (and unvisited tiles) bit-exact on
multi-scale and non-cached runs. On CPUs with AVX2 and FMA, HSV handles 32 pixels at a time in 16-bit lanes. It
gives the bytes of the scalar per-pixel kernel, which other CPUs run, for all 2^24 colours. Inside `DataLoader`,
workers write straight into their disjoint planar batch slots, fusing warp or letterbox, HSV, flips and planar
`u8`/`f32` conversion in a single L1-resident row pass without allocating an intermediate warp output HWC buffer
or a separate collator copy pass (when mixup or CutMix triggers, it combines two materialised interleaved images
at the requested dimensions before running the fused HSV, flips and planar pass; every path stays bit for bit
identical, pinned by `tests/golden.rs`). With `augment: None` (validation) it only letterboxes straight into the
planar slot and records the geometry.

### Images that already have the training size
Validation and prediction resize an image unless its long side is exactly `imgsz`. A 640 x 640 or 640 x 480 image is
read pixel for pixel at `--imgsz 640`, but the default augmentation still resamples every training image, also after
mosaic closes, because scale jitter and translation stay on. The model is then tested on unresampled images and never
trains on one. On fine detail, such as defects on circuit boards, that can cost many AP.

Two signs of it: validation AP peaks early and then falls, or `folo val` scores much higher at another `--imgsz`. On
the circuit boards of the RF100-VL dataset `deeppcb` (640 x 640 images), a late checkpoint of a `folo2-l` run with a
DINOv2-S backbone and the default augmentation had a validation AP of 51.7 at 640 px, 81.5 at 544 px and 83.7 at 736
px. If such a size suits you, predicting at it needs no new training.

To keep the training size instead, train the last 20 epochs on unresampled images:

```sh
folo train --data data.yaml --model folo-s --epochs 100 --imgsz 640 --close-mosaic 20 --translate 0 \
  --set augment.decay_epochs=20
```

`decay_epochs` fades out mosaic and scale jitter over the 20 epochs before mosaic closes, and `translate` is 0 from
the first epoch. In the last 20 epochs only colour changes and flips remain. Keep `degrees`, `shear`, `perspective`
and `multi_scale` at 0, their defaults (the `frontier` and `vit` recipes turn `multi_scale` on). On `deeppcb`, test AP
rose from 74.0 to 81.0 for `folo-s` and from 64.9 to 81.3 for `folo2-l` (one run each, 100 epochs).

Use them only when most images have a long side of exactly `imgsz` and you will predict at that size. The model
becomes tied to it: this `folo-s` has a validation AP of 81.9 at 640 px but 69.5 at 800 px. They are not the defaults:
on six other RF100-VL datasets, 10 such epochs left the average test AP of `folo2-l` unchanged (one run each, `nbs=16`
with and without them), and 20 were not tried there.

### Small datasets with many boxes per image
With the default `nbs = 64` and a batch of 16, the trainer sums the gradients of four batches before it updates the
weights ([MODEL.md §8.1](MODEL.md#81-defaults)). When you fine-tune on a small dataset with many boxes per image,
updating them after every batch can score higher:

```sh
folo train --data data.yaml --weights folo-n --epochs 100 --batch 16 --set nbs=16
```

Try it when the training split has at most about 1,600 images and an image has 5 or more boxes on average, counting
images without boxes. For an estimate, divide the boxes by the images of all splits, which
`folo dataset stats data.yaml` prints. Keep the default for larger datasets and for fewer boxes.

Test AP of `folo-n` on RF100-VL, with 95% intervals over the datasets:

| datasets | runs each | mean change with `nbs=16` | datasets that gain |
|---|---:|---:|---:|
| 5 or more boxes per image, at most 1,600 training images | 2 | +0.54 (0.09 to 0.95) | 17 of 21 |
| 5 or more boxes per image, 1,752 to 8,791 training images | 1 | −0.44 (−1.46 to 0.43) | 4 of 6 |
| fewer than 5 boxes per image | 2 | −0.21 (−0.65 to 0.36) | 3 of 12 |

- **Large datasets can lose more.** The two largest, with 5,252 and 8,791 training images, lost 1.5 and 2.6 points. The
  four with 1,752 to 4,473 gained 0.1 to 0.7, but from one run each, so 1,600 is a cautious limit and not a sharp one.
- **It does not help every small dataset.** Among the 21, the change went from −1.6 to +2.0 points. BCCD, which is not in
  RF100-VL, has many boxes and did not change (three runs). If you can, train with both settings and compare them on
  your validation images.
- **Few boxes can cost a lot.** `brain-tumor`, also not in RF100-VL, has about one box per image and fell from 38.5 to
  34.2 on average over three runs.
- **Other models are less certain.** `folo-s` gained 1.7 points on 16 datasets with many boxes (one run each),
  but the pattern was found on these datasets, so they cannot confirm it. `folo2-l` gained on four of six (one run
  each). Training from scratch was not tested.
- **Cost:** an epoch takes about 10% longer.

All runs used a batch of 16. With a batch of 17 to 42, set `nbs` to the batch size: a smaller `nbs` would also raise
the weight decay. From 43 on, the default already updates the weights after every batch.

### RandAugment
`augment::randaugment` applies a few operations picked at random, all with one strength, as in RandAugment (Cubuk et al.
2019). It suits classification, and `apply_sample` also moves the boxes of an image. It is a function to call on an
image: `TrainTransform`, the training recipes and `ClassifyLoader` do not use it.

```rust
let augment = RandAugment::new(RandAugmentConfig { num_ops: 2, magnitude: 9, ..Default::default() })?;
augment.apply(&mut image, &mut Rng::derive(&[seed, epoch, index]));
```

| setting | default | meaning |
|---|---|---|
| `num_ops` | 2 | operations per image, at most 16. The same one can come twice |
| `magnitude` | 9 | strength of every operation, 0 to 30 |
| `fill` | `[114, 114, 114]` | colour of uncovered pixels and of `cutout` |
| `ops` | all 15 | the operations to draw from, each with equal probability |

With `m = magnitude / 30`:

| operation | what it does |
|---|---|
| `identity` | nothing |
| `auto_contrast`, `equalize` | stretch each channel to the full range, or equalise its histogram. They have no strength, so they also act at magnitude 0 |
| `rotate` | turn about the centre by `± 30 m` degrees |
| `shear_x`, `shear_y` | shear by `± 0.3 m` from the top or left edge |
| `translate_x`, `translate_y` | move by `± 150/331 m` of the width or height, in whole pixels |
| `brightness`, `contrast`, `color`, `sharpness` | multiply that property by `1 ± 0.9 m` |
| `solarize` | invert the values from `255 (1 - m)` up |
| `posterize` | keep the upper `8 - round(4 m)` bits |
| `cutout` | fill a square of `0.2 m` times the shorter side at a random place |

The strengths are those of torchvision's `RandAugment`. The operations that only change colours give the bytes of
Pillow. There are four differences from torchvision:

- `cutout` is in the list. Leave it out of `ops` for torchvision's 14 operations.
- Rotation and shear interpolate between pixels. torchvision takes the nearest pixel by default.
- `solarize` at magnitude 0 does nothing. torchvision's inverts pure white.
- torchvision rounds strengths to `f32`. At some magnitudes this changes a few colour values by 1.

Each operation takes four numbers from the `Rng`, whichever it is, so the operations that follow do not depend on the
image size. With `apply_sample`, boxes follow the affine step's rules (`BoxFilter`), and a box is dropped when `cutout`
leaves less than 20 % of it visible. The default two operations take about 0.1 ms for a 224 px image and 0.9 ms for a
640 px one on one thread of an i7-14700KF (`cargo bench -p folo-data --bench randaugment`).

## DataLoader and determinism

`DataLoader::epoch_shard(epoch, rank, size)` divides the same seeded permutation into contiguous pieces for
[Colab training](CLOUD.md#train-one-detector-on-a-colab-gpu-swarm). The first `N % size` ranks each receive
one extra image. Each primary sample appears once per epoch, with its original global augmentation index.
This includes an incomplete final batch on each rank. Shards require `drop_last = false` and at least one
sample per rank. All workers keep the full dataset for augmentations that draw other images.


- `DataLoader::new_rect(dataset, cfg, [width, height])` returns batches shaped `[N, 3, height, width]`.
  Use `output_size()` for the nominal size. Each side must be at least 8 pixels. The loader reports the
  longer side in `config().imgsz`. Unequal sides require `multi_scale = 0.0`. Equal sides use the same
  sampling and transforms as `DataLoader::new`.
- `DataLoader::new_with_shared_ram(dataset, cfg, ignore_below, ram)` caches decoded images in an existing
  `Arc<RamCache>` instead of reserving its own, for several loaders over one dataset in one process (the ranks of
  a [local multi-GPU swarm](VISION.md#synchronous-local-sgd)). Create it once with
  `RamCache::for_square_loader(dataset, imgsz, multi_scale)` and pass a clone of the `Arc` to each loader. The
  memory is reserved once and given back when the last clone is dropped, and an image one loader decodes is a hit
  for the others. The cache must match the dataset's length and the loader's `imgsz` (or a nonzero `multi_scale`),
  else the constructor fails. Batches are the same as without it. `ignore_below` is the repeat-factor score threshold
  of `new_with_rfs_ignore_below` (`0.0` counts every box).
- `DataLoader::new_val_canvases(dataset, cfg, canvases)` takes one preferred
  `[width, height]` per dataset index. Each side must be at least 8 pixels and
  the area must fit `cfg.imgsz²`. Use unshuffled validation without augmentation,
  RAM caching or multi-scale resizing. A batch with mixed requests uses the nominal
  square. Each shard makes this choice for its own batches. If an image fails to
  decode, its replacement uses the original slot's canvas. Read `Batch::shape`
  for the actual dimensions.
- `DataLoader::new_val_by_image(dataset, cfg, select)` runs `select(&Image)`
  on the decoded RGB image before letterboxing. It uses the same validation
  restrictions as `new_val_canvases` and requires batch size one. Workers
  receive the actual sample, including a replacement after a decode failure.
  Return a deterministic `[width, height]` with each side in `8..=u32::MAX/2`
  and area at most `cfg.imgsz²`. Invalid sizes fail the batch. The loader
  preserves sample order and uses the same decoded image for resizing.
- `TrainTransform::apply_dataset_rect` and `apply_rect` use the same width-first convention. Images keep
  their aspect ratio. A 1280×720 source fits a 512×288 validation batch without padding. A square source
  occupies the middle 288×288 pixels, with 112 columns of padding on each side. `ImageMeta::unmap_xyxy`
  maps a prediction back to the original image. The RAM cache stores the fitted image before padding.
  Estimate its footprint with `ram_cache_bytes_rect`.
- `LoaderConfig { batch_size, imgsz, workers, shuffle, drop_last, seed, augment, epochs, prefetch_batches,
  u8_images, cache, multi_scale, multi_scale_interval, rect, repeat_factor_t, vfm, vfm_p4, vfm_p3 }`. `workers` defaults to the logical CPU count, at most 16; `prefetch_batches` defaults to 3.
  When `multi_scale` is in `(0.0, 0.5]`, each block of `multi_scale_interval` consecutive batches (default `1`,
  must be `>= 1`) deterministically samples a square multiple-of-32 resolution in
  `[round_to_32(imgsz * (1 - multi_scale)), round_to_32(imgsz * (1 + multi_scale))]` (clamped `>= 64`), seeded by
  `(seed, epoch, batch_idx / multi_scale_interval)`, and the batch buffer pool pre-reserves up to the maximum scale
  so variable-resolution batches reuse buffers without reallocations (`multi_scale == 0.0` is bit-identical to fixed
  `imgsz`).
- **Rectangular batches (`LoaderConfig::rect`, `src/loader/rect.rs`, default `false`).** The loader reads the size of every
  image once. For each epoch it sorts the shuffled images by the shape they need, cuts the sorted list into batches and
  shuffles the batches, so the images of a batch have a similar shape and still change every epoch. The images that do not fill
  a batch are picked by the shuffle, too, and come last. A batch is the smallest canvas in multiples of 32, at least 64,
  that holds each of its images at the size it has in the square. Augmentation mixes only images of the same shape (of
  the neighbouring shapes, too, if fewer than 16 images have it), so the images it adds are not shrunk to fit.
  `epoch_shard` first takes its part of the epoch and then groups it. The batches do not depend on workers or caching.
  The RAM cache keeps the decoded images, as with `multi_scale`. Not for validation canvases, and `imgsz` must be a
  multiple of 32.
  With the image sizes of COCO val2017, batches of 16 at 640 pixels have 26% fewer pixels than squares. This is computed
  from the sizes alone. The time saved also depends on the model and on decoding.
- **Repeat-Factor Sampling (`src/loader/rfs.rs`, opt-in `LoaderConfig::repeat_factor_t` in `[0.0, 1.0]`, default `0.0`):**
  class-balanced oversampling for long-tail detection datasets (Gupta et al. 2019). When `repeat_factor_t == 0.0`,
  `DataLoader` executes the exact unweighted permutation path with zero overhead. When `repeat_factor_t > 0.0`
  (rejected on validation canvas loaders `new_val_canvases` / `new_val_by_image`, which remain 1:1 with dataset order),
  `DataLoader` scans `Dataset::boxes(i)` at construction without decoding any images, counts each distinct class
  once per image (`f_c = img_count[c] / N`), computes `r_c = max(1.0, sqrt(t / f_c))` and `r_i = max_{c in i} r_c`
  (`1.0` for background images), and decomposes `r_i = floor(r_i) + frac_i` into a constant epoch sample count
  `DataLoader::epoch_len() = sum_i floor(r_i) + floor(sum_i frac_i)` (rounded down to a multiple of `batch_size` when
  `drop_last` is set). Each epoch draws `floor(sum_i frac_i)` extra fractional copies in one `O(N)` systematic pass
  seeded with a domain-separated tag (`(seed, epoch, RFS_TAG)`), shuffles if `shuffle` is true, and assigns each epoch
  position `pos` its own augmentation RNG stream `(seed, epoch, pos)` so repeated copies of rare-class images receive
  distinct mosaics, crops, and flips while remaining bit-identical across worker counts and `epoch_shard`.

  `DataLoader::new` counts every box. For new training runs with `loss.pseudo_ignore_below > 0`, the trainer
  uses `DataLoader::new_with_rfs_ignore_below` to count only classes with at least one active box in that image,
  both for class frequencies and for the image maximum. It uses the original `Dataset::weights(i)` before
  augmentation or loss weighting. A score equal to the threshold counts. Missing scores (`None`) count as
  `1.0`, including when a custom dataset supplies scores only during decoding. Provided scores must align
  with the boxes and be finite in `(0, 1]`. Every image stays in the denominator, and an image containing
  only ignore regions has factor `1`. All boxes and scores remain available to augmentation and the loss.
- **Precomputed VFM feature banks (`.fvfm` v1, `src/vfm/`)**: when `LoaderConfig::vfm` is `Some(Arc<VfmStore>)`
  (default `None`, zero overhead and zero RNG stream perturbation when unset), `DataLoader` requires output dimensions
  divisible by `VFM_P5_STRIDE` (`32`) and attaches `Batch::vfm_target: Option<Vec<f32>>` (`[B, C_vfm, H/32, W/32]`
  NCHW), `Batch::vfm_mask: Option<Vec<f32>>` (`[B, 1, H/32, W/32]`), and `Batch::vfm_shape: Option<[usize; 4]>`.
  `LoaderConfig::vfm_p4` and `LoaderConfig::vfm_p3` independently enable stride-16 P4 and stride-8 P3.
  Both default to false and require a bank. Each enabled level samples its own cell centers from the same
  donor record using the batch's actual height and width. P4 adds `Batch::vfm_p4_target`, `vfm_p4_mask`
  and `vfm_p4_shape` for `H/16 × W/16`. P3 adds `Batch::vfm_p3_target`, `vfm_p3_mask` and `vfm_p3_shape`
  for `H/8 × W/8`. Disabled levels leave their three fields empty. P5 patch affinity uses the existing P5
  buffers. No separate bank is needed for different strides or multi-scale batches.
  Each `.fvfm` directory holds `meta.json` (`version = 1`, `model`, `license`, `grid_h`, `grid_w`, `channels`,
  `dtype = "i8"`, `layout = "hwc"`, `count == files.len()`, `record_bytes == 4 + grid_h * grid_w * channels`) and
  `features.bin` (`count * record_bytes` bytes; each record starts with a positive finite little-endian `f32` `scale`
  followed by `i8` HWC quantized values where `val_f32 = (q as f32) * scale`). `VfmStore::open_spec` accepts one or more
  comma-separated bank directories (validating identical `(grid_h, grid_w, channels)` across all banks, e.g. combining
  `train2017` and `unlabeled2017`), matches dataset paths by exact normalized entry name, multi-segment relative
  suffixes, and unambiguous basename (`Path::file_name`, masking colliding entry names and basenames), and
  reads records concurrently across worker threads with positional file I/O (`pread` / `seek_read`, zero mmap crate).
  For every training sample, `TrainTransform` tracks the exact geometric path — letterbox padding, 4-donor mosaic4 +
  `mosaic_affine` (mapping each output cell center `((gx + 0.5)·stride, (gy + 0.5)·stride)` through the inverted `3×3`
  matrix into the matching donor quadrant's normalized `(u, v) ∈ [0, 1]²`), non-mosaic random affine,
  `copy_paste`, `mixup` (valid-aware `lam·f1 + (1 − lam)·f2` blending), `cutmix` (cells whose centre lies in the
  rectangle take the second sample's features), `flipud` / `fliplr`, and `multi_scale` —
  bilinearly samples the donor HWC `i8·scale` grid, and L2-normalizes every valid token vector. Padding, out-of-bounds
  cells, and dataset images absent from `VfmStore` emit `mask = 0.0` cleanly without failing training.
- Without the RAM cache, a JPEG is decoded only where the sample shows it (`src/jpeg/`). The loader reads the file and
  its headers, which give the size that the mosaic and the affine need, and decodes afterwards: rows below the visible
  part stay encoded, blocks beside or above it are stepped over without an inverse transform, and a mosaic tile outside
  the crop is not decoded at all. While it trains, a loader also notes where the rows of blocks start in each file, as
  far as it has decoded it. The next time it needs the file, in a later epoch or for another mosaic of the same one, it
  jumps over the rows above the visible part and over what lies right of it (`src/jpeg/rows.rs`). That saves about 13%
  of the loader's CPU work for `folo-n` at 640 with the default mosaic, and next to nothing without mosaic. A 640 × 480
  photo takes 0.4 to 0.7 kB for the notes, and a loader keeps at most about 256 MiB of them, with its list of images.
  After that, further photos are stepped through each time. A file that changes is noticed by a hash of its bytes. **The
  batches are the same bit for bit**, and so are the substitutes for unreadable images: decoding is put off only for
  files whose headers and markers guarantee that it cannot fail. This covers baseline JPEGs, grey or YCbCr at 4:4:4,
  4:2:2 or 4:2:0, with or without restart markers, on x86-64 CPUs with AVX2 (elsewhere hidden tiles are still skipped,
  and visible ones decoded whole). Progressive and other files, and corrupt data, go through `image` as before. A custom
  `Dataset` opts in with `Dataset::encoded_image`; the default keeps calling `get`.
- On square batches, `cache: CacheMode::Ram` (`folo train --cache ram`) keeps every image decoded and resized to long side `imgsz`
  (what `resize_long_side` makes of it; when `multi_scale > 0`, kept at full decoded resolution so every sampled
  batch resizes directly from the decoded image without double-resizing) in memory, filled the first time a worker
  loads it, so later epochs skip the decode and (at fixed `imgsz`) the resize (for 1080p JPEGs about 89% of a mosaic
  sample). The transform gets the decoded size
  with the sample (`Fetched::orig_size`): its own resize of a cached image is a row copy, and the letterbox
  geometry (`ratio`, `orig_size`) is computed from the original size, so **batches are identical with and without
  the cache** (pixels, targets and meta; tested for mosaic + mixup, plain letterbox and validation). Before the
  loader starts, `ram_cache_bytes` (every image's resized size from the dataset's probed sizes, 3 bytes a pixel,
  plus its boxes and its entry) is reserved against `RAM_CACHE_SHARE` (80%) of the memory available to the
  process, and the loader is refused with the numbers when it does not fit. Available is the system's available
  memory and, on Linux, at most what the tightest memory limit among the process's cgroups and their ancestors
  has left (a container, a systemd scope, cgroup v2 or v1: the limit less the usage, not counting the inactive file
  cache; the process's cgroups from `/proc/self/cgroup`, located through the cgroup mounts in `/proc/self/mountinfo`,
  so co-mounted v1 controllers and mounted subtrees resolve). `memory_limit` gives the tightest limit itself, whatever
  is in use, in v1 also one of a group above that only `memory.stat` names. The reservation is process-wide and held
  until the loader is dropped, so two loaders created before either has filled are not both admitted against the same
  memory (a filled cache counts twice, in its reservation and in the memory it took: a further one is refused
  rather than risked). Loaders of one dataset share a single reservation through `DataLoader::new_with_shared_ram`. An image that cannot be read is not cached (the loader substitutes as without a cache).
- Batches: `images` is `n * 3 * s * s` `f32` in `0..1` (`NCHW`, RGB), or, with `u8_images`, `images_u8` holds the same
  pixels as `u8` (`value / 255` is the float; a quarter of the bytes, for a GPU that converts them itself, as the
  trainer and validation do on a GPU) and `images` is empty. `shape = [n, 3, s, s]`, `targets` rows are
  `[batch_idx, class, cx, cy, w, h]` normalised to the network input, `target_weights` (`Option<Vec<f32>>`) is aligned
  1:1 with `targets` when any sample in the batch carries per-box soft scores (`Sample::weights`, propagated in lockstep
  through letterbox, mosaic, affine, copy-paste, mixup, flips, and random erasing; `None` with zero overhead on
  standard unweighted datasets), and `meta` has the dataset index, original size,
  letterbox ratio and pad of each image.
- The epoch order is a shuffle seeded by `(seed, epoch)`; sample position `p` draws all its randomness from
  `Rng::derive(&[seed, epoch, p])`. A persistent worker + collator thread pool (`src/loader/workers.rs`) is reused
  across epochs of a `DataLoader` so OS threads and `buffers::pooled` TLS image/scratch pools stay warm across epoch
  boundaries without per-epoch respawn or OS page zero-fault storms. Workers claim positions lock-free from an atomic
  `Gate` (`src/loader/gate.rs`, zero-lock `advance` when no worker is stalled and a sharded power-of-two batch-allocation
  ring), and the collator restores order in O(1) via a power-of-two ring buffer (`p & ring_mask`, zero hashing), so
  **output is bit-identical for any number of workers** (including `workers: 0`, which runs inline).
- In-flight work is bounded (a window of positions plus `prefetch_batches` finished batches). Dropping an `EpochIter`
  cancels any remaining work and parks the persistent pool at an idle barrier until the next epoch; dropping the
  `DataLoader` shuts down and joins every thread cleanly, releasing all pooled TLS buffers. `EpochIter::throughput()`
  reports images/s, and `EpochIter::estimated_batch_bytes()` reports the upper-bound per-batch pixel payload for
  downstream staging budgets.
- Inside workers, image kernels run single-threaded (`folo_data::par::serial`); outside, they split rows with rayon.
- The workers and the collator reuse image-sized byte buffers and small row/plan scratch (`src/buffers.rs`):
  - Image-sized `Vec<u8>` buffers (`≥ 64 KiB`, used for decoded/resized/warped images and PNG decode) pass through a
    per-thread TLS pool (up to 32 MiB per thread) in front of the process-wide pool, bounded together at `MAX_BYTES`
    (512 MiB) via `TOTAL_POOLED_BYTES` and emptied when the last pooled thread leaves `pooled()`.
  - Small per-thread scratch slots (`TLS_SCRATCH`: up to 4 × 256 KiB `u8` and 8 × 32 Ki `u32` slots plus up to
    five reusable file-read buffers of at most 4 MiB per thread and a bounded 4 MiB `box_downsample` buffer for
    single-frame inference `Letterbox`/`RowResizer`, kept separate from `TOTAL_POOLED_BYTES` and cleared on
    leaving `pooled()`) back file reads, mosaic, mixup, resize, and letterbox row/plan scratch with zero mutex contention.
  A fresh buffer of a megabyte faults its pages in on first write, which with 8-16 loader threads at once cost
  0.5-1 ms per buffer on the reference machine against 0.05-0.1 ms reused; buffers are zeroed where `vec![0; n]` was and
  otherwise overwritten whole, so the bytes do not depend on reuse.
- `tests/golden.rs` pins the digests of the first batches for each path of the transform (mosaic, rotation and
  shear, mixup — with runtime-dispatched AVX2 blending on x86-64 CPUs with AVX2 — and up-down flips, letterbox +
  affine, validation), from memory and from JPEG and PNG files (EXIF reorientation is pinned separately in `image.rs`
  and `tests/formats.rs`). From memory it also pins perspective, CutMix, copy-paste, blur, gray, erasing and the channel
  swap, each alone and all together with mixup, so another order of their random draws shows too. A change that alters
  a batch's bytes fails there.

### Disk cache of decoded images
`folo train --cache disk` decodes each training image once and keeps its pixels in a file, for a dataset that does not fit in
memory. YOLO trainers call this `cache=disk`. In Rust, set `cache: CacheMode::Disk` and `cache_dir` in `LoaderConfig` or in
`TrainOptions`.

- **The batches are the same bit for bit.** An image above the training size is stored with its long side at `imgsz`, a
  smaller one as it is. The size it had before is stored too, and boxes, letterbox geometry and `ImageMeta::orig_size` come
  from that. With `--rect`, a mosaic can need an image at another size: then it is decoded from its own file. With
  `multi_scale` every batch has another size, so images are stored in full. JPEGs larger than the largest batch are left
  out then: decoding the part that a batch shows is faster than reading all their pixels. So are images whose pixels take
  more than 128 MiB.
- **The drive does not hold up training.** A thread of its own writes the images. At most 128 MiB wait for the drive. Beyond that,
  the loader goes on as without a cache, and an image it skipped is stored in a later epoch. The loaders of one process,
  such as those of several GPUs, share one cache and this thread.
- **One folder for everything.** The command line uses `$FOLO_CACHE_DIR/images` (default `~/.folo/cache/images`). Datasets,
  runs, image sizes and the GPUs of one run share it, and a later run starts with what is there.
- **It leaves room on the drive.** The log says how much the images need. The cache adds nothing that would leave less than
  10 GiB free (`DISK_CACHE_SPARE`), whoever filled the drive. Images of other datasets and sizes make way first, the oldest
  first. What does not fit is decoded in every epoch, the images that are stored stay, and the log warns. Images stored more
  than 60 days ago are deleted when a run opens the cache. Deleting the folder is always safe.
- **Errors are reported.** A folder that cannot be created or written to is refused before the run starts. If a write fails
  later, the image is used all the same, and the log warns after the epoch, or at the end of the run.
- Validation images are not cached, and neither are images of a `Dataset` without files (`Dataset::encoded_image`).

`disk_cache::DiskImageCache` is the cache on its own, with other limits:

```rust
let options = DiskCacheOptions { max_side: Some(640), max_bytes: Some(200 << 30), ..Default::default() };
let cache = DiskImageCache::open("/path/to/cache/coco", options)?;
let cached = cache.get_or_decode(path)?; // cached.image and cached.orig_size
```

- `get_or_decode` returns the stored pixels, or decodes the image and stores it. `max_side` shrinks larger images first,
  with the resize of the loader. Smaller ones are stored as they are.
- An entry is used only if the length and the modification time of the image file, `max_side` and a checksum over the
  header and the pixels all match. Otherwise the image is decoded again and the entry replaced. An image file that
  changed less than two seconds ago is not stored, because it could change again without a new time.
- Entries are written to a temporary file and renamed, so threads and processes can share a folder. The next `open`
  removes temporary files that are more than an hour old.
- `max_bytes` limits the size of the folder. A new entry replaces entries that were not used since the cache was opened,
  the oldest first. Entries in use stay, and images that do not fit are decoded every time. The limit covers what was in
  the folder at the start and what this process adds, not what other processes add later. `min_free` does: it asks the
  system for the free space before each write.
- `max_age_days` deletes entries that were written longer ago when the cache is opened.
- If an entry cannot be written, for example because the disk is full, the image is still returned.
- `stats()` gives hits, misses, writes, evictions, failed writes, images without room, entries and bytes.
  `clear()` deletes the entries and no other file. `DataLoader::disk_cache()` gives the cache of a loader, and
  `disk_cache_need()` what its dataset takes and whether that fits.
- An image is known by its absolute path, and has one entry for each `max_side`. If a symbolic link in the path is changed to
  lead to another image, the cache notices only when the length or the modification time differs.

`CachedDataset::new(dataset, cache)` puts such a cache in front of a `Dataset`. It needs a cache without `max_side`, because a
`Dataset` cannot report the size an image had before it was shrunk.

**When it helps.** Pixels take much more space than a JPEG, and FOLO decodes JPEGs quickly. So the gain is large for images
well above the training size, and small for others. These are images per second that `DataLoader` delivers at 640 px with
mosaic and 8 workers on an i7-14700KF, with other work running and all files in the operating system's memory
(`cargo bench -p folo-data --bench pipeline -- --data PATH --workers 8 --cache disk`):

| images | no cache | disk, first epoch | disk, later | RAM, later |
|---|---|---|---|---|
| 1920 x 1080 | 358, 372 | 515, 515 | 1487, 1589 | 2538, 2350 |
| 1920 x 1080, `--rect` | 452 | 393 | 2224 | |
| 1920 x 1080, `multi_scale` 0.25 (no image is kept) | 351 | 347 | 356 | |
| COCO val2017 | 1149, 1188 | 973, 1130 | 1294, 891 | 2156, 2297 |
| COCO val2017, `--rect` | 1458 | 1133 | 1549 | |
| COCO val2017, `multi_scale` 0.25 | 1225 | 865 | 1546 | |

- It speeds up training only where the loader is the limit. `folo-n` on an RTX 4080 SUPER trained on 512 of the
  1920 x 1080 images at about 250 images per second. With 8 workers the epochs took 2 s with and without the cache. With 2
  workers the 4 epochs of a run took 8.1, 5.9, 4.1 and 4.0 s without it, and 3.9, 3.7, 3.7 and 3.6 s on stored images.
- **When the entries do not fit in memory, the drive decides.** A mosaic sample reads 4 images. To be as fast as decoding in
  the table, the drive must deliver about 1 GB/s for 1920 x 1080 images (691 KB per entry) and about 4 GB/s for COCO
  (823 KB). In the second COCO run one epoch had to wait for a busy drive and fell to 143 images per second.
- If the decoded images fit in memory, use `CacheMode::Ram`, which needs no reads at all.

The cache alone, in time per image (`cargo bench -p folo-data --bench disk_cache`):

| images | stored | 1 thread: JPEG, cache | 8 threads: JPEG, cache | size of the JPEG, entry |
|---|---|---|---|---|
| COCO val2017 | in full | 1.43 ms, 0.33 ms | 0.22 ms, 0.06 ms | 162 KB, 823 KB |
| 1280 x 720 | in full | 2.92 ms, 1.59 ms | 0.53 ms, 0.31 ms | 163 KB, 2765 KB |
| 1280 x 720 | 640 px | 2.67 ms, 0.25 ms | 0.49 ms, 0.09 ms | 163 KB, 691 KB |
| 1920 x 1080 | in full | 5.60 ms, 3.09 ms | 1.08 ms, 0.67 ms | 365 KB, 6221 KB |
| 1920 x 1080 | 640 px | 5.99 ms, 0.23 ms | 1.03 ms, 0.11 ms | 365 KB, 691 KB |

An entry (`<hash of the path>.fimg`) is a header of 80 bytes followed by the pixels, `R G B`, rows top to bottom.
`src/disk_cache/entry.rs` lists the fields.

## Synthetic shapes
`synthetic::write_yolo(&cfg, dir, ImageFormat::Jpeg(90) | Png)` writes `images/{train,val}`, `labels/{train,val}`
and `data.yaml` (`write_yolo_with_progress` also reports each finished image); `SyntheticDataset::new(cfg, split)` renders the same images on demand. Classes are any of
`circle, square, triangle, star, ring, cross, hexagon, heart`, drawn with anti-aliased signed distance fields, soft
shadows and light shading on gradient, marbled, striped or grainy backgrounds, with small objects, partial occlusion,
objects cut by the frame and some empty images. Output is a pure function of the config and seed, with the same
bytes in every build (release or debug) and on every machine: the generator uses only operations whose result IEEE 754
specifies (`+ - * /` and `sqrt`, correctly rounded; `floor`, `ceil`, `round` and a remainder, exact; its sine,
cosine and powers of two are built from them in `synthetic/math.rs`), never an approximation from the platform's libm, whose last bits differ between systems and,
where the compiler folds a call whose argument it can see, between builds. `synthetic/tests.rs` pins the pixels and
boxes of 48 images, and `tests/synthetic.rs` the files of a small written dataset.
`SyntheticConfig::classes` are shape names; `names` (optional, same length) are the class names written to
`data.yaml`. `shapes_for(&names)` picks shapes for arbitrary names: a shape name keeps its shape, others take the
next unclaimed shape (at most 8 classes).
`cargo run --release -p folo-data --example synth_sheet -- sheet.png 0 --boxes` renders a contact sheet.

The same images come with outlines or keypoints:

- `dataset::seg::SyntheticSegDataset` and `write_seg_yolo` give the shapes above as polygons. The outline is the whole
  shape inside the frame, including what another object covers. A ring is one polygon with a bridge between its circles.
- `dataset::pose::SyntheticPoseDataset` and `write_pose_yolo` draw stick figures with 13 keypoints (head, shoulders,
  elbows, wrists, hips, knees and ankles) in random poses. Some stand behind a board, which hides keypoints (`v = 1`).
- `dataset::semseg::SyntheticSemSeg` and `write_semseg` give a class mask. Class 0 is the background, class `i + 1` the
  shape `i`, and an object covers those drawn before it.

`dataset::depth::SyntheticDepth` and `write_depth` render rooms for depth estimation: a floor, a slanted wall and up to
four spheres in front of a pinhole camera, 1 to 12 metres away. The depth of every pixel is exact, except for the 2%
(`dropout`) that are left unmeasured as from a real sensor. Tiles and haze give cues of distance.

## World episode datasets (`folo_data::world`)

`crates/folo-data/src/world/` adds a self-contained episode data pipeline for world models with zero internal crate dependencies (and full `wasm32-unknown-unknown` support).

### Manifest & storage layouts
A world dataset directory holds a `world.yaml` manifest (`format_version: 1`, `storage: packed | frames`, `codec: raw_rgb24 | png | jpeg`, `fps`, `resolution`, `action_space`, `has_rewards`, `has_dones`, `splits`) and is opened with `world::open_world(path)` (honouring `guard::check` and refusing `.folo-unfinished` directories with `DataError::Unfinished`):
- **Packed `.fep` v1 shards (`shards/<split>-XXXX.fep`)**: 64-byte 8-aligned little-endian header (`magic = "FOLOEP01"`, flags, codec, action dim, nominal resolution & FPS, episode count, trailing `EpisodeIndex` offset, and 64-bit FNV-1a digest over `[64..EOF]` covering both payload blocks and the trailing `EpisodeIndex`), 8-aligned non-overlapping episode payload blocks (`N >= 2` frames, `N - 1` transitions, optional rewards, dones, and UTF-8 JSON metadata), and a trailing 32-byte-per-episode index table for O(1) random frame access after open. `FepWriter` writes a provisional `"FOLOWIP0"` header until `finish()` seals the index and final header. `FepShard::open` reads the whole file into owned memory (portable and sound across native and `wasm32`, with opt-in `verify_digest()`).
- **Loose `frames` layout (`episodes/<split>/<ep>/frames/*.png|jpg` + `steps.jsonl` + optional `meta.json`)**: enforces `N >= 2` frames and `N - 1` JSONL transition rows; convert to `.fep` with `world::pack_frames_to_fep`, re-split at the episode level with `world::split_world_dataset`, or stream as a deterministic ustar tar archive with `world::pack_world` / `world::packed_world_len`.

### Deterministic `SequenceLoader`
`world::SequenceLoader` yields contiguous `SequenceBatch`es (`frames` or `frames_u8` in `[B, T, 3, H, W]` where `T = context_len + rollout_len`, `actions_discrete` or `actions_continuous`, `rewards`, `dones`, `frame_mask`, `step_mask`, and `meta: Vec<WindowMeta>`):
- Windows **never cross episode boundaries**. `StartPadding::{RepeatFirst, Zero, None}` controls start-of-episode context padding, `WindowSampling::{AllWindows, UniformEpisodes}` controls episode weighting, and `FrameNormalize::{ZeroToOne, NegOneToOne}` selects float scaling.
- `SequenceAugmentConfig` applies temporally consistent per-window augmentations sampled once across all `T` frames:
  HSV jitter (`hsv`), affine RGB brightness/contrast (`brightness_contrast`), white-balance colour temperature
  (`color_temp`), BT.601 grayscale (`gray_prob`), separable 3×3 box blur (`blur_prob`), zero-`libm` Irwin-Hall sensor
  noise (`noise_std`), random zoom/crop (`crop_scale`), replicate-edge translation (`translate_frac`), and optional
  horizontal flips (`flip_lr`) with explicit action remapping (`FlipActionMap::{Discrete, ContinuousNegate}`);
  `SequenceAugmentConfig::domain_generalization()` provides a non-destructive preset without requiring a flip map.
- Output is **bit-identical across all worker counts** (`workers = 0, 1, 2, 4, ...`) via `(seed, epoch, pos)` RNG derivation and an O(1) power-of-two ring-buffer collator. `RawRgb24` frames matching `size` take a zero-copy path straight through `simd::planar`. `CacheMode::Ram` caches resized per-episode RGB24 buffers under the process-wide 80% `RAM_CACHE_SHARE` reservation.

### Synthetic world environments, policies, importers, box sidecars, multi-domain mixing & IEEE metrics
- **Environments (`world::create_env` and `world::env::procedural/`):**
  - **Core suite (`ENV_NAMES`)**: `arena` (controllable cyan player disc with thrust chevron, 2–4 elastic bouncing shapes, 1–2 collectible golden stars, static obstacles, HUD score bar; 9-way discrete or 2D continuous), `breakout` (cyan paddle, swept circle-vs-AABB white-gold ball, persistent 4×6 colour-coded brick grid; 3-way discrete or 1D continuous), and `drive` (winding closed track on grass, rotated red-orange car, sequential cyan checkpoint gates, patrolling yellow hazard; 2D continuous default or 5-way discrete).
  - **2D arcade suite (`ARCADE_ENV_NAMES`)**: `pong` (player vs deterministic AI paddle, spin-angled ball, rally/miss scoring; 3-way discrete default or 1D continuous), `snake` (grid-based growing serpent with apple spawns, 180-degree self-reversal guard, and wall/body collision termination; 5-way discrete), `shooter` (descending alien invader waves, swept player/enemy laser bolts, lives/score HUD; 6-way discrete), and `pacman` (walled maze with pellets, corner power pellets that frighten ghosts, and ghost chase/flee AI; 5-way discrete).
  - **3D game suite (`GAME_3D_ENV_NAMES`)**: `fps3d` (first-person Doom/Wolfenstein-style DDA raycaster in a multi-room corridor arena with textured depth-fogged walls, perspective-tiled floor, Z-buffered 3D billboard enemies, plasma orbs, health/ammo pickups, blaster viewmodel, crosshair, and HP/ammo HUD; 8-way discrete default or 4D continuous), `flight3d` (first-person perspective canyon/trench flight with analytical ray-projected terraced walls, scrolling floor grid, banking horizon roll/pitch, glowing 3D rings, obstacle pillars, destructible asteroids, and twin blaster fire; 6-way discrete default or 3D continuous), and `racer3d` (OutRun/F-Zero-style pseudo-3D highway circuit with curved segments, elevation hills with crest clipping, alternating red/white curbs, parallax sunset mountains/skyline, depth-sorted rival cars, boost pads, and chase-car sprite; 2D continuous default or 5-way discrete).
  - **Data-driven procedural RL engine (`world::env::procedural/`)**: compiles JSON-described `ProceduralEnvSpec` tasks (custom backdrop, walls, multi-archetype entities, autonomous motions, projectiles, reward shaping, contact/goal rules, and `ProceduralDomainRandConfig` domain randomization) into zero-`libm`, SplitMix64-seeded, `wasm32`-safe `ProceduralEnv` instances with exact screen-space `FrameBox` output.
  - All 10 built-in environments (`ALL_ENV_NAMES`) and `ProceduralEnv` are strictly IEEE-exact (zero platform `libm`) and support exact counterfactual action branching via `clone_box()`. Environments in `ARCADE_ENV_NAMES` and `GAME_3D_ENV_NAMES` additionally sanitize malformed/non-finite actions and freeze state/frames after termination or truncation.
- **Policies & generator**: `ScriptedPolicy` (`PolicyKind::{Random { sticky_prob }, Paired, Expert, Mixed}`) — where `Paired` explores continuous controls with opposite-perturbation two-step pairs around one random command per episode (or repeats discrete actions twice) — and parallel `world::write_world_synth` (protected by `unfinished::claim`).
- **Entity box sidecars (`world::boxes/`)**: canonical semantic class registries (`env_entity_classes`) for all 10 built-in environments, normalized `FrameBox` conversion (`entities_to_frame_boxes`), zero-`libm` spatial object masks (`render_object_mask`), additive `<split>_boxes.json` sidecar persistence (`WorldBoxSidecar`, `load_world_boxes`, `save_world_boxes`), and `export_world_split_to_yolo` for apples-to-apples detector benchmarks.
- **Multi-domain mixing (`world::multi`)**: `MultiWorldDataset` combines multiple `WorldDataset`s with `DomainBalanceMode::{Concat, EqualPerDomain}`, paired with `merge_box_sidecars` (namespaced `"{domain_idx}:{ep_id}"` episode IDs and strict ordered class validation).
- **Custom dataset & video importers (`world::import/`)**: `import_frames_passive`, `import_frames_with_log`, `import_video_passive`, `import_video_with_log`, and `import_episodes_jsonl` (`WorldImportConfig`, `VideoImportConfig`, `ActionLogMapping`, `TimestampAlignMode`, `TimestampUnit`, `chunk_episode_ranges`) ingest frame directories, videos, and timestamped action logs into `.fep` shards or loose frames, plus `infer_flip_action_map` for automatic horizontal-flip action remapping.
- **Validation, shot-boundary detection, stats & IEEE metrics**: `world::check_world` detects unfinished markers, corrupt/truncated shards, digest mismatches, bad frames, out-of-range actions, non-finite rewards, duplicate IDs, cross-split leakage, degenerate actions, episodes that go on after `done` with a step that is not done (`WorldCheckKind::StepsAfterDone`, a warning, also in `WorldImportReport::steps_after_done`), and (when opt-in `WorldCheckOptions::check_scene_cuts` is set) suspected mid-episode hard scene cuts (`WorldCheckKind::SceneCut`, non-fatal `Severity::Warning`). `world::scene_cut` provides deterministic, zero-`libm`, `wasm32`-clean RGB L1 + 3×16-bin colour-histogram total-variation shot-boundary detection (`frame_l1_delta`, `frame_hist_delta`, streaming O(1)-frame-memory `SceneCutDetector`, `detect_scene_cuts`, `split_into_shots`, and `detect_dataset_scene_cuts`) with adaptive local-median gating and `min_shot_len` cooldown. `LoadedWorldDataset::stats()` reports per-split counts, episode-length histograms, discrete normalized entropy, and continuous action/reward/done summaries. `world::{mse, l1, psnr, ssim, motion_delta_l1, motion_delta_error, track_entities_by_color}` and all synthetic environments/policies use **zero platform `libm`** (only IEEE basic ops plus `synthetic::math::{sin_cos, exp2, ln}`) so results are bit-identical across OS, CPU, and build profiles.

## Benchmark
`cargo bench -p folo-data --bench pipeline [-- --images N]` writes a synthetic 640 px JPEG dataset and reports stage
timings and loader images/s with 1, `min(8, cores)` and `cores` workers (override with `--workers A,B,...`).
`--data PATH` measures a real dataset (`SCAN_CACHE=DIR` opens
it through the scan cache), `--same-epoch` measures every round on epoch 1 after a warm-up pass over the same batches
(so two builds compared one after the other read equally warm files). `cargo run --release -p folo-data --example
loader_profile -- PATH [N]` splits a mosaic sample's time and allocations into its stages (file read, decode, resize,
mosaic + affine, HSV, flips, collate) on a real dataset; docs/notes/hill/r6-loader.md has the numbers. It decodes whole
images; `cargo bench -p folo-data --bench loader_throughput -- --data PATH` times the loader itself, which does not.
