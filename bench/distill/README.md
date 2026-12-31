# distill: WBF pseudo-labeling pipeline and teacher diagnostics

The [mixed-label COCO experiment](../../docs/notes/coco-mixed-640.md) uses this pipeline to combine
human labels with detections on unlabeled images. Its [measurement record](coco-mixed-640.json)
lists the checkpoint hashes, paired AP changes and batch-one timings. Its
[overlap sensitivity record](coco-mixed-640-overlap-sensitivity.json) holds the post-hoc 4,969-image
`val2017` diagnostic on the archived A100 replay predictions, including the 31 excluded image IDs,
prediction digests, paired intervals and reproduction steps.

Distillation and pseudo-labeling scripts under `bench/distill/`:

- **Multi-model WBF pseudo-labeling pipeline** (`pseudo_label.py`, `wbf_ensemble.py`, `wbf_jsonl.py`,
  `make_pseudo_dataset.py`, plus unit tests): generates high-precision pseudo-labels for unlabeled images (such as COCO
  `unlabeled2017`) from one or more teacher checkpoints, fuses multi-teacher predictions (either `folo predict --json`
  JSONL streams or COCO results JSON) via Weighted Boxes Fusion with fail-closed `val2017` leakage checks, and exports
  merged YOLO or COCO training splits.
- **Legacy teacher-swap diagnostics** (`swap.py`, `nvs.py`): two CPU-only measurements that motivated the dense
  distillation of hill-climb 4 ([docs/notes/hill/r4-distill.md](../../docs/notes/hill/r4-distill.md)). Both read
  hill-climb 3's candidate dumps of val2017 (`cargo run -p folo-vision --example candidate_dump`, see
  [`../fusion/`](../fusion/)): the landed folo-n (`D:/folo-data/runs-hill3/fusion/dumps/land-val`, = folo-n-coco-v3)
  and folo-s-coco (`D:/folo-data/runs-hill3/fusion/dumps/s-val`), both at 640 px. The paths are constants at the top of
  each script; they import `coco.py`, `dump.py` and `post.py` from `../fusion/`. Packages: numpy, pycocotools.

| script | what it measures | output |
|---|---|---|
| [`swap.py`](swap.py) | At anchors that are candidates (class-max score > 0.001) in both dumps: the student's scores with the teacher's boxes, halfway boxes, the teacher's scores with the student's boxes; AP of each after the default post-processing (hard NMS 0.7, 300 detections); per-side DFL statistics | stdout, one `AP ...` line per configuration |
| [`nvs.py`](nvs.py) | Per non-crowd truth, each model's top-scoring same-class detection at IoU >= 0.5 ("primary"): recall, edge error and IoU by object size; AP with the other model's primary boxes or scores swapped in on the truths both find | stdout; `nvs_rows.npy` in the working directory |
| [`pseudo_label.py`](pseudo_label.py) | Runs batched high-AP `folo predict --json` (`--batch`, `--pyramid-sizes`, `--refine-pyramid`, `--tta-hflip`, `--refine-edges`, `--edge-max-area-frac`, `--score dfl-rank`, `--rank-table`, `--iou-alpha`, `--iou-rank-blend`) over an unlabeled image folder (e.g. COCO `unlabeled2017`) | streaming JSONL predictions + optional merged dataset |
| [`wbf_ensemble.py`](wbf_ensemble.py) | Multi-model Weighted Boxes Fusion (Solovyev et al.) over COCO results JSON or `folo predict --json` JSONL files (`--input-format {auto,coco,jsonl}`) with per-model weights, `--iou-thr`, `--skip-box-thr`, `--conf-type` (`avg`/`max`/`box_and_model_avg`), `--min-models` consensus filter, and optional fail-closed `val2017` leakage guard | atomically written fused COCO results JSON or JSONL + JSON summary stats on stdout |
| [`wbf_jsonl.py`](wbf_jsonl.py) | JSONL parsing, strict box/record validation, cross-mount unique-basename image reconciliation, fail-closed `val2017` leakage checks, and atomic JSONL writer shared by `wbf_ensemble.py` | helper module imported by `wbf_ensemble.py` |
| [`make_pseudo_dataset.py`](make_pseudo_dataset.py) | Converts `folo predict --json` JSONL or COCO results JSON + real `train2017` into a merged YOLO or COCO training split with `--min-conf`, `--min-active-conf`, `--per-class-conf`, `--class-topk`, optional `--soft-scores`, and [holdout checks](#checking-holdout-images-by-content) | YOLO (`data.yaml`, `images/train`, `labels/train`) or COCO (`annotations/instances_train.json`) + `pseudo_summary.json` |
| [`_shared.py`](_shared.py) | Shared stdlib-only `val2017` leakage guards, prediction format detection/loading, box/record validators, and CLI argument specs used across `bench/distill/` | Shared helper module |
| [`extract_vfm_dinov2.py`](extract_vfm_dinov2.py) | Extracts precomputed Apache-2.0 DINOv2-Large (`vit_large_patch14_reg4_dinov2.lvd142m`) dense spatial patch tokens into FOLO's `.fvfm` v1 format (direct full-frame resize for exact `(u, v)` alignment with `folo-data`, deterministic orthonormal channel projection, bilinear grid resize to `20×20` by default (shared by P3, P4, P5 and P5 patch affinity at every training resolution, or pass `--grid-h 37 --grid-w 37` to keep native patches at 518px), symmetric `i8` quantization, and fail-closed zero-`val2017` guard unless `--allow-val` is passed) | `<output>/meta.json` + `<output>/features.bin` (`.fvfm` v1 bank for `folo train --vfm-dir`) |
| [`convert_dinov2_backbone.py`](convert_dinov2_backbone.py) | Converts Apache-2.0 pretrained DINOv2 / ViT checkpoints (also through [`scripts/convert_backbone.py`](../../scripts/convert_backbone.py), which adds ConvNeXt and source checks) (`facebook/dinov2-small`, `facebook/dinov2-with-registers-small`, `facebook/dinov2-base`, `facebook/dinov2-with-registers-base`, `facebook/dinov2-with-registers-large`, `timm`, or local `.safetensors`/`.pth`) into a `.folo` weights file for `folo train --weights` with `--set v2_vit_backbone=dinov2_s\|dinov2_s_reg4\|dinov2_b\|dinov2_b_reg4\|dinov2_l_reg4\|vit_t` (FlexiViT bicubic pseudo-inverse `14×14 → 16×16` patch-embed resampling, bilinear `pos_embed` resizing to `40×40`, optional ImageNet `(x - mean) / std` folding into `patch_embed` for `[0, 1]` RGB FOLO inputs) | `<output>.folo` weights file ready for partial transfer into `folo2-*` ViT-STA runs |

## Objects365 human labels and COCO teachers

Use [super_teacher_tta.py](super_teacher_tta.py) once per Hugging Face teacher, then
[map_obj365_coco.py](map_obj365_coco.py) to fuse predictions per image and export scored COCO
annotations. Both use [teacher_data.py](teacher_data.py) for the COCO vocabulary and holdout checks.
The mapper also accepts a single fused WBF JSONL file, or just human annotations if you omit
`--predictions`. Use a separate destination for each run. Keep the original Objects365 annotations
outside the output split's `annotations/` directory.

Install `ijson` for large files. The teacher additionally needs Pillow, PyTorch, Transformers with
D-FINE and RT-DETRv2 support, huggingface_hub and safetensors. The runner verifies the Hub card's
`apache-2.0` license field and pins processor and weights to the same resolved commit. See
[D-FINE-X](https://huggingface.co/ustc-community/dfine-xlarge-obj2coco) and
[RT-DETRv2 R101](https://huggingface.co/PekingU/rtdetr_v2_r101vd). Use `--revision` to repeat a
specific run. Check dataset and third-party prediction rights separately.

```bash
# The image root contains the relative paths in the source annotations, including patch folders.
source_args=(--annotations raw/zhiyuan_objv2_train.json --images-root o365/images/train
  --val-ann coco/annotations/instances_val2017.json --dev-ann splits/dev1024.json
  --exclude-holdouts)
python bench/distill/super_teacher_tta.py "${source_args[@]}" \
  --model ustc-community/dfine-xlarge-obj2coco --sizes 800 --output dfine.jsonl
python bench/distill/super_teacher_tta.py "${source_args[@]}" \
  --model PekingU/rtdetr_v2_r101vd --sizes 640 800 --output rtdetr.jsonl
python bench/distill/map_obj365_coco.py "${source_args[@]}" \
  --predictions dfine.jsonl rtdetr.jsonl --min-models 2 \
  --min-score 0.15 --pseudo-ignore-below 0.30 --output o365/annotations/instances_train.json
```

- Both holdouts are mandatory COCO manifests with unique IDs and filenames, 5,000 validation
  images and 1,024 development images. Supply the actual trusted manifests. The scripts check
  completeness by count and uniqueness. They cannot authenticate a replacement manifest.
  Any source ID collision, even across datasets, numeric stem, case-insensitive stem or holdout
  directory match aborts by default. `--exclude-holdouts` drops those images in both stages and
  reports the count. Malformed manifests and unexpected prediction images always abort.
- Before loading weights or opening the output stream, the runner checks the entire source inventory
  and stores approved paths and image metadata in a temporary file beside the output. Both stages
  count absent files from [MMDetection's three known Objects365 v2 omissions](https://github.com/open-mmlab/mmdetection/blob/main/mmdet/datasets/objects365.py#L10-L15)
  as `skipped_known_missing`. They use the files if present. Other missing source files abort the run.
- For renamed, re-encoded, or EXIF-retagged copies, pass
  `--dedup rgb --val-root coco/val2017 --dev-root splits/dev1024` to **both** stages
  (`super_teacher_tta.py` and `map_obj365_coco.py`) so teacher generation drops matches before
  inference and the merge stage enforces the same holdout set. `--dedup rgb` is recommended whenever
  source images may be re-encoded, metadata-altered, or stored in a different format with identical
  decoded pixels: it requires Pillow, decodes each image once, indexes and compares **both** raw
  decoded RGB pixels and JPEG EXIF-oriented RGB pixels (dimensions and SHA-256), and verifies that
  every listed holdout is readable and decodable. Checking both raw and JPEG-oriented views closes
  EXIF-retagging bypasses because `super_teacher_tta.py` decodes raw pixels without EXIF rotation
  while `folo-data` applies JPEG EXIF orientation (`make_pseudo_dataset.py --forbidden-content-mode rgb`
  keeps its existing JPEG-oriented exact RGB check). `--dedup rgb` is scoped strictly to exact
  decoded RGB matches (raw or JPEG-oriented) and does not catch lossy re-compression, crops, resizes,
  or pixel edits. `--dedup sha256` checks exact raw file bytes only (no Pillow required, but misses
  different-bytes copies with identical decoded pixels). `--dedup dhash` checks exact file bytes
  plus perceptual similarity with Pillow (64-bit difference hash, Hamming distance at most four), a
  heuristic that can miss edits and flag visually similar images. Without `--dedup`, only metadata is
  compared. Every listed holdout must be readable whenever `--dedup` is enabled.
- Each scale runs the original and horizontal flip unless you pass `--no-hflip`. The runner
  converts boxes to original pixel coordinates and fuses views within a teacher. Each model
  contributes one JSONL record per eligible image, including empty predictions. To add a FOLO
  teacher, supply a corresponding `folo predict --json` stream with the same unique basenames,
  dimensions and dense COCO class order. Both fusion stages use WBF with `box_and_model_avg`
  so duplicate queries from one view or model count only once toward consensus. The mapper indexes
  the join on disk beside the output, so allow space for the inputs.
- The [mapping table](map_obj365_coco.py) matches category names against the
  [Objects365 v1 and v2 inventories](https://github.com/open-mmlab/mmdetection/blob/main/mmdet/datasets/objects365.py).
  It maps exact names and listed aliases or subtypes to sparse COCO category IDs. Broader labels
  such as `Stuffed Toy`, `Traffic Sign` and `Other Balls` are left unmapped. `Luggage` maps to
  `suitcase` only in inventories without a separate `Suitcase` category. Boxes with no area after
  clipping count as `dropped_degenerate`. Non-finite coordinates still abort. Non-crowd human boxes receive
  `score=1.0` and own their entire class on that image. Teachers fill only missing classes.
  The mapper retains scores from 0.15 through 1.0 and drops images with no active supervision.
  Train with `--set loss.pseudo_weight_gamma=1 --set loss.pseudo_ignore_below=0.30` to weight
  positives by their scores and mask uncertain boxes below 0.30. Match the export threshold.

### Batched GPU inference and restart

Using the same `source_args` above, start a CUDA run with four views per image. Reduce
`--batch-size` if the largest scale exceeds the GPU's memory.

```bash
python bench/distill/super_teacher_tta.py "${source_args[@]}" \
  --model ustc-community/dfine-xlarge-obj2coco --sizes 640 800 --hflip \
  --device cuda --dtype bf16 --batch-size 16 --workers 4 \
  --resume --checkpoint-every 50 --progress-every 1000 --output dfine-fast.jsonl
```

- Each forward processes up to `--batch-size` images at one scale and orientation (default 1).
  `--dtype` defaults to `fp32`. CUDA also accepts `fp16` and `bf16` on supported devices.
  Use `--dtype fp16` on a T4 or other Turing GPU. The runner checks CUDA and BF16 support before
  scanning the split. It copies each batch's logits and boxes to the CPU in FP32 and rejects
  non-finite values before thresholding. Changing precision or batch size can change detections
  near thresholds.
- `--workers` defaults to 0 for inline RGB decoding. Each worker can prefetch one batch.
  Results keep annotation order even when decoding finishes out of order. `--progress-every N`
  reports progress, throughput and ETA on stderr every N new images (0 disables it).
  The JSON summary on stdout includes reused images and boxes.
- For M jobs, give each a distinct output and `--num-shards M --shard-index I` with I from 0
  through M−1 (defaults 1 and 0 respectively). Every job validates the entire split.
  Eligible image number `i`, counting from zero after exclusions, goes to job `i % M`.
  Concatenate all completed shards for one teacher before passing its JSONL to the mapper.
- Without `--resume`, a failed run leaves the previous output intact and saves no new progress.
  With `--resume`, rerun the same command after an interruption. Keep the output and its sibling
  SQLite checkpoint (`dfine-fast.jsonl.part` here) together on persistent storage that supports
  SQLite locking and atomic replacement. Only one process should write each output. New predictions
  commit every `--checkpoint-every` batches (default 50) and after the last batch. An interruption
  can cost the uncommitted batches. The runner atomically publishes the complete JSONL in shard
  order after inference finishes. A successful export removes any sibling checkpoint, including
  a stale one from an earlier interrupted run. Reserve the `.part` path for this purpose and
  allow disk space for the inventory, saved predictions and new output.
- Resume validates existing predictions against the approved shard, including IDs, paths,
  dimensions and boxes. Malformed lines, duplicate IDs and holdout matches abort.
  Checkpoints retain the resolved model revision and require the same resolved `--images-root`
  and `--annotations` paths. Keep the input files unchanged. A standalone JSONL has no model or
  settings history, so use a dedicated output per teacher and configuration and pin `--revision`
  across jobs.

Run the offline tests with `python -m unittest discover -s bench/distill`.

## Multi-model WBF pseudo-labeling

To generate high-precision pseudo-labels for COCO `unlabeled2017` from multiple teacher checkpoints (for example `folo2-x`, `folo2-l`, and `folo2-s`), you can use either the **native JSONL pipeline** (no COCO test-split wrapper required) or the **COCO `folo val --save-json` pipeline**.

### Checking holdout images by content

IDs and filenames can miss duplicates. For example, COCO `unlabeled2017/000000303819.jpg` matches
`val2017/000000521259.jpg` byte for byte. The files `unlabeled2017/000000072298.jpg` and
`train2017/000000351991.jpg` differ in bytes but decode to identical RGB pixels.

Add these options to either dataset export below or to `pseudo_label.py --dataset-out`. Use a separate
directory containing just the held-out development images alongside the validation directory.

```bash
--forbidden-content-dir datasets/coco/val2017 datasets/coco/dev_holdout \
--forbidden-content-mode rgb --exclude-val
```

Each directory is scanned recursively and must contain images. The default `bytes` mode uses streaming
SHA-256. The optional `rgb` mode (recommended whenever images may be re-encoded or metadata-altered)
requires Pillow and compares dimensions and SHA-256 of decoded RGB pixels after JPEG EXIF orientation.
Keep `--val-annotations` for ID and stem checks. Without a content directory,
the exporter skips content checks. With content checks enabled, `pseudo_label.py` verifies the source,
training and holdout directories and checks for Pillow in RGB mode before inference, including on `--dry-run`.

Relative paths use the supplied image root. When run outside that root, the exporter also accepts
JSONL paths that already point into it. For relocated datasets, it can match the root name in the saved path.
For example, `old/coco/unlabeled2017/day/a.jpg` with `--unlabeled-dir /data/unlabeled2017` maps to
`/data/unlabeled2017/day/a.jpg`. If that image is missing, a top-level `a.jpg` cannot replace it.

Even with `--link-mode none`, supply readable sources, including `--train-images-dir` for real training
annotations and `--unlabeled-dir` for relative COCO filenames. Missing sources and real training matches
abort before the exporter replaces any dataset files. Pseudo-label matches also abort unless you pass
`--exclude-val`. In `pseudo_summary.json`, `val_overlap_found` counts excluded images once, with ID and
path checks first. `val_content_overlap_found` and `val_content_overlaps` report additional matches by content.

### Native JSONL workflow (`pseudo_label.py` → `wbf_ensemble.py` → `make_pseudo_dataset.py`)

`pseudo_label.py` drives `folo predict --json` directly over an unlabeled image folder (supporting 8-view pyramid TTA, `--rank-table` with `--score dfl-rank`, and single-scale `--refine-edges --edge-max-area-frac`). `wbf_ensemble.py` auto-detects `folo predict --json` JSONL inputs (`--input-format auto`, or explicit `--input-format jsonl`), matches images across teachers by canonical exact path or unique basename (failing closed on duplicate basenames within one teacher or mismatched dimensions across teachers), preserves class `name` metadata, and emits one deterministic sorted `{"event": "prediction", ...}` line per non-excluded image (including empty-box images so `make_pseudo_dataset.py` tracks `dropped_empty` accurately):

```bash
# 1. Stream 8-view pyramid TTA JSONL per teacher (add --rank-table FILE with --score dfl-rank,
#    or for single-scale runs use --refine-edges --edge-max-area-frac 0.30 instead of --pyramid-sizes)
python bench/distill/pseudo_label.py \
  --model folo2-x.folo --source datasets/coco/unlabeled2017 \
  --pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid \
  --predict-conf 0.05 --iou-alpha 0.0 --half \
  --out-jsonl runs/pseudo/folo2_x.jsonl

python bench/distill/pseudo_label.py \
  --model folo2-l.folo --source datasets/coco/unlabeled2017 \
  --pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid \
  --predict-conf 0.05 --iou-alpha 0.0 --half \
  --out-jsonl runs/pseudo/folo2_l.jsonl

python bench/distill/pseudo_label.py \
  --model folo2-s.folo --source datasets/coco/unlabeled2017 \
  --pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid \
  --predict-conf 0.05 --iou-alpha 0.0 --half \
  --out-jsonl runs/pseudo/folo2_s.jsonl

# 2. Fuse teacher JSONL streams directly with Weighted Boxes Fusion (auto-detected JSONL)
python bench/distill/wbf_ensemble.py \
  --inputs runs/pseudo/folo2_x.jsonl runs/pseudo/folo2_l.jsonl runs/pseudo/folo2_s.jsonl \
  --weights 1.5,1.2,1.0 \
  --iou-thr 0.55 \
  --skip-box-thr 0.05 \
  --conf-type avg \
  --min-models 2 \
  --val-annotations datasets/coco/annotations/instances_val2017.json \
  --output runs/pseudo/unlabeled2017_wbf.jsonl

# 3. Build the merged train2017 + unlabeled2017 pseudo-label split straight from the fused JSONL.
#    For dual-threshold SSOD with `folo train --set loss.pseudo_ignore_below=0.30`, lower
#    `--min-conf 0.10` and add `--min-active-conf 0.30` (requires `--soft-scores`): unlabeled
#    images without any box >= 0.30 are dropped (`dropped_no_active`), while borderline boxes in
#    [0.10, 0.30) on retained images are exported with their soft scores as ignore masks.
python bench/distill/make_pseudo_dataset.py \
  --predictions runs/pseudo/unlabeled2017_wbf.jsonl \
  --unlabeled-dir datasets/coco/unlabeled2017 \
  --train-annotations datasets/coco/annotations/instances_train2017.json \
  --train-images-dir datasets/coco/train2017 \
  --val-annotations datasets/coco/annotations/instances_val2017.json \
  --min-conf 0.45 \
  --soft-scores \
  --output datasets/coco_pseudo_wbf
```

### COCO `folo val --save-json` workflow

1. Prepare a COCO-layout folder (e.g. `datasets/coco_unlabeled/`) for `folo val --split test --save-json`: link or mount `datasets/coco/unlabeled2017` at `datasets/coco_unlabeled/test`, and write `datasets/coco_unlabeled/annotations/instances_test.json` combining `images` from `image_info_unlabeled2017.json`, `"annotations": []`, and `categories` from `instances_train2017.json`.
2. Run 8-view pyramid horizontal-flip TTA (`4 scales × 2 flips`, or omit `--tta-hflip` for 4-view pyramid TTA) per teacher, fuse the COCO results JSON files with [`wbf_ensemble.py`](wbf_ensemble.py), and export the merged training split with [`make_pseudo_dataset.py`](make_pseudo_dataset.py):

```bash
# 1. Export 8-view pyramid TTA (4 scales × 2 flips) COCO results JSON per teacher on the prepared test split
folo val --model folo2-x.folo --data datasets/coco_unlabeled --split test \
  --pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid --conf 0.05 \
  --save-json runs/pseudo/folo2_x.json

folo val --model folo2-l.folo --data datasets/coco_unlabeled --split test \
  --pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid --conf 0.05 \
  --save-json runs/pseudo/folo2_l.json

folo val --model folo2-s.folo --data datasets/coco_unlabeled --split test \
  --pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid --conf 0.05 \
  --save-json runs/pseudo/folo2_s.json

# 2. Fuse teacher predictions with Weighted Boxes Fusion (dropping single-model hallucinations)
python bench/distill/wbf_ensemble.py \
  --inputs runs/pseudo/folo2_x.json runs/pseudo/folo2_l.json runs/pseudo/folo2_s.json \
  --weights 1.5,1.2,1.0 \
  --iou-thr 0.55 \
  --skip-box-thr 0.05 \
  --conf-type avg \
  --min-models 2 \
  --val-annotations datasets/coco/annotations/instances_val2017.json \
  --output runs/pseudo/unlabeled2017_wbf.json

# 3. Build the merged train2017 + unlabeled2017 pseudo-label training split
python bench/distill/make_pseudo_dataset.py \
  --predictions runs/pseudo/unlabeled2017_wbf.json \
  --unlabeled-info datasets/coco/annotations/image_info_unlabeled2017.json \
  --unlabeled-dir datasets/coco/unlabeled2017 \
  --train-annotations datasets/coco/annotations/instances_train2017.json \
  --train-images-dir datasets/coco/train2017 \
  --val-annotations datasets/coco/annotations/instances_val2017.json \
  --min-conf 0.45 \
  --soft-scores \
  --output datasets/coco_pseudo_wbf
```

`wbf_ensemble.py` uses pure Python with an automatic NumPy fast path when NumPy is installed, rejects mixed COCO/JSONL inputs and malformed boxes (non-finite coordinates/scores, out-of-range scores, inverted JSONL boxes with `x2 < x1` or `y2 < y1`, or COCO boxes with `w <= 0` / `h <= 0`), drops finite zero-area letterbox-clipped JSONL boxes (`x1 == x2` or `y1 == y2`, counted in `skipped_zero_area_boxes`) before clustering while keeping the image record and `val2017` leakage checks intact, shares the exact same WBF clustering math between COCO JSON and JSONL inputs, and writes `--output` atomically. Under `--conf-type avg`, cluster scores apply WBF's box-count correction `(sum(w_i * s_i) / num_boxes) * min(num_models, num_boxes) / sum(all_weights)`; `--conf-type box_and_model_avg` averages box scores weighted strictly by distinct participating models; `--conf-type max` computes `max(w_i * s_i) / max(all_weights)`.

Run tests with `python -m unittest discover -s bench/distill -p "test_*.py" -v` (covers `pseudo_label.py`, `wbf_ensemble.py`, `wbf_jsonl.py`, `make_pseudo_dataset.py`, `extract_vfm_dinov2.py`, and `convert_dinov2_backbone.py`, no GPU or `torch` required). Install Pillow to include decoded RGB checks.
The COCO and JSONL tests use [pseudo_fixtures.py](pseudo_fixtures.py) to run the same three teachers' predictions through fusion and both dataset exporters.

Run from the repository root, e.g. `python bench/distill/swap.py > swap.log` with numpy and pycocotools importable.
The logs behind the notebook's numbers are `D:/folo-build/hill4/counsel-a-swap.log` and
`D:/folo-build/hill4/counsel-b/nvs.log` (the counsel reports of hill-climb 4, run with the scripts' original paths,
which pointed at the same `fusion/` modules in the counsels' worktrees of origin/main 1436ad68).
