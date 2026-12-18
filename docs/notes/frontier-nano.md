# Frontier Nano detector evaluation on real COCO

End-to-end dogfooding, parameter/latency profiling, and real COCO `train2017` / `val2017` (`pycocotools`)
verification of FOLO's full frontier Nano detector stack on a Google Colab Tesla T4 GPU:

- Architecture: `folo2-n` + `v2_plus=true` + `v2_iou_head=true` + `v2_fdr_loops=1` (and `2`) + `v2_mhc_neck=true`
- Losses & assigner: `loss.golsd_weight=0.5` (GO-LSD), `loss.tal.stal_min_px=16.0` (STAL), plus the unified `folo2-*`
  recipe (`RPIoU`, `dfl_ot_weight=0.25`, `cautious_wd`, `auto` rule 6)
- Optimizer: `musgd.normuon_beta2=0.95` ([NorMuon](normuon.md)) + `musgd.cautious=true` (Cautious MuSGD)
- Distillation: zero-adapter Box + Cls CrossKD (`distill.cross_kd_gain=0.5`) from a frozen `folo2-s` (`spec: 3`,
  `c_box=32, c_cls=64`) teacher
- Post-processing: `BoxFusion::W2` (exact 2-Wasserstein Gaussian box barycenter) vs `BoxFusion::Sebf`

## Environment & revision metadata

| Field | Value |
|---|---|
| Base commit | `a8189642d` (`main`) |
| Build profile | `cargo build --profile fast -p folo-cli --bin folo` (Rust stable, edition 2024, `opt-level = 3`) |
| Runtime | Google Colab (`folo-transfer-2316`), Linux `6.6.159+`, Ubuntu 24.04 (`x86_64`, AVX2, 2 vCPU, 12.7 GiB RAM) |
| GPU | NVIDIA Tesla T4 (15.0 GiB), Vulkan backend (`FOLO_GPU_BACKEND=vulkan`), driver `NVIDIA 580.82.07`, `shader-f16: yes`, `tensor cores (f16): on` (`FOLO_GPU_TENSOR_CORES=1`), AMP supported |
| Evaluator | Official `pycocotools` (`COCOeval`, bbox) cross-checked against `folo val --coco` (`0.0000` AP discrepancy across every run) |
| Checkpoints | `/content/selected/folo-n.folo` (`2,358,736` fused params), `/content/selected/folo-s.folo` (`folo2-s` spec 3, `8,113,552` fused params), `/content/target-size/training/teacher.folo` (unpacked F32 `folo2-s` spec 3, `val mAP@50:95 = 0.4251`) |

## Experiment 1 — Full COCO `val2017` (5,000 images): `BoxFusion::W2` vs `SEBF`

Protocol: square `640 × 640`, FP32, `--device gpu:0 --batch 16 --workers 2 --conf 0.001 --max-det 300 --score dfl-rank --coco --save-json <out.json>`, scored with `pycocotools` (`COCOeval`, bbox) against `instances_val2017.json` (5,000 images, 36,781 annotations, 80 classes).

```bash
folo --json val \
  --model /content/selected/folo-n.folo \
  --data /content/eval --split val \
  --imgsz 640 --device gpu:0 --batch 16 --workers 2 \
  --conf 0.001 --max-det 300 --score dfl-rank \
  --fusion w2 --iou 0.78 --coco --save-json out.json
```

### `folo-n` (`2,358,736` fused params)

| Fusion | `--iou` | `--refine-edges` | `AP` | `AP50` | `AP75` | `AP_s` | `AP_m` | `AP_l` | `AR100` | `val` wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sebf` (baseline) | `0.78` | off | **0.3866** | 0.5519 | 0.4187 | **0.1939** | **0.4179** | **0.5609** | **0.5985** | 40.11 s |
| `w2` | `0.78` | off | 0.3860 | 0.5520 | **0.4190** | 0.1936 | 0.4176 | 0.5596 | 0.5969 | 33.28 s |
| `w2` | `0.75` | off | 0.3858 | 0.5527 | 0.4185 | 0.1937 | 0.4170 | 0.5593 | 0.5938 | 32.44 s |
| `w2` | `0.70` | off | 0.3853 | **0.5530** | 0.4170 | 0.1930 | 0.4165 | 0.5588 | 0.5885 | 31.76 s |
| `sebf` | `0.78` | **on** | **0.3889** | 0.5524 | 0.4205 | **0.1978** | **0.4191** | **0.5609** | **0.6015** | 37.56 s |
| `w2` | `0.78` | **on** | 0.3886 | **0.5526** | **0.4209** | 0.1974 | **0.4191** | 0.5603 | 0.6002 | 38.87 s |

### `folo-s` (`folo2-s`, `8,113,552` fused params)

| Fusion | `--iou` | `AP` | `AP50` | `AP75` | `AP_s` | `AP_m` | `AP_l` | `AR100` | `val` wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sebf` (baseline) | `0.78` | **0.4356** | 0.6096 | 0.4745 | **0.2474** | **0.4767** | **0.5947** | **0.6393** | 58.12 s |
| `w2` | `0.78` | 0.4353 | 0.6101 | **0.4746** | 0.2472 | 0.4762 | 0.5943 | 0.6382 | 56.61 s |
| `w2` | `0.75` | 0.4348 | 0.6111 | 0.4732 | 0.2465 | 0.4759 | 0.5934 | 0.6346 | 58.26 s |
| `w2` | `0.70` | 0.4339 | **0.6115** | 0.4709 | 0.2459 | 0.4746 | 0.5922 | 0.6290 | 56.21 s |

### Findings from Experiment 1

- **Exact `pycocotools` parity:** FOLO's built-in `folo val --coco` matched official `pycocotools` (`COCOeval`) to
  `0.0000` AP across all 10 full 5,000-image runs.
- **`W2` vs `SEBF` at matched `--iou 0.78`:** `BoxFusion::W2` slightly improves both `AP50` and `AP75` across both
  model families (`folo-n`: `+0.0001 AP50`, `+0.0003 AP75`; `folo-n + refine-edges`: `+0.0002 AP50`, `+0.0004 AP75`;
  `folo-s`: `+0.0005 AP50`, `+0.0001 AP75`), while trailing `SEBF` by `-0.0003` to `-0.0006` on strict `AP@[0.50:0.95]`
  (where `SEBF`'s 1-step Student-t IRLS downweights high-IoU edge outliers and where `dfl-rank` was fitted on
  `SEBF @ 0.78`, see [rank-decoder.md](rank-decoder.md)).
- **IoU sweep:** lowering `--iou` from `0.78 → 0.75 → 0.70` monotonically raises `AP50` (`+0.0011` on `folo-n`,
  `+0.0019` on `folo-s`) at the cost of `AR100` (`−0.010`) and overall `AP` (`−0.0007` to `−0.0014`).
- **Edge refinement synergy:** adding `--refine-edges` ([box-edges.md](box-edges.md)) lifts `folo-n + W2 @ 0.78` by
  `+0.0026 AP` (`0.3860 → 0.3886`, closing the gap to `SEBF + refine-edges` at `0.3889` to `0.0003 AP` while holding
  `+0.0004 AP75`).

## Experiment 2 — Exact Fused Parameters & Tesla T4 Vulkan Latency

All models use `nc = 80`, square `640 × 640`, `eval()` mode, `fuse()`, `set_forward_plans(true)`, and
`FOLO_GPU_TENSOR_CORES=1` (`coop_f16 = true`). Models rotate starting position across 8 interleaved rounds to cancel
GPU clock/thermal drift (25 warm-up calls per model before timing).

### Exact parameter counts (`nc = 80`)

| Model | Config | Unfused params | Fused params | Δ vs `yolo26n` (`2,408,932`) |
|---|---|---:|---:|---:|
| `folo2-n` (baseline) | `plus=false, iou_head=false, fdr_loops=0, mhc_neck=false` | 2,576,032 | **1,980,992** | −427,940 |
| **`folo2-n-plus` (`fdr=1`)** | `plus=true, iou_head=true, fdr_loops=1, mhc_neck=true` | 3,001,805 | **2,234,093** | **−174,839** |
| `folo2-n-plus` (`fdr=2`) | `plus=true, iou_head=true, fdr_loops=2, mhc_neck=true` | 3,001,869 | **2,234,157** | −174,775 |
| `folo-n` (published v1) | `/content/selected/folo-n.folo` | — | 2,358,736 | −50,196 |
| `yolo26n` (reference) | Published baseline ([colab-detection.md](colab-detection.md)) | — | 2,408,932 | 0 |
| `folo-s` (published v2) | `/content/selected/folo-s.folo` (`folo2-s` spec 3) | — | 8,113,552 | +5,704,620 |

Adding the second weight-shared Looped-FDR refinement pass (`fdr_loops=1 → 2`) adds only **64 parameters** (one
`FdrStepFilm` scale+shift vector) while keeping the full frontier Nano `174,839` fused parameters below `yolo26n` and
`124,643` fused parameters below published `folo-n`.

### Pure GPU forward latency (`model.forward(&x)` + `synchronize`, weight-independent)

Interleaved 8 rounds × 32 calls (256 timed calls) at batch 1; 8 rounds × 16 batches (128 timed batches) at batch 8.
Numbers are pooled medians (`ms/batch` and `ms/img`) and mean throughput (`img/s`).

| Model | FP16 TC b1 (`ms/img`) | FP16 TC b8 (`ms/batch` / `ms/img`) | FP16 TC b8 (`img/s`) | FP32 b1 (`ms/img`) | FP32 b8 (`ms/batch` / `ms/img`) | FP32 b8 (`img/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `folo2-n` (baseline) | **2.38** | **10.72** / **1.34** | **746.3** | **4.30** | **28.86** / **3.61** | **277.0** |
| `folo-n` (published) | 2.78 | 11.50 / 1.44 | 697.4 | 4.36 | 32.73 / 4.09 | 243.9 |
| **`folo2-n-plus` (`fdr=1`)** | **3.60** | **15.83** / **1.98** | **504.2** | **5.45** | **36.38** / **4.55** | **219.7** |
| `folo2-n-plus` (`fdr=2`) | 4.24 | 19.14 / 2.39 | 417.9 | 6.07 | 40.23 / 5.03 | 198.9 |

### End-to-end `Predictor::predict_batch` latency (decoded RGB → host boxes)

Protocol matches [colab-detection.md](colab-detection.md): 64 COCO `val2017` JPEGs drawn with
`random.Random(2316).sample` and decoded outside the timer, square `640 × 640`, `conf = 0.25`, `iou = 0.78`,
`max_det = 300`, 25 warm-ups, 8 interleaved rounds (512 calls at batch 1; 64 batches at batch 8). Note that the
`folo2-n*` rows use freshly initialized weights (sparse post-NMS boxes at `conf = 0.25`), whereas `folo-n` runs on
published COCO weights; use the pure-forward table above for strict weight-independent GPU compute comparisons.

| Model & Fusion | FP16 TC b1 (`ms/img`) | FP16 TC b8 (`ms/batch` / `ms/img`) | FP32 b1 (`ms/img`) | FP32 b8 (`ms/batch` / `ms/img`) |
|---|---:|---:|---:|---:|
| `folo2-n` (`w2` + `dfl-rank`) | **2.71** | **11.71** / **1.46** | **4.66** | **27.95** / **3.49** |
| `folo-n` (`sebf` + `dfl-rank`, current build) | 3.42 | 13.54 / 1.69 | 4.89 | 33.77 / 4.22 |
| `folo-n` (`w2` + `dfl-rank`, current build) | 3.42 | 13.56 / 1.70 | 4.86 | 33.42 / 4.18 |
| **`folo2-n-plus` `fdr=1`** (`w2` + `dfl-rank`) | **3.95** | **17.65** / **2.21** | **6.07** | **40.08** / **5.01** |
| `folo2-n-plus` `fdr=2` (`w2` + `dfl-rank`) | 4.62 | 21.08 / 2.64 | 6.70 | 43.77 / 5.47 |
| `folo-n` (published Dec 2026, [colab-detection.md](colab-detection.md)) | 3.76 | 14.74 / 1.84 | 5.01 | 34.38 / 4.30 |
| `yolo26n` NMS (PyTorch CUDA, [colab-detection.md](colab-detection.md)) | 23.07 | 43.93 / 5.49 | 27.09 | 48.77 / 6.10 |

- **`BoxFusion::W2` vs `SEBF` latency overhead on live `folo-n` detections:** `3.423 ms` vs `3.419 ms` at FP16 TC b1
  (`+0.004 ms`, noise-level) and `4.862 ms` vs `4.891 ms` at FP32 b1 (`−0.029 ms`).
- **Frontier `folo2-n-plus` (`fdr=1`)** runs end-to-end at **`3.95 ms`** on Tesla T4 FP16 TC (**5.8× faster than
  `yolo26n`'s `23.07 ms`** and within `0.19 ms` of the December 2026 published `folo-n` at `3.76 ms`), while the second
  FDR loop (`fdr=2`) costs `+0.64 ms` pure forward (`+0.66 ms` E2E) at batch 1 FP16 TC (`4.62 ms` E2E, still **5.0×
  faster than `yolo26n`**).

## Experiment 3 — Controlled Equal-Budget Real COCO `train2017` → `val2017` A/B

### Deterministic dataset & equal-budget setup

From `instances_train2017.json`, we filtered images with at least one non-crowd positive-area box (sorted by image ID)
and sampled with `random.Random(2316)`:

- **Train split:** `2,048` images (`14,487` annotations, sorted image-ID SHA-256 `a88cb266d75b48484b3e232188cd9b96a62019a9848d6b00d98e231bb3f58108`)
- **In-training selection split:** `256` disjoint `train2017` images (`1,947` annotations, SHA-256 `96d996d355d3ee9c2215009dd50c8f93c50b26ef7a1d2c1b1ebe7ed5ddca621b`) — zero `val2017` leakage during training
- **Final test set:** full **5,000-image COCO `val2017`** (`instances_val2017.json`, scored with `pycocotools`)
- **Shared budget:** `--epochs 12 --warmup-epochs 2.0 --close-mosaic 2 --seed 2316 --imgsz 640 --batch 16 --amp --device gpu:0 --workers 2` (`128` batches/epoch, `nbs=64` → `32` optimizer steps/epoch, `384` total optimizer steps; `auto` rule 6 → `MuSGD lr0=0.012, momentum=0.937`)

### Commands

**Arm A (Control — `folo2-n` unified recipe on `main`):**

```bash
folo --json train \
  --data coco_sub2048 --format coco --arch folo2-n \
  --epochs 12 --warmup-epochs 2.0 --close-mosaic 2 \
  --seed 2316 --imgsz 640 --batch 16 --amp --device gpu:0 --workers 2
```

**Arm B (Full Frontier `folo2-n-plus` + zero-adapter `CrossKD`):**

```bash
folo --json train \
  --data coco_sub2048 --format coco --arch folo2-n \
  --epochs 12 --warmup-epochs 2.0 --close-mosaic 2 \
  --seed 2316 --imgsz 640 --batch 16 --amp --device gpu:0 --workers 2 \
  --set v2_plus=true \
  --set v2_iou_head=true \
  --set v2_fdr_loops=1 \
  --set v2_mhc_neck=true \
  --set loss.golsd_weight=0.5 \
  --set loss.tal.stal_min_px=16.0 \
  --set musgd.normuon_beta2=0.95 \
  --set musgd.cautious=true \
  --teacher /content/target-size/training/teacher.folo \
  --set distill.cross_kd_gain=0.5
```

### Training stability, throughput, and peak VRAM

| Arm | Unfused params | Wall time (12 ep) | Overall throughput | Peak VRAM (T4) | AMP overflows (ep 1 / ep 2–12) | Non-finite batches | Held-out 256-img ep-12 `mAP@50:95` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm A (`folo2-n` Control) | 2,576,032 | 474.7 s | 51.8 img/s | 5,223 MiB | 4 / 0 (`scale = 4096`) | 0 / 1,536 | 0.0184 |
| **Arm B (Full Frontier + CrossKD)** | 3,001,805 | 869.0 s | 28.3 img/s | 7,534 MiB | 7 / 0 (`scale = 512`) | 0 / 1,536 | **0.0298** (`+62.0%`) |

Arm B surpassed Arm A's entire 12-epoch held-out `mAP@50:95` (`0.0184`) by **epoch 7** (`0.0198`), with zero non-finite
batches and zero AMP overflows after epoch 1 batch 36.

### Full 5,000-image COCO `val2017` results (`pycocotools`, `best.folo`)

Evaluated at `--imgsz 640 --device gpu:0 --batch 16 --workers 2 --conf 0.001 --max-det 300 --iou 0.78`:

| Arm | Eval (`--score` / `--fusion`) | `AP` | `AP50` | `AP75` | `AP_s` | `AP_m` | `AP_l` | `AR100` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Arm A (`folo2-n` Control) | `none` / `sebf` | 0.0098 | 0.0210 | 0.0080 | 0.0047 | 0.0100 | 0.0147 | 0.1252 |
| Arm A (`folo2-n` Control) | `none` / `w2` | 0.0098 | 0.0209 | 0.0079 | 0.0048 | 0.0100 | 0.0147 | 0.1254 |
| Arm A (`folo2-n` Control) | `dfl-rank` / `w2` | 0.0126 | 0.0282 | 0.0094 | 0.0052 | 0.0123 | 0.0194 | 0.1256 |
| **Arm B (Full Frontier + CrossKD)** | `none` / `sebf` | **0.0232** | **0.0447** | **0.0209** | **0.0102** | **0.0298** | **0.0337** | **0.1847** |
| **Arm B (Full Frontier + CrossKD)** | `none` / `w2` | **0.0232** | **0.0449** | **0.0207** | **0.0103** | **0.0296** | **0.0335** | **0.1839** |
| **Arm B (Full Frontier + CrossKD)** | `dfl-rank` / `w2` | **0.0289** | **0.0596** | **0.0240** | **0.0125** | **0.0340** | **0.0436** | **0.1842** |

- **Equal-budget COCO `val2017` gain:** Arm B outperforms Arm A by **2.37× `AP`** (`0.0232` vs `0.0098`, `none + w2`),
  **2.29× `AP`** (`0.0289` vs `0.0126`, `dfl-rank + w2`), **2.40× `AP_s`** (`0.0125` vs `0.0052`), **2.76× `AP_m`**
  (`0.0340` vs `0.0123`), **2.25× `AP_l`** (`0.0436` vs `0.0194`), and **`+0.0586 AR100`** (`0.1842` vs `0.1256`).
- On the freshly trained `folo2-n-plus` model, `BoxFusion::W2` matched `SEBF` exactly on `AP` (`0.0232` vs `0.0232`)
  while edging ahead on `AP50` (`0.0449` vs `0.0447`) and `AP_s` (`0.0103` vs `0.0102`).

## Dogfooding Finding & Fix: GPU Validation Path for `v2_iou_head=true`

Running Experiment 3's full 5,000-image `val2017` evaluation exposed a missing GPU fast path in
`crates/folo-vision/src/val/mod.rs` for `v2_iou_head=true` models:

- **Finding:** whenever `det_out.iou_raw` was `Some`, GPU validation unconditionally bypassed `Outputs::Pairs`
  (`folo_gpu::detect::multi_label_candidates`) and fell back to `Outputs::DeviceIou`, downloading the full dense
  `[B, A, 4 + nc]` tensor (~14.1 GB across 5,000 COCO images) to host and running `fuse_cls_iou_scores`
  single-threaded before dense host NMS.
- **Fix:**
  - Added `fuse_decoded_iou_ca` in `crates/folo-vision/src/model/v2/iou.rs` to fuse
    `sqrt(p_cls * sigmoid(iou_raw))` directly on device into `[B, 4 + nc, A]` for `DEFAULT_IOU_FUSION_ALPHA` (`0.5`).
  - Wired `fuse_decoded_iou_ca` into `Outputs::Pairs` in `crates/folo-vision/src/val/mod.rs` (guarded with the same
    precision/threshold invariants as `HeadOutputV2::gpu_iou_candidates_apply`: `alpha == 0.5`, `!conf_inclusive`,
    `mode == O2m`, `candidate_conf > f32::MIN_POSITIVE.sqrt()`).
  - Parallelized the remaining `Outputs::DeviceIou` fallback (non-`0.5` `iou_alpha`, `O2o` head, or dense cap
    overflow) with Rayon (`par_iter_mut`).
- **Regression tests:** `model::v2::iou::tests::fuse_decoded_iou_ca_matches_host_reference_cpu_and_gpu` and
  `val::tests::v2_iou_head_gpu_validation_uses_pairs_and_matches_serial` (verifying both `Outputs::Pairs` hit and
  cap-overflow fallback match serial GPU decode).
- **Real COCO `val2017` verification & geometric-mean candidate density observation:** re-evaluating Arm B's 12-epoch
  `best.folo` on all 5,000 `val2017` images (`pycocotools`) after the fix matched every metric bit-for-bit:
  - `none / w2@0.78`: `AP = 0.0232`, `AP50 = 0.0449`, `AP75 = 0.0207`, `AR100 = 0.1839` (`124.45 s` vs `127.00 s`
    before)
  - `dfl-rank / w2@0.78`: `AP = 0.0289`, `AP50 = 0.0596`, `AP75 = 0.0240`, `AR100 = 0.1842` (`149.37 s` vs `141.60 s`
    before)
  - Why Arm B's 12-epoch `val2017` wall time stays ~125–150 s at `conf = 0.001`: with `iou_head=true` (`alpha = 0.5`),
    the geometric mean `sqrt(p_cls * p_iou) > 0.001` passes every anchor with `p_cls > 1e-6 / p_iou` (on an
    early-trained 12-epoch model where background `p_iou ≈ 0.25`, any anchor with `p_cls > 4e-6` survives), exceeding
    `pair_capacity` (`117,599` pairs/image) and dominating wall time in dense host NMS. Once converged (or at standard
    inference/eval thresholds where surviving pairs stay under `pair_capacity`), the new GPU `Outputs::Pairs` path
    avoids the dense `[B, A, 4 + nc]` download and host fusion.

## Full-COCO 140-Epoch Frontier `folo2-n-plus` Recipe

Recommended full-COCO `train2017` (118,287 images) 140-epoch training command combining every verified frontier
component (`2,234,093` fused parameters, `3.95 ms` T4 FP16 E2E latency, `~7.5 GiB` peak VRAM at `--batch 16`):

```bash
FOLO_GPU_TENSOR_CORES=1 folo train \
  --data /path/to/coco \
  --format coco \
  --arch folo2-n \
  --name folo2-n-plus-frontier-140e \
  --epochs 140 \
  --warmup-epochs 3.0 \
  --close-mosaic 15 \
  --seed 2316 \
  --imgsz 640 \
  --batch 16 \
  --amp \
  --device gpu:0 \
  --workers 8 \
  --set v2_plus=true \
  --set v2_iou_head=true \
  --set v2_fdr_loops=1 \
  --set v2_mhc_neck=true \
  --set loss.golsd_weight=0.5 \
  --set loss.tal.stal_min_px=16.0 \
  --set musgd.normuon_beta2=0.95 \
  --set musgd.cautious=true \
  --teacher /path/to/folo2-s-spec3-teacher.folo \
  --set distill.cross_kd_gain=0.5
```

And full `val2017` evaluation (standard or with RGB edge refinement):

```bash
FOLO_GPU_TENSOR_CORES=1 folo val \
  --model runs/folo2-n-plus-frontier-140e/weights/best.folo \
  --data /path/to/coco --split val \
  --imgsz 640 --device gpu:0 --batch 16 --workers 4 \
  --conf 0.001 --max-det 300 --iou 0.78 \
  --fusion sebf --score dfl-rank --coco --save-json val2017_preds.json
```
