# COCO-only Super-KD campaign on Blackwell (2026-12)

A six-stage, zero-external-pretraining COCO 2017 training, distillation, and Optimal Brain Compression LUT1 packing campaign run on a single Google Colab **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`95.6 GiB` VRAM, 48-thread AMD EPYC 9B45, Vulkan backend with `FOLO_GPU_TENSOR_CORES=1`, compiled from `origin/main` commit `6212388ec`).

Every headline accuracy number below is measured on all **5,000 official COCO `val2017` images** with a single `640×640` square letterbox pass, `--conf 0.001 --max-det 300`, FP32 evaluation, and official `pycocotools` (`COCOeval` `bbox`, `maxDets=100`). **Within this campaign, no `val2017` images or annotations were used for training, hyperparameter tuning, checkpoint selection, or LUT calibration.**

> **Prior-checkpoint provenance:** Stage 1 (`folo2-l-plus`, `49.91 AP`) and Stage 3 (`folo2-n-plus`) trained from random weights strictly on the `117,263`-image training split, with zero prior exposure to either the `1,024`-image development split or `val2017`. Stages 2 and 4–6 warm-started from published `folo-s` and `folo-n` weights whose earlier training (documented in [BENCHMARKS.md, Model provenance](../BENCHMARKS.md#model-provenance)) included the `1,024` `train2017` development images — and for published `folo-n`, a two-candidate selection on `val2017`. Holding those images out during this campaign does not undo that earlier exposure; the no-`val2017`-selection statement applies strictly to the runs and choices made within this campaign.

> **Release status:** The packed `lut1-init` files below (`folo-n-frontier-lean.folo` and `folo2-s-frontier.folo`) are published as `folo-n.folo` and `folo-s.folo` in the [`models-v2`](https://github.com/himent12/folo/releases/tag/models-v2) GitHub release and wired into `folo_api::weights::PUBLISHED`. The rows labeled `(published)` in the comparison table below refer to the preceding [`models`](https://github.com/himent12/folo/releases/tag/models) release (`38.66 AP` / `43.56 AP`) used as the campaign baseline. Full stage checkpoints remain archived on the maintainers' machine (`D:/folo-checkpoints/`).

## Campaign split & evaluation protocol

- **Training / dev split:** `coco_trainval_1k` — deterministic split of COCO `train2017` (seed `2316`) into **`117,263` training images** and **`1,024` development images held out from all new training runs**. All epoch selection (`best.folo`), recipe comparisons, and model-soup weight sweeps in this campaign used only this 1,024-image development split (noting the warm-start provenance caveat above for Stages 2 and 4–6).
- **Official evaluation:** Each selected checkpoint was evaluated on all **5,000 COCO `val2017` images** with `folo val --model <ckpt> --data /content/coco --split val --imgsz 640 --device gpu:0 --batch 32 --conf 0.001 --max-det 300 --coco --save-json ...` and independently re-scored with `pycocotools` (`COCOeval`); FOLO's built-in `--coco` evaluator agreed with `pycocotools` to `0.0000` AP across every run.
- **LUT calibration:** Optimal Brain Compression (`lut_calibration` + `bench/lut/fit.py` + `bench/lut/initialize.py`) used only the **128 unlabeled `train2017` images** listed in [bench/lut/images.txt](../../bench/lut/images.txt) (`8` batch, `160` sites/conv).

## Headline results vs published downloads and YOLO26

All rows use one `640×640` square pass on all 5,000 COCO `val2017` images (`pycocotools`, `--conf 0.001 --max-det 300`). FOLO rows report both `--fusion sebf --score dfl-rank --iou 0.78` and `--refine-edges` (`+edges`); YOLO26 baselines are copied from [BENCHMARKS.md](../BENCHMARKS.md#one-pass-at-640-pixels) (`yolo26n` E2E `40.28 AP`, `yolo26n` NMS `40.89 AP`, `yolo26s` NMS `48.50 AP`, Ultralytics 8.4.198 with Objects365 pretraining).

| Model | Storage / Format | File bytes | Fused params | Postproc | AP | AP50 | AP75 | AP_s | AP_m | AP_l | AR100 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `folo-n` (published) | `lut1-init` (`--lean`) | 1,799,356 | 2,358,736 | `sebf+dfl-rank` | 38.66 | 55.19 | 41.87 | 19.39 | 41.79 | 56.09 | 59.85 |
| `stage6_folo_n_r3` (unpacked) | F32 checkpoint | — | 2,358,736 | `raw nms@0.70` | 39.04 | 55.55 | 42.30 | 19.57 | 42.64 | 56.06 | 59.83 |
| `stage6_folo_n_r3` (unpacked) | F32 checkpoint | — | 2,358,736 | `sebf+dfl-rank` | 40.22 | 57.23 | 43.52 | 20.90 | 43.83 | 57.04 | 61.06 |
| `stage6_folo_n_r3` (unpacked) | F32 checkpoint | — | 2,358,736 | `sebf+dfl-rank+edges` | **40.44** | **57.28** | **43.80** | **21.30** | **43.96** | **57.06** | **61.37** |
| **`folo-n-frontier-lean.folo`** | `lut1-init` (`--lean`) | **1,799,356** | **2,358,736** | `sebf+dfl-rank` | 40.14 | 57.17 | 43.47 | 20.70 | 43.74 | 56.83 | 61.09 |
| **`folo-n-frontier-lean.folo`** | `lut1-init` (`--lean`) | **1,799,356** | **2,358,736** | `sebf+dfl-rank+edges` | **40.36** | **57.17** | **43.69** | **21.04** | **43.85** | **56.86** | **61.36** |
| `folo-n-frontier-default.folo` | `lut1-init` (default) | 1,910,042 | 2,358,736 | `sebf+dfl-rank+edges` | 40.37 | 57.17 | 43.72 | 21.03 | 43.83 | 57.10 | 61.39 |
| `yolo26n` (E2E default) | PyTorch `.pt` | 5,544,453 | 2,408,932 | end-to-end | 40.28 | — | — | — | — | — | — |
| `yolo26n` (NMS head) | PyTorch `.pt` | 5,544,453 | 2,408,932 | NMS `0.70` | 40.89 | 56.85 | 44.22 | 20.75 | 44.97 | 59.33 | 60.49 |
| `folo-s` (published) | `lut1-init` (default) | 4,812,106 | 8,113,552 | `sebf+dfl-rank` | 43.56 | 60.96 | 47.45 | 24.74 | 47.67 | 59.47 | 63.93 |
| `stage6_folo2_s_r2` (unpacked) | F32 checkpoint | — | 8,170,025 | `raw nms@0.70` | 44.91 | 62.55 | 48.87 | 25.56 | 50.08 | 60.61 | 64.74 |
| `stage6_folo2_s_r2` (unpacked) | F32 checkpoint | — | 8,170,025 | `sebf+dfl-rank` | 45.78 | 63.70 | 49.81 | 26.51 | 50.45 | 61.98 | 66.03 |
| `stage6_folo2_s_r2` (unpacked) | F32 checkpoint | — | 8,170,025 | `sebf+dfl-rank+edges` | **45.92** | **63.73** | **50.00** | **26.82** | **50.47** | **61.91** | **66.24** |
| **`folo2-s-frontier.folo`** | `lut1-init` (default*) | **4,927,244** | **8,170,025** | `sebf+dfl-rank` | 45.58 | 63.52 | 49.61 | 26.19 | 50.11 | 61.39 | 66.12 |
| **`folo2-s-frontier.folo`** | `lut1-init` (default*) | **4,927,244** | **8,170,025** | `sebf+dfl-rank+edges` | **45.73** | **63.54** | **49.82** | **26.49** | **50.13** | **61.38** | **66.35** |
| `yolo26s` (NMS head) | PyTorch `.pt` | 20,422,725 | 9,496,140 | NMS `0.70` | 48.50 | 65.51 | 52.53 | 30.86 | 53.02 | 65.49 | 67.45 |
| `stage1_l_plus` (teacher, `NO_IOU`) | Fused F16 | 54,876,258 | 27,428,237 | `sebf+dfl-rank` | **49.91** | **67.66** | **54.50** | **33.37** | **54.55** | **64.38** | **69.54** |

\*`folo2-s-frontier.folo` uses `bench/lut/fit.py`'s default `folo2-s` bit allocation while keeping the small zero-initialized residual adapter tensors (`head.fdr.*` and `neck.mhc_mix.*`, `56,473` params / `112.9 KB` in F16) uncompressed, which `crates/folo-nn/src/io/lut.rs` decodes natively.

Key takeaways:
- **Nano (`folo-n-frontier-lean.folo`):** **`+1.48 AP`** over published `folo-n` (`40.14` vs `38.66` with `sebf+dfl-rank`; **`40.36 AP`** packed / **`40.44 AP`** unpacked with `--refine-edges`, losing only `0.08 AP` to 1.80 MB LUT1 packing). It **beats `yolo26n` E2E (`40.28 AP`)** even in packed `1.80 MB` form (`3.08×` smaller download and `50,196` fewer fused parameters), and beats `yolo26n` NMS on **`AP50` (`57.17` vs `56.85`)**, **`AP_s` (`21.04` vs `20.75`)**, and **`AR100` (`61.36` vs `60.49`)** using COCO alone.
- **Small (`folo2-s-frontier.folo`):** **`+2.02 AP`** over published `folo-s` (`45.58` vs `43.56` with `sebf+dfl-rank`; **`45.73 AP`** packed / **`45.92 AP`** unpacked with `--refine-edges`), at **`4.93 MB`** (`4.14×` smaller than `yolo26s`'s `20.42 MB`) and **`8.17M`** fused parameters (`1.33M` fewer than `yolo26s`).
- **Large super-teacher (`stage1_l_plus`):** Trained strictly from random weights on COCO alone (`150` WSD epochs), reaching **`49.91 AP`** (`67.70 AP50`, `54.61 AP75` with `+edges`, `NO_IOU`), providing a COCO-only teacher `~4–10 AP` stronger than the student scales.

## Six-stage progression

| Stage | Architecture | Fused params | Epochs / Schedule | Teacher | `raw nms@0.70` | `sebf+dfl-rank` | `sebf+dfl-rank+edges` | Notes |
|---|---|---:|---|---|---:|---:|---:|---|
| 1 | `folo2-l-plus` (`fdr=1, mhc, iou`) | 27,428,237 | 150 WSD (scratch) | None | 49.26 | 49.65 / **49.91**\* | 49.69 / **49.91**\* | \*`NO_IOU` stripped `iou_out` (`+0.26 AP`) |
| 2 | `folo2-s-plus` (`fdr=1, mhc, iou`) | 8,170,157 | 150 WSD (warm `folo-s`) | Stage 1 (`49.91`) | 44.66 | 45.25 / **45.56**\* | 45.39 / **45.69**\* | \*`NO_IOU` stripped `iou_out` (`+0.30 AP`) |
| 3 | `folo2-n-plus` (`fdr=1, mhc, iou`) | 2,234,093 | 300 WSD (scratch) | Stage 2 (`45.69`) | 36.77 | 37.57 / 37.93\* | 37.74 / 38.13\* | `LIVE` weights (`PC-PEMA` lag finding below) |
| 4 | `folo-n` (`compact_box=true`) | 2,358,736 | 80 Cosine (warm `folo-n`) | Stage 1 (`49.91`) | 38.38 | 39.54 | 39.77 | `ema_mode=legacy`, `gauge_norm=true`, `bckd_gamma=1.5`, `gt_verify=true` (`+0.88 AP` vs `38.89`) |
| 5 | `folo-n` (`compact_box=true`) | 2,358,736 | 120 WSD (warm S4 EMA) | Stage 1 (`49.91`) | 38.95 | 40.08 | 40.31 | Ep 113 dev-selected; `T=3.0, cls=1.25, dfl=2.5, scale=0.6, close_mosaic=20` (`+0.54 AP`) |
| 6N | `folo-n` (`compact_box=true`) | 2,358,736 | 80 WSD (warm S5 EMA) | Stage 1 (`49.91`) | **39.04** | **40.22** | **40.44** | Ep 78 dev-selected; `T=2.0, cls=1.5, dfl=3.0, rpiou, dfl_ot=0.25, lr0=0.002` (`+0.13 AP`) |
| 6S | `folo2-s-plus` (`fdr=1, mhc, iou=false`) | 8,170,025 | 65 WSD (warm S2 EMA) | Stage 1 (`49.91`) | **44.91** | **45.78** | **45.92** | Ep 42 dev-selected; `v2_iou_head=false`, `loss.golsd_weight=0.5`, `ema_mode=legacy` (`+0.23 AP` vs S2) |

## Blackwell single-image latency and throughput

We ran `folo predict --imgsz 640 --conf 0.25 --fusion sebf --score dfl-rank --iou 0.78 --refine-edges`
on the RTX PRO 6000 Blackwell with Vulkan and `FOLO_GPU_TENSOR_CORES=1`. The batch-one
test used rectangular letterboxing, a target side of 640 pixels and the first 128
`val2017` JPEGs. We timed 120 images after eight warm-ups.

The log gives one end-to-end time for each configuration without identifying it as
a mean or a median. We preserve those times below. The last column shows separate
[batch-32 validation runs](../BENCHMARKS.md#gpu-results) on all 5,000 photos with square inputs.
Their record does not say which steps the timer covered.

| Packed model | Precision | Batch-one GPU timing | Full prediction including JPEG and postprocessing (statistic unspecified) | Validation time (batch 32, FP32) |
|---|---|---:|---:|---:|
| `folo-n-frontier-lean.folo` (`1.80 MB`) | FP16 + TC | 1.374 ms median, 1.540 ms mean | 3.758 ms | — |
| `folo-n-frontier-lean.folo` (`1.80 MB`) | FP32 | 1.717 ms median, 1.988 ms mean | 4.132 ms | 3.24–3.61 s |
| `folo2-s-frontier.folo` (`4.93 MB`) | FP16 + TC | 0.416 ms submit + 1.815 ms sync/post | 4.283 ms | — |
| `folo2-s-frontier.folo` (`4.93 MB`) | FP32 | 0.442 ms submit + 2.382 ms sync/post | 4.904 ms | 6.56–6.61 s |

## Artifact digests

| File | Bytes | SHA-256 |
|---|---:|---|
| `folo-n-frontier-lean.folo` (`lut1-init`, `--lean`) | 1,799,356 | `c594c3b36737bb3c4a8048781b09b54b2309195223141f4ba44425b645d58565` |
| `folo-n-frontier-default.folo` (`lut1-init`, default) | 1,910,042 | `98b222b53a052b159de0e558715c4142a0d7794038627ffc307ddae4c7a69277` |
| `folo2-s-frontier.folo` (`lut1-init`, default + F16 FDR/mHC) | 4,927,244 | `74ebda5b0e8dfb60101b38470d58e4ee7e397199c31c226f264e94fc6d8caff2` |
| `folo-n-frontier-lean-lut1.folo` (fused `lut1`) | 1,730,628 | `0361f7ee8e9fa66e7420f076f79d2b91f72c287fb59c01843bd29303abe555ec` |
| `folo-n-frontier-default-lut1.folo` (fused `lut1`) | 1,841,322 | `e385792ca27b8ea62b599da10e357762eaa4f98b7bd7e010309977659f6c0688` |

## Negative results & engineering findings

Every unexpected failure and negative experiment from the campaign is recorded here because each directly guided the winning Stages 4–6 recipe and identifies concrete next engine improvements:

1. **`PC-PEMA` (`ema_mode=power`) breaks on long WSD runs (`> 300k` steps).** In Stage 3 (300 epochs, ~550k optimizer steps), power-law EMA decay grew to `0.999984`, widening the effective averaging window to ~35 epochs across the WSD cosine decay and `close_mosaic` distribution shift. That left EMA **`-4.13 AP` behind LIVE weights** (`0.3600` vs `0.4013` on dev). Switching to `--set ema_mode=legacy` (bounded ~10,000-step / ~5.5-epoch window) completely eliminated EMA lag across Stages 4, 5, and 6.
2. **`v2_iou_head=true` (`alpha=0.5`) hurts frozen `DFL-Rank` by `-0.22 to -0.39 AP`.** Because `crates/folo-vision/src/fusion/rank/weights.rs` (400 frozen floats) was calibrated on pure class probabilities `p_cls`, fusing `sqrt(p_cls * sigmoid(iou_raw))` degraded `DFL-Rank` calibration across all three scales: stripping `iou_out` (`NO_IOU`) immediately gained **`+0.26 AP`** on Stage 1 Large (`49.65 -> 49.91`), **`+0.31 AP`** on Stage 2 Small (`45.25 -> 45.56`), and **`+0.36 AP`** on Stage 3 Nano (`37.57 -> 37.93`, `+0.39 AP` with `+edges`: `37.74 -> 38.13`), while cutting inference time (`9.4s -> 6.5s` on Small). Training Stage 6 Small directly with `--set v2_iou_head=false` pushed Small further to **`45.92 AP`**.
3. **Channel width at P5 matters more than extra Nano depth on COCO (`folo-n` vs `folo2-n` spec 3).** Stage 3 `folo2-n-plus` (`2.23M` fused, `P5 = 192 ch` from `max_channels=768 * 0.25`) reached `38.13 AP` (`AP_l = 53.70`), whereas `folo-n` (`compact_box=true`, `2.36M` fused, `P5 = 256 ch` from `max_channels=1024 * 0.25`) reached **`40.44 AP`** (`AP_l = 57.06`, `+3.36 AP_l`) while staying `50,196` parameters below `yolo26n`.
4. **`ema_bn_recalibrate_batches=64` + `bn_freeze_close_mosaic=true` caused a `-2.0 AP` shock on Stage 1 Ep 136/150.** Disabling both in Stages 2–6 eliminated the close-mosaic validation drop completely.
5. **Warm-start transfer hygiene (`--weights`) requires three flags together.** Loading a prior checkpoint for progressive KD requires `--set transfer_load_ema=true` (so transfer starts from EMA rather than noisier live weights), `--set transfer_bias_lr_cap=<lr0>` (preventing `warmup_bias_lr=0.1` from shocking converged head biases), and `--set gauge_norm=true` (which rescued `3,648 / 7,616` channels when unpacking `folo-n.folo` in Stage 4).
6. **Two full-COCO throughput bottlenecks uncovered for future engine work:**
   - **Unfused `NorMuon` / `cautious` GPU step:** In `crates/folo-nn/src/optim/musgd.rs`, `can_fuse_all` checks `normuon.is_none() && active.iter().all(|a| !a.cautious)` and the per-group fused GPU fast path checks `normuon.is_none() && !c.cautious`. Turning on `--set musgd.normuon_beta2=0.95 --set musgd.cautious=true` at full COCO scale (`batch=64`, `1,833` steps/epoch) fell back to per-tensor GPU steps, slowing `folo-n` + Stage 1 teacher epochs from ~`230s` to `498s/ep`. Fusing NorMuon row-variance tracking and cautious sign masking into `muon_fused_with_scales` will unlock full-COCO NorMuon runs at native speed.
   - **Per-batch `trim_pool()` under `multi_scale > 0`:** Probing `--set multi_scale=0.25` slowed `folo-n` epochs ~`5×` because `crates/folo-vision/src/train/epoch.rs` calls `c.trim_pool()` on every `(bh, bw)` shape change; caching per-bucket pools or changing scale every N batches would remove that overhead.
7. **Held-out dev linear model-soup signal & interrupted Stage 7 polish:** Averaging unfused F32 EMA weights within the same training basin improved the `1,024`-image dev split on both models with zero extra parameters or inference cost: `85% S6 + 15% S5` Nano moved dev `mAP50-95` from `0.42846` to `0.42913` (`+0.067 AP` / `+0.00067`), and `70% S6 Ep42 + 30% S6 Ep65` Small moved dev `mAP50-95` from `0.48879` to `0.49009` (`+0.130 AP` / `+0.00130`). An 18-epoch low-LR (`lr0=0.0005`) Stage 7 Nano polish reached a new dev peak at Ep 15 (`0.4151` raw dev / `0.5803` mAP50 vs Stage 6's `0.4147` / `0.5774`) before the 24-hour Colab runtime session expired at Ep 16; both linear souping and full-length low-LR Stage 7 polish remain high-leverage follow-ups toward `>= 40.9 AP` Nano and `>= 46.2 AP` Small.

## Reproducing the Stage 6 recipes

Stage 6 Nano (`stage6_folo_n_r3`, warm-started from Stage 5 Ep 113 EMA):

```sh
export FOLO_GPU_TENSOR_CORES=1
folo train \
  --data "$COCO_TRAINVAL_1K" \
  --weights stage5_folo_n_r2/weights/best.folo \
  --teacher stage1_l_plus_best_f16.folo \
  --epochs 80 --batch 64 --imgsz 640 --device gpu:0 --workers 16 --amp \
  --optimizer musgd --lr0 0.002 --lrf 0.01 --lr-schedule wsd \
  --set val_batch=32 --set transfer_load_ema=true --set transfer_bias_lr_cap=0.002 \
  --set gauge_norm=true --set ema_mode=legacy \
  --set musgd.muon=0.5 --set musgd.sgd=0.5 --set musgd.ortho=polar4 --set musgd.geo=geo \
  --set loss.box_loss=rpiou --set loss.box_gain=5.5 --set loss.dfl_gain=1.5 \
  --set loss.dfl_ot_weight=0.25 --set loss.tal.eps_free=true \
  --set distill.temperature=2.0 --set distill.cls_gain=1.5 --set distill.dfl_gain=3.0 \
  --set distill.bckd_gamma=1.5 --set distill.gt_verify=true \
  --set augment.mosaic=0.85 --set augment.mixup=0.10 --set augment.copy_paste=0.15 \
  --set augment.scale=0.5 --set augment.close_mosaic=14
```

LUT1 packing for Nano (`folo-n-frontier-lean.folo`, `1,799,356` bytes):

```sh
folo export --model best.folo --format folo-f16 --output fused_f16.folo
folo export --model best.folo --format weights  --output source_f32.folo
cargo run --locked --profile fast -p folo-vision --example lut_calibration -- \
  fused_f16.folo "$COCO/train2017" bench/lut/images.txt patches 8 160
python bench/lut/fit.py fused_f16.folo patches folo-n-lean-lut1.folo --lean
python bench/lut/initialize.py folo-n-lean-lut1.folo source_f32.folo folo-n-frontier-lean.folo
```
