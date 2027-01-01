# folo-vision: the detector, its training and its inference

`crates/folo-vision` is the FOLO detector family and everything around it: the model code, the loss on the CPU and
the GPU, box ops, NMS and metrics, the `Trainer`, the `Predictor` and ONNX export. It also has models for
[six more vision tasks](#vision-tasks), such as segmentation and pose. This file is the implementation
tour. [MODEL.md](MODEL.md) is the normative spec of the detector (blocks, layer tables, parameter names, head, loss,
training recipe), [METRICS.md](METRICS.md) defines how mAP is computed, and neither is repeated here; the building
blocks below the model are in [CORE.md](CORE.md), [NN.md](NN.md), [DATA.md](DATA.md) and [GPU.md](GPU.md). The
crate's README has its file map, its common changes and a table [from each MODEL.md section to the
code](../crates/folo-vision/README.md#from-modelmd-to-the-code).

```text
model/             FoloModel & Detector: detector.rs (unified v1/v2 dispatch), blocks.rs (MODEL.md §2),
                   head.rs (§6), io.rs (.folo through folo-nn), predict/ (decode, DFL aux stats and the raw prediction path),
                   lazy.rs / lazy_gpu.rs (candidate-first head), quant/ (int8 inference, §9.6),
                   v2/ (FOLO v2-Iso model family + area_attn/ P4 A2 + CPU SIMD online softmax, aifi.rs P5 AIFI, fdr/ Looped-FDR, mhc.rs Birkhoff neck mix, io.rs `.folo` weights/export/transfer, lazy.rs / lazy_gpu.rs)
loss/              the detection loss: assignment.rs (host assigner), terms/ (BCE/MAL/VFL/QFL,
                   CIoU/R-PIoU/S-AEIoU/Inner-CIoU/WIoU v3/NWD, DFL/OT-DFL/CRPS-DFL, golsd.rs GO-LSD), device.rs (GPU),
                   distill/ (dense/BCKD/GT-verified KD, cwd.rs CWD neck KD, cross_kd.rs CrossKD, adapters.rs DistillAdapters, §8.9)
assign.rs          the task-aligned assigner (including eps-free TAL, NWD-IoU & STAL small-target fallback) and DFL target encoding
boxes.rs, decode.rs, nms/{mod.rs, config.rs, kernel.rs, radix.rs, soft.rs, matrix.rs, topk.rs, tests.rs}, fusion/{mod.rs, wasserstein.rs, feedback.rs, prefilter.rs, rank/, tests.rs}   boxes and IoU, anchors and DFL decode, NMS (standard/AVX2, DIoU-NMS, Soft-NMS) / o2o top-k, cluster fusion (vote/DFL/SEBF/W2) & ELC/DFL-consensus/DFL-repulse/DFL-CGR/DFL-CGR-DIoU/DFL-Loop/DFL-Rank
metrics/{mod.rs, matching.rs, accumulate.rs, tests.rs}, eval/, cocoeval.rs  Evaluator (mAP, PR curves, confusion matrix, opt-in per-image ImageDiagnostics), the full COCOeval
plots/             results.png, PR and F1 curves, confusion matrices, labels.png and annotated batches of every task, drawn without a plotting library
train/             Trainer: config/, setup (new / resume), auto_batch (GPU VRAM-budget prober), run (epochs), epoch,
                   feed (GPU staging), device, plots, teacher (single & multi-teacher ensemble distillation),
                   gauge (Floor Conv+BN Gauge Normalization), bn_recal (EMA BatchNorm recalibration),
                   swarm (synchronous local SGD), local_swarm (in-process multi-GPU LocalExchange & LocalSwarmTrainer), checkpoint, events, writer/
val/               mod.rs (`validate`, `validate_v2`, `validate_detector`, `ValConfig::eval`, `ValConfig::plots_dir`), rect.rs (trim whole strides before staging), paired.rs (paired validation), tests.rs
predict/           mod.rs (`Predictor` for `folo-*` and `folo2-*`), letterbox.rs (host/device letterbox batching), view/ (borrowed RGB / RGBA / BGR / BGRA frames), paired.rs (paired prediction)
preset/            coco.rs (canonical 80-class COCO check), resolve.rs (centralized fast/balanced/accurate preset resolution), profile.rs (automatic device & model latency-budget profiler)
tile.rs            SAHI tiled inference (TileConfig, compute_tiles, crop_tile, merge_tiled_detections)
tta.rs             Test-Time Augmentation (TtaConfig, PredictOptions, unflip_xyxy_h, merge_tta_detections)
tta/paired.rs      Reciprocal matching of a square view and a mirrored square view in original pixels
tta/pyramid.rs     Four-view groups, scale-dependent scores and repeated localization
tta/pyramid/readout/  Optional learned score and edge corrections, offline fit and tests
edges/                Optional single-pass RGB box localization, runtime `LoadedEdgeTable` JSON loader (`table.rs`), training exporter and tests
track/             Multi-object tracking: mod.rs (ByteTracker, TrackConfig, TrackedDetection, Predictor::predict_sequence), botsort.rs, ocsort.rs,
                   multi.rs (MultiObjectTracker over all three), tasks.rs (masks and keypoints), smooth.rs (PoseSmoother), obb.rs (ObbTracker), turned.rs, gaussian.rs,
                   shape.rs, gmc.rs (camera motion), reid.rs (appearance), frame.rs, store.rs, kalman.rs, assign.rs
classify/          image classification: model.rs (FoloClassifier), loss.rs, result.rs, eval.rs, train.rs
obb/               oriented boxes: geometry.rs (exact rotated IoU), probiou.rs, nms.rs, head.rs, model.rs (FoloObbModel), assign.rs, loss.rs, eval.rs, train.rs
tasks/             what classify/ and obb/ share: io.rs (`.folo` metadata), fit.rs (FitConfig and the training loop)
segment/, pose/, task_head/   instance segmentation and pose models: heads, losses, metrics, files, trainer
semseg/            semantic segmentation: decoder on a detector's backbone and neck, loss, mean IoU, files, trainer
depth/             monocular depth models: model.rs (decoder), loss.rs, eval.rs, train.rs, io.rs, colormap.rs
export/onnx/       ONNX export: graph.rs, blocks.rs (v1), v2.rs / v2_frontier.rs (FOLO v2-Iso), task.rs (segmentation and pose heads), semseg.rs, obb_classify.rs, depth.rs (depth models), decode.rs, proto.rs
precompile.rs      GPU pipeline precompile for a run's kernels
```

The detection math (boxes, decode, NMS, metrics, assigner) works on plain slices and small `Copy` structs with no
tensor types, so the trainer, the predictor, the server and the browser share it. The loss is the exception: it is
differentiable, so it works on folo-core tensors.

## The model
- **Architecture** (per scale `n/s/m/l/x` via depth and width multipliers): a CSP-style backbone (Conv-BN-SiLU stem,
  C3k2 blocks with split + bottlenecks + concat), SPPF, one C2PSA attention block at P5, a PAN-FPN neck, and an
  anchor-free decoupled head on three scales (strides 8 / 16 / 32). Box regression uses distribution focal loss bins
  (`reg_max`, default 16).
- `head = "o2o"` adds the NMS-free one-to-one branch (`head.o2o.*`, MODEL.md §6.6, as in YOLOv10 / YOLO26): trained
  with dual assignment on detached features, it predicts with a top-k selection instead of NMS
  (`nms::topk_detections`), and only the predicting branch runs in eval mode (`FoloModel::head_mode`).
- Implemented in `folo_vision::model`: `FoloModel::new(config)` for any scale and class count,
  `forward` → `HeadOutput { box_raw [B, 64, A], cls_raw [B, nc, A], anchors }`, `fuse()`, `predict_raw` (forward +
  decode + NMS; decode runs on the outputs' device, NMS on the CPU), `predict_detections` / `HeadOutput::detections`
  (on a GPU the decode runs in one kernel that keeps only the candidates above `conf`, and only those are
  downloaded), `to_device()`, and `.folo` save / load (`open_on(path, device)`) / transfer through folo-nn.
- For single-label F32 heads on the CPU, `HeadOutput::detections` borrows the box and class maps together
  for each block of 1024 anchors. Channel slices of one storage share a read lock, even with gaps between
  images. Other layouts need at most one block of class logits copied per task. A write between tasks
  triggers a serial read of the whole batch so every candidate comes from the same snapshot.

### FOLO v2-Iso (`model/v2/`)
Clean-sheet, hardware-co-designed detector family (`folo2-n/s/m/l/x`) built on standard CPU/GPU autograd primitives and
ONNX opset-17-expressible ops (exported via `FoloV2Model::to_onnx`, `Detector::to_onnx`, and `export::onnx::export_file`;
CPU int8 inference is also supported in `model::quant`):
- **Config & scaling (`config.rs`):** `FoloV2Config` and `ScalingV2` enforce `ceil16`-aligned widths at every stage
  and lock shared head widths (`c_box = 32`, `c_cls = 64`) across `n` and `s` for zero-adapter CrossKD (`folo2-n`:
  1.98M fused params, 5.43 GFLOPs at 640 px); `plus = true` selects the deeper `v2-Plus` tier.
- **Blocks (`blocks.rs`):** `StemV2` (`space_to_depth_2x2` + `Conv1×1`, or `Conv3×3 s=2` when `spd_stem = false`),
  `WsQARepConv3x3` (sums `3×3 + 1×3 + 3×1 + 1×1`, plus per-channel `γ_id·I` when `c_in == c_out`, in weight space
  before one post-BN + SiLU during training, and collapses into a single dense `3×3` conv on `fuse()`), `FoloBlock`
  (`ceil16`-aligned QARep-CSP / Rep-ELAN whose `cv2` reads at most three `forward_cat` parts, eliding concatenation on
  fused paths), `HyperContext` (linear `O(N·M)` P5 hypergraph global context replacing C2PSA, returning `(P5, g_scene)`,
  with softmax, FFN residual, and scene mean computed in `F32` for stability under `F16`/AMP),
  and `FullPadGate` (zero-init residual FiLM gate `feat * (1 + tanh(proj(g_scene)))`, multiplied in `F32` before casting
  back to `feat.dtype()` so small gate updates are not rounded away under `F16`/AMP).
- **Backbone, SPD-PAN neck & `LazyAlignHead` (`mod.rs`, `head/`, `iou.rs`):** `NeckV2` projects lossless
  `space_to_depth_2x2(P2)` through `p2_proj` (`4·c1 → c1`) into P3 (keeping 8,400 anchors at 640×640) and applies
  `pad_p3`/`pad_p4` strictly to the `P3`/`P4` head inputs *after* `neck.down3`/`neck.down4` taps so the bottom-up neck
  stays free of float barriers by design. `LazyAlignHead` pairs a depthwise-free dense `ClsBranchV2` with `BoxBranchV2`
  (`2 × WsQARepConv3x3` + `4·reg_max` `out` — `64` channels at default `reg_max = 16` — and opt-in separate
  `iou_out: Conv1×1(c_box → 1)` with standalone `iou_quality_loss` helper — and zero-sync fused GPU kernel
  `folo_gpu::detect::iou_quality_loss` directly on device `Assignment` during GPU training — to supervise it against detached
  predicted-vs-GT plain IoU and `fuse_cls_iou_scores` `p_cls^(1 − α) · p_iou^α` used by `HeadOutputV2::detections` /
  `decode_images` with an explicit `alpha`, e.g. `DEFAULT_IOU_FUSION_ALPHA = 0.5`), plus optional `o2o`
  (`O2oClsLevel` with `PeakSuppress` 3×3 local-peak-preserving lateral inhibition sharing `BoxBranchV2`).
  `HeadOutputV2::into_head_output()` converts directly to v1's `HeadOutput` (dropping `iou_raw` and `aux_box_raw`).
- **Opt-in frontier extensions (`config.rs`, `blocks.rs`, `area_attn/`, `aifi.rs`, `fdr/`):** `wide_p5`
  reallocates P5 `stage5_m` depth into wider P5 channels (`P5=256` on `n`, `P5=512` on `s`), `spatial_pe` adds a
  fused-friendly `DWConv5×5` residual PE on `V` inside `HyperContext`, `area_attn` adds P4 Area Self-Attention (`A2` +
  `DWConv7×7` PE + zero-init `gamma1`/`gamma2`; on CPU `F32` `no_grad` it computes per-area online-softmax multi-head
  attention directly from contiguous NCHW Q/K/V slices in-place onto `pe` and fuses LayerScale residuals without
  intermediate permute or scale allocations; on GPU `no_grad` without autocast it fuses NCHW LayerScale residuals via
  `folo_gpu::try_gated_residual_add_nchw`), `aifi_layers` (`0..=4`) adds P5 2-D sinusoidal-PE Transformer Encoder
  layers (zero-init `gamma1`/`gamma2`, pipelining GPU `no_grad` residual+bias+LayerNorm via
  `folo_gpu::try_norm_residual_affine` and `try_gated_residual_add`), `fdr_cls_ctx` injects zero-init `cls_proj(feat_cls)` into `LoopedFdrHead`,
  `fdr_edge_sample` (requiring `fdr_loops > 0`) samples compressed box features `edge_in(feat_box)` at the 4
  predicted boundary midpoints inside every FDR step via `fdr_edge_sample` and adds zero-init `edge_proj` before
  `SiLU`, `vit_backbone` (`"dinov2_s"`, `"dinov2_s_reg4"`, `"dinov2_b"`, `"dinov2_b_reg4"`, `"dinov2_l_reg4"`,
  `"vit_t"`, `model/v2/vit_backbone.rs` + `vit_backbone/spec.rs`) swaps `BackboneV2`
  for a pure-Rust/WGSL Windowed+Global ViT + Spatial Tuning Adapter (`VitStaBackbone`) compatible with `NeckV2`,
  `LazyAlignHead`, `ForwardPlans` (fusing GPU QKV/windowed FlashAttention via `folo_gpu::try_vit_qkv_flash_attn` and
  residual+bias+LayerNorm via `folo_gpu::try_norm_residual_affine` and `try_gated_residual_add` across inference,
  training, and both `grad_checkpoint` passes — consistently decomposing to `try_gated_residual_add` + `layer_norm_f32`
  on 8-buffer WebGPU adapters in both checkpoint passes, keeping `n2` in `F32` under active AMP so `fc1` backward
  preserves `F32` gradients, and accumulating `proj`/`fc2` residual `delta + bias` in `F32` rather than rounding an
  intermediate `F16` bias add), opt-in training-only per-block gradient checkpointing (`grad_checkpoint` via
  `folo_nn::checkpoint_module`, reflected in `auto_batch/footprint.rs` with zero `no_grad`/`ForwardPlans` overhead and
  omitted from inference `ModelConfig`), and Apache-2.0 DINOv2 transfer weights (`bench/distill/convert_dinov2_backbone.py`),
  `sta_rich` (`model/v2/vit_backbone/rich_sta.rs`) refines the ViT detail stream with zero-init residual blocks at
  strides 4, 8 and 16 and a gated stride-4 to stride-8 injection, all folded away by `fuse()`,
  `convnext_backbone` (`"convnext_t"`, `"convnext_s"`, `"convnext_b"`, `model/v2/convnext_backbone/`) swaps `BackboneV2`
  for a `ConvNeXtBackbone` with pretrained stages at the native strides 4 to 32 and one `1×1` lateral per level, with
  `grad_checkpoint`, AMP, `ForwardPlans`, ONNX export and weights from `scripts/convert_backbone.py` (docs/MODEL.md §11.8),
  and `sparse_refine_k` (`16..=512`) + `sparse_refine_layers` (`0..=4`) + opt-in `sparse_refine_iter` attach `SparseQueryRefiner`
  (`head.sparse.*`, `model/v2/sparse_refine/`) for top-K multi-scale 9-point box-edge bilinear sampling, optional
  iterative per-layer box re-sampling (`iter_gamma0..iter_gamma{L-2}` zero-init LayerScale gates), and
  geometry-biased cross-object query self-attention with zero-init `scatter_add` residual updates, plus opt-in
  training-only intermediate-layer auxiliary deep supervision (`sparse_aux_gain`) and Contrastive Denoising Training
  (`sparse_cdn_gain`, `sparse_cdn_groups`, `model/v2/sparse_refine/cdn/{mod,loss,staging}.rs`) with zero inference parameters or overhead.
- **Opt-in Looped-FDR & Birkhoff neck mixing (`fdr/`, `mhc.rs`):** both default off (`fdr_loops = 0`,
  `mhc_neck = false`, omitted on serde for 100% backward compatibility with existing `.folo` checkpoints) and are
  zero-initialized for exact step-0 identity:
  - `LoopedFdrHead` (`fdr_loops >= 1`, `<= 8`): runs weight-shared residual refinement across loop steps and pyramid
    levels (`+6,448` fused params on `folo2-n` `nc = 80`), extracting an 8-channel scale-invariant localization summary
    `[4 expected edge distances, 4 Shannon entropies]` from `softmax(L^{(k)})`, modulating with per-step learned FiLM,
    and emitting training-mode `aux_box_raw` for GO-LSD self-distillation. During GPU training (`is_grad_enabled()`),
    `fdr_summary`, `fdr_edge_sample`, and `FdrStepFilm` execute in fused differentiable GPU kernels
    (`folo_gpu::try_fdr_summary`, `folo_gpu::try_fdr_edge_sample`, `folo_gpu::try_fdr_film_silu`) saving only
    native-dtype inputs on the autograd tape with zero `[B, C, H, W]` `F32` intermediates. During inference
    (`!is_grad_enabled()`), `fdr_summary` and `fdr_edge_sample` execute in a single pass on CPU (AVX2+FMA/scalar) or
    GPU (`folo_gpu::try_fdr_summary`, `folo_gpu::try_fdr_edge_sample`), `in_proj` uses `conv2d_act_cat` to skip
    materialising `cat(feat_box, summary)` while `edge_proj` and the delta projections fuse their residual additions
    via `conv2d_add`, `FdrStepFilm` folds into `dw_conv` (cached
    per step keyed by tensor IDs and storage versions so `.folo`/ONNX weights stay untouched) for a single fused
    `conv2d_act(..., SiLU)`, delta projections fuse their residual additions via `conv2d_add`, and when
    `fdr_loops == 1` candidate-first prediction skips dense `box_delta`, `iou_out`, and `iou_delta` over the full grid
    (evaluating them strictly at surviving class sites on CPU and via `folo_gpu::try_conv1x1_sites_add` on GPU across
    both `o2m` and `o2o`, with `ForwardPlans` replay).
  - `BirkhoffNeckMix` (`mhc_neck = true`): applies a differentiable 4-step Sinkhorn-Knopp `3×3` doubly-stochastic
    mixing matrix (`H >= 0`, `H 1 = 1`, `H^T 1 = 1`, `‖H‖₂ ≤ 1`) over globally pooled `{P3, P4, P5}` scene descriptors
    (`+12,729` params on `folo2-n`, bringing combined fused `folo2-n` to `2,000,169` params — `408,763` below
    YOLO26n's `2,408,932`). During inference (`!is_grad_enabled()`), the constant `[3, 3]` `F32` Sinkhorn matrix `H` is
    cached keyed by `mix_logits` `(device, dtype, id, storage_version)`, and `FullPadGate × BirkhoffNeckMix` fuses via
    linearity of spatial mean (`mean(g_pad · x) = g_pad · mean(x)`) into one channel-scale pass per level (GPU
    `folo_gpu::try_channel_scale_f32_gate`, CPU AVX2, and CPU INT8 C4 dequantisation folding). Both (and all v2
    frontier extensions) export cleanly to ONNX opset-17 (`export/onnx/v2.rs`, `export/onnx/v2_frontier.rs`).
- **Small inference fusions (`blocks.rs`, `v2/blocks.rs`):** `HyperContext::out_proj` and v1 `PsaBlock` fuse residual
  projections via `conv2d_add`, and CPU `Sppf` runs an L1-hot single-pass separable 3-stage `sppf_max_pool_f32`
  bit-exact with three chained `max_pool2d(k, 1, k/2)` passes.
- **End-to-end runtime parity (`detector.rs`, `v2/io.rs`, `train/`, `val/`, `predict/`):** `FoloV2Model` implements
  the full `.folo` IO lifecycle (`save`, `export` folding `WS-QARepConv3x3` + BatchNorms in `F32` before writing,
  `from_file`, `open`, `open_on`, `from_file_for_inference`, `transfer_from` with cross-class `o2o` class-output
  skipping and `o2m → o2o` head copy). Unified `Detector` (`V1(Box<FoloModel>)` | `V2(Box<FoloV2Model>)`) wires
  `folo2-n/s/m/l/x` through `Trainer` (including EMA, MuSGD `.cls` LR boost, MAL bias prior, dense/BCKD/GT-verified
  distillation with same-family and cross-family teachers, bit-exact checkpoint save/resume preserving v2 flags, and
  `iou_quality_loss` supervision when `iou_head = true`), `auto_batch` VRAM probing (`analyze_folo_v2_model` matching
  exact parameter counts across all 5 scales), `validate_v2` / `validate_detector` (including `ValConfig::eval`
  per-image error diagnosis and `iou_raw` score fusion), and `Predictor` (`open` auto-dispatch, `new_v2`, GPU
  `ForwardPlans` and candidate-first prediction in `v2/lazy_gpu.rs`, `predict`, `predict_batch`, SAHI
  `predict_tiled`, and TTA).

### int8 inference (`model/quant/`)
Post-training CPU int8 quantisation of the backbone and neck for both FOLO v1 (`folo-*`, layers 0–22, `walk/mod.rs`,
`exec/mod.rs`) and FOLO v2 (`folo2-*`, `walk/v2.rs`, `exec/v2.rs`; the head stays `f32`, MODEL.md §9.6).
A shared zero-allocation graph walk (`walk/`) drives calibration, sensitivity analysis, execution, and reference:
- **Calibration & sensitivity (`calib.rs`, `sensitivity.rs`):** `Calibrator` runs two `f32` passes over sample images
  (min/max, then 2048-bin per-tensor and 256-bin per-channel histograms, counted channel by channel on the CPU pool
  in `calib/stats.rs` with the same result on any thread count) and `Calibrator::finish` returns a `VERSION_V2`
  `Calibration` with per-channel `channel_ranges` and `u8_stem: true` (`f32_convs` empty, `weights: None`). `calibrate`
  attaches the 64-bit FNV-1a weight fingerprint; `calibrate_sample` wires sensitivity-aware selective `f32` via
  `Calibration::with_sensitivity_f32` (`SensitivityPolicy::default()`), ranking eligible convs by folded-weight SQNR
  under a 5% MAC budget with atomic residual-bottleneck pairing and head-facing `neck.out5.cv2` (`with_p5_tail_f32` /
  `default_sensitivity_f32_convs` remain available for explicit P5-tail selection). `Calibration::store` serializes
  `folo.quant` (used by `folo quantize`), and loading remains backward-compatible with `VERSION_V1` per-tensor files.
- **Execution (`exec/{mod.rs, act.rs, plan.rs, v2.rs}`, `pool.rs`, `cache.rs`):** `Int8Plan` executes on `folo_core::cpu::q8` C4 buffers and `QConv`
  kernels (512-bit AVX-512 VNNI, 256-bit AVX-VNNI / AVX-512 VNNI VL, exact AVX2 `vpmaddwd`, Wasm SIMD128, or portable
  scalar fallback; with per-part concat scale decoupling, packed weights
  cached on each weight tensor via `Tensor::derived_f32`, bias fingerprints cached on each bias tensor, a single FNV-1a
  boundary table with precomputed half-split hashes and per-part max scales, and cached uniform grids for `VERSION_V1`
  checkpoints). Each forward checks out a warm `ScratchPool` from `Int8Plan` that reuses C4 `Vec<u32>` activation
  buffers across layers and calls with zero per-layer `Arc` allocations (`Int8Plan::scratch_stats`) and caches per-step
  packed `QConv`/`QStem` handles and boundary slots keyed by tensor `(id, storage_version)` to skip repeated `derived_f32`
  mutex locks and boundary-name hashes on steady-state forwards. On `folo2-*`, AVX2 `pack_rgb0_to_spd12_c4` and
  `space_to_depth2_c4` pack the direct `u8` `SPD(2×2)` stem and `P2 → P3` C4 phases directly without scalar byte shifts.
  Activations produced by `f32` convs, an `f32` stem, or deferred `quantize` boundaries stay in unquantised `f32` until
  an int8 conv consumes them; int8 producers whose downstream consumers all run in `f32` (such as `neck.out5.cv2` into
  the head, `neck.down4` into an `f32` `neck.out5.cv1`, or a conv feeding an `f32` bottleneck `cv2`) write `QOut::F32`
  directly without a `u8` round-trip, while `upsample2_for` and `SPPF`/`C3k2` `ensure_u8` quantise deferred `f32`
  inputs once at the smaller resolution before `q8::upsample2`, `q8::max_pool`, or `narrow`. P3 and P4 (`x16`/`x19`) are
  dequantised while L2-hot right after `neck.down3`/`neck.down4` so their C4 buffers recycle immediately.
  In `Attention` (`blocks.rs`, shared with `walk/`), eval-mode CPU `F32` forwards fuse `q^T k`, in-place scaled
  softmax, `v @ attn^T`, and depthwise 3×3 `pe(v)` accumulation without intermediate Q/K/V/transpose/PE allocations.
  When `u8_stem` is enabled, the stem is eligible (`stem_int8_able`), and it is not listed in `f32_convs`,
  `features_rgb0_u8` runs `q8::stem_u8` directly on packed `[R, G, B, 0]` bytes from `Letterbox::apply_rgb0_u8`
  without materialising an `f32` image (falling back to `f32` otherwise).
- **Reference (`fake.rs`):** `FakeQuant` runs `f32` convolutions on the same quantisation grids, consumer-aware
  `conv_f32_out` boundaries, and lazy `f32` activations for parity checks.

## The loss
- Task-aligned assigner (TAL: `score^alpha * max(CIoU, 0)^beta`, top-k), BCE classification on aligned targets,
  CIoU box loss and DFL, weighted 7.5 / 0.5 / 1.5 by default.
- On the CPU `folo_vision::loss` (`loss/assignment.rs`, `assign.rs`) runs a grid-indexed, candidate-only TAL
  assigner on the detached head outputs: each ground-truth box directly indexes only the anchor rectangle covering its
  centre region per feature level (`level_candidate_rect`), and `decode_masked_channel_major` lazily decodes DFL box
  logits (streaming active runs linearly with `fast_exp`) only at anchors inside at least one GT candidate mask —
  bit-identical to a full-grid decode while skipping background anchors. It then builds the loss terms from folo-core
  tensor ops (fused custom ops for the full-size BCE and gather), so gradients flow into both head branches.
- On a GPU, when `device_loss_supported` holds (`cls_loss ∈ {Bce, Vfl, Qfl}`, `box_loss ∈ {Ciou, Rpiou, Saeiou}`,
  `topk ∈ 1..=64`, `topk2 != Some(0)`, `reg_max ∈ 2..=32`), the whole loss runs as folo-gpu kernels
  (`folo_gpu::detect`: assigner, fused BCE/MAL/VFL/QFL classification, fused CIoU/R-PIoU/S-AEIoU + DFL/OT-DFL/CRPS-DFL
  with a hand-written backward, as one custom op) and only the reported items are read back.
- **Opt-in assigner, loss & distillation options (`assign.rs`, `loss/terms/`, `loss/device.rs`, `loss/distill/`):**
  all default to off:
  - *Assigner (CPU + GPU parity):* `TalConfig.eps_free` removes `eps` attenuation on small-box targets via
    `(m / m_max) * u_max`; `TalConfig.nwd_weight` blends Plain-IoU with Normalized Wasserstein Distance (`C = 12.8 px`)
    using scale weight `λ(s_g) = λ₀ · exp(−(s_g / 24)²)`; `TalConfig.stal_min_px > 0` enables Small-Target-Aware Label
    Assignment (STAL, CPU + GPU native), guaranteeing ground-truth boxes with `sqrt(w · h) < stal_min_px` receive NWD
    similarity scoring, nearest-anchor candidate backfill, and post-conflict positive rescue so sub-stride objects are
    never starved of positive gradients.
  - *Classification terms:* `LossConfig.mal_gamma > 0` enables Matchability-Aware Loss (`p^γ · softplus(x)`
    on background negatives, unweighted BCE on positives; requires `cls_loss == Bce`; CPU + GPU fused);
    `LossConfig.cls_loss = ClsLossKind::Vfl` selects Varifocal Loss (quality-weighted `t · BCE(x, t)` on positives and
    `vfl_alpha · p^vfl_gamma · softplus(x)` on negatives; defaults `0.75` / `2.0`, requires `mal_gamma == 0`; CPU + GPU
    fused in `det_bce_fwd.wgsl` / `det_bce_bwd.wgsl`); `ClsLossKind::Qfl` selects Quality Focal Loss
    (`|t − p|^qfl_beta · BCE(x, t)`, default `qfl_beta = 2.0`, requires `mal_gamma == 0`; CPU + GPU fused in
    `det_bce_fwd.wgsl` / `det_bce_bwd.wgsl`).
  - *Box & DFL terms:* `LossConfig.box_loss` selects `Ciou` (default), `Rpiou` (purely algebraic Rational-Focal
    Edge-Decoupled IoU: `rpiou_beta`, `rpiou_kappa`, `rpiou_delta`; CPU + GPU fused), `Saeiou` (Scale-Normalized
    Algebraic Edge IoU, `saeiou_loss`: scale-normalized focal-IoU + shape-weighted per-edge inverse-sqrt penalty
    reusing `rpiou_beta = 0.5`, `rpiou_kappa = 2.0`, `rpiou_delta = 0.5`, zero `atan`/`exp`, sharing R-PIoU's
    dominant-bin-centered exponent-split DFL Jacobian in GPU backward; CPU + GPU fused), `InnerCiou` (Inner-CIoU using
    auxiliary boxes scaled by `inner_ratio` in `[0.5, 1.5]`, default `0.7`),
    or `WiouV3` (Wise-IoU v3 dynamic non-monotonic focusing: `wiou_alpha = 1.9`, `wiou_delta = 3.0`,
    `wiou_momentum = 0.01`, running `L_IoU_bar` persisted in checkpoints as `folo.wiou_iou_mean` and, for `head = "o2o"`,
    `folo.wiou_iou_mean_o2o`);
    `LossConfig.nwd_weight` adds the scale-adaptive NWD box blend (using the `sqrt(W_2² + 1e-6)` smoothed form
    matching `det_box.wgsl` for CPU/GPU parity); `LossConfig.dfl_ot_weight > 0` adds an exact `O(R)`
    log-space 1D optimal-transport cumulative tail barrier to DFL (when `reg_max > 2`: host `f64` custom op
    `ot_dfl_tail` on CPU, fused in `folo_gpu::detect` on GPU when `device_loss_supported` holds, or host `f64` readback
    on the GPU fallback path when foreground anchors exist); `LossConfig.dfl_crps_weight > 0` adds a closed-form `O(R)`
    1D excess CRPS / squared Energy Distance term over dual-ended CDF masses `F_k` and `S_k` (any `reg_max >= 2`: host
    `f64` custom op `crps_dfl` on CPU, fused in `det_box.wgsl` on GPU when `device_loss_supported` holds, or host `f64`
    readback on the fallback path); `LossConfig.golsd_weight > 0` (`loss/terms/golsd.rs`, `go_lsd_loss` /
    `go_lsd_loss_for_assignment`, and zero-sync fused GPU `folo_gpu::detect::go_lsd_loss` directly on device `Assignment`
    during GPU training) adds Global Optimal Localization Self-Distillation (temperature-scaled KL divergence
    at `golsd_temp`, default `2.0`, from the detached final-loop DFL distribution back into earlier `aux_box_raw`
    iterations on foreground anchors when `fdr_loops >= 1`). `InnerCiou` and `WiouV3` run through the host-assigner + `loss_with_assignment`
    path (device-generic tensor composites with foreground host `atan` / focusing-gain readback; `Vfl` and `Qfl` only
    fall back there when paired with a host-only box loss or out-of-range `topk`/`reg_max`).
  - *Distillation (`loss/distill/`, `train/teacher/`):* dense teacher output KD (MODEL.md §8.9, fused GPU path in
    `distill/fused.rs` including zero-sync device-normalised `distill_loss_fused_device` / `cross_kd_loss_fused_device` /
    `iou_distill_loss_with_inv_normaliser`), multi-teacher `F32` logit ensembles (`train/teacher/` via comma-separated
    `distill.teacher`, equal-weight by default or opt-in `DistillConfig.teacher_weights` normalized in `f64` with
    subset renormalization for `iou_prob`), `DistillConfig.bckd_gamma > 0` (BCKD focal disagreement weighting `sg(|p_S − p_T|^γ)` with
    positive teacher clamping), `DistillConfig.background_cls_scale` (classification KD multiplier on unassigned
    anchors, using the one-to-many TAL assignment for both ordinary KD and CrossKD), `DistillConfig.gt_verify` (positive-only GT-verified DFL KD gating where
    `IoU(b_T, g) > IoU(b_S, g) + 0.02` and `IoU(b_T, g) > 0.50`, weighted by `IoU_T − IoU_S`), Channel-Wise Knowledge
    Distillation on `[P3, P4, P5]` neck features (`distill/cwd.rs` `cwd_loss`, `distill.cwd_gain` / `cwd_temperature`),
    and Box + Cls CrossKD (`distill/cross_kd.rs`, `distill.cross_kd_gain`, `folo2-*` teacher with `folo-*` or `folo2-*`
    student) using the zero-adapter fast path when intermediate `(c_box, c_cls)` widths match or training-only `1×1`
    `DistillAdapters` (`distill/adapters.rs`, persisted under `distill_adapter.*` in checkpoints only) across mismatched
    widths or families. In `train/epoch/mod.rs`, `distill.anneal` controls how detector and feature-bank gains
    reach `distill.close_scale`. The default `none` applies a step at mosaic closure. `linear` and `cosine`
    decay from epoch zero to the first closed epoch, or to the last epoch if mosaic never closes.
    Each epoch calls `DistillConfig::scaled` for active distillation, including P3, P4 and P5 cosine gains
    and the P5 patch affinity gain. Resume derives them from the original recipe and current epoch (MODEL.md §8.9).

## Box ops, NMS and metrics
They work on plain slices so they are reusable everywhere: IoU / GIoU / DIoU / CIoU (`boxes::iou` computes enclosing
boxes and overlaps in `f64` for stability on degenerate, tiny, and huge boxes; `boxes::ciou_eps` preserves the exact
§7.2 `f32` order on valid in-range boxes `≤ 1e15` with an `f64` guard outside it), xywh↔xyxy, DFL decode (`decode.rs`:
on `x86_64` with runtime-detected AVX2, `avx2_16` accelerates `reg_max == 16` `softmax_expectation`, `softmax_moments`,
and `softmax_moments_and_entropy` in two 8-lane registers using degree-5 minimax `exp_neg8` with no libm calls, falling
back to scalar on non-finite logits; `folo-vision --bench post` `decode_head` median `1.049 ms`, `TAL assign`
`0.215 ms`), class-aware batched NMS (`nms/kernel.rs`: AVX2-vectorised SoA suppression loops on x86-64, plus opt-in
`NmsKind::Diou` DIoU-NMS; `nms/soft.rs`: opt-in `NmsKind::{SoftLinear, SoftGaussian { sigma }}` Soft-NMS, which skips
the decay math for boxes that do not overlap), COCO-style mAP@0.5 and mAP@0.5:0.95 (101-point interpolation),
precision / recall / F1 curves, confusion matrix.

When there are at least 128 candidates and at least four times as many candidates as `max_det`,
greedy IoU and DIoU NMS first sort only the best `2 × max_det` candidates. Ties still favor the
earlier input index. Once that group yields `max_det` survivors, no lower-ranked box can change
the result. Fusion still assigns every suppressed box to its first matching winner, including boxes
outside the sorted group. If overlap leaves too few winners and more are possible, NMS makes the
group four times as large and tries again. Once the group holds more than an eighth of the candidates, or when fusion
tracks the winners, the next try sorts the full list. Soft-NMS and Matrix-NMS keep their own ordering.

The fast paths return the bits of the plain definition. Candidate extraction tests 16 scores at a time against the
lowest class threshold and looks closer only where one reaches it. The AVX2 IoU pass divides only in blocks where some
`inter >= iou * union`, which correct rounding makes a necessary condition. The DIoU pass uses an `f32` IoU, with a
margin above its rounding error, to pick the boxes that get the exact `f64` check. Class buckets run in parallel only
when a call has enough box pairs to repay waking the thread pool.

`Evaluator` (`metrics/`) and `CocoEval` (`cocoeval.rs`) reuse scratch buffers across images (packing sort keys into
register-sized `(u64, u32)` tuples sorted in place without indirection) and accumulate AP in a single pass.
`Evaluator::add_batch_par` takes a batch of `(image id, predictions, truths)` and matches its images on the rayon pool
(`metrics/matching.rs`), then folds the results back in input order, so the report is bit-identical to calling
`add_image` / `add_image_with_id` once per image. Batches of fewer than 4 images, or with fewer than 2048 boxes in total
(1024 with diagnostics on), run serially, which takes no longer. `folo val` and epoch validation score every batch
through it.
When `EvalConfig::record_diagnostics` is enabled (opt-in via `EvalConfig::with_diagnostics()`, zero overhead when off),
`Evaluator` also records per-image error breakdowns (`eval::ImageDiagnostics`: TP, FP, FN, localization errors, class
confusions, duplicate predictions, background FPs, per-image F1, and mean TP IoU) across both sequential
`add_image` / `add_image_with_id` calls and parallel `Evaluator::merge`, and exposes `worst_images(top_k)` on both
`Evaluator` and `EvalReport` to surface failing images worst-first.
[METRICS.md](METRICS.md) defines exactly how mAP is computed.

### Diagnostic plots (`plots/`)
`folo_vision::plots` draws the images people look for after a run, in Rust, with no Python or plotting library. Every
function returns a `folo_data::Image`.

| Function | File | Shows |
|---|---|---|
| `plot_training_results` | `results.png` | Box, cls, dfl and total loss, precision, recall, mAP@50 and mAP@50-95 per epoch, each with its best epoch ringed |
| `plot_pr_curve` | `PR_curve.png` | Precision against recall at IoU 0.5: the mean, and up to ten named classes with their AP@50 |
| `plot_f1_curve` | `F1_curve.png` | F1 against confidence, with the threshold that maximises the mean F1 |
| `plot_confusion_matrix` | `confusion_matrix.png`, `confusion_matrix_normalized.png` | Predicted against true classes as counts, or as shares of each true class |
| `plot_label_correlogram` | `labels.png` | Boxes per class, box shapes, a heatmap of box centres and one of box sizes |
| `plot_batch_mosaic` | `train_batch0.jpg`, `val_batch0_pred.jpg` | A batch as a contact sheet with boxes, class names and confidences |
| `draw_segment_mosaic` | any | The same with the pixels of each mask tinted and its edge drawn |
| `draw_pose_mosaic` | any | The same with limbs and keypoints; a keypoint labelled as hidden is a ring |
| `draw_obb_mosaic` | any | A batch with rotated boxes, class names and confidences |
| `draw_classify_grid` | any | Images with their predicted class, whether it is right, and a bar for each of the up to five most likely classes |

`write_eval_plots(dir, &report, &names)` writes the four plots of an `EvalReport`. `write_run_plots` adds `results.png`
from `EpochRecord`s, which convert from the run's `epoch` events. `write_plot` saves any image as PNG or JPEG. Each file
is written beside its destination and renamed over it, so a viewer never opens half an image.

Validation writes the plots of its report when `ValConfig::plots_dir` names a folder. Before it reads the
first image, it creates the folder and tries to write to it, so a folder that cannot be used fails at once. A plot that
cannot be written at the end, for example to a full disk, is an error too, and the result is lost. To keep it in any
case, leave `plots_dir` unset and call `write_eval_plots` with the report. By default nothing is drawn, and the plots
change neither the report nor `ValResult::seconds`. The CLI does not set it yet.

Training draws the plots of its run with `--set plots=true` (`TrainConfig::plots`, off by default):

| File in the run folder | When |
|---|---|
| `labels.png` | At the start, from the training labels that the run uses |
| `train_batch0.jpg` | With the first batch: up to 16 of its images as the model gets them, augmented, with their boxes |
| `results.png` | After every epoch |
| `PR_curve.png`, `F1_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png` | After every epoch that is the best so far, so they belong to `weights/best.folo` |

A thread draws the plots of an epoch while the next one trains. If it is still busy when an epoch ends, the next epoch
or the end of the run catches up. A plot that cannot be written, for example because another program has the file open,
is a warning in the log and is tried again after the next epoch. It never stops the run and does not cost the other
plots. On Windows, each plot that is locked when a run ends can delay the end by about 20 seconds. A resumed run keeps
the first two files and takes the earlier epochs of `results.png` from `metrics.jsonl`. In a swarm, only the first
worker draws.

```rust
let cfg = ValConfig::new(640, 16).with_plots_dir("runs/val".into());
let result = validate_detector(&model, dataset, &cfg)?; // also writes runs/val/PR_curve.png and three more
```

```rust
use folo_vision::plots;

let report = evaluator.compute();
plots::write_eval_plots(run_dir, &report, &class_names)?;
let labels = plots::plot_label_correlogram(&boxes_per_image, &class_names);
plots::write_plot(&run_dir.join(plots::LABELS_FILE), &labels)?;
```

The sheets for masks, poses and rotated boxes take labels and predictions alike: `SegmentOverlay`, `PoseOverlay` and
`ObbOverlay` convert from both, for example from `SegTruth` and `SegDetection`. Predicted keypoints with a score below
0.5 are left out. Limbs are pairs of keypoints; `skeleton_limbs(n)` has them for COCO's 17 and for the 13 of the
synthetic figures. `draw_classify_grid` takes `ClassificationResult`s and the true classes, if there are any.

```rust
let found: Vec<Vec<PoseOverlay>> = poses.iter().map(|p| p.iter().map(PoseOverlay::from).collect()).collect();
let limbs = plots::skeleton_limbs(model.layout().num_keypoints());
let sheet = plots::draw_pose_mosaic(&images, &found, limbs, &class_names, 16);
plots::write_plot("val_batch0_pred.jpg".as_ref(), &sheet)?;
```

- **Many classes.** The curve plots name the ten classes with the most ground-truth boxes and draw the others as thin
  grey lines. The confusion matrix shows up to 40 classes. Past that it keeps the 39 with the most true boxes and sums
  the rest as `other`, so no box is lost. The diagonal cell of `other` also holds mix-ups between the summed classes; a
  note under the matrix says how many of its matches are correct. Its sums do not set the colour scale, which would make
  every single class pale.
- **Colour scales.** The normalised matrix is linear. The matrix of counts and both label heatmaps use a square root, so
  rare cells stay visible next to a dominant one.
- **Missing data.** An empty evaluation, a run without epochs and an empty dataset give a plot that says so. Values that
  are not finite leave a gap in a curve. `labels.png` leaves out boxes with such values or without a positive size and
  counts them in its title. A confusion matrix from a damaged report file, which lacks cells or has counts that do not
  add up in 64 bits, is not drawn; the image says so.

The colours are the light theme of the [design system](../design/README.md): a class has the same hue here, in Studio
and in Desktop. Text uses two bitmap fonts with the printable ASCII characters. Accented letters of Western European
languages lose their accent. A class whose name has any other character is shown as `class N`, since such names would
look alike.

### Cluster box fusion and calibrated scoring (`fusion/`, `nms/mod.rs`)
Opt-in post-processing on `o2m` NMS clusters (MODEL.md §9.4, configured via `NmsConfig::fusion` and `NmsConfig::score`):
- **Box fusion (`BoxFusion`):** `Vote` (score-weighted box voting), `Dfl` (score × per-side DFL precision from
  `decode::side_precision`), `Sebf` (Student-t Exclusive Box Fusion: 1-step Student-t `ν = 3` IRLS weighted by
  `score · IoU^4 · side_precision` restricted to each kept box's NMS-owned cluster from `nms_sorted_with_owner`), and
  `W2` (`fusion/wasserstein.rs`, exact closed-form 2-Wasserstein Gaussian box barycenter modeling boxes as
  `N((cx, cy), diag(w²/12, h²/12))`, linear in `(cx, cy, σ_x, σ_y)` with harmonic per-axis DFL precision weighting on
  exclusive NMS clusters).
- **Score rules (`ScoreRule`):** `Consensus` (cluster mass scaling), `Elc` (Exclusive Logit-Space Consensus preserving
  the `[0, 1]` score scale), `DflConsensus` (adds scale-free fused DFL excess-std), `DflRepulse` (power-weighted
  support `s^1.5`, 4-side DFL Shannon entropy, cross-stride agreement, and greedy sequential log-survival soft
  repulsion `γ = 2.5`), and `DflCgr` (Confidence-Gated Repulsion: `p_m^0.25` suppressor confidence gating with
  `γ = 3.0`, best paired with `Sebf`). `DflCgrDiou` uses positive DIoU. `DflLoop` uses the same initial logits
  and [four rounds of feedback](notes/loop-decoder.md) between nearby same-class boxes.
  `DflRank` reads those scores, cluster geometry and up to 24 senders across classes
  with a [frozen COCO-trained readout](notes/rank-decoder.md). Missing entropy or
  stride data leaves the DFL-Loop scores unchanged.
  Single-label calibrated rules lower pre-NMS candidate extraction to
  `CALIBRATED_PRE_CONF = 0.10` when `conf > 0.10` and post-filter at `conf`.
- **FOLO v2 IoU-head score fusion & post-rank calibration (`model/v2/iou.rs`, `NmsConfig::iou_rank_blend`):**
  `PredictConfig::iou_alpha` and `ValConfig::iou_alpha` (CLI `--iou-alpha`, default `0.5`, in `[0, 1)`) control
  pre-NMS fusion `p_cls^(1 - alpha) * sigmoid(iou_raw)^alpha`. Setting `iou_alpha = 0.0` skips pre-NMS IoU fusion
  (and skips downloading `iou_raw` when neither blending nor a 27-feature table needs it), matching
  an `iou_head = false` checkpoint bit-for-bit so `DflRank` sees unshifted `p_cls` logits. Opt-in
  `NmsConfig::iou_rank_blend` (`PredictConfig::iou_rank_blend`, `ValConfig::with_iou_rank_blend`, CLI
  `--iou-rank-blend` in `[0..=1]`, default `0.0`; requires `iou_alpha == 0.0` to avoid double-applying `p_iou`) passes
  per-anchor `iou_logits` through `DflInputs` and blends
  `sigmoid(logit(p_rank) + beta * (logit(p_iou) - logit(p_cls)))` via `blend_rank_iou_score` after `DflRank` /
  `DflLoop` rescoring. For single-label GPU prediction at `iou_alpha == 0`, both blending and 27-feature
  DFL-Rank select candidates by class score alone. The first compact readback includes the raw IoU logits
  in their original precision. Rescoring looks them up by image and original anchor after sorting. Single-label
  inclusive thresholds keep dense decode. `examples/candidate_dump.rs` supports both `folo-*` and `folo2-*`, stores `iou_logit` in word 2
  of `anchors.bin` (`has_iou_head: true`), and `fusion/rank/fit.rs` (`FOLO_RANK_WITH_IOU=1`) + `bench/fusion/train_rank.py`
  (`--with-iou`) emit 27-feature `RankTable<27>` modules (`fusion/rank/mod.rs`) or JSON reports (`iou_logit`,
  `cluster_mean_iou_logit`).

## The Trainer
`folo_vision::train::Trainer` implements MODEL.md §8.

### Synchronous local SGD

`TrainOptions.swarm` supplies a zero-based rank, group size and an `Exchange` for both
[Colab swarm training](CLOUD.md#train-one-detector-on-a-colab-gpu-swarm) and local multi-GPU training
(`train/local_swarm/`). For local machines with multiple GPUs, `LocalExchange` implements `Exchange` in-process
over `Mutex + Condvar` with zero networking, deterministic rank-ordered `f64` weighted reduction (matching the remote
reducer bit-for-bit, rayon-parallelized above 32,768 elements), follower `GradScaler` collection, leader `Boundary`
broadcast, per-rank phase/epoch tracking for deadlock-free cross-collective and epoch mismatch rejection, and a
lock-free `Exchange::is_aborted` signal so healthy ranks bail out after their current batch when a peer fails
mid-epoch. `LocalSwarmTrainer` (`train_local_swarm` / `resume_local_swarm`) spawns one thread per local device,
partitions CPU `DataLoader` workers across ranks (restoring the full count on rank 0 for validation and checkpoints),
shares one `folo_data::RamCache` across all ranks under `--cache ram`, coordinates shared per-GPU `auto_batch` probing
across heterogeneous cards, wires rank-0 validation, checkpoints and `EventSink`, and joins every thread before
returning. `parse_device_list` and `resolve_devices` (`train/device.rs`) parse `gpu:0,1,...` and `gpu:all`
(deduplicating cross-backend views per physical card signature while preserving both identical multi-GPU cards and
distinct cards on different backends, with the card `FOLO_GPU_ADAPTER` picks at `gpu:0`) and fall back to the
zero-overhead single-device `Trainer` path (normalizing single-GPU `gpu:all` to its `gpu:<n>` ordinal in checkpoints)
whenever only one GPU is selected. When a rank fails, rank 0 reports the end of the run after every rank has joined:
the `failed` status keeps the failing rank's error code, and the resume command names the last checkpoint rank 0
saved. The data loader partitions a
shared permutation. Each rank runs ordinary local optimizer steps. The largest shard determines the common
schedule, optimizer choice and EMA window. Intermediate synchronizations average the live parameters and
BatchNorm buffers after every 128 accumulation windows shared by all ranks. An epoch ends with a mean
weighted by shard size that also covers optimizer slots, EMA, WIoU statistics and loss. Workers exchange finite
f32 blocks of up to 8 MiB. Rank zero sums in rank order in f64 and broadcasts the f32 result.

Rank zero validates and publishes the checkpoint. Its early-stop decision, optimizer and schedule counters
and per-parameter AdamW step overrides govern the next epoch, including after uneven tails. For mixed
precision, rank zero collects the loss scalers before validation. All ranks and the checkpoint adopt the
smallest scale, the shortest growth progress and the largest skip counters. A follower's overflow therefore
persists across the epoch boundary. Followers can wait for validation until the run's remaining budget expires.
Resuming requires the saved group size. Using the model as starting weights permits a different size.

### Training loop
- **Initial EMA.** The trainer draws the live detector's weights from the configured seed. When EMA is
  enabled, it builds a separate unfused detector with placeholders for the random weights. It copies every
  parameter and BatchNorm running statistic from the live detector into the shadow before use. A resumed
  run restores the saved EMA weights, update count and decay settings from its checkpoint.
- **Data to step:** folo-data's `DataLoader` (seeded per epoch and sample, so batches do not depend on the worker
  count; with opt-in `TrainConfig.repeat_factor_t` in `[0, 1]` for constant-length class-balanced Repeat-Factor
  Sampling on the training split only, and opt-in `TrainConfig.multi_scale` in `[0, 0.5]` and `multi_scale_interval`
  dynamically jittering batch resolution on stride-32 bounds while trimming GPU pool budgets and capping teacher
  `ForwardPlans` per scale) →
  tensors → train-mode forward → loss → backward into a `GradAccumulator` (nominal batch 64) → schedule (warmup +
  linear / cosine / WSD / cosine_restarts / polynomial / one_cycle, in optimizer steps), global-norm clipping, SGD /
  AdamW / MuSGD (including opt-in **NorMuon** `musgd.normuon_beta2` and **Cautious MuSGD** `musgd.cautious`) with
  `decay` / `bn` / `bias` groups (`auto` picks per §8.2), EMA (`TrainConfig.ema_mode`: `EmaMode::Legacy` exponential
  ramp by default, or opt-in `EmaMode::Power` `PC-PEMA` with prior shift `t_0 = 0.0` from scratch or `warmup_iters` /
  `max(round(0.03 * total), 1)` on `--weights` transfer, stepped via `ema.update_with_lf(&self.model, lf)`), and opt-in
  clean-batch EMA BatchNorm recalibration (`train/bn_recal.rs`, `recalibrate_bn_stats` controlled by
  `TrainConfig.ema_bn_recalibrate_batches`, automatically skipped with an info log on closed-mosaic epochs when
  `bn_freeze_close_mosaic = true` so EMA stats stay aligned with frozen affine transforms, and keeping `backbone.*`
  frozen in eval mode while `epoch < freeze_backbone_epochs`; also reused by `folo weights soup --recalibrate-data` and
  validation-guided Greedy Model Soup `folo weights soup --greedy-data` alongside `val::validate_detector`).
  With `--greedy-data DIR --top-k K`, the command ranks candidates by validation mAP50-95 and averages
  exactly the best K with equal weights. Ties follow input order. The average can score below the best
  individual checkpoint because this mode skips greedy acceptance trials.
- **Pretrained weights (`train/transfer.rs`).** For a new run with `--weights`, the trainer builds the seeded
  detector on the CPU and sets the class priors before partial loading. It copies matching tensors and any
  requested class rows, then applies optional gauge normalization. Unmatched rows keep their seeded values
  and priors. With `transfer_match_classes=true`, so does a class bias whose weight cannot be copied
  ([class branch width](MODEL.md#class-branch-width-when-fine-tuning)). The trainer moves the resulting detector to the
  training device once and initializes the EMA from those weights. A resume restores the checkpoint's live and EMA states
  separately and skips transfer.
- **LoRA fine-tuning (`train/lora.rs`, MODEL.md §8.10).** With `lora_rank > 0`, `LoraRun::new` freezes the model after the
  transfer and attaches folo-nn's `LoraAdapters`. `project` turns the gradients of the adapted weights into those of
  the factors before they are accumulated. `stepped` writes the merged weights back after each optimizer step and
  averages the factors. The EMA model skips all tensors that do not train, and `sync_ema` writes its adapted
  weights before they are read: at the end of an epoch and before a step snapshot. The checkpoint writer makes
  `best.lora.folo` from the tensors it already has on the host.
- **Floor Conv+BN Gauge Normalization (`train/gauge.rs`):** opt-in (`TrainConfig.gauge_norm`), applied once at setup
  when a new run starts from transferred weights (skipped on checkpoint resume) via `apply_floor_gauge_norm`. For every
  unfused, bias-free `F32` `ConvBnAct` layer and every unfused `F32` FOLO v2 `WsQARepConv3x3` block (using each output
  channel's equivalent folded `3×3` filter norm `‖W_eff[c]‖₂` across `w3x3`, padded `w1x3`/`w3x1`/`w1x1`, and optional
  diagonal `gamma_id`), any live channel with `1e-4 < ‖W_c‖₂ < √2` scales all active linear branches (including
  `gamma_id[c]`) and `running_mean` by `α_c = clamp(√2 / ‖W_c‖₂, 1.0, 4.0)` and sets `running_var` to
  `α_c² · (v_c + ε) − ε` without altering `γ` or `β`, preserving eval-mode forward outputs and fused weights while
  undoing coupled weight-decay filter shrinkage. Direct calls on GPU models batch reads via `folo_gpu::download_many`.
- **Backbone learning rates and freezing** (`train/optim.rs`, `train/backbone_lr.rs`, `train/epoch/mod.rs`).
  A nondefault `backbone_lr_scale` (finite and positive) splits out `<group>.backbone` at a flat multiplier.
  With `backbone_layer_decay` below 1, the trainer creates `<group>.backbone.<distance>` groups and applies
  `backbone_lr_scale * backbone_layer_decay^distance` to the base LR and bias warmup start. Distance counts
  CNN stages or ViT blocks back from the final depth (MODEL.md §8.1). Both settings default to 1 and
  `backbone_layer_decay` must be in `(0, 1]`. The optimizer checkpoint stores each group's scaled base LR.
  `TrainConfig.freeze_backbone_epochs` (default `0`) sets `model.backbone` to eval mode and disables
  `requires_grad` on backbone parameters for epochs `0..freeze_backbone_epochs` (restored via RAII `RestoreGrad` on
  epoch exit; EMA BatchNorm recalibration also keeps `backbone.*` frozen in eval mode during those epochs).
- **Non-finite batches:** batches with a non-finite loss or BatchNorm statistic are skipped and their running
  statistics restored. At epoch entry, `RunningStats::all_finite_eval` validates any frozen eval-mode BN buffers once
  and `RunningStats::capture_training` allocates snapshot buffers once for active train-mode BNs, refreshing them in
  place with `recapture()` only when marked dirty after a finite batch and checking `all_finite_live()` without
  per-batch snapshot tensor allocations or module-tree walks.
- **After every epoch:** validation runs on a pre-folded eval clone (`FoloModel::fused_eval_clone()`, with GPU
  `ForwardPlans` enabled) of the EMA model (or live model when `ema = false`) so Conv+BN is folded once per epoch
  instead of per batch while leaving the live and EMA models untouched (on a GPU, all layers to fold are read back
  together, because folding runs on the CPU), scored with `metrics::Evaluator` (fitness
  mAP@0.5:0.95), followed by `last.folo` / `best.folo` checkpoints (complete FORMAT.md state, atomic — `best.folo` uses
  an O(1) same-filesystem hardlink + atomic rename on non-Windows with atomic-copy fallback, and an independent atomic
  copy on Windows so open readers on `best.folo` cannot block future `last.folo` writes) and early stopping. Resume from
  a checkpoint is bit-exact.
  On Windows, where the rename over `last.folo` fails while another program (a script, a virus scan) has the file
  open, it is retried for up to 10 s before the run fails with an error saying another program may hold the file
  or its permissions may not allow replacing it.
- **Events** (`status`, rate-limited `step`, `epoch`, `log`: the API.md payloads as `folo_api::RunEvent`) go to a
  callback and to the run's `metrics.jsonl`; the CLI's progress view, `--json` and the server consume them.
- **Experiment trackers** (`train/trackers/`) read the same events; see [below](#experiment-trackers).
- **Plots** (`train/plots.rs`, `plots`, off by default) of the labels, the first batch, the epochs and the best
  validation go into the run folder; see [above](#diagnostic-plots-plots).
- **Devices:** the device is a parameter. On a GPU (`place_model` moves the model; optimizer, EMA and gradient
  buffers follow) a feeder thread stages each `u8` batch, and the VFM feature targets its losses read, for upload
  while the previous step runs, accumulation and
  clipping stay on the device, and the pipelined GPU batch path (`train/epoch/step.rs`) runs with **zero mid-step host
  syncs** across all device-supported FOLO v1/v2 training configurations (`o2m`, `o2o`, `AuxBackboneHead`, fused GPU
  `iou_quality_loss`, fused GPU `go_lsd_loss`, P3/P4/P5 `vfm_cosine_loss`, raw P5 `vfm_relation_loss`, and device-normalised `teacher`
  dense/BCKD/GT-verify/CWD/CrossKD/IoU-KD): it encodes forward, every loss term, and
  `RunningStats::prepare_live_finite_check` into one non-blocking `folo_gpu::download_many_deferred` submission,
  immediately encodes and flushes `backward_consuming()` (which hands each activation's buffer to the gradients that
  follow) so the GPU never idles before backward, and collects the earlier
  submission while backward executes (dropping the freshly computed gradients and restoring `RunningStats` on any
  non-finite term without touching `GradAccumulator`).
  When the supervised assignment runs on the GPU, both the standard and pipelined steps use the same
  fused IoU-quality and GO-LSD losses with the original device target-score sum. The standard step only
  downloads an assignment if a teacher needs host targets. Host assignments retain the tensor implementations.
- **GPU Auto-Batch Prober (`train/auto_batch/`):** opt-in (`TrainConfig.auto_batch = true`,
  `auto_batch_target = 0.80` in `0.25..=0.95`), wired into `Trainer::new` before `place_model` (skipped on CPU and on
  checkpoint resume so resumed schedules stay bit-exact). Queries `folo-gpu`'s `MemoryBudget` (`memory_budget()`,
  `memory_usage()`, `estimate_max_batch`, `estimate_headroom`, `needs_reclaim`) against an analytic per-stage
  `FoloModel` memory footprint covering `f32`, `amp` (including `F32` autocast attention softmax), `o2o`, EMA,
  optimizer state (`SGD`, `MuSGD` momentum + Muon conv buffers, `AdamW`), frozen distillation teachers (resident
  single/dual-head weights, retained outputs, and forward-plan intermediates), and conv backward split-K scratch;
  respects BOTH usable VRAM and per-buffer `max_buffer_size` / `max_storage_buffer_binding_size` limits, reclaims
  cached pool buffers (`release_memory()`) when needed, selects a divisor-compatible physical micro-batch paired with
  gradient accumulation (`accumulate`, preserving `nbs = max(nbs, requested_batch)` and effective `wd_eff`) so
  effective batch size and LR schedule stay invariant, and caps `val_batch` (`chosen_val_batch`) against `F32` eval
  limits. Standalone `probe_batch_size` / `auto_batch_plan` return a serializable `AutoBatchPlan` diagnostic (also
  exposed via `Trainer::auto_batch_plan()` and `config.json`'s `auto_batch`).
  With `--batch auto` and `distill.cross_kd_gain > 0`, the planner budgets the extra gradients at the student
  head taps, the frozen primary teacher's box and class tail activations, and the cross logits and loss in F32.
  The tail reuses teacher weights and targets and skips FDR (including classification context), IoU and `o2o`.
  If either tap width differs, both branches get a trainable 1×1 projection at P3, P4 and P5. The estimate
  includes these six projections, their gradients, optimizer state and convolution scratch. Matching widths
  need only the extra graph. Standalone probes should supply the resolved student and teacher configs, including
  the primary teacher in `cross_kd_teacher_config` if a different ensemble member sets the forward budget.
  When CrossKD is enabled and neither `teacher_config` nor `teacher_arch` is set, the primary config
  also supplies the forward shape. A parameter count alone cannot specify the head widths.
- **Mixed precision** (`amp`, MODEL.md §8.8; GPU tensor cores only, else `not_supported`): the forward under
  `autocast` (f16 convs and products on tensor cores), the loss in f32 (GPU kernels read the f16 head directly; a
  host loss or distillation takes f32 copies), backward of the loss times folo-nn's `GradScaler` scale, and at the
  end of a window two-phase unscale, clip and overflow checking
  (`GradAccumulator::unscale_clip_device_prepare` + `folo_gpu::download_deferred` + `DeviceUnscaleClip::apply` +
  `ctx.flush()`, or `unscale_prepare_device` when clipping is off) so in-place gradient scaling and schedule
  application overlap with the finiteness readback while preserving exact skip / loss-scale backoff semantics.
  Master weights, optimizer state, EMA and BatchNorm statistics stay f32, and the scaler is the checkpoint's `folo.amp`.
- `folo_vision::val::{validate, validate_v2, validate_detector}` is the same validation for `folo val` (and forwards
  `ValConfig::eval` to `Evaluator::with_config` so opt-in per-image error diagnosis works directly through validation).

### Experiment trackers
`TrainConfig::trackers` records a run for other tools. All trackers are off by default, and then the run writes the same
files as before and does no extra work.

```sh
folo train --data my-dataset --set trackers.csv=true --set trackers.tensorboard=true
tensorboard --logdir runs
```

| key | output |
|---|---|
| `trackers.csv` | `results.csv` with one row per epoch |
| `trackers.tensorboard` | `events.out.tfevents.*`, the same numbers as scalars with the epoch as step |
| `trackers.jsonl` | `tracker.jsonl`, one flat JSON object for the start, each epoch and the end |
| `trackers.webhook` | each record of `tracker.jsonl` as an HTTP POST to this `http://` address |

An epoch has the names YOLO tools use: `train/box_loss`, `train/cls_loss`, `train/dfl_loss`, `metrics/precision`,
`metrics/recall`, `metrics/mAP50`, `metrics/mAP50-95` and `lr/pg0`, `lr/pg1`, ... for the optimizer groups. The CSV file
starts with `epoch` and `time`, the seconds of training so far. (Ultralytics adds `(B)` to its `metrics/` names.) `metrics.jsonl`
stays the complete record of a run, with every step.

- **When:** an epoch reaches the trackers after its validation, once its checkpoint is on disk. One call
  has the training losses and the validation metrics.
- **Failures:** a tracker that fails logs a warning and never stops the run. It is tried again with every epoch. After
  three failures in a row only the end of the run reports another one. The CSV and JSON lines files then get all that
  is missing, for example once a spreadsheet program has closed the file. TensorBoard gets another event file. A tracker
  that panics is off for the rest of the run.
- **Resume:** the CSV file loses rows of epochs after the checkpoint and continues. It is replaced as a whole, so a
  failure keeps the old rows. TensorBoard gets a new
  event file that hides the abandoned points. `tracker.jsonl` gets another `run_started` record.
- **Webhook:** requests come from a thread of their own, with 3 s timeouts and without following redirects. At the end
  of the run the trainer waits up to 10 s for the last records. They have the run's name, model size and numbers, and no
  paths, dataset name or error text. The address is saved in the run's config and checkpoints, so it must not have a
  password or a query. To log to W&B, MLflow, Comet or ClearML, let a small local script receive the records and send
  them on with its own SDK and login.
- **Your own:** implement `TrainTracker` and pass it to `Trainer::add_tracker`.

## The Predictor
`folo_vision::predict::Predictor` loads `.folo` (EMA when present), fuses BN, letterboxes (rect for one image and for a
batch whose images share a rect canvas, square for a batch of mixed canvases), runs the forward (candidate-first: the
box branch only at the candidates, MODEL.md §9.5), decodes, runs NMS and rescales to the original image, with a
preprocess / inference / postprocess timing split.

When opening a v1 or v2 detector for inference, the strict loader allocates zero-filled
placeholders for weights it would otherwise draw at random. For fused files it builds
ordinary Conv+BN layers and v2 `WS-QARepConv3x3` layers directly as convolutions with bias.
This skips allocating and folding the RepConv training branches. The loader still checks
every tensor before returning a model. Training and transfer keep the seeded initialization
so that layers skipped during partial loading retain their starting values. The detector inside
a model of another task (instance and semantic segmentation, pose, depth, classification,
oriented boxes) gets the same placeholders. The branches that the task adds still start at
random values.

Use `folo_vision::val::validate_rect_detector` or `folo val --rect` to evaluate the same
canvas policy. The loader first resizes into a square. Before GPU staging or CPU inference,
`val/rect.rs` checks that all images in the batch share a stride-aligned shape. When
they do, it removes complete rows or columns of padding in place and shifts the targets
and letterbox offsets together. For example, a 640×427 image at size 512 uses a 512×352
canvas. Its 512×342 resized pixels and their scale stay unchanged. A mixed batch keeps
the square if the target shapes differ. Use batch size one for per-image trimming.
Order, sample IDs, and the number of detector passes stay unchanged.

This matches the geometry of prediction. Validation keeps its own confidence threshold,
multi-label candidate selection and evaluation rules. Report the canvas policy and
batch size alongside AP. The ordinary square run remains the fixed-size baseline.

### Borrowed frames

A caller that holds raw pixels does not need to build an `Image`. `ImageView::rgb` / `rgba` / `bgr` / `bgra` wrap a byte
slice after checking its length, their `_with_stride` forms take padded rows, and `ImageView::from(&image)` wraps an
owned image. `Predictor::predict_view`, `predict_batch_views` and `prepare_views` take views.
`predict_rgb_bytes(width, height, data)` and `predict_rgba_bytes` are the short forms for one frame.

```rust
let view = ImageView::rgba_with_stride(1920, 1080, mapped_frame, row_pitch)?;
let prediction = predictor.predict_view(view)?;
```

To run a network yourself, `ImageView::letterbox_planar(&letterbox, &mut planes)` writes a view's `[3, H, W]` input:
red, green and blue planes in `0..=1` with grey padding, for every pixel format. The C ABI makes the input of
all models but detectors with it.

Detections are bit for bit those of `predict` / `predict_batch` on the same pixels, with the same settings (edge
refinement, flip augmentation, int8) and the same errors. No full-size copy of the frame is made:

- **CPU:** `predict/view/host.rs` writes the letterboxed network input from the borrowed rows. Reductions by whole
  numbers run folo-data's kernels on a few source rows at a time, copied to a buffer of 24 KiB per thread (more if
  one output row covers more source bytes, 68 KiB for a 4K frame at `imgsz` 640). Bilinear resizes sample the frame
  directly, with the taps of `folo_data::resize::resize_plan`. One with a scale of 2 or more first averages whole
  blocks of the frame into a smaller image, as for an owned `Image`.
- **GPU:** the frame is written once, into the mapped staging buffer of its upload. RGBA, BGR and BGRA are packed to RGB
  on the way.
- `tta_hflip` on a GPU still copies the frame, because both views sample one upload made from an `Image`. Edge
  refinement on a GPU letterboxes a borrowed frame again on the host, at the size of the network input.

`ImageView::crop(x, y, width, height)` is a part of a view, also without a copy. `predict_tiled_view` and
`predict_batch_tiled_views` use it for [tiled inference](#tiled-inference-sahi) on borrowed frames. `predict_tta` and the
paired and pyramid views take an `Image`.
`cargo bench -p folo-vision --bench ingest` compares the paths.

### Fitting one view to a pixel budget

`folo predict --model folo-s image.jpg --imgsz 480 --fit-area` uses the image
dimensions to select one letterbox before the detector runs. For a 640×360 source,
the square policy puts 480×270 image pixels on the canvas. The area policy fits
626×352 image pixels in a 640×352 rectangle. Both shapes fit the budget of
480² pixels. The longer side can exceed the requested size, so use a model
and backend that accept variable shapes.

For a requested side of `32k`, start at the square and try longer sides in
steps of 32 up to 1.5 times the side or 8192 pixels, whichever is smaller.
For a long side of `32t`, the largest allowed short side is `32 floor(k²/t)`.
Fit the source without stretching and keep the candidate with the most resized
image pixels after rounding. Ties keep the earlier, shorter candidate. Trim
whole strides of padding after resizing. There is no image classifier, extra
forward or cross-view fusion.

Use `Predictor::predict_fit_area`, `Predictor::predict_batch_fit_area` or
`val::validate_fit_area_detector`. These methods request trimming independently
of the ordinary predictor's `rect` setting. When preferred target shapes differ
within one batch, the whole batch uses the nominal square before trimming.
Only trim when all final shapes agree. Validation requests the square for any
index without size metadata. With the usual file-backed datasets and batch one,
the two commands select shapes independently for each image.

```sh
folo val --model folo-s --data COCO --batch 1 --imgsz 480 --fit-area --coco \
  --fusion sebf --score dfl-rank --iou 0.78 --conf 0.001 --max-det 300 --refine-edges
```

### Selecting one size from RGB pixels

`Predictor::predict_auto_size(&image, refine_edges)` returns a prediction and
the actual `[width, height]` of the detector input. The selector reads the
original image once at 48 × 48 locations and picks one of five sizes.
The [area rule](#fitting-one-view-to-a-pixel-budget) above fits and trims the
canvas at the selected size, replacing the configured `imgsz` and `rect`.
Prediction includes the selection cost in preprocessing. An explicit
`tta_hflip` reuses that canvas for the mirrored pass.

`Detector::max_auto_size()` returns 960 for v1 Nano, 640 for v2 Small and
896 for v2 Large. Other architectures return a configuration error. Large
uses the same scores as Small and maps the winning index to 448, 544, 640,
736 or 896 pixels. Allow for up to 896² pixels and a 1,344-pixel long edge
on Large. The mean area depends on the input images.

Use `val::validate_auto_size_detector` with batch one to get a `ValResult`
and `CanvasCounts`, a histogram of the sizes used. The validation loader
selects the target on its workers before resizing the decoded pixels. See
[single-pass sizing](notes/auto-size.md) for supported models, maximum shapes,
measurements and the calibration procedure.

### On a GPU
- The raw `u8` images are uploaded and letterboxed there (bit-exact with the CPU letterbox) and only the decoded
  candidates come back: the images of a batch share one upload (a batch larger than the device's largest storage
  buffer takes several), one queue of work, one small readback.
- The head is candidate-first too (`model/lazy_gpu.rs` for v1 and `model/v2/lazy_gpu.rs` for v2): per level the class branch, the class pass into
  fixed-capacity site lists, `conv0` on the listed windows (scattered back into a map), `conv1` and `out` at the
  candidates, then one decode of every level and one readback of the records. The dispatches do not depend on the
  candidates, and an image whose candidates overflow a list takes the dense head on the same features.
- With DFL box fusion / DFL scoring, the single-pass site decode packs requested DFL side moments and/or Shannon
  entropy inline into **one** candidate record buffer (`folo_gpu::detect_decode_sites_with_stats` /
  `folo_gpu::detect_decode_sites_with_iou_stats`), requiring zero extra `cat` or `dfl_stats` dispatches and a single
  GPU readback. Only when the wider inline buffer exceeds the adapter's storage-buffer binding limit or inline stats
  are unavailable (e.g. `fdr_loops == 1` with `iou_head`) does `pack_site_records` fall back to `dfl_stats_with`
  (`model/predict/dfl_aux.rs`, dispatching `folo_gpu::detect::dfl_stats` / `det_dfl_stats` per level in storage-bounded
  batch chunks).

### On the CPU
- The whole prediction runs inside the rayon pool (`cpu::in_pool`).
- The letterbox is one fused pass per image (`Letterbox::apply_planar_f32`: resize, padding and `/ 255` straight into
  planar f32, rows in parallel) into an input buffer from folo-core's buffer cache.
- The neck's Concat layers are never written (`C3k2::forward_cat`).
- During v2 inference, each intermediate backbone and downsampling buffer becomes available for reuse
  after its last consumer. The feature maps needed for later neck connections and any requested
  backbone outputs stay live.
- The head is evaluated candidate-first (MODEL.md §9.5, `FoloModel::predict_candidates`, `model/lazy.rs`): the three
  class branches run side by side, each level's candidates come straight from its class map (blocks of 1024 anchors
  in parallel). In the plain `o2m` head each level can begin its box work independently. The `o2o` head first
  ranks candidates across levels for global top-k. The sparse box branch uses `conv2d_act_at_tiles` for the 3×3
  convolutions. The first covers the input patches the second reads, including 6×6 patches for Winograd F(4×4).
  For small 1×1 projections, V1 and the ordinary V2 head gather the selected features in image order and decode
  DFL directly from the compact logits. Larger projections keep `conv2d_act_at`, and levels with dense coverage
  run the full box branch. Detections and requested DFL statistics match the dense path bit for bit.
- The candidate extraction and the box branch count as inference, NMS and the letterbox inverse as postprocess.
- `Predictor::predict_batch` runs chunks of two images as concurrent forwards, the same predictions as one pass.

### The dense path
An unfused model, multi-label settings or f16 on the CPU take the dense forward (the six branch chains side by side).
For multi-label `o2m` on the CPU, prediction and validation share a compact decode of f32 outputs when no IoU
fusion or IoU rank inputs are needed. It rejects logits below a conservative bound on the pre-NMS threshold.
For up to eight classes it uses one byte per anchor to mark classes, then reads the set bits in class order.
For wider heads it skips inactive groups of 16 logits and sorts surviving pairs by anchor and class.
Both scans compute sigmoid scores only for surviving pairs. To bound scratch storage and sorting work, they
switch to whole score rows when more than 1 in 8 logits clears the bound on a byte mask or more than 1 in 32
on a wider head. Each path decodes the box and requested DFL statistics once per active anchor.
NMS applies the exact class thresholds and candidate cap in
the same anchor and class order, including score ties. Without an effective rejection threshold or any
auxiliary fields to compute, it keeps the ordinary dense decode. The `o2o` multi-label top-k and IoU-aware
paths still receive all rows.

For multi-label `o2m` GPU prediction without pre-NMS IoU fusion, prediction and validation share
`model/predict/pairs.rs`. The device screens decoded f32 scores at the lowest candidate threshold
and returns anchor, class and score bits alongside boxes, requested DFL statistics and any IoU logits
needed for rescoring. NMS restores anchor and class order before applying the exact per-class thresholds
and caps. If an image exceeds its record capacity, only that image needs a second read of all decoded rows.
Prediction keeps dense readback when the extraction floor is zero or subnormal, or when the record buffer
would save less than one class score per anchor. For example, at 640 square the compact layout would save
only eight bytes per image on a four-class head, so prediction keeps the dense path.

### Tiled inference (SAHI)
`folo_vision::tile` wires Slicing Aided Hyper Inference into `Predictor::predict_tiled`,
`Predictor::predict_batch_tiled`, `Predictor::predict_file_tiled`, and `predict_tiled_view` /
`predict_batch_tiled_views` for [borrowed frames](#borrowed-frames) (`TileConfig`):
- High-resolution images are sliced into uniform overlapping `TileRect` windows (`compute_tiles`, clamped back on the
  trailing edges so every tile shares the same `(width, height)` and `rect` letterbox canvas), read from the rows of the
  frame without a copy, and run in bounded chunks (`tile_batch`, with automatic GPU OOM chunk splitting), automatically
  inheriting CPU/int8/GPU/f16/`o2o`/candidate-first fast paths.
- `predict_batch_tiled` groups tiles and optional full-image passes across images sharing the same letterbox canvas
  (eliminating per-image remainder batches and sequential batch-1 full-image passes while preserving exact CPU parity
  with `predict_tiled`) and merges per-image tile detections in parallel.
- Images already fitting within a single tile degrade directly to `Predictor::predict` with zero slicing overhead.
- An optional full-image pass (`full_image`, on by default) preserves large objects spanning tile boundaries.
- A box within 2 pixels of an edge between tiles may show only a part of its object, but can have a higher score than
  the box of the whole object. So `TiledBoxes` merges the other boxes first and looks at these cut ones last. A cut box
  is dropped if a box of its class covers more than 40% of it and has at least a quarter of its score. Otherwise it
  stays, and removes boxes with less than a quarter of its score that overlap it by more than a quarter of the smaller
  box. `merge_metric` and `merge_threshold` do not apply to cut boxes, and `max_det` counts the boxes that remain. Each
  tile gives at least 300 boxes to the merge, also with a smaller `max_det`, because the box that drops a cut one can have
  a lower score.
- `merge_tiled_detections` maps and clips boxes to original-image coordinates, sorts deterministically independent of
  tile order, clusters duplicates via `TileMergeMetric::Ios` (default, suppressing truncated tile-edge fragments) or
  `TileMergeMetric::Iou`, and refines agreeing boxes with `BoxFusion::Vote` (default), `BoxFusion::Sebf`, or
  `BoxFusion::None` without letting IoS-suppressed fragments shrink a full box.

**When it helps.** Tiles help when objects are only a few pixels large after the whole image is reduced to `imgsz`. Give
the tiles an overlap more than 4 pixels larger than the objects you look for, also along the length of thin ones. An
object that is cut in every tile gets the box of a part, unless the full-image pass finds it. Tiles should not be larger
than `imgsz`: those of 1280 pixels at `imgsz` 640 found few of the small objects that tiles of 640 pixels found. On
photos that are already near `imgsz`, one view is faster and has the higher AP. Tiles then only help with small objects.
Measured with the published `folo-n` and `folo-s` on COCO val2017 photos (f16, `multi_label`, overlap 0.2):

- **Large frames:** 41 frames of 3840×2560 pixels, each with 24 photos at their own size, `imgsz` 640, tiles of 640
  pixels. Every photo is scored alone. These frames are synthetic: real ones have no borders between scenes.
- **Photos:** 1,000 single photos, most 640 pixels wide, `imgsz` 640, tiles of 320 pixels.

AP is COCO AP at `conf` 0.001. F1 counts boxes with a score of at least 0.25 that match an object at IoU 0.5.

| folo-n | frames AP | AP small | AP large | F1 | photos AP | AP small | AP large | F1 |
|---|---|---|---|---|---|---|---|---|
| one view, `imgsz` 640 | 6.9 | 0.1 | 18.3 | 19.7 | 41.0 | 19.7 | 59.7 | 58.1 |
| one view, `imgsz` 1280 | 19.3 | 3.4 | 42.0 | 36.4 | 35.7 | 29.3 | 38.0 | 56.0 |
| one view, `imgsz` 1920 | 27.0 | 7.1 | 49.2 | 45.2 | | | | |
| tiled, all boxes merged at once | 28.9 | 15.9 | 39.7 | 53.2 | 29.3 | 24.3 | 33.2 | 51.2 |
| **tiled, default** | 31.7 | 16.3 | 44.1 | 55.1 | 38.4 | 25.1 | 50.4 | 55.8 |
| tiled, `TileMergeMetric::Iou` | 32.9 | 17.0 | 45.1 | 55.6 | 40.3 | 26.8 | 52.0 | 56.5 |

| folo-s | frames AP | AP small | AP large | F1 | photos AP | AP small | AP large | F1 |
|---|---|---|---|---|---|---|---|---|
| one view, `imgsz` 640 | 12.2 | 0.5 | 30.3 | 26.2 | 45.7 | 26.5 | 64.2 | 63.4 |
| one view, `imgsz` 1920 | 35.7 | 11.4 | 60.6 | 54.3 | | | | |
| tiled, all boxes merged at once | 33.9 | 23.3 | 44.2 | 58.2 | 32.9 | 27.9 | 37.5 | 55.3 |
| **tiled, default** | 38.3 | 23.7 | 51.8 | 60.6 | 42.5 | 28.8 | 55.4 | 59.9 |
| tiled, `TileMergeMetric::Iou` | 40.0 | 24.8 | 52.9 | 61.7 | 44.7 | 31.5 | 57.5 | 60.9 |

`Iou` finds more objects that partly cover each other, and more false ones.

**Cut boxes.** Merging them last raises AP, but a few objects lose their only box. "Found" is the share of objects with a
box of their class at `conf` 0.25 and an IoU of at least 0.1, so also with the box of a part. The larger frames have
8080×5520 pixels and 96 photos each. There the full-image pass finds almost nothing. All with folo-n:

| | AP: all at once | cut ones dropped | **cut ones last** | found: all at once | cut ones dropped | **cut ones last** |
|---|---|---|---|---|---|---|
| photos | 29.3 | 39.4 | 38.4 | 77.3% | 75.9% | 76.7% |
| frames of 3840×2560 | 28.9 | 31.5 | 31.7 | 66.9% | 63.2% | 66.2% |
| frames of 8080×5520 | 25.7 | 28.5 | 29.2 | 67.4% | 60.1% | 66.9% |
| the same, overlap 0 | 23.1 | 22.6 | 24.1 | 64.9% | 51.5% | 64.8% |

The limits of the rule were chosen on 720 photos, on frames made of them, and on ten large frames of other photos.
Joining the boxes of a cut object into their outline (non-maximum merging) was tried too: it also joins neighbors, and
AP fell to 3.8 on the frames and 4.5 on the photos with folo-n.

### RGB edge adjustment

`Predictor::predict_refined_edges` and `predict_batch_refined_edges` run one view per image
and adjust up to 32 detections per image using [local contrast](notes/box-edges.md).
Batch prediction preserves input order and shares elapsed adjustment time equally
across the images. Use `val::validate_refined_edges_detector`
to score the adjusted detections and return them in samples and saved results.

Optional scale gating (`PredictConfig::edge_max_area_frac`, `ValConfig::with_edge_max_area_frac`,
CLI `--edge-max-area-frac FRAC` in `(0, 1]`) leaves large detections untouched while refining
smaller boxes. Custom per-model coefficient tables fitted with `bench/fusion/train_edges.py --json`
load at runtime via `LoadedEdgeTable::from_json_file` / `from_json_str` (`edges/table.rs`,
re-exported at the crate root) and attach through `EdgeRefineOptions`,
`PredictConfig::with_edge_table`, `ValConfig::with_edge_table`, `PresetOverrides::edge_table`,
and CLI `--edge-table FILE` (requiring `refine_edges = true`). The offline training row exporter `edges/fit.rs` honors
`FOLO_EDGE_RANK_TABLE` (validating `FOLO_EDGE_IOU_ALPHA == 0.0` and `iou_head` for 27-feature
tables) so per-model Box-Edges fits match the target model's DFL-Rank distribution.

### Embedded detector calibration

Strict inference loads of v1 and v2 detectors retain the optional
[calibration JSON](FORMAT.md#detector-calibration-tables) through fusion and export.
`Predictor` and the `val::validate*` functions parse and cache each table on first use.
`ScoreRule::DflRank` selects the rank table on the one-to-many head. The one-to-one
head skips ranking. Reloading compatible weights replaces the cached tables, even if the
predictor settings stay the same. Edge refinement selects the edge table, including
per-call requests such as `predict_with_edges(image, true)`. An inactive table is never parsed.
A malformed selected table returns `Error::Config` naming the key.

Explicit `PredictConfig::rank_table`, `ValConfig::nms.rank_table` and either config's `edge_table`
override their embedded counterparts independently. Set `ignore_embedded_tables = true` on
`PredictConfig`, `ValConfig` or `PresetOverrides` to skip embedded tables and fall back to the
built-in COCO coefficients wherever an explicit table is absent. The default is `false`.
Both embedded and explicit 27-feature rank tables require a v2 IoU head and `iou_alpha = 0.0`.
Under `balanced` and `accurate` presets (default auto-resolution), `ResolvedInference::with_model_tables`
automatically unlocks embedded `folo.rank_table` (`score = dfl-rank`, `fusion = sebf`, `iou = 0.78`,
and auto-sets `iou_alpha = 0.0` with an advisory note for 27-feature IoU tables when `iou_alpha` was
not explicitly overridden) and single-pass RGB `folo.edge_table` (`refine_edges = true`) unless
`ignore_embedded_tables` or a conflicting override is set. Explicit `fast` keeps plain fast inference
without forcing embedded tables on.

### Paired views

`Predictor::predict_paired` and `predict_batch_paired` run two square views and merge
reciprocal matches according to their size on each canvas. Pass a second size in
32..=8192 divisible by 32. For the same merge during evaluation, use
`folo_vision::val::validate_paired_detector`. The validation loader reads each image
twice. The postprocessor holds one batch of primary detections while processing
the mirrored view. See [paired views](notes/paired-views.md) for thresholds, math,
CLI examples and measurements.

### Four image views

`Predictor::predict_pyramid`, `predict_batch_pyramid` and
`folo_vision::val::validate_pyramid_detector` take four square side lengths.
The second and fourth inputs are mirrored after padding. Six sets of
reciprocal matches form groups with at most one detection from each view.
The [four-view notes](notes/pyramid-views.md) cover scale weights, the two
rounds of corner refinement and how to reproduce the results.

For [learned refinement](notes/pyramid-readout.md), use
`Predictor::predict_refined_pyramid`, `predict_batch_refined_pyramid`
or `folo_vision::val::validate_refined_pyramid_detector` with the same arguments.
The correction reads the original matched groups and runs on the host
after all four views have been mapped back to image coordinates.

For [selective inference](notes/pyramid-readout.md#selective-fourth-view),
`Predictor::predict_adaptive_pyramid` returns a prediction and a Boolean
indicating whether that image needed the fourth pass.
`Predictor::predict_batch_adaptive_pyramid` returns two vectors in input order.
`folo_vision::val::validate_adaptive_pyramid_detector` returns the validation
result and the count of images that ran the last pass. All three take the
same four sides as the refined path and require the fourth to be strictly
largest. Prediction samples only selected images at the last size. Validation
still prepares all four sets of input pixels on the host. It selects rows of the
fourth view before GPU upload or conversion to floating point.

For [two passes per image](notes/pyramid-readout.md#choosing-the-second-view),
supply four strictly increasing sides `[A, B, C, D]`. The detector always
runs A. It chooses B, C or D for each image and uses the same learned
refinement on the two active views. B and D are mirrored. The choice
is independent of the other images in the batch.

- `Predictor::predict_adaptive_pair` returns a prediction and the selected side in pixels.
- `Predictor::predict_batch_adaptive_pair` returns predictions and selected sides in input order.
- `folo_vision::val::validate_adaptive_pair_detector` returns the validation result and
  three image counts in B, C, D order. All four loaders still prepare candidate inputs.
  Only the selected rows of B, C and D are uploaded and passed through the model.

### One GPU upload for two or four views

For paired and pyramid prediction, the GPU can keep each source image in
memory while sampling all requested scales. A mirrored view reverses the
horizontal interpolation table and exchanges the left and right padding.
This saves a second pass over the finished canvas. For example, a 17-pixel
row centered in 32 pixels starts after seven pads in the original and
eight in the mirror. The inverse map still uses seven after unflipping.

A device limit can split each scale into smaller batches. If even a single
image cannot run with all sources resident, the predictor drops the shared
uploads, releases cached GPU memory and retries from the host. CPU and
INT8 prediction keep their original input paths. Validation has a separate
loader for each resolution. See [measured prediction cost](notes/pyramid-views.md#shared-gpu-upload)
for end-to-end and preprocessing times.

### Test-Time Augmentation (TTA)
`folo_vision::tta` wires multi-scale and horizontal-flip Test-Time Augmentation into `Predictor::predict_tta`,
`Predictor::predict_batch_tta`, `Predictor::predict_file_tta`, and the unified `PredictOptions` entry points
(`Predictor::predict_with_options`, `predict_batch_with_options`, `predict_file_with_options`):
- `TtaConfig` controls horizontal flipping (`hflip`, default `true`) and multi-scale multipliers (`scales`, default
  `[0.83, 1.0, 1.17]`). Every scale is validated to be finite and positive, rounded to the nearest stride-32
  inference size in `32..=8192` (`TtaConfig::resolve_imgszs`), and deduplicated in first-seen order.
- At each resolved scale, original and horizontally flipped views (`Image::oriented(2)`) share identical dimensions
  and letterbox canvas, so they execute together in a single batched `Predictor` pass (inheriting CPU, int8
  `u8_stem`, GPU, `f16`, `o2o`, and candidate-first fast paths). On a GPU with multiple scales, source views are
  uploaded once and letterboxed directly on device at every scale (with deduplicated resize tap tables and paired
  OOM chunk splitting) instead of repeating PCIe transfers per scale. A single unflipped view degrades directly to one
  pass with exact parity to `Predictor::predict` at native `imgsz`.
- Mirrored boxes map back to original pixels via exact horizontal un-flip (`unflip_xyxy_h`: `x1' = width - x2`,
  `x2' = width - x1`, clamped cleanly to `[0, width]`), and `merge_tta_detections` merges cross-view candidates
  deterministically through FOLO's shared class-aware IoU clustering and `BoxFusion` (`Vote`, `Sebf`, or `None`)
  pipeline without duplicating NMS or fusion logic.
- `PredictOptions` explicitly rejects combining `tta` and `tile` in one call (`Error::Config`) so callers choose
  one inference strategy without compounding double-merge distortion.

### Model ensembles
`EnsemblePredictor` runs several detectors on the same image and fuses their boxes. The models can differ in
architecture, size, input size, precision and device.

```rust
let small = Predictor::open("folo-s.folo", PredictConfig { conf: 0.05, ..Default::default() })?;
let large = Predictor::open("folo2-l.folo", PredictConfig { conf: 0.05, imgsz: 960, ..Default::default() })?;
let cfg = EnsembleConfig { weights: Some(vec![1.0, 2.0]), ..Default::default() };
let found = EnsemblePredictor::new(vec![small, large], cfg)?.predict(&image)?;
```

It has `predict`, `predict_view`, `predict_batch` and `predict_batch_views`. All models read the same borrowed pixels.
They run one after another, so the time is the sum of theirs plus the fusion. `EnsembleConfig::fusion` picks the method:

| `EnsembleFusion` | Box | Score |
|---|---|---|
| `Wbf` (default) | average of the boxes that overlap, each weighted by its score and the weight of its model | average of the scores, times the share of the model weight that found the object |
| `Nms { nms_kind, box_fusion }` | the best-scoring box, refined from its neighbours if `box_fusion` says so | that box's score times the weight of its model over the largest weight for its class |

- `Wbf` is Weighted Boxes Fusion (Solovyev et al. 2021). It gives the results of `weighted_boxes_fusion` with
  `conf_type="box_and_model_avg"` in the Python package `ensemble-boxes` 1.0.9 (`tests/fixtures/fusion/wbf.json`). An
  object that one of two equal models finds keeps half of its score.
- `Nms` takes every `NmsKind`, so Soft-NMS and Matrix-NMS work across models too. `box_fusion` averages each box of the
  result with the boxes it suppressed: those that overlap it by more than `iou` and are not in the result themselves.
  `Sebf` and `W2` need plain or DIoU NMS, as in a `Predictor`.
- `conf` applies to the fused score. A box enters the fusion when it passes the `conf` of its own model, so open the
  models with a lower `conf` than the ensemble. A model that is unsure can then support what another one found. With
  `Wbf` and two equal models, an object that only one of them finds needs a score above twice the `conf` of the
  ensemble (above 0.5 by default).
- `iou` (default 0.7) and `max_det` apply to the fusion. Each model still runs its own NMS with its own settings. The
  fusion also joins two boxes of the same model, so keep its `iou` at or above that of the models. A lower one merges
  separate objects.
- `classes` and `agnostic` hold for the fusion and for every model. With `classes`, other classes do not use up the
  `max_det` of a model.
- The models must detect the same classes, in any order. Classes are matched by name as for `--weights` (letter case,
  separators and known synonyms), and the ids are those of the first model. Anything else is an `Error::Config` that
  names the model and the class.
- A model opened with `PredictConfig::classes` keeps that filter. Its weight then counts only for those classes, so a
  model that knows one class well does not lower the scores of the others. The exception is `Nms` with `agnostic`,
  which compares boxes of all classes and so scales by the largest weight of all models.
- With one model there is nothing to fuse. Its detections only pass the `conf`, `classes` and `max_det` of the ensemble.

An ensemble costs the time of all its models and does not always pay. mAP@50:95 on 500 images of COCO val2017 (the
1001st to 1500th by id), all models at 640 pixels with `conf` 0.001:

| Models | Each alone | `Wbf` | `Wbf`, weights 1 and 2 | `Wbf`, `iou` 0.55 | `Nms` |
|---|---|---|---|---|---|
| two `folo2-l` from different runs | 53.9, 53.4 | 54.8 | 55.0 | 48.2 | 54.4 |
| two `folo-n` from different runs | 33.8, 35.3 | 35.3 | 35.5 | 33.3 | 35.3 |
| `folo-n` and `folo-s` | 35.3, 44.0 | 42.5 | 43.6 | 40.4 | 42.2 |

Combine models that are about equally good. A clearly weaker one lowers the result, even with less weight. Fusing the
boxes of two models took 0.1 to 0.4 ms per image.

`merge_ensemble_detections` is the fusion alone, for detections that come from elsewhere.

### Multi-object tracking
`folo_vision::track` has three deterministic trackers with no external dependencies. They share `TrackConfig`,
`TrackedDetection` and the exact Hungarian assignment, and `MultiObjectTracker` puts all of them behind one interface:

| `TrackerKind` | Choose it for | What it adds |
|---|---|---|
| `bytetrack` (default) | A camera that stands still, and the lowest cost | |
| `botsort` | A camera that pans, zooms or shakes. Objects that differ in looks | Camera motion compensation, scores in the matching cost, optional appearance |
| `ocsort` | Objects that turn or stop while hidden | Matching by the last observed box and by direction |

```rust
use folo_vision::track::{BotSortConfig, FrameContext, MultiObjectTracker, TrackerConfig};

let config = TrackerConfig::BotSort(BotSortConfig { with_reid: true, ..Default::default() });
let mut tracker = MultiObjectTracker::new(config)?;
for frame in &frames {
    let detections = predictor.predict(frame)?.detections;
    let tracks = tracker.update_with(&detections, &FrameContext::new().with_image(frame)?)?;
}
```

`tracker.update(&detections)` works for every kind too. Without pixels BoT-SORT cannot follow the camera or see color.
`Predictor::predict_sequence_with` runs detection and any tracker over a slice of frames, and
`Predictor::predict_sequence` does it with ByteTrack.

**Skipped frames.** A tracker takes every update for the next camera frame. When your program does not look at all of
them, for example because a live camera is faster than the detector, say so before the next update:

```rust
tracker.skip_frames(14); // 14 camera frames passed without a detection
let tracks = tracker.update(&detections);
```

- Every track then moves and ages by 15 frames instead of one. So somebody who walked on by more than their own width
  can keep their ID. `track_buffer`, `age` and `frame_id` count camera frames, and `track_velocity` and `forecast` stay
  per camera frame. Without a call nothing changes.
- An active track ends up where updates without detections would have taken it: from the second frame on it coasts like
  a hidden one. OC-SORT fills the gap of an active track too, as its re-update does for a hidden one.
- Such updates would also say that all objects are gone, and `skip_frames` does not. Tracks that are not confirmed yet
  stay, and ByteTrack and BoT-SORT can still match an active track to a low score.
- ByteTrack also helps a track that it has seen only once and that has no speed yet. Before the matching, such a track
  heads for its nearest free box with a score of at least `high_thresh`. So somebody who walks can keep their ID at two
  or three results per second.
  - The box has the same class, unless `class_aware` is off. It is at most 1.5 times the track's height away per 30
    frames and 0.7 to 1.43 times as high. With both centers at the same place, its IoU with the track's last box reaches
    `match_iou`, or `tentative_match_iou` if the track isn't confirmed yet.
  - A box isn't free if it is the one that an older track overlaps most, with an IoU of at least 0.3. This only counts
    for the speed: the matching can still give the box to any track.
  - With one to three seconds between two results, fast objects can pass their ID to another one more often than without
    this step. It is left out after more than 90 skipped frames.
- After a pause longer than `track_buffer`, an active track that is not found at once has one more update to be found,
  unless `track_buffer` is 0. One that was lost before the pause has only the first update.
- Several calls add up until the next update, and `reset` clears them. An update that returns an error does not use them
  up. A pause moves the boxes by 1,000 frames at most, however long it was. The counters have no such limit. After a
  longer pause, the speed that OC-SORT takes from it is too high until new boxes correct it.
- A camera warp that you pass yourself has to span the whole pause. The one that is found in the pixels does.

**Masks and keypoints** go through any of the three with `update_segments` and `update_poses`:

```rust
let people = pose_model.predict(&[frame], 640, &nms)?.remove(0);
for person in tracker.update_poses(people, &FrameContext::new())? {
    println!("{} at {:?}: {:?}", person.track.track_id, person.velocity, person.object.keypoints);
}
```

- A `TrackedSegment` or `TrackedPose` is a `Tracked<T>`: the track with its ID and box, its velocity, and the object as
  it was detected in this frame. `update_objects` does the same for any type that implements `Trackable`.
- Objects are matched by their boxes, so the IDs are those that `update_with` gives for the boxes alone.
- Objects are moved and never cloned, and those without an active track are dropped. Pass references to keep them.
  A track that is hidden coasts with its box only, and has a mask or keypoints again once it is found.
- `PoseSmoother` is a separate step against jitter, and nothing uses it by itself. It averages keypoints over time,
  weighted by their scores, in coordinates of the track's box. So they do not lag behind a person who walks, but they
  do lag behind limbs that move fast.

**Rotated boxes** have a tracker of their own, `ObbTracker`, with the same three algorithms and settings:

```rust
let mut tracker = ObbTracker::new(TrackerKind::ByteTrack)?;
let ships = tracker.update(&detections); // `ObbDetection`s in, `TrackedObb`s out
```

- Boxes are matched by ProbIoU, and all thresholds on the IoU apply to it. The upright boxes of ships in neighboring
  diagonal lanes overlap, and ProbIoU still tells the ships apart. The trackers leave out the constant that keeps the
  gradient of the loss finite. So equal boxes have exactly 1, and boxes of any size are matched alike.
- The filter of each algorithm follows the center and the sides, and one more filter follows the angle and its rate of
  turn. A rectangle has many descriptions: half a turn changes nothing, and a quarter turn swaps the sides. Each
  detection is first described as its track is, so it does not matter which one the detector chose. A track keeps `w`
  on the side it began on, the long one, and reports its angle in `[-π/2, π/2)`. The sides can only change places when a
  box turns by over 45° more in a frame than its track expects, or when its lengths change a lot. The longer the box,
  the more it takes.
- Angles are `f32` radians, which hold no quarter turn exactly. Below 4096, the value nearest to a quarter turn counts
  as exactly that. Larger values are too coarse for it and keep the direction they have. So bring a rotation that adds
  up over time back to one turn before you make it an `f32`.
- Camera motion turns the boxes too. The built-in appearance is a color histogram of four nested frames instead of four
  bands, because a rotated box has no top.
- **Known limit.** ProbIoU falls off slowly along a long box and fast across it. When two boxes of the same direction
  lie on top of each other, an error of a pixel or two across them can outweigh their distance along them, and the
  tracks trade IDs. BoT-SORT also takes a hidden box under another for a duplicate and drops its track
  (`duplicate_iou`). Upright boxes do better there, as the table of rotated scenes below shows. A detector's NMS
  usually leaves only one of two such boxes.

**ByteTrack** (`ByteTracker`):
- Each track runs a decoupled 8-state constant-velocity Kalman filter `[cx, cy, a, h, vx, vy, va, vh]` as four closed-form
  2×2 updates with coasting height-velocity damping.
- Every `ByteTracker::update` step canonically sorts valid detections and runs optimal IoU assignment (exact rectangular
  Hungarian solver, class-aware by default) in two stages: stage 1 matches active + coasting lost tracks against
  high-confidence detections (`score >= high_thresh`), and stage 2 recovers occluded active tracks from low-confidence
  detections (`low_thresh <= score < high_thresh`) without spawning new tracks from low-score noise. Unmatched
  high-confidence detections above `new_track_thresh` spawn new tracks (`min_hits` confirmation), and lost tracks coast
  up to `track_buffer` missed frames before retiring.

**BoT-SORT** (`BotSortTracker`, [Aharon et al. 2022](https://arxiv.org/abs/2206.14651)) has the same two stages, with:
- A filter over `[cx, cy, w, h]` with noise in proportion to the width and height.
- **Camera motion compensation.** Predicted tracks, with their velocity and covariance, move by the affine warp between
  the last two frames before they are matched. The warp comes from the pixels (`GmcMethod::SparseBlockFlow`) or from
  the caller (`FrameContext::with_warp`), for example from a gimbal. The paper multiplies the width and height by the
  same 2×2 matrix as the center, which changes the size of boxes when the camera rolls. FOLO only scales them.
- `IoU * score` as the similarity in the first stage and for tentative tracks (`fuse_score`).
- **Appearance** (`with_reid`, off by default). The cost of a pair is the lower of its IoU cost and half its cosine
  distance, if the IoU is at least `proximity_iou` and the half distance at most `appearance_dist`. Embeddings come
  from the caller (`FrameContext::with_embeddings`), or else from a built-in color histogram of four horizontal bands
  (`track::describe`). The histogram tells a red shirt from a blue one, not two players of the same team.

**OC-SORT** (`OcSortTracker`, [Cao et al. 2023](https://arxiv.org/abs/2203.14360)) reports the observed box of an active
track, and uses its filter over `[cx, cy, area, aspect ratio]` only to predict:
- **Recovery** matches what is left by each track's last observed box, for objects that stopped or turned around.
- **Momentum** lowers the cost of a pair that keeps the track's direction over the last `delta_t` frames, by up to
  `inertia / 2`.
- **Re-update** replays a gap once the object is found again, over the straight line between the two observations.
- `use_low_scores` matches the tracks that are left to low-confidence detections before recovery, in the order of the
  authors' code. Unlike ByteTrack's second stage, it includes lost and tentative tracks, so a low score can bring an ID
  back or confirm a track. `gmc` adds camera motion compensation. Both are off by default.

**Camera motion** (`CameraMotion`, `track/gmc.rs`) is found on a grayscale copy of at most 320 pixels per side. An
exhaustive search gives one shift for the whole picture. Block matching of textured patches refines it on two levels,
and Lucas-Kanade steps find the fraction of a pixel. A seeded RANSAC and least squares then fit the affine warp.
Detected objects are left out, and a change of exposure does not look like motion. If too few patches agree, as after a
cut, the warp is the identity. A warp always spans one update: after one without pixels, the next one is not
compensated. Known limits:
- **Objects.** One that covers a large part of the picture and is *not* among the detections can be mistaken for the
  camera. So can one that fills nearly all of it, detected or not: when detections leave too little background, as in a
  dense crowd, their pixels count too.
- **Pictures that repeat**, such as tiles or a fence. The shortest motion that fits is used, so a small shake usually
  stays small, and a longer pan is taken for a shorter one. The result can still be off by a tile or more: some of these
  pictures are not recognized as repeating.
- **Small pictures.** Below about 100 pixels per side there are too few patches, and the warp is the identity.

Association skips disjoint boxes only for positive IoU thresholds. After removing rows and columns without candidates, it
can accept distinct, unique row minima directly in the solver's orientation. Ties and conflicts still use the full
rectangular Hungarian assignment so equal-cost matches keep the same IDs.

`predict_sequence` and `predict_sequence_with` run frames in bounded batches (with GPU OOM half-batch fallback) at
`conf.min(low_thresh)` without mutating `Predictor::config()`, so stage-2 occlusion recovery works out of the box across
CPU, int8 (`u8_stem`), GPU, `f16`, and `o2o` models.

ID switches and the number of IDs given out, on the synthetic scenes of `tests/detect/track_scenes.rs`, from the
`tracking` bench. Fewer is better, and the best possible is 0 switches:

| Scene | People | ByteTrack | BoT-SORT | BoT-SORT without camera motion | OC-SORT | OC-SORT with camera motion |
|---|---:|---:|---:|---:|---:|---:|
| A camera that pans, turns and zooms | 56 | 983 / 409 | **0 / 56** | 981 / 467 | 981 / 358 | **0 / 56** |
| Dancers that hide and turn, camera still | 120 | 216 / 277 | 238 / 310 | 238 / 310 | **123 / 200** | **123 / 200** |

The scenes are built to show these two weaknesses of ByteTrack. They do not replace a real benchmark: the trackers have
not been measured on MOT17, MOT20 or DanceTrack yet. In OC-SORT, recovery brings the whole gain on dancers. Over 32
speeds and gap lengths with 8 seeds each, ByteTrack had 6,959 switches and OC-SORT 5,643, or 7,255 without recovery,
5,615 without re-update and 5,596 without momentum.

The same for 360 ships in diagonal lanes, 12 scenes of 160 frames. `ObbTracker` gets the rotated boxes, and
`MultiObjectTracker` the upright boxes around them:

| Scene | Boxes | ByteTrack | BoT-SORT | OC-SORT |
|---|---|---:|---:|---:|
| The ships of a lane speed up and slow down together | rotated | **0 / 360** | **0 / 360** | **0 / 360** |
| | upright | 71 / 380 | 117 / 426 | 38 / 368 |
| Each ship drives through slower ones ahead (the known limit) | rotated | 386 / 360 | 515 / 540 | 404 / 360 |
| | upright | **116 / 360** | **227 / 442** | **129 / 360** |

These are synthetic too. `ObbTracker` has not been measured on a dataset of real videos.

Time per frame from the same bench, p50 / p95, the median of three runs on a Core i7-1360P laptop that also ran other
builds. Detection is not included. Expect twice these times when the processor runs at half its clock:

| Objects | ByteTrack | BoT-SORT | OC-SORT |
|---:|---:|---:|---:|
| 4 | 0.6 / 0.7 µs | 0.8 / 0.8 µs | 1.0 / 1.3 µs |
| 16 | 2.8 / 4.2 µs | 3.2 / 3.6 µs | 4.6 / 5.1 µs |
| 96 | 33 / 35 µs | 42 / 65 µs | 51 / 56 µs |
| 300 | 170 / 221 µs | 290 / 459 µs | 192 / 202 µs |

`ObbTracker` takes 1.2 to 2 times as long as `MultiObjectTracker` for the same number of objects, compared in the same
runs.

Camera motion compensation adds 0.9 / 1.4 ms at 640×360 and 1280×720, 1.1 / 1.6 ms at 1920×1080 and 2.0 / 2.7 ms at
3840×2160.

### Inference presets and device profiling (`preset/`)
`folo_vision::preset` centralizes `fast`, `balanced`, and `accurate` inference presets (`InferencePreset`) and automatic
latency-budget profiling (`profile_predictor`, `profile_detector`, `recommend_profile`) so every surface shares one
checkpoint-aware resolver (`resolve_inference`):
- **Task defaults stay separate:** `InferenceTask::Predict` defaults to `conf = 0.25`, `rect = true`, single-label;
  `InferenceTask::Val` defaults to `conf = 0.001`, square `rect = false`, multi-label. Presets never conflate prediction
  and validation confidence or square vs rectangular canvas policies.
- **Checkpoint-aware resolution (`CheckpointProfile`, `CheckpointTier`):**
  - `CocoO2m` eligibility requires BOTH a known published COCO checkpoint digest (`PUBLISHED_COCO_SHA256` via
    `CheckpointProfile::from_file` / `Detector::open`) or explicit `folo.coco_fit = "true"` compatibility metadata AND
    canonical COCO compatibility checks (ordered 80 COCO labels, `reg_max = 16`, strides `[8, 16, 32]`, 3 channels, no
    `iou_head`; `CheckpointProfile::coco_mismatches` names what differs). Custom checkpoints fine-tuned on new data while
    retaining the 80 COCO class names therefore safely stay in `CustomO2m` instead of silently inheriting COCO-fitted
    post-processing. A note names [`folo weights tables --coco-fit`](CLI.md#coco-mark), which marks a model that was
    trained on COCO. Training, also a resumed one, never keeps the mark.
  - `fast`: lowest latency (`fusion = none`, `score = none`, `iou = 0.70`, `refine_edges = false`, or NMS-free `o2o`
    top-k; does not auto-enable embedded calibration tables). Reproduces legacy plain post-processing (`docs/BENCHMARKS.md`: Nano 38.93 / Small 44.67 COCO AP).
  - `balanced`: checkpoint-aware default recommendation. When a checkpoint embeds `folo.rank_table` or `folo.edge_table`
    metadata, `ResolvedInference::with_model_tables` unlocks them automatically (setting `sebf` + `dfl-rank` + `iou = 0.78`,
    auto-zeroing `iou_alpha` for 27-feature IoU tables, and enabling single-pass RGB `refine_edges = true` unless
    overridden or disabled with `ignore_embedded_tables`). Otherwise enables `sebf` + `dfl-rank` at `iou = 0.78` on verified
    `CocoO2m` checkpoints (matching `docs/BENCHMARKS.md`'s Nano 40.14 / Small 45.58 AP); uses model-free `sebf` at
    `iou = 0.70` (preserving raw score calibration) on `CustomO2m` and `IouHeadO2m` checkpoints; keeps NMS-free top-k on
    `O2o` checkpoints.
  - `accurate`: also unlocks embedded calibration tables automatically when present; otherwise adds single-pass RGB edge refinement (`refine_edges = true`) on verified `CocoO2m` checkpoints
    (matching `docs/BENCHMARKS.md`'s Nano 40.36 / Small 45.73 AP) and analytical `sebf` + `dfl-loop` (`iou = 0.78`) on
    `CustomO2m` checkpoints without blindly applying COCO-fitted `dfl-rank` or `refine_edges` to incompatible heads or
    custom models.
  - Exported graphs do not give the box distribution. For their boxes,
    [`folo_postprocess`](FFI.md#boxes-from-another-runtime) resolves `balanced` in the same way, but runs `dfl-loop` in place
    of `dfl-rank`, counts each side of a box as equally sure for its stride, and refuses `accurate`.
  - Public callers apply resolved settings (including `multi_label`, `refine_edges`, and `nms_sigma` reporting on
    `EffectiveInference`) via `Predictor::from_resolved`, `Predictor::from_resolved_with_precision`, or
    `Predictor::apply_resolved`, so `Predictor::predict`, `predict_file`, and `predict_batch` execute the exact pipeline
    reported and profiled.
- **Overrides & unsupported combinations:** Explicit `PresetOverrides` always win and are recorded in
  `EffectiveInference::overrides`. Multi-view modes (`tile`, `tta`, `paired`, `pyramid`) gracefully skip auto-enabled
  `refine_edges` with a note on `accurate`, while rejecting explicit `refine_edges = true` combined with multi-view or
  non-RGB models. Soft/Matrix NMS overrides clear preset-supplied cluster fusion/rescoring cleanly while rejecting
  explicit conflicts.
- **Automatic device profiling (`profile_predictor` / `recommend_profile`):** Validates inputs upfront, standardizes
  `detailed_timing = false` (restoring every predictor setting via an RAII guard on exit or panic) so wall-time budget
  measurements reflect real throughput without mid-pass GPU sync barriers (on unsynchronized GPU paths, queued forward
  work may surface in `postprocess_ms` readback), warms up each distinct preset config on the live model and device
  (including GPU shaders and `ForwardPlans`), runs interleaved rotating rounds across `fast`, `balanced`, and `accurate`
  using user-supplied probe images or a deterministic high-contrast synthetic probe (`synthetic_probe_image`), computes
  unrounded median/p90/p95/min/max and stage timings, recommends the highest-quality distinct preset whose median meets
  `budget_ms` (or the fastest measured distinct tier with `meets_budget = false` when no tier meets budget), and honors
  explicit `override_preset` while preserving the underlying `recommended` preset.
  Studio and Desktop limit Auto-profile to Standard single-pass inference on Model A. Switching to SAHI
  or TTA clears the report because the additional views change the latency. Editing the budget or
  starting a new measurement also clears the previous recommendation.
  Desktop uses `profile_predictor_while` to check for cancellation before each warmup and timed pass.
  Cancelling restores the predictor and discards partial measurements.

## Vision tasks

A `.folo` file names its task in `folo.task`. Files of detectors normally leave the key out; readers also accept
`detect`. Every task has a Rust API that trains, validates, predicts and exports to ONNX. The other ways to run a model
do not cover all tasks yet:

| Task | `folo.task` | `folo` commands | [Python](PYTHON.md) | [C and C++](FFI.md) | [Browser](WASM.md) | Contact sheet |
|---|---|---|---|---|---|---|
| Detection | none, or `detect` | yes | yes | yes | yes | `plot_batch_mosaic` |
| [Instance segmentation](#instance-segmentation-and-pose) | `segment` | yes | yes | yes | yes | `draw_segment_mosaic` |
| [Pose](#instance-segmentation-and-pose) | `pose` | yes | yes | yes | yes | `draw_pose_mosaic` |
| [Image classification](#image-classification-classify) | `classify` | yes | yes | yes | yes | `draw_classify_grid` |
| [Oriented boxes](#oriented-boxes-obb) | `obb` | yes | yes | yes | yes | `draw_obb_mosaic` |
| [Semantic segmentation](#semantic-segmentation) | `semseg` | without training | yes | yes | yes | no |
| [Monocular depth](#monocular-depth) | `depth` | yes | yes | yes | yes | no |

- **`folo` commands and Python** train, validate and export detectors, instance segmentation models and pose models.
  The CLI also trains, validates and exports [classifiers and oriented-box detectors](CLI.md#classification-and-oriented-boxes)
  and [depth models](CLI.md#depth). It validates, runs and exports [semantic segmentation models](CLI.md#semantic-segmentation),
  but does not train them yet.
  Python can run inference on all seven tasks. C and the browser run all seven, and C also exports detectors.
- **Server, Studio and Desktop** list the files of every task. The server and [`folo mcp`](MCP.md) predict with all
  but semantic segmentation and depth ([API.md](API.md#inference)). Studio and Desktop run only detectors.
- **Contact sheets** are Rust functions that draw a batch with its labels or predictions. `draw_classify_grid` needs
  predictions and marks them right or wrong if it also gets the true classes ([Diagnostic plots](#diagnostic-plots-plots)).
  `depth::colorize` paints a depth map.

## Instance segmentation and pose

`segment::FoloSegmentModel` and `pose::FoloPoseModel` are a `Detector` (v1 or v2, any scale) with extra branches on its
P3, P4 and P5 neck features. The design is that of YOLO-seg and YOLO-pose. The boxes and classes are the detector's own,
so a trained detector can be the start: `from_detector(detector, ..)` adds fresh branches to it.

| | `segment` | `pose` |
|---|---|---|
| per anchor (`AnchorBranch`: two 3x3 convolutions and a 1x1 per level) | 32 mask coefficients (`coef.*`) | `K * D` keypoint values (`kpt.*`) |
| per image | 32 prototypes at a quarter of the input size (`proto.*`): convolution, 2x upsampling, convolution, 1x1 | none |
| decoding | `sigmoid(coefficients * prototypes)`, cut to the box | `(2 raw + anchor - 0.5) * stride`, sigmoid of the visibility |
| loss on assigned anchors | `mask_loss`: BCE (gain 7.5) and soft Dice (gain 1) inside the box | `keypoint_loss`: `1 - OKS` (gain 12) and visibility BCE (gain 1) |
| result | `SegDetection { detection, mask, probs, polygons }` | `PoseDetection { detection, keypoints }` |
| metric | `SegEvaluator`: box and mask mAP | `PoseEvaluator`: box and OKS mAP |

- **Training.** `TaskTrainer` runs the same recipe for both: SGD or AdamW with warmup and linear decay, gradient
  accumulation to `nbs` images, clipping, mirroring and an average of the weights. It trains in `f32` on one device. The
  model takes over the class names of the dataset and the image size of the training. An image that cannot be read is
  replaced by the next one and listed in `TaskTrainer::unreadable`; validation leaves it out and lists it in its report.
  The detection trainer's mosaic, mixed precision, distillation, WIoU loss, auxiliary losses of the sparse refiner and
  resumable checkpoints are not part of it. `folo train --task` runs it ([CLI.md](CLI.md#segmentation-and-pose)); Studio
  does not offer these tasks yet.
- **Bad batches.** Training stops with an error when the loss, a gradient or a running statistic of a norm is not finite.
  The gradients summed so far are then dropped, and the model is what it was after the last step of the optimizer. The
  trainers of the other tasks below do the same. Only the random numbers of a classifier's dropout do not go back: when a
  caller goes on after a refused batch, later batches get other masks than in a run without that batch. A run with the
  same batches still repeats exactly.
- **Averaged weights.** Validation, the callback and the result use an average of the weights (`ema`, on by default). Its
  length follows the detection trainer's rule ([MODEL.md](MODEL.md) §8.5) in all these trainers. For a model with trained
  weights, it is about a quarter of the run. For a fresh model it follows the current weights closely at first, because
  the early weights of a short run would spoil it. A model counts as trained when the running mean of any of its norms is
  not zero.
- **Detection terms.** Boxes and classes learn as in the detection trainer, with its default gains. That includes the IoU
  head of v2 detectors (`iou_loss_gain`, 1 by default) and GO-LSD (`LossConfig::golsd_weight`), reported together as
  `TaskLossItems::aux`.
- **Objects of anchors.** The detection loss assigns anchors to objects. The extra losses use the same assignment. Two
  objects with the same class and exactly the same box cannot be told apart, so the first one gets all their anchors.
- **Tiny objects.** As in the detector, an object of one or two strides can end up without anchors, and then nothing is
  learned from it. `LossConfig::tal.stal_min_px` turns on the assigner's rescue for them. An object that covers no pixel
  centre of the prototypes is trained on the pixels that its outline passes through.
- **Losses on a GPU.** Both losses compute values and analytic gradients on the CPU for tensors of any device, checked
  against finite differences. For `mask_loss` that means one download of the prototypes and one upload of their gradient
  per step.
- **Masks.** `segment::postprocess` goes from the prototypes to the original image in one bilinear step and visits only
  the pixels of each box. Every mask has the size of the original image, one bit per pixel: 300 masks of a 4000x3000 image
  take 450 MB. `validate` therefore makes and scores them one image at a time, but `predict` returns those of all its
  images. `mask_polygons` follows the pixel edges, so its outlines rasterise to the same mask.
- **Shape of the input.** A square by default, or without the padding ([below](#shape-of-the-input)).
- **Prediction settings.** Thresholds, class filters, multi-label and plain or DIoU NMS work as in the detector. Box
  fusion, score rules and soft NMS are refused, because a mask or keypoints belong to the box of one anchor. Detectors
  with a one-to-one branch are refused too.
- **Files.** `.folo` with `folo.task` `segment` or `pose` ([FORMAT.md](FORMAT.md#segmentation-and-pose-metadata)). ONNX
  graphs come from `to_onnx`: the raw outputs plus `coef_raw` and `proto_out`, or `kpt_raw`. With `decode`, `det_out` is
  `[B, A, 4 + classes + n]` with the box, the class scores, and the mask coefficients or the decoded keypoints of every
  anchor. NMS is left to the caller.

```rust
let data = open_seg("dataset/data.yaml")?;
let mut detector = Detector::from_model_config(&ModelConfig::new("n", data.classes.len())?, &mut rng)?;
detector.set_classes(data.classes.clone())?;
let model = FoloSegmentModel::from_detector(detector, NUM_PROTOS, &mut rng)?;
let cfg = TaskTrainConfig { epochs: 50, ..Default::default() };
let mut trainer = TaskTrainer::new(model, SegLossConfig::default(), cfg, data.train.len())?;
trainer.fit(&data.train, Some(&data.val), |epoch, model, report| {
    println!("{}: mask mAP {:.3}", epoch.epoch, report.map_or(0.0, |r| r.masks.map50_95));
    model.save("last.folo")?;
    Ok(true)
})?;
```

### Shape of the input

The models for masks, keypoints, oriented boxes, classes of pixels and depth see an image in a square of `imgsz` pixels,
with padding around it. `InputSize::rect` leaves out the padding that the image does not need, by the rule that
detectors use by default. 1280x720 then runs at 640x384 instead of 640x640, which is 40% fewer input pixels:

```rust
let square = model.predict(&images, 640, &cfg)?;
let trimmed = model.predict(&images, InputSize::rect(640), &cfg)?;   // oriented boxes: `predict_at`
```

- **Results can change.** Neither the speed nor the AP of these models was compared between the two inputs. An image
  that is nearly square, such as 640x639, has nothing to trim and keeps the square.
- **Images of one call share one input.** If they need different ones, for example because one is wide and one is tall,
  all get the square. So what `rect` finds in an image can depend on the other images of the call. Pass them one by one
  to avoid that.
- **Validation always uses the square**, so its metrics are those of the default.

| | Default | The other one |
|---|---|---|
| Rust | square | `InputSize::rect(imgsz)` |
| [C](FFI.md#instance-segmentation) | square | `"rect": true` |
| [Python](PYTHON.md#models-of-the-other-tasks-directly) | square | `rect=True` |
| [`folo predict`](CLI.md#input-of-the-other-models) | square | `--rect` |
| [Server](API.md) and [MCP](MCP.md) (masks, keypoints, oriented boxes) | without the padding | `rect: false` |
| [Browser](WASM.md) | without the padding | `rect: false` |

Classifiers see the square in the middle of the image, which has no padding.

## Image classification (`classify/`)

`FoloClassifier` is the backbone of any detector config (`folo-n..x` or `folo2-n..x`) with the head
`Conv 1×1 → global average pool → dropout → linear`. The embedding has 1280 channels unless `ClassifyHeadConfig` says
otherwise. `embed` returns it, for search or clustering.

```rust
let data = open_image_folder("flowers")?;
let train = ClassifyLoader::new(Arc::new(data.train), ClassifyLoaderConfig::default())?;
let val = ClassifyLoader::new(Arc::new(data.val), ClassifyLoaderConfig::val(16, 224))?;
let mut model = FoloClassifier::new(&ModelConfig::new("n", data.classes.len())?)?;
model.set_classes(data.classes)?;
model.transfer_from(&FoloFile::open("folo-n.folo")?)?; // the backbone of a detector
let mut trainer = ClassifyTrainer::new(model, ClassifyTrainConfig::default(), &train)?;
trainer.fit(&train, Some(&val), |r| println!("{r:?}"))?;
trainer.into_model()?.save("flowers.folo")?;
```

- **Loss.** `classification_loss` is the mean cross-entropy with label smoothing, as PyTorch defines it.
- **Results.** `ClassificationResult` has `top1`, `top5`, the probabilities and the class names.
- **Metrics.** `ClassifyEvaluator` gives top-1 and top-5 accuracy, both per class too, the mean of the class
  accuracies, and the confusion matrix with a row per true class. With more than 4096 classes the matrix is left out.
- **Prediction.** `predict` classifies the central square of an image, the same view validation uses.
- **Transfer.** `transfer_from` takes the backbone of a detector or an oriented-box model of the same family (`folo` or
  `folo2`). From another classifier it takes the head as well, but keeps its own last layer when the class names differ.

## Oriented boxes (`obb/`)

`FoloObbModel` is a whole detector (v1 or v2) with one more head branch, which predicts an angle for each anchor. A
detection checkpoint starts off everything but that branch (`transfer_from`). Boxes are `ObbBox { cx, cy, w, h, angle }`
in pixels and radians ([DATA.md](DATA.md#yolo-obb-rotated-boxes) defines the angle).

- **Decode.** The angle is `(sigmoid(logit) - 1/4) · π`, in `(-π/4, 3π/4)`. The DFL distances of the box branch are
  measured to the object's own sides, in the frame that angle gives. Results are canonical, with the angle in
  `[0, π/2)`.
- **Exact IoU.** `rotated_iou` clips one rectangle by the other (Sutherland-Hodgman) and takes the area of what is left
  (shoelace formula), in `f64`. Boxes whose circumscribed upright rectangles do not meet skip the clipping.
- **NMS.** `obb_nms` uses that exact IoU, so results do not depend on an approximation. An upright-rectangle test
  removes most pairs first. By default a box is dropped above an IoU of 0.45 with a better one. For mAP
  (`ObbNmsConfig::eval`) the limit is 0.7, as in the detectors' validation. `ObbOutput::detections_of` looks for some
  classes alone: the others go before NMS and before every limit.
- **Loss.** `obb_loss` adds a class term, ProbIoU, DFL and an angle term. ProbIoU treats each box as a Gaussian and has
  a gradient even when boxes do not touch, but it cannot see the angle of a square. The angle term
  `4 sin²(Δ)` covers those, and its weight falls as a box gets longer. Positives come from the task-aligned assigner
  with anchors inside the rotated box and ProbIoU as the overlap.
- **Equivalent descriptions.** `(w, h, θ)` and `(h, w, θ + π/2)` are the same rectangle, and two of its descriptions have
  an angle in the output's range. The DFL and angle terms use the one nearer to the predicted angle, so a prediction
  never has to turn more than 90°. For an object just past the end of the range, a prediction at that end turns back
  through it. Aiming at the unreachable angle outside leaves such predictions stuck at the end, up to 45° off.
- **One-to-one head.** `head = "o2o"` trains both assignments and predicts without NMS. In v1 each branch has its own
  angle branch; in v2 both share it, as they share the box branch. Prediction follows the detectors' rule (MODEL.md
  §6.6): the `max_det` best anchors, each with its best class. With `multi_label` it is the `max_det` best (anchor,
  class) pairs of those anchors, which is also what the ONNX graph gives.
- **Metrics.** `ObbEvaluator` computes mAP@50, mAP@75 and mAP@50:95 with exact rotated IoU and COCO's 101 recall points.
  DOTA's own tool uses VOC-style AP, so its numbers differ slightly.
- **Not supported.** `dfl_margin`, `iou_head`, `fdr_loops` and `sparse_refine_k` assume upright boxes, so a config with
  one of them is an error.

`ObbTrainer` works like `ClassifyTrainer`. Both take a `FitConfig`: SGD, AdamW or MuSGD, warmup, linear or cosine decay,
gradient accumulation to a nominal batch of 64, clipping and weight averaging, with the detection trainer's defaults.
They run on the CPU or a GPU in `F32`. The assigner and the box part of the oriented loss run on the host.

`folo train --task classify` and `--task obb` run both trainers, and the other `folo` commands take their files
([CLI.md](CLI.md#classification-and-oriented-boxes)). Trained models of both tasks also run from
[Python](PYTHON.md#classification-and-oriented-boxes), [C and C++](FFI.md#image-classification) and in the
[browser](WASM.md#foloobbdetector-oriented-boxes). Python and Studio do not train these two tasks yet. See also their
datasets ([rotated boxes](DATA.md#yolo-obb-rotated-boxes), [image folders](DATA.md#image-folders-classification)) and
[files](FORMAT.md#classification-and-oriented-box-metadata-folotask--classify-obb).

## Semantic segmentation

`semseg::FoloSemSegModel` gives every pixel of an image a class. It runs the backbone and neck of a `Detector` (v1 or
v2, any scale) without its head, and a `SemSegDecoder` on their feature maps:

```text
P5 -> 1x1 --2x--+
P4 -> 1x1 ------+--2x--+
P3 -> 1x1 -------------+--2x--+           (v2 only from here)
P2 -> 1x1 --------------------+-> 3x3 -> 1x1 -> logits [B, classes, H/s, W/s]
```

- **Decoder.** Every level is projected to one width and added to the next finer one after bilinear 2x upsampling. The
  neck has already mixed the levels in both directions, so one 3x3 convolution on the sum is enough. v2 backbones also
  give their stride-4 features, so `s` is 4 for them and 8 for v1. The width is that of the neck's P3 for v1, and half
  of it, but at least 64, for v2, which has four times the pixels.
- **Start.** `FoloSemSegModel::new` has fresh weights. `from_detector` puts a fresh decoder on a detector, for example
  one filled from pretrained weights with `Detector::transfer_from`. The detection head stays in memory, but is not run,
  trained, saved or exported.
- **Loss.** `semseg_loss` upsamples the logits to the size of the masks and adds two terms: the mean cross-entropy of
  all pixels with a class, and `1 - Dice` averaged over the classes in the batch, which keeps rare classes from being
  ignored. Both gains are 1 (`SemSegLossConfig`). Values and analytic gradients are computed on the CPU, row by row, and
  checked against finite differences. On a GPU that means one download of the logits and one upload of their gradient
  per step.
- **Training.** `SemSegTrainer` takes the `TaskTrainConfig` of the other tasks and behaves like `TaskTrainer`, except
  that a step follows the mean gradient of its images instead of the sum, so neither the learning rate nor the weight
  decay depends on the batch size. Training sees letterboxed images; their
  padding has no class and does not count. Crops, scaling and color changes are not available yet, and neither
  `folo train` nor Studio offers this task.
- **Prediction.** `predict` returns one `ClassMask` per image, at the image's own size. It goes from the logits to the
  image in one bilinear step and takes the class with the largest logit. Logits that are not finite numbers, as from
  damaged weights, are an error, also in `validate` and after an epoch of training. [`FoloSemSeg`](WASM.md#folosemseg-semantic-segmentation)
  runs these models in the browser, and [`folo.Folo`](PYTHON.md#semantic-segmentation-and-depth) in Python.
- **Metric.** `validate` and `SemSegEvaluator` give mean, frequency-weighted and per-class IoU and pixel accuracy
  ([METRICS.md](METRICS.md#mean-iou)). [`folo val`](CLI.md#semantic-segmentation) prints them.
- **Files.** `.folo` with `folo.task` `semseg` ([FORMAT.md](FORMAT.md#semantic-segmentation-metadata)). ONNX graphs come
  from `folo export` and `to_onnx`: `logits` as above or, with `decode`, `scores` `[B, classes, H, W]`, the probability of
  each class for every input pixel.

```rust
let data = open_semseg("dataset/data.yaml")?;
let mut detector = Detector::from_model_config(&ModelConfig::new("n", data.classes.len())?, &mut rng)?;
detector.transfer_from(&ModelFile::open("folo-n.folo")?)?;
let model = FoloSemSegModel::from_detector(detector, data.ignore_index, &mut rng)?;
let cfg = TaskTrainConfig { epochs: 50, ..Default::default() };
let mut trainer = SemSegTrainer::new(model, SemSegLossConfig::default(), cfg, data.train.len())?;
trainer.fit(&data.train, Some(&data.val), |epoch, model, report| {
    println!("{}: mIoU {:.3}", epoch.epoch, report.map_or(0.0, |r| r.miou));
    model.save("last.folo")?;
    Ok(true)
})?;
```

## Monocular depth

`depth::FoloDepthModel` predicts how far away each pixel of a single image is. It keeps the backbone and the neck of a
`Detector` (v1 or v2, any scale) and puts a decoder on top, a light version of DPT's (Ranftl et al. 2021). A trained
detector can be the start: `from_detector(detector, range, ..)` keeps its weights. The detection head is not part of the
model. It does not run, does not learn and is not saved.

| Part | What it does |
|---|---|
| levels | P5, P4 and P3 after the neck. On v2 also P2 of the backbone, at a quarter of the input size |
| `depth.entry` | 1x1 convolution of P5 to the decoder's width, `max(C_P3 / 2, 32)` |
| `depth.stage{i}` | per finer level: 2x upsampling, plus a 1x1 convolution of the level (`lateral`), plus a 3x3 convolution of that sum (`fuse`) |
| `depth.refine`, `depth.out` | 3x3 and 1x1 convolution at a quarter of the input size, after one more upsampling on v1 |
| output | `min_depth + (max_depth - min_depth) * sigmoid(z)`, `[B, 1, H / 4, W / 4]`, always `f32` |

- **Range.** `DepthRange` is part of the model and of its file. The default, 0.1 to 10, suits indoor data in metres. Use
  0.001 to 80 for KITTI. Measured depths outside the range are ignored in training and evaluation. `set_range` changes it
  for a model that goes on to learn from other depths.
- **Loss.** `depth_loss` adds two terms over the measured pixels, with `d = ln(prediction) - ln(truth)`. The
  scale-invariant log loss `sqrt(mean(d²) - 0.85 mean(d)²)` (Eigen et al. 2014) forgives most of a wrong overall scale.
  Gradient matching (MegaDepth, MiDaS) compares the differences between neighbours at 4 scales with gain 0.5, for sharp
  edges and smooth surfaces. Each image counts the same, however many depths it has. Everything runs on the device of the
  prediction, and the gradients are checked against finite differences.
- **Training.** `DepthTrainer` runs AdamW (or SGD) with warmup and linear decay, gradient accumulation to `nbs` images,
  clipping, mirroring and an average of the weights, in `f32` on one device. When the loss, a gradient or a running
  statistic of BatchNorm is not finite, it stops with an error and leaves the model as it was after the last update. An
  image that cannot be read is replaced by the next one. Mixed precision, colour augmentation and resumable checkpoints
  are not part of it. [`folo train --task depth`](CLI.md#depth) is the same training on the command line. Studio does not
  offer this task yet.
- **Short runs.** The running statistics of BatchNorm follow the weights slowly (`bn_momentum` 0.03). After a few hundred
  steps or less, validation is therefore much worse than the training loss suggests. Raise `bn_momentum` in the
  `ModelConfig`, for example to 0.3, for such a run.
- **Prediction.** `predict` letterboxes each image and returns a `DepthMap` at its original size, interpolated between
  the predicted cells. Padding never leaks into it. `depth_maps` does that last step alone, for code that runs `forward`
  itself. `colorize` paints a map with `Colormap::Turbo` or `Inferno`, near pixels in the last colour. In the browser,
  `FoloDepth` does all of this ([WASM.md](WASM.md#folodepth-monocular-depth)),
  [`folo.Folo`](PYTHON.md#semantic-segmentation-and-depth) in Python, and [`folo predict`](CLI.md#depth) on the command
  line.
- **Metrics.** `DepthEvaluator` ([METRICS.md](METRICS.md#depth-metrics)) compares at the resolution of the measured maps.
  [`folo val`](CLI.md#depth) prints the same metrics.
- **Files.** `.folo` with `folo.task` `depth` ([FORMAT.md](FORMAT.md#depth-metadata)). `to_onnx` writes a graph with one
  output, `depth`, which is what `forward` returns.

```rust
let data = open_depth("dataset", &DepthUnits::default())?;
let detector = Detector::open("folo-n.folo")?; // not fused
let range = DepthRange { min_depth: 0.1, max_depth: 10.0 };
let model = FoloDepthModel::from_detector(detector, range, &mut rng)?;
let cfg = DepthTrainConfig { epochs: 50, ..Default::default() };
let mut trainer = DepthTrainer::new(model, DepthLossConfig::default(), cfg, data.train.len())?;
trainer.fit(&data.train, Some(&data.val), |epoch, model, report| {
    println!("{}: AbsRel {:.3}", epoch.epoch, report.map_or(0.0, |r| r.metrics.abs_rel));
    model.save("last.folo")?;
    Ok(true)
})?;
```

## ONNX export
- `folo_vision::export::onnx`: `FoloModel::to_onnx` and `FoloV2Model::to_onnx` (`export_v2`, `v2.rs`) turn a fused v1
  or FOLO v2-Iso model into an opset-17 graph that mirrors `forward` op for op (raw head outputs — including `iou_raw`
  for v2 models with `iou_head = true` — or the MODEL.md §6.4 decode in the graph, fusing `sqrt(p_cls · p_iou)` when
  `iou_head = true`, which for an `o2o` model ends in the §6.6 top-k: end-to-end `[B, K, 6]` detections; fixed shapes,
  combined `OnnxOptions::dynamic`, or independent `DynamicAxes { batch, hw }` via `to_onnx_with_axes` /
  `export_with_axes` / `export_v2_with_axes`; f32 or f16).
- It is encoded by a small hand-written protobuf writer (`export::onnx::proto`), with the class names and `folo.*`
  metadata in `metadata_props` (including `folo.onnx.dynamic_batch`, `folo.onnx.dynamic_hw`, and v2 architecture keys).
- Apart from the head branch the export does not use (`head.o2o.*`, or `head.box.*` / `head.cls.*` for v1 `o2o`, or
  `head.cls.*` for v2 `o2o` which shares `head.box.*`), any model tensor no node consumed, or an unfused BatchNorm or
  `WsQARepConv3x3`, is an error naming it.
- `folo export --format onnx` and `POST /api/models/{id}/export` call `export_file` (which dispatches both `folo-*` and
  `folo2-*` via `Detector::from_file`); parity with onnxruntime is
  `crates/folo-vision/tests/model/onnx.rs` (independent dynamic axes + `FoloV2Model`) and
  `crates/folo-cli/tests/onnx.rs` + `bench/parity/onnx_check.py` ([CLI.md](CLI.md#onnx-export)).
- `FoloObbModel::to_onnx` and `FoloClassifier::to_onnx` (`obb_classify.rs`) use the same options, layers and checks. An
  oriented-box graph gives `box_raw`, `cls_raw` and `angle_raw`. With `decode` it gives `[B, A, 5 + nc]`:
  `cx, cy, w, h, angle` in pixels and radians, then the class scores. For an `o2o` head that is `[B, K, 7]`: box, score,
  class. A classifier gives `logits [B, nc]`, or `probs` with `decode`. `tests/model/onnx_tasks.rs` checks both in
  onnxruntime.
- `.folo` export itself lives in folo-nn ([FORMAT.md](FORMAT.md), [NN.md](NN.md)).

### Project before upsampling

`folo export --format onnx --model folo-n --project-neck` changes the order of two operations
in the top-down feature pyramid. Rust callers can use `export_projected` on a fused `Detector`
or `export_projected_file` on a `ModelFile`. Both take `&OnnxOptions` and explicit `DynamicAxes`.
The option accepts either detector family and any input weight precision, and produces F32 graphs.
The ordinary exporter stays the default. The CLI reports `project_neck` in its ONNX JSON record.
Only a projected graph has `folo.onnx.project_neck=true` in its metadata.

At each join, the usual graph enlarges a coarse feature map by 2× along each axis, joins it
with finer features, then applies a 1×1 convolution. This repeats the same coarse dot product
at four output pixels. Split the convolution weight along its input channels into two matrices.
The first matrix acts on the coarse grid. The second acts on the fine grid, including the v2
detail branch when present. Add the bias once on the fine side and apply the activation once
after adding the two contributions.

```text
coarse features ── 1×1 projection ── nearest 2× ─┐
                                                 + ── activation
fine features ──── 1×1 projection with bias ─────┘
```

This saves 78,643,200 multiply-adds per 640×640 image for the published Nano and 275,251,200
for Small. The graph keeps the original convolution weights and uses constant `Split` nodes.
Input shapes, head selection, raw outputs and in-graph decoding follow the ordinary export.
Splitting the sum can change floating-point rounding. Check parity and latency on your intended
runtime, particularly for close scores near a threshold or a top-k boundary.

#### CPU results with ONNX Runtime

Both exports used F32 weights, square 640-pixel inputs and `--decode` on the
[published detectors](BENCHMARKS.md#current-detector-downloads). The only
difference in the command was `--project-neck`. Both graphs return
`[1, 8400, 84]` before non-maximum suppression.

On a two-vCPU Colab Xeon with ONNX Runtime 1.32.0, all decoded values matched
bit for bit across 32 COCO val2017 images with all graph optimizations enabled.
With optimization disabled the largest changes over every candidate were
0.00110 pixel and 0.00000215 in class score. No score crossed 0.10 in either
comparison. Other runtimes can group the sums differently.

We used the CPU provider with two intra-op threads, sequential execution and
spinning disabled. The sessions were already loaded. Each timed call took a
prepared tensor and returned decoded predictions. Image processing and NMS
were outside the timer. After 16 warm-ups, eight rounds of 48 calls rotated
the order of eight graphs. Each graph saw the same sequence drawn from 64
COCO images. The table gives median milliseconds over 384 calls per graph.
The last column counts rounds in which the projected graph had the lower
median.

| Run | Detector | Ordinary | Projected | Faster rounds |
|---|---|---:|---:|---:|
| During dataset preparation | Nano | 123.92 | 138.67 | 1/8 |
| During dataset preparation | Small | 387.89 | 364.90 | 7/8 |
| Separate run | Nano | 120.77 | 116.05 | 7/8 |
| Separate run | Small | 378.68 | 360.95 | 7/8 |

The first run overlapped a dataset download. We repeated the test after
preparation finished and reversed the starting order. Nano's result changed
direction. Small had a lower median both times, though in the separate run
its mean rose from 440.85 to 443.69 ms. These measurements support trying
the option on the target device and retaining the ordinary export as the
default.

### Structured model condensation

`folo_vision::condense` (`CondenseOptions`, `CondenseReport`, `condense_file`, `condense_bytes`,
`condense_model_file`) provides zero-teacher structural condensation for trained `.folo` detectors
(exposed via [`folo weights condense`](CLI.md#structured-model-condensation)). It validates target
configurations upfront, loads retained weights strictly (preferring `ema.*` on checkpoints), verifies
that every omitted tensor belongs to the requested pruned sub-modules, optionally folds `Conv+BN` and
`WsQARepConv3x3` branches (`fuse_bn`), converts floating weights to `f16` or `f32`, strips stale
embedded calibration tables (`folo.rank_table`, `folo.edge_table`) and checkpoint/quantization state
(`folo.ema`, `folo.optim`, `ema.*`, `folo.quant`), and emits a clean `FileKind::Weights` container
with `folo.condense` provenance. Unfused `f32` condensed outputs load directly into `Trainer::new`
(`folo train --weights condensed.folo`) for short recovery fine-tuning.

## Tests
The integration tests in `crates/folo-vision/tests/` are grouped into four binaries by topic: `model/` (`main.rs`,
`v1.rs`, `v2.rs`, `v2_e2e.rs`, `v2_fdr_mhc.rs`, `v2_frontier.rs`, `o2o.rs`, `onnx.rs`, `task_onnx.rs`,
`onnx_tasks.rs`), `train/` (`main.rs`,
`assign_loss.rs`, `distill.rs`, `distill_weights.rs`, `wave7.rs`, `auto_batch.rs`, `harden.rs`, `normuon_frontier.rs`), `detect/`
(`main.rs`, `int8.rs`, `int8_v2.rs`, `nms_fusion.rs`, `elc.rs`, `metrics_coco.rs`, `plot_inputs.rs`, `plots.rs`, `presets/` (`mod.rs`, `profile.rs`),
`tile_tta.rs`, `track_advanced.rs`, `track_scenes.rs`, `track_skip.rs`, `track_tasks.rs`, `track_thresholds.rs`), and `gpu/` (`main.rs`, `plan.rs`, `lazy_head.rs`, `loss.rs`, `loss_math.rs`,
`distill.rs`, `train_amp.rs`).
