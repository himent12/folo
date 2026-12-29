# folo-vision

folo-vision is the FOLO detector and everything that works with detections: the model family `folo-n/s/m/l/x`, the
detection loss and the task-aligned assigner, box maths, decoding, NMS and box fusion, the metrics, the trainer, the
validator, the predictor and ONNX export. It depends on folo-core (tensors), folo-gpu (the assigner and loss kernels
on a GPU), folo-nn (layers, optimizers, `.folo` files), folo-data (datasets and the loader) and folo-api (the run
event types of docs/API.md). folo-bench, folo-server, folo-cli, folo-wasm and FOLO Desktop (`apps/desktop`) depend on
it. The box maths, decode, NMS, metrics and assigner work on plain slices, with no tensor types.
[MODEL.md](../../docs/MODEL.md) is the spec it implements, [METRICS.md](../../docs/METRICS.md) defines the metrics,
and [VISION.md](../../docs/VISION.md) is the tour of the implementation.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | Crate docs and the re-exports |
| `src/model/` | `mod.rs` (`FoloModel`: construction, forward, `forward_with_pyramid`, `fuse`, `to_device`; `HeadOutput`), `class_transfer.rs` (opt-in semantic class-name normalization, Objects365↔COCO synonym matching, and partial classification output row transfer `ClassTransferReport`), `init.rs` (seeded layers and strict inference placeholders), `common.rs` (shared model cloning/int8/u8-stem helpers), `detector.rs` (`Detector` / `DetectorOutput`: unified `folo-*` + `folo2-*` dispatch), `blocks.rs` (`Bottleneck`, `C3k`, `C3k2`, `Sppf`, `Attention`, `PsaBlock`, `C2Psa`), `attn_simd/` (`mod.rs` AVX2+FMA softmax, `FullPadGate` gate row, C4 max-pool helpers; `fused.rs` L1-tiled fused multi-head attention), `head.rs` (the detect head, and the `o2o` branch), `v2/` (FOLO v2-Iso architecture: `config.rs` with opt-in `wide_p5` / `spatial_pe` / `area_attn` / `aifi_layers` / `fdr_cls_ctx` / `fdr_edge_sample` / `vit_backbone` / `sparse_refine_k` / `sparse_refine_layers`, `blocks.rs` with `StemV2`/`WsQARepConv3x3`/`FoloBlock`/`HyperContext`(+`spatial_pe`)/`FullPadGate`, `blocks/rep_fusion.rs` for final WS-QARep weight and BatchNorm fusion, `area_attn/` (`mod.rs`, `layerscale.rs`, `cpu.rs`, `avx2.rs`) with opt-in P4 `AreaAttentionBlock` (`A2` + `DWConv7×7` PE + fused CPU `F32` `no_grad` online-softmax attention and LayerScale residuals), `aifi.rs` with opt-in P5 `AifiBlock` 2-D sinusoidal-PE Transformer Encoder, `vit_backbone.rs` (+ `vit_backbone/window.rs`, `vit_backbone/tests.rs`) with opt-in Windowed+Global ViT + Spatial Tuning Adapter (`VitStaBackbone`, `VitBlock`, `VitBackboneSpec`, `V2Backbone`, zero-overhead divisible fast path + ViTDet padded windowed attention, and opt-in per-block `grad_checkpoint`), `mhc.rs` with opt-in `BirkhoffNeckMix` 4-step Sinkhorn-Knopp doubly-stochastic cross-scale mixing, `fdr/` (`mod.rs`, `summary.rs`, `edge_sample.rs`) with opt-in weight-shared `LoopedFdrHead` residual DFL refinement, optional `cls_proj`, and optional differentiable 4-edge bilinear feature sampling (`fdr_edge_sample`), `sparse_refine/` (`mod.rs`, `cdn.rs`, `layer.rs`, `sample/{mod,cpu,tests}.rs`, `tests.rs`, `tests_cdn.rs`, `tests_cdn_train.rs`, `tests_edge.rs`, `tests_gpu.rs`) with opt-in Top-K `SparseQueryRefiner` multi-scale 9-point box-edge sampler (using `folo_gpu::try_bilinear_pts_sample` on GPU and lock-safe parallel CPU kernels), geometry-biased cross-object query self-attention, and training-only intermediate-layer auxiliary deep supervision + Contrastive Denoising Training (CDN) with zero inference overhead, `head/` (`mod.rs`, `branches.rs`) with `LazyAlignHead`/`PeakSuppress` and opt-in `iou_out`, `iou.rs` with `iou_quality_loss` and `fuse_cls_iou_scores`, `io.rs` `.folo` weight/export/transfer/int8 IO, `lazy.rs` / `lazy_gpu.rs` CPU and GPU candidate-first prediction, `lazy/box_delta.rs` sparse CPU FDR projection, `output.rs` (`HeadOutputV2` decode/detections/IoU fusion), `stage2.rs` (`Stage2V2` backbone P2/4 stage supporting `FoloBlock` on `spec: 3` and legacy `RepList` on `spec: 2`), `mod.rs` with `FoloV2Model` and GPU `ForwardPlans`), `io.rs` (`.folo` weight/int8 IO), `predict/` (`mod.rs` decode and `predict_raw`, `multi_label.rs` compact CPU multi-label decode, `pairs.rs` shared GPU multi-label extraction, readback and overflow handling for prediction and validation, `dfl_aux.rs` DFL side/bin precisions and entropy, `tests.rs` CPU candidate borrowing and anchor-transpose tests), `lazy.rs` / `lazy_gpu.rs` (candidate-first prediction on the CPU / a GPU), `quant/` (int8 inference for `folo-*` and `folo2-*`: `walk/` (`mod.rs`, `v2.rs`) the zero-alloc quantised graphs, `calib.rs` calibration and the stored `Calibration`, `sensitivity.rs` folded-weight SQNR & MAC-budgeted selective-`f32` policy, `pool.rs` reusable C4 activation `ScratchPool` and per-step packed-conv/stem/boundary cache, `cache.rs` FNV-1a boundary/packing caches, `exec/` (`mod.rs`, `act.rs`, `plan.rs`, `v2.rs`, `tests.rs`) the int8 executor on folo-core's `cpu::q8` with AVX2 `SPD(2×2)` packing/space-to-depth, fused attention/HyperContext C4 output, fused L1 3-stage SPPF pooling, and fused `FullPadGate` dequantisation, `fake.rs` the fake-quant reference) |
| `src/boxes.rs` | `Xyxy` / `Cxcywh`, letterbox mapping, IoU / GIoU / DIoU / CIoU |
| `src/decode.rs` | Anchor grids (`make_anchors`) and the DFL decode of raw head outputs (including 2×8 AVX2 `reg_max == 16` fast path `avx2_16`) |
| `src/assign.rs` | The task-aligned assigner (including opt-in STAL small-target fallback `TalConfig::stal_min_px` and opt-in soft-weighted pseudo-label scaling `assign_weighted` / `pseudo_gt_weight`) and the DFL target encoding |
| `src/loss/` | `mod.rs` (`detection_loss`, `LossConfig`, `ClsLossKind`, `BoxLossKind`, `dual_loss`), `assignment.rs` (host assignment), `terms/` (`mod.rs`, `cls.rs` for BCE/MAL/VFL/QFL, `box_loss.rs` for CIoU/Inner-CIoU/WIoU v3/R-PIoU/S-AEIoU/NWD, `dfl.rs` for OT-DFL/CRPS-DFL, `golsd.rs` for `go_lsd_loss` / `go_lsd_loss_for_assignment`), `device.rs` (the folo-gpu kernels), `distill/` (the opt-in distillation term, `iou.rs` for teacher IoU-head localization-quality distillation `iou_distill_loss` / zero-sync `iou_distill_loss_with_inv_normaliser`, `cwd.rs` for Channel-Wise Knowledge Distillation on `[P3, P4, P5]`, `vfm.rs` for masked P3/P4/P5 VFM cosine distillation and raw P5 patch affinity loss, `adapters.rs` for training-only `1×1` `DistillAdapters` including `vfm_p5`, `vfm_p4` and `vfm_p3`, `cross_kd.rs` for zero-adapter and adapted CrossKD (`folo2-*` teacher with `folo-*` or `folo2-*` student) plus zero-sync `cross_kd_loss_fused_device`, `fused.rs` its fused folo-gpu path including zero-sync `distill_loss_fused_device`, and their tests), `tests.rs`, `tests_math.rs` (`S-AEIoU` and `CRPS-DFL` finite-difference gradient and edge-case tests) |
| `src/nms/` | `mod.rs` (NMS pipeline and ELC / consensus / DFL-consensus / DFL-repulse / DFL-CGR / DFL-CGR-DIoU / DFL-Loop / DFL-Rank post-processing), `config.rs` (`NmsConfig` with optional `per_class_conf`, `NmsKind`, `Detection`), `kernel.rs` (AVX2-accelerated standard IoU NMS, DIoU-NMS, Soft-NMS, and class-aware bucketing), `matrix.rs` (Linear & Gaussian Matrix-NMS), `topk.rs` (the NMS-free top-k of the `o2o` head), `tests.rs` |
| `src/fusion/` | `mod.rs` (cluster box fusion after NMS — `vote`, `dfl`, `sebf`, `w2` — opt-in through `NmsConfig::fusion`, and the `consensus` / `elc` / `dfl-consensus` / `dfl-repulse` / `dfl-cgr` / `dfl-cgr-diou` / `dfl-loop` / `dfl-rank` score modes opt-in through `NmsConfig::score`), `wasserstein.rs` (exact closed-form 2-Wasserstein Gaussian box barycenter fusion `GaussianBox`, `w2_barycenter`, `w2_barycenter_precision`, `fuse_boxes_w2`), `feedback.rs` (four rounds of support and duplicate competition), `rank/` (`mod.rs` learned 25/27-feature score readout, `table.rs` runtime JSON `LoadedRankTable` loader/validator, `weights.rs` frozen 25-feature COCO weights, `tests.rs` and `fit.rs` offline feature export), `prefilter.rs` (ordered 64-bit intersection masks and inverse lists of candidates by owner), `tests.rs` |
| `src/metrics/` | `mod.rs` (`Evaluator`: mAP, precision / recall / F1, PR curves, confusion matrix, global & per-class F1 threshold calibration, and wired per-image diagnostics) and `tests.rs` |
| `src/eval/` | `mod.rs` (per-image error diagnosis `ImageDiagnostics`, `diagnose_image`, `worst_images`), `thresholds.rs` (global & per-class F1-optimal confidence threshold calibration `ThresholdCalibration`, `OperatingPoint`, `ClassThreshold`, `validate_per_class_conf`), `tiny/` (`mod.rs` + `tests.rs`: tiny-object metrics `TinyEvaluator`, `TinyEvalConfig`, `TinyEvalReport`, `nwd_f64`, `DistSummary`, scale-bucket recalls), and `assign_diag/` (`mod.rs` + `accumulate.rs` + `tests.rs`: task-aligned assignment, DFL geometry ceiling `dfl_ceiling_iou`, conflict-stealing/starvation, IoU-target, and pre-NMS score diagnostics `AssignDiagAccumulator`, `AssignDiagReport`) |
| `src/cocoeval.rs` | `CocoEval`: the full pycocotools `COCOeval` (crowd regions, area buckets, AR) |
| `src/train/swarm.rs` | Synchronous local SGD, model and optimizer averaging, leader clocks and the transport-independent `Exchange` trait. `src/train/tests/swarm.rs` checks the CPU and GPU checkpoint paths. |
| `src/train/` | `mod.rs` (`Trainer` for `folo-*` and `folo2-*`), `aux_head.rs` (`AuxBackboneHead`: opt-in training-only P3/P4/P5 backbone deep supervision for FOLO v1 and v2), `config/` (`mod.rs` for `TrainConfig`, `validate.rs`, `tests.rs`), `setup.rs` (new and resumed runs, optional `VfmStore` opening), `optim.rs` (optimizer and parameter-group construction), `backbone_lr.rs` (flat and layer-wise backbone LR groups), `auto_batch/` (`mod.rs` GPU VRAM-budget auto-batch planner `probe_batch_size`/`auto_batch_plan`, `footprint.rs` analytic `FoloModel` and `FoloV2Model` memory & conv wgrad scratch estimator), `distill_step.rs` (per-step P3/P4/P5 VFM uploads, adapter projections, cosine and patch affinity losses, and epoch distillation reporting), `epoch/` (`mod.rs` epoch loop, distillation annealing, schedule/optimizer step, and ETA; `step.rs` zero-sync pipelined GPU and standard single-batch loss/distillation/backward execution covering `o2m`, `o2o`, `AuxBackboneHead`, fused GPU `iou_quality_loss` & `go_lsd_loss`, device-normalised dense/BCKD/GT-verify/CrossKD/IoU-KD, CWD, and P3/P4/P5 VFM cosine and raw P5 relational KD; `tests.rs` GPU pipelined-vs-standard parity, rollback, and paired `folo2-s` benchmark), `run.rs` (the run loop), `bn_recal.rs` (clean-batch EMA BatchNorm running-stat recalibration), `checkpoint.rs` (epoch checkpoints, rolling unfused `weights/epoch_NNN.folo` metadata/tensor filtering, and opt-in mid-epoch `weights/step.folo` snapshots), `writer/` (epoch files and rolling `keep_last_epochs` pruning off the training thread), `events.rs`, `feed.rs` (batches staged for a GPU), `device.rs`, `teacher/` (`mod.rs`, `tests.rs`: the distillation teacher and equal/weighted multi-teacher ensembles), `gauge.rs` (Floor Conv+BN & `WsQARepConv3x3` Gauge Normalisation), `tests/` (`mod.rs`, `freeze_and_lr.rs`, `optim_and_loss.rs`, `recipe.rs`) |
| `src/readout.rs` | Lazy loading of [embedded detector tables](../../docs/VISION.md#embedded-detector-calibration), JSON conversion, dimension checks and fingerprints for DFL-Rank and Box-Edges. `readout/tests.rs` checks selection, transfer and prediction/validation parity |
| `src/edges/` | [RGB box adjustment](../../docs/notes/box-edges.md) after one pass (`mod.rs`: `refine_image_boxes`, `refine_image_boxes_with_max_area`, `refine_image_boxes_with_options`, `refine_planar_f32_boxes`, `refine_planar_f32_boxes_with_max_area`, `refine_planar_f32_boxes_with_options`, `validate_edge_max_area_frac`; `table.rs`: runtime JSON `LoadedEdgeTable` & `EdgeRefineOptions`), coefficients (`weights.rs`), training exporter (`fit.rs`, honoring `FOLO_EDGE_RANK_TABLE`), and tests |
| `src/val/` | `mod.rs` (`validate`, `validate_v2`, `validate_detector`, `validate_rect_detector`, `validate_fit_area_detector` (`rect.rs` crops batches before staging), `views.rs` (`validate_auto_size_detector` and `CanvasCounts`), `validate_refined_edges_detector`, `validate_paired_detector`, `validate_pyramid_detector`, `validate_refined_pyramid_detector`, `ValConfig` with opt-in `EvalConfig` per-image diagnostics, and `ValResult::thresholds()` / `per_class_conf()`: a model on a dataset split, scored with `Evaluator`), `post.rs` (post-processing worker: GPU download, adaptive pair capacity, edge refinement, evaluator accumulation), `paired.rs` (align and combine validation views), `tests.rs` |
| `src/predict/` | `mod.rs` (`Predictor` for `folo-*` and `folo2-*`: `.folo` weights to detections in image pixels, optional per-class confidence thresholds, `predict_with_edges` / `predict_batch_with_edges`, with a timing breakdown for single, batch, tiled, TTA, and tracked sequences), `config.rs` (`PredictConfig` with opt-in `tta_hflip`, `Timing`, `Prediction`, `Precision`, `f16_unavailable`), `area.rs` (single-pass canvas selection under a pixel budget), `auto_size/` ([RGB sizing](../../docs/notes/auto-size.md) for v1 Nano, v2 Small and v2 Large, fitted weights and offline calibration export), `paired.rs` (square, mirrored, pyramid, and horizontal-flip TTA prediction), `letterbox.rs` (host/device letterbox batching and GPU image uploads), `tests.rs` |
| `src/preset/` | Centralized inference preset resolution (`resolve.rs`: `CheckpointProfile`, `CheckpointTier`, `PresetOverrides`, `ResolvedInference`, `resolve_inference`), canonical 80-class COCO detection (`coco.rs`), shared native and browser detector option parsers (`bindings.rs`), and automatic device/model latency-budget profiling (`profile.rs`: `ProfileConfig`, `profile_predictor`, `profile_detector`, `recommend_profile`, `synthetic_probe_image`) |
| `src/tile.rs` | SAHI tiled inference (`TileConfig`, `TileRect`, `TileMergeMetric`, `compute_tiles`, `crop_tile`, `crop_tile_into`, `merge_tiled_detections`) wired into `Predictor::predict_tiled`, batched `predict_batch_tiled`, and `predict_file_tiled` |
| `src/tta.rs` | Test-Time Augmentation (`TtaConfig`, `PredictOptions`, `unflip_xyxy_h`, `merge_tta_detections`) wired into `Predictor::predict_tta`, `predict_batch_tta`, `predict_file_tta`, and `predict_*_with_options` |
| `src/tta/paired.rs` | [Fourth-view selection](../../docs/notes/pyramid-readout.md#selective-fourth-view) and [choice of second scale](../../docs/notes/pyramid-readout.md#choosing-the-second-view), reciprocal cross-view matching, scale-dependent box and score interpolation for `predict_paired`, `predict_batch_paired` and `validate_paired_detector` |
| `src/tta/pyramid.rs` | Four-view association and refinement for `predict_pyramid`, `predict_batch_pyramid` and `validate_pyramid_detector`, including their refined and adaptive variants |
| `src/tta/pyramid/readout/` | Optional [score and edge refinement](../../docs/notes/pyramid-readout.md) after grouping, embedded coefficients and the offline training exporter |
| `src/track/` | ByteTrack multi-object tracking (`mod.rs`: `ByteTracker`, `TrackConfig`, `TrackedDetection`, `CoastingTrack`, `TrackPriorBox`, `active_tracks`, `coasting_tracks`, `forecast`, `update_with_priors`, `SequenceFrame`, `Predictor::predict_sequence`; `kalman.rs`: decoupled 8-state Kalman filter with `forecast_bbox`, `velocity`, and prior blending; `assign.rs`: sparse-pruned exact Hungarian IoU matcher) |
| `src/export/` | `onnx/`: `mod.rs` (`export`, `export_with_axes`, `export_v2`, `export_v2_with_axes`, `export_detector`, `export_detector_with_axes`, `export_file`, `export_file_with_axes`, `export_projected`, `export_projected_file`, `OnnxOptions`, `DynamicAxes`, the op table), `graph.rs`, `blocks.rs`, `v2.rs` / `v2_frontier.rs` (`FoloV2Model` export, including `AreaAttentionBlock` and `AifiBlock`), `decode.rs`, `proto.rs` (protobuf encoder) |
| `src/precompile.rs` | GPU pipeline precompile for a run's kernels |
| `src/error.rs` | `Error`: the trainer's, the validator's and the predictor's |
| `src/test_util.rs` | Shared `#[cfg(test)]` helpers (deterministic synthetic datasets, NaN-safe tensor/detection assertions, model setup helpers) |
| `tests/` | Four domain integration test binaries (`model/`, `train/`, `detect/`, `gpu/`), listed below; `common/` (shared test helpers), `golden/folo-n-names.txt`, `fixtures/` (`coco/`, `coco_full/`: from `bench/parity/coco_reference.py`; `fusion/`: from `bench/fusion/make_fixture.py`) |
| `benches/` | Benchmarks share `benches/common/mod.rs` and use the same seeded boxes, labels and detection comparisons as the tests in `tests/common/detections.rs` |
| `examples/candidate_dump.rs` | Saves pre-NMS candidates on a COCO split and optional planar input bytes (`--input` on CPU or GPU) |
| `examples/candidate_replay/` | Replays one SEBF + DFL-Rank configuration on CPU, optionally with Box-Edges, and writes [COCO results for paired AP](../../docs/notes/rank-decoder.md#replay-one-forward-pass) |
| `examples/matched_predict.rs` | Resident CPU or GPU predictor for the [matched detector benchmark](../../bench/baselines/README.md#matched-prediction-latency). Sends the same decoded pixels to the Python predictor. |
| `examples/lut_calibration.rs` | Samples unlabeled input patches for the [LUT1 fitter](../../bench/lut/README.md) |
| `examples/compact_box.rs` | Fits the [compact FOLO-n box head](../../docs/MODEL.md#compact-nano-box-head) from a frozen detector on training images |

## From MODEL.md to the code

| MODEL.md | Code |
|---|---|
| §2.1 Conv | `ConvBnAct` in folo-nn `src/layers/conv_bn_act.rs` |
| §2.2 to §2.7 blocks | `src/model/blocks.rs` |
| §2.8 Glue | `Upsample`, `Concat` in folo-nn `src/layers/simple.rs` |
| §2.9 Initialisation | folo-nn `src/init.rs`; `Init` in `src/model/init.rs` (re-exported by `model::blocks`) |
| §3 Scaling and model config | `ModelConfig` and `scale_row` in folo-nn `src/io/meta.rs` |
| §4 Layer tables | `FoloModel` in `src/model/mod.rs`; mirrored for ONNX in `src/export/onnx/blocks.rs` |
| Top-down 2× projection | `project_neck` in `src/model/blocks.rs` selects the [CPU](../../docs/CORE.md#reusing-the-small-detectors-coarse-maps-on-cpu) or [GPU](../../docs/GPU.md#projecting-coarse-detector-features) implementation for eligible fused stages. V2 passes its P2 detail features separately. |
| FOLO v2 P2 injection | `FoloV2Model::project_p2` in `src/model/v2/mod.rs` selects [direct CPU packing](../../docs/CORE.md#folo-v2-p2-projection) for eligible Small inference calls. |
| §5 Parameter names | `src/model/blocks.rs`, `head.rs`; pinned by `tests/golden/folo-n-names.txt` |
| §6.1, §6.3 Head branches and raw outputs | `src/model/head.rs`, `HeadOutput` in `src/model/mod.rs` |
| §6.2 Anchors, §6.4 Decode | `src/decode.rs`; `src/model/predict/` |
| §6.5 Bias priors | folo-nn `src/init.rs`, `src/model/head.rs` |
| §6.6 One-to-one head | `src/model/head.rs`, `src/assign.rs`, `dual_loss` in `src/loss/mod.rs`, the top-k in `src/nms/topk.rs` |
| §7.1, §7.3 Assigner | `src/assign.rs`, `src/loss/assignment.rs` |
| §7.2 CIoU, §7.4 Terms | `src/boxes.rs`, `src/loss/terms/`; on a GPU `src/loss/device.rs` and folo-gpu's `src/detect/` |
| §8.1 Defaults, §8.2 Optimizer | `src/train/config/`, `src/train/optim.rs`, `src/train/backbone_lr.rs`; folo-nn `src/optim/` |
| §8.3 Step loop | `src/train/epoch/` (`mod.rs`, `step.rs`) |
| §8.4 Schedule, §8.5 EMA | folo-nn `src/sched.rs`, `src/ema.rs` |
| §8.6 Data and augmentation | folo-data `src/augment/`, `src/loader/` |
| §8.7 Validation and checkpoints | `src/val/`, `src/train/run.rs`, `src/train/checkpoint.rs`, `src/train/writer/` |
| §8.8 Mixed precision | `src/train/epoch/` (`mod.rs`, `step.rs`); folo-nn `src/amp.rs` |
| §8.9 Distillation | `src/loss/distill/`, `src/loss/mod.rs` (`step_loss`), `src/train/teacher/`, `src/train/distill_step.rs`, `src/train/epoch/` |
| §9.1 Fusion | `FoloModel::fuse` in `src/model/mod.rs`, `FoloV2Model::fuse` in `src/model/v2/mod.rs`; folo-nn `fuse_conv_bn` |
| §9.2 Letterbox | `src/predict/`; folo-data `src/letterbox.rs` |
| §9.3 NMS, §9.4 Box fusion | `src/nms/` (`mod.rs`, `kernel.rs`, `topk.rs`), `src/fusion/mod.rs` |
| §9.5 Candidate-first evaluation | `src/model/lazy.rs`, `src/model/lazy_gpu.rs`, `src/model/v2/lazy.rs`, `src/model/v2/lazy_gpu.rs` |
| §9.6 int8 inference | `src/model/quant/`, `FoloModel::set_int8`, `FoloV2Model::set_int8`; folo-core `src/cpu/q8/` |
| §10 Verification plan | `tests/model/` (`v1.rs`, `v2.rs`, §10.1, §10.2), `tests/train/assign_loss.rs` (§10.3), `tests/train/` (§10.4) |

## Start here

1. `FoloModel` in `src/model/mod.rs` and `Detector` in `src/model/detector.rs`: the v1 and v2-Iso detectors, their forward pass and `HeadOutput` / `DetectorOutput`.
2. `Predictor` in `src/predict/mod.rs`: letterbox, forward, decode, NMS, rescale; what `folo predict` runs.
3. `detection_loss` in `src/loss/mod.rs`: its docs walk through the loss step by step against MODEL.md §7.
4. `Trainer` in `src/train/mod.rs` (its docs describe a run), then `setup.rs`, `epoch/` and `run.rs`.
5. `Evaluator` in `src/metrics/mod.rs` and `validate` / `validate_v2` in `src/val/mod.rs`: how a model is scored.
6. `export` in `src/export/onnx/mod.rs`: the ONNX graph, op by op.

## Common changes

| To do this | Touch these files |
|---|---|
| Change a block or a layer table | `src/model/blocks.rs` or `src/model/mod.rs`; the same change in `src/export/onnx/blocks.rs`; `tests/model/` (when names change, re-bless `tests/golden/folo-n-names.txt` with `FOLO_BLESS=1 cargo test -p folo-vision --test model golden_names`); the parameter count in the `src/model/mod.rs` doctest; MODEL.md §2, §4, §5 |
| Add a training recipe key | The field and its default in `TrainConfig` (`src/train/config/mod.rs`, validated in `src/train/config/validate.rs`); where it acts (`setup.rs`, `optim.rs`, `epoch/` or `run.rs`); `tests/train/`; MODEL.md §8.1. To set it over the API: `TrainConfig` in `crates/folo-api/src/runs.rs`, `TrainConfig::from_api`, and API.md |
| Change a loss term | `src/loss/terms/`; on a GPU, folo-gpu's `src/detect/`, `src/kernels/detect.rs`, `src/kernels/detect_aux.rs` and the shaders `det_bce_fwd.wgsl`, `det_bce_bwd.wgsl`, `det_box.wgsl` and `detect_common.wgsl` behind `src/loss/device.rs`; `tests/train/assign_loss.rs` and `tests/gpu/` (`loss.rs`, `loss_math.rs`); MODEL.md §7.4 |
| Change the post-process | `src/nms/` (`mod.rs`, `kernel.rs`, `topk.rs`) or `src/fusion/mod.rs`; `tests/detect/` (`nms_fusion.rs`, `elc.rs`, `track_thresholds.rs`) and `tests/gpu/lazy_head.rs` (candidate-first must equal the dense path); MODEL.md §9.3, §9.4 |
| Change a metric | `src/metrics/` or `src/cocoeval.rs`; `tests/detect/metrics_coco.rs` and `tests/detect/track_thresholds.rs`; METRICS.md |
| Change the ONNX export | `src/export/onnx/graph.rs` (layer helpers), `blocks.rs` (v1), `v2.rs` (FOLO v2-Iso) or `decode.rs`; the unit tests and the op table in `src/export/onnx/mod.rs`; `tests/model/onnx.rs`; CLI.md (`folo export`) |

## Tests and benchmarks

```sh
cargo test -p folo-vision                    # unit tests, doctests and tests/
cargo test -p folo-vision --test train       # one integration test binary
```

| Test | Covers |
|---|---|
| `model/` (`main.rs`, `class_transfer.rs`, `v1.rs`, `v2.rs`, `v2_e2e.rs`, `v2_fdr_mhc.rs`, `v2_frontier.rs`, `v2_frontier_f16.rs`, `v2_frontier_lut1.rs`, `v2_vit_sta.rs`, `v2_vit_sta_grad_ckpt.rs`, `onnx.rs`, `o2o.rs`) | Blocks and the whole model (MODEL.md §10.1, §10.2), the golden tensor names, FOLO v2-Iso blocks/head/fusion/GPU parity, opt-in `LoopedFdrHead` / `BirkhoffNeckMix` / GO-LSD / STAL / `BoxFusion::W2` parameter budget, `fuse()` parity, `.folo` round-trip, and ONNX export (`v2_fdr_mhc.rs`), FOLO v2 frontier extensions (`v2_frontier.rs`), Tensor-Core `F16` / AMP FlashAttention & `ForwardPlans` parity (`v2_frontier_f16.rs`), LUT1 weight packing/reload parity (`v2_frontier_lut1.rs`), Windowed+Global ViT + STA hybrid backbone param counts, multi-scale shapes, `StandardGroups`/`MuSgd`, `.folo` transfer, 1-step `Trainer` smoke, and CPU/GPU F32+AMP+`ForwardPlans` parity (`v2_vit_sta.rs`), end-to-end `folo2-*` trainer/EMA/resume/export/transfer/`iou_head`/`auto_batch`/diagnostics/`Predictor` (SAHI + TTA + GPU) parity, the one-to-one head (`o2o` assignment, dual loss, `.folo` round trips, top-k), and ONNX export for independent `DynamicAxes` (`batch` / `hw`) and `FoloV2Model` (with `onnxruntime` parity when available) |
| `train/` (`main.rs`, `auto_batch.rs`, `aux_head.rs`, `distill.rs`, `distill_weights.rs`, `epoch_snapshots.rs`, `assign_loss.rs`, `wave7.rs`, `harden.rs`, `normuon_frontier.rs`) | The trainer on tiny synthetic sets (learning, checkpoints, bit-exact resume, legacy & `PC-PEMA` EMA contracts/resumes, trained predictor), GPU auto-batch VRAM-budget probing/clamping (`auto_batch_plan`, `probe_batch_size`, `Trainer` wiring), opt-in training-only auxiliary backbone supervision (`aux_head_gain`: bit-exact resume, zero inference/export params, baseline parity, transfer), distillation (`folo-*`, `folo2-*`, cross-family, `iou_head` + `bckd_gamma`/`gt_verify`), opt-in rolling epoch weight snapshots (`keep_last_epochs`: rolling `weights/epoch_NNN.folo` pruning, unfused `FileKind::Weights` + `ema.*` format, SWA `soup_to_bytes` + BN recalibration, bit-exact zero baseline, `--resume` continuity), the assigner & loss on hand-checked cases / `f64` reference / gradient checks, Wave-7 MAL / NWD-IoU / CWD / Floor Gauge / BCKD parity, end-to-end pipeline hardening (M4 resume, ONNX sizes/`o2o`/`f16`, zero-GT, extreme aspect ratios, corrupted `.folo` files), and NorMuon + Cautious MuSGD + frontier `folo2-n-plus` param-budget/bit-exact resume/W2 validation (`normuon_frontier.rs`) |
| `detect/` (`main.rs`, `int8.rs`, `int8_v2.rs`, `nms_fusion.rs`, `elc.rs`, `metrics_coco.rs`, `presets/`, `tile_tta.rs`, `track_thresholds.rs`) | int8 inference for `folo-*` and `folo2-*` (executor vs fake-quant, `ScratchPool`, sensitivity-aware selective-`f32` calibration, fused L1-tiled CPU attention, `.folo` `open_int8`, thread-count determinism), candidate-first CPU head parity, NMS vs naive reference, DFL fusion vs `bench/fusion/post.py`, ELC / DFL-consensus / DFL-repulse, evaluator hand-computed & pycocotools `COCOeval` parity, centralized checkpoint-aware inference preset resolution & automatic latency-budget profiling (`presets/mod.rs`, `presets/profile.rs`), SAHI tiled inference & TTA (`predict_tiled`, `predict_tta`, `PredictOptions`), ByteTrack (`predict_sequence`), per-image error diagnosis (`ImageDiagnostics`), global & per-class F1 confidence threshold calibration (`per_class_conf`), and complete `folo2` inference parity |
| `gpu/` (`main.rs`, `plan.rs`, `lazy_head.rs`, `loss.rs`, `loss_math.rs`, `soft_weights.rs`, `stal.rs`, `train_amp.rs`, `distill.rs`, `v2_residual.rs`) | GPU parity against the CPU: forward, f16, tensor cores, in-place concats, recorded `ForwardPlans`, candidate-first & fused `dfl_stats`, `folo2` GPU candidate-first / `ForwardPlans` / `Predictor` / distillation / fused `AreaAttentionBlock` + `AifiBlock` + `VitBlock` residual-norm parity, the GPU assigner and loss (including STAL `stal_min_px`, soft-weighted pseudo-labels, `S-AEIoU`, `CRPS-DFL`, and GPU-fused `VFL`/`QFL` parity), GPU training, mixed-precision AMP (including bit-exact CNN & ViT `SparseQueryRefiner` two-update resume), and GPU distillation (including its fused kernel against the tensor path) |

The `gpu` integration binary (`tests/gpu/`) needs a hardware GPU adapter and skips with a note without one
(`FOLO_GPU_TEST_SOFTWARE=1` runs most of them on a software adapter); f16 tests also skip without f16 compute, and
tensor-core / AMP GPU tests without tensor cores. Two tests are `#[ignore]`d:

- `tests/train/main.rs` `overfit_eight_images`: the MODEL.md §10.4 overfit run, minutes on a desktop CPU:
  `cargo test --release -p folo-vision --test train -- --ignored overfit`.
- `tests/gpu/main.rs` `letterbox_on_device_splits_a_batch_above_the_buffer_limit`: uploads more than the device's
  buffer limit (about 2 GiB).

Benchmarks (`cargo bench -p folo-vision --bench <name>`; each file's header lists its environment variables).
A change to a hot path reports numbers measured against the build before it; CONTRIBUTING.md names `gpu`, `cpu_e2e`
and `train_step`.

| Bench | Measures | Needs |
|---|---|---|
| `gpu` | The detector on the GPU: forward, predict and training step per scale and precision | GPU |
| `gpu_trainer` | End-to-end GPU `Trainer` throughput (`img/s`) and per-window cycle ms for `folo-n` / `folo2-n` (`f32`, `amp`, `o2o-amp`) | GPU |
| `sahi_tta` | Single-image and batched SAHI tiled inference + 3-scale hflip TTA latency on CPU (`int8`) and GPU (`f16`) | GPU (optional) |
| `cpu_e2e` | The CPU predictor end to end at batch 1 | Set `FOLO_BENCH_EDGES=1` with `FOLO_BENCH_WEIGHTS` and `FOLO_BENCH_IMAGES` for the trained edge refinement path. |
| `pyramid` | FOLO-n stride-two backbone convolutions and top-down entry projections with paired timings and numerical checks, including [wider v1 and v2 joins](../../docs/CORE.md#reusing-projections-across-detector-widths) with `FOLO_BENCH_WIDE=1`, `FOLO_BENCH_BATCH=2` | `RAYON_NUM_THREADS`, optionally `FOLO_BENCH_ITERS`, `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`, `FOLO_BENCH_IMAGES_N` |
| `int8_e2e` | int8 against `f32` CPU prediction end to end (rows 7 and 8), in-process alternation | `FOLO_BENCH_WEIGHTS` (a `folo quantize` output), `FOLO_BENCH_IMAGES` |
| `train_step` | One CPU training step: folo-n, 4 classes, 320 px, batch 16 (MODEL.md §10.6's configuration) | |
| `model` | The CPU forward pass (unfused and fused), `predict_raw` and the predictor | |
| `post` | Decode + NMS, the `o2o` top-k, batched NMS, RGB box refinement, the assigner and the evaluator. Append `-- --edges` to time only RGB refinement on 1 to 32 boxes, or `-- --dense` to replay multi-label CPU post-processing on trained outputs. | For `--dense`, set `FOLO_BENCH_WEIGHTS` and `FOLO_BENCH_IMAGES`. Add `FOLO_BENCH_E2E=1` to time the complete predictor too. |
| `loss` | `assign_batch`, the loss forward, forward + backward, on the CPU (`FOLO_BENCH_GPU_STAL=1`: paired GPU `stal_min_px=16` vs host fallback, `FOLO_BENCH_GPU_IGNORE=1`: GPU MAL with 0, 8 and 32 uncertain boxes per image) | GPU (optional) |
| `gpu_profile` | The GPU time of a fused inference forward, dispatch by dispatch | GPU |
| `kd_step` | The distillation term of one COCO batch: the tensor path against the fused kernel (`FOLO_GPU_PROFILE=1` for per-kernel timings) or raw P5 affinity at 480/640/800 pixels (`FOLO_BENCH_VFM=1`) | GPU |
| `gpu_latency` | Where the time of a synchronised batch-1 forward goes, call by call | GPU |
| `dispatch_ab` | Host cost of a fused GPU forward with the bind-group cache on and off | GPU |
| `plan_gate` | A fused GPU forward against replays of its recorded trace | GPU |
| `gpu_trained` | GPU prediction with trained weights on real images, including paired and four-view runs with `FOLO_BENCH_VIEWS=1` | GPU, `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES` |
| `candidates` | Candidate-first prediction with trained weights on real images, or a seeded four-class GPU IoU head with `--iou-replay` | `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES` or `FOLO_BENCH_ROUNDS` for replay |
| `head` | The `o2o` head (top-k) against the one-to-many head with NMS | an `o2o` model in `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES` |

## Further reading

- [VISION.md](../../docs/VISION.md): this crate in depth. [MODEL.md](../../docs/MODEL.md) and
  [METRICS.md](../../docs/METRICS.md): the specs it implements.
- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [FORMAT.md](../../docs/FORMAT.md) for `.folo` files, [CLI.md](../../docs/CLI.md) for `folo train / val / predict /
  export`.
- Neighbours: [folo-nn](../folo-nn/README.md), [folo-data](../folo-data/README.md),
  [folo-gpu](../folo-gpu/README.md), [folo-bench](../folo-bench/README.md), [folo-wasm](../folo-wasm/README.md).
