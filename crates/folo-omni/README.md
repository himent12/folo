# `folo-omni`

Unified **Vision + World Model** engine crate (`FoloOmniModel` & `LatentOmniModel`) combining real-time object
detection, action-conditioned Rectified Flow world modeling, streaming predictive temporal detection, parallel
batched rollouts, and Object-Aware GPU MPC planning inside a single pure GroupNorm + SiLU crate.

## Highlights

- **Single unified entity (`FoloOmniModel`)**:
  - **Perception**: `OmniPerceptionEncoder` (GroupNorm + SiLU pyramid `s0..p5` + SPPF + 2-D RoPE global attention)
    → `OmniNeck` (PAN-FPN with lossless `SPD-P2 -> P3` injection) → `OmniDetectHead` (decoupled anchor-free head
    emitting `folo_vision::model::v2::HeadOutputV2`, with optional `iou_head` and `PeakSuppress` O2O branch).
  - **Bidirectional Vision ↔ World bridges**:
    - *Vision → World*: `ObjectPriorInjector` injects spatial `[n3, s3, delta_n3]` priors into the `H/8` dynamics
      bottleneck and global `[GAP(n4), GAP(s4), GAP(n5), GAP(s5), scene_vec]` modulation into `cond` (strictly
      zero-initialised so initial trajectories preserve `x1_hat == (1 - tau) * c_last`).
    - *World → Vision*: `FuturePyramidAdapter` projects the dynamics bottleneck `d3` into a 3-scale `FuturePyramid`
      `{ f3, f4, f5 }` consumed by both `OmniDetectHead` (anticipatory future detection) and `PredictiveFusionGate`
      (zero-init gated residual fusion for temporal occlusion/stress recovery).
  - **Dynamics**: 4-level AdaGN + 2-D RoPE Rectified Flow `OmniDynamicsCore` reusing `folo-world`'s `CondEmbed`,
    `AdaGnResBlock`, `BottleneckAttnBlock`, and optional `SpatialMemoryCell`, plus an object-grounded
    `OmniRewardDoneHead`.
- **Unified inference runtimes (`OmniModel` for both `FoloOmniModel` & `LatentOmniModel`)**:
  - **`OmniRolloutEngine`**: extracts `OmniPerceptionContext` and precomputes `ObjectPriorInjector` + pooled object
    grounding **ONCE** per environment step outside the multi-step ODE / CFG loop (reusing cached `prev_n3` to halve
    perception compute, dropping dead `s0`/`s1` tensors immediately, and running `OmniRewardDoneHead` only on the final
    conditioned ODE step), emits `FuturePyramid` once on the last conditioned ODE evaluation with `t <= 0.5` (keeping
    4/8-step rollouts in-distribution with zero extra ODE evals), pre-caches discrete actions + null token on device,
    and compiles the full step into one cached `folo_gpu::ForwardPlans::run_many` GPU command list (with `vision_plans`
    caching single-image packed-`u8` `detect_image` + GPU `detect_candidates` and `future_head_plans` caching
    `anticipated_detections`).
  - **`TemporalDetectEngine`**: real-time streaming object detector fusing action-conditioned causal world-model
    physics priors via `PredictiveFusionGate` (with `use_predictive_fusion` and `emit_anticipated` A/B toggles),
    decoder-skipping action transitions (and memory-only bottleneck early exit when `use_predictive_fusion = false`),
    unified single-plan GPU `ForwardPlans::run_many` + single `download_many` execution, and O(1)-forked multi-step
    `anticipate()`.
  - **`BatchedOmniRolloutEngine`**: evaluates `B` parallel counterfactual trajectories in split cached GPU
    `ForwardPlans` (`perception_plans` + dynamics `plans` + `future_head_plans` so F32 `B = 16` stays well under the
    256 MiB plan cap with 100% replays), sharing `B = 1` root-step perception across all `B` branches after broadcast
    resets (`broadcast_root`), Common Random Numbers (`BatchedNoiseMode::Shared`), on-device `select_branches()`,
    latent-only `step_batch_latents()`, packed reward/done readback, and planned single-pass batched
    `decode_branch_detections()` (zero pixel decode).
- **Object-Aware & Policy-Guided GPU MPC planner (`OmniPlanner` & `ObjectAwareBranchScorer`)**:
  - Supports all four MPC strategies (`Exhaustive`, `BeamSearch` with on-device `select_branches`, `Cem`, `Mppi`),
    deterministic `f64` scoring over all five `folo_api::OmniPlanObjective` variants (`NeuralReward`, `Approach`,
    `Avoid`, `AlignAxis`, `KeepVisible`), zero-shot goal switching via `set_objectives()`, fast-path skipping of
    `decode_future_head` when only `NeuralReward` is active, optional terminal `WorldValueHead` or `OmniActorCritic`
    bootstrapping, TD-MPC2 policy-guided proposal trajectories (`policy_prior_fraction`), and `BeamSearch` policy prior
    bonuses (`policy_prior_weight`).
- **Native DreamerV3 / TD-MPC2 Imagination Actor-Critic RL (`rl/`)**:
  - **`OmniActorCritic`**: object- and memory-aware Actor (`OmniPolicyHead` — DreamerV3 unimix categorical or
    bounded tanh-Gaussian) and Twin/Ensemble `SymlogTwoHot` distributional Critics (`Min` / `Mean` aggregation)
    operating directly over `FoloOmniModel`'s shared perception pyramid (`[GAP(n3), GMP(n3), GAP(s3), GMP(s3),
    GAP(|delta_n3|), GAP(n5), GMP(n5)]` + optional `[GAP(memory), GMP(memory)]`) with zero duplicate pixel encoders.
  - **`OmniRlTrainer`** *(native, CPU + GPU + F16 AMP)*: trains directly inside `BatchedOmniRolloutEngine`
    imagination rollouts over neural rewards and/or zero-shot `OmniPlanObjective`s with survival-weighted TD(λ)
    returns, DreamerV3 5th/95th percentile `ReturnNormalizer`, slow-EMA target critic regularization, optional offline
    TD(λ) critic grounding & behavior-cloning anchor, and Dyna-style `collect_env_episodes`.
  - **Unified `.folo` persistence (`folo.task = "omni-rl"`)**: `wasm32`-clean byte IO and native atomic save/load/inspect
    preserving live Actor, live Critics, slow-EMA target Critics, `ActionSpace`, and `ReturnNormalizer` state.
- **Unified `.folo` container (`folo.task = "omni"`)**: `wasm32`-clean byte serialization plus native atomic save,
  load, inspect, F16 export, and full resumable checkpoints (`weights/last.folo`, `weights/best.folo`).
- **Multi-task joint objective & trainer (`objective/`, `train/`)**:
  - **Object-Aware Rectified Flow** (`x1`-MSE + Charbonnier L1 + spatial-gradient edge MSE weighted by feathered
    entity masks or detached P3 pseudo-saliency), optional **Self-Perceptual `P3 + P4 + P5`** feature matching via the
    frozen EMA `teacher.encoder` (`perceptual_loss_weight`), **single-pass shared perception** detection (`TAL/MAL`,
    `BCE/VFL/QFL`, `CIoU/R-PIoU`, `DFL`, `iou_head`, `o2o_head`), **calibrated JEPA `future_feat` & anticipatory
    `future_det`** (low-`t` main pass + causal self-generated high-`t` bottleneck pass with zero `x1` leakage),
    **Temporal Occlusion Training** through `PredictiveFusionGate`, optional **shortcut self-consistency**, and
    **auxiliary symlog reward & done** losses.
  - **`OmniTrainer`** supporting `Joint`, `VisionOnly` (any standard YOLO/COCO/synthetic `folo_data::Dataset`), and
    `WorldSelfSupervised` (unboxed `.fep` datasets) with WSD schedule, `PC-PEMA`, AMP + `GradScaler`, truncated BPTT
    through `SpatialMemoryCell`, Self-Forcing, Diffusion Forcing, `terminal_oversample`, `rare_class_oversample`, RAM
    caching, bit-exact CPU resume (`AdamW` & `MuSgd`), and `transfer_from_world_or_vision` (including BN-folding
    warm-start from `folo-vision` detectors).

## Module map

| file | responsibility |
|---|---|
| [src/lib.rs](src/lib.rs) | Crate documentation and public re-exports |
| [src/error.rs](src/error.rs) | `OmniError`, `Result<T>`, and internal error bridges |
| [src/config.rs](src/config.rs) | `OmniScale` (`TinyTest`/`Nano`/`Small`/`Medium`), `OmniScaleSpec`, `OmniModelConfig`, `to_world_model_config`, `to_api_summary` |
| [src/model/ops.rs](src/model/ops.rs) | Shared `ConvGnSilu`, `GnResBlock`, dtype alignment, AMP-safe spatial max, checkpoint helpers |
| [src/model/encoder.rs](src/model/encoder.rs) | `OmniPerceptionEncoder`, `OmniSppf`, `PerceptionPyramid` |
| [src/model/neck.rs](src/model/neck.rs) | `OmniNeck`, `OmniNeckFeatures`, `PredictiveFusionGate` |
| [src/model/detect_head.rs](src/model/detect_head.rs) | `OmniDetectHead` (`HeadOutputV2`, `iou_head`, `PeakSuppress` O2O, zero-redundant `cls_maps`) |
| [src/model/bridge.rs](src/model/bridge.rs) | `OmniPerceptionContext`, `ObjectPriorInjector`, `FuturePyramid`, `FuturePyramidAdapter` |
| [src/model/dynamics.rs](src/model/dynamics.rs) | `OmniDynamicsCore` (full, decoder-skipping, memory-only, and velocity-skipping prior passes), `OmniRewardDoneHead` |
| [src/model/fast_infer/mod.rs](src/model/fast_infer/mod.rs) | Packed `u8` GPU RGB upload, validated cached `[3, A]` anchors, `vision_plans`, `future_head_plans`, and fast `PreparedObjectPrior` dynamics helpers |
| [src/model/fast_infer/candidates.rs](src/model/fast_infer/candidates.rs) | In-plan GPU `Tensor::detect_candidates` sparse decode, exact first-class IoU tie-breaking, and tail-only batched overflow readbacks |
| [src/model/mod.rs](src/model/mod.rs) | `FoloOmniModel`, `LatentOmniModel`, `OmniVelocityOutput`, `Module` & `WorldModel` impls |
| [src/engine/mod.rs](src/engine/mod.rs) | `OmniModel` trait (`FoloOmniModel` & `LatentOmniModel`) and engine re-exports |
| [src/engine/helpers.rs](src/engine/helpers.rs) | Shared tensor tiling, action-history, codec, `wasm32` guard, and state-validation helpers |
| [src/engine/sampler.rs](src/engine/sampler.rs) | `sample_next_frame_omni` (hoisted `PreparedObjectPrior` + last-step reward/done + Euler/Midpoint/Heun + CFG + rescale + calibrated `t <= 0.5` `FuturePyramid`) |
| [src/engine/rollout.rs](src/engine/rollout.rs) | `OmniRolloutEngine`, `OmniRolloutState`, `OmniRolloutStep` (`ForwardPlans::run_many` + planned `anticipated_detections` + packed reward/done readback) |
| [src/engine/temporal_detect/mod.rs](src/engine/temporal_detect/mod.rs) | `TemporalDetectEngine`, `TemporalDetectOutput`, `AnticipatedStep`, `emit_anticipated` toggle, and eager/CPU execution |
| [src/engine/temporal_detect/gpu_plan.rs](src/engine/temporal_detect/gpu_plan.rs) | Unified single-plan GPU `ForwardPlans::run_many` + single `download_many` execution for `TemporalDetectEngine::detect_next` |
| [src/engine/batched/mod.rs](src/engine/batched/mod.rs) | `BatchedOmniRolloutEngine` (split `perception_plans` + dynamics `plans` + `future_head_plans`, `select_branches`, `step_batch_latents`, `decode_branch_detections`) |
| [src/engine/batched/helpers.rs](src/engine/batched/helpers.rs) | Context shape, state validation/broadcast helpers, and `broadcast_root`-aware `perception_plans` runner for `BatchedOmniRolloutEngine` |
| [src/engine/batched/state.rs](src/engine/batched/state.rs) | `BatchedOmniState` and `BatchedOmniStep` batched decoding helpers |
| [src/planner/mod.rs](src/planner/mod.rs) | `OmniPlannerConfig` and `OmniPlanner` with zero-shot objective switching, `OmniActorCritic` policy guidance, and warm-start shifting |
| [src/planner/objectives.rs](src/planner/objectives.rs) | `ObjectAwareBranchScorer` validating and scoring `folo_api::OmniPlanObjective` in `f64` |
| [src/planner/scoring.rs](src/planner/scoring.rs) | Discounted survival-weighted accumulator, `NeuralReward` fast path, `WorldValueHead` / `OmniActorCritic` terminal bootstrapping, and TD-MPC2 policy rollout proposals |
| [src/planner/tree.rs](src/planner/tree.rs) | `Exhaustive` and policy-guided `BeamSearch` (in-place `select_branches` + chunked) tree-search planners |
| [src/planner/sampling.rs](src/planner/sampling.rs) | TD-MPC2 policy-guided `Cem` and `Mppi` sampling-based trajectory optimization planners and warm-start shifting |
| [src/rl/mod.rs](src/rl/mod.rs) | Native DreamerV3 / TD-MPC2 Imagination Actor-Critic module exports |
| [src/rl/config.rs](src/rl/config.rs) | `OmniActorCriticConfig`, `OmniCriticAgg`, and native `OmniRlTrainConfig`, `OmniRlTrainReport`, `OmniCollectReport` |
| [src/rl/features.rs](src/rl/features.rs) | `OmniRlFeatures` and zero-duplicate-CNN feature extraction (`ctx`, `state`, `batched_state`, `future`) |
| [src/rl/dist.rs](src/rl/dist.rs) | `OmniPolicyDist` (DreamerV3 unimix categorical & bounded tanh-Gaussian log-prob, Jacobian, entropy, sampling) |
| [src/rl/model.rs](src/rl/model.rs) | `OmniPolicyHead`, `OmniCriticNet`, `OmniCriticEnsemble`, `OmniActorCritic`, and sub-ms `select_action` |
| [src/rl/returns.rs](src/rl/returns.rs) | Survival-weighted `compute_imagination_lambda_returns`, `compute_survival_weights`, and DreamerV3 `ReturnNormalizer` |
| [src/rl/io.rs](src/rl/io.rs) | `.folo` (`folo.task = "omni-rl"`) `wasm32`-clean byte IO and native save/load/inspect |
| [src/rl/episodes.rs](src/rl/episodes.rs) | Native `OmniRlEpisode` dataset encoding, reset-safe context/history packing, and cached feature extraction |
| [src/rl/trainer.rs](src/rl/trainer.rs) | Native `OmniRlTrainer` (imagination rollouts, TD(λ) twin critics, slow-EMA reg, offline grounding, BC, Dyna `collect_env_episodes`) |
| [src/io.rs](src/io.rs) | `.folo` (`folo.task = "omni"`) weights, byte IO, inspect, and F16 export |
| [src/objective/config.rs](src/objective/config.rs) | `OmniObjectiveConfig` (Rectified Flow + object-aware + future + temporal occlusion hyperparameters & validation) |
| [src/objective/mask.rs](src/objective/mask.rs) | `build_object_weight_map`, `combine_frame_boxes`, and on-device `build_pseudo_saliency_weight_map` |
| [src/objective/corrupt.rs](src/objective/corrupt.rs) | Deterministic on-device `corrupt_target_frames` & `corrupt_target_frames_with_boxes` (`TemporalOcclusionTraining`: entity-targeted `-1.0` blackout, noise, low-light dimming) |
| [src/objective/loss_helpers.rs](src/objective/loss_helpers.rs) | Shared perception extraction, detection + IoU loss, weighted flow terms, self-perceptual `P3..P5` loss, causal high-`t` `FuturePyramid` calibration, JEPA feature loss, shortcut distillation, CFG dropout |
| [src/objective/mod.rs](src/objective/mod.rs) | `OmniObjective`, `OmniLoss`, `OmniLossValues` (`Joint`, `VisionOnly`, `WorldSelfSupervised`) |
| [src/train/config.rs](src/train/config.rs) | `OmniTrainConfig`, `OmniEpochReport`, `OmniTrainSummary`, optimizer/WSD builders, resume compatibility checks |
| [src/train/batch.rs](src/train/batch.rs) | Sequence/box batch unpacking, single/multi-step Self-Forcing, and truncated BPTT microbatch unrolling |
| [src/train/checkpoint.rs](src/train/checkpoint.rs) | Full resumable `folo.task = "omni"` checkpoint save/inspect/resume and `transfer_from_world_or_vision` |
| [src/train/vision_transfer.rs](src/train/vision_transfer.rs) | Pretrained `folo-vision` (`FoloModel`/`FoloV2Model`) BN-folding, `Conv2d` warm-start transfer into `encoder.*`/`neck.*`, and transactional commit helpers |
| [src/train/trainer/mod.rs](src/train/trainer/mod.rs) | `OmniTrainer` (`new_world`, `new_vision`, `resume`, `train_epoch`, `run_steps`, `run`, shared accumulation loop) |
| [src/train/trainer/step.rs](src/train/trainer/step.rs) | Microbatch forward/backward steps, AMP/optimizer update, validation, and loss aggregation helpers |
| [src/train/mod.rs](src/train/mod.rs) | Native-only training module exports |
| [tests/model.rs](tests/model.rs) | Config, scales, rectangular shapes, zero-init invariants, finite-diff `grad_check`, checkpointing, `RolloutEngine`, `LatentOmniModel`, and `.folo` IO tests |
| [tests/gpu.rs](tests/gpu.rs) | GPU vs CPU parity (vision, prior fusion, dynamics, F16) and `ForwardPlans::run_many` replay tests |
| [tests/engine_and_planner/main.rs](tests/engine_and_planner/main.rs) | Integration tests for `OmniRolloutEngine`, calibrated multi-step ODE `FuturePyramid` emission (`sampler_calibration.rs`), `TemporalDetectEngine`, `BatchedOmniRolloutEngine`, `ObjectAwareBranchScorer`, `OmniPlanner`, and speed/parity/plan-replay checks (`speed_parity.rs`, CPU + GPU) |
| [tests/rl/main.rs](tests/rl/main.rs) | Integration tests for `folo_omni::rl`: survival-weighted TD(λ) & `ReturnNormalizer` (`returns_and_io.rs`), `folo.task = "omni-rl"` round-trips, finite-diff `grad_check` & GPU/CPU parity (`model_and_grad.rs`), imagination RL convergence, Dyna `collect_env_episodes`, and Policy-Guided GPU MPC (`imagination_and_mpc.rs`) |
| [tests/train/main.rs](tests/train/main.rs) | Multi-task objective gradient checks, causal high-`t` calibration & self-perceptual loss (`perceptual_and_fp_cal.rs`), joint/vision-only/self-supervised convergence, temporal occlusion recovery, `vision_transfer`, `rare_class_oversample`, `into_best_model` peak-epoch restoration & `Joint` `val_det_loss` (`best_and_val_det.rs`, `best_resume_and_val_edges.rs`), bit-exact resume (`AdamW`/`MuSgd` + BPTT + Self-Forcing), and GPU F16 AMP smoke tests |
| [benches/omni_speed.rs](benches/omni_speed.rs) | GPU/CPU microbenchmarks (`detect_image`, `OmniRolloutEngine`, `TemporalDetectEngine`, `BatchedOmniRolloutEngine`, `OmniPlanner`) vs standalone `folo-vision` & `folo-world` baselines |
