# `folo-omni`

Unified **Vision + World Model** engine crate (`FoloOmniModel` & `LatentOmniModel`) combining real-time object
detection, action-conditioned Rectified Flow world modeling, streaming predictive temporal detection, parallel
batched rollouts, and Object-Aware GPU MPC planning inside a single pure GroupNorm + SiLU crate.

## Highlights

- **Single unified entity (`FoloOmniModel`)**:
  - **Perception**: `OmniPerceptionEncoder` (GroupNorm + SiLU pyramid `s0..p5` + SPPF + 2-D RoPE global/windowed
    attention, with optional lossless 2×2 space-to-depth `spd_stem`) → `OmniNeck` (PAN-FPN with lossless
    `SPD-P2 -> P3` injection and optional stride-4 top-down `p2_head` `out2_proj` → `out2_res` branch) → `OmniDetectHead`
    (decoupled anchor-free head emitting `folo_vision::model::v2::HeadOutputV2` over P3–P5 or P2–P5, with optional
    `iou_head` and `PeakSuppress` O2O branch while keeping `FuturePyramid` decoding at P3–P5).
  - **Practical high-resolution scaling (`spd_stem`, `attn_window`, `pixel_perception`, `OmniResizePolicy`)**:
    - `spd_stem = true` replaces stride-1 `stem_conv + stem_res + down1` with lossless `space_to_depth_2x2` +
      `ConvGnSilu(4*in_ch -> c1, k=1)`.
    - `attn_window > 0` runs shifted windowed 2-D RoPE attention (`O(N * W² * C)`) in `OmniDynamicsCore` and
      `encoder.p5_attn`, decoupling `max_grid_hw` from image resolution.
    - `pixel_perception = true` (paired with `WorldVae(d4)`) runs full-resolution RGB perception with native
      `[8, 16, 32]` detection strides while running `OmniDynamicsCore` on 4×-downsampled latents, relaxing
      `LatentOmniModel` pixel divisibility from `% 128` to `% 32` (`512×288`, `640×384`, `1280×736`).
    - `OmniResizePolicy::{Strict, Letterbox, Stretch}` and `detect_image_letterboxed` accept arbitrary
      `1280×720` / `1920×1080` frames and unmap detections + anticipated boxes back to original source pixels.
  - **Bidirectional Vision ↔ World bridges**:
    - *Vision → World*: `ObjectPriorInjector` injects spatial `[n3, s3, delta_n3]` priors into the `H/8` dynamics
      bottleneck and global `[GAP(n4), GAP(s4), GAP(n5), GAP(s5), scene_vec]` modulation into `cond` (strictly
      zero-initialised so initial trajectories preserve `x1_hat == (1 - tau) * c_last`, with opt-in parameter-free
      RMS appearance normalization via `normalize_scene_prior`).
    - *World → Vision*: `FuturePyramidAdapter` projects the dynamics bottleneck `d3` into a 3-scale `FuturePyramid`
      `{ f3, f4, f5 }` consumed by both `OmniDetectHead` (anticipatory future detection) and `PredictiveFusionGate`
      (zero-init gated residual fusion for temporal occlusion/stress recovery).
    - *Looped Bidirectional Equilibrium (`bridge_loops`, `bridge_step_mod`)*: opt-in `OmniModelConfig::bridge_loops` (default `1` =
      bit-exact legacy behavior, `1..=8`, zero extra backbone parameters) iterates damped fixed-point relaxation
      (`n^(k+1) = n^(k) + omega_k * (gate_fuse(n^(k), f^(k)) - n^(k))`, `omega_k = 1 / (k + 1)`) between perception
      neck features and the causal dynamics bottleneck (`refine_bridge_equilibrium` / `forward_vision_equilibrium`),
      optionally paired with `bridge_step_mod = true` (`BridgeStepModulator` wrapping three zero-initialised
      `folo_nn::LoopedStepModulator`s across `{ n3, n4, n5 }` for learned per-step FiLM modulation with exact
      step-0 bit-identity).
  - **Dynamics**: 4-level AdaGN + 2-D RoPE Rectified Flow `OmniDynamicsCore` reusing `folo-world`'s `CondEmbed`,
    `AdaGnResBlock`, `BottleneckAttnBlock` (or opt-in `diff_attn = true` `DiffBottleneckAttnBlock` built on
    `folo_nn::DiffMultiHeadAttention`), and optional multi-timescale chrono-initialized `SpatialMemoryCell`
    (with optional object-grounded `MemoryWriteGate` and `F32` slow-lane state carry), plus an object-grounded
    `OmniRewardDoneHead` and optional causal `ActionPriorHead` (`action_prior_head = true`, predicting the next
    discrete or continuous action from pooled perception, optional memory, and *past-only* action history `0..L-1`).
    GPU inference dispatches WebGPU-portable single-kernel `folo_gpu::group_norm_film_act` (`adagn_act`) and
    `folo_gpu::qk_rmsnorm_rope2d` (`FOLO_NO_FUSED_OMNI_OPS=1` opts out for paired A/B benchmarks).
- **Unified inference runtimes (`OmniModel` for both `FoloOmniModel` & `LatentOmniModel`)**:
  - **`OmniRolloutEngine`**: extracts `OmniPerceptionContext` and precomputes `ObjectPriorInjector` + pooled object
    grounding **ONCE** per environment step outside the multi-step ODE / CFG loop (reusing cached `prev_n3` to halve
    perception compute, dropping dead `s0`/`s1` tensors immediately, and running `OmniRewardDoneHead` only on the final
    conditioned ODE step), emits `FuturePyramid` once on the last conditioned ODE evaluation with `t <= 0.5` (keeping
    4/8-step rollouts in-distribution with zero extra ODE evals), pre-caches discrete actions + null token on device,
    supports unconditioned (`step_unconditioned`/`rollout_unconditioned` with automatic 2× CFG null bypass) and
    action-free autonomous forecasting (`step_autonomous`/`rollout_autonomous` with `AutonomousForecastMode`),
    and compiles the full step into one cached `folo_gpu::ForwardPlans::run_many` GPU command list (with two-lane
    batched opposite-noise GPU execution when `antithetic_mean = true`, `cfg_scale = 1.0`, `B = 1`, `vision_plans`
    caching single-image packed-`u8` `detect_image` + GPU `detect_candidates`, and `future_head_plans` caching
    `anticipated_detections`).
  - **`TemporalDetectEngine`**: real-time streaming object detector fusing action-conditioned causal world-model
    physics priors via `PredictiveFusionGate` (with `use_predictive_fusion`, `emit_anticipated`, and
    `emit_reward_done` A/B toggles), opt-in `TemporalPersistenceConfig` (fused neck feedback into `prev_n3` /
    `prepared_prior` plus zero-sync host `PersistentObjectSlot` coasting & re-identification across 5–30s occlusions),
    opt-in CPU RGB24 scene-cut auto-reset (`with_scene_cut_guard` / `SceneCutGuardConfig::recommended()`),
    opt-in strictly causal host-side temporal confidence accumulation (`with_temporal_confidence` /
    `TemporalConfidenceFilter` + `TemporalConfidenceConfig::recommended()`, lifting weak moving targets and
    suppressing small recurring stationary false positives via area-gated rolling history while exposing causal
    1-step `PredictedTrackHint`s),
    decoder-skipping action transitions (and memory-only bottleneck early exit when `use_predictive_fusion = false` or
    `emit_reward_done = false`), split-stage GPU `ForwardPlans::run_many` (`detect_plans` + `dynamics_plans`) + single
    `download_many` execution avoiding 256 MiB plan refusals and eviction thrashing at high resolutions, O(1)-forked
    multi-step `anticipate()`, `anticipate_unconditioned()`, `anticipate_autonomous()`, and zero-mutation multimodal
    forecasting via `anticipate_multimodal_with_engine()`.
  - **`MultiFutureForecaster`**: first-class stochastic multimodal future forecasting engine over any `OmniModel`
    supporting antithetic `(z0, -z0)` noise pairing (`FutureNoiseStrategy::Antithetic`) reusing cached GPU
    `ForwardPlans`, committed `x_1` (`c_last`) batched detection decoding (`FutureDecodeSource::ResolvedFrame`,
    eliminating `t <= 0.5` half-commitment blur), strict anti-collapse config validation, deterministic zero-`libm`
    medoid trajectory clustering (`OutcomeMode`), and per-horizon ensemble consensus (`HorizonConsensus`).
  - **`OmniReflexRunner`**: zero-weight-duplication, single-plan 60+ Hz reflex runtime (System-1) compiling
    `u8 RGB -> [-1,1] -> encoder -> neck -> optional cached PredictiveFusionGate -> detect_head + GPU candidates ->
    GeoSpatial RL features -> OmniActorCritic` into one cached `ForwardPlans::run_many` command list and one
    `download_many` readback with zero dynamics UNet compute, zero duplicate encoder passes, and opt-in
    `with_scene_cut_guard` auto-reset on scene cuts or resolution switches.
  - **`BatchedOmniRolloutEngine`**: evaluates `B` parallel counterfactual trajectories in split cached GPU
    `ForwardPlans` (`perception_plans` + dynamics `plans` + `future_head_plans` so F32 `B = 16` stays well under the
    256 MiB plan cap with 100% replays), sharing `B = 1` root-step perception across all `B` branches after broadcast
    resets (`broadcast_root`), optional `BatchedPriorMode::FuturePyramidReuse` (skipping `encoder + neck` on
    imagination steps `h >= 1` with O(1) epoch-cached `FuturePyramidTag` weight provenance), Common Random Numbers
    (`BatchedNoiseMode::Shared`), on-device `select_branches()`, latent-only `step_batch_latents()`, unconditioned
    `step_batch_unconditioned()` (with CFG null bypass), action-free `rollout_batch_autonomous()`, packed
    reward/done readback, and planned single-pass batched `decode_branch_detections()` (zero pixel decode).
  - **Tiled High-Resolution Detection (`detect_image_tiled`)**: SAHI-style sliced inference (`OmniTileConfig`,
    `OmniTiledOutput`) reusing `folo_vision::tile` for deterministic overlapping tile generation, aspect-preserving
    letterboxing & exact unmapping into `[0, width] x [0, height]`, batched tile forward passes (`tile_batch`),
    optional full-frame global pass, and IoS/IoU cross-tile box merging across both `FoloOmniModel` and
    `LatentOmniModel`.
  - **Motion-Guided Adaptive High-Resolution Cropping (`adaptive_crop`)**: strictly causal, zero-steady-state-allocation
    `AdaptiveCropProposer` (`<= K` bounded crops/frame combining causal track priors, EMA-background-subtracted
    surround-contrast motion salience with inner-core max-coverage, and round-robin sweep fallback), batched
    `AdaptiveCropRunner` reusing `tiled.rs` batch packing & OOM halving with optional subset/reordered class remapping,
    and `wasm32`-clean `merge_full_and_crop_detections` with interior-crop-edge truncation filtering and full-frame
    large-object protection.
  - **`detect_image_tta` (`OmniTtaConfig`, `OmniTtaOutput`)**: multi-scale centered zoom crops and horizontal-flip
    Test-Time Augmentation (with optional involutive `flip_class_map` and crop-visibility-aware Weighted Box Fusion)
    over both `FoloOmniModel` and `LatentOmniModel`.
  - **Variance-reduced diverse multi-future sampling (`diverse_rollout`)**: `sample_diverse_noise` and
    `sample_diverse_futures` roll out `K` parallel futures in one batched pass per horizon step using
    `DiverseNoiseStrategy::{Independent, Antithetic, Orthogonal, AntitheticOrthogonal}` (blockwise Gram-Schmidt
    orthogonalized and antithetic Gaussian noise ensembles with zero `libm` and zero `unsafe`; standalone
    `sample_diverse_noise` and CPU rollouts work on `wasm32`, while browser WebGPU rejects synchronous readback) for
    broader angular mode coverage and lower Monte-Carlo variance on linear/monotonic/smooth functionals at small `K`.
  - **Unsupervised test-time venue adaptation (`venue_adapt`)**: `VenueColorProfile` + `VenueColorCalibrator`
    (zero-backprop Bayesian-shrunk per-channel RGB mean/std calibration compiled into a deterministic `3×256` `u8` LUT)
    and Tent/EATA-style `adapt_group_norm_affine` (adapts only targeted `GroupNorm` affine `.weight`/`.bias` tensors
    via confidence-weighted detection entropy minimization + source-weight L2 anchor regularization with transactional
    `NormAffineSnapshot` capture, rollback on error, and bit-identical restore across `FoloOmniModel` and
    `LatentOmniModel`).
- **Object-Aware & Policy-Guided GPU MPC planner (`OmniPlanner` & `ObjectAwareBranchScorer`)**:
  - Supports all four MPC strategies (`Exhaustive`, `BeamSearch` with on-device `select_branches`, `Cem`, `Mppi`),
    deterministic `f64` scoring over all five `folo_api::OmniPlanObjective` variants (`NeuralReward`, `Approach`,
    `Avoid`, `AlignAxis`, `KeepVisible`), zero-shot goal switching via `set_objectives()`, fast-path skipping of
    `decode_future_head` when only `NeuralReward` is active, optional terminal `WorldValueHead` or `OmniActorCritic`
    bootstrapping (all feature layouts, `V`-critic or `Q`-critic, with or without `SimNorm`), unified
    single-batch mixed Policy + Exploratory rollout evaluation (`planner/mixed.rs` + `RootPolicyCache`), opt-in
    `fast_future_prior` & `fast_future_rl_features` zero-re-encode lookahead, opt-in Quasi-Monte-Carlo Halton
    low-discrepancy continuous action sampling (`qmc_sampling`, default `false`), TD-MPC2 policy-guided proposal
    trajectories (`policy_prior_fraction`), `BeamSearch` policy prior bonuses (`policy_prior_weight`), and risk-averse
    uncertainty controls (`critic_uncertainty_beta`, multi-replica `uncertainty_replicas`/`flow_uncertainty_beta` LCB,
    conservative `horizon_reliability_decay` & `confidence_weighted_objectives` leaving `Avoid` full-strength, and
    `max_plan_uncertainty` / `OmniPlanReport::reliable`).
- **Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic RL (`rl/`)**:
  - **`OmniActorCritic`**: object- and memory-aware Actor (`OmniPolicyHead` — DreamerV3 unimix categorical or
    bounded tanh-Gaussian, with optional TD-MPC2 `SimNorm` simplex normalization) and Twin/Ensemble `SymlogTwoHot`
    distributional `V(s)` or discrete action-value `Q(s, a)` Critics (`Min` / `Mean` aggregation; `sota_for_model`
    enables `GeoSpatial` + `SimNorm-8` + sharper 65-bin `SymlogTwoHot` + discrete `Q`-critics) operating directly over
    `FoloOmniModel`'s shared perception pyramid. Use `LegacyPool` for global features, `GeoSpatial` for
    geometry and motion, or `ObjectRelations` for compact class positions and nearby targets.
  - **`OmniRlTrainer`** *(native, CPU + GPU + F16 AMP)*: trains directly inside `BatchedOmniRolloutEngine`
    imagination rollouts over neural rewards and/or zero-shot `OmniPlanObjective`s with survival-weighted TD(λ)
    returns, DreamerV3 5th/95th percentile `ReturnNormalizer`, PPO clipped multi-epoch reuse, Zero-Variance Exact
    Discrete Expected-Q soft policy gradients, critic-ensemble epistemic curiosity, TD-error prioritized replay,
    zero-duplicate-perception `FuturePyramid` imagination, slow-EMA target critic regularization, optional offline
    TD(λ) critic grounding & behavior-cloning anchor, periodic MPC expert distillation, and Dyna-style
    `collect_env_episodes` (Actor or Policy-Guided `OmniPlanner` for all feature layouts).
    For a short CPU experiment, `OmniRlTrainer::new_with_calibrated_actor` initializes the first actor
    layer from the feature means and scales in the frozen replay. The ordinary trainer stays unchanged.
    `OmniRlTrainConfig::ranked_for_model` compares discrete actions or mirrored continuous controls
    from a shared replay state. Pair it with `OmniActorCriticConfig::ranked_for_model` or use `rl-train --ranked`.
    `OmniActorCritic::fit_from_motion` fits a greedy actor directly from logged rewards and object movement.
    When rewards are sparse, `--relation-weight 3` lets a discrete or continuous actor learn which pairs to
    approach or avoid from motion and rewards in scored replay. Use `--bc-weight 0` for random logs.
  - **Unified `.folo` persistence (`folo.task = "omni-rl"`, spec v1 & v2)**: `wasm32`-clean byte IO and native atomic
    save/load/inspect preserving live Actor, live `V`/`Q` Critics, slow-EMA target Critics, `ActionSpace`, and
    `ReturnNormalizer` state with full v1 backward compatibility.
- **Unified `.folo` container (`folo.task = "omni"`)**: `wasm32`-clean byte serialization plus native atomic save,
  load, inspect, F16 export, optional post-hoc [`OmniCalibration`](src/uncertainty/mod.rs) metadata, and full resumable
  checkpoints (`weights/last.folo`, `weights/best.folo`).
- **Predictive uncertainty, surprise telemetry, flow dispersion & reliability gating (`uncertainty/`)**:
  - **Blackout vs. prior-mismatch separation**: `PredictiveFusionGate::forward_with_telemetry` and `SurpriseTracker`
    track per-level relative surprise (`|f_l - n_l| / (|n_l| + eps)`) and running observation energy ratio, keeping
    predictive fusion open during camera blackouts/low-light while abstaining or soft-attenuating on clean scene cuts
    and mismatched priors (packed into the existing single GPU `download_many` batch with zero extra syncs; automatic
    stale-prior abstention in `OmniReflexRunner` after `max_prior_age` frames).
  - **Batched flow ensemble dispersion**: `sample_next_frame_omni_ensemble` reuses `extract_perception_context` once
    and evaluates `K` independent `z0 ~ N(0, I)` trajectories in one `[B * K, ...]` pass to report latent dispersion,
    `FuturePyramid` feature dispersion, reward std, predictive terminal entropy, and BALD mutual information.
  - **Post-hoc calibration, DFL box uncertainty & Information-Filter Kalman box fusion**: `wasm32`-clean binary
    temperature scaling (`fit_temperature_binary`), exponential horizon reliability decay (`fit_horizon_decay`,
    `TemporalDetectEngine::anticipate_calibrated`), finite-sample split-conformal quantiles (`fit_conformal_threshold`),
    4-side DFL bin entropy & pixel std (`dfl_box_uncertainty`), and precision-weighted Gaussian Information-Filter
    temporal box fusion with 4-DOF Mahalanobis chi-squared teleportation gating (`uncertainty/kalman_fusion.rs`:
    `GaussianBox`, `KalmanBoxFusionConfig`, `fuse_gaussian_box_pair`, `fuse_temporal_gaussian_boxes`,
    `fuse_temporal_detections`).
- **Multi-task joint objective & trainer (`objective/`, `train/`)**:
  - **Object- + Motion-Aware Rectified Flow** (`x1`-MSE + Charbonnier L1 + spatial-gradient edge MSE + 2-octave
    spectral Laplacian pyramid detail loss + two-point Straight-Flow trajectory rectification, weighted by feathered
    entity masks or detached P3 pseudo-saliency combined additively with normalized frame-to-frame motion salience
    `|x1 - c_last|` via `motion_flow_weight`, strictly keeping `mean_all(W) == 1.0`), straight-through Vision → World
    soft gradient scaling (`prior_grad_scale`), optional **Self-Perceptual `P3 + P4 + P5`** feature matching via the
    frozen EMA `teacher.encoder` (`perceptual_loss_weight`), **single-pass shared perception** detection (`TAL/MAL`,
    `BCE/VFL/QFL`, `CIoU/R-PIoU`, `DFL`, `iou_head`, `o2o_head`), **calibrated V-JEPA `future_feat`** (Pseudo-Huber +
    epsilon-normalized channel cosine direction distance via `jepa_cosine_weight` and optional frozen EMA target
    network via `jepa_use_ema_target`) & anticipatory **`future_det`** (low-`t` main pass + causal self-generated
    high-`t` bottleneck pass with zero `x1` leakage), **multi-frame `TemporalOcclusionTraining`**
    (`temporal_corrupt_prob` + `context_corrupt_prob` + small/minority entity knockout `small_entity_knockout_prob`
    + BPTT multi-frame sustained entity occlusion spans `sustained_occlusion_prob` + O(1)-VRAM detached
    `SpatialMemoryCell` gap-carry `memory_gap_steps_min..=memory_gap_steps_max` + differentiable causal temporal prior
    `temporal_prior_grad` through `PredictiveFusionGate`), suffix-only current-action dropout
    (`current_action_drop_prob`), causal `ActionPriorHead` supervision (`action_prior_loss_weight`), optional **shortcut
    self-consistency**, and **auxiliary symlog reward & done** losses (plus curated `OmniObjectiveConfig::sota()`,
    `sota_v2()`, `long_horizon_memory()`, and multimodal-preserving `multimodal()` presets, and multi-step stochastic
    Self-Forcing via `self_forcing_ode_steps`).
  - **`OmniTrainer`** supporting pixel-space (`new_world`, `new_vision`) and first-class latent-space (`new_latent`,
    `new_latent_from_cache`, `resume_latent`, `into_best_latent_model` over `folo_world::LatentEpisodeCache` +
    synchronized `WorldBoxSidecar` boxes) in `Joint`, `VisionOnly`, and `WorldSelfSupervised` modes with WSD schedule,
    differential LRs (`head_lr_scale`, `encoder_lr_scale`, `dynamics_lr_scale`), `freeze_encoder_epochs`, deterministic
    resumable EMA task balancing (`adaptive_task_balance`), interleaved multi-dataset Vision + World co-training
    (`with_aux_vision_dataset`, `aux_vision_every`, `aux_vision_weight`), zero-extra-forward validation `val_map50` +
    `OmniBestMetric` (`ValPsnr` / `ValDetLoss` / `JointComposite`), `PC-PEMA`, AMP + `GradScaler`, truncated BPTT
    through `SpatialMemoryCell`, Self-Forcing (with optional unconditioned action dropout via
    `self_forcing_action_drop_prob`), Diffusion Forcing, `terminal_oversample`, `rare_class_oversample`, RAM
    caching, bit-exact CPU resume (`AdamW` & `MuSgd`), frozen `FoloV2Model` vision-teacher pseudo-labeling
    (`FrozenVisionTeacher`, `VisionTeacherConfig`, `with_vision_teacher`) for zero-manual-label video adaptation,
    and `transfer_from_world_or_vision` (including BN-folding warm-start from `folo-vision` detectors with explicit
    `< 25%` `low_coverage_warning`).

## Module map

| file | responsibility |
|---|---|
| [src/lib.rs](src/lib.rs) | Crate documentation and public re-exports |
| [src/error.rs](src/error.rs) | `OmniError`, `Result<T>`, and internal error bridges |
| [src/config.rs](src/config.rs) | `OmniScale` (`TinyTest`/`Nano`/`Small`/`Medium`), `OmniScaleSpec`, `OmniModelConfig` (including opt-in `dfl_margin: 0..=MAX_DFL_MARGIN`, `p2_head`, `spd_stem`, `attn_window`, `pixel_perception`, `diff_attn`, `bridge_loops`, `bridge_step_mod`, `action_prior_head`), `to_world_model_config`, `to_api_summary` |
| [src/model/ops.rs](src/model/ops.rs) | Shared `ConvGnSilu`, `GnResBlock`, dtype alignment, AMP-safe spatial max, checkpoint helpers |
| [src/model/fused_gpu.rs](src/model/fused_gpu.rs) | Inference-only fused WGSL GPU dispatch wrappers (`folo_gpu::group_norm_film_act` & `folo_gpu::qk_rmsnorm_rope2d`) and `FOLO_NO_FUSED_OMNI_OPS` toggle (`fused_omni_ops_enabled` / `set_fused_omni_ops_enabled`) |
| [src/model/cpu_adagn.rs](src/model/cpu_adagn.rs) | Tests for [the shared CPU residual blocks](../../docs/OMNI.md#cpu-inference-in-the-flow-loop), including overflow fallback, skip preservation and repeated conditioning |
| [src/model/upsample.rs](src/model/upsample.rs) | Dispatch the decoder and future pyramid to [shared CPU projections](../../docs/OMNI.md#shared-decoder-projections) |
| [src/model/encoder.rs](src/model/encoder.rs) | `OmniPerceptionEncoder`, `OmniSppf`, `PerceptionPyramid` |
| [src/model/neck.rs](src/model/neck.rs) | `OmniNeck` (folded `SPD -> Conv2x2` `p2_proj` & `Conv1x1` up-split), `OmniNeckFeatures`, `PredictiveFusionGate` (`forward_with_telemetry` & on-device reliability gating) |
| [src/model/detect_head.rs](src/model/detect_head.rs) | `OmniDetectHead` (`HeadOutputV2`, `dfl_margin`, `iou_head`, `PeakSuppress` O2O, zero-redundant `cls_maps`) |
| [src/model/action_prior.rs](src/model/action_prior.rs) | Optional causal `ActionPriorHead` (`LayerNorm` + `SiLU`, past-only `0..L-1` action history), `ActionPriorOutput`, `ActionForecastSampling` |
| [src/model/bridge.rs](src/model/bridge.rs) | `OmniPerceptionContext`, `ObjectPriorInjector` (with opt-in RMS `normalize_scene_prior`), `FuturePyramid`, `FuturePyramidAdapter`, and opt-in damped fixed-point `EquilibriumBridgeOutput` (`bridge_loops`, `damped_relax_neck`, `refine_bridge_equilibrium`, `forward_vision_equilibrium`) |
| [src/model/bridge_mod.rs](src/model/bridge_mod.rs) | Opt-in `BridgeStepModulator` (`bridge_step_mod`) wrapping three zero-initialised `folo_nn::LoopedStepModulator`s across `{ n3, n4, n5 }` for per-step equilibrium modulation |
| [src/model/diff_attn_block.rs](src/model/diff_attn_block.rs) | Opt-in `DiffBottleneckAttnBlock` (`diff_attn`) built on `folo_nn::DiffMultiHeadAttention` with global/windowed 2-D RoPE and fused GPU `group_norm_film_act` + `qk_rmsnorm_rope2d` inference |
| [src/model/memory_gate.rs](src/model/memory_gate.rs) | `MemoryWriteGate` (zero-init pre-memory semantic residual & per-cell occlusion write gate) |
| [src/model/dynamics.rs](src/model/dynamics.rs) | `OmniDynamicsCore` (full, decoder-skipping, memory-only, subset-decoded, and velocity-skipping prior passes) |
| [src/model/dynamics/levels.rs](src/model/dynamics/levels.rs) | Structural UNet level containers (`DownLevel`, `UpStage`, `UpLevel`) and `MidAttnBlock` (`Standard` / `Diff`) dispatch |
| [src/model/dynamics/reward_head.rs](src/model/dynamics/reward_head.rs) | `OmniRewardDoneHead` (object-grounded multi-scale symlog reward & 2-class done head) |
| [src/model/dynamics/ode_hoist.rs](src/model/dynamics/ode_hoist.rs) | `OdePairMode` (`Single`/`Cfg`/`Antithetic`), `PreparedOdeCond`, `PreparedOdeOutput`, hoisted `CondEmbed` static branch & `in_conv` context projection, CFG / two-lane opposite-noise rank-2 broadcast + per-lane parity memory/head helpers, and scalar `decode_velocity_scalar` |
| [src/model/fast_infer/mod.rs](src/model/fast_infer/mod.rs) | Packed `u8` GPU RGB upload, validated cached `[3, A]` anchors, `vision_plans`, `future_head_plans`, and fast `PreparedObjectPrior` dynamics helpers |
| [src/model/fast_infer/candidates.rs](src/model/fast_infer/candidates.rs) | In-plan GPU `Tensor::detect_candidates_with_iou` sparse decode (with `remove_dfl_margin`), exact first-class IoU tie-breaking, and tail-only batched overflow readbacks |
| [src/model/latent.rs](src/model/latent.rs) | `LatentOmniModel` (`FoloOmniModel` + `WorldVae` `SpatialCodec`) |
| [src/model/mod.rs](src/model/mod.rs) | `FoloOmniModel`, `OmniVelocityOutput`, `Module` & `WorldModel` impls |
| [src/engine/mod.rs](src/engine/mod.rs) | `OmniModel` trait (`FoloOmniModel` & `LatentOmniModel`) and engine re-exports |
| [src/engine/adaptive_crop/mod.rs](src/engine/adaptive_crop/mod.rs), [proposer.rs](src/engine/adaptive_crop/proposer.rs) | Strictly causal, zero-alloc `AdaptiveCropProposer` (`AdaptiveCropConfig`, `MotionDiffMode`, `CropOrigin`, `AdaptiveCropProposal`, `CropTrackHint`), batched `AdaptiveCropRunner` (`AdaptiveCropOutput`, `AdaptiveCropStats`), and `wasm32`-clean full-frame-preserving `merge_full_and_crop_detections` |
| [src/engine/cut_guard.rs](src/engine/cut_guard.rs) | Opt-in `wasm32`-clean CPU RGB24 scene-cut detector (`SceneCutGuardConfig`, `SceneCutEvent`, `CutEvaluation`, `StreamCutGuard`) with transactional `evaluate`/`commit` and resolution-change reset |
| [src/engine/helpers.rs](src/engine/helpers.rs) | Shared tensor tiling, action-history, codec, `wasm32` guard, and state-validation helpers |
| [src/engine/preprocess.rs](src/engine/preprocess.rs) | `OmniResizePolicy` (`Strict` / `Letterbox` / `Stretch`) arbitrary-resolution frame preprocessing and `Letterbox::unmap_xyxy` box unmapping |
| [src/engine/sampler.rs](src/engine/sampler.rs) | `sample_next_frame_omni` (optional [two-lane GPU opposite-noise averaging](../../docs/OMNI.md#mean-forecast-from-opposite-noise) + [learned motion](../../docs/notes/motion-feedback.md) or [analytic RGB feedback](../../docs/OMNI.md#feedback-in-omni-rollouts) + hoisted `PreparedObjectPrior` + optional `bridge_loops` equilibrium refinement + last-step reward/done + Euler/Midpoint/Heun + CFG + rescale + calibrated `t <= 0.5` `FuturePyramid`) |
| [src/engine/reflex/mod.rs](src/engine/reflex/mod.rs) | `OmniReflexRunner`, `ReflexOutput` (zero-dynamics 60+ Hz System-1 perception, stale-prior & surprise reliability gating, optional `OmniTracker` tracking, and fused `OmniActorCritic` evaluation) |
| [src/engine/reflex/gpu_plan.rs](src/engine/reflex/gpu_plan.rs) | Single-plan GPU `ForwardPlans::run_many` + single `download_many` execution (including zero-extra-sync surprise telemetry) for `OmniReflexRunner::step` |
| [src/engine/rollout.rs](src/engine/rollout.rs) | `OmniRolloutEngine`, `OmniRolloutState`, `OmniRolloutStep` (`ForwardPlans::run_many` + planned `anticipated_detections` + packed reward/done readback) |
| [src/engine/temporal_confidence/mod.rs](src/engine/temporal_confidence/mod.rs), [tests.rs](src/engine/temporal_confidence/tests.rs) | Opt-in `wasm32`-clean, strictly causal host-side temporal confidence filter (`TemporalConfidenceFilter`, `TemporalConfidenceConfig`, `ConfidenceFilterStats`, `PredictedTrackHint`) combining stationary-gated Bayesian log-odds, confirmation hysteresis, kinematic association, and area-gated stationary-distractor suppression |
| [src/engine/temporal_detect/mod.rs](src/engine/temporal_detect/mod.rs) | `TemporalDetectEngine`, `TemporalDetectOutput`, `AnticipatedStep`, host finalization (`unmap_detections`, optional `TemporalConfidenceFilter`, `PersistentSlotBank`, `OmniTracker`), reliability gating, and `emit_anticipated` / `emit_reward_done` / persistence toggles |
| [src/engine/temporal_detect/eager.rs](src/engine/temporal_detect/eager.rs) | Eager / CPU cold-start and streaming `detect_next_eager` execution path for `TemporalDetectEngine` |
| [src/engine/temporal_detect/anticipate.rs](src/engine/temporal_detect/anticipate.rs) | Multi-step O(1)-forked anticipation (`anticipate`, `anticipate_unconditioned`, `anticipate_autonomous`, `anticipate_calibrated`, `anticipate_multimodal_with_engine`) and eager prior/memory transition helpers |
| [src/engine/temporal_detect/persistence.rs](src/engine/temporal_detect/persistence.rs) | `TemporalPersistenceConfig`, `PersistentObjectSlot`, and deterministic host-side `PersistentSlotBank` occlusion coasting & re-ID |
| [src/engine/temporal_detect/gpu_plan.rs](src/engine/temporal_detect/gpu_plan.rs) | Split-stage GPU `ForwardPlans::run_many` for `TemporalDetectEngine::detect_next`, including separate RGB and d4 latent inputs for pixel perception, with batched `download_many` readback |
| [src/engine/tiled.rs](src/engine/tiled.rs) | `OmniTileConfig`, `OmniTiledOutput`, `detect_image_tiled`, and `unmap_tile_detections` (SAHI-style tiled high-resolution detection over `FoloOmniModel` & `LatentOmniModel`) |
| [src/engine/tracker.rs](src/engine/tracker.rs) | `OmniTrackConfig`, `OmniTracker`: world-prior-guided multi-object tracker linking `ByteTracker` with `FuturePyramid` anticipated detections across nonlinear turns and occlusions |
| [src/engine/tta.rs](src/engine/tta.rs) | Multi-scale centered-crop & horizontal-flip Test-Time Augmentation (`detect_image_tta`, `OmniTtaConfig`, `OmniTtaOutput`, deterministic class-aware WBF) |
| [src/engine/venue_adapt/mod.rs](src/engine/venue_adapt/mod.rs), [photometric.rs](src/engine/venue_adapt/photometric.rs) | Unsupervised test-time venue adaptation: `VenueColorProfile`, `VenueColorCalibrator` (`3×256` `u8` LUT), `VenueAdaptConfig`, `NormAffineSnapshot`, `VenueAdaptReport`, and `adapt_group_norm_affine` |
| [src/engine/batched/mod.rs](src/engine/batched/mod.rs) | `BatchedOmniRolloutEngine` (split `perception_plans` + dynamics `plans` + `future_head_plans`, O(1) epoch-cached `future_weights_sig`, `select_branches`, `step_batch_latents`, `decode_branch_detections`) |
| [src/engine/batched/step.rs](src/engine/batched/step.rs) | Batched step execution (`step_batch_inner`): Stage-1 `FullEncode` / `FuturePyramidReuse` prior planning and Stage-2 dynamics ODE replay |
| [src/engine/batched/policy.rs](src/engine/batched/policy.rs) | One perception pass for the policy's features and the dynamics step that follows, recorded as a single GPU plan, and the planned pooling of `FuturePyramid` policy features |
| [src/engine/batched/helpers.rs](src/engine/batched/helpers.rs) | Context shape, state validation/broadcast helpers, and `broadcast_root` / `FuturePyramidReuse` `perception_plans` runners |
| [src/engine/batched/state.rs](src/engine/batched/state.rs) | `BatchedPriorMode`, `BatchedOmniState`, `BatchedOmniStep`, and tamper-proof `FuturePyramidTag` / `PrevFutureF3Tag` provenance tags |
| [src/engine/diverse_rollout.rs](src/engine/diverse_rollout.rs) | Variance-reduced diverse multi-future flow sampling: `DiverseNoiseStrategy`, `sample_diverse_noise`, `DiverseFutureConfig`, `DiverseFutureMetrics`, `DiverseFutureResult`, `sample_diverse_futures` |
| [src/engine/multimodal/mod.rs](src/engine/multimodal/mod.rs) | `MultiFutureForecaster`, `MultiFutureConfig`, `MultiFutureForecast`, `FutureNoiseStrategy` (`Independent`/`Antithetic`), `FutureDecodeSource` (`ResolvedFrame`/`FuturePyramid`), and `sample_initial_noise` |
| [src/engine/multimodal/cluster.rs](src/engine/multimodal/cluster.rs) | Zero-`libm`, `wasm32`-clean `trajectory_distance`, deterministic medoid `cluster_trajectories` (`OutcomeMode`), `compute_horizon_consensus` (`HorizonConsensus`), and `compute_latent_spread` |
| [src/planner/mod.rs](src/planner/mod.rs) | `OmniPlannerConfig` (`fast_future_prior`, `fast_future_rl_features`, risk-averse uncertainty & reliability knobs), `OmniPlanReport`, and `OmniPlanner` with zero-shot objective switching, `OmniActorCritic` policy guidance, and warm-start shifting |
| [src/planner/deferred.rs](src/planner/deferred.rs) | `ScoreQueue`: rewards, done logits and candidate boxes of imagined steps stay on the device until one shared download (MPC and imagination RL) |
| [src/planner/mixed.rs](src/planner/mixed.rs) | Unified single-batch mixed Policy + Exploratory rollout evaluator (`evaluate_mixed_omni_trajectories`) with multi-replica LCB aggregation, `B = 1` `RootPolicyCache`, and mode-aware `FuturePyramid` RL feature extractors |
| [src/planner/objectives.rs](src/planner/objectives.rs) | `ObjectAwareBranchScorer` validating and scoring `folo_api::OmniPlanObjective` in `f64`, including `score_branch_with_reliability` (conservative `Avoid` asymmetry) |
| [src/planner/scoring.rs](src/planner/scoring.rs) | Discounted survival-weighted accumulator, `NeuralReward` fast path, `WorldValueHead` / `OmniActorCritic` (`V` & `Q`) terminal bootstrapping, critic-ensemble disagreement LCB, multi-replica flow LCB, and policy validation |
| [src/planner/uncertainty.rs](src/planner/uncertainty.rs) | Shared planner uncertainty helpers: deterministic replica seeding, shifted multi-replica LCB aggregation, and horizon reliability decay |
| [src/planner/tree.rs](src/planner/tree.rs) | `Exhaustive` (each shared action prefix imagined once) and policy-guided `BeamSearch` (in-place `select_branches` + chunked) tree-search planners |
| [src/planner/sampling.rs](src/planner/sampling.rs) | TD-MPC2 policy-guided `Cem` and `Mppi` sampling-based trajectory optimization planners, opt-in randomized Halton QMC continuous action sampling (`qmc_sampling`), and warm-start shifting |
| [src/rl/mod.rs](src/rl/mod.rs) | Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic module exports |
| [src/rl/config/mod.rs](src/rl/config/mod.rs), [src/rl/config/train.rs](src/rl/config/train.rs) | `OmniRlFeatureMode`, `OmniActorCriticConfig` (`sota_for_model` with 65-bin `SymlogTwoHot`), `OmniCriticAgg`, and native `OmniRlTrainConfig` (`sota()`), `OmniRlTrainReport`, `OmniCollectReport` |
| [src/rl/features.rs](src/rl/features.rs) | `OmniRlFeatures` and zero-duplicate-CNN `LegacyPool`, `GeoSpatial` and `ObjectRelations` feature extraction (`ctx`, `state`, `batched_state`, `future`) |
| [src/rl/dist.rs](src/rl/dist.rs) | `OmniPolicyDist` (DreamerV3 unimix categorical & bounded tanh-Gaussian log-prob, Jacobian, entropy, sampling) |
| [src/rl/model/mod.rs](src/rl/model/mod.rs), [src/rl/model/nets.rs](src/rl/model/nets.rs) | `OmniPolicyHead`, `OmniCriticNet`, `OmniCriticEnsemble`, `OmniQCriticNet`, `OmniQCriticEnsemble`, `simnorm`, `expected_q_actor_loss`, `OmniActorCritic`, and sub-ms `select_action` |
| [src/rl/model/motion.rs](src/rl/model/motion.rs) | Native replay fit from action effects on detected centers and the return associated with relative positions |
| [src/rl/model/motion/jumps.rs](src/rl/model/motion/jumps.rs) | Identify a target from sparse rewards and separate the effect of a command from momentum |
| [src/rl/model/motion/progress.rs](src/rl/model/motion/progress.rs) | Identify four directional controls and signed rewards for a change in relative position |
| [src/rl/model/motion/response.rs](src/rl/model/motion/response.rs) | Measure whether movement toward another object reverses an action’s usual effect |
| [src/rl/model/motion/detector.rs](src/rl/model/motion/detector.rs) | `DetectorMotionPolicy` uses centers from a frozen FOLO or FOLO2 detector and the same replay fit |
| [src/rl/steering/mod.rs](src/rl/steering/mod.rs), [search.rs](src/rl/steering/search.rs), [rollout.rs](src/rl/steering/rollout.rs), [turn.rs](src/rl/steering/turn.rs) | Native continuous policy search, seeded simulator comparisons, and a visual steering controller fitted from opposite commands |
| [src/rl/model/offline.rs](src/rl/model/offline.rs) | Distill fully scored action tables into the actor and Q critics, fold fixed input normalization into an independent checkpoint |
| [src/rl/returns.rs](src/rl/returns.rs) | Survival-weighted `compute_imagination_lambda_returns`, `compute_survival_weights`, and DreamerV3 `ReturnNormalizer` |
| [src/rl/io.rs](src/rl/io.rs) | `.folo` (`folo.task = "omni-rl"`, v1 & v2) `wasm32`-clean byte IO and native save/load/inspect |
| [src/rl/episodes.rs](src/rl/episodes.rs), [src/rl/episodes/tests.rs](src/rl/episodes/tests.rs) | Native `OmniRlEpisode` dataset encoding, reset-safe context/history packing, cached feature extraction, and unit tests |
| [src/rl/trainer/ranking.rs](src/rl/trainer/ranking.rs) | Discrete proposals, survival-weighted targets and policy loss for discrete groups and continuous pairs |
| [src/rl/trainer/relations.rs](src/rl/trainer/relations.rs) | Learn action effects and reward associations from cached object relations, then guide the actor at replay roots |
| [src/rl/trainer/relations/controls.rs](src/rl/trainer/relations/controls.rs) | Estimate action effects and check both signs of continuous recommendations against replay |
| [src/rl/trainer/relations/interaction.rs](src/rl/trainer/relations/interaction.rs) | Estimate how relative positions change the effect of a command, discounting drift shared by all commands |
| [src/rl/trainer/relations/actor.rs](src/rl/trainer/relations/actor.rs) | Encode a fully supported replay guide in an ordinary greedy actor without running the optimizer |
| [src/rl/trainer/mod.rs](src/rl/trainer/mod.rs), [src/rl/trainer/imagination.rs](src/rl/trainer/imagination.rs), [src/rl/trainer/updates.rs](src/rl/trainer/updates.rs) | Native `OmniRlTrainer` (imagination rollouts, `FuturePyramid` features, TD(λ) V/Q critics, PPO / Expected-Q, curiosity, PER, MPC distillation, offline grounding, BC, Dyna `collect_env_episodes`) |
| [src/io.rs](src/io.rs) | `.folo` (`folo.task = "omni"`) weights, optional `OmniCalibration` metadata, byte IO, inspect, and F16 export |
| [src/uncertainty/mod.rs](src/uncertainty/mod.rs) | `PredictiveUncertainty`, `CalibratedDetection`, `FusionReliabilityPolicy`, and `OmniCalibration` (`wasm32`-clean) |
| [src/uncertainty/surprise.rs](src/uncertainty/surprise.rs) | Per-level relative surprise, `SurpriseTracker`, blackout vs. prior-mismatch separation, and zero-sync on-device reliability gating |
| [src/uncertainty/ensemble.rs](src/uncertainty/ensemble.rs) | `sample_next_frame_omni_ensemble`, `OmniEnsembleOutput`, latent/`FuturePyramid` dispersion, reward std, and terminal BALD mutual information |
| [src/uncertainty/forecast.rs](src/uncertainty/forecast.rs) | [ForecastBoxFilter](../../docs/OMNI.md#forecast-box-refinement) smooths sizes and adjusts later anticipated detections using one frame of state |
| [src/uncertainty/calibration.rs](src/uncertainty/calibration.rs) | `fit_temperature_binary`, `fit_horizon_decay`, `fit_conformal_threshold`, `dfl_box_uncertainty`, and `calibrate_detections` |
| [src/uncertainty/kalman_fusion.rs](src/uncertainty/kalman_fusion.rs) | Precision-weighted Gaussian Information-Filter temporal box fusion (`GaussianBox`, `KalmanBoxFusionConfig`, Mahalanobis chi-squared teleportation gating, diagonal `W_2^2`, `fuse_temporal_gaussian_boxes`, `fuse_temporal_detections`) |
| [src/objective/config.rs](src/objective/config.rs) | `OmniObjectiveConfig`, `OmniObjectiveConfig::sota()`, `sota_v2()`, `long_horizon_memory()`, and `multimodal()` presets & validation |
| [src/objective/assemble.rs](src/objective/assemble.rs) | Total loss assembly and packed on-device `OmniLossTensors` aggregation (`det_weight_scale` support for adaptive task balance) |
| [src/objective/subcell.rs](src/objective/subcell.rs) | Optional bilinear center targets for tiny objects on the current P3 grid |
| [src/objective/flow_losses.rs](src/objective/flow_losses.rs), [src/objective/flow_losses_tests.rs](src/objective/flow_losses_tests.rs) | 2-octave spectral Laplacian pyramid flow loss, two-point Straight-Flow trajectory rectification, Vision → World `scale_grad` soft prior gradient scaling, and unit tests |
| [src/objective/temporal.rs](src/objective/temporal.rs) | Zero-leakage causal `TemporalOcclusionTraining` (optional differentiable `temporal_prior_grad`), small/minority entity knockout, and causal high-`t` `FuturePyramid` calibration |
| [src/objective/mask.rs](src/objective/mask.rs) | Tight-ROI + rayon `build_object_weight_map`, `combine_frame_boxes`, `build_pseudo_saliency_weight_map`, `build_motion_salience_map`, and `combine_object_and_motion_weight_map` |
| [src/objective/style_aug.rs](src/objective/style_aug.rs) | Training-only `mix_feature_style` (`MixStyle`) channel-statistic jitter on neck features for pixel and VAE latent models |
| [src/objective/corrupt.rs](src/objective/corrupt.rs) | Deterministic on-device `corrupt_target_frames*`, `corrupt_span_with_fixed_rects`, small-entity knockout masks, and multi-frame `c_last` context corruption (`TemporalOcclusionTraining`) |
| [src/objective/det_loss.rs](src/objective/det_loss.rs), [src/objective/det_loss_tests.rs](src/objective/det_loss_tests.rs) | Batched fused GPU (`folo_gpu::detect`, including native GPU STAL) & host detection + IoU quality loss across active heads with zero-alloc-when-zero `dfl_margin` target expansion, per-head dispatch/binding fallback, and unit tests |
| [src/objective/loss_helpers.rs](src/objective/loss_helpers.rs) | Shared perception extraction (split-neck & live BPTT `prev_n3` reuse), weighted flow terms, self-perceptual `P3..P5` loss, V-JEPA Pseudo-Huber + cosine loss, clean-row `target_neck` reuse, shortcut distillation, CFG dropout |
| [src/objective/loss_types.rs](src/objective/loss_types.rs) | `OmniLoss`, `OmniLossValues`, packed on-device `OmniLossTensors`, and `StepPerceptionReuse` |
| [src/objective/mod.rs](src/objective/mod.rs) | `OmniObjective` (`Joint`, `VisionOnly`, `WorldSelfSupervised`) |
| [src/train/config.rs](src/train/config.rs) | `OmniTrainConfig`, `OmniAdaptScope` (`Full` / `DynamicsAndBridgesOnly` / `BridgesAndHeadOnly` / `DynamicsNormAndBridges`), `OmniBestMetric`, `OmniEpochReport` (with `val_map50`), `OmniTrainSummary`, differential-LR optimizer/WSD builders, sustained-occlusion BPTT/memory guards, resume compatibility checks |
| [src/train/diagnose.rs](src/train/diagnose.rs) | Single-pass tiny-object and assignment/pre-NMS diagnostics (`OmniDiagnoseConfig`, `OmniDiagnoseReport`, `diagnose_omni_world_split`, `diagnose_omni_vision_dataset`) over world or static vision datasets |
| [src/train/pseudo_label.rs](src/train/pseudo_label.rs) | Detector pseudo-labeling pipeline (`PseudoLabelConfig`, `PseudoLabelTeacher::{Vision, Omni}`, `PseudoLabelReport`, `filter_temporal_boxes`, `pseudo_label_world_dataset`) generating `<split>_boxes.json` sidecars for `Joint` bootstrapping on unlabeled video |
| [src/train/batch/mod.rs](src/train/batch/mod.rs) | Sequence/box batch unpacking and single/multi-step Self-Forcing (`PrevN3Cache`) |
| [src/train/batch/bptt.rs](src/train/batch/bptt.rs) | Truncated BPTT microbatch unrolling and perception-reusing BPTT Self-Forcing |
| [src/train/batch/occlusion.rs](src/train/batch/occlusion.rs) | Sustained multi-frame entity occlusion span state machine and O(1)-VRAM detached `SpatialMemoryCell` gap-carry helper |
| [src/train/co_train.rs](src/train/co_train.rs) | `AuxVisionState` cycles static image batches at the model's width and height during joint training |
| [src/train/latent.rs](src/train/latent.rs) | `folo_world::train::LatentSequenceLoader` with synchronized `WorldBoxSidecar` labels and rare-class oversampling and `OmniTrainer::{new_latent, new_latent_from_cache, resume_latent, into_best_latent_model}` |
| [src/train/teacher.rs](src/train/teacher.rs) | `VisionTeacherConfig` and strictly frozen `FrozenVisionTeacher` (`FoloV2Model` pseudo-labeling, class remapping, GT preservation, and pseudo-label loss scaling) |
| [src/train/checkpoint/mod.rs](src/train/checkpoint/mod.rs), [src/train/checkpoint/tests.rs](src/train/checkpoint/tests.rs) | Full resumable `folo.task = "omni"` checkpoint save/inspect/resume, `TransferReport` (`coverage()`, `low_coverage_warning`), `transfer_from_world_or_vision` (with `omni -> omni` `dfl_margin` guard on `box.*.{out,iou_out}`), and unit tests |
| [src/train/checkpoint/best.rs](src/train/checkpoint/best.rs) | Two-phase crash-safe `weights/best.folo` materialization, digest verification, and `OmniTrainer::into_best_model` |
| [src/train/vision_transfer/mod.rs](src/train/vision_transfer/mod.rs), [src/train/vision_transfer/head.rs](src/train/vision_transfer/head.rs), [src/train/vision_transfer/stage.rs](src/train/vision_transfer/stage.rs) | Stage-safe pretrained `folo-vision` (`FoloModel`/`FoloV2Model`) BN-folding transfer into `encoder.*`/`neck.*` and v2 `LazyAlignHead` (`o2m`) → `OmniDetectHead` (`detect_head.*`) with stride/`dfl_margin`/class-name guards, direct `Conv2d` bias transfer (leaving `GroupNorm` `{weight, bias}` untouched), `< 25%` coverage warning builder, and rollback-safe transactional commit helpers |
| [src/train/trainer/mod.rs](src/train/trainer/mod.rs) | `OmniTrainer` struct, constructors (`new_world`, `new_vision`, `with_aux_vision_dataset`, `with_vision_teacher`), and accessors |
| [src/train/trainer/balance.rs](src/train/trainer/balance.rs) | `TaskBalanceState`: deterministic, resumable EMA running-scale flow/detection task balancing (`adaptive_task_balance`) |
| [src/train/trainer/loop_exec.rs](src/train/trainer/loop_exec.rs) | Epoch (`train_epoch`), step-budget (`run_steps`), `run`, deferred GPU loss window flushing, and deferred-commit auxiliary co-training loops |
| [src/train/trainer/step.rs](src/train/trainer/step.rs), [src/train/trainer/step_tests.rs](src/train/trainer/step_tests.rs) | Microbatch forward/backward steps (deferred GPU loss readbacks), `RestoreGrad` encoder-freeze guard, AMP/optimizer update, CPU snapshots, loss aggregation helpers, and unit tests |
| [src/train/window.rs](src/train/window.rs) | Unscale, check and clip a window's gradients and read its scalars with one GPU wait, shared by the joint trainer and the RL updates |
| [src/train/trainer/val/mod.rs](src/train/trainer/val/mod.rs) | Zero-clone RAII `EvalModeGuard`, pixel/vision/latent validation (`val_det_loss`, zero-extra-forward `val_map50`), and `OmniBestMetric` fitness resolution |
| [src/train/trainer/val/occlusion_eval.rs](src/train/trainer/val/occlusion_eval.rs) | Deterministic multi-horizon occlusion persistence evaluator (`evaluate_occlusion_persistence`, `OcclusionPersistenceConfig`, `OcclusionHorizonScore`, `OcclusionPersistenceReport`) |
| [src/train/trainer/val/psnr_1step.rs](src/train/trainer/val/psnr_1step.rs) | Fast 1-step batched pixel-space world PSNR validation (`eval_world_val_psnr_1step`) with full configured-horizon action validation |
| [src/train/mod.rs](src/train/mod.rs) | Native-only training module exports |
| [tests/common/mod.rs](tests/common/mod.rs), [asserts.rs](tests/common/asserts.rs), [models.rs](tests/common/models.rs), [engines.rs](tests/common/engines.rs), [train.rs](tests/common/train.rs) | Shared GPU/device helpers, tensor/detection/gradient/serde assertions, model/config/RL/IO fixtures, engine-pair/parity harnesses, and dataset/trainer test helpers |
| [tests/model.rs](tests/model.rs) | Config, scales, rectangular shapes, zero-init invariants, finite-diff `grad_check`, checkpointing, `RolloutEngine`, `LatentOmniModel`, and `.folo` IO tests |
| [tests/picture_buffers.rs](tests/picture_buffers.rs) | Pictures, context frames and detection tiles reuse buffers of the CPU cache, with the right values, so memory does not grow with each picture |
| [tests/gpu.rs](tests/gpu.rs) | GPU vs CPU parity (vision, prior fusion, dynamics, F16) and `ForwardPlans::run_many` replay tests |
| [tests/engine_and_planner/main.rs](tests/engine_and_planner/main.rs) | Integration tests for `OmniRolloutEngine`, `TemporalDetectEngine` (`rollout_and_temporal.rs`), eager `pixel_perception` RGB reuse parity/non-aliasing/grad-mode/GPU F32+F16 checks (`eager_rgb_reuse.rs`), `BatchedOmniRolloutEngine` (`batched.rs`), `ObjectAwareBranchScorer` & `OmniPlanner` (`planner.rs`), planner returns against step-by-step rollouts (`mpc_reference.rs`), fast inference & CFG (`fast_inference_mpc.rs`), fused WGSL (`adagn_act` + `qk_rmsnorm_rope2d`) & frontier (`bridge_step_mod` + `diff_attn`) checks (`fused_and_frontier.rs`), ODE hoist & sampler calibration (`sampler_and_hoist.rs`), algebraic neck parity (`neck_algebra_parity.rs`), stride-4 `p2_head` parity/sentinels, `p2_head + dfl_margin` decode parity, coexistence, temporal/reflex GPU plans, `bridge_loops`, and `venue_adapt` (`p2_head.rs`), GPU speed/plan-replay checks (`speed_and_temporal_plans.rs`), and two-lane opposite-noise / looped equilibrium bridge / Kalman box fusion / QMC planner checks (`twolane_looped_kalman.rs`) |
| [tests/rl/main.rs](tests/rl/main.rs) | Integration tests for `folo_omni::rl`: returns/normalizer, `.folo` v1/v2 IO, finite-diff `grad_check`, `GeoSpatial` & `Q`-critic parity (`model_and_grad.rs`), offline action-table distillation (`offline.rs`), SOTA PPO/Expected-Q/curiosity/PER/MPC-distillation & Dyna convergence (`sota_trainer_and_convergence.rs`), Policy-Guided GPU MPC (`imagination_and_mpc.rs`), single-pass RL collection & pruned feature-extraction bit-exact parity (`collect_and_features_parity.rs`), and regressions (`regressions.rs`, `planner_and_cache_regressions.rs`) |
| [tests/train/main.rs](tests/train/main.rs) | Multi-task objective gradient checks, Laplacian/Straight-Flow/JEPA/corruption losses (`objective_and_losses.rs`), causal high-`t` calibration & self-perceptual isolation (`causal_and_perceptual.rs`), sustained-occlusion BPTT, gap-carry, `temporal_prior_grad`, and multi-horizon persistence eval (`occlusion_persistence.rs`), joint/vision/self-supervised training, BPTT, bit-exact resume & GPU F16 AMP (`trainer_core.rs`), freeze-encoder, co-training & rectangular vision (`co_train_and_rect.rs`), `into_best_model` & validation edges (`best_and_val.rs`), latent trainer & `vision_transfer` (`latent_and_transfer.rs`), stride-4 `p2_head` omni/v2 transfer (including `dfl_margin` box-head guard), gradients, Joint/VisionOnly training & resume (`p2_head.rs`), opt-in `dfl_margin` / STAL / VFL / QFL / MAL & transfer guards (`sub_stride.rs`), world/vision tiny-object & assignment diagnostics (`diagnose.rs`), and fast pipeline parity & `rare_class_oversample` (`fast_parity_and_rare.rs`) |
| [tests/trainer_and_rl_perf/main.rs](tests/trainer_and_rl_perf/main.rs) | Native GPU `F16` `index_select_backward` / `gather_backward` parity & finite-diff checks, `OmniTrainer` `u8` GPU upload / `add_owned` / shortcut+Straight-Flow dedup / isolated private-`GpuContext` `vram_stats()` stability, and `OmniRlTrainer` + `OmniPlanner` batched deferred readback parity (`rl_planner_deferred.rs`, covering partial chunks, `action_repeat = 2`, `value_weight = 0.0`, and `F16` odd-length `B = 1, H = 3` tensors) |
| [tests/realworld/main.rs](tests/realworld/main.rs) | Real-world Omni tests in one binary. Run a single topic with `cargo test -p folo-omni --test realworld teacher_distill::`. |
| [tests/realworld/causal_autonomous.rs](tests/realworld/causal_autonomous.rs) | Causal `ActionPriorHead` finite-diff `grad_check` & zero-leakage, suffix-only dropout, CFG null bypass parity, `.folo` round-trip, `TemporalDetectEngine::anticipate_autonomous` isolation, and deterministic convergence |
| [tests/realworld/detect_tta.rs](tests/realworld/detect_tta.rs) | Multi-scale & horizontal-flip TTA (`detect_image_tta`), flip/crop unmapping, `flip_class_map`, cross-view WBF & `min_view_votes`, `FoloOmniModel` & `LatentOmniModel` integration tests |
| [tests/realworld/diverse_futures.rs](tests/realworld/diverse_futures.rs) | Integration tests for `sample_diverse_noise` invariants, Monte-Carlo variance reduction proofs, and end-to-end `sample_diverse_futures` across pixel/latent models and CPU/GPU |
| [tests/realworld/generalization_invariance.rs](tests/realworld/generalization_invariance.rs) | Appearance-normalized `ObjectPriorInjector` `.folo` spec-1 round-trip and training-only `MixStyle` pixel/latent `OmniObjective` wiring tests |
| [tests/realworld/multi_future.rs](tests/realworld/multi_future.rs) | Integration tests for `MultiFutureForecaster` config validation, antithetic `(z0, -z0)` symmetry & GPU `ForwardPlans` replay, synthetic bimodal 50/50 mode clustering & consensus, `TemporalDetectEngine::anticipate_multimodal_with_engine` state immutability, `OmniObjectiveConfig::multimodal()`, and `self_forcing_ode_steps` |
| [tests/realworld/nonsquare_aspect.rs](tests/realworld/nonsquare_aspect.rs) | End-to-end non-square landscape (`[96, 64]`, `[128, 64]`, `[256, 128]`) & portrait (`[64, 96]`, `[128, 256]`) tests for `FoloOmniModel`, `LatentOmniModel`, X-vs-Y anchor/box decoding, rollout/batched/temporal/reflex engines, corner-box objective/trainer, `.folo` round-trips, and GPU `ForwardPlans` replay |
| [tests/realworld/omni_tracker.rs](tests/realworld/omni_tracker.rs) | World-prior-guided `OmniTracker` nonlinear bounce-behind-occluder re-ID proof, empty-prior bit-identical `ByteTracker` parity, and `TemporalDetectEngine`/`OmniReflexRunner` stable track-ID wiring |
| [tests/realworld/resolution_scaling.rs](tests/realworld/resolution_scaling.rs) | SPD stem + windowed 2-D RoPE attention (`grad_check`, non-square, `.folo` round-trip), decoupled `pixel_perception` `d4` latent dynamics, and `1920×1080` / `1280×720` letterbox/unletterbox streaming tests |
| [tests/realworld/risk_averse_planner.rs](tests/realworld/risk_averse_planner.rs) | Deterministic tests for risk-averse `OmniPlanner`: 2-critic ensemble disagreement LCB & reliability gating, conservative `Avoid` vs attenuated `Approach`/`AlignAxis`/`KeepVisible` safety asymmetry, multi-replica flow uncertainty LCB, and legacy serde defaults |
| [tests/realworld/sample_efficiency.rs](tests/realworld/sample_efficiency.rs) | End-to-end passive import + detector pseudo-labeling (`FoloV2Model` & `FoloOmniModel` teachers, temporal IoU filter, `Joint` smoke), stage-safe `vision_transfer` + `LazyAlignHead` + BN-bias preservation, and `OmniAdaptScope` bitwise freeze & resume tests |
| [tests/realworld/scene_cut_guard.rs](tests/realworld/scene_cut_guard.rs) | Integration tests for `StreamCutGuard`, `SceneCutGuardConfig`, and opt-in streaming auto-reset across `TemporalDetectEngine` and `OmniReflexRunner` (pixel, latent, CPU, GPU plans, cooldown, resolution changes, transactional error safety) |
| [tests/realworld/teacher_distill/mod.rs](tests/realworld/teacher_distill/mod.rs), [resume_and_mixed.rs](tests/realworld/teacher_distill/resume_and_mixed.rs) | Integration tests for `VisionTeacherConfig`, `FrozenVisionTeacher` (`pseudo_label_batch` normalization, remapping, filtering, isolation, determinism), zero-manual-label `OmniTrainer` training + BPTT, `override_ground_truth` GT preservation, teacher checkpoint fingerprint resume, mixed-batch per-row weighting, Self-Forcing, and GPU F16 AMP |
| [tests/realworld/temporal_memory.rs](tests/realworld/temporal_memory.rs) | `MemoryWriteGate` zero-init & finite-diff `grad_check`, multi-timescale `.folo` backward-compat round-trips, fused neck feedback parity, and 300-frame full-occlusion `PersistentObjectSlot` survival & re-ID |
| [tests/realworld/tiled_detect.rs](tests/realworld/tiled_detect.rs) | SAHI tiled high-resolution detection tests: landscape/portrait tile coverage & unmapping, small-image fast path, batched vs unbatched parity, `FoloOmniModel` & `LatentOmniModel` e2e, IoS/IoU merging, validation, determinism, and GPU parity |
| [tests/realworld/uncertainty.rs](tests/realworld/uncertainty.rs) | Default bit-identical parity, blackout vs. prior-mismatch separation, stale-prior abstention in `OmniReflexRunner`, flow ensemble dispersion & BALD MI, temperature/conformal/DFL/horizon calibration, and `.folo` calibration round-trips |
| [tests/realworld/venue_adapt.rs](tests/realworld/venue_adapt.rs) | Unsupervised test-time venue adaptation tests (`VenueColorProfile`, `VenueColorCalibrator`, `VenueAdaptConfig`, `NormAffineSnapshot`, `adapt_group_norm_affine` on pixel, latent, and GPU models) |
| [benches/common/mod.rs](benches/common/mod.rs) | Shared benchmark CLI parsing, device/model setup, warmup/timing, and reporting helpers |
| [benches/omni_speed.rs](benches/omni_speed.rs) | GPU/CPU inference microbenchmarks (`detect_image`, `OmniRolloutEngine`, `TemporalDetectEngine`, `BatchedOmniRolloutEngine`, `OmniPlanner`) vs standalone `folo-vision` & `folo-world` baselines |
| [benches/imagination.rs](benches/imagination.rs) | Object-aware and policy-guided MPC decisions and imagination RL iterations with waits, dispatches and result fingerprints, for alternating two builds |
| [benches/omni_res_scaling.rs](benches/omni_res_scaling.rs) | Resolution-scaling benchmark comparing pixel vs latent (`d4`/`d8`) `TemporalDetectEngine::detect_next` and `OmniRolloutEngine::step` across `64x64`, `256x256`, `512x256`, `512x288`, and `640x384` |
| [benches/temporal_stream.rs](benches/temporal_stream.rs) | Paired eager and planned GPU detection on Arena sequences with full-resolution RGB perception, d4 dynamics and recurrent memory |
| [benches/future_pyramid.rs](benches/future_pyramid.rs) | Paired CPU latency and feature error for the d4 pixel-perception `FuturePyramidAdapter` against explicit nearest-neighbor expansion |
| [benches/forecast_boxes.rs](benches/forecast_boxes.rs) | Replay post-NMS forecasts, time the readout and optionally export refined JSON Lines for scoring |
| [benches/color_feedback.rs](benches/color_feedback.rs) | Free-running camera forecasts on RGB24 windows, including opposite noise and moving-pixel errors |
| [benches/detector_control.rs](benches/detector_control.rs) | Greedy `DetectorMotionPolicy` control from a frozen detector and random replay without adapting a world model |
| [benches/forecast.rs](benches/forecast.rs) | [Full CPU forecast timings and output comparisons](../../docs/OMNI.md#cpu-inference-in-the-flow-loop) for a trained pixel-space checkpoint |
| [benches/omni_rl.rs](benches/omni_rl.rs) | Matched actor training, direct replay fits and real-environment returns from saved policies |
| [benches/omni_train_speed.rs](benches/omni_train_speed.rs) | GPU/CPU training throughput & validation microbenchmarks (`Joint` F32 & AMP, `64×64` & `128×128`, `bptt=1/2`, Self-Forcing, perceptual, `grad_accum`, in-loop validation) |
| [benches/sample_efficiency.rs](benches/sample_efficiency.rs) | Deterministic 5/20/50-episode learning-curve benchmark (`Full` vs `DynamicsNormAndBridges` + augmentation) with `--fast-smoke` mode |
| [benches/twolane_bench.rs](benches/twolane_bench.rs) | GPU A/B benchmark for two-lane batched vs sequential opposite-noise rollouts, `bridge_loops` equilibrium timings, Kalman temporal box fusion occlusion recovery, QMC vs MC continuous `OmniPlanner`, and paired A/B fused WGSL (`adagn_act` + `qk_rmsnorm_rope2d`) end-to-end rollout latency (`FOLO_BENCH_FUSED_ONLY=1`) |
