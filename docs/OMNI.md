# FOLO-Omni: Unified Vision + World Models (`folo-omni`)

**FOLO-Omni** (`crates/folo-omni/`) unifies real-time object detection and action-conditioned Rectified Flow world
modeling inside a single, pure-**GroupNorm** Rust and WGSL engine (`FoloOmniModel` & `LatentOmniModel`, using SiLU in
perception and GELU in the AdaGN dynamics residual blocks).
Instead of running a separate vision detector and world simulator with duplicate backbones and pixel-level handoffs,
FOLO-Omni shares one perception pyramid across both tasks and couples them through two learned, zero-initialised
bridges:

- **Vision → World (`ObjectPriorInjector`):** injects multi-scale object features, class saliency maps, temporal
  feature motion, and global scene descriptors into the world dynamics bottleneck and AdaGN conditioning — raising
  rollout fidelity and object persistence while preserving exact step-0 Rectified Flow identities.
- **World → Vision (`FuturePyramidAdapter` + `PredictiveFusionGate`):** projects imagined future physics from the
  dynamics bottleneck straight into a 3-scale `FuturePyramid` (`{f3, f4, f5}`) that drives both **zero-pixel-re-encode
  anticipatory box decoding** (measured across `h = 1..16` steps ahead) and **streaming temporal occlusion/stress
  recovery**, while feeding an **Object-Aware GPU MPC Planner** (`OmniPlanner`) that scores imagined detections directly
  from `FuturePyramid` without decoding future pixels for the box head.

All inference, rollout, temporal detection, batched counterfactual evaluation, Object-Aware MPC planning, and byte-level
`.folo` container loading compile cleanly to `wasm32-unknown-unknown`. In the browser
([WASM.md](WASM.md#foloomni-unified-vision--world-models)), single-frame detection, autoregressive rollout, and
streaming `detectNext` run on **WebGPU** (async readback) or **WASM SIMD128 CPU**, while `planAndStep` (and native
synchronous batched detection decoding / `TemporalDetectEngine::anticipate`) currently require `{ backend: "cpu" }` on
`wasm32` (both CPU and native GPU support the full planner and batched stack).

## Architecture (`FoloOmniModel` & `LatentOmniModel`)

```mermaid
flowchart LR
    Frame["Input Frame / Context ([-1, 1] RGB or WorldVae Latent)"] --> Enc["OmniPerceptionEncoder (s0..p5 + SPPF + 2D-RoPE)"]
    Enc --> Neck["OmniNeck (PAN-FPN + SPD-P2 -> P3)"]
    Neck --> Gate["PredictiveFusionGate (Zero-init Gated Residual)"]
    Gate --> Head["OmniDetectHead (HeadOutputV2, iou_head, PeakSuppress O2O)"]

    Neck --> Ctx["OmniPerceptionContext (n3..n5, s3..s5, delta_n3, scene_vec)"]
    Neck -->|"Raw-Neck Saliency (cls_maps)"| Ctx
    Ctx --> Prior["ObjectPriorInjector (Vision -> World, Zero-init)"]

    Noisy["x_t, Context Ring, Action, t, tau"] --> Dyn["OmniDynamicsCore (4-level AdaGN + 2D-RoPE UNet + SpatialMemoryCell)"]
    Prior --> Dyn
    Dyn --> Vel["x1-Residual Velocity + Next Frame"]
    Dyn --> Rew["OmniRewardDoneHead (Object-Grounded Symlog Reward & Done)"]
    Dyn --> FPA["FuturePyramidAdapter (d3 + cond -> FuturePyramid f3, f4, f5)"]

    FPA -->|"Anticipatory Future Boxes (Zero Pixel Re-encode)"| Head
    FPA -->|"Causal t=0, z0=0 Physics Prior"| Gate

    Vel --> Rollout["OmniRolloutEngine (ForwardPlans + prev_n3 Cache)"]
    Gate --> Temporal["TemporalDetectEngine (Streaming Fusion + O(1) Fork Anticipate)"]
    Dyn --> Batched["BatchedOmniRolloutEngine (B-Branch Parallel GPU Rollouts)"]
    Batched --> Planner["OmniPlanner (Exhaustive / Beam / CEM / MPPI)"]
    FPA --> Planner
    Rew --> Planner
```

### Key building blocks

- **Pure GroupNorm + SiLU perception (`OmniPerceptionEncoder` + `OmniNeck`):** eliminates BatchNorm train/eval drift
  at `B = 1` streaming and autoregressive rollout batch sizes. `OmniPerceptionEncoder` extracts a 6-level pyramid
  `s0..p5` (strides `1, 2, 4, 8, 16, 32`) with lightweight `OmniSppf` and 2-D RoPE QK-RMSNorm global self-attention
  (`p5_attn`) at `p5`, plus a pooled `scene_vec = cat[GAP(p5), GMP(p5)]`. `OmniNeck` fuses `(s2, p3, p4, p5)` via a
  PAN-FPN neck with lossless `space_to_depth_2x2` (`SPD-P2 -> P3`) injection for small-object fidelity.
- **Anchor-free decoupled head (`OmniDetectHead`):** operates over `{n3, n4, n5}` and emits exact
  `folo_vision::model::v2::HeadOutputV2` compatible with FOLO's decoding, NMS, IoU score fusion, and detection losses
  ([VISION.md](VISION.md)). Includes an optional geometric localization-quality branch (`iou_head`, default `true`), an
  optional NMS-free one-to-one classification branch (`o2o_head` with `PeakSuppress`, default `false`), a localized
  geometric DFL box bias prior (`bias[bin] = -bin`) in `reset_priors()` so initial predicted boxes match each stride's
  native scale (preventing small-object collapse on 4 px sprites), and zero-redundant `forward_with_cls_maps` /
  `forward_cls_maps_only` entry points.
- **Vision → World bridge (`OmniPerceptionContext` + `ObjectPriorInjector`):** `OmniPerceptionContext` bundles
  `{n3, n4, n5}`, class saliency maps `{s3, s4, s5} = sigmoid(cls_logits)`, temporal P3 feature motion
  `delta_n3 = n3_last - n3_prev` (zeros when `context_len == 1`), and `scene_vec` — extracted **once** per environment
  step outside the ODE substep loop. `ObjectPriorInjector` feeds `cat[n3, s3, delta_n3]` into the `H/8` dynamics
  bottleneck (`spatial_proj`) and `cat[GAP(n4), GAP(s4), GAP(n5), GAP(s5), scene_vec]` into the AdaGN conditioning
  vector (`cond_fc2`). Both output projections are **zero-initialised** so initial trajectories preserve
  `x1_hat == (1 - tau) * c_last` identically.
- **4-level Rectified Flow dynamics (`OmniDynamicsCore` + `SpatialMemoryCell` + `OmniRewardDoneHead`):** reuses
  `folo-world`'s `CondEmbed`, `AdaGnResBlock`, `BottleneckAttnBlock` (2-D RoPE + QK-RMSNorm), and opt-in ConvGRU
  `SpatialMemoryCell` (`memory_channels > 0`) on the `H/8` bottleneck grid ([WORLD.md](WORLD.md)). When
  `predict_reward_done = true`, `OmniRewardDoneHead` concatenates multi-scale `mid.res1` (`GAP + GMP`), full-resolution
  decoder `out_feat` (`GAP + GMP`), `cond`, and (when `object_prior = true`) object-grounded
  `[GAP(s3), GMP(s3), GAP(|delta_n3|)]` features to predict contiguous `reward_symlog [B, 1]` and `done_logits [B, 2]`.
- **World → Vision bridge (`FuturePyramidAdapter` + `PredictiveFusionGate`):** `FuturePyramidAdapter` modulates the
  dynamics bottleneck `d3` with `cond` via `GroupNorm -> FiLM -> SiLU` and projects it into a 3-scale
  `FuturePyramid { f3, f4, f5 }` matching `{n3, n4, n5}` shapes exactly. `FuturePyramid` feeds:
  1. `decode_future_head()` directly into `OmniDetectHead` for anticipatory detections at `t + 1..H` with zero pixel
     decoding or encoder re-execution, and
  2. `PredictiveFusionGate`, which blends the causal prior into current neck features via
     `gate = sigmoid(Conv1x1(cat[n_l, f_l, |n_l - f_l|]))` and `fused = n_l + gamma_l * gate * (f_l - n_l)`. Each
     per-channel `gamma_l` is zero-initialised (so step-0 `fused == n_l` bit-identically), placed in the no-decay
     parameter group, and projected onto `[0, 1]` during training to enforce stable convex blending.
- **Drop-in `WorldModel` compatibility & activation checkpointing:** `FoloOmniModel` implements both `folo_nn::Module`
  and `folo_world::WorldModel`, working directly with `folo-world` evaluators and rollout infrastructure. Setting
  `OmniModelConfig::grad_checkpoint = true` wraps encoder and dynamics residual/attention blocks in
  `folo_nn::checkpoint_module` during training.

### Pixel-space (`FoloOmniModel`) vs latent-space (`LatentOmniModel`)

| property | pixel-space `FoloOmniModel` | latent-space `LatentOmniModel` (`WorldVae`) |
|---|---|---|
| `latent_space` | `false` (default) | `true` (`OmniModelConfig::with_latent(c_z, ds)`) |
| `SpatialCodec` | `PixelIdentityCodec` (`[-1, 1]` RGB) | owned `folo_world::WorldVae` (e.g. `d4` or `d8`) |
| operating channels `C_z` | `3` | `WorldVae::config().latent_channels` (e.g. `4` or `8`) |
| resolution constraints | `W, H >= 32`, divisible by `32` | `W, H` divisible by `ds`; `W/ds, H/ds >= 32` and divisible by `32` (e.g. `256×256` with `d8` → `32×32` latent) |
| detection strides (pixels) | `[8, 16, 32]` | `[8 * ds, 16 * ds, 32 * ds]` |
| single-frame `detect_image` | `FoloOmniModel::detect_image` (cached via `vision_plans`) | `LatentOmniModel::detect_image` (encodes via `WorldVae` then runs `forward_vision`) |

Both `FoloOmniModel` and `LatentOmniModel` implement the `OmniModel` trait, so `OmniRolloutEngine`,
`TemporalDetectEngine`, `BatchedOmniRolloutEngine`, and `OmniPlanner` work uniformly over both pixel and VAE latent
checkpoints.

## Model scales

Architecture hyperparameters from `crates/folo-omni/src/config.rs` and verified parameter counts measured at `64×64`,
`context_len = 4`, `Discrete { num_actions: 9 }`, `num_classes = 4`, `predict_reward_done = true` (vs `folo-world-n`:
**5.94 M**, `folo2-n`: **2.56 M**):

| scale | `folo.arch` | encoder `[s0..p5]` | neck `[n3..n5]` | `c_box` / `c_cls` | dynamics `[H..H/8]` | blocks / lvl | attn layers / heads | `time` / `cond` | GN groups | params |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `TinyTest` | `folo-omni-tiny` | `[16, 24, 32, 48, 64, 64]` | `[48, 64, 64]` | `16` / `24` | `[16, 32, 48, 64]` | 1 | 1 / 2 | `32` / `64` | 4 | **1.65 M** |
| `Nano` | `folo-omni-n` | `[32, 48, 64, 96, 128, 192]` | `[96, 128, 192]` | `32` / `64` | `[64, 96, 128, 192]` | 1 | 1 / 4 | `64` / `128` | 8 | **10.96 M** |
| `Small` | `folo-omni-s` | `[48, 64, 96, 128, 192, 256]` | `[128, 192, 256]` | `32` / `64` | `[64, 128, 192, 256]` | 2 | 1 / 4 | `128` / `256` | 8 | **28.31 M** |
| `Medium` | `folo-omni-m` | `[64, 96, 128, 192, 256, 384]` | `[192, 256, 384]` | `48` / `96` | `[96, 192, 256, 384]` | 2 | 2 / 6 | `128` / `384` | 8 | **60.21 M** |

## Unified `.folo` format (`folo.task = "omni"`)

FOLO-Omni stores weights and full resumable checkpoints in the safetensors-compatible `.folo` v1 container documented in
[FORMAT.md](FORMAT.md#unified-vision-world-metadata-folotask--omni):

- **`folo.task = "omni"`** (`TaskKind::Other("omni")`, `folo_omni::omni_task_kind()`): cleanly distinguished from
  detection (`TaskKind::Detect`) and standalone world (`TaskKind::World`) files.
- **`folo.arch`:** `"folo-omni-tiny"`, `"folo-omni-n"`, `"folo-omni-s"`, or `"folo-omni-m"`.
- **`folo.config` (`OmniWeightsMeta`):** JSON object containing `"family": "folo-omni"`, `"spec": 1`
  (`OMNI_FORMAT_SPEC`), `model` (`OmniModelConfig` including `class_names`, `context_len`, `action`, `memory_channels`,
  `iou_head`, `o2o_head`, `object_prior`, `predictive_fusion`, and latent settings), `default_solver`,
  `default_denoise_steps` (default `4`), and optional `action_space`.
- **Sentinel validation & EMA preference:** `load_omni_weights` / `load_omni_weights_from_bytes` verify 6 sentinel
  tensor shapes (`encoder.stem_conv.conv.weight`, `encoder.p5_rope.cos_h`, `detect_head.cls.p3.out.weight`,
  `detect_head.box.p3.out.weight`, `dynamics.in_conv.weight`, `dynamics.out_conv.weight`) before instantiating weights
  and automatically load `ema.*` tensors for inference when present.
- **Unfused F16 export & browser bytes:** `export_omni_f16` writes unfused `F16` weights (`fuse = false`, leaving
  `folo.fused` unset since `FoloOmniModel` has zero BatchNorm layers). `write_omni_weights_to_bytes` and
  `load_omni_weights_from_bytes` are 100% `wasm32`-clean; native checkpoints (`weights/last.folo`) additionally record
  `folo.omni.best_from_val` (`"true"` / `"false"`) alongside standard `folo.train`, `folo.optim`, `folo.sched`,
  optional `folo.ema` (when `use_ema = true`), `folo.rng`, `folo.epoch`, `folo.best`, and optional `folo.amp`.

## Bidirectional training objective & `OmniTrainer`

### Multi-task objective (`OmniObjective`)

`OmniObjective` (`crates/folo-omni/src/objective/`) computes all reductions in strict `F32` with autocast disabled and
zero duplicate encoder/neck passes:

1. **Object- + Motion-Aware Rectified Flow & optional Self-Perceptual feature loss:** samples shifted logit-normal flow time
   (`logit_mean = -0.55`, `logit_std = 1.0`, `t_zero_prob = 0.20`), context noise (`context_noise_prob = 0.15`,
   `max_context_noise = 0.10`), and zero-sync CFG action dropout (`cfg_drop_prob = 0.10`). Combines `x1`-space flow MSE,
   zero-anchored Charbonnier L1 (`0.10`), and spatial-gradient edge MSE (`0.20`) weighted by a per-batch mean-normalized
   importance map `W(y, x)` (`mean_all(W) == 1.0`) built from combined `t` and `t + 1` ground-truth boxes
   (`obj_flow_weight = 2.0`, `obj_mask_feather_px = 2.0`) — or detached P3 class saliency in `WorldSelfSupervised` —
   optionally combined additively with detached per-pixel motion salience `|x1 - c_last|` (`motion_flow_weight`, `0.0`
   by default; `2.0` in `OmniObjectiveConfig::sota()`) to boost small moving sprites and road users in both `Joint` and
   `WorldSelfSupervised` modes. For pixel-space models, setting `perceptual_loss_weight > 0.0` (default `0.0`, `0.05` in
   `sota()`; requires `use_ema = true` in `OmniTrainer`) additionally matches multi-scale `P3 + P4 + P5` features of
   reconstructed `x1_pred = x_t + (1 - t) * v_pred` against detached clean `x1` through a frozen independent EMA
   `teacher.encoder` (Charbonnier L1 + epsilon-normalized cosine direction distance `0.5 * ||p_hat - q_hat||^2` weighted
   by `0.25 + 0.75 * t` in strict `F32`), sharpening world rollouts while flowing gradients only through `x1_pred`
   (never differentiating `model.encoder` or `teacher.encoder` as the perceptual feature extractor).
2. **Single-pass shared perception detection (`det_loss_weight = 0.12`, `iou_loss_weight = 0.25`):** extracts
   `OmniPerceptionContext` and `HeadOutputV2` in one encoder+neck pass and applies FOLO's detection losses configured by
   default with `eps_free` TAL (`tal.eps_free = true`, `tal.nwd_weight = 0.5`), **`R-PIoU`** box regression
   (`BoxLossKind::Rpiou`), **`OT-DFL`** (`dfl_ot_weight`), scale-adaptive **`NWD`** (`0.5`) for tiny objects, plus
   optional `iou_quality_loss` and dual `o2m`/`o2o` loss.
3. **Calibrated V-JEPA `future_feat` (`0.05`) & anticipatory `future_det` (`0.03`):** aligns `FuturePyramid` with
   detached clean next-frame neck features (from `model.encoder + neck` by default, or from the frozen EMA
   `teacher.encoder + neck` when `jepa_use_ema_target = true` — reusing `teacher.encoder(&x1)` directly when
   `perceptual_loss_weight > 0` is also active) via Pseudo-Huber magnitude loss plus optional epsilon-normalized channel
   cosine direction distance `0.5 * ||p_hat - q_hat||^2` (`jepa_cosine_weight`, `0.0` by default; `0.5` in `sota()`),
   per-sample weighted by `(1 - t).max(0.5)`. Supervises `decode_future_head(future_pyramid)` against `t + 1`
   ground-truth boxes across the full `t in [0, 0.95]` range (batch-mean detection loss scaled by
   `mean((1 - t).max(0.5))`): low-`t` (`t <= 0.5`) rows reuse the main dynamics pass, while high-`t` (`t > 0.5`) rows
   run a strictly causal, decoder-skipping bottleneck pass on self-generated
   `x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()` (reusing `TemporalOcclusionTraining`'s `t = 0, z0 = 0`
   prediction with zero `x1` leakage).
4. **Zero-leakage causal multi-frame `TemporalOcclusionTraining` (`temporal_corrupt_prob = 0.50`,
   `context_corrupt_prob = 0.0` / `0.25` in `sota()`, `temporal_det_weight = 0.05`):** computes a strictly causal
   detached **`t = 0, z0 = 0`** `FuturePyramid` (never using `x_t` with `t > 0`, guaranteeing zero `x1` leakage and
   sharing the deterministic known-action prior policy used by `TemporalDetectEngine`; unknown-action calls use the
   active `SampleConfig`), optionally also corrupting the immediately preceding context frame `c_last` on target-corrupted
   samples (`context_corrupt_prob`) so `PredictiveFusionGate` learns sustained 2-frame blackout and persistent low-light
   recovery, applies entity-targeted occlusions (`-1.0` black or `0.0` gray fills in pixel space; `0.0` in VAE latent
   space), Gaussian noise, or low-light dimming (`corrupt_target_frames_with_boxes_in_space`), and supervises
   `forward_vision_with_prior` through `PredictiveFusionGate`.
5. **Optional Shortcut distillation & auxiliary reward/done:** supports two-half-step detached Rectified Flow shortcut
   self-consistency distillation (`shortcut_consistency_weight`, `shortcut_dt = 0.25`, `shortcut_batch_fraction = 0.25`)
   and low-`t`-weighted (`(1 - t)`) symlog reward MSE (`0.12`) plus 2-class terminal done cross-entropy (`0.05`).

### Training modes & `OmniTrainer`

`OmniTrainer` (`crates/folo-omni/src/train/`) supports three modes (`folo_api::OmniTrainMode`):

| mode | dataset type | active losses |
|---|---|---|
| `Joint` (default) | Box-annotated `.fep` world dataset (`WorldSynthConfig { include_boxes: true }`) | Object-Aware Flow + optional perceptual + current detection + calibrated JEPA `future_feat` + `future_det` + `TemporalOcclusionTraining` + reward/done + optional shortcut |
| `VisionOnly` | Any standard YOLO / COCO / synthetic `folo_data::Dataset` | Shared encoder/neck/head detection (`R-PIoU` + `OT-DFL` + `NWD` + optional `iou_head`/`o2o_head`) |
| `WorldSelfSupervised` | Unlabeled `.fep` world dataset (no bounding boxes) | Pseudo-saliency-weighted Object-Aware Flow + optional perceptual + `ObjectPriorInjector` + self-supervised calibrated JEPA `future_feat` + reward/done + optional shortcut |

Training recipe highlights:
- **Optimizer, warm-start protection & schedule:** `AdamW` (default `lr0 = 3e-4`, `weight_decay = 1e-2`,
  `grad_clip = 5.0`) or `MuSgd`, with `predictive_gate.*.gamma` excluded from weight decay and Muon orthogonalization
  and projected into `[0, 1]` after each step; differential LR multipliers (`head_lr_scale` for `detect_head.*`,
  `encoder_lr_scale` for `encoder.*` / `neck.*`, `dynamics_lr_scale` for `dynamics.*` / `future_adapter.*` /
  `object_prior.*`); `freeze_encoder_epochs` to freeze `encoder.*` + `neck.*` bitwise unchanged during early warmup
  while preserving resume parameter layout; Warmup-Stable-Decay (`DecayKind::Wsd`, cosine tail over the final 20%); and
  `PC-PEMA` shadow weights (`use_ema = true`).
- **Multi-dataset co-training & latent-space training:**
  - `OmniTrainer::with_aux_vision_dataset(ds, augment)` interleaves full YOLO-augmented static-image vision batches
    every `aux_vision_every` world optimizer steps (scaled by `aux_vision_weight`) in `Joint` or `WorldSelfSupervised`
    mode, strengthening shared `encoder + neck + detect_head` generalization on rare classes.
  - `OmniTrainer::new_latent` / `new_latent_from_cache` / `resume_latent` / `into_best_latent_model` train
    `LatentOmniModel` (`latent_space = true` paired with a frozen `WorldVae`) in both `Joint` (with synchronized
    `WorldBoxSidecar` boxes and `flip_lr` mirroring) and `WorldSelfSupervised` modes over `folo_world::LatentEpisodeCache`.
- **Stability & long-horizon rollouts:** optional `F16` AMP + `GradScaler`, truncated BPTT (`bptt_steps > 1`) through
  `SpatialMemoryCell`, single-step and BPTT Self-Forcing (`self_forcing_prob = 0.2`, `self_forcing_steps`,
  `self_forcing_ramp_epochs`), Diffusion Forcing per-context-frame noise (`context_noise_std`), `terminal_oversample`
  (default `4`), `rare_class_oversample` (`1..=16`, default `1` = disabled; CLI `--rare-class-oversample`; applies only
  to `Split::Train` splits in `Joint` mode and deterministically repeats training windows containing minority-class
  boxes up to `rare_class_oversample`× based on supervised-frame class counts with zero validation leakage), and
  `cache_ram` (`WorldRamCache`).
- **Validation, `val_map50`, composite checkpoint selection & resuming:** `Joint` and `VisionOnly` validation compute
  both `val_det_loss` and `val_map50` (via `folo_vision::Evaluator` over the exact same forward pass — zero extra
  forwards) alongside autoregressive pixel-space `val_psnr_1step` (through `WorldVae` in latent mode).
  `OmniTrainConfig::best_metric` (`OmniBestMetric::{ValPsnr, ValDetLoss, JointComposite { psnr_weight, map50_weight }}`)
  controls `weights/best.folo` selection (default `ValPsnr` for full backward compatibility;
  `OmniBestMetric::joint_balanced()` balances both rollout PSNR and detection `mAP@50`). `OmniTrainer::into_best_model()`
  restores the best-epoch weights from `weights/best.folo` (committed via two-phase staging with `folo.omni.best_hash`
  verification when `run_dir` is set) or from a CPU-resident snapshot (when `run_dir` is `None`, zero extra GPU VRAM),
  preserving verified pre-resume peak weights across checkpoint resumes and falling back cleanly to eval-mode EMA/live
  weights if no recoverable peak artifact exists.
  Checkpointing writes `weights/last.folo` (bit-exact CPU resume on epoch-boundary checkpoints for
  `AdamW` and `MuSgd`; mid-epoch CLI `--steps` stops run through `OmniTrainer::run_steps` with identical loader
  geometry, Self-Forcing prefix, and gradient accumulation, preserving exact model/optimizer/EMA/step state and
  restarting the unfinished epoch from its first batch) and `weights/best.folo` (EMA weights when `use_ema = true`, else
  live weights).
  `transfer_from_world_or_vision(model, path)` transactionally stages, preflight-checks, and transfers
  shape-compatible weights (preferring `ema.*` when present, rolling back all writes on any error) from:
  - standalone `folo-vision` detectors (`folo.task = "detect"`, `FoloModel` v1 / `FoloV2Model` v2 — both unfused
    `Conv2d + BatchNorm2d` / `WsQARepConv3x3` and already-fused `Conv2d` files, validating expected BN and `gamma_id`
    tensors against `folo.fused`): folds `BatchNorm2d` into effective `Conv2d` weights (`w_eff = w * gamma /
    sqrt(var + eps)`) and maps shape-compatible backbone/neck convolutions into `encoder.*` and `neck.*` while leaving
    `GroupNorm`, attention/RoPE, head, bridge, and dynamics layers untouched;
  - standalone `folo-world` (`FlowWorldModel` / `LatentFlowWorldModel` into `dynamics.*`); or
  - existing `folo-omni` checkpoints — with zero partial mutation on failure.

## Inference engines & Object-Aware GPU MPC planning

### `OmniRolloutEngine` (autoregressive world rollouts + anticipated boxes)
Extracts `OmniPerceptionContext` **once** per environment step outside the ODE substep loop, caches `prev_n3` inside
`OmniRolloutState` to halve perception encoding across consecutive steps, pre-caches discrete actions and the CFG null
token on device, emits `FuturePyramid` once on the last conditioned ODE evaluation with `t <= 0.5` (aligning multi-step
`num_steps = 4, 8` flow-time conditioning with the dense low-`t` training regime with zero extra ODE evaluations), and
compiles the full step into one cached GPU command list via `folo_gpu::ForwardPlans::run_many` (while
`FoloOmniModel::detect_image` uses its own `vision_plans` cache). `fork_state()` and `restore_state()` are O(1) with
zero GPU copies, and `OmniRolloutStep::anticipated_detections()` decodes next-frame boxes directly from `FuturePyramid`
with zero pixel re-encoding.

### `TemporalDetectEngine` (streaming predictive detection & anticipation)
Streams live frames through `FoloOmniModel` or `LatentOmniModel`, compiling hot streaming steps into a single cached
`folo_gpu::ForwardPlans::run_many` command list (with in-plan `Tensor::detect_candidates`, decoder-skipping action
transitions, velocity-skipping 1-step prior evaluation, and one batched `folo_gpu::download_many` readback). Maintains a
fast 1-step deterministic (`t = 0, z0 = 0`) action-conditioned world prior fused via `PredictiveFusionGate`. Exposes
`set_use_predictive_fusion(bool)` (and builder `with_predictive_fusion(bool)`) for clean A/B benchmarking,
`set_emit_anticipated(bool)` (CLI `--no-anticipate`) to skip speculative null-action next-frame decoding when callers
only need current detections (**463.9 FPS** F32 / **422.6 FPS** F16 @ `64×64`), plus O(1)-forked multi-step
`anticipate(&actions)` returning `Vec<AnticipatedStep>` without mutating live stream state.

### `BatchedOmniRolloutEngine` (parallel counterfactual branches)
Evaluates `B` counterfactual action trajectories in a single batched GPU pass with `ForwardPlans::run_many`, Common
Random Numbers (`BatchedNoiseMode::Shared`, default) or independent noise, cached `prev_n3` propagated across both
`step_batch` and on-device `select_branches(&indices)`, pixel-skipping `step_batch_latents()`, and single-pass batched
`decode_branch_detections()` directly from `FuturePyramid` (zero pixel decode).

### `OmniPlanner` & `ObjectAwareBranchScorer` (Object-Aware & Policy-Guided GPU MPC)
Layers all four MPC search algorithms (`PlannerKind::{Exhaustive, BeamSearch, Cem, Mppi}`) directly over
`BatchedOmniRolloutEngine` with discounted survival-weighted accumulation, receding-horizon warm-start shifting,
zero-shot goal switching via `set_objectives()` (changing goals without touching model weights), automatic fast-path
skipping of `decode_future_head` when only `NeuralReward` is active, optional terminal `WorldValueHead` or
`OmniActorCritic` critic bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`), TD-MPC2 policy-guided candidate
proposals (`policy_prior_fraction`, default `0.25` when an `OmniActorCritic` is attached), and policy-prior
`BeamSearch` guidance (`policy_prior_weight * log_pi(a | s)`, default `0.15`).

### Native DreamerV3 / TD-MPC2 Imagination Actor-Critic RL (`folo_omni::rl`)
`crates/folo-omni/src/rl/` trains an object- and memory-aware Actor-Critic (`OmniActorCritic`) directly inside
`FoloOmniModel` / `LatentOmniModel` imagination rollouts (`BatchedOmniRolloutEngine`) with zero duplicate CNN pixel
encoders:

- **Shared perception & memory features (`OmniRlFeatures`):** pools
  `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]` plus optional `[GAP(memory), GMP(memory)]`
  directly from `OmniPerceptionContext`, `OmniRolloutState`, `BatchedOmniState`, or `FuturePyramid`.
- **Actor & Ensemble Distributional Critics:** `OmniPolicyHead` (LayerNorm + SiLU MLP with small-gain output init,
  DreamerV3 `unimix` categorical or bounded tanh-Gaussian with exact Jacobian log-prob) paired with Twin/Ensemble
  `SymlogTwoHot` distributional Critics (`Min` or `Mean` aggregation, zero-init output layers) and slow-EMA target
  critics.
- **Imagination Trainer & Dyna collection (`OmniRlTrainer`, native CPU/GPU/AMP):** rolls out `B` parallel imagined
  trajectories of length `H`, scores steps via neural rewards and/or zero-shot `OmniPlanObjective`s, computes
  survival-weighted TD(λ) returns with DreamerV3 5th/95th percentile `ReturnNormalizer`, updates critics with
  slow-target regularization + optional offline real-dataset TD(λ) grounding (`offline_critic_weight`), updates the
  actor with survival-weighted advantage policy gradient + entropy bonus + optional behavior-cloning anchor
  (`bc_weight`), and supports Dyna-style online rollouts via `collect_env_episodes` (Actor or Policy-Guided
  `OmniPlanner`).
- **Unified `.folo` persistence (`folo.task = "omni-rl"`):** `wasm32`-clean byte IO (`write_omni_actor_critic_to_bytes`
  / `load_omni_actor_critic_from_bytes`) and native atomic save/load/inspect persisting live actor, live critics,
  slow-EMA target critics, `ActionSpace`, and `ReturnNormalizer` state.

`ObjectAwareBranchScorer` validates class names up front and scores all five `folo_api::OmniPlanObjective` variants
deterministically in `f64`:

| `OmniPlanObjective` variant | CLI `--objective` spec | scoring rule per imagined step |
|---|---|---|
| `NeuralReward { weight }` | `neural-reward[:weight]` | `weight * reward` from `OmniRewardDoneHead` (skips `decode_future_head` if no object objective is active) |
| `Approach { actor_class, target_class, weight }` | `approach:<actor>:<target>[:weight]` | `weight * (1 - dist / sqrt(2))` between highest-score actor and nearest target in normalized `[0, 1]` centers |
| `Avoid { actor_class, hazard_class, min_dist_norm, penalty }` | `avoid:<actor>:<target>[:weight\|<min_dist>:<penalty>]` | `-abs(penalty) * ((min_dist_norm - dist) / min_dist_norm)` for every hazard within `min_dist_norm` of the actor |
| `AlignAxis { actor_class, target_class, axis, weight }` | `align-axis:<actor>:<target>:<x\|y>[:weight]` | `weight * (1 - abs(actor_coord - target_coord))` along `x` or `y` |
| `KeepVisible { class_name, bonus }` | `keep-visible:<class>[:bonus]` | `+bonus` whenever at least one instance of `class_name` is detected |
| *(planner survival penalty)* | `survive[:weight]` | CLI shorthand adding `weight` (default `1.0`) to `terminal_penalty` on predicted `done_prob` |

## CLI quickstart (`folo omni`)

Every `folo omni` subcommand supports `--json` (NDJSON stdout, progress on stderr) and is self-described via
`folo describe omni`. Full flags and output schemas live in [CLI.md](CLI.md#unified-vision-world-models-folo-omni):

```sh
# 1. Synthesize a box-annotated world dataset (.fep shards + *_boxes.json sidecars)
folo omni synth --env arena --out ./arena-omni --episodes 32 --steps 32 --size 64

# 2. Train FoloOmniModel jointly with SOTA objectives + composite checkpointing
#    (also supports --mode vision-only / world-self-supervised, --aux-vision, --vae, --freeze-encoder-epochs, --transfer-from, --resume)
folo omni train --dataset ./arena-omni --output ./runs/arena-omni --scale nano --mode joint \
  --sota --best-metric joint-composite --epochs 12 --val-every 1

# 3. Train a DreamerV3/TD-MPC2 OmniActorCritic policy inside the frozen world model
folo omni rl-train --weights ./runs/arena-omni/weights/best.folo --dataset ./arena-omni \
  --output ./runs/arena-omni/policy.folo --objective neural-reward:1.0 --objective approach:player:star:0.5 \
  --iterations 50

# 4. Run streaming temporal predictive detection + 4-step anticipation (or --no-anticipate for max FPS)
folo omni detect --model ./runs/arena-omni/weights/best.folo --dataset ./arena-omni --predictive-fusion on --anticipate 4

# 5. Roll out action-conditioned futures with anticipated boxes and PNG frames
folo omni rollout --model ./runs/arena-omni/weights/best.folo --env arena --actions up,right,down --horizon 8 --out-dir ./rollout-frames

# 6. Run Object-Aware + Policy-Guided MPC planning over zero-shot object objectives
folo omni plan --model ./runs/arena-omni/weights/best.folo --policy ./runs/arena-omni/policy.folo \
  --env arena --strategy beam --horizon 4 --objective approach:player:star:2.0 --objective avoid:player:obstacle:1.5

# 7. Grade on the deterministic 6-axis folo-bench::omni suite (pass --mpc-episodes > 0 for Axis 6 closed-loop MPC)
folo omni bench --model ./runs/arena-omni/weights/best.folo --env arena --episodes 4 --horizon 8 --mpc-episodes 4 --out ./omni-report.json

# 8. Export unfused F16 inference weights (or pass --info to inspect metadata)
folo omni export --model ./runs/arena-omni/weights/best.folo --dtype f16 --output ./arena-omni-f16.folo
```

## In the browser (`FoloOmni` WebGPU & WASM SIMD128)

`crates/folo-wasm` exports `FoloOmni` for running pixel-space `FoloOmniModel` and paired `WorldVae` + `LatentOmniModel`
(`options.vaeBytes`) checkpoints directly in the browser on WebGPU (with batched `download_many_async` readbacks and
optional `f16`) or WASM SIMD128 CPU — covering `detect`, `resetEnv` / `resetRgba`, `step`, `detectNext`
(`usePredictiveFusion`), O(1) `fork` / `restore`, and `planAndStep` (note: on `wasm32`, `planAndStep` requires
`{ backend: "cpu" }` because browser WebGPU forbids blocking synchronous batched readbacks inside the planner loop;
check `omni.info().supportsPlanning`). See the full JS/TS API reference in
[WASM.md](WASM.md#foloomni-unified-vision--world-models).

## Verified RTX 4080 SUPER benchmarks

All tables below are verified measurements from **NVIDIA GeForce RTX 4080 SUPER** (`Vulkan`, `shader_f16 = true`,
`--release`) reported in [examples/omni-arena/README.md](../examples/omni-arena/README.md).

Reproducible commands:

```sh
# GPU inference & MPC speed microbenchmarks (detect_image, OmniRolloutEngine, TemporalDetectEngine,
# BatchedOmniRolloutEngine, OmniPlanner vs standalone folo2-n and folo-world-n)
cargo bench -p folo-omni --bench omni_speed

# GPU training & in-loop validation throughput microbenchmarks (Joint F32/AMP, BPTT, Self-Forcing, perceptual)
cargo bench -p folo-omni --bench omni_train_speed

# Full 6-axis + 5-way RL/MPC head-to-head showdown on arena and breakout (64×64, Nano, 200 train eps, 12 epochs, 50 RL iters)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env both
```

### GPU speed microbenchmarks (`omni_speed`, Nano)

#### 1. Single-image detection (`FoloOmniModel::detect_image` vs `FoloV2Model`, Nano)

| Precision & Size | `FoloOmniModel` | `FoloV2Model` | Throughput Ratio | Plan Replays |
|---|---:|---:|---:|---:|
| F32 `64×64` | **1.199 ms** (834.0 FPS) | 0.930 ms (1075.8 FPS) | 0.78× | 40/40 |
| F16 `64×64` | **1.199 ms** (834.1 FPS) | 0.959 ms (1042.8 FPS) | 0.80× | 40/40 |
| F32 `256×256` | **2.680 ms** (373.1 FPS) | 1.037 ms (963.9 FPS) | 0.39× | 40/40 |
| F16 `256×256` | **2.442 ms** (409.5 FPS) | 1.006 ms (994.2 FPS) | 0.41× | 40/40 |

#### 2. Autoregressive rollout @ `64×64` (`ForwardPlans::run_many`, Nano)

| Precision & Solver | `OmniRolloutEngine` | Standalone `RolloutEngine` | Plan Replays |
|---|---:|---:|---:|
| F32 1-step Euler | **2.483 ms** (402.7 FPS) | 1.360 ms (735.3 FPS) | 30/30 |
| F32 3-step Euler | **5.048 ms** (198.1 FPS) | 4.033 ms (247.9 FPS) | 30/30 |
| F16 1-step Euler | **2.369 ms** (422.2 FPS) | 1.307 ms (765.0 FPS) | 30/30 |
| F16 3-step Euler | **5.015 ms** (199.4 FPS) | 3.993 ms (250.4 FPS) | 30/30 |

#### 3. Streaming `TemporalDetectEngine` @ `64×64` (Nano)

| Precision & Mode | Latency | Throughput | Plan Replays |
|---|---:|---:|---:|
| F32 `fusion = ON, ant = ON` | 3.940 ms/frame | **253.8 FPS** | 25/25 |
| F32 `fusion = OFF, ant = ON` | 3.104 ms/frame | **322.1 FPS** | 25/25 |
| F32 `fusion = ON, ant = OFF` (`--no-anticipate`) | **2.156 ms/frame** | **463.9 FPS** | 25/25 |
| F16 `fusion = ON, ant = ON` | 3.997 ms/frame | **250.2 FPS** | 25/25 |
| F16 `fusion = OFF, ant = ON` | 2.973 ms/frame | **336.3 FPS** | 25/25 |
| F16 `fusion = ON, ant = OFF` (`--no-anticipate`) | **2.366 ms/frame** | **422.6 FPS** | 25/25 |

#### 4. Batched parallel rollouts (`B = 16`, 1-step Euler @ `64×64`, Nano)

| Engine & Mode | Precision | Latency/Step | Branches/sec | Plan Replays |
|---|---|---:|---:|---:|
| `BatchedOmniRolloutEngine` (`step_batch`) | F32 | 7.82 ms | **2,047 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`lat+future_det`) | F32 | 8.22 ms | **1,945 br/s** | 20/20 |
| `BatchedRolloutEngine` (World baseline) | F32 | 5.74 ms | 2,785 br/s | 20/20 |
| `BatchedOmniRolloutEngine` (`step_batch`) | F16 | **7.56 ms** | **2,117 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`lat+future_det`) | F16 | **8.05 ms** | **1,988 br/s** | 20/20 |
| `BatchedRolloutEngine` (World baseline) | F16 | 5.65 ms | 2,832 br/s | 20/20 |

#### 5. GPU MPC planning (`horizon = 6`, 1-step Euler @ `64×64`, Nano, 100% plan replays)

| Strategy | Precision | `OmniPlanner` (Rew) | `OmniPlanner` (Obj+Rew) | `WorldPlanner` |
|---|---|---:|---:|---:|
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F32 | 48.50 ms (20.6 Hz) | **51.71 ms (19.3 Hz)** | 37.56 ms (26.6 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F32 | 94.90 ms (10.5 Hz) | **102.20 ms (9.8 Hz)** | 75.49 ms (13.2 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F32 | 92.27 ms (10.8 Hz) | **99.29 ms (10.1 Hz)** | 81.25 ms (12.3 Hz) |
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F16 | 49.01 ms (20.4 Hz) | 53.64 ms (18.6 Hz) | 37.45 ms (26.7 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F16 | **93.67 ms (10.7 Hz)** | **100.45 ms (10.0 Hz)** | 75.17 ms (13.3 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F16 | **87.69 ms (11.4 Hz)** | **94.09 ms (10.6 Hz)** | 74.34 ms (13.5 Hz) |

### GPU training & validation throughput (`omni_train_speed`, Nano)

| Workload (`folo-omni-n` Joint) | Latency / Step | Throughput | Notes |
|---|---:|---:|---|
| `64×64` `B=8` F32 `bptt=1` | **44.94 ms/step** | **178.0 samples/s** | `skip=0` |
| `64×64` `B=4` F32 `bptt=2, mem=16, SF=1` | 84.77 ms/step | 94.4 samples/s | `skip=0` |
| `128×128` `B=4` F32 `bptt=1` | 66.82 ms/step | 59.9 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1` | 51.98 ms/step | 153.9 samples/s | F16 autocast + `GradScaler` |
| `64×64` `B=8` AMP `bptt=1, SF=1 (k=2)` | 59.84 ms/step | 133.7 samples/s | 2-step Self-Forcing |
| `64×64` `B=4` AMP `bptt=2, mem=16, SF=1` | 92.74 ms/step | 86.3 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1, perc=0.2` | **51.31 ms/step** | **155.9 samples/s** | frozen EMA self-perceptual |
| `64×64` `B=4×2` AMP `grad_accum=2` | 96.19 ms/step | 83.2 samples/s | accumulated window |
| `128×128` `B=4` AMP `bptt=1` | 74.38 ms/step | 53.8 samples/s | `skip=0` |
| In-Loop Joint Val (`64×64`, 4 eps, `H=8`, 4-step) F32 / AMP | **< 50 ms/val** | — | zero-clone batched PSNR + zero-extra-forward `val_det_loss` / `val_map50` (`epoch=780.8 ms` F32, `839.9 ms` AMP) |

---

### 6-axis head-to-head showdown: `arena` (`64×64`, 200 train eps, 12 epochs SOTA + 50 RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean single-frame detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9876** | **0.9673** | 0.9979 | **0.9878** | **0.9928** | 1.62 |
| `folo2-n` (vision) | 0.9848 | 0.9609 | **0.9991** | 0.9819 | 0.9904 | **1.54** |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal stress & occlusion recovery (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | 0.7105 | **0.9125** | **+0.2019** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.9876 | **0.9888** | **+0.0013** |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.9887** | **0.9870** | -0.0016 |
| `folo-omni-n` (fusion=OFF) | `occlusion` | 0.7105 | 0.7105 | +0.0000 |
| `folo2-n` (vision) | `occlusion` | 0.5643 | 0.5643 | +0.0000 |
| `folo2-n` (vision) | `noise` | 0.9825 | 0.9825 | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.4556 | 0.4556 | +0.0000 |

#### Axis 3 — Anticipatory future detection (`FuturePyramid`, zero pixel re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9917** | **0.9845** | **0.9625** | **0.7396** | **0.4583** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World rollout fidelity, entity persistence & counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **40.87** | **25.23** | **0.9936** | **0.8881** | **+7.44** | **0.9710** | **0.0263** | **0.0292** | **1.000** | **1.000** | 149.8 |
| `folo-world-n` | 39.66 | 24.60 | 0.9927 | 0.8835 | +6.80 | 0.9673 | 0.0280 | 0.0295 | **1.000** | — (n/a) | 202.4 |

#### Axis 6 — Closed-loop RL & MPC control (`16` episodes × `48` steps, `CEM H=6`, RL 50 iters in 9.4 s)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| `Omni Imagination RL Actor` | +0.125 | 48.00 | **3.68** | **272.1** |
| **`Omni Policy-Guided MPC`** | **+2.875** | 48.00 | 342.06 | 2.9 |
| **`Omni Object-Aware MPC`** | **+2.938** | 48.00 | 164.43 | 6.1 |
| `World Reward-Only MPC` | +1.000 | 48.00 | 114.98 | 8.7 |
| `Random Policy` | +0.500 | 48.00 | 0.00 | — |

---

### 6-axis head-to-head showdown: `breakout` (`64×64`, 200 train eps, 12 epochs SOTA + 50 RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean single-frame detection (`breakout`)

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | 0.9051 | 0.7411 | 0.9831 | 0.8966 | 0.9368 | 1.41 |
| `folo2-n` (vision) | **0.9334** | **0.8001** | **0.9957** | **0.9293** | **0.9600** | **1.37** |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal stress (Severity 3, `breakout`)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | **0.8487** | **0.8461** | -0.0026 |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.8953 | 0.8955 | +0.0001 |
| **`folo-omni-n` (fusion=ON)** | `low_light` | 0.8869 | **0.8897** | **+0.0029** |
| `folo2-n` (vision) | `occlusion` | 0.5766 | 0.5766 | +0.0000 |
| `folo2-n` (vision) | `noise` | **0.9301** | **0.9301** | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.3498 | 0.3498 | +0.0000 |

#### Axis 3 — Anticipatory future detection (`FuturePyramid`, zero pixel re-encode, `breakout`)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9253** | **0.9121** | **0.9253** | **0.6859** | **0.7543** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World rollout fidelity, entity persistence & counterfactual ACS (`breakout`)

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **52.37** | **37.36** | **0.9989** | **0.9835** | **+17.16** | **0.9987** | **0.0005** | **0.0350** | **1.000** | **1.000** | 166.8 |
| `folo-world-n` | 23.48 | 20.19 | 0.9390 | 0.8785 | -0.02 | 0.9883 | 0.0160 | 0.5581 | 0.312 | — (n/a) | 200.8 |

#### Axis 6 — Closed-loop RL & MPC control (`16` episodes × `48` steps, `BeamSearch H=6, W=5`, `breakout`, RL 50 iters in 7.5 s)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| `Omni Imagination RL Actor` | +0.500 | 28.88 | **3.25** | **307.4** |
| **`Omni Policy-Guided MPC`** | **+2.562** | **48.00 / 48.00** | 66.17 | 15.1 |
| **`Omni Object-Aware MPC`** | **+2.688** | **48.00 / 48.00** | **50.88** | **19.7** |
| `World Reward-Only MPC` | +0.500 | 29.38 | 36.27 | 27.6 |
| `Random Policy` | +0.625 | 31.00 | 0.00 | — |

Full hill-climb breakdown (GPU-plan-compiled `TemporalDetectEngine` up to **463.9 FPS**, 100% `ForwardPlans` replays
across `B=16` F32/F16 rollouts and `FuturePyramid` decoding, `OmniObjectiveConfig::sota()` + `OmniBestMetric::joint_balanced()`
pushing `arena` occlusion recovery to **0.9125 (+0.2019)** and `breakout` PSNR@1 to **52.37 dB**, plus native DreamerV3/TD-MPC2
Imagination RL): [examples/omni-arena/README.md](../examples/omni-arena/README.md).

## Related docs

- [crates/folo-omni/README.md](../crates/folo-omni/README.md): crate module map and test suites.
- [examples/omni-arena/README.md](../examples/omni-arena/README.md): full 6-axis showdown flags and hill-climb table.
- [examples/omni-dashcam/README.md](../examples/omni-dashcam/README.md): real-world urban dashcam perception, 2.0 s open-loop imagination, blackout recovery, TD(λ) RL+MPC, and live telemetry HUD video showcase.
- [WORLD.md](WORLD.md): standalone Rectified Flow world models (`folo-world`), `WorldVae`, and `WorldValueHead`.
- [VISION.md](VISION.md): standalone object detectors (`folo-vision`) and `HeadOutputV2`.
- [FORMAT.md](FORMAT.md): `.folo` v1 container specification including `folo.task = "omni"`.
- [CLI.md](CLI.md#unified-vision-world-models-folo-omni): `folo omni` subcommand reference.
- [WASM.md](WASM.md#foloomni-unified-vision--world-models): `FoloOmni` in-browser WebGPU & SIMD128 API.
