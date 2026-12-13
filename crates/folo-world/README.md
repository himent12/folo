# folo-world

`folo-world` is FOLO's action-conditioned flow-matching world model crate, built as a sibling to
[`folo-vision`](../folo-vision/README.md) on top of `folo-core`, `folo-nn`, `folo-gpu`, `folo-data`, and `folo-api`.
It has zero dependencies on `folo-vision`, `folo-bench`, `folo-server`, `tokio`, or any external ML framework, and its
inference stack (`SpatialCodec`, `WorldVae`, `WorldModel`, `FlowWorldModel`, `LatentFlowWorldModel`, `DiTWorldModel`,
`LatentDiTWorldModel`, `OdeSolver`, `RolloutEngine`, `BatchedRolloutEngine`, `WorldPlanner`, and byte-based `.folo`
loading) compiles cleanly to `wasm32-unknown-unknown`.

See [docs/WORLD.md](../../docs/WORLD.md) for the normative architecture, Rectified Flow math, training recipe, `.folo`
`TaskKind::World` schema, and measured RTX 4080 SUPER rollout speeds.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | Crate docs and public re-exports |
| `src/error.rs` | `WorldError` (`Core`, `Nn`, `Data`, `Invalid`, `Io`, `Stopped`) and `Result<T>` |
| `src/config.rs` | `WorldScale` (`TinyTest`, `Nano`, `Small`, `Medium`), `WorldScaleSpec`, `WorldActionConfig`, `WorldModelConfig` |
| `src/codec.rs` | `SpatialCodec` trait, `PixelIdentityCodec` (`[0, 1] ↔ [-1, 1]`), RGB `Image` ↔ tensor helpers |
| `src/model/` | `mod.rs` (`WorldModel`, `VelocityOutput`, `symlog` / `symexp`), `blocks.rs` (`CondEmbed`, `AdaGnResBlock`, `BottleneckAttnBlock`, `RewardDoneHead`), `memory.rs` (`SpatialMemoryCell` ConvGRU), `unet.rs` (`FlowWorldModel`), `latent.rs` (`LatentFlowWorldModel`), `dit/` (`DiTScale`, `DiTWorldConfig`, `DiTWorldModel`, `LatentDiTWorldModel`, `DiTBlock`, `SwiGluFfn`, `DiTRewardDoneHead`), `value_head.rs` (`wasm32`-clean `SymlogTwoHot`, `WorldValueHeadConfig`, `WorldValueHead`, standalone `folo.task = "world-value"` `.folo` IO) |
| `src/vae/` | `config.rs` (`VaeUpsample`, `WorldVaeConfig`, `WorldVaeTrainConfig` with `kl_warmup_epochs` and `with_amp`/`with_ema`/`with_kl_warmup_epochs`), `model.rs` (`WorldVae` implementing `Module` + `SpatialCodec` with `Nearest` or `PixelShuffle` decoder upsampling), `loss.rs` (`VaeLossConfig`, `VaeLoss` with Charbonnier L1 + MSE + spatial-gradient + patch SSIM + 2nd-order Laplacian + KL), `io.rs` (`folo.task = "world-vae"` `.folo` weights & F16 export), `train.rs` (native `WorldVaeTrainer` with `PC-PEMA`, `f16` AMP + `GradScaler`, KL linear warmup, fixed-KL fallback ranking, `WorldVaeEpochEvent`, `WorldRamCache` support, and deterministic `latent_scale` calibration) |
| `src/flow/` | `config.rs` (`FlowObjectiveConfig` with shortcut distillation params), `shortcut.rs` (zero-sync on-device Rectified-Flow Self-Consistency / Shortcut distillation + `apply_context_noise` Diffusion Forcing per-frame Gaussian context noise), `mod.rs` (`FlowLoss`, `FlowObjective::compute_loss*` with optional detached EMA teacher, zero-sync CFG dropout, binary `done` one-hot targets, auxiliary reward/done losses, and BPTT memory threading) |
| `src/sampler.rs` | `OdeSolver` (`Euler`, `Midpoint`, `Heun`), `TimeSchedule` (`Uniform`, `Shifted(f32)`, `Cosine`), `SampleConfig` (`cfg_rescale`, `deterministic_init`), zero-upload device-resident `sample_next_frame` / `sample_next_frame_from_noise` (`*_with_memory` variants advancing recurrent memory once per environment step) |
| `src/rollout.rs` | `RolloutState` (including optional device-resident `memory`), `RolloutStep`, `RolloutEngine<W>` with O(1) counterfactual branching and `folo_gpu::ForwardPlans::run_many` replay |
| `src/batched_rollout/` | `wasm32`-clean `mod.rs` (`BatchedRolloutEngine<W>`, `BatchedNoiseMode`), `core.rs` (model-borrowing `BatchedRolloutCore`), `state.rs` (`BatchedRolloutState`, `BatchedRolloutStep`), and `helpers.rs` for parallel `B`-branch MPC, counterfactual planning, and batched evaluation (`reset_broadcast`, `reset_from_rollout_state`, `select_branches`, `step_batch`, and VAE-skipping `step_batch_latents` + `decode_latents`) |
| `src/planner/` | `wasm32`-clean GPU MPC planner suite: `mod.rs` (`WorldPlanner<W>`, `PlannerConfig`, `PlannerKind`, `PlanResult`), `scoring.rs` (`TrajectoryAccumulator`, `BranchScorer`, `StepScore`, survival-weighted discounted return scoring & chunked latent rollout evaluation), `value_bootstrap.rs` (`ValueBootstrappedScorer` terminal `f64` value bootstrapping supporting single- and multi-frame critics), `exhaustive.rs`, `beam.rs` (on-device `select_branches` pruning), `cem.rs`, and `mppi.rs` |
| `src/io.rs` | `WORLD_FORMAT_SPEC`, `WorldWeightsMeta`, `wasm32`-safe `load_world_weights_from_bytes`, plus native save/load/F16 export and resumable checkpoints |
| `src/train/` | Native-only (`#[cfg(not(target_arch = "wasm32"))]`) `config.rs` (`WorldTrainConfig` with `bptt_steps`, `terminal_oversample`, `self_forcing_prob`, `self_forcing_ramp_epochs`, `self_forcing_steps`, `context_noise_std`, `cache_ram`, `augment`, `WorldOptimizerChoice`), `batch.rs` (pixel/latent batch unpacking, per-step BPTT boundary-masked unpacking, & multi-step chained single-step Self-Forcing context substitution), `latent/` (`mod.rs` VAE fingerprint & compatibility checks, `cache.rs` `LatentEpisodeCache` & `CachedLatentEpisode`, `loader.rs` deterministic latent sequence batching), `source.rs` (pixel `SequenceLoader` + `WorldRamCache` and latent batch source dispatch), `memory/` (`mod.rs` truncated BPTT unroll with Diffusion Forcing & EMA shortcut teacher, `self_forcing.rs` per-lane BPTT Self-Forcing), `trainer/` (`mod.rs` `WorldTrainer` & `WorldTrainSummary`, `checkpoint.rs` save/export/bit-exact resume, `loop_exec.rs` epoch/microbatch loop, Self-Forcing curriculum ramp, Diffusion Forcing context noise, EMA shortcut teacher, optimizer/EMA/AMP step, and validation), `value/` (`mod.rs` `compute_lambda_returns` DreamerV3 TD(λ) target recursion & config/report types, `encode.rs` dataset/codec pre-encoding, `trainer.rs` `ValueHeadTrainer` with slow EMA target critic) |
| `src/eval/` | `mod.rs` (`MAX_EVAL_PSNR_DB`, `DEFAULT_EVAL_BATCH_SIZE`, `WorldEvalConfig` with `eval_batch_size`, `WorldEvalResult`, `WorldEvaluator` facade), `batched.rs` (batched GPU rollout, CRN counterfactual pair, 1-step dataset ACS, and latent-only terminal-probe helpers over `BatchedRolloutCore`), `env.rs` (built-in environment rollouts & counterfactual probes), `dataset.rs` (held-out `WorldDataset` rollouts, transition validation & terminal-aligned probe windows), `accum.rs` (`HorizonAccum`, `RewardDoneAccum`, `StepTimer` & metric helpers) |
| `tests/dit/` | `main.rs` & `gpu.rs`: `DiTWorldModel` & `LatentDiTWorldModel` config validation, all 4 scale shapes & param counts, rectangular `W×H` & patch sizes, exact zero-init residual & unpatchify ordering, full gradient flow & `grad_checkpoint` parity, CPU `FlowObjective` convergence, `RolloutEngine` / `BatchedRolloutEngine` CRN parity, recurrent memory, and GPU parity + F16/AMP + `ForwardPlans::run_many` replay |
| `tests/model_and_sampler/` | `main.rs` & `schedules_and_sync.rs`: config validation, all 4 scale shapes & param counts, zero-init residual output, gradient flow, `grad_checkpoint` parity, codec, symlog, ODE solvers, `TimeSchedule` (`Uniform`/`Shifted`/`Cosine`), CFG & `cfg_rescale`, `deterministic_init`, zero-sync discrete CFG dropout & `done` one-hot CPU/GPU parity, rollout fork/slot determinism, and GPU `ForwardPlans` plan-key isolation |
| `tests/eval_and_rollout.rs` | `RolloutStep::done_prob` numerical stability & error handling, plus `WorldEvaluator::evaluate_dataset` terminal-aligned probe windows, overlap deduplication, and `done_f1` semantics |
| `tests/eval_batched.rs` | CPU & GPU parity of batched `WorldEvaluator` (`eval_batch_size > 1`) vs single-stream `RolloutEngine` (`eval_batch_size == 1`) across `evaluate_env`, `evaluate_dataset`, mixed early/late-terminating windows, non-finite isolation, determinism, `SpatialMemoryCell`, and `LatentFlowWorldModel` |
| `tests/memory/` | `SpatialMemoryCell` zero-init & finite-difference BPTT gradient checks, ODE substep single-advance memory contract, delayed-cue long-horizon recall (> `context_len` gap vs stateless baseline), `.folo` IO / F16 / bit-exact BPTT resume, BPTT Self-Forcing warmup gating / legacy checkpoint compat / pixel+latent+GPU-F16-AMP tests, O(1) fork/restore validation, `grad_checkpoint`/AMP BPTT, and GPU `ForwardPlans::run_many` parity & replay |
| `tests/io_and_resume.rs` | `.folo` (`TaskKind::World`) save/load/from-bytes/F16 export and bit-exact `WorldTrainer` checkpoint resume (`AdamW` & `MuSgd`) |
| `tests/latent_trainer.rs` | `LatentEpisodeCache` parity vs direct `WorldVae::encode`, latent `WorldTrainer` convergence & `LatentFlowWorldModel` validation, bit-exact CPU latent resume (with Self-Forcing, BPTT memory, and AMP), `cache_ram` RAM frame caching, and `SequenceAugmentConfig` (`FlipActionMap`) training & serde compatibility |
| `tests/self_forcing_curriculum.rs` | Ramped (`self_forcing_ramp_epochs`) and multi-step chained (`self_forcing_steps`) Self-Forcing validation, legacy serde/checkpoint compat, warmup gating, pixel & latent discrete/continuous chaining, BPTT ramp, and bit-exact resume |
| `tests/shortcut_and_df.rs` | Rectified-Flow Self-Consistency / Shortcut distillation & Diffusion Forcing per-frame context noise validation, zero-weight/legacy checkpoint parity, detached teacher & curved-flow 1-/2-step Euler error reduction, `FlowWorldModel` + `DiTWorldModel` convergence, pixel/BPTT/latent `WorldTrainer` bit-exact resume, and GPU F16 AMP smoke tests |
| `tests/convergence.rs` | Deterministic CPU CI convergence gate (< 5 s) on `arena` 32×32 evaluated through `folo_bench::world::evaluate_world_entry` |
| `tests/gpu.rs` | GPU vs CPU forward/backward & rollout parity, AMP training step, and `ForwardPlans::run_many` multi-step ODE replay |
| `tests/vae/` | `main.rs`, `trainer.rs`, `sota.rs`: `WorldVae` config/shapes/gradients/`.folo` IO, `VaeUpsample::PixelShuffle` & header validation, SSIM + Laplacian loss finite-diff/flat/NaN checks, CPU `WorldVaeTrainer` convergence, KL warmup + fixed-KL ranking, `latent_scale` calibration, epoch events, `cache_ram` parity, cancellation, `LatentFlowWorldModel` unclamped latent sampling & fork determinism, and GPU latent rollout parity + AMP + `ForwardPlans::run_many` at 64×64 & 256×256 |
| `tests/batched_rollout/` | `main.rs` & `gpu.rs`: CPU & GPU parity of `BatchedRolloutEngine` vs `B` independent `RolloutEngine` streams (discrete/continuous, stateless/recurrent memory, pixel/`LatentFlowWorldModel`), `step_batch_latents` + `decode_latents_with_config`, O(1) fork/restore & `select_branches`, `rewards`/`done_probs` stability & schema/overflow validation, autocast-safe `reset_broadcast`, tight `branch_state` replays, and `B=1, L=1` / `F16` GPU `ForwardPlans::run_many` replay |
| `tests/planner/` | `main.rs` & `edge_cases.rs`: config validation, exact survival-weighted return math, discrete & continuous convergence vs random baseline for all 4 planners (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`), chunked vs in-place `select_branches` CRN parity, determinism & warm-start shifting, custom `BranchScorer` + `action_repeat`, MPPI multimodal honesty, transactional error recovery, `f64` ranking & overflow guards, padding-lane isolation, noise-sensitive CRN invariance, and real `FlowWorldModel`/`LatentFlowWorldModel` CPU + GPU `ForwardPlans` end-to-end tests |
| `tests/value_head/` | `main.rs` & `regressions.rs`: `SymlogTwoHot` 8-order round-trip, boundary clamping, antisymmetry, `NaN`/`±Inf` CPU+GPU safety, & finite-difference `grad_check`; `compute_lambda_returns` exact analytical verification (`Running`, `Terminated`, `Truncated`, `λ = 0 / 0.95 / 1`); `WorldValueHead` zero-init, standalone `.folo`/bytes/F16 IO, malformed header rejection, & GPU F32/F16 parity; `ValueHeadTrainer` convergence, determinism, `LatentEpisodeCache`, `context_len > 1`, AMP, & cross-device codec fallback; `ValueBootstrappedScorer` exact `f64` `gamma^H * S_H * V(s_H)` math, `survival_weighting = false`, multi-frame context slicing, & action-flip verification across `Exhaustive`, `BeamSearch`, `Cem`, and `Mppi` |
| `benches/common/mod.rs` | Shared GPU benchmark harness helpers (`GpuBenchEnv`, config builders, warmup/timing loops, and formatting) reused by all `benches/*.rs` |
| `benches/rollout.rs` | GPU interactive rollout benchmark for `folo-world-n` @ 64×64 (stateless & `memory_channels = 64`; 1-step & 3-step Euler, 2-step Midpoint, eager vs `ForwardPlans::run_many`, F32 & F16) |
| `benches/latent_rollout.rs` | GPU interactive latent rollout benchmark for `folo-world-n` + `WorldVae` (`d8c8`, `Nearest` & `PixelShuffle`) @ 256×256 (`32×32×8` latent, F32 & F16) + 256×256 VAE decode, train-step, and 16-epoch recon PSNR (F32 & AMP) |
| `benches/batched_rollout.rs` | GPU batched MPC rollout benchmark comparing `BatchedRolloutEngine` (`B = 16`) vs `16×` sequential `RolloutEngine` (`B = 1`) at 64×64 pixel-space and 256×256 latent-space (decoded & latents-only) |
| `benches/dit_rollout.rs` | GPU interactive (`B = 1`) and batched MPC (`B = 16`) rollout benchmark for native `DiTWorldModel` & `LatentDiTWorldModel` (`Nano` & `Small`, 64×64 pixel `p = 4` & 256×256 → 32×32×8 latent `p = 2`, F32 & F16, eager vs `ForwardPlans::run_many`) |
| `benches/planner.rs` | GPU MPC decision-latency benchmark (`ms/decision`, `Hz`, `ForwardPlans` replays) for `BeamSearch`, `CEM`, and `MPPI` over `folo-world-n` at 64×64 pixel-space and 256×256 latent-space (latents-only) |
| `benches/eval_batched.rs` | GPU `WorldEvaluator` benchmark comparing `eval_batch_size = 1` vs `4` vs `8` on `evaluate_env` and `evaluate_dataset` at 64×64 pixel-space and 256×256 latent-space (F32 & F16) |

## Tests and benchmarks

```sh
cargo test -p folo-world
cargo check --target wasm32-unknown-unknown -p folo-world
cargo bench -p folo-world --bench rollout
cargo bench -p folo-world --bench latent_rollout
cargo bench -p folo-world --bench batched_rollout
cargo bench -p folo-world --bench dit_rollout
cargo bench -p folo-world --bench planner
cargo bench -p folo-world --bench eval_batched
```

The runnable `world-arena` and `world-game-player` binaries live in [`himent12/folo-examples`](https://github.com/himent12/folo-examples) (`cargo run --release --bin world-arena`).

`tests/dit/gpu.rs`, `tests/gpu.rs`, `tests/batched_rollout/gpu.rs`, `tests/planner/`, `tests/eval_batched.rs`, `tests/model_and_sampler/schedules_and_sync.rs`, and the GPU test in `tests/vae/` skip cleanly with a note when no hardware GPU adapter is available
(`FOLO_GPU_TEST_SOFTWARE=1` runs them on a software adapter). No test in this crate is `#[ignore]`d.

## Further reading

- [WORLD.md](../../docs/WORLD.md): architecture, mathematics, training recipe, and measured GPU FPS.
- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): crate dependency map and change table.
- [FORMAT.md](../../docs/FORMAT.md): `.folo` `folo.task = "world"` container layout.
- [examples/world-arena/README.md](https://github.com/himent12/folo-examples/blob/main/world-arena/README.md): end-to-end runnable walkthrough.
