# folo-nn

folo-nn is everything the detector and the trainer need below the model definition: the `Module` trait, layers,
weight initialisation, optimizers, the LR schedule, the weight EMA, loss scaling for mixed precision and the `.folo`
weight format. It depends on one workspace crate, folo-core (tensors and autograd). folo-vision, folo-server,
folo-cli, folo-wasm and FOLO Desktop (`apps/desktop`) depend on it; folo-gpu has it as a dev-dependency only. The
normative specs it implements are [MODEL.md](../../docs/MODEL.md) (blocks and training recipe) and
[FORMAT.md](../../docs/FORMAT.md) (the file format); [NN.md](../../docs/NN.md) is the overview.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | Crate docs with a worked step loop (a doctest), and the re-exports |
| `src/module.rs` | `Module` (named parameters and buffers, train / eval mode, traversal), `impl_module_children!`, `Forward`, `Layer`, `checkpoint_module` |
| `src/layers/` | `conv.rs` (`Conv2d`), `batchnorm/` (`mod.rs`: `BatchNorm2d`, `cpu/`: fused CPU training kernel, with `mod.rs` scheduling, `kernels.rs` portable loops and dispatch, `avx2.rs` vector loops and `tests.rs`; `stats.rs`: `RunningStats`, `tests.rs`), `conv_bn_act.rs` (`ConvBnAct`, MODEL.md's `Conv`, and `fuse_conv_bn`), `norm.rs` (`GroupNorm`, `LayerNorm`, `RmsNorm`), `embed.rs` (`Embedding`, `SinusoidalTimeEmbedding`), `cond.rs` (`FiLM`, `AdaLNZero`, `AdaLNZeroMod`), `rope.rs` (`RoPE`, `RoPE2d`), `attention.rs` (`KvCache`, `MultiHeadAttention` incl. shifted windowed 2-D RoPE attention `forward_2d_windowed`, `MultiHeadAttentionConfig`), `diff_attn.rs` (`DiffMultiHeadAttention`, `DiffMultiHeadAttentionConfig`, `diff_attn_lambda_init`), `mhc.rs` (`ManifoldHyperConnect`, `ManifoldHyperConnectConfig`, `DynamicRouter`, `RoutingWeights`, `sinkhorn_birkhoff`), `loop_mod.rs` (`LoopedStepModulator`), `rnn.rs` (`GRUCell`, `NormGRUCell`), `simple.rs` (`Linear`, `Activation` incl. `Gelu`, `MaxPool2d`, `Upsample`, `PixelShuffle`, `PixelUnshuffle`, `Concat`, `Identity`), `container.rs` (`Sequential`, `ModuleList`) |
| `src/init.rs` | Seeded Kaiming / Xavier / Orthogonal (Householder QR with Mezzadri positive-diagonal sign correction) initialisation and the head bias priors (MODEL.md §2.9, §6.5) |
| `src/optim/` | `mod.rs` (`Optimizer`, `OptimKind`, `ParamGroup`, `StandardGroups`, the `auto` optimizer rule), `dispatch.rs` (zero-allocation CPU parameter scheduling, O(1) storage identity, and multi-group + heterogeneous-LLRD GPU coalescing via `optimizer_step_many_hetero_`), `sgd.rs`, `adamw.rs`, `cautious.rs` (opt-in Cautious update masking for `AdamW` / `Sgd` / `MuSgd`), `musgd.rs` (`MuSgd`), `normuon.rs` (opt-in NorMuon per-row second-moment normalisation `MuonNormMode` / `NorMuonConfig` for `MuSgd`), `ortho.rs` (Newton–Schulz `orthogonalize`, Polar-FOLO `MuonOrtho` / `orthogonalize_with`, and `Polar3-CS9` `POLAR3_CS9_COEFFS`), `grads.rs` (`GradAccumulator`, single-pass fused GPU `unscale_norm_clip_prepare_` & `scaled_norm_many` clipping), `agc.rs` (Adaptive Gradient Clipping `clip_grad_agc_tensor` / `AgcStats`), `simd/` (`mod.rs`, `cautious.rs`, `norm.rs`, `vec_ops.rs`, `tests.rs`: non-FMA AVX2 / scalar CPU optimizer, two-pass Cautious, 1-pass rescaled norm/clipping, and AMP unscale kernels) |
| `src/sched.rs` | `LrSchedule`: warmup, then linear, cosine, WSD, cosine-with-restarts, polynomial, or OneCycle decay (MODEL.md §8.4, `folo.sched` in FORMAT.md) |
| `src/ema.rs` | `ModelEma` (with `update_with_decay`), `ema_for_run` (a fine-tune's EMA window), `EmaMode` (`Legacy`, `Power`) and `EmaPowerConfig` (`PC-PEMA`; MODEL.md §8.5) |
| `src/amp.rs` | `GradScaler`, dynamic loss scaling for mixed-precision training (`folo.amp` in FORMAT.md) |
| `src/lora/` | Low-rank adapters: `mod.rs` (`LoraConfig` and the factor math), `layers.rs` (`LoraLinear`, `LoraConv2d`), `adapters.rs` (`LoraAdapters` for the layers of an existing model), `target.rs` (`LoraTarget`: which layers), `file.rs` (`LoraFile`: the adapter alone as a `.folo` file) |
| `src/copy.rs` | `copy_each`: many tensor copies at once (loading weights, optimizer state and EMAs), in parallel for 1 MiB or more of disjoint host tensors and through shared uploads for device tensors |
| `src/test_device.rs` | A device whose buffers are host storages, for unit tests of device transfers |
| `src/io/` | `.folo` files: `safetensors.rs` (the container), `payload.rs` (tensor bytes on their way into a file: device tensors read back in batches, host tensors without a copy into the crate's own files and buffers), `lut/` (`mod.rs`, `fast.rs` (checks before a load and direct expansion to `F32` or `F16`), `avx2.rs` (its vector loops), `pack.rs`, `fit.rs` (codebooks, scales and codes), `fit_tests.rs`, `tests.rs`: validate, decode, and pack [packed detector weights](../../docs/FORMAT.md#packed-detector-weights)), `meta.rs` (detection `__metadata__`, `ModelConfig`, `scale_row`; tests in `meta/tests.rs`), `task.rs` (`TaskKind`, `CustomMetadata`, `FileMetadata` for `folo.task`), `file.rs` (`FoloFile`, `ModelFile`, loading rules, tensor-preserving header edits for [calibration tables](../../docs/FORMAT.md#detector-calibration-tables)), `checkpoint.rs` (training state), `checksum.rs` (writes the [checksums of a checkpoint](../../docs/FORMAT.md#checksum-of-a-checkpoint) and compares them on resume, before an export and when a new run starts), `export.rs` (Conv+BN fusion, `F16` export), `soup/` (`mod.rs`, `tests.rs`: model soup weighted linear averaging of `.folo` checkpoints/weights, tensors in parallel), `replace.rs` (`rename_over`), `publish.rs` (`publish_new`: a finished file moved to a name only while it is free) |
| `src/error.rs` | `Error` and `Result` |
| `tests/modules.rs` | Layers and `Module`: names, modes, gradient checks, hand-computed BatchNorm values, fusion |
| `tests/common/mod.rs` | Shared test fixtures, tensor assertions, gradient checks, world `.folo` round-trip and GPU helpers used across all `tests/` suites |
| `tests/world_layers.rs` | World-model layers (finite-difference grad checks, zero-init identities, `KvCache` causal/branching & transactional error paths, `StandardGroups` norm grouping, `checkpoint_module` incl. BatchNorm replay, GPU parity + AMP + `ForwardPlans::run_many` causal/2-D replay, and `FoloFile` `TaskKind::World` round-trip) |
| `tests/frontier_layers.rs` | `sinkhorn_birkhoff`, `ManifoldHyperConnect`, `DiffMultiHeadAttention`, and `LoopedStepModulator`: Birkhoff doubly stochastic & spectral-norm invariants, multi-layer norm preservation, finite-difference grad checks, step-0 identities, determinism, `StandardGroups` grouping, and GPU parity / AMP |
| `tests/optim/` | `main.rs` + topic files (`step.rs`, `grads.rs`, `muon.rs`, `normuon.rs`, `ema.rs`, `sched_math.rs`): optimizers, groups, accumulation, clipping (including AGC), schedule application & math, MuSGD/orthogonalisation, NorMuon & Cautious MuSGD, and EMA against hand-computed values |
| `tests/folo_io/` | `main.rs` + topic files (`format.rs`, `checkpoint.rs`, `musgd_resume.rs`, `parallel.rs`, `world_format.rs`): `.folo` files, safetensors compatibility both ways, loading rules, export, checkpoint resume, the same loads on one and several threads, and non-detection `folo.task` files |
| `tests/lora/` | `layers.rs` (gradient checks, merging), `adapters.rs` (the same training steps as the layers), `file.rs` (adapter files and their errors), `checkpoint.rs` (`lora.*` in checkpoints) |
| `tests/gpu/` | `lora.rs`: LoRA layers, adapters and their EMA against the CPU; `main.rs`: modules, optimizer state and EMAs moved between devices, the fused BatchNorm and Conv paths on the GPU; `muon.rs`: MuSGD's fused Muon step; `optim.rs`: multi-group and heterogeneous-LLRD coalesced GPU optimizer steps, single-pass AMP unscale+clip, EMA parity, and cross-group alias fallback; `checkpoint.rs`: a GPU run's checkpoint has the CPU file's bytes and resumes exactly |
| `benches/nn.rs` | Nano DiT conditioning projections, BatchNorm train forward + backward, optimizer and EMA steps, `.folo` save / load |
| `benches/norm_optim.rs` | CPU BatchNorm, LayerNorm, RmsNorm and GroupNorm forward / backward and SGD, AdamW and MuSGD steps at folo-n's shapes; public API only, so it also builds on older commits |
| `benches/optim_quant.rs` | CPU work around the gradients (accumulate, clip, AGC, optimizer steps, EMA), `Linear` forward / backward, and Conv+BN fusion, `F16` export, LUT packing and orthogonal init of a finished model; public API only |
| `benches/checkpoint_io.rs` | Checkpoint save, load, resume, soup and `F16` export at a folo2-l-like size, on the CPU and the GPU; public API only |
| `benches/packed_load.rs` | Open packed detector files and load them strictly into preallocated CPU F32 tensors; without files, generated weights at every packed bit width |
| `benches/dense_load.rs` | Strictly load already opened dense detector files into preallocated CPU F32 and F16 tensors |
| `benches/train_step.rs` | One CPU training step of a folo-n-sized network |
| `benches/host_overhead.rs` | Host time, allocations and peak device memory per layer, on a device that computes nothing |

## Start here

1. `Module` and `Forward` in `src/module.rs`: every layer and the whole detector (`FoloModel`) implement `Module`,
   whose names come from `visit_tensors` and `visit_children`. Only one-tensor-in, one-tensor-out layers implement
   `Forward`: `Concat` and `FoloModel` (whose `forward` returns a `HeadOutput`) do not, so they cannot go in a
   `Sequential`.
2. `ConvBnAct` in `src/layers/conv_bn_act.rs`: the block the detector is made of, and how its forward picks a path
   (fused, train, eval).
3. `StandardGroups` and the `Optimizer` trait in `src/optim/mod.rs`, then `Sgd` in `src/optim/sgd.rs`.
4. `GradAccumulator` in `src/optim/grads.rs` and `LrSchedule` in `src/sched.rs`: what one training step does around
   the optimizer.
5. `ModelFile` in `src/io/file.rs`, then `save_checkpoint` in `src/io/checkpoint.rs`: how weights and training
   state are stored.

## Common changes

| To do this | Touch these files |
|---|---|
| Add a layer | A file in `src/layers/` (a small one can go in `simple.rs`); `mod` and `pub use` in `src/layers/mod.rs`; the re-export in `src/lib.rs`; `impl Module` (an empty impl for a layer without tensors, as `MaxPool2d`) and, for a one-input layer, `impl Forward`; tests in `tests/modules.rs`; the Layers table in `docs/NN.md` |
| Add an optimizer | A file in `src/optim/` implementing `Optimizer`; a variant of `OptimKind` and its `as_str` in `src/optim/mod.rs`; its state tensor names in `src/io/checkpoint.rs`; tests in `tests/optim/`, `tests/folo_io/` (resume), `tests/gpu/main.rs`, and `crates/folo-cli/tests/studio_cli.rs`. To make training use it: `OptimizerChoice` and `ResolvedOptim` in `crates/folo-vision/src/train/config/mod.rs`, the constructor match in `crates/folo-vision/src/train/setup.rs`, `Optimizer` and `ResolvedOptimizer` in `crates/folo-api/src/runs.rs`, `OptimizerArg` in `crates/folo-cli/src/cli.rs` and its match in `config_of` (`crates/folo-cli/src/train/config.rs`), the `config.optimizer` match in `train_command` (`crates/folo-server/src/cli.rs`). Studio: `Optimizer` and `ResolvedTrain` in `apps/studio/src/lib/api/types.ts`, `OPTIMIZER` in `apps/studio/src/routes/run/runModel.ts`, the option lists in `apps/studio/src/routes/runnew/draft.ts` and `TrainingSection.tsx`. Desktop's exhaustive matches: `Label for Optimizer` in `apps/desktop/src/api/mod.rs`, `resolve` in `apps/desktop/src/api/mock/training.rs` (also on `OptimKind`), `apps/desktop/src/screens/runs/mod.rs` and `compare_data.rs`, `apps/desktop/src/overlays/new_run.rs`, and `OPTIMIZERS` in `apps/desktop/src/app/forms.rs`. Docs: MODEL.md §8.2, FORMAT.md (`folo.optim`), API.md |
| Change the LR schedule | `src/sched.rs`; `tests/optim/`; MODEL.md §8.4 and FORMAT.md (`folo.sched`) |
| Change `.folo` metadata or the loading rules | `src/io/meta.rs`, `src/io/task.rs`, or `src/io/file.rs`; `tests/folo_io/`; FORMAT.md |

## Tests and benchmarks

```sh
cargo test -p folo-nn                       # unit tests, doctests and tests/
cargo test -p folo-nn --test gpu            # the GPU tests only
cargo bench -p folo-nn --bench nn
cargo bench -p folo-nn --bench nn -- conditioning  # first three calls after a weight update
cargo bench -p folo-nn --bench norm_optim   # -- bn, -- musgd, ... for the cases whose name contains it
cargo bench -p folo-nn --bench optim_quant  # -- cautious, -- "lut pack", ... for the cases whose name contains it
cargo bench -p folo-nn --bench checkpoint_io  # -- "gpu resume", -- soup, ... for the cases whose name contains it
cargo bench -p folo-nn --bench packed_load -- folo-n.folo folo-s.folo  # without files: generated weights
cargo bench -p folo-nn --bench dense_load -- model-f32.folo model-f16.folo
cargo bench -p folo-nn --bench train_step   # -- --steps N, or -- --loop for a profiler
cargo bench -p folo-nn --bench host_overhead  # -- linear for the cases whose name contains `linear`
```

`checkpoint_io` holds a 28.2M-parameter model, its EMA and AdamW state, and a 452 MB file in `FOLO_TEST_TMP`
(`FOLO_BENCH_FILE` names one to keep between runs). `write memory` is a save into a caller's writer, without the disk.
The disk cases, `write file` and `durable` (with `fsync`), run only when named.

`packed_load` reopens each file for three warm-ups and 31 measured loads (`FOLO_BENCH_LOADS`), then times loads from
the open file alone. It reports median and p90 latency and hashes the F32 output bits after timing. The target tensors
are allocated once from the logical file shapes, so the measurement excludes detector construction and Conv+BN fusion.

`dense_load` uses the same sample counts and opens each file once before timing. It reports F32 destination
times for both file types and also measures F16 destinations for F16 files. The output hash covers the
destination bytes after the final load.

`tests/gpu/` needs a hardware GPU adapter (Vulkan, DX12 or Metal) and skips with a note without one;
`FOLO_GPU_TEST_SOFTWARE=1` runs it on a software adapter. `tests/optim/normuon.rs` includes one `#[ignore]` manual
convergence A/B benchmark (`normuon_cautious_convergence_ab_benchmark`).

## Further reading

- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [NN.md](../../docs/NN.md): the overview of this crate.
- [MODEL.md](../../docs/MODEL.md) §2, §8 and [FORMAT.md](../../docs/FORMAT.md): the specs.
- Neighbours: [folo-core](../folo-core/README.md) below, [folo-gpu](../folo-gpu/README.md) for the GPU kernels,
  [folo-vision](../folo-vision/README.md) above.
