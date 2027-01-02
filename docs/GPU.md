# folo-gpu: GPU compute on wgpu

`crates/folo-gpu` is FOLO's GPU layer. It runs on [wgpu](https://wgpu.rs) 30: Vulkan, DX12 and Metal natively,
WebGPU in the browser (through folo-wasm, see [In the browser](#in-the-browser) and docs/WASM.md). It implements folo-core's `Backend` trait, so folo-core tensors train and infer on
the GPU (see [folo-core backend](#folo-core-backend)).

```
GpuBackend (backend/)          folo-core's Backend: Storage::Device(GpuStorage) for every dtype, views → kernels
GpuTensor (tensor.rs)          standalone shape + dtype + pooled buffer handle for kernel-level work
   │
kernels/* (kernels/mod.rs)     one Rust entry point per WGSL kernel; raw wgpu::Buffer + explicit sizes
   │
GpuContext (context/)          adapter, device, queue, buffer pool, pipeline cache, command batch
```

The kernel layer sees neither a `GpuTensor` nor a folo-core tensor: both front ends call it with raw buffers.

## Device: `GpuContext`

- **Adapter selection.** FOLO ranks adapters by type (discrete > integrated > virtual > other > CPU), then
  prefers Vulkan, Metal or WebGPU over DX12. `PowerPreference::LowPower` swaps discrete and integrated.
  On Windows, default selection checks Vulkan first. If it finds a discrete GPU, no DX12 adapter can outrank
  it, so FOLO avoids creating D3D12 devices just to query their capabilities. Otherwise it checks the remaining
  backends on the same instance. Explicit adapter or backend settings and non-default power preferences keep
  the full search over the requested backends. `folo doctor` still lists every visible adapter in the same order.
  On the RTX 4080 SUPER, Vulkan SGEMM is ~20% faster than DX12 with FXC: 31 vs 25 TFLOPS at 4096,
  and DX12 also lacks `shader-f16`.
  - `FOLO_GPU_ADAPTER=<index | name substring>` picks an adapter. A number selects an index
    (`FOLO_GPU_ADAPTER=1`). Text matches part of the name, ignoring ASCII case (`FOLO_GPU_ADAPTER=RTX`).
    The picked adapter is `gpu:0` everywhere, and the other hardware GPUs follow it as `gpu:1`, `gpu:2`, ...
  - A software adapter (llvmpipe, WARP) runs on the CPU, usually much slower than FOLO's own CPU kernels. When there is
    no other adapter, `device: auto` therefore uses the CPU. `gpu` still uses the software adapter, and so does `auto`
    when `FOLO_GPU_ADAPTER` picks it. On a machine that also has a GPU, `gpu:0` is then the software
    adapter. `/api/system` still lists only the GPUs, so its first entry is not `gpu:0`. With `--device gpu`, FOLO notes
    that it runs on a software adapter, unless `FOLO_GPU_ADAPTER` picked it. `folo serve` and `folo mcp` write this to
    their log at the first use.
  - `FOLO_GPU_BACKEND=vulkan,dx12,metal,webgpu` restricts the backends.
  - [`FOLO_GPU_LOW_MEMORY=1`](#lower-gpu-memory-use) asks wgpu to favor lower memory use.
  - `FOLO_GPU_NO_F16=1` turns the f16 kernels off even when the adapter supports them.
  - `FOLO_GPU_TENSOR_CORES=0` keeps the f16 GEMMs and convolutions off the GPU's tensor cores, and `1` (or
    `folo_gpu::request_tensor_cores()`, the CLI's `--tensor-cores`) asks for them where they are not on by default;
    see [Tensor cores](#tensor-cores-cooperative-matrices).
- **Features and limits.** `shader-f16` is requested when the adapter has it, and native adapters also request
  `SUBGROUP` (plus `SUBGROUP_BARRIER` for tensor cores) when supported. When `kernels::use_subgroups(ctx)` is true
  (native adapters with `SUBGROUP` and reported subgroup width `(32, 32)`; always `false` on `wasm32` / browser
  WebGPU), row reductions (`reduce_rows`, `arg_reduce_rows`), softmax (`softmax`, `softmax_backward`), normalization
  (`layer_norm`, `norm_res_fwd`, `norm_res_train_fwd`, `norm_res_bwd_dx`, `norm_bwd_one_pass`, `norm_planes_{fwd,bwd}`, `group_norm`, `adagn_act`, BatchNorm), depthwise weight gradients (`conv2d_depthwise_grad`), partial
  weight-gradient slab reductions (`conv2d_wgrad_reduce`), detection loss and suppression reductions (`det_bce_fwd`,
  `det_combine`, `det_aux_reduce`, `peak_suppress`), and gradient-norm reductions (`norm_partials_many`,
  `norm_scaled_{part,clip}`) use 1-barrier 32-wide subgroup reductions (`unscale_check_and_norm_many` uses 2-barrier
  32-wide subgroup reductions — peak magnitude then scaled squared sum — emitting at most one `lid == 0` `atomicOr` per
  non-finite workgroup; `gemm_thin` uses a barrier-free 32-wide `subgroupAdd` reduction along `K` with a
  256-byte shared-memory tree fallback; `topk` uses 2-barrier 32-wide subgroup reductions for tiny `k ≤ 2` selection
  passes and 1-barrier `subgroupInclusiveAdd` scans + `workgroupUniformLoad` broadcast in `topk_radix` / `topk_split`
  / `topk_merge`; 2-barrier portable shared-memory trees + `workgroupUniformLoad` otherwise), and `unscale_check` /
  `unscale_check_many` coalesce overflow flags with `subgroupAny` and no workgroup barrier (direct per-element `atomicOr` otherwise). The
  device asks for the adapter's
  full limits: the largest storage buffers and bindings, and all the workgroup memory (48 KiB on NVIDIA Vulkan).
  Adapters with fewer than 4 storage buffers per stage, less than 16 KiB of workgroup memory or fewer than 256
  invocations per workgroup are rejected.
- **`folo doctor`.** `GpuContext::enumerate()` lists every adapter as an `AdapterSummary` (name, backend, type,
  driver, `shader-f16`, tensor cores, key limits, subgroup size); `ctx.summary()` describes the one in use and
  `ctx.tensor_cores_status()` says whether its tensor cores are on (or why not).
- **Shared context.** `GpuContext::shared()` is a process-wide context created once from the environment. Tests
  and the folo-core backend (`folo_gpu::init()`) use it.
- **Errors.** Validation and out-of-memory errors are captured, not panicked on. Uncaptured validation/internal errors
  are returned by `sync()` and readbacks as `GpuError::Wgpu`, while `wgpu::Error::OutOfMemory` is classified as
  `GpuError::OutOfMemory` (recognised on `folo_core::Error` via `folo_gpu::is_out_of_memory`). Every fresh
  pool-miss, cached-anchor, and staging driver buffer allocation runs inside a synchronous native
  `ErrorFilter::OutOfMemory` scope (zero overhead on pool hits): on OOM, the invalid handle is dropped immediately,
  `release_memory()` reclaims all idle caches, and the allocation retries once before returning `GpuError::OutOfMemory`
  with live/pooled/dedicated VRAM diagnostics; forward-plan intermediate and uniform buffer allocations are also
  OOM-scoped and cleanly skip plan caching on OOM without invalidating existing caches. A kernel that fails to compile
  returns an error
  from the call that needed it.
  On a driver reset, FOLO catches panics from `Device::poll` and reports `GpuError::DeviceLost`. Calling
  `GpuContext::destroy_device()` records the loss before asking wgpu to destroy the device. All clones see the
  first recorded reason via `lost_reason()`. New submissions discard their commands and any outstanding
  profiling labels, including during plan replay. Later waits and attempts to collect pending readbacks fail even if
  the mapping succeeded before destruction. A callback using a mapped FOLO read or upload can request
  destruction through another clone. FOLO keeps the bytes valid while any mapped view is in use. It defers
  teardown until mapped views, queue writes, submissions and callbacks driven by FOLO polls have finished.
  New writes fail after loss, even when a callback requested destruction during a flush. Destruction itself never
  polls the device. On native targets, `ctx.sync()` after teardown drains callbacks for work already submitted
  before returning the loss. In folo-core, `folo_gpu::is_device_lost` recognises the backend error.

### Buffer pool

`ctx.alloc(bytes)` rounds the request up to a size class and takes the oldest free buffer of that class (the one
the pool created first), falling back on an exact-class miss to the next quarter-step bucket above it when
`class >= 1 KiB` (at most 25% above the requested size class; safe because every FOLO WGSL kernel takes explicit logical sizes in `Params`
and never calls `arrayLength`, and `GpuBuffer::size()` / pool counters record the buffer's actual allocated size
class so live/cached/VRAM accounting stays exact), or creates a new buffer (the free-list, lent-count, and
retired-buffer maps in `pool.rs` use `FxHash` to keep allocation-path hashing cheap). Size classes are quarter steps
between powers of two, with a 256-byte floor (…, 1 MiB, 1.25 MiB, 1.5 MiB, 1.75 MiB, 2 MiB, …), so at most 25% of a
buffer is slack. A dropped `GpuBuffer` goes back to its actual size class's free list.

Oldest first makes the choice depend only on which buffers are free, not on the order they came back in. A training
step frees its tensors in another order than it allocated them (autograd's traversal, gradients in a hash map), and
with the most recently freed buffer handed out the same request got a different buffer every step, so most of the
step's bind groups missed the cache (below). Now the free set at the start of every step is the same, so every
request gets the same buffer as in the step before, as long as the program allocates and frees the same way.

The pool bounds **total held bytes (`live + cached`)** by `target_held = max(M, H, min(need, 1.5·H))`, where `M` is
the configured floor (2 GiB), `H` is the live high-water mark, and `need` is the working-set need of recent requests;
the idle free-list cap is therefore `target_held.saturating_sub(live)` (and further capped by
`soft_limit.saturating_sub(live)` when a VRAM soft limit is active). Subtracting `live` keeps `live + cached ≤
max(M, 1.5·H)` at any time instead of retaining an extra `H` of idle buffers on top of `H` live bytes, while still
allowing a training step whose working set exceeds 2 GiB to reuse its buffers on the next step (as PyTorch's caching
allocator does), as long as the step requests its size classes within two windows (below) and its need fits within
`1.5·H` (a folo-n step: about 1300 requests, need `1.2×` `H`); 1-bucket-up reuse further absorbs staggered adjacent
classes without extra allocations. The need is the sum over size classes of the class size
times the most buffers of that class lent out at once, over the last two windows of 4096 requests (about three
folo-n training steps): what the pool must hold to serve them without creating a buffer. It is more than the live
high-water mark when classes peak at different times (a folo-n b16 f32 step: 4.1 GiB for 3.4 GiB live), and capping
only at `H` evicted and recreated buffers every step (wgpu zero-fills a new buffer, costing GPU time as well as bind
groups). Classes no longer requested (after validation, a last partial batch) leave the need after two windows, and
the pool tracks the peak live bytes across the same two-window horizon: once a transient spike ages past two windows,
each subsequent window rollover smoothly halves `H` toward `max(live, recent_window_peak)` and immediately evicts
excess idle buffers, so one-off spikes (validation, larger batches, Self-Forcing rollouts) decay back to steady state
without thrashing regular training steps. The cap is enforced on every free, on every allocation miss (before the new
buffer is created) and when a need window rolls over; what does not fit is evicted, least recently freed first.
`trim_pool()` empties the lists, `ctx.trim_pool_to_budget(max_idle_bytes)` evicts least-recently-returned idle buffers
down to `max_idle_bytes` while sweeping only retired buffer IDs from the bind-group and forward-plan caches (fast-pathing
without locking when already within budget), `ctx.dynamic_shape_pool_budget()` computes a safe idle-pool budget for
dynamic-shape workloads such as multi-scale training (`75%` of remaining headroom below `soft_limit_bytes` after live
allocations and pinned forward plans, or `max(max_cached_bytes, peak_live_bytes)` when dedicated VRAM is unknown), and
`pool_stats()` reports hits, misses and bytes. With a fixed 2 GiB cap that
dropped the buffer being returned, batch-16 training thrashed the driver allocator (171 GB allocated in one
benchmark run, batch-1 inference after it 3.5x slower). `PoolStats::peak_live_bytes` is the largest `live_bytes`
seen, PyTorch's `max_memory_allocated` counterpart (in size-class bytes), `peak_held_bytes` the largest live plus
cached bytes (the device memory the pool held) and `need_bytes` the current need; `ctx.peak_memory()` snapshots
live/cached/peak watermarks (`PeakMemory`), `ctx.reset_peak_memory()` restarts the peaks, and
`ctx.take_peak_memory()` captures and resets them atomically under one pool lock. `ctx.device_memory()` returns
`(allocated, reserved)` bytes from wgpu's allocator (the live allocations, and the memory blocks they are carved
from, which is what the driver has given the process), or `None` where wgpu cannot report it.

For capacity planning, auto-batch sizing, and OOM diagnostics (`memory_budget.rs`), `ctx.memory_budget()` pairs the
adapter's `MemoryLimits` (`wgpu::Limits::max_buffer_size`, `max_storage_buffer_binding_size`, and dedicated VRAM when
known) with a live `MemoryUsage` snapshot across the pool, plan-exclusive allocations (disjoint from the pool), anchor
cache, upload staging, uniform chunks, and wgpu's aggregate allocator report (note that `wgpu::AllocatorReport` sums
all memory blocks without per-heap flags). `MemoryBudget::estimate_headroom(bytes, AllocationKind)` (or
`ctx.estimate_headroom`) reports the aligned allocation size, remaining VRAM (with and without cache reclaim),
whether cache reclaim/eviction is needed, and the exact `HeadroomBlocker` (`ExceedsStorageBindingLimit`,
`ExceedsMaxBufferSize`, or `ExceedsDeviceMemory`); `MemoryBudget::estimate_max_batch` computes the largest batch
that fits both remaining VRAM (with an optional safety reserve via `with_reserve_bytes` / `with_reserve_fraction`)
and the aligned per-buffer storage limit. Oversized `alloc`, `stage`, `upload_with`, and cached-anchor requests fail
with `GpuError::Limit` before touching the device or invoking `upload_with`'s fill callback, naming the exceeded limit,
pool live/cached/peak watermarks, and estimated free VRAM.

For low-overhead live diagnostics and proactive VRAM exhaustion defense, `BufferPool` mirrors its live, cached-idle, and
peak-live byte counts to lock-free atomics readable via `ctx.vram_stats()` (`VramStats`: `live_bytes`, `pooled_bytes`,
`peak_live_bytes`, `dedicated_bytes`, `soft_limit_bytes`, `pressure_trims`). On adapters with known dedicated VRAM, the
pool automatically applies a soft high-water limit (`~87.5%` of dedicated VRAM by default, overridable via
`ctx.set_vram_soft_limit(Option<u64>)` or `FOLO_GPU_VRAM_SOFT_LIMIT_MB`): pool hits pay zero extra checks, while any
pool miss whose `live_bytes + pooled_bytes + class` would cross the soft limit proactively evicts idle pool buckets,
sweeps retired bind groups, and submits/polls so the driver reclaims blocks **without** touching live tensors or
evicting cached `ForwardPlans`. Only if a fresh driver allocation still hits `wgpu::Error::OutOfMemory` does Tier-2
recovery run `ctx.release_memory()` and retry once before returning `GpuError::OutOfMemory`.

The high-water mark is what lets a training loop keep its working set, and it is also why a long-lived process must
give the pool back between jobs: after a run the free lists hold up to the run's peak (about 7 GB for a folo-n
fine-tune at 640 px, batch 16, report 3's X1), which other processes on the GPU then page around (a CLI run beside
an idle `folo serve` took 2.5–4× longer per epoch). `ctx.release_memory()` drops every cached buffer, lowers the
cap back to the live bytes (`trim_pool()`), submits the open batch and waits for the GPU, so wgpu frees the memory
now rather than at its next submission; it returns the bytes released. `folo serve` and `folo mcp` call it when a
training run ends (before the run is reported finished) and after 30 s without inference, and drop their cached
predictors after 5 minutes idle (docs/API.md, `gpu_pool`). Buffers in use are untouched, and a dropped buffer that
encoded work still reads is freed only once that work is done.

Reusing a buffer while earlier, unsubmitted work still reads it is safe. All work runs on one queue in encoding
order, and wgpu puts barriers between dispatches that touch the same buffer. The one exception is
`Queue::write_buffer`, which runs before the next submission's commands. That is why every upload first submits
the open batch.

### Lower GPU memory use

For a small batch or a shared GPU, try `FOLO_GPU_LOW_MEMORY=1` before creating
the first GPU context. For example, on Linux run

```sh
FOLO_GPU_LOW_MEMORY=1 folo predict --model folo-s --device gpu:0 image.jpg
```

This requests wgpu's `MemoryUsage` policy for each new device. Leave the variable
unset or set it to `0` to keep the default, whose blocks can grow larger. Restart a running
service to change the policy of its shared device. Backends can ignore the hint.

On Vulkan, smaller backing allocations can reduce unused space around tensors.
FOLO still uses the same weights, precision, kernels, buffer pool and soft limit.
The hint sets no hard cap. A larger batch can require more allocations, so
measure peak device memory and latency on your workload.

On a Google Colab Tesla T4 the hint lowered peak GPU process memory in all
eight cases below, against an earlier default that started with 128 MiB blocks. Nano at batch one in FP32 saved 128 MiB. Small saved
232 MiB. All paired detection counts and fingerprints matched. The largest
relative change in median latency was a 1.0% increase for Nano in FP16
at batch one.

| Model | Precision | Batch | Default MiB | Low memory MiB | Default ms/batch | Low memory ms/batch |
|---|---|---:|---:|---:|---:|---:|
| Nano | FP32 | 1 | 203 | 75 | 5.024 | 5.027 |
| Small | FP32 | 1 | 466 | 234 | 12.331 | 12.261 |
| Nano | FP16 | 1 | 206 | 78 | 3.749 | 3.788 |
| Small | FP16 | 1 | 212 | 156 | 6.143 | 6.131 |
| Nano | FP32 | 8 | 460 | 436 | 33.333 | 33.285 |
| Small | FP32 | 8 | 978 | 858 | 83.601 | 83.385 |
| Nano | FP16 | 8 | 462 | 214 | 13.810 | 13.798 |
| Small | FP16 | 8 | 724 | 484 | 29.857 | 29.816 |

We compared both wgpu policies in the same experimental binary, built
from tree `123bd4729` with a device allocation selector. It predates the
final CPU snapshot and GPU autocast changes. We used the [published
detectors and the same 64 COCO images](notes/colab-detection.md#what-a-prediction-costs)
at square 640, with Vulkan, driver 580.82.07 and tensor cores enabled
for eligible FP16 operations. The predictor used SEBF, DFL-Rank, IoU 0.78,
confidence 0.25 and at most 300 detections.

We sampled process memory with NVML about every 10 ms, taking the higher
peak from two fresh processes running 16 calls each. Sampling may miss
brief spikes. The separate timing runs measured decoded RGB to host boxes,
with device synchronization. Batch one used 24 warm-ups and eight rounds
of 64 timed calls per policy. Batch eight used 10 warm-ups and eight rounds
of 24. The order alternated each round. The table gives pooled medians.
After timing we hashed the counts, classes and F32 bits of every returned
score and coordinate. To compare policies on another device, run the
[trained GPU benchmark](../crates/folo-vision/benches/gpu_trained.rs)
in separate processes with `FOLO_GPU_LOW_MEMORY=0` and `1`, and monitor
GPU process memory externally. The benchmark's default prediction
settings differ from this experiment.

### Command batching

Kernels never submit. Each call encodes a dispatch into one long-lived compute pass of an open command encoder,
deduplicating consecutive `set_pipeline` calls by `pipeline_id` (`last_pipeline`, reset whenever a pass closes or
submits — in both normal `dispatch` and frozen forward-plan replays).
The batch is submitted when:

- for eager dispatches, the batch's dispatch limit is reached: 16 after the device was idle (a wait), doubling with every submission up
  to the flush interval of 64 (`ctx.set_flush_interval(n)`, 1 to 1024, or `FOLO_GPU_FLUSH_EVERY=n` for contexts
  created afterwards), so the GPU starts on the head of a pass while the host still encodes the rest (a
  synchronised batch-1 forward otherwise spent a third of its latency encoding before the GPU had anything to do); forward-plan replays
  grow their batches by the same rule;
- an upload or readback needs ordering;
- you call `ctx.flush()` (submit without waiting) or `ctx.sync()` (submit, wait, report errors).

After uploading detector weights on a native GPU, the inference loader calls `ctx.submit_uploads()`.
The queue starts the transfers without waiting for a forward pass. This lets the driver reclaim staging
buffers even if the application repeatedly opens and drops detectors without running them. The call leaves
the open compute batch in place.

A forward pass is a handful of submissions. Each dispatch's parameters take a 256-byte slot in a
64 KiB uniform arena, which is written once per submission. `ctx.work_stats()` counts dispatches, submissions and
bind groups created (the backend benchmark prints them per pass).

**Submission threads** (`context/submit.rs`, native only). wgpu records a compute pass as a list and encodes it in
`CommandEncoder::finish()`, so recording a dispatch costs about 0.25 µs while validating, tracking and encoding it
costs about 3 µs and submitting it another 1.3 µs (four storage buffers, 64 dispatches per submission). A batch that
fills up while the caller still has work to encode is therefore handed to two threads per context (one on a
machine with two logical processors, none with one), and the caller encodes the next batch. They start with the
first full batch. Their rules:

- `finish()` needs no order, so batches are finished side by side. Writing a batch's parameter blocks and submitting
  it is strictly first in, first out, one batch at a time, and batches are queued under the batch lock, so the queue
  sees the stream order it always saw.
- Every other path to the queue first waits for the batches handed over before it: `flush()`, `sync()`, `write()`,
  readbacks, `submit_uploads()`, `release_memory()`, `ctx.queue()` and dropping the last context, also from a
  callback. A batch counts as submitted once the callbacks that its submission runs are through. `flush()`, `sync()`, `write()` and readbacks also
  encode and submit the open, partly filled batch, on the calling thread. `ctx.queue()` and `submit_uploads()` leave
  it open.
- Code that keeps a clone of `ctx.queue()` must call `ctx.queue()` or `ctx.flush()` again after encoding more GPU work
  and before it uses the clone's `write_buffer` or `submit`, or its own work can overtake a queued batch.
- Two writes skip the wait, because they fill a buffer made just before that no queued batch can use: the anchor table
  of `cached_anchors` and the parameter buffer of `freeze` (forward plans too).
- A caller that waits finishes and submits queued batches itself, and at most 8 batches wait, so threads the system
  does not schedule cost nothing but their head start.
- A staging buffer dropped after its upload is mapped again only behind the batch that copies from it.
- Callbacks of submitted work (`on_submitted_work_done`, `map_async`) can run on a submission thread. They may use
  `ctx.queue()` and `destroy_device()`, but as in any callback of a submission not encode, flush or sync on the same
  context. If encoding or submitting a queued batch panics (a callback included), later calls report `DeviceLost`.
  Without the threads, such a panic reaches the caller.
- Profiled contexts and the browser submit on the calling thread. `ctx.set_submit_threads(false)`, or
  `FOLO_GPU_NO_SUBMIT_THREADS=1` for contexts created afterwards, does the same for A/B runs.

Measured against `main` (1abfdd5ba) on an RTX 4080 SUPER and an i7-14700KF: separate processes, four alternated runs,
medians in ms. Other jobs loaded the GPU and the CPU at times, so the last column gives the spread of the change of
"GPU done" over the four runs. "Encoded" is when the caller has made its last call, "on the queue" when a `flush()`
after it returns, "GPU done" when a `sync()` does. Replays and `predict` include the new submission rule of forward
plans (see there).

| Work | Dispatches | Encoded | On the queue | GPU done | Change, four runs |
|---|---|---|---|---|---|
| eager, 116 small ops | 116 | 0.598 → 0.264 | 0.641 → 0.522 | 0.700 → 0.596 (−13%) | −22 to +29% |
| eager, 1024 small ops | 1024 | 5.05 → 2.15 | 5.13 → 2.41 | 5.19 → 2.48 (−52%) | −54 to −6% |
| frozen replay | 117 | 0.009 → 0.021 | 0.266 → 0.226 | 0.418 → 0.309 (−26%) | −29 to −25% |
| frozen replay | 1024 | 2.41 → 0.66 | 2.41 → 1.10 | 2.99 → 1.43 (−53%) | −53 to −46% |
| folo-n `predict` b1, f32 | 138 | – | – | 1.83 → 1.57 (−15%) | −24 to +8% |
| folo-n `predict` b1, f16 tensor cores | 138 | – | – | 1.78 → 1.50 (−17%) | −21 to +4% |
| folo-n eager forward b1, f32 | 128 | 0.84 → 0.38 | 0.93 → 0.62 | 1.33 → 1.14 (−11%) | −36 to −10% |
| folo-n eager forward b1, f16 tensor cores | 128 | 1.09 → 0.45 | 1.22 → 0.85 | 1.86 → 1.29 (−31%) | −54 to +21% |
| folo-n eager forward b16, f32 | 119 | 1.37 → 0.53 | 1.47 → 0.88 | 7.85 → 7.84 (0%) | −10 to +2% |
| folo-n eager forward b16, f16 tensor cores | 119 | 1.34 → 0.56 | 1.45 → 0.94 | 6.48 → 6.68 (+2%) | +2 to +16% |
| folo-n training step b1 at 320, f32 | 721 | 9.9 → 4.4 | 10.3 → 4.9 | 10.4 → 5.5 (−46%) | −50 to −45% |
| folo-n training step b1 at 320, AMP | 754 | 12.1 → 6.5 | 12.3 → 6.8 | 12.3 → 6.8 (−47%) | −53 to −28% |
| folo-n training step b1 at 640, f32 | 761 | 10.4 → 5.2 | 11.0 → 5.9 | 11.7 → 7.3 (−38%) | −43 to −24% |
| folo-n training step b1 at 640, AMP | 794 | 13.3 → 8.1 | 13.5 → 8.4 | 13.5 → 8.5 (−39%) | −42 to −29% |
| folo-n training step b16 at 640, f32 | 824 | 20.2 → 15.9 | 20.9 → 16.5 | 43.0 → 42.8 (−1%) | −8 to 0% |
| folo-n training step b16 at 640, AMP | 857 | 35.6 → 34.9 | 35.9 → 35.2 | 35.9 → 35.3 (−2%) | −2 to +23% |

The folo-n rows come from scratch programs outside the repository. The other rows are `cargo bench -p folo-gpu --bench
runtime`, built once per commit; on one commit it compares the threads on and off in one process.

Work that keeps the GPU busy (batch 16) gets no faster: the threads only free the calling thread, and the eager b16
tensor-core forward was 1–2% slower with them in each of five in-process pairs. `predict` b1 gains from the submission
rule of forward plans, not from the threads: in four in-process pairs each, turning them on changed it by −2 to +5% in
f32 and made it 2–3% slower on tensor cores. An AMP step reads the gradient norm back, so its caller waits for the GPU either way. The second
thread is worth it for long passes: with one, 1024 eager ops were on the queue 44% earlier than without threads, with
two 57%. Passing parameters as immediates or through a mapped ring instead of the uniform arena saved 6–9% of the
caller's time and nothing on a busy GPU, so neither was kept. A pool hit costs about 0.1 µs per allocation and drop
(also in the bench), so the pool is not a bottleneck.

**Waiting.** A wait for the GPU (`sync()`, a readback) first polls the device without blocking, for up to 2 ms
(`ctx.set_wait_spin(d)`, or `FOLO_GPU_WAIT_SPIN_US=n` for contexts created afterwards; 0 blocks at once), and
only then blocks in the driver. Readbacks wait only for their own `wgpu::SubmissionIndex` (`PollType::Wait {
submission_index, timeout: None }`) and stop spinning as soon as their map callback fires (taking a zero-poll fast
path if already mapped), so collecting an earlier deferred readback never stalls on newer queued GPU work. `ctx.work_stats()` counts the waits that ended while polling (`spin_waits`) and
those that blocked (`blocked_waits`: no spin, or the GPU was still busy when it ran out). A blocked thread is woken
some time after the GPU finishes, and in 46–76% of the synchronised batch-1 forwards on the reference machine (an RTX
4080 SUPER and an i7-14700KF) the thread woke on another logical processor than the one it waited on (often an
E-core), with cold caches for the next call's encoding; polling cut that to 3–27%. In nine interleaved in-process runs, polling made folo-n b1 synchronised calls
4–14% (f32) and 4–17% (f16 on tensor cores) faster at the median, and their p99 lower in all but one; a wait
longer than the spin costs at most 2 ms of one core before it blocks as before. `cargo bench -p folo-vision
--bench gpu_latency` splits synchronised b1 calls into encode, submit and wait per call, compares spins in one
process (`FOLO_BENCH_SPINS=0,1000,2000`), logs the GPU clocks while it runs and, with `FOLO_BENCH_RAMP=1`, how
latency and the graphics clock recover after the GPU idled.

**GPU clocks after idling** (the driver's power management, not something FOLO controls): with calls spaced out,
the RTX 4080 SUPER sits in P8 (210 MHz graphics, 405 MHz memory): with a 200 ms sleep after each folo-n f32 b1
forward, 912 of 1038 `nvidia-smi` samples read P8 and a forward took 16 ms at the median. With a 30 ms sleep after
each call (not a fixed 33 fps schedule) it took 5.8 ms p50 / 15.7 ms p90 without the wait spin and 10.4 / 15.7 with
the 2 ms spin: the spin did not help there (a worse median, in one run of 150 calls per setting). Right after two
idle seconds the clocks need a few hundred milliseconds of work to come back: in the two clock-sampled traces where
the first calls ran on low clocks (210–255 MHz and 795–855 MHz reported in their first buckets), folo-n b1
forwards took 7.6–9.0 ms and 3.9–4.2 ms for the first 250–300 ms, then 0.9–1.6 ms over the next half second;
`nvidia-smi` reported the higher clock 150–200 ms after the latency had recovered (presumably its readings lag). When the GPU had kept its clocks through the idle seconds there was no slow
start. On a machine that serves spaced-out streams, NVIDIA's
"Prefer maximum performance" power setting (per application, in the NVIDIA Control Panel) keeps the clocks up. The
latency rows of the folo-vision `gpu` bench warm up for at least a second of back-to-back calls for this
reason.

**Bind-group cache.** The parameter block is bound with a dynamic offset (its slot in the arena chunk), so a bind
group depends only on the kernel's layout, the arena chunk and the storage buffers, and the context keeps the bind
groups it made, keyed by those (`context/binds.rs`; creating one costs 3–4 µs of host time). An inference forward
meets the same combinations on every call and creates no bind group after its first calls, and so does a training
step at a fixed batch shape since the pool hands out the same buffers every step (folo-n b16: no new bind group per
step in f32 or AMP; before, only 23–40% of a step's dispatches reused one). A miss is kept cheap (an FxHash-style
key and a set insert) and a combination is cached only on its second sighting; one seen once is just remembered in a bounded set of recent keys (a forward
hits from its third call on). A cached bind group keeps its buffers alive, so only buffers the pool owns (created
and not yet let go of) and the context's dummy buffer are cached; a raw buffer passed to a kernel, or a traced
buffer replayed after the pool dropped it, never is. The pool records every buffer it lets go of (evicted, or
dropped by `trim_pool()`), and the next dispatch or submission (so `flush()` and `sync()` too) drops the bind groups
that hold one, found through an exact index from buffer to entries, which shrinks whenever an entry leaves; a
training step retires buffers all the time, and sweeping the whole cache each time made the optimizer phase 4×
slower. `release_memory()` empties the cache. The cache holds at most two generations of 4096 bind groups: when the
current one is full it becomes the old one and the previous old one is dropped, and an old entry used again moves
back. `ctx.bind_cache_len()` is its size; `ctx.set_bind_cache(false)` (or `FOLO_GPU_NO_BIND_CACHE=1` for contexts
created afterwards) turns it off for A/B runs, and the `dispatch_ab` bench of folo-vision compares both in one
process.

**Forward plans** (`context/plan/`, `backend/plan.rs`). An inference forward of one model on one input shape (or
multi-input call via `ForwardPlans::run_many`, with `ForwardPlans::run` delegating to it)
encodes the same dispatches on the same buffers every call, so `ForwardPlans::run` / `run_many` records the call once and
replays it as a flat list: no tensor-op layer, no pool or bind-group lookups, no parameter packing. A recording
notes every dispatch, copy and clear the context encodes and the op index of each buffer take from the pool; it is
refused if the call uploads or reads back. Each buffer lease then gets a role: the caller's inputs (`Buf::Input(i)`)
and the final takes backing the returned results (`Buf::Output(i)`, bound per replay to fresh pool buffers so a replay
never writes a buffer a caller still holds), internal intermediates, and the caller's listed tensors and the dummy
buffer (kept); any unlisted buffer or buffer used before its first recorded take refuses the plan. Non-overlapping internal lifetimes (`last_use < first_use`) of matching `usage` are statically aliased across size
classes onto shared physical slots (`slot.size >= iv.size`): lifetimes are placed in descending `size` order
(ascending `(first_use, last_use)` within each size) into the smallest fitting compatible slot, breaking ties by
earliest upcoming use (filling bounded holes first) and then oldest prior use (maximizing GPU pipelining distance).
This guarantees pinned slot bytes never exceed exact-size interval coloring while collapsing multi-resolution
activations across pyramid stages by 40–60%. Each slot adopts a free compatible buffer of matching `(size, usage)`
from the pool when available or allocates a dedicated plan buffer, and whenever an aliased slot is larger than a
lifetime's recorded buffer the plan binds that lifetime with an explicit `wgpu::BufferBinding` size matching the
recorded buffer (`offset: 0, size: Some(iv.size)`) so shader bounds stay identical to un-aliased execution. Bind groups that bind neither input nor results are made once, the others per replay behind a small 8-way MRU cache per dynamic step (so rotating pooled input/output buffers avoid recreating bind groups, and `trim_pool()` clears the dynamic cache without dropping plans), and every parameter block has its own slot in one uniform buffer written once.
A replay is encoded under one hold of the batch lock and submitted in pieces that grow like eager batches (16 dispatches after a
wait, then 32, then the flush interval of 64), so the GPU starts on the head of the plan while the rest is encoded. The eager
batch limit is left as it was. Replays are bit-identical to the normal call. Before, replays had their own interval
of 512, so a typical plan went out as one submission and the GPU waited for all of it to be encoded. The rule alone, old
against new in one process with the submission threads off (folo-n at 640, 40 rounds, synchronised calls, medians, f32 /
f16 on tensor cores): `predict` b1 2.54 → 1.89 / 2.07 → 1.64 ms (−26 / −21%), planned forward b1 1.80 → 1.37 / 1.58 → 1.24 ms
(−24 / −22%), planned forward b16 8.39 → 7.68 / 7.23 → 6.89 ms (−9 / −5%).

**Independent steps side by side** (`context/plan/order.rs`, off by default: `ctx.set_plan_levels(true)` or
`FOLO_GPU_PLAN_LEVELS=1`, for plans built afterwards). wgpu puts a barrier before a dispatch whose buffer the compute
pass has already used in another way, and on Vulkan that barrier waits for all earlier dispatches. Plans reuse their
buffers, so in the recorded order nearly every step waits for the one before it, needed or not. With levels, a step's
level is one more than the highest level it depends on, by the declared access of every kernel (read after write, write
after read, write after write; a buffer counts as one unit). A replay runs level after level: one
`transition_resources` call announces what the level reads, and its second and later steps write buffers that the pass
has not used yet. So a level usually needs one barrier; each further step that changes an existing buffer in place adds
one. wgpu still tracks every buffer and adds any barrier that is missing.
The results keep their bits. How much time it saves has not been measured reliably yet, so it stays off.

- The plan holds more memory, because those buffers can't be reused within the pass: in f16 at 640 and batch 1 about
  10 MB more for a Nano model and 5 MB more for a Small one. When that passes the limit per plan or can't be allocated,
  the plan keeps the recorded order.
- FOLO keeps a plan for each input shape, up to 32, so the extra memory adds up. Calculated for a Nano model at 640: about
  150 to 190 MB over the 26 input shapes that occur more than once in COCO's validation photos, and about 210 MB at most.
  At larger inputs, a card with little memory also keeps fewer plans than in the recorded order.
- Every order is checked when its plan is built, in release builds too. No step may touch a buffer that another step of
  its level writes, and every step must find the values it found in the recording. Otherwise the recorded order stays.
- The plan never splits a level between two command buffers, so one can hold more steps than the flush interval. Only a
  flush interval that was lowered after the plan was built can still end a command buffer within a level.
- A replay starts its own compute pass. Plans shorter than a batch submit the open batch before they start, once it holds
  a full batch.
- `transition_resources` does nothing in a browser, so levels bring nothing there.

Plans are keyed by the owner, the caller's key, the input's dims, dtype and logical byte size (checking that each
replayed input buffer satisfies the recorded minimum extent, so 1-bucket-up pooled buffers hit the same plan), and
the tensor-core switch; a key is recorded at its second sighting and replayed from the third. Before each replay the owner's
tensors are checked against their `(TensorId, storage_version)` at recording, so any write, replacement, `to_device`
or `to_dtype` retires the plan. No plan is made with gradients on, under autocast, while profiling or tracing, on a
lost device, or for an input that is not dense. What a call does besides reading tensors (the kernels a layer's
own settings pick, such as its activation or stride) is not checked: the caller puts it in the key or keeps plans
off while it can change. A plan recorded across a `release_memory()` is dropped, and a call made while the thread
records another runs as it is (its work becomes part of the outer plan). A context keeps at most `MAX_PLANS` (32)
plans, least recently used first out, with total and per-plan byte caps scaling with dedicated VRAM on discrete GPUs (`DiscreteGpu`:
`max(1 GiB, dedicated / 4).min(4 GiB)` total and `max(256 MiB, dedicated / 8).min(1 GiB)` per plan, keeping the
conservative `MAX_PLAN_BYTES` (1 GiB) / `MAX_PLAN_BYTES_EACH` (256 MiB) caps on integrated GPUs, WebGPU, or unknown VRAM; queryable via
`ctx.plan_byte_limits()`). Individual owners can additionally set a per-owner LRU cap via `ForwardPlans::set_max_plans(Option<usize>)`
(queryable via `ForwardPlans::max_plans()`), which immediately evicts excess LRU plans belonging to that owner when lowered
(and disables plan recording/replay when `Some(0)`). Pinned bytes count only the plan's own aliased intermediate slots and uniform buffer
(caller-owned inputs and freshly allocated replay outputs are excluded); automatic pool evictions / pressure trims and `trim_pool()` retire evicted buffers from each plan's dynamic bind cache without dropping plans, `release_memory()` drops them all, a dropped owner drops its
own, and `ctx.plan_stats()` reports how many and how many bytes. A `FoloModel` on its own has plans off (its
layers' settings are public fields); `Predictor` turns them on for its model, which it never lends out mutably, so
`folo predict`, the server and `predict_batch` use them and `folo val` and training do not.
`model.set_forward_plans(true)` opts a bare model in; `ctx.set_forward_plans(false)` or `FOLO_GPU_NO_PLAN=1`
(contexts created afterwards) turn them off for a context. Two calls of a model are planned: its forward, and the
device side of candidate-first prediction (docs/MODEL.md §9.5), which is what a `Predictor` runs. The latter's
site lists have fixed capacities, so everything from the input to the decoded records (the features, the class
branches, the class pass, the box branch at the sites, the decode, and with DFL fusion inline moments/entropy) is one
plan, keyed also by the head branch, `conf` (it sits in the class pass's parameter block), the slots and whether DFL
fusion wants moments/entropy; a replayed prediction is one flat list of dispatches followed by **one** packed readback
buffer (`detect_decode_sites_with_stats` / `detect_decode_sites_with_iou_stats`, packing inline `STATS_MASK` DFL
moments/entropy directly into `sites_decode.wgsl` / `sites_decode_iou.wgsl`; separate `dfl_stats` and site-list
readbacks are used only as a fallback when the wider inline record buffer exceeds the adapter's storage binding limit
or inline stats are unavailable). An image with more
candidates than slots is answered by the dense head on features computed again, unplanned. Measured on the
published weights at 640×640, plans on against off in one process, a quiet GPU: folo-n b1 candidate-first calls
1.12 → 1.05 ms in f32 and 0.97 → 0.88 ms on tensor cores, folo-s about 2% (a tie); docs/notes/hill/r3-plan.md. On
the reference machine a plan halves the host's encode time of a synchronised folo-n batch-1 forward (0.42 → 0.21 ms in
f32, 0.45 → 0.23 ms on tensor cores), which shortens the call by 3–6% in runs that started at a low CPU load (the GPU
was not idle in them; the likely reading is that the call is then GPU-bound) and by 20–35% when other work loads
the CPU; batch-16 calls are not planned (docs/notes/hill/r3-plan.md).

The interval was 1024 until the training-step profile showed the GPU idle for most of the host's encoding and
submission time: a step's 1300 dispatches went out in 3 submissions, so the GPU waited for each one to be built
whole. Submitting every 64 lets the GPU run one batch while the host encodes the next: the folo-n training step
went from 295 to 366 img/s with AMP (median of 3 alternated rounds) and from 231 / 245 to 259 / 277 img/s in f32
(the undisturbed rounds; docs/notes/hill/gpu-train.md). 32 to 128 perform alike; 16 is slower again (every submission
costs host time) and 256 gives back half the gain.

### Profiling

`FOLO_GPU_PROFILE=1` (on an adapter with timestamp queries inside passes) makes a context write a timestamp
before and after every dispatch, copy and clear and add the differences up per label: the caller's
`profile::scope` tag (folo-gpu's backend tags each op with its kind and shape, e.g. `conv_bwd_in 16->32 k3 s2 g1
16x320x320 F16`) plus the kernel name. `ctx.profile_take()` returns and resets the totals. Resolving the queries
waits at every submission, so a profiled run is slower end to end and the per-kernel times are upper bounds (the
timestamps serialise kernels that would otherwise overlap). The folo-vision `gpu` benchmark prints a per-phase
table of a profiled training step when the variable is set.

**Dispatch trace.** `ctx.trace_begin()` / `trace_end()` record every dispatch, buffer copy and clear encoded in between
(`TracedOp`: kernel name, spec, workgroups, and what is needed to encode it again) and `ctx.replay(&op)` re-encodes
one; `ctx.freeze(&ops)` makes the list ready to encode whole without the cache lookups (`ctx.replay_frozen`), on
the buffers it was traced on (the `plan_gate` bench of folo-vision times both against the forward). `cargo bench -p folo-vision --bench gpu_profile` uses them on a fused forward: the host split of a
synchronised call (encode, submit, wait), then every recorded dispatch replayed alone, summed per kernel and per
kernel variant (`FOLO_BENCH_OPS=1` lists every dispatch). The repeats of a dispatch wait behind whole forwards, whose
time is subtracted. The time to encode them then doesn't count, as long as the CPU is done before those forwards are. A
slower CPU leaves gaps on the GPU, which do count: the odd rounds wait behind twice as many forwards and come out
shorter. With `FOLO_GPU_PROFILE=1` it reads the timestamps of a whole forward instead. `FOLO_BENCH_WEIGHTS` names a
model file to time in place of random weights. Host-side, a dispatch costs about 8–12 µs on this
machine (bind group creation about 3–4 µs; the rest lands in wgpu's submission), so batch-1 forwards are
host-bound: folo-n's 117 dispatches take about as long to encode and submit as the GPU takes to run them.

### Pipeline cache and specialisation constants

A kernel is a `KernelDef`: a name, the access mode of each storage binding, and a WGSL source (static, or
generated from the spec). A `Spec` is a list of specialisation constants. They are rendered as WGSL `const`
declarations in front of the source, together with `alias T = f32|f16`, `enable f16;` and
`enable wgpu_cooperative_matrix;` when needed (`Spec::header` does not emit `enable subgroups;` — Naga 30 rejects that
directive, so native subgroup built-ins are enabled via `wgpu::Features::SUBGROUP` alone, while `Spec::subgroups(true)`
selects the subgroup WGSL variant and tags the cache key). Constants
can therefore size workgroup arrays, select code paths and compile bounds checks out. Pipelines are cached by
`(kernel name, spec)`, and compilation happens on first use. Rendering constants as source text works the same
on every backend, including browser WebGPU; pipeline-overridable constants cannot size arrays on every backend.

Compiled pipelines also persist between processes (`pipeline_cache.rs`): once `set_pipeline_cache_dir(Some(dir))`
names a folder (`folo` sets `<FOLO_HOME>/cache/gpu`, docs/CLI.md Caches; off by default, so tests write nothing),
contexts created afterwards on an adapter with `wgpu::Features::PIPELINE_CACHE` (Vulkan; DX12, Metal and the browser
have none, and nothing changes there) compile every pipeline through one `wgpu::PipelineCache` loaded from
`<dir>/wgpu_pipeline_cache_vulkan_<vendor>_<device>.bin`. The file carries FOLO's header (magic, format, the
folo-gpu version, the adapter's name and driver, the payload length and an FNV-1a checksum of the payload) in
front of wgpu's data: a file from another driver, adapter or folo-gpu version, a torn or corrupt one, or one over
256 MB is ignored and the cache starts empty, and wgpu and the driver validate their own headers again
(`fallback: true`). A changed shader simply misses (pipelines are found by their code). A saver thread writes the
file atomically (a temporary file `.<name>.<pid>-<n>.tmp` + rename) about a second after the last new pipeline,
and dropping the context or calling `save_pipeline_caches()` (`folo` does when a command ends) writes what is left;
a cache that would be written larger than 256 MB is not written (the previous file stays), temporary files of
that cache file older than an hour (a killed writer's) are deleted when a context opens the cache, and no error of
the cache ever fails a run. `GpuContext::pipeline_cache_loaded()` says whether a context started from a valid
file. Effect on the reference machine: docs/notes/hill/r2-trainer.md.

**Parallel precompile.** Neither cache removes the compile from the first step: the step still meets its ~200
kernels one at a time and compiles each (WGSL parsing in naga, about 1 s in all, which no cache stores, plus the
driver's compile when its cache is cold: 30 s for a first AMP run). `GpuContext::precompile(kind, shape)` records,
in the same folder, the kernels a context uses from then on (name and spec, in order of first use) as
`kernels-<backend>-<vendor>-<device>-<kind hash>-<shape hash>.list` (`kernel_list.rs`), and at the next call with the
same kind and shape compiles that list on worker threads (half the cores, at most 12; `FOLO_GPU_PRECOMPILE_THREADS=n`
sets the count: more workers contend in the driver, see docs/notes/hill/r2-trainer.md) while the caller goes on. A thread that
needs a kernel takes it ready, waits for the worker compiling it, or compiles it itself when no worker has started
it, so a list is only ever a hint. `save_pipeline_caches()` gives up the kernels no worker has started and waits for
the others: a worker still inside the driver when the process exits can crash it. `folo train` (and the server's
runs) pass `train <arch> <f32|amp> head <head> <optimizer> nc <classes>` and `imgsz <n> batch <n>` (tile sizes and bounds checks follow the shapes); `folo
predict` and `folo val` pass `<command> <arch> <precision> nc <classes>` and the options that change their kernels
(image size, batch, head). `folo serve` passes `serve <arch> <precision> nc <classes>` and an empty shape: one list
per model kind serves every image size, batch and head its requests use, and grows with them. With no list for its
shape, a run compiles the most recently written valid list of its kind (most kernels are shared).

A recording holds every kernel the context uses while it is open, also ones the context compiled before it opened
(one process training two shapes records the shared kernels in both lists): opening a recording bumps a
per-context generation, and a dispatch whose kernel was last offered to the recordings at another generation (one
relaxed load and compare on the dispatch path) offers it to every live recording, which skips kernels it holds. A
context keeps the 16 most recently asked for recordings; an older one is written and dropped (asking for it again
starts it again from its file), so a long-lived `folo serve` holds at most 16. One saver thread per process writes
a recording to which no kernel was added for a second, so 1-2 s after its last new kernel (the thread ends when no
recording is left); `save_pipeline_caches()` and dropping the context write them too. A list is written only when
the run used a kernel the file does not have, so a run stopped early keeps the longer list; it holds at most 4096
kernels, and a folder keeps the 64 most recently written lists.

A list has the pipeline cache's header, but its identity is folo-gpu's version, the adapter and the kind, not the
driver (a list names kernels, not compiled code, and a driver update is when it helps most); a file whose header or
checksum is wrong, or over 1 MB, is ignored. A checksum-valid list can still name what no call site asks for, so a
line is skipped when it is malformed, names a kernel this build does not have (a kernel is found by name in
`kernels::find_def`: every module's `DEFS`, and the optimizer and Muon kernels built per layout), has an integer
constant larger in magnitude than 65536 (call sites stay far below: the largest are spatial sizes, at most the image
size), or has constants outside the kernel's own bound (`kernels::bounds::precompilable`) where its source or
unrolled loops grow with a constant: the split-K finish's `S` (at most 8, covering `conv_split_finish[_res]`,
`conv_up2x_split_finish`, and `gemm_split_finish[_res]` with `BIAS_KIND ∈ 0..=2` and `ACT`), `gemm_thin`'s `ROWS`
(`1 | 2 | 4 | 8`), `WARPS` (`2`), `BIAS_KIND`, and `ACT`, the GEMMs' tile configuration (a valid
`TileConfig` / `CoopConfig`) and `CAT` (at most 4), the elementwise and strided kernels' `RANK` (at most 8) and
`EB`, the multi-tensor kernels' `J` (`≤ 16` for `optim_many`, `optim_cautious_{count,apply}`, `norm_partials_many`, `cast_many_f32_to_f16`, and the multi-tensor Muon kernels `muon_{gather,apply,apply_norm,apply_cautious,normuon_update,cautious_count,cautious_count_norm,dw_lmo,dw_lmo_caut,dw_lmo_norm}`; `≤ 11`/`14`/`15` for `optim_many_hetero` depending on `MODE`/`PER_BC2`; `≤ 30` for `ema_update_many`, `unscale_check_many`, `unscale_check_and_norm_many`, and `scale_many`, plus `norm_scaled_{part,clip}`), the direct depthwise kernels' taps (forward at most 32x32, weight
gradient and the stride-1 `ROWS` kernels at most 49), the tiled and whole-plane `vec4` stride-1 max-pool kernels' `KH`/`KW` (`2..=7` or `{3, 5, 7}` for `PLANE_VEC4`/`TILED_VEC4`), `PLANE_CAP` (`256 | 512`), and `MODE` (`max_pool2d`, `pool`, `pool_idx`, `pool_bw_idx`), plus `sppf_maxpool3`'s `MODE` (`0..=2`) and `PLANE_CAP` (`100 | 256 | 512` for `vec4`, `256 | 512 | 1024 | 2048` for scalar), the assigner's `K`, `K2`, `WG`, `HAS_STAL`, `HAS_WEIGHTS`, and `R`, the detection kernels' `VEC4`, `KIND` (`0..=2`), `FOCAL`, `BOX_F16`, and `CLS_F16` (plus `det_dfl_stats`, `detect`, `sites_decode`, and `sites_decode_iou` `R` and `STATS_MASK` `0..=3`), and the Muon grouped GEMM's tile configuration (`MuonTile` and `S4`/`S8`/`DIAG_BIAS`/`INPLACE_SR` mode flags), plus `adagn_act`'s `ACT` (`0..=2`), `qk_rmsnorm_rope2d`'s `GRP` (`8 | 16 | 32 | 64 | 256`), `norm_fwd`/`norm_adaln_fwd`/`norm_res_fwd`/`norm_res_train_fwd`/`norm_res_bwd_{dx,dwb}`/`gated_res_add`/`gated_res_bwd[_dd]`/`split_col_sum_finish`'s `WARP_ROW`, `MODE`, and mixed-`f16` operand flags, the four norm forwards' `COLS` (with `WARP_ROW` only: `1..=8`, or `1..=6` for f32 rows of RMSNorm and the fused residual) and `F16_ROW` (with `WARP_ROW` and f16 rows only), `vit_qkv_{split,split_bias,pack_bwd,pack_bias_bwd}`/`vit_win_unpart_{fwd,bwd}`'s `WINDOWED`/`HAS_D*`/`VEC4` flags, `norm_bwd_one_pass`'s `COLS` (`1..=8`), `bias_act_{fwd,bwd_dx,bwd}`'s `ACT`/`HAS_BIAS`/`NEED_DX`/`VEC4` and mixed-`f16` operand flags, `softmax_bias_mask_fwd`'s `HAS_MASK`/`VEC4`/`CACHE`/`WARP_ROW` flags, `flash_attn_*`'s `HD`/`BR`/`BC`/`OUTER`/`REGS`/`RR`/`HAS_KEY_MASK`/`VEC4` bounds, and `sparse_cdn_{decode,box,cls}_{fwd,bwd}`/`sparse_cdn_reduce_sum`'s `R` (`0` or `2..=32`), `HAS_MARGIN`/`HAS_IOU`/`NEED_BOX`/`NEED_IOU`/`USES_QUALITY`, and `CLS_KIND`/`NEG_MODE`/`QFL_MODE` flags. A kernel outside a bound still compiles when a run asks for
it. A kernel that fails or panics on a worker is compiled again by the thread that needs it, which reports the
error. `GpuContext::release_memory` drops the pipelines workers finished that no thread took (a list of another
shape names kernels this run never uses); ones still queued or compiling stay. Native only.

To see what compilation costs, set `FOLO_GPU_TRACE_COMPILE=1` (read once per process; native only): every
`Kernel::compile` adds its `create_shader_module` time (WGSL parsing and validation in naga) and its total time to
process-wide totals, printed to stderr as `folo-gpu: compiled N pipelines, module X s, total Y s` every 25
pipelines and once more from `save_pipeline_caches()` (so `folo` prints the run's totals when a command ends). The
compile totals include the precompile workers' compiles (CPU time summed over threads); a second line, `folo-gpu: N
first uses, X s on the requesting threads (R precompiled, W waited for a precompile worker, C compiled on demand)`,
is what the threads that needed the kernels (the training thread) spent.

### In the browser

On `wasm32` the same crate runs on the browser's WebGPU. Nothing may block the page's thread there, so:

- **Async device creation.** `GpuContext::new_async`, `with_options_async` and `shared_async`, and
  `folo_gpu::init_async()`, are the async forms of the blocking constructors (which `pollster` wraps natively). In
  the browser the blocking ones return `GpuError::Unsupported` with a "use the async variant" message;
  `GpuContext::shared()` / `init()` return the context `shared_async()` / `init_async()` created.
- **Async readback.** A readback is split into `begin_read` (encode the copy into a staging buffer, submit, request
  the map) and a wait. `read_with` waits by polling the device; `read_async` / `read_with_async` and
  `folo_gpu::download_async(ctx, &tensor)` (a GPU tensor → a CPU tensor, strided views made dense on the GPU first)
  await a future the map callback completes, which WebGPU runs from the event loop. Natively the async forms poll to
  completion first, so they work (and are tested) there too. In the browser a blocking readback (`to_vec`,
  `to_device(Cpu)` of a GPU tensor) fails with that error instead of hanging. The staging buffer is unmapped on
  every path, including an abandoned wait.
- **Errors.** Natively, pipeline creation sits in a validation error scope whose result is awaited with `pollster`.
  In the browser that result is asynchronous, so no scope is pushed: compile errors go to the device's
  uncaptured-error sink and are returned by the next readback.
- **`sync()`** submits but cannot wait in the browser (WebGPU's `poll` is a no-op); an awaited readback is the wait.
- **`Send + Sync`.** wgpu's WebGPU objects are `Send + Sync` only with its `fragile-send-sync-non-atomic-wasm`
  feature, which folo-gpu enables on wasm32. That is sound because the wasm build has no threads.
- **WGSL.** The kernels are unchanged. Chrome's Tint follows the WGSL specification where Naga is lenient, and a
  kernel it refuses sends the whole model to the CPU. Three rules matter for our kernels:
  - No const-expression may be infinite or NaN. Write `let bits = 0x7f800000u; bitcast<f32>(bits)`, because a `let`
    is a run-time value, or clamp the bits of a value: `bitcast<f32>(min(m, 0x7f800000u))`.
  - Float literals stay inside the range of their type. The largest `f32` is `3.4028234663852886e38`; Naga rounds
    `3.40282347e38` down to it, Tint refuses it.
  - `&`, `|` and `^` need parentheses next to any other operator, and so do shifts next to arithmetic and `&&` next
    to `||`: `(a == b) | c`.

  The kernel tests check these rules without a GPU ([Testing](#testing)).
- `GpuContext::enumerate` is empty in the browser (WebGPU hands out one adapter on request), and the adapter name
  is usually hidden (empty).

## Buffer layout conventions

- Every operand is a **dense row-major array starting at byte 0** of its buffer. Buffers can be larger than the
  operand (size classes); kernels never read or write the slack. Views (offsets, strides) are not part of
  `GpuTensor`. The GEMM layer takes explicit leading dimensions, offsets and batch strides; everything else
  works on dense data.
- Images are **NCHW**. Conv weights are **`[C_out, C_in / groups, KH, KW]`**, which is the row-major `A` matrix
  of each group's GEMM. Biases are `[C_out]`.
- **f16** is IEEE binary16, little-endian, two per 32-bit word. Byte sizes are rounded up to 4 for wgpu's copy
  alignment.
- **Binding layout** is the same for every kernel. `@binding(0)` is the 256-byte uniform parameter block, read in
  WGSL with `pu(i)` / `pi(i)` / `pf(i)` (u32 / i32 / f32 word `i`). `@binding(1..)` are the storage buffers in
  `KernelDef::storage` order. An absent optional input (no bias) is bound to a small dummy buffer.
- **1-D launches** over more than 65535 workgroups are folded into x/y (`GpuContext::grid_1d`). Shaders recover
  the linear id with `linear_id(...)` from the prelude.

## Kernels

| Kernel | Entry point | dtypes | Notes |
|---|---|---|---|
| unary | `kernels::elementwise::unary` | f32 (the backend's ops go through the strided kernel below, f16 too) | exp, log, sqrt, rsqrt, neg, abs, sigmoid, silu, relu, relu6, tanh, gelu (tanh), leaky_relu, hardswish, hardsigmoid, square, recip, sin, cos, floor, ceil; vec4 path when `n % 4 == 0` |
| binary | `kernels::elementwise::binary` | f32 | add, sub, mul, div, max, min, pow (C `powf` semantics). NumPy broadcasting; dims are coalesced first (`[N,C,H,W] + [1,C,1,1]` becomes rank 3); `vec4` fast path whenever the inner coalesced dim is a multiple of 4 and each operand is either contiguous (4-aligned outer strides) or broadcast (stride 0, splatted to `vec4`); rank ≤ 8 after coalescing |
| bias + activation | `kernels::elementwise::bias_act` | f32 | `act(x + bias[(i / inner) % C])`, or the activation alone |
| reduce | `kernels::reduce::reduce`, `reduce_as`, `reduce_split_as` | f32, f16 (f32 accumulation) | sum, mean, max, min over the middle axis of `[outer, R, inner]`, i.e. any dim, including mixed-dtype `F16 -> F32` / `F32 -> F16` with 2-pass split-K (`reduce_split_as`). `inner == 1`: one workgroup per row with 1-barrier 32-wide subgroup reductions (`subgroupAdd` / `subgroupMax` / `subgroupMin` + `subgroupBallot`/`subgroupShuffle` NaN propagation, portable shared-memory tree fallback); otherwise `reduce_cols` assigns four lanes per column with coalesced loads |
| softmax / log_softmax / fused bias+mask+softmax | `kernels::reduce::softmax`, `softmax_rows`, `softmax_bias_mask_forward` (`folo_gpu::try_bias_mask_softmax`) | f32, f16 (`softmax_bias_mask_fwd`: f32) | last dim, one workgroup per row, single-pass online softmax (Milakov–Gimelshein) caching up to 4 elements per thread in registers when `n ≤ 1024` (1 global read of `X`, 2-pass online for longer rows), using 1-barrier 32-wide `subgroupShuffleDown` + `subgroupShuffleXor` butterfly reductions with a portable shared-memory fallback; `softmax_bias_mask_fwd` (4 storage buffers, WebGPU baseline) fuses `scores + bias + optional mask -> softmax(-1)` in 1 dispatch with `vec4` 2-row 64-thread zero-barrier warp-per-row execution (`units ≤ 128`, `N ≤ 512`) and aliases `d_scores`/`d_bias` zero-copy in backward via `softmax_bwd_rows` |
| [Fused Differentiable Bias + GELU/SiLU + Cast (`bias_act_fwd`, `bias_act_bwd_dx`, `bias_act_bwd`)](#differentiable-vit-block-training-fusions) | `kernels::bias_act::{bias_act_forward, bias_act_backward}` (`folo_gpu::try_bias_act`, `BiasAct::{Gelu, Silu}`) | independent f32/f16 per operand (`f32` arithmetic & IEEE-754-safe `f16` stores; `f32` `d_bias` accumulation) | 100% WebGPU-portable (`≤ 5` storage buffers, zero subgroups, zero floating-point atomics, `ForwardPlans`-compatible): single-dispatch `y = cast(act(f32(x) + f32(bias)))` saving only native-dtype `x` (and optional `bias`) via `custom_op_only_saved` (zero intermediate `x + bias` buffer), with single-read coalesced `(32, 8)` split-K `bias_act_bwd` + deterministic `split_col_sum_finish` (or 1-D `bias_act_bwd_dx` when `d_bias` is not needed), wired into `VitBlock::fc1` (`GELU`) and `SparseRefineLayer::ffn1` (`SiLU`) |
| LayerNorm (+ AdaLN) / RMSNorm | `kernels::layer_norm::*` (`layer_norm/{mod,adaln,shader}.rs`) | f32, f16 activations; f32 or f16 params & per-batch AdaLN scale/shift; f32 stats & param grads | last dim (`[outer, d]` / `[B, S, d]`), 2-row 64-thread warp-per-row forward (`layer_norm_warp_fwd.wgsl`, or `layer_norm_warp_f16_fwd.wgsl` for f16 rows, zero barriers, zero shared memory) when 32-wide subgroups are active and `units ≤ 128` (`d ≤ 512` with `VEC4`), or from 512 rows on `units ≤ 256` (192 for f32 RMSNorm), falling back to one 256-thread workgroup per row (`units ≤ 1024` register-cached or streaming above, 1-barrier 32-wide subgroup or 8-barrier portable shared-memory tree), `vec4` loads/stores when `d % 4 == 0`, extreme-scale `ldexp` normalization guard, zero-copy strided `(offset, row_stride)` per-batch AdaLN `(1 + scale) * y + shift` (`norm_adaln_fwd` / `norm_adaln_bwd_dx`), and coalesced split-K `(32, 8)` column/sequence reductions (`norm_bwd_*` / `norm_adaln_bwd_*`) |
| [LayerNorm from planes to tokens (`norm_planes_fwd`, `norm_planes_bwd`)](#layernorm-from-planes-to-tokens) | `kernels::layer_norm::{norm_planes_forward, norm_planes_backward}` (`folo_gpu::try_layer_norm_planes`) | f16 maps; f32 or f16 tokens & params; f32 stats & param grads | `[B, C, N]` planes → `[B, N, C]` tokens over `C ≤ 1024` channels in one dispatch, 32-wide subgroups; 5 bindings forward, 7 backward + `split_col_sum_finish` (ConvNeXt backbones) |
| [Fused Gated-Residual + LayerNorm/AdaLN & Gated-Residual Add (`norm_res_fwd`, `norm_res_train_fwd`, `norm_res_bwd_{dx,dwb}`, `norm_bwd_one_pass`, `gated_res_add`, `gated_res_bwd[_dd]`, `split_col_sum_finish`)](#warp-per-row-normalization-and-fused-gated-residual-layernormadaln) | `kernels::layer_norm::{norm_residual_forward, norm_residual_train_forward, norm_residual_ln_backward, gated_residual_add, gated_residual_add_backward}` (`folo_gpu::{try_norm_residual_affine, try_gated_residual_add}` for training + inference; `folo_gpu::{try_norm_residual_adaln, try_gated_residual_add_nchw}` for inference) | independent f32/f16 per operand (`f32` arithmetic & IEEE-754-safe `f16` stores; `f32` stats & param grads) | Single-dispatch forward (`ForwardPlans`-compatible): `norm_res_fwd` (8 bindings, WebGPU baseline, stats-free) and `norm_res_train_fwd` (9 bindings, writes `x_out` and interleaved `[outer, 2]` `(mean, rstd)` stats) fuse `x_out = x + gate * (delta + delta_bias)` with AdaLN or affine LayerNorm using 2-row 64-thread barrier-free warp-per-row (`units ≤ 128`, or from 512 rows on `units ≤ 192`, 256 when `x` is f16) or 256-thread cached/streaming/portable execution; `gated_res_add` (5 bindings, 100% WebGPU portable) fuses standalone token and NCHW gated residuals. Differentiable backward (`custom_op_only_saved`, zero extra intermediate `[B, N, C]` F32 copies on tape, zero-copy `d_x` alias) runs 2-row warp-per-row / 256-thread mixed-dtype `norm_res_bwd_dx` + split-K `norm_res_bwd_dwb` (or [`norm_bwd_one_pass`](#single-pass-layernorm-backward), `layer_norm/one_pass_bwd.rs`) + single-read `gated_res_bwd[_dd]` + deterministic `split_col_sum_finish` (wired into `DiTWorldModel`, `AifiBlock`, `VitBlock` inference/training/checkpointing, and `AreaAttentionBlock`) |
| [ViT QKV Split/Pack & Divisible Window Partition/Unpartition (`vit_qkv_split[_bias]`, `vit_qkv_pack[_bias]_bwd`, `vit_win_unpart_{fwd,bwd}`)](#differentiable-vit-block-training-fusions) | `kernels::vit::{vit_qkv_split_fwd, vit_qkv_split_bias_fwd, vit_qkv_pack_bwd, vit_qkv_pack_bias_bwd, vit_win_unpart_fwd, vit_win_unpart_bwd}` (`folo_gpu::{try_qkv_split_heads, try_vit_window_qkv_split, try_vit_window_unpartition, try_vit_qkv_flash_attn, try_vit_qkv_bias_flash_attn, try_vit_qkv_bias_flash_attn_key_mask}`) | f32, f16 (`f32` register-token reductions) | 100% WebGPU-portable (`≤ 5` storage buffers, zero subgroups, zero atomics, `vec4` when `hd % 4 == 0` / `C % 4 == 0`): `vit_qkv_split` maps `[B, N, 3*C]` (global or divisible windowed with on-the-fly register broadcast) directly into `(Q, K, V)` `[B*num_win, H, seq_w, hd]` in 1 dispatch; `vit_win_unpart_fwd` unpartitions `[B*num_win, num_reg + wh*ww, C] -> [B, num_reg + gh*gw, C]` with deterministic register-token mean; `vit_win_unpart_bwd` broadcasts `1 / num_win` to registers; `vit_qkv_pack_bwd` packs any subset of `(dQ, dK, dV)` directly into `dQKV` in 1 dispatch with deterministic ascending-window register-token reduction (`custom_op_no_saved` standalone; `try_vit_qkv_flash_attn` saves only `(Q, K, V, O_w, LSE)`) |
| SwiGLU / SwiGLU-split | `kernels::swiglu::*` | f32, f16 (f32 register arithmetic) | fused `silu(gate) * up` (`swiglu_fwd`/`swiglu_bwd`, flat or zero-copy row-strided views) and packed `[..., 2*H] -> [..., H]` (`swiglu_split_fwd`/`swiglu_split_bwd`, 2–3 bindings), `vec4` when aligned, recomputing `sigmoid(gate)` in backward registers without saving `silu(gate)` |
| RoPE2d & fused QKV+QK-RMSNorm+RoPE2d | `kernels::rope::{rope2d, qkv_qk_norm_rope2d_fwd, qkv_qk_norm_rope2d_bwd}` (`rope/{mod,qkv,qkv_shader}.rs`) | f32, f16 activations; independent f32, f16 weights & trig tables (f32 arithmetic) | fused 2-D spatial rotary embedding over `[B * H, h, w, 4 * q]` (`rope2d.wgsl`, `vec4` when `q % 4 == 0`, single-dispatch forward `sign = +1` and adjoint backward `sign = -1`) and single-dispatch QKV split + `ldexp` scale-safe QK-RMSNorm + 2-D RoPE forward (`qkv_norm[_rope2d]_fwd[_rstd]`) with fused `dQKV` + split-K `(32, 8)` `dW_Q`/`dW_K` backward (`qkv_norm[_rope2d]_bwd_{dx,dw}`) |
| FlashAttention (+ key-padding mask) | `kernels::flash_attn::{flash_attn_forward, flash_attn_forward_masked, flash_attn_backward, flash_attn_backward_masked}` (`flash_attn/{mod,coop_wgsl,fwd_coop,bwd_coop,scalar_sg,fwd_scalar,bwd,bwd_scalar,tests}.rs`; `folo_gpu::{try_flash_attn_key_mask, try_vit_qkv_flash_attn_key_mask, try_vit_qkv_bias_flash_attn_key_mask}` in `backend/flash_attn.rs`) | f32, f16 (online f32 softmax & `[B, H, N_q]` f32 `LSE`; optional `[num_win, N_kv]` f32 key mask) | fused online-softmax FlashAttention-2 forward & atomic-free backward without materialising `[B, H, N_q, N_kv]`: `coop_mat16x16<f16> -> f32` Tensor-Core path (`hd ∈ {16, 32, …, 128}`) across all sequence lengths `N` with zero shared-memory transposes, register-resident `A` fragments, one shared-memory buffer per tile, all of it staged in `vec4`s, non-contracted `no_fma` logit scaling, forward `BR ∈ {16, 32, 64}` / `BC ∈ {32, 64}` with `f32` register accumulators and `32768.0` (`2^15`) `P` prescaling (peaked-softmax-safe), backward `OUTER ∈ {16, 32, 64}`, key tiles that a mask hides completely skipped, `vec4` `bwd_d` (plus `flash_attn_bwd_d_ld` packing interleaved `vec2<f32>` `(LSE, D)` so masked `bwd_dkv` stays within `≤ 8` storage buffers, and `flash_attn_bwd_d[_ld]_copy`, which also writes a head-contiguous copy of a `[B, N_q, H, hd]` `dO` for `bwd_dkv` into the `dQ` buffer), and subgroup-uniform finite-max `P^T`/`dS` dynamic scaling (targeting `16384.0` in `f16`, `GradScaler(65536)`- and peaked-softmax-safe with per-element `NaN`/`Inf` isolation; a causal tile stages `NaN`/`Inf` rows that some of its rows must not see as zeros and adds them to the rows that do see them after the loop), plus optional zero-copy broadcast per-window key-padding masking (`win_idx = (bh / H) % num_win`, zeroing masked `K`/`V` rows before MMA/dot and masked `dK`/`dV` epilogues so non-finite padded keys never leak, and likewise the `Q`/`dO` rows and `dQ` epilogue of queries left with no visible key by `causal` + mask) across Tensor-Core `coop_f16`, `vec4` tiled `f32`/`f16` (32-wide subgroup shuffles with two rows per thread, `RR = 2`, or a portable shared-memory tree with `≤ 16 KiB` on `hd ≤ 64`), and general streaming (`hd ≤ 1024`) paths |
| GroupNorm (+ FiLM + GELU/SiLU) | `kernels::group_norm::*` (`group_norm/{mod,shader,split,split_shader}.rs`) | f32, f16 activations; f32 or f16 per-channel & per-`(n, c)` FiLM params; f32 stats & param/FiLM grads | NCHW `[N, C, H, W]`, `HW_VEC4` (`hw % 4 == 0`) and cross-channel `VEC4` (`(c/g · hw) % 4 == 0`) loads/stores, 1-barrier 32-wide subgroup reductions with a portable shared-memory tree fallback, extreme-scale `ldexp` guard, optional zero-copy strided `(offset, row_stride)` FiLM `(1 + scale) * y + shift` and `GELU`/`SiLU` epilogue in one dispatch, recomputing pre-activation `z` in backward registers, coalesced split-K per-channel `(N, H, W)` reduction (`gn_bwd_*` / `gn_act_bwd_*`), and single-read per-`(n, c)` FiLM+param reduction (`gn_film_bwd_nc` + `gn_film_bwd_reduce_{c,nc}`). Small/medium groups (`units ≤ GN_CACHE_MAX`) or wide batches (`N·G ≥ 256`) run 1 workgroup per `(n, g)` with register caching up to 4 units; low-`N·G` large-plane shapes (`N·G < 256`, `units > GN_CACHE_MAX`) automatically dispatch the spatial-split two-pass path (`group_norm_{stats_part,apply_split}.wgsl` and generated `group_norm/split_shader.rs`, `S ≤ 32` spatial chunks per group, zero-barrier warp merge in backward `dx`, packing `(mean, rstd_s, scale)` into `PART` so FiLM stays within 8 storage buffers; tested in `tests/group_norm_split.rs`) |
| GEMM | `kernels::gemm::gemm` (`gemm/{mod,config,shader,tile,thin,split}.rs`) | f32, f16 (`OUT_F32` for `f16 → f32`) | `alpha·op(A)·op(B) (+ row/col bias) → act`; A, Aᵀ, B, Bᵀ; two-level batch with arbitrary offsets and strides (stride 0 broadcasts); f16 storage with f32 accumulation; thin-`M` warp-per-column `gemm_thin` (`M ≤ 8` F32/F16-noTC or `M ≤ 4` F16-TC, `!trans_a && trans_b`, `K ≥ 64`, 32-wide `subgroupAdd` / portable shared-memory tree fallback), compact low-occupancy tiles (`16×32`, `32×16`, `32×32`, `32×64`), and plain-GEMM Split-K (`gemm_split_finish[_res]`, shared with `coop_gemm`); backs `matmul` and `matmul_as` |
| conv2d | `kernels::conv::conv2d` | f32, f16 | NCHW; stride, padding, dilation, groups; fused bias + activation. Implicit GEMM, a pointwise GEMM fast path for 1×1, [shared 3×3 rows](#sharing-image-rows-in-flow-models), and direct depthwise kernels: at stride and dilation 1 with at most 49 taps, [row blocks](#batchnorm-bands-and-depthwise-row-blocks) of up to 4×4 outputs per invocation; otherwise 4 adjacent outputs of a row per invocation, the window unrolled by the generator |
| tensor-core GEMM / conv2d | `kernels::coop::{gemm, conv2d}` | f16 in; f16 or f32 out | cooperative matrices (16×16×16, f32 accumulation), the same GEMM / implicit-GEMM conv contract and fused `alpha` + bias + activation; `gemm::gemm` and `conv::conv2d` route eligible f16 problems here when the context has [tensor cores](#tensor-cores-cooperative-matrices) on (except `M ≤ 4` thin-`M` projections on `gemm_thin` and thin 3×3 SiLU/RGB inference heads on `conv_halo_*`), and so do the f16 conv gradients (`CONV_MODE` 2 / 3, split-K, below) |
| max_pool2d (values only) | `kernels::pooling::max_pool2d` | f32, f16 | kernel / stride / padding / dilation; padding never wins (−∞); floor mode; whole-plane `PLANE_VEC4` (`PLANE_CAP=256/512`) and 32×16 `TILED_VEC4` separable paths for same-padded stride-1 `{3,5,7}` kernels with `w % 4 == 0` (e.g. SPPF 5×5, 3×3), 16×16 scalar tiled fallback for other stride-1 dilation-1 kernels `2..=7`, and `S2_VEC4` for 2×2 stride-2 unpadded even-width planes. Also backs `GpuBackend::max_pool2d_values` during inference (`no_grad`), skipping `i64` index buffer allocation and writes when the window passes the kernel's limits (falling back to indexed `max_pool2d` and discarding indices otherwise) |
| SPPF 3-stage max-pool-and-concat | `kernels::pooling::sppf_maxpool3` (`folo_gpu::try_sppf_maxpool3`) | f32, f16 | single-dispatch `[B, C, H, W] → [B, 4·C, H, W]` fusing `cat([x, maxpool5(x), maxpool5²(x), maxpool5³(x)], dim=1)` bit-identically (including `NaN` propagation, 2 storage buffers, `≤ 16 KiB` workgroup storage, `grid_1d` so `dispatch_z == 1`): `MODE = 0` whole-plane `vec4` (`PLANE_CAP = 100` using 3.2 KiB with hoisted geometry/unrolled stages for `20×20` / `12×20`, plus `256` / `512` up to `40×40`), `MODE = 1` whole-plane scalar (`PLANE_CAP ∈ {256, 512, 1024, 2048}`) for odd/non-4-multiple widths, and `MODE = 2` `16×16` tiled (`28×28` + `28×24` = 5,824 B SMEM) for arbitrary larger planes |
| upsample_nearest2d | `kernels::layout::upsample_nearest2d` | f32, f16 | any output size (`src = dst · in / out`, as in PyTorch `nearest`), with a dedicated `upsample_2x_vec4` fast path for 2×2 upsampling on even input widths (`vec2<T>` load → two `vec4<T>` stores across consecutive rows) |
| space_to_depth_2x2 | `kernels::layout::space_to_depth_2x2` | f32, packed f16 (no `shader-f16`) | lossless 2×2 block-major `[4, C]` space-to-depth (`[B, C, 2·oh, 2·ow] → [B, 4·C, oh, ow]`, matching ONNX `SpaceToDepth(2)`): single-dispatch, zero-atomic, 2 storage buffers (`vec4<u32>`→`vec2<u32>` / `vec2<u32>`→`u32` for f32, packed-`u32` even-width coalesced and odd-width output-word-driven paths for f16) |
| concat | `kernels::layout::copy_rows` | f32, f16 | any dim, via row-blocked copies; a single block becomes a buffer copy; f16 blocks need even lengths and offsets |
| permute / transpose | `kernels::layout::permute` | f32, f16 | dims are coalesced; batched 2-D transposes (NCHW ↔ NHWC) go through a padded 32×32 tile, everything else through a generic strided copy |
| cast | `kernels::layout::cast` | f32 ↔ f16 | packed words; needs no `shader-f16` |
| strided gather | `kernels::strided::gather_strided` | any (1/2/4/8-byte) | make-contiguous of any view (offset, strides, stride-0 broadcast); dims coalesced; contiguous views become a buffer copy; fast paths in `kernels/strided/fast.rs` cover 16-byte `vec4<u32>` strided copies and shared-memory padded 32×32 batched 2-D transposes; word-aligned sub-word views (even f16 runs, u8 runs of four, aligned offsets/outer strides) copy as `u32` words; other sub-word elements assemble one output word per thread |
| strided scatter | `kernels::strided::scatter_strided` | any | `copy_into` (cat, pad, view gradients, `copy_from`); 16-byte `vec4<u32>` fast path when aligned (`kernels/strided/fast.rs`); word-aligned sub-word views (e.g. concatenating f16 feature maps with even `H·W`) write as `u32` words; other sub-word elements use `atomicAnd` / `atomicOr` on their own bits |
| fill / cast / batched cast | `kernels::strided::{fill_words, cast}`, `kernels::cast_many::cast_many_f32_to_f16` | any (`cast_many`: f32 → f16) | `full` with 16-byte `vec4<u32>` fill (`fast.rs`), a two-word pattern (`i64`), or `clear_buffer` for zeros; casts between all five dtypes with Rust `as` semantics (truncate, saturate, NaN → 0), plus a branchless integer `vec4` `f16 ↔ f32` cast (`fast.rs`: 16 B ↔ 8 B normal/zero vector path with exact IEEE-754 RNE / subnormal / ±inf / NaN fallback, no `shader-f16` required); `cast_many_f32_to_f16` (generated in `kernels/cast_many.rs` reusing `strided::FN_F16_ENCODE`) fuses up to `min(16, max_storage_buffers / 2)` `(src_f32, dst_f16)` pairs per dispatch (`≤ 4` pairs / 8 storage buffers on WebGPU), partitioning 4-aligned (`vec4<u32> → vec2<u32>`) and unaligned tensors bit-exact with `half::f16::from_f32` to refresh AMP parameter `F16` shadows after optimizer steps |
| index_select / gather | `kernels::strided::{index_select, gather}` | any | `i64` or `u32` indices (with a 16-byte `vec4<u32>` `index_select` fast path in `fast.rs`); out-of-range indices give zeros |
| index_add / scatter_add | `kernels::strided::{index_add, scatter_add}` | f32 | no float atomics: a stable merge sort orders the source positions by index (`index_order`), then one invocation per destination adds its sources in ascending position (`index_add`), so repeated indices give the same bits on every run, in the CPU backend's order; out-of-range indices skipped |
| compact shared-index gather | `kernels::strided::{gather_last_shared, gather_last_shared_backward, gather_last_shared_backward_with_buckets}` (`folo_gpu::try_gather_last_shared`) | f32 (compact `u32` `[B, E]` indices; f16 upstream grad cast to f32 in backward) | Opt-in training gather for `SparseQueryRefiner` reading `IDX[b, e]` directly across all `D` channels (`VEC4` when `E % 4 == 0`, OOB `idx >= HW` writes `0.0`) and pinning only compact `IDX` on the autograd tape via `Tensor::custom_op_only_saved` (never expanding `[B, D, E]` indices or pinning input activations). Backward is bit-exact deterministic with zero float atomics: zeroes a packed `vec4<u32>` occupancy bitmap `[B, ceil(ceil(E/32)/4), R, 4]` (using `DIRECT` `R == HW` for `HW <= 128` whenever device limits allow, promoting `129 <= HW <= 512` to `DIRECT` when its bitmap is at most 16 MiB, else using power-of-two `R <= 128` adaptively halved to fit storage limits), marks `e` bits with one integer `atomicOr` per `(b, e)` tap (`gather_last_shared_bwd_mark`, zero channel replication), then scans 2×-unrolled `vec4<u32>` bitmap groups in strictly ascending `e` order with one writer per destination (`gather_last_shared_bwd_accum`, skipping `clear(DP)` + `IDX` reads and tiling 4 channels per thread via `C4` when `DIRECT`, `D % 4 == 0`, and `B·(D/4)·R >= 4096`) |
| strided elementwise | `kernels::ew::elementwise` | f32, f16 (f32 arithmetic; a `where` condition stays f32 / u8) | folo-core's unary ops and their gradients, binary ops and comparisons, `where` (f32 or u8 mask); every operand a strided view read in place, with `vec4` fast paths for both contiguous and inner-broadcast (stride-0) operands (splatting broadcast operands and unpacking 4 `u8` condition bytes per `u32` word); each generated shader prunes unused op cases and helpers, emitting only the active `(KIND, OP)` body |
| arg-reduce | `kernels::reduce::arg_reduce` | f32 → i64 | first max / min, NaN wins (the backend runs f16 inputs on an f32 copy) |
| split reduce | `kernels::reduce::{reduce_split, reduce_split_as}` | f32, f16 (including mixed `f16 ↔ f32`) | long rows (`r ≥ 8192`, nominal chunk `≥ 1024` elements) and columns (`r ≥ 128`, nominal chunk `≥ 64` rows, enough chunks for 256 workgroups) that would run in fewer than 256 workgroups, across sum, mean, max and min, in two passes using ceiling-division chunks (no empty tiles for prime/odd `r`; the clamped final chunk can be slightly smaller). Columns split much sooner because only four invocations walk each one: summing a bias gradient over `[4096, 1152]` in one pass is 5 workgroups of 1024 dependent reads; partials between passes are f32 and pass 2 scales `Mean` by `1 / r` and stores in the requested output dtype |
| softmax (any dim) | `kernels::reduce::softmax_dim` | f32, f16 | online `softmax` row kernel whenever `inner == 1` (the last dim, or a non-last dim followed only by size-1 dims); `softmax_cols` otherwise (caches `D ≤ 32` columns such as DFL `reg_max = 16` in a per-thread local array for 1 global read and 1 `exp` per element, and uses 2-pass online softmax for larger `D`) |
| top-k | `kernels::reduce::topk` | f32 → (f32, i64) | sorted, ties by index, `total_cmp` order (`-0.0 == +0.0`, preserving raw `f32` bits); zero host-device syncs, `ForwardPlans`-compatible, and WebGPU-portable (`≤ 4` storage bindings, `≤ 12.1 KiB` workgroup storage, 256-thread workgroups): single-read shared-memory bitonic sort for `d ≤ 512`, `k`-pass selection for tiny `k ≤ 2` above, radix-select (`11+11+10`-bit `2048`-bin for `k ≤ 512` and `10+10+10+2`-bit `1024`-bin for `512 < k ≤ 1024`, with `cand_total ≤ n_pad_k` early exit, exact radix index tie-breaking, and 2-stage chunk split `topk_split` → `topk_merge` when `rows < 64` and `d ≥ 4096`) + shared-memory bitonic sort for `3 ≤ k ≤ 1024`, and radix-select gather (`topk_radix` `SORT_CAP=0`, or `topk_bitonic_init` when `k == d`) + blocked 1024-element local/global bitonic sort (`topk_bitonic_local`, `topk_bitonic_step`, `topk_finish`) for `k > 1024` |
| pooling + gradients | `kernels::pool_grad::*` | f32; max pooling with indices, `avg_pool2d`, their backwards, and upsample backward also native f16 (summed in f32) | max pooling with indices and its gather backward (whole-plane `PLANE_VEC4` for same-padded stride-1 `{3,5,7}` kernels with `w % 4 == 0` and `h·(w/4) ≤ 512` — 128-thread `PLANE_CAP=256` covering `20×20` SPPF and 256-thread `PLANE_CAP=512` covering `40×40` SPPF when workgroup storage permits — 32×16 `TILED_VEC4` for larger `w % 4 == 0` planes, 16×16 scalar tiled fallback for other stride-1 `2..=7` windows; value-only inference max pooling routes to `kernels::pooling::max_pool2d` with the same `PLANE_VEC4` / `TILED_VEC4` / 16×16 / `S2_VEC4` tiers when within its window limits), native f32/f16 `avg_pool2d` and backward (`pool_2x2_s2_vec4` and `avg_2x2_s2_bwd_vec4` fast paths for exact 2×2 stride-2 unpadded planes with even output width `ow % 2 == 0`, i.e. input `w % 4 == 0`; direct `GpuBackend::avg_pool2d` falls back to an f32 copy when `shader-f16` is absent, while `Tensor::avg_pool2d` rejects f16 before reaching the backend), adaptive avg pooling and backward (f32; 1×1 GAP forward routes through `reduce::reduce_split` and backward through `vec4` `adaptive_gap_bwd`), upsample backward (`pool_2x2_s2_vec4` fast path for 2×2 even widths, with zero-copy `STRIDED` channel-slice support for `cat` backward gradients) |
| conv2d gradients | `kernels::conv::{conv2d_backward_input, conv2d_backward_weight, conv2d_backward_weight_as}` | f32, f16 (f32 accumulation; the weight gradient also f16 → f32) | implicit GEMM (`CONV_MODE` 2 / 3) with tap masks, fused 2×2 sub-pixel stride-2 input gradients (`conv2d_subpixel_pack` + `SUBPIXEL` epilogue), division-free `vec4` per-image split-K `A·Bᵀ` GEMM for 1×1 weight gradients, `conv2d_wgrad_reduce` (`vec4` partial-slab reduction), a transposed-A GEMM (`TRANS_A = true`, tensor-core when enabled and accepted, else regular generator) for non-depthwise unpadded 1×1 stride-1 dilation-1 input gradients, and direct depthwise backward kernels (`kernels/conv/depthwise.rs`, dispatched first: for `kh·kw ≤ 49` at stride and dilation 1, `dX` and `dW` use the [row blocks](#batchnorm-bands-and-depthwise-row-blocks) of `kernels/conv/dw_rows.rs`; `dX` at stride 2 is unrolled per phase; other strides and dilations take one output or tap at a time. `dW` uses 1-barrier 32-wide subgroup reductions when subgroups are active, with a portable shared-memory fallback). Non-depthwise f16 gradients run on tensor cores when enabled and accepted, else on the regular generator with f16 storage; split-K partials are f32 either way |
| train-mode BatchNorm + activation | `kernels::norm::{batch_norm_forward_strided, batch_norm_backward_strided}` | f32 or f16 data (`BnDesc::dtype`); parameters, statistics and sums f32 | NCHW, statistics over `N·H·W`, with zero-copy `STRIDED` channel-slice views across all tiers so `narrow`/`chunk` gradients from `cat` backward avoid pre-copies. Single-dispatch register-cached `bn_fused_fwd`/`bn_fused_bwd` (`REGS=4/8`, up to 2,048 `vec4` units = 8,192 elems/ch; `WG=512, REGS=4` in backward when `1024 < m_u ≤ 2048` and `C ≤ 256` to halve register pressure) reads `X` (and `G`) once; streaming 2-pass `WG=512` single-dispatch (`REGS=0`, up to 6,400 units = 25,600 elems/ch when `C ≥ 32` and 25,600 units = 102,400 elems/ch when `C ≥ 64`) runs anchor-centered Welford/Chan or 2×-unrolled `dw`/`db` in Pass 1 and normalizes/`dx` from L2-warm tensors in Pass 2 with zero intermediate buffers; what these tiers leave and, in the backward, everything the register-cached tier leaves runs in [channel bands](#batchnorm-bands-and-depthwise-row-blocks) (`bn_band_fwd` + `bn_band_stats` when `X + Y` exceeds 96 MiB, `bn_band_bwd` + `bn_band_sums` when `X + G + dX` exceeds 80 MiB); the rest uses the 3-dispatch split-K path (`bn_stats` + `bn_finalize` + `bn_apply`, `bn_bwd_reduce` + `bn_bwd_finalize` + `bn_bwd_dx`) with NCHW-ordered `(C, chunks)` reduction grids and division-free 2-units/thread 3D-grid apply/dx. Subgroup variants use 32-wide subgroup reductions (1-barrier in `bn_fused_bwd`, the band sums and results and the 3-dispatch reduction kernels; 2 barriers where a band is written; 2 barriers in streaming `bn_fused_fwd` and 3 in register-cached `bn_fused_fwd`), with a portable shared-memory tree fallback. Identity, SiLU or ReLU |
| Muon (MuSGD) | `kernels::muon::muon_step_many` | f32 | MuSGD's Muon update of every matrix-shaped weight in `2 · ⌈n / 16⌉ + 3 · steps + 2` (+ 1 when step-0 Schatten-4 spectral rescaling is enabled, or `2 · ⌈n / 16⌉ + 4 · steps + 3` for `Polar3-CS9` with step-0 Schatten-8) dispatches per group of `n` (under Polar-FOLO / Polar3-CS9, `decay` and `decay.cls` fuse into a single call when they share `(μ, nesterov, cautious)` — folding `lr` into `scale` in the plain path, or passing per-matrix `neg_lr` via `TBL` when NorMuon or Cautious is active so `v` is never scaled by `lr`; legacy `ns5` keeps per-group calls for exact pre-Polar semantics): a multi-tensor gather (the Nesterov mix of momentum and gradient, each matrix oriented rows ≤ cols with 4-aligned zero-padded row strides into one workspace sorted longest-column first, plus an overflow-safe power-of-two-scaled (`2^-80`) partial sum of squares per 256 padded elements under Polar-FOLO / Polar3-CS9 (`schatten4 || cs9`; legacy `ns5` keeps the unscaled norm)), the Frobenius norms (`muon_norm`) and division (`muon_divide`), optional step-0 Schatten-4 spectral norm (`muon_s4`, one workgroup per matrix into the table's scratch tail) or step-0 Schatten-8 spectral preconditioning + `S₀` formation (`muon_s8` / `S8_FORM_S0` for `Polar3-CS9`), then per polynomial step grouped `vec4<f32>` GEMMs (`muon_gemm`, generated in `kernels/muon/shader.rs`) with XOR-swizzled bank-conflict-free shared memory and double buffering (falling back to single-buffered on 16 KiB WebGPU adapters): `A = X·Xᵀ` and `Bm = b_k·A + c_k·A·A` (or for `cs9`: `S = δ·I + γ·A + A²` with `DIAG_BIAS`, and in-place `Bm = η·A + c₄·S²` with `INPLACE_SR` / step-0 `S8`) on upper-triangle 32×32 (K-depth 32) tiles with single-operand diagonal reuse and register-transposed mirrored lower-triangle stores (bit-exact symmetry), and `X' = a_k·X + Bm·X` on 64×64 (`max_r ≤ 256`) or 64×128 (`max_r > 256`) tiles; finally a multi-tensor `p = p · 1 + (X · scale) · (−lr)` back in each weight's layout — or, when NorMuon (`normuon_beta2`) and/or Cautious (`cautious`) are active, fused post-processing in `kernels/muon/post.rs`: `muon_normuon_rowsq` (per-row sum-of-squares, coalesced for both `trans` and `!trans`), `muon_normuon_update` (in-place per-row EMA `v` update and Frobenius-preserving row scales `frob_scale / sqrt(v + eps)`), `muon_cautious_count[_norm]` (exact `same_sign(O, g)` active count via workgroup reduction + `atomicAdd` and NaN-safe in-place masking into `X`), and `muon_apply_{norm,cautious}` — plus single-dispatch fused depthwise Polar LMO kernels (`muon_dw_lmo`, `muon_dw_lmo_caut`, `muon_dw_lmo_norm`) for `[C, 1, kH, kW]` weights. Workspaces of all matrices in a run must fit one storage binding (`min(max_buffer_size, max_storage_buffer_binding_size)` and `u32` indexing), so `partition` runs them in consecutive groups; a device with fewer than 5 storage bindings per kernel, or a matrix whose workspace alone is past the limit, declines the whole call before anything is written (`Error::NotSupported`), and MuSGD runs the tensor ops instead. Reached through `Backend::muon_step_many` |
| optimizer & EMA updates | `kernels::optim::{optimizer_step, optimizer_step_many, optimizer_step_many_hetero, ema_update_many}` (`optim/{mod,step}.rs`) | f32 | in place, one thread per element (`vec4` fast paths partitioning 4-aligned and unaligned tensors): SGD (momentum, Nesterov, coupled/decoupled decay, plus fused two-pass `optim_cautious_count` + `optim_cautious_apply` for `SgdCautious` and `SgdDecoupledCautious`), AdamW (decoupled decay, bias corrections), and `p = a·p + b·g` for EMAs and gradient accumulation, in the op order of folo-nn's CPU loops. `optim_many` updates up to `min(16, storage_slots / (2 + states))` homogeneous tensors per dispatch (falling back to single-tensor when `j_max < 2`); `optim_many_hetero` packs heterogeneous LLRD parameter groups (different per-tensor `lr`, `wd`/`decay`, `step_size`, and optional per-tensor `bc2_sqrt`) into one dispatch up to `J ≤ 14` (`11` with `PER_BC2 = true`) for `AdamW` and `J ≤ 15` for `Sgd`/`SgdDecoupled` using balanced compile-time binary search over uniform tables and a single hoisted compute body, cleanly capped for 8-buffer WebGPU adapters (`J ≤ 2..4`) and falling back to single-tensor below; `ema_update_many` packs up to `min(30, storage_slots / 2)` `(ema, src)` pairs per dispatch (`≤ 4` pairs on 8-buffer WebGPU) |
| clipping reductions + scale | `kernels::optim::{norm_partials_many, reduce_scaled_norm, reduce_scaled_norm_clip, scale_many}` (`optim/norm.rs`) | f32 | global-norm clipping over many gradient buffers: `norm_partials_many` (up to 16/dispatch) produces legacy two-pass `max(|x|)` / `((x · h) · h)²` partials; `reduce_scaled_norm` and `reduce_scaled_norm_clip` (`norm_scaled_{part,clip}`) reduce power-of-two scaled `(scale_w, sum_sq_w)` partials from `unscale_check_and_norm_many` into `(scale, sum_sq)` or `(finite_scalar, f1, f2)` (with overflow/underflow-free balanced power-of-two clip factors `(f1, f2)`) in 1–2 dispatches (1-barrier 32-wide subgroup reductions with portable shared-memory tree fallback); `scale_many` packs up to `min(30, storage_slots - 2)` buffers per dispatch and exits immediately per workgroup when `f1 == 1.0 && f2 == 1.0` (saving full-VRAM read+write on unclipped AMP steps) |
| unscale + overflow check / fused unscale+norm | `kernels::optim::{unscale_check, unscale_check_many, unscale_check_and_norm_many}` (`optim/norm.rs`) | f32 | mixed precision's loss-scaler step: `unscale_check(_many)` computes `x *= 1 / S` in place and `atomicOr`s a shared `u32` flag on non-finite results (coalesced via `subgroupAny` to at most one atomic per 32-wide subgroup; up to `min(30, storage_slots - 1)` buffers per dispatch); `unscale_check_and_norm_many` fuses unscaling, optional per-workgroup `lid == 0` `FLAG` overflow detection, and overflow/underflow-safe power-of-two-scaled `vec2<f32>(scale_w, sum_sq_w)` L2-norm partial reduction (2-barrier 32-wide subgroup or portable tree reductions in workgroup-uniform control flow) into a **single VRAM pass** over all gradients (up to `min(30, storage_slots - 1 - has_flag)` buffers per dispatch, `≤ 6..7` on 8-buffer WebGPU), eliminating the second full-VRAM gradient read whenever `GradScaler` and `clip_grad_norm > 0` are active together |
| task-aligned assigner | `kernels::detect::{init_ignore, assign}` | f32/f16 per head output (`F32` compute; widened to `F32` when `!shader-f16`) / u32 | With active targets, assignment takes five dispatches, six with either ignore regions or STAL, and seven with both. When any image has uncertain boxes, `tal_ignore.wgsl` runs first. Each thread initializes one anchor in `DENSE` from packed regions. A negative score masks the specified class, or all classes where distinct ignore classes overlap. Active positives overwrite both words. With no active targets, only the optional ignore pass and decode run. The regular passes (docs/MODEL.md §7.3) are DFL decode of every anchor (`tal_decode.wgsl`, four anchors per thread when `A` is a multiple of 4), one workgroup per gt (`tal_topk.wgsl`) that scans its candidates, scores `u = max(CIoU, 0)` (or scale-adaptive Plain-IoU + NWD) and `m = score^α · u^β` and keeps its top k by `(m desc, anchor asc)` (per-thread sorted lists merged by a k-round tournament; when `stal_min_px > 0`, specializes with `HAS_STAL = true` to apply STAL `max(u, NWD_C)` similarity and nearest-center candidate backfill on small targets with `sqrt(w · h) < stal_min_px`); two atomic passes (`tal_owner.wgsl`) for the conflicts (largest `u`, then the smallest gt index); the soft targets `t = m · u_max / (m_max + eps)` per gt and a dense per-anchor `(label, t)` map (`tal_targets.wgsl`); and when `stal_min_px > 0`, a per-image `tal_stal_rescue.wgsl` pass (one 256-thread workgroup per image) that lifts zero-scored small-target positives, rescues starved small targets up to `min_k` matches via `probe_k` then wide nearest-center fallback, and updates `PICK`, `SLOT`, and `DENSE` in place. When any image passes `ImageGt::weights = Some(...)`, `meta` appends a `[B, G]` f32 weight table (padding/unweighted images filled with `1.0`) and `tal_targets.wgsl` (or `tal_stal_rescue.wgsl` when STAL is active, after rescue) specializes with `HAS_WEIGHTS = true` to multiply `t` by the matched GT's weight (unweighted and `stal_min_px == 0` runs omit `HAS_WEIGHTS`/`HAS_STAL` with zero extra words or dispatches). Same decisions as `folo_vision::assign` |
| detection loss | `kernels::detect::{bce_forward, bce_backward, box_terms, combine}` | f32/f16 per head output, each gradient in its output's dtype (`F32` compute; widened to `F32` when `!shader-f16`) | §7.4: fused classification forward/backward (`det_bce_fwd.wgsl`, `det_bce_bwd.wgsl`) specialized for BCE/MAL (`cls_loss_kind = 0`), Varifocal Loss (`1`), or Quality Focal Loss (`2`) against the dense targets: a thread reads the targets of its anchors once for 8 classes, four anchors at a time when `A` is a multiple of 4 (`detect_lanes.wgsl`, the scalar path's operations in the same order: tested to give the same bits on Vulkan, and within `1e-5` elsewhere, where a driver may round the two widths differently); with a weight per class (`detect::detection_loss_weighted`) the same shaders are built as `det_bce_fwd_cw` and `det_bce_bwd_cw`, with one more read-only buffer; CIoU (`box_loss_kind = 0`), R-PIoU (`1`), or S-AEIoU (`2`, `saeiou_loss_f` + `inv_sqrt_1p_sq`) plus DFL / OT-DFL / CRPS-DFL (`dfl_crps_weight`) per positive in `det_box.wgsl` (separate forward and hand-written backward `MODE` dispatches, one thread per pick slot forward and one per slot and side backward — forward caches raw logits `x_raw` once per anchor, reuses `1 / z` for softmax normalization, and writes loss terms, while backward consumes the combine kernel's statistics; OT-DFL slots outside the f32-safe range fall back to exponent-split arithmetic over one prefix and one suffix log-sum-exp scan per side); a one-workgroup fixed-order reduction to the reported items, the total and the backward scales. Shared WGSL minimax math in `detect_common.wgsl`: `fexp` (`fma` + `1.5·2^23` bit-trick rounding + degree-5 minimax), 4-term Remez `log1p_unit` (`max rel err 1.03e-8`, avoiding WGSL `log`'s `2^-21` error near 1), and branch-free single-division 3-region Remez `atan_wh` |
| auxiliary detection losses (IoU quality & GO-LSD) | `kernels::detect_aux::{iou_forward, iou_backward, golsd_forward, golsd_backward, aux_reduce}` (`folo_gpu::detect::{iou_quality_loss, go_lsd_loss}`) | independent f32/f16 per operand (`F32` compute & scalar output; casts `F16` to `F32` when `!shader-f16`) | Zero-sync auxiliary training losses operating directly on device `Assignment` (`META`/`PICK`/`SLOT`) and `DeviceLoss::stats` (`stats[7] = max(Σt, 1)`, propagating `NaN` when `stats[6] != 0`): `det_iou_{fwd,bwd}` decodes detached `BOX` DFL expectations in registers (`R ∈ 2..=32` register-cached), computes detached plain IoU against matched GT boxes, evaluates weighted BCE `w · (softplus(z) − z · target_iou)` on active positive slots, and writes race-free TAL-unique gradients directly into `D_IOU` (`box_raw` receives `None`); `det_golsd_{fwd,bwd}` computes temperature-scaled KL divergence `w · Σ_{side,r} p_t · (log p_t − log p_s)` from detached final DFL logits into earlier `LoopedFdrHead` `early_box_raw` logits (`R ∈ 2..=32` register-cached; 1 thread per `(slot, side)` in backward writing race-free `D_EARLY`, `final_box_raw` receives `None`); shared 1-WG 256-thread `det_aux_reduce` (`subgroupAdd` + portable shared-memory tree fallback, zero atomics) scales and outputs the `F32` scalar loss |
| DFL stats | `kernels::detect::dfl_stats` (`folo_gpu::detect::dfl_stats`) | f32, f16 → f32 | fused single-pass `det_dfl_stats` (`dfl_stats.wgsl`, `R ∈ 1..=32`, `MOMENTS` / `ENT` spec flags): reads `BOX [B, 4·R, A]` once into per-thread registers per side and writes `OUT [B, ch, A]` (`ch = (MOMENTS ? 8 : 0) + (ENT ? 1 : 0)`: 4 means, 4 second moments, and/or 4-side mean Shannon entropy via `fexp` and `log_ge1`), replacing multi-op tensor compositions in `dfl_stats_with` |
| distillation loss | `kernels::distill::*`, `kernels::distill_feat::*` (`folo_gpu::distill::{distill_loss, distill_loss_with_context, distill_loss_with_background_scale, cwd_loss, vfm_cosine_loss}`) | logit KD: f32 student, f32/f16 teacher; CWD & VFM: independent f32/f16 per operand (f32 math) | §8.9: fused class KL (optional BCKD and background scaling reuse the dense assignment without extra dispatches or readback) and temperature-scaled DFL KL forward + closed-form backward against a frozen teacher (`det_kd_cls_fwd`, `det_kd_cls_bwd`, `det_kd_dfl`, `det_kd_combine`, plus `det_kd_gt_verify` when `distill_loss_with_context` is given a matching GT assignment with `gt_verify = true`; decodes f16 teacher words bit by bit without requiring `shader-f16`); fused Channel-Wise Knowledge Distillation (`cwd_fwd`, `cwd_combine`, `cwd_bwd`: 1 256-thread WG per `(b, c)` channel with `vec4` loads/stores when `H·W % 4 == 0`, register-cached single-read `CACHE_N ∈ {1, 2, 4}` for `P4`/`P5` and streaming 2-pass online softmax `CACHE_N = 0` for `P3`, fused 1-barrier 32-wide subgroup / portable tree dual-state reduction, deterministic 1-WG 3-scale combine, and zero `[B, C, H, W]` intermediates saved on the tape); and fused masked VFM cosine feature distillation (`vfm_fwd`, `vfm_combine`, `vfm_bwd`: 100% coalesced `vec4`/scalar per-spatial-cell 64-thread WGs looping 4×-unrolled over `C` in 3 registers with masked-out `NaN`/`Inf` isolation, 1-barrier workgroup + 1-WG deterministic combine with zero float atomics, and barrier-free coalesced backward reading GPU `denom` with zero host sync) |
| [Local RGB feedback](WORLD.md#local-rgb-feedback) | `kernels::vision::rgb_feedback` | f32, f16 (f32 computation) | One invocation per pixel reads the clamped prediction and the newest context frame in a clipped 3×3 window. It writes the corrected RGB triple without modifying either input. Supports batched histories, offsets and plan replay. |
| [Learned RGB feedback](notes/motion-feedback.md) | `kernels::vision::rgb_feedback` | f32, f16 (f32 computation) | One invocation per pixel gathers a 3×3 stencil across the forecast and two history frames. A 32 → 16 → 8 readout mixes the RGB directions. The shader generator embeds the CPU weights as literals, so the recorded plan needs no weight upload. |
| [Forecast midpoints](#forecast-midpoints) | `kernels::vision::forecast_midpoint` | f32, f16 | Average two trajectory outputs before feedback, decoding or activation |
| [Fused GroupNorm + AdaGN/FiLM + Act (`adagn_act`)](#webgpu-portable-fused-world-and-omni-kernels) | `kernels::vision::adagn::group_norm_film_act` (`folo_gpu::group_norm_film_act`, `GpuTensor::group_norm_film_act`) | f32, f16 activations & optional params/FiLM (f32 stats & math) | Inference-only single-dispatch NCHW `[B, C, H, W]` GroupNorm + optional zero-copy strided `(offset, row_stride)` AdaGN/FiLM `(1 + scale) · y + shift` + optional `GELU`/`SiLU` (`adagn_act.wgsl`): 1 workgroup of 256 threads per `(batch, group)`, 32-wide subgroup reductions on register-cached groups (`units ≤ 1024`, `M ≤ 4096` with `vec4`, matching `gn_fwd` bit-for-bit on native GPUs), balanced zero-subgroup 256-thread shared-memory tree on streaming groups and WebGPU/wasm32 adapters, 6 storage bindings (no `STATS` buffer allocation/writes), `HW_VEC4`/cross-channel `VEC4`, 4×-unrolled streaming anchor-shifted moments + Chan tree merge above (`2` reads + `1` write), `ldexp` scale guard, and `ForwardPlans` replay |
| [Fused QK-RMSNorm + 2D-RoPE (`qk_rmsnorm_rope2d`)](#webgpu-portable-fused-world-and-omni-kernels) | `kernels::vision::rope_norm::qk_rmsnorm_rope2d` (`folo_gpu::qk_rmsnorm_rope2d`, `GpuTensor::qk_rmsnorm_rope2d`) | f32, f16 activations; independent f32, f16 weight & trig tables (f32 math) | Inference-only single-dispatch per-head `RmsNorm` + 2-D spatial `RoPE2d` over `[B, H, grid_h · grid_w, D]` (`D ≥ 4`, `D % 4 == 0`, `qk_rmsnorm_rope2d.wgsl`), matching `folo_nn::RmsNorm` + `folo_nn::RoPE2d`: 7 storage bindings (within the 8-buffer WebGPU baseline), portable shared-memory tree reduction (no subgroups), multi-row workgroups (`GRP ∈ {8, 16, 32, 64}` register-cached up to `D ≤ 256`; `GRP = 256` streaming above), `ldexp` scale guard with workgroup-uniform coordination, and `ForwardPlans` replay |
| RGB8 HWC → CHW norm / affine | `kernels::vision::{rgb8_hwc_to_chw_norm, rgb8_hwc_to_chw_affine}` (`folo_gpu::{rgb8_hwc_to_chw_norm_batch, rgb8_hwc_to_chw_affine_batch}`) | u8 → f32, f16 (`F16` requires `shader-f16`: raw kernels return `GpuError::Unsupported`, batch helpers return `Ok(None)`; `F32` works on all adapters) | single-dispatch RGB8 `HWC` → `CHW` conversion computing `f32(u8) * scale + bias` in `f32` before storing to `f32` or `f16` (GPU FMA contraction may shift `f32` endpoints by up to 1 ULP; `f16` matches round-to-nearest); `VEC4` writes 4 contiguous pixels per thread when `H·W`, `src_offset`, and `out_offset` are 4-aligned, scalar otherwise; `BIAS` is omitted from shader specialization and cache keys when `bias == 0.0` (including `-0.0`); `ForwardPlans`-compatible and used by `folo-omni` to map `RGB8` directly to `[-1, 1]` in one dispatch |
| letterbox | `kernels::vision::letterbox_rgb8` | u8 → f32, f16 (the f32 value rounded once) | padding grey or resized image sampled with folo-data's `ResizePlan` (integer box prefilter + 11-bit fixed-point bilinear taps uploaded by the host), times `scale`: bit-exact with the CPU letterbox in f32 (within 1 binary16 ULP in f16). When `fx·fy ≥ 4`, `4·rw·rh > pw·ph`, and the compact `pw·ph` packed-`u32` intermediate fits both per-buffer limits and immediately available VRAM headroom (`MemoryBudget::estimate_headroom`), `letterbox_prefilter` reduces each `fx×fy` block once with a streaming word cache into packed `[R,G,B,0]` words, and `letterbox` samples 4 aligned `u32` corners per pixel with coalesced `vec4<T>` stores when `ow % 4 == 0` and `out_offset % 4 == 0` (also used on same-size non-prefiltered frames; row-uniform `wy == 0` skips unused vertical corners). Smaller prefilters (`fx·fy < 4`), tiny resized outputs, or memory-pressured runs fall back cleanly to 1-pass. Prefilter blocks whose sum could overflow u32 are refused (the caller letterboxes on the host) |
| detection candidates | `kernels::vision::{detect_candidates, detect_candidates_with_iou, detect_candidates_with_iou_stats}` (`folo_gpu::detect_candidates_with_stats`) | f32, f16 → u32 (decoded in f32) | one thread per (image, anchor) (`detect.wgsl`, prepending `detect_common.wgsl` for `sigmoid_f`/`fexp`/`log_ge1`): exploits monotonicity of sigmoid and `clamp(p_cls, 0, 1)^(1 - α) · sigmoid(iou_logit)^α` by scanning raw class logits first (with an explicit `c = 0` NaN bit-test, or bypassing `CLS` directly when `has_iou != 0 && α == 1.0`), evaluating the fused score on the winning logit — and, for an above-threshold winner at `c > 0`, on the previous running maximum to decide whether to rescan `0..best` for an earlier f32 tie; above `conf`, computes the DFL softmax expectation of each side (register-caching `R` logits per side in a single global read when `R ∈ 1..=32`, general two-pass fallback otherwise), optionally computing and packing inline DFL side moments (`m1[0..4], m2[0..4]` when `STATS_MASK & 1 != 0`) and/or 4-side mean Shannon entropy (`ent` when `STATS_MASK & 2 != 0`) from the same register reads, and appends a `detect_record_words(stats_mask)`-word record (`7`, `8`, `15`, or `16` words) with an atomic counter per image (5 storage bindings; aliases `cls_raw` on `@binding(5)` when `has_iou == 0`), eliminating the second GPU↔CPU sync and `det_dfl_stats` pass for `SEBF` / `DFL-Rank` |
| PeakSuppress (`o2o` spatial competition) | `kernels::peak_suppress::{peak_suppress_forward, peak_suppress_backward}` | f32, f16 independently per input (f32 math & `d_alpha`) | single-dispatch `16×16` shared-memory tiled forward (`peak_suppress_fwd`, `18×18` `sh_z`) computing `z - ((max_3x3(z) - z) · sigmoid(gate_logit)) · softplus(alpha)` in `F32` registers; atomic-free deterministic backward recomputing `3×3` row-major first-maximum argmax in shared memory (`20×20` `sh_z`, `18×18` `sh_dg`/`sh_idx`) with finite-weight peak cancellation guard (`peak_suppress_bwd_cls[_alpha]`), 1-barrier subgroup / portable tree `F32` `d_alpha` reduction (`peak_suppress_bwd_alpha_{part,reduce}`, skipping the reduce dispatch when `B · tiles_y · tiles_x == 1`), and channel-looping `18×18` tiled `d_gate_logit` (`peak_suppress_bwd_gate`), saving zero pooling index buffers |
| FOLO v2 FDR & mHC inference + training fusions | `kernels::vision::fdr_mhc::{channel_scale_f32_gate, channel_scale_f32_gate_bwd, fdr_summary, conv1x1_sites_add}`, `kernels::vision::fdr_train::{fdr_summary_bwd, fdr_film_silu_fwd, fdr_film_silu_bwd}`, `kernels::vision::fdr_edge::{fdr_edge_sample_fwd, fdr_edge_sample_bwd, fdr_edge_sample_bwd_as}`, `kernels::vision::fdr_refine::{fdr_edge_summary_fwd, fdr_edge_summary_bwd, fdr_edge_feat_bwd, fdr_half_sum}`, `kernels::vision::fdr_dwfilm::{fdr_dwfilm_pack, fdr_dwfilm_fwd, fdr_dwfilm_bwd}` (`folo_gpu::{try_channel_scale_f32_gate, try_fdr_summary, try_fdr_film_silu, try_fdr_edge_sample, try_conv1x1_sites_add, fdr_refine_supported, fdr_edge_summary, fdr_edge_summary_backward, fdr_edge_feat_backward, fdr_dwfilm_table, fdr_dwfilm, fdr_dwfilm_backward, try_fdr_half_sum}`) | f32, f16 (independent per-operand `F32`/`F16` in `fdr_summary_bwd`, `fdr_film_silu`, and `fdr_edge_sample`; native `shader-f16` + packed-`u32` inference fallback; `!shader-f16` casts `fdr_summary` / `fdr_edge_sample` to `F32` on device preserving autograd and returns `Ok(None)` for `F16` `fdr_film_silu`) | WebGPU-portable single-dispatch inference + differentiable training kernels saving only native-dtype inputs on the autograd tape (`Tensor::custom_op`, zero `[B, C, H, W]` intermediates, `ForwardPlans`-compatible under `no_grad`): `channel_scale_f32_gate` scales NCHW `[B, C, H, W]` by `F32` `[B, C]` gates in one pass (`vec4` when `H·W % 4 == 0`, 3 storage buffers), and `channel_scale_f32_gate_bwd` returns both gradients in one pass with one workgroup per channel plane (no `F32` feature copy on the tape; needs `shader-f16` for `F16`); `fdr_summary` / `fdr_summary_bwd` compute `[B, 4·R, H, W] ↔ [B, 8, H, W]` normalized edge distances, Shannon entropies, and exact analytical Jacobians (register-cached for `R ≤ 32` + dynamic `R = 0` fallback, exact `NaN`/`Inf` propagation); `fdr_edge_sample_{fwd,bwd}` sample `[B, C_e, H, W]` at the 4 clamped boundary midpoints `(x − d_l, y), (x, y − d_t), (x + d_r, y), (x, y + d_b)` in `F32` interpolation arithmetic directly from `[B, 4, H, W]` or `[B, 8, H, W]` scaled summaries with atomic-free gradients (`D_OFF` from each sample's two taps, `D_FEAT` gathered by `fdr_edge_feat_bwd` along each pixel's own row and column, so it does not depend on scheduling, and written in `F32` by `fdr_edge_sample_bwd` or in a chosen dtype by `fdr_edge_sample_bwd_as`); `fdr_film_silu_{fwd,bwd_dx_part,bwd_reduce}` compute `silu(f32(H) · (1 + tanh(G)) + BIAS)` (`vec4` when `H·W % 4 == 0`) with a single-read backward writing `DH` and deterministic atomic-free per-channel partial sums (`subgroupAdd` or portable tree) reduced into `DG`/`DB`; `conv1x1_sites_add` evaluates `1×1` pointwise conv + optional residual add strictly at active candidate sites; the refinement-step kernels are untracked building blocks that `LoopedFdrHead` combines under one autograd node: `fdr_edge_summary_{fwd,bwd}` turn box logits straight into `[B, 8 + 4·C_e, H, W]` (summary + edge samples) and back, adding the residual gradient in the same pass, and `fdr_dwfilm_{pack,fwd,bwd,reduce}` run `silu(dw3×3(silu(PRE + CTX)) · (1 + tanh(γ)) + shift)` over 16×16 workgroup-memory tiles, with all four parameter gradients from one backward pass and a fixed-order reduction (`C_e ≤ 64`, at most 8 storage buffers, no float atomics); `fdr_half_sum` adds two `F16` gradients as `(A + B) / 2` in `F32`, so they cannot overflow when they meet in a shared layer |
| FOLO v2 fused 2-D bilinear point sampling (`SparseQueryRefiner`) | `kernels::vision::bilinear_pts::{bilinear_pts_fwd, bilinear_pts_bwd_coords, bilinear_pts_bwd_feat, bilinear_pts_bwd_feat_with_buckets}` (`folo_gpu::try_bilinear_pts_sample`) | f32, f16 `feat` & `grad_out`; f32 `px`, `py`, `out` (`!shader-f16` casts `F16` inputs to `F32` on device preserving autograd) | WebGPU-portable single-dispatch contiguous-input forward & bit-exact deterministic backward (zero subgroups, zero barriers, zero floating-point atomics, deadlock-free `try_with_views` lock acquisition, `ForwardPlans`-compatible under `no_grad`, wired into `SparseQueryRefiner::sample_9pt_level`): `bilinear_pts_fwd` (4 storage buffers) samples `FEAT [B, C, H, W]` with `folo-core`-exact `min_num(max_num(raw, 0), lim)` clamping (`NaN -> 0.0`) directly into `[B, K, C·pts]` (`[B, K, C, pts]` layout: `[B, M, C]` for `pts = 1` and zero-transpose `[B, K, 9·d_s]` for `pts = 9`, matching the unfused reference within FMA tolerance `<= 1e-5` F32 / `<= 1e-2` F16) eliminating the 4× intermediate gather allocation; backward via `Tensor::custom_op_only_saved` pins only `(px, py)` when coordinates are frozen (CDN queries, zero `feat` tape retention) and dispatches atomic-free `bilinear_pts_bwd_coords` (6 storage buffers, exact `!is_nan(raw) && 0 <= raw <= lim` subgradient) plus two-pass packed `vec4<u32>` occupancy-bitmap `bilinear_pts_bwd_mark` (integer `atomicOr`) + `bilinear_pts_bwd_accum` (`DIRECT` register-accumulated + `C4` 4-channel tiling for `HW ≤ 2048` up to 16 MiB covering 640p `P4`/`P5`, else power-of-two bucketed `R ≤ 128`; finite and `NaN` upstream gradients match unfused per-tap reference, while `DIRECT` folds colliding duplicate tap weights `w_hit = Σ w_tap` so `±Inf` upstream on singleton/border maps yields `±Inf` instead of per-tap `0 * Inf = NaN`) |
| FOLO v2 fused pairwise geometric relation bias (`SparseQueryRefiner`) | `kernels::vision::sparse_geo_bias::{sparse_geo_bias_fwd, sparse_geo_bias_bwd_boxes, sparse_geo_bias_bwd_params, sparse_geo_bias_bwd_param_splits}` (`folo_gpu::try_sparse_geo_bias`) | f32 `boxes` & `out`; independent f32, f16 `w1`, `b1`, `w2` & `grad_out` (`!shader-f16` casts `F16` weights/grad to `F32` on device preserving autograd) | WebGPU-portable single-dispatch forward & bit-exact deterministic backward for `1 ≤ H_geo ≤ 32`, `1 ≤ heads ≤ 32` (zero subgroups, zero floating-point atomics, deadlock-free `try_with_views` lock acquisition, `ForwardPlans`-compatible under `no_grad`, wired into `SparseRefineLayer` / `SparseQueryRefiner` / CDN): `sparse_geo_bias_fwd` (5 storage buffers, `8×32` shared-memory box-tiled `P_MODE ∈ {0,1,2}` register MLP) computes the exact 5-D geometric relation features + `w2 @ SiLU(w1 @ r + b1)` directly into `[B, heads, N, N]` with zero `[B, N, N, 5]` or `[B, N, N, H_geo]` intermediate buffers; backward via `Tensor::custom_op_only_saved` pins only the compact `(boxes, w1, b1, w2)` inputs and dispatches atomic-free per-`(b, k)` 64-thread `sparse_geo_bias_bwd_boxes` (6 storage buffers, sharing `(k, o)` and `(o, k)` geometry with exact `0.5/0.5` max/min tie-splitting, skipped when `boxes` is frozen in CDN) plus deterministic two-pass split-K `sparse_geo_bias_bwd_params_part` (`TILE_I×32` cooperative tiles evaluating `r` once per pair with register-resident per-`h` weights/accumulators, `S ≤ 512`, 6 storage buffers) and `sparse_geo_bias_bwd_params_reduce` (64-thread tree reduction storing `d_w1`/`d_b1`/`d_w2` in native dtypes with IEEE-754 RNE saturation, 4 storage buffers) |
| FOLO v2 fused CDN box/IoU & cls losses (`SparseQueryRefiner`) | `kernels::vision::cdn_loss::{sparse_cdn_decode_fwd, sparse_cdn_decode_bwd, sparse_cdn_box_fwd, sparse_cdn_box_bwd, sparse_cdn_cls_fwd, sparse_cdn_cls_bwd}` (`folo_gpu::{try_sparse_cdn_decode, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss}`) | f32 (`F16` scalar upstream grad promoted to `F32` on device in backward) | 100% WebGPU-portable (`≤ 8` storage buffers per kernel, zero subgroups, zero floating-point atomics, uniform barriers, explicit `u32` element offsets reading zero-copy `narrow` views into `prepare_dn_batch`'s single-upload packed `DnBatch` staging buffer (one tensor per field when the packed buffer would exceed the device's storage-binding limit), `ForwardPlans`-compatible under `no_grad`): `sparse_cdn_decode_fwd` (3 buffers, register-cached `R ∈ 2..=32` + dynamic `R = 0` fallback) decodes initial CDN sampling boxes in 1 dispatch; `sparse_cdn_box_fwd` (8 buffers, packing `[ax, ay, st, pos_weight]` into `[4, N]` `ANCHORS`) fuses DFL decode (with `dfl_margin`), CIoU, Charbonnier normalized L1, and optional `d_iou` BCE, emitting `pd_boxes [N, 4]` and detached `iou_det [N]` plus deterministic workgroup-reduced scalar loss (1 dispatch for `N ≤ 128`, + 1-WG `sparse_cdn_reduce_sum` above); `sparse_cdn_box_bwd` (8 buffers) computes exact analytical `(d_box, d_iou)` gradients in 1 dispatch, while `need_boxes_grad` attaches a lightweight `sparse_cdn_decode_bwd` node (5 buffers) to `pd_boxes` on intermediate iterative CDN layers (`li < L - 1`) with zero redundant forward decode; `sparse_cdn_cls_fwd` (7 buffers, + 1-WG `sparse_cdn_reduce_sum` for `N·nc > 256`) and `sparse_cdn_cls_bwd` (8 buffers) fuse Plain BCE, MAL (`mal_gamma > 0`), VFL, and QFL (`qfl_beta ≥ 0`) with `sigm(-z)` cancellation-free backward and `Tensor::custom_op_only_saved` |
| FOLO v2 `WsQARepConv3x3` weight-space folding | `kernels::vision::ws_repconv::{ws_repconv_fold_fwd, ws_repconv_fold_bwd}` (`folo_gpu::{try_ws_repconv_fold, ws_repconv_fold}`) | f32, f16 (f32 accumulation with single IEEE-754 RNE overflow/NaN-safe store; `!shader-f16` returns `Ok(None)` for f16) | WebGPU-portable single-dispatch forward & backward kernels (zero subgroups, zero barriers, 64-thread WGs with 2D `grid_1d` folding): `ws_repconv_fold_fwd` (6 storage buffers, `HAS_GAMMA_ID`-specialized) folds `w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) + diag_3x3(gamma_id)` per `(co, ci)` pair with zero intermediate buffers and zero `[C, C]` `eye` cache; `ws_repconv_fold_bwd` (5 storage buffers) extracts `dw1x3`, `dw3x1`, `dw1x1`, and race-free diagonal `dgamma_id` directly from `grad_w_eff` while returning zero-copy `dw3x3` via stateless `Tensor::custom_op_no_saved` (zero saved tensors pinned on the autograd tape; replays cleanly in `ForwardPlans`; wired into `WsQARepConv3x3::effective_weight`) |
| candidate-first detection | `kernels::detect_sites::{class_sites, scatter_sites, decode_sites, decode_sites_with_stats, decode_sites_with_iou_stats}`, `kernels::conv::conv2d_sites` | f32, f16 → u32 | On NVIDIA Vulkan for one image, `sites_reset` zeros the site list, field list and pixel marks in one dispatch when each has at most 6,401 words (the 80×80 P3 field plus its count). This keeps the compute pass open during plan replay. Other cases use three encoder clears. `sites_class` collects above-`conf` pixels and their 3×3 receptive-field sites into fixed-capacity per-level lists (docs/MODEL.md §9.5). `conv2d_sites` and `sites_scatter` run the box branch only at those sites. `sites_decode` / `sites_decode_iou` (prepending `detect_common.wgsl` for `fexp`/`log_ge1` and register-caching `R` DFL logits per side when `R ∈ 1..=32`) optionally pack inline DFL side moments and/or 4-side mean entropy (`STATS_MASK` `0..=3`, via `folo_gpu::detect_decode_sites_with_stats` and `detect_decode_sites_with_iou_stats`) alongside the 7-word candidate record plus a per-image overflow bitmask word (one bit per level, `1 << level`) |
| multi-label candidates | `kernels::detect::{multi_label_candidates, multi_label_candidates_iou}` (`detect::{multi_label_candidates, multi_label_candidates_iou}` on tensors) | f32 (plus f32 or packed f16 `iou_raw`) → u32 | validation's NMS input (`det_candidates.wgsl`, shared by `det_candidates` and `det_candidates_iou`, both reading contiguous channel-major `[B, 4 + nc, A]` with no transpose): one thread per (image, anchor); `det_candidates_iou` reads raw `u32` bits for both `DEC` and `IOU` (packed 16-bit halfwords for `F16`, working without `shader-f16`), classifies `NaN`/`±Inf` in integer bits before float ops, and runs a single-evaluation 128-class chunk loop with a 4-word bitmask (`array<u32, 4>`) per chunk to reserve slots once per hitting chunk and emit `(anchor, class, raw_cls bits)` up to `cap` (the count keeps going so the host sees an overflow). Raw class probabilities are copied bit for bit (`det_candidates_iou` screens with a conservative `conf_guard` whose square is `>= 4 · f32::MIN_POSITIVE` so the host computes authoritative CPU `fuse_one_cls_iou` scores and exact thresholding); `folo_vision::nms::non_max_suppression_pairs` sorts them back to `(anchor, class)` order |
| Philox PRNG | `kernels::rng::{rand_uniform_philox, rand_normal_philox}` | f32, f16 | deterministic counter-based Philox-4x32-10 (`philox_rng.wgsl`, pure `u32` 16-bit half-word multiply, wasm32/WebGPU portable): `MODE = 0` uniform `[lo, hi)` (bit-exact with CPU for `[0, 1)` and exact power-of-two spans; within `max(|lo|, |hi|, hi - lo) * f32::EPSILON` for arbitrary ranges due to GPU FMA contraction; clamped in output dtype to `[lo, hi)`) and `MODE = 1` Box-Muller normal `(mean, std)` |

The f16 kernels need `shader-f16`; without it they return `GpuError::Unsupported`. Everything not listed as f16
is f32-only. f16 is storage: every f16 kernel widens to f32 on load, computes and accumulates in f32, and rounds once
on the store (the GEMM and conv tiles are f32 in workgroup memory).

### Forecast midpoints

At the end of an [opposite-noise forecast](notes/opposite-noise.md), World
and Omni have two tensors for each output. `folo_gpu::try_forecast_midpoint`
combines each pair in one dispatch. The inputs must be nonempty contiguous
views on one GPU with identical shapes and floating-point types. They can
share storage and start at different element offsets. The output uses fresh storage. The kernel
checks the range of each input including its offset. Training with gradients,
strided views and CPU calls retain the ordinary differentiable operations.

For F16, each thread reads two pairs of binary16 values and writes one
packed word. The final thread handles an odd tail without reading beyond
either view. Input offsets can land on opposite halves of a word. The kernel
uses the same integer conversions as the cast operations. It averages in
F32, then rounds once to nearest with ties to even. This preserves half
subnormals and works on adapters without `shader-f16`. A private Vulkan
device with that feature disabled matched all 63,486 adjacent finite pairs
of the same sign, including exponent transitions.

For F32 each thread processes one pair. It will
halve the operands before addition when either magnitude exceeds half the
maximum finite value. Otherwise add before halving, preserving small values
on hardware with gradual underflow. The threshold uses the exact bit pattern
`0x7effffff`. The same rule applies to frames, feature maps, recurrent state,
reward and termination logits. This midpoint combines two completed solves.
The Midpoint ODE solver operates within each solve and is unchanged.

Run `cargo bench -p folo-world --bench endpoint` for the following comparison.
The benchmark replays **only the output averaging** on independent, seeded
pairs of tensors. The four-output examples add a 64 × 8 × 8 state and one
and two head values, or maps of 64 × 12 × 40, 128 × 6 × 20 and 256 × 3 × 10
elements. The benchmark uses flat arrays of the indicated lengths. The
table reports microseconds per replay on an RTX 4080 SUPER with Vulkan.
Take the median of twelve alternating rounds, synchronizing after each
group of 64 replays. Inputs stay on the GPU. Readback and comparison
happen outside timing.

| Outputs | F32 ordinary | F32 fused | F16 ordinary | F16 fused |
|---|---:|---:|---:|---:|
| 64 × 64 RGB | 20.442 | 2.897 | 9.773 | 3.140 |
| 320 × 96 RGB | 22.294 | 3.516 | 8.939 | 3.320 |
| 640 × 192 RGB | 32.159 | 4.320 | 11.543 | 3.969 |
| 64 × 64 with memory and heads | 70.146 | 9.265 | 29.943 | 7.515 |
| 320 × 96 with three feature maps | 72.351 | 8.557 | 33.930 | 7.720 |

Each pair needs one dispatch, down from 12 traced operations in F32 and
five in F16. The outputs matched bit for bit on all ten fixtures. The
fused means took less time in 118 of 120 paired rounds. The
[whole-step results](notes/opposite-noise.md#averaging-on-the-gpu) are
smaller and include regressions.

### WebGPU-portable fused World and Omni kernels

`FlowWorldModel`, `DiTWorldModel`, `FoloOmniModel`, and vision attention/FiLM blocks repeatedly execute two
memory-bandwidth-bound chains during inference:

1. **`adagn_act` (`folo_gpu::group_norm_film_act`, `GpuTensor::group_norm_film_act`, `shaders/adagn_act.wgsl`).**
   Fuses `GroupNorm(x, gamma, beta, eps)` + optional AdaGN/FiLM `(1 + scale[b, c]) * y + shift[b, c]` (accepting
   dense `[B, C]` / `[B, C, 1, 1]` and zero-copy row-strided `[B, 2 * C]` `narrow` slices) + optional `GELU` or
   `SiLU` into a single compute dispatch. Unlike the training-capable `kernels/group_norm/` path (which allocates
   and writes an `[N * G, 3]` `STATS` buffer and switches to a 2-dispatch spatial split on low-`N*G` large planes),
   `adagn_act` is stats-free, binds 6 storage buffers (well within the 8-buffer WebGPU baseline), uses 32-wide
   subgroup reductions on register-cached groups (`units ≤ 1,024`, `M ≤ 4,096` with `vec4`, matching `gn_fwd`
   bit-for-bit on native GPUs), keeps a balanced zero-subgroup 256-thread shared-memory tree on streaming groups
   and non-subgroup/WebGPU adapters, and switches to a 4×-unrolled single-read anchor-shifted moments pass + Chan
   tree merge with pre-folded per-channel affine constants above (2 global reads + 1 global write total) and `ldexp`
   guards for extreme magnitudes.

2. **`qk_rmsnorm_rope2d` (`folo_gpu::qk_rmsnorm_rope2d`, `GpuTensor::qk_rmsnorm_rope2d`, `shaders/qk_rmsnorm_rope2d.wgsl`).**
   Fuses per-head `RmsNorm(x, weight, eps)` + 2-D spatial `RoPE2d(cos_h, sin_h, cos_w, sin_w)` on standalone
   `[B, H, grid_h * grid_w, D]` (`D ≥ 4`, divisible by 4) Q and K tensors in a single dispatch, matching
   `folo_nn::RmsNorm` followed by `folo_nn::RoPE2d` (Y-axis rotation on `[0..D/2]` paired `(j, j + D/4)`, X-axis
   rotation on `[D/2..D]` paired `(D/2 + j, 3*D/4 + j)`). Unlike the packed-QKV `kernels/rope/qkv.rs` kernel (which
   needs 10–11 storage buffers and therefore falls back on 8-buffer WebGPU adapters), `qk_rmsnorm_rope2d` binds 7
   storage buffers (`<= 8`), uses zero subgroup instructions, packs `256 / GRP` head vectors per workgroup
   (`GRP ∈ {8, 16, 32, 64}` register-caching up to `D ≤ 256` for 1 read + 1 write; `GRP = 256` streaming above),
   and supports independent `F32` / `F16` storage for activations, optional weight, and trig tables with `F32`
   accumulation.

Both tensor entry points are inference-only (rejecting `requires_grad` inputs while recording gradients), accept
strided views via GPU gather, and replay bit-identically under `ForwardPlans`.

Run `cargo bench -p folo-gpu --bench fused_world_ops` for the alternating paired A/B comparison below (7 rounds,
median µs/call, traced dispatch count, and max absolute difference vs the unfused composite; readback and comparison
happen outside timing). Measured on an idle Tesla T4 with Vulkan (NVIDIA driver `580.82.07`, `shader-f16` enabled,
release `bench` profile). On F16 shapes, the unfused `adagn` composite performs five sequential F16 storage
round-trips (`group_norm`, `1 + scale`, `mul`, `add`, `act`), whereas `adagn_act` keeps the entire chain in `F32`
registers and rounds to `F16` once (CPU `f64` reference parity stays `≤ 2e-3`). On `192×192 Small L2` and
`640×192 Small P5` in F16, single-workgroup `G = 8` occupancy (`8` workgroups on a 40-SM T4) sits within 1.6–4.1 µs
of the multi-workgroup spatial-split baseline while still collapsing 6 dispatches to 1.

**`adagn_act` (`GroupNorm + AdaGN/FiLM + GELU/SiLU`) vs unfused composite (`6 → 1` or `5 → 1` dispatches):**

| Shape (World / Omni) | F32 unfused (µs) | F32 fused (µs) | F32 speedup | F16 unfused (µs) | F16 fused (µs) | F16 speedup | Dispatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64×64` Nano L0 `[1,64,64,64]` G=8 SiLU | 63.6 | 37.6 | 1.69× | 61.7 | 45.4 | 1.36× | 6 → 1 |
| `64×64` Small L1 `[1,128,32,32]` G=8 SiLU | 51.7 | 35.5 | 1.46× | 46.6 | 33.8 | 1.38× | 6 → 1 |
| `64×64` Nano P5 `[1,192,8,8]` G=8 GELU | 27.5 | 12.9 | 2.13× | 27.7 | 13.0 | 2.13× | 5 → 1 |
| `64×64` Small P5 `[1,256,8,8]` G=8 GELU | 27.7 | 13.1 | 2.12× | 27.8 | 13.6 | 2.04× | 5 → 1 |
| `192×192` Nano L0 `[1,64,192,192]` G=8 SiLU | 394.7 | 280.7 | 1.41× | 207.7 | 195.6 | 1.06× | 6 → 1 |
| `192×192` Small L2 `[1,192,48,48]` G=8 SiLU | 56.2 | 39.6 | 1.42× | 40.4 | 42.0 | 0.96× | 6 → 1 |
| `192×192` Small P5 `[1,256,24,24]` G=8 GELU | 32.4 | 19.9 | 1.63× | 33.4 | 19.2 | 1.74× | 6 → 1 |
| `320×96` Nano L0 `[1,64,96,320]` G=8 SiLU | 331.4 | 156.4 | 2.12× | 179.4 | 151.7 | 1.18× | 6 → 1 |
| `320×96` Small L1 `[1,128,48,160]` G=8 SiLU | 174.2 | 89.5 | 1.95× | 60.9 | 55.4 | 1.10× | 6 → 1 |
| `320×96` Nano P5 `[1,192,12,40]` G=8 GELU | 29.3 | 14.4 | 2.03× | 29.0 | 14.4 | 2.01× | 6 → 1 |
| `640×192` Nano L0 `[1,64,192,640]` G=8 SiLU | 1236.5 | 544.6 | 2.27× | 618.9 | 531.3 | 1.16× | 6 → 1 |
| `640×192` Nano L1 `[1,96,96,320]` G=8 SiLU | 478.6 | 221.9 | 2.16× | 250.4 | 216.3 | 1.16× | 6 → 1 |
| `640×192` Small L2 `[1,192,48,160]` G=8 SiLU | 257.2 | 126.2 | 2.04× | 131.9 | 114.4 | 1.15× | 6 → 1 |
| `640×192` Small P5 `[1,256,24,80]` G=8 GELU | 62.8 | 50.7 | 1.24× | 48.7 | 52.8 | 0.92× | 6 → 1 |

**`qk_rmsnorm_rope2d` (`RmsNorm + RoPE2d`) vs unfused `folo_nn::RmsNorm` + `RoPE2d::apply` (`2 → 1` dispatches):**

| Shape (World / Omni P5 & DiT) | F32 unfused (µs) | F32 fused (µs) | F32 speedup | F16 unfused (µs) | F16 fused (µs) | F16 speedup | Dispatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64×64` Nano P5 `[1,4,8×8,48]` | 16.5 | 7.5 | 2.20× | 15.2 | 7.6 | 1.99× | 2 → 1 |
| `64×64` Small P5 `[1,4,8×8,64]` | 15.4 | 7.4 | 2.08× | 17.0 | 8.5 | 1.99× | 2 → 1 |
| `64×64` Small B=4 `[4,4,8×8,64]` | 19.3 | 9.0 | 2.15× | 20.6 | 9.1 | 2.27× | 2 → 1 |
| `192×192` Nano P5 `[1,4,24×24,48]` | 28.7 | 8.8 | 3.25× | 28.7 | 8.4 | 3.41× | 2 → 1 |
| `192×192` Small P5 `[1,4,24×24,64]` | 28.5 | 8.4 | 3.40× | 28.7 | 8.8 | 3.27× | 2 → 1 |
| `192×192` DiT-S `[1,6,24×24,64]` | 39.1 | 9.7 | 4.02× | 39.6 | 9.8 | 4.04× | 2 → 1 |
| `320×96` Nano P5 `[1,4,12×40,48]` | 26.0 | 8.8 | 2.94× | 26.4 | 9.1 | 2.90× | 2 → 1 |
| `320×96` Small P5 `[1,4,12×40,64]` | 25.5 | 8.7 | 2.94× | 25.8 | 8.9 | 2.90× | 2 → 1 |
| `640×192` Nano P5 `[1,4,24×80,48]` | 85.6 | 15.1 | 5.65× | 84.5 | 15.6 | 5.41× | 2 → 1 |
| `640×192` Small P5 `[1,4,24×80,64]` | 90.8 | 16.3 | 5.57× | 85.8 | 16.0 | 5.35× | 2 → 1 |
| `640×192` Wide `[1,8,24×80,128]` | 252.7 | 78.6 | 3.22× | 216.9 | 62.5 | 3.47× | 2 → 1 |

### Warp-per-row normalization and fused gated-residual LayerNorm/AdaLN

Transformer blocks in `DiTWorldModel` (`folo-world`) and FOLO v2 attention/ViT backbones (`AreaAttentionBlock`,
`AifiBlock`, `VitBlock` in `folo-vision`) spend a large share of non-GEMM inference time on narrow-width
(`D ∈ 192..=512`) normalizations and residual-update chains (`out_proj.bias + gate * delta + residual + next LayerNorm/AdaLN`):

1. **Warp-per-row forward normalization (`shaders/layer_norm_warp_fwd.wgsl`, `WARP_ROW = true`).**
   When 32-wide subgroups are active and `units ≤ 128` (`D ≤ 512` with `vec4`), `norm_fwd`, `norm_adaln_fwd`, and
   `norm_res_fwd` dispatch `@workgroup_size(64)` (2 independent rows per workgroup, 1 warp per row, `COLS`
   `vec4` units cached in registers per lane) with **zero `workgroupBarrier()` calls** and **zero shared memory**. This
   replaces 256-thread workgroups that left 62.5–93.8% of lanes idle on `D ≤ 512` rows, applies `ldexp`
   overflow/underflow rescaling with anchor-shifted scaled mean on extreme-scale rows and NaN/±Inf handling, and
   falls back to the 256-thread cached/streaming/portable paths for wider rows or non-subgroup adapters.

   From 512 rows on, rows of up to 256 units (`D ≤ 1024`) also run on one subgroup each. For fewer rows that is slower
   in nearly every case (up to 1.7 times as long for 16 rows of `D = 1024`, up to 1.3 times for 256 rows of `D = 768`):
   their 256-thread workgroups probably all fit on the GPU at once, so that idle lanes cost nothing, and each reads its
   row sooner. F32 RMSNorm and F32 residual rows stop at 192 units (`D ≤ 768`). Above that a row keeps most of a
   256-thread workgroup busy, and RMSNorm took 1.1 times as long at `D = 1024`.

   The two kernels add up a row in a different order, so the last bits of such a wide row's result can differ between a
   batch of fewer than 512 rows and a larger one.

   [Rows of F16 values](#normalizing-f16-rows) take a shorter shader.
2. **Fused gated-residual + LayerNorm/AdaLN (`norm_res_fwd`, `folo_gpu::try_norm_residual_{adaln,affine}`) and
   standalone gated-residual add (`gated_res_add`, `folo_gpu::try_gated_residual_add[_nchw]`).**
   `norm_res_fwd` (8 storage buffers, WebGPU baseline compatible, stats-free, optional `WRITE_X`) accumulates
   `x + gate * (delta + delta_bias)` in `F32`, rounds once to `x.dtype()` (`x_out`), writes `x_out` when requested
   (skipping the write on the final norm before `final_proj`), and normalizes that exact `x_out` value with AdaLN
   or affine LayerNorm in a single dispatch while supporting independent `F32`/`F16` per-operand dtypes and
   zero-copy strided `[B, 6*D]` / `[D]` views. `gated_res_add` (5 storage buffers, zero subgroups) fuses standalone
   token and NCHW gated residual updates.

Run `cargo bench -p folo-gpu --bench norm_residual` for paired alternating A/B micro-benchmarks (9 alternating pairs,
median µs/call, wins, dispatch count, and max abs error). Measured on RTX 4080 SUPER (Vulkan, driver `621.01`,
`FOLO_GPU_TENSOR_CORES=1`, release build):

**`norm_res_fwd` & `gated_res_add` micro-benchmarks (RTX 4080 SUPER, 9 alternating pairs):**

| Kernel & shape | F32 unfused → fused (µs) | F32 speedup | F16 / mixed unfused → fused (µs) | F16 speedup | Dispatches |
|---|---:|---:|---:|---:|---:|
| `norm_res_fwd` DiT-N B=1 `[1,256,256]` +bias | 13.01 → 4.15 | 3.14× (9/9) | 10.92 → 4.12 | 2.65× (9/9) | 4 → 1 |
| `norm_res_fwd` DiT-S B=1 `[1,256,384]` +bias | 14.75 → 4.60 | 3.21× (9/9) | 10.96 → 4.30 | 2.55× (9/9) | 4 → 1 |
| `norm_res_fwd` DiT-S B=16 `[16,256,384]` +bias | 32.76 → 12.87 | 2.55× (8/9) | 18.79 → 9.29 | 2.02× (9/9) | 4 → 1 |
| `norm_res_fwd` DiT-M B=16 `[16,256,512]` +bias | 31.55 → 16.16 | 1.95× (9/9) | 22.62 → 11.97 | 1.89× (9/9) | 4 → 1 |
| `norm_res_fwd` AIFI 640p `[1,400,256]` affine | 12.98 → 4.60 | 2.82× (9/9) | 15.94 → 4.11 (`F32/F16`) | 3.88× (9/9) | 4/6 → 1 |
| `norm_res_fwd` DINOv2-S 640p `[1,1600,384]` affine | 16.16 → 6.65 | 2.43× (9/9) | 21.07 → 6.00 (`F32/F16`) | 3.51× (9/9) | 4/6 → 1 |
| `gated_res_add` Token DiT-S B=16 `[16,256,384]` | 18.37 → 7.70 | 2.39× (9/9) | 12.65 → 5.46 | 2.32× (9/9) | 3 → 1 |
| `gated_res_add` NCHW AreaAttn P5 `[1,256,20,20]` | 5.81 → 2.75 | 2.11× (9/9) | 13.76 → 2.74 | 5.02× (9/9) | 2/5 → 1 |
| `gated_res_add` NCHW AreaAttn P4 B=8 `[8,128,40,40]` | 15.70 → 8.51 | 1.84× (9/9) | 26.15 → 6.24 | 4.19× (9/9) | 2/5 → 1 |

**Warp-per-row standalone norms & end-to-end `ForwardPlans` models (RTX 4080 SUPER, 7 alternating `main` vs `HEAD` pairs):**

| Workload (`ForwardPlans` on models) | dtype | base → head | speedup (wins) | Dispatches |
|---|---|---:|---:|---:|
| `layer_norm [4096×256]` (warp-per-row vs 256t) | F32 / F16 | 19.87 → 5.58 µs / 21.12 → 5.06 µs | **3.56× / 4.18×** (7/7) | 1 → 1 |
| `layer_norm_adaln [16,256,256]` (warp-per-row vs 256t) | F32 / F16 | 20.26 → 5.51 µs / 21.88 → 5.33 µs | **3.68× / 4.10×** (7/7) | 1 → 1 |
| `layer_norm [1600×384]` (DINOv2-S 640p, warp vs 256t) | F32 / F16 | 7.98 → 4.14 µs / 8.49 → 3.63 µs | **1.93× / 2.34×** (6/7, 7/7) | 1 → 1 |
| `DiT-N Std` 64p 1-step B=16 (`BatchedRolloutEngine`) | F16TC | 1.997 → **1.469 ms** | **1.36× (−26.4%, 7/7)** | 168 → 138 |
| `DiT-N Std` 64p 3-step B=1 (`RolloutEngine`) | F16TC | 1.668 → **1.440 ms** | **1.16× (−13.7%, 7/7)** | 382 → 292 |
| `DiT-S Std` 64p 3-step B=1 (`RolloutEngine`) | F32 | 6.171 → **5.866 ms** | **1.05× (−4.9%, 6/7)** | 470 → 350 |
| `DiT-S Std` 64p 1-step B=16 (`BatchedRolloutEngine`) | F16TC | 3.876 → **3.653 ms** | **1.06× (−5.8%, 7/7)** | 202 → 162 |
| `DiT-N / DiT-S DiffAttn` 64p 3-step B=1 | F16TC | 3.596 → 3.280 ms / 4.961 → 4.658 ms | **1.10× / 1.07×** (5/7, 6/7) | 1012→922 / 1316→1196 |
| `folo2-s dinov2_s` 640p B=1 (`FoloV2Model`) | F16TC / F32 | 3.808 → **3.221 ms** / 9.071 → **8.480 ms** | **1.18× (−15.4%, 7/7)** / **1.07×** (6/7) | 463→319 / 327→267 |
| `folo2-s vit_t` 640p B=1 (`FoloV2Model`) | F16TC | 2.106 → **1.919 ms** | **1.10× (−8.9%, 6/7)** | 463 → 319 |
| `folo2-n frontier (area_attn + aifi)` 640p B=1 | F32 | 1.273 → **1.149 ms** | **1.11× (−9.7%, 6/7)** | 138 → 131 |

Small B=1 standalone norms (`256` rows) sit near the ~2.6–3.0 µs Vulkan launch floor (`1.01×–1.16×`), and GEMM/VAE-heavy
F32 runs see smaller end-to-end relative gains (~1–5%).

#### Normalizing F16 rows

The rescaling in `layer_norm_warp_fwd.wgsl` exists for F32 rows near the ends of the F32 range. It costs every row five
of its eight subgroup operations, whether or not the row needs it. The F32 sum of up to 1,024 F16 values, or of their
squares, can neither overflow nor vanish, so rows of F16 values run `layer_norm_warp_f16_fwd.wgsl` (`F16_ROW`), which
needs three operations (one for RMSNorm).

One case still needs care: a row of equal values. WGSL allows `sum / d` an error of 2.5 units in the last place, which
leaves a small remainder in `x - mean`, and dividing that by an equally small deviation gave up to 0.78 where the
answer is 0 (for a quarter of all F16 values at `D = 1000`). The F32 shader detects such rows and rescales them. The F16
shader sums the offsets from the row's first value instead, which are exactly 0 in a row of equal values. Correcting
the quotient afterwards does not work: WGSL lets a compiler reorder such an expression, and the driver undid it.

With `eps < 1e-30` F16 rows keep the F32 shader.

Together with the wider rows on one subgroup, in µs before → after (RTX 4080 SUPER, Vulkan, medians of 11 alternating
pairs, tensor cores off; with them on, the ratios differ by at most 0.05):

| `[rows, D]` | LayerNorm F16 | LayerNorm F32 | RMSNorm F16 | LayerNorm + AdaLN F16 | Fused residual F16 |
|---|---:|---:|---:|---:|---:|
| `[256, 384]` | 3.5 → 2.9 (1.18×) | 3.5 → 3.4 (1.02×) | 2.9 → 2.6 (1.11×) | 3.4 → 2.7 (1.26×) | 4.1 → 3.4 (1.17×) |
| `[8192, 384]` | 15.0 → 12.4 (1.19×) | 16.0 → 16.5 (0.98×) | 12.3 → 11.3 (1.09×) | 15.5 → 12.5 (1.23×) | 20.2 → 17.2 (1.18×) |
| `[1600, 768]` | 12.4 → 7.3 (1.81×) | 12.0 → 8.7 (1.37×) | 9.2 → 6.5 (1.42×) | 13.2 → 7.2 (1.88×) | 14.7 → 8.8 (1.64×) |
| `[8192, 768]` | 46.8 → 17.7 (2.63×) | 44.8 → 27.2 (1.67×) | 31.3 → 16.8 (1.90×) | 49.5 → 18.5 (2.66×) | 59.5 → 27.7 (2.10×) |
| `[4096, 1024]` | 28.0 → 15.7 (1.78×) | 27.1 → 21.4 (1.25×) | 20.1 → 15.3 (1.31×) | 30.6 → 15.9 (1.91×) | 34.8 → 21.8 (1.59×) |

Both changes help only while the tensors fit into the GPU's last-level cache (64 MB here): beyond it memory sets the
time, and the fused residual on `[16384, 768]` F16 values takes as long as before. F32 rows with `D ≤ 512` run the same
operations as before.

### Single-pass LayerNorm backward

The two-pass LayerNorm backward reads the saved input and the gradient twice: once per row for `dx`, once per column
for `dweight` and `dbias`. When the operands outgrow the last-level cache, the second read costs as much as `dx` does.
`norm_bwd_one_pass` (`kernels/layer_norm/one_pass_bwd.rs`) reads them once. Each 32-wide subgroup walks a few rows,
holds a whole row in registers, and needs three `subgroupAdd`s per row (one for RMSNorm) and no barrier. On the way it
sums its rows' share of `dweight` and `dbias`, and `split_col_sum_finish` adds those partial rows up. It serves
`layer_norm`, `rms_norm` and `norm_res_train_fwd`'s backward with 32-wide subgroups, `d ≤ 1024` (256 when
`d % 4 != 0`), at least 256 rows, 8 storage buffers, and every gradient wanted. Everything else, browsers included,
keeps the two passes.

`split_col_sum_finish` (`kernels/split_sum.rs`) is the finishing pass of every split column sum here. It reads little,
about 1.5 MB after a ViT-S LayerNorm (512 partial rows of two `[384]` sums), but its loads used to wait for one
another. So 8 threads now share a column and each has 4 loads in flight.

In a `folo2-l` AMP step at batch 8 and 640 px (RTX 4080 SUPER, tensor cores), the backward of the ViT's LayerNorms and
fused residual LayerNorms fell from 3.2 to 2.1 ms with DINOv2-S and from 7.5 to 4.1 ms with DINOv2-B. Operands that
are still in the cache make the second read cheap: called alone in a loop, the residual form at `[8, 1604, 384]` is
slower in one pass (86 against 58 µs).

### LayerNorm from planes to tokens

A ConvNeXt block normalizes the `[B, C, H, W]` output of its 7×7 convolution over the channels and passes it to a
linear layer as `[B, H·W, C]` tokens. As separate steps that is a transpose, a cast to F32, the LayerNorm and a cast to
F16, and each of them writes the whole feature map. `folo_gpu::try_layer_norm_planes` does all of it in one dispatch.
Its backward goes over the map once as well, and `split_col_sum_finish` then adds up the gradients of the weight and
bias (`kernels/layer_norm/planes.rs`).

- **Forward (`norm_planes_fwd`).** A 32-wide subgroup takes four neighbouring positions of all channels. In a plane
  those are one stored `vec4`, so one `subgroupAdd` of a `vec4` sums four tokens. The 4×4 blocks are transposed in
  registers, without shared memory or barriers. The result matches the separate steps, but the tokens can differ in the
  last bit because the sums run in another order.
- **Backward (`norm_planes_bwd`).** It reads the map and the gradient once, writes the gradient of the map, and sums the
  gradients of the weight and bias as in the [single-pass backward](#single-pass-layernorm-backward). Four neighbouring
  lanes exchange values before they write. Without that, each lane wrote 8 bytes at a time into planes that are far
  apart, and that took longer than the rest of the kernel (last table below).
- **When it runs.** F16 maps with `C ≤ 1024`, `C` and `H·W` multiples of 4, 32-wide subgroups, and `eps ≥ 1e-30`. F32
  maps keep the separate steps, because their sums need [rescaling](#normalizing-f16-rows). So do browsers, where
  FOLO does not use subgroups, and training on adapters with fewer than 7 storage buffers (inference needs 5).

A dense transpose that also casts between F32 and F16 is one pass too now (`cast_transpose_vec4`, no subgroups needed).
The ConvNeXt block uses it to turn its tokens back into a map. It used to write the map twice.

`folo2-s` with a ConvNeXt-T backbone at 640 px (RTX 4080 SUPER, Vulkan). Wall times are medians of 3 or 4 alternating
pairs of processes; the ranges are the changes of the single pairs. Memory is the most the process held:

| Workload | Wall time | Pairs | GPU time | Dispatches | GPU memory |
|---|---:|---:|---:|---:|---:|
| AMP training step, B8, tensor cores | 78.1 → 69.2 ms (−11.4%) | −11.2 to −13.4% | 65.7 → 58.7 ms | 1049 → 904 | 6545 → 6374 MiB |
| F16 inference, B8, tensor cores | 26.9 → 21.7 ms (−19.5%) | −18.2 to −20.4% | 21.7 → 17.7 ms | 340 → 221 | 1353 → 1097 MiB |
| F16 inference, B1, tensor cores | 3.68 → 3.16 ms (−14.3%) | −0.8 to −20.2% | 3.58 → 2.89 ms | 351 → 232 | |
| F16 inference, B8, no tensor cores | 45.1 → 39.6 ms (−12.1%) | −9.7 to −12.7% | 36.6 → 31.9 ms | 338 → 219 | 1353 → 1097 MiB |
| F16 inference, B1, no tensor cores | 7.07 → 6.53 ms (−7.6%) | −0.4 to −17.3% | 6.00 → 5.32 ms | 357 → 238 | |
| F32 training step, B8 | 151 → 152 ms (same kernels) | −0.2 to +0.7% | 129 → 128 ms | 944 | 11149 → 11151 MiB |

In the AMP step the transposes and casts fell from 7.8 to 2.7 ms, the LayerNorm forwards from 2.0 to 1.1 ms and the
backwards from 3.8 to 2.9 ms.

The exchange between lanes changes the backward kernel alone as follows (F16, batch 8, median GPU time):

| Map | 96 × 160² | 192 × 80² | 384 × 40² | 512 × 40² | 768 × 20² | 1024 × 20² |
|---|---:|---:|---:|---:|---:|---:|
| Each lane writes its own 8 bytes | 468 µs | 214 µs | 57 µs | 79 µs | 39 µs | 57 µs |
| Four lanes write 32 bytes | 273 µs | 82 µs | 42 µs | 71 µs | 58 µs | 90 µs |

It loses on small maps with many channels, probably because a lane then holds too many values at once. ConvNeXt-T has
three such blocks, which cost it 0.06 ms in a step.

### Differentiable ViT block training fusions

`VitBlock` (`crates/folo-vision/src/model/v2/vit_backbone/block.rs`) executes the same fused kernels across inference,
training, and both forward (`no_grad`) and recomputation (`with_grad`) passes of `grad_checkpoint` (on 8-buffer
WebGPU adapters where `norm_res_train_fwd`'s 9 storage bindings are unavailable, both checkpoint passes consistently
decompose to 7-buffer `try_gated_residual_add` + `layer_norm_f32`):

1. **Fused QKV split/pack & divisible windowed FlashAttention (`kernels/vit/`, `backend/vit.rs`):**
   `try_vit_qkv_flash_attn` replaces 3× `narrow -> reshape -> transpose -> contiguous` (plus windowed `narrow`,
   `repeat`, `reshape`, `transpose`, `contiguous`, `cat`, `mean`, `cat`) with 2 dispatches on global blocks
   (`vit_qkv_split` + `flash_attn`) and 3 dispatches on divisible windowed blocks (`vit_qkv_split` + `flash_attn` +
   `vit_win_unpart_fwd`). Backward runs `vit_win_unpart_bwd` (if windowed; multiplies register-token gradients by
   `1 / num_win` in `F32` before casting to `F16` so scaled gradients > `65504` whose per-window quotient fits in
   `F16` never overflow) + `flash_attn_backward` + single-dispatch `vit_qkv_pack_bwd` (zero 3× `[B, N, 3C]` adds,
   deterministic ascending-window register-token reduction, zero float atomics), saving only `(Q, K, V, O_w, LSE)`.
   In training, and in both passes of `grad_checkpoint`, `try_vit_qkv_bias_flash_attn` (or, for padded windows,
   `try_vit_qkv_bias_flash_attn_key_mask`) also takes the `qkv` layer's bias: `vit_qkv_split_bias` adds it, and
   `vit_qkv_pack_bias_bwd` sums its gradient in `F32` from the values it packs, plus `split_col_sum_finish` from 256
   rows on. That saves a bias add and a column sum over `[B, N, 3C]`. The sum `qkv + bias` is rounded to `F16` once.
   `VitBlock` does the same without the fused attention (fewer than 8 storage slots), and adds the bias before it
   narrows an `F32` projection. Inference still adds the bias in the `qkv` layer, which rounds an `F32` bias first.
2. **Differentiable `norm_residual_affine` & `gated_residual_add` (`kernels/layer_norm/residual_bwd.rs`, `backend/norm_residual.rs`):**
   `try_norm_residual_affine` dispatches `norm_res_train_fwd` (1 dispatch writing `t1`, `n2`, and interleaved `[outer, 2]`
   `F32` stats; under active AMP `n2` stays `F32` matching `align_input_dtype` so `fc1` backward computes `d_n2` in
   `F32` without `F16` scaled-grad overflow, while pure `F16` inference emits `n2` directly as `F16`), chaining `n2`'s
   backward ([`norm_bwd_one_pass`](#single-pass-layernorm-backward), or `norm_res_bwd_dx` 2-row warp-per-row +
   `norm_res_bwd_dwb`, then `split_col_sum_finish`) onto `t1`'s
   `gated_residual_add` backward (zero-copy `d_x` alias, single-read `gated_res_bwd[_dd]` casting `d_delta` straight
   back to `delta.dtype()` + deterministic `split_col_sum_finish` for `d_bias` / `d_gate`). Tape saves only
   native-dtype `delta` (when `gate` requires grad) and `(t1, stats)` once.
3. **Key-padding masked FlashAttention-2 for non-divisible multi-scale padded ViT windows (`kernels/flash_attn/`, `backend/flash_attn.rs`):**
   During multi-scale training (`[480..800]`, `window_size = 10`), 8 of 11 resolutions (73% of batches, e.g. `608×608`
   → `38×38` and `736×736` → `46×46`) have padded spatial windows. `VitBlock::run_masked_attn` dispatches
   `try_vit_qkv_bias_flash_attn_key_mask` (with `try_flash_attn_key_mask` as the standalone API/fallback), reusing the
   cached `[1, num_win, 1, seq]` `F32` mask buffer zero-copy via `mask.reshape([num_win, seq])` (broadcast across all
   batch items and heads via `win_idx = (bh / H) % num_win`, already registered by
   `VitStaBackbone::extra_plan_tensors` for `ForwardPlans`). Both Tensor-Core `coop_f16` (`flash_attn_fwd_coop_mask[_lse]`,
   `flash_attn_bwd_{dq,dkv}_coop` with `HAS_KEY_MASK = true`) and portable `F32`/`F16` scalar/streaming paths mask
   padded `K`/`V` rows before MMA/softmax, stay within `≤ 8` storage buffers by packing `(LSE, D)` into one
   interleaved `vec2<f32>` buffer (`flash_attn_bwd_d_ld[_copy]`), collapse `run_masked_attn` to 2 forward + 4 backward
   dispatches (`vit_qkv_split[_bias]` + `flash_attn_fwd_*_mask_lse` / `flash_attn_bwd_d_ld[_copy]` + `bwd_dkv` + `bwd_dq` +
   single-pass `vit_qkv_pack[_bias]_bwd`; a bias sum over 256 or more rows adds `split_col_sum_finish` as a fifth), and
   eliminate `[B·num_win, H, seq, seq]` score/probability materialization.

Run `FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench flash_attn_key_mask` for paired alternating A/B benchmarks
on padded multi-scale `DINOv2-S reg4` (`dim=384, heads=6, hd=64, ws=10, num_reg=4, seq=104`) windows (RTX 4080 SUPER,
Vulkan, driver `621.01`, `FOLO_GPU_TENSOR_CORES=1`, 7 alternating pairs):

| Workload (`DINOv2-S reg4`, padded multi-scale, F16 AMP fwd+bwd) | unfused → fused (ms) | speedup (wins) | Dispatches | Peak VRAM | Max abs err |
|---|---:|---:|---:|---:|---:|
| `run_masked_attn` `B=16` `608×608` (`38×38`, 16 win) | 5.12 → **1.86** | **2.76×** (7/7) | 21 → 6 | 348 → 205 MB | `1.22e-4` |
| `run_masked_attn` `B=24` `608×608` (`38×38`, 16 win) | 7.82 → **2.62** | **2.99×** (7/7) | 21 → 6 | 512 → 329 MB | `1.22e-4` |
| `run_masked_attn` `B=16` `736×736` (`46×46`, 25 win) | 8.18 → **2.44** | **3.36×** (7/7) | 21 → 6 | 608 → 329 MB | `1.22e-4` |
| `run_masked_attn` `B=24` `736×736` (`46×46`, 25 win) | 11.67 → **3.50** | **3.34×** (7/7) | 21 → 6 | 880 → 498 MB | `1.22e-4` |
| Single `VitBlock` `B=16` `608×608` (`38×38`, 16 win) | 15.73 → **12.47** | **1.26×** (7/7) | 91 → 76 | 986 → 875 MB | `1.06e-5` |
| Single `VitBlock` `B=24` `608×608` (`38×38`, 16 win) | 24.73 → **19.04** | **1.30×** (7/7) | 91 → 76 | 1410 → 1236 MB | `1.02e-5` |
| Single `VitBlock` `B=16` `736×736` (`46×46`, 25 win) | 24.81 → **19.45** | **1.28×** (7/7) | 91 → 76 | 1466 → 1236 MB | `1.17e-5` |
| Single `VitBlock` `B=24` `736×736` (`46×46`, 25 win) | 31.97 → **25.60** | **1.25×** (7/7) | 91 → 76 | 2127 → 1776 MB | `9.94e-6` |

`cargo bench -p folo-gpu --bench flash_attn_vit` times each FlashAttention kernel on real DINOv2-S/B, windowed, and
area-attention shapes (`FOLO_FA_WALL=1`: the wall time of a whole step). Forward + backward wall time before → after the
2026-12 rewrite of these kernels, best of 7 to 9 alternating runs on the same GPU and driver (`hd = 64`; `pad` hides 300
of the 1024 keys in every other window):

| Shape | Tensor cores, F16 (ms) | Scalar, F16 (ms) | Scalar, F32 (ms) |
|---|---:|---:|---:|
| `B=8, H=6, N=256` | 0.102 → **0.087** (1.18×) | 0.359 → **0.268** (1.34×) | 0.363 → **0.295** (1.23×) |
| `B=8, H=6, N=1024` | 1.01 → **0.80** (1.26×) | 4.65 → **3.28** (1.42×) | 4.85 → **3.57** (1.36×) |
| `B=8, H=6, N=1024`, causal | 0.64 → **0.52** (1.23×) | 2.64 → **2.06** (1.28×) | 2.77 → **2.15** (1.29×) |
| `B=8, H=6, N=1024`, `pad` | 1.27 → **0.77** (1.66×) | 4.69 → **3.04** (1.54×) | 4.77 → **3.24** (1.47×) |
| `B=8, H=12, N=1024` | 2.06 → **1.57** (1.31×) | 9.01 → **6.45** (1.40×) | 9.39 → **6.96** (1.35×) |
| `B=24, H=6, N=1024` | 3.10 → **2.38** (1.30×) | 13.38 → **9.53** (1.41×) | 13.91 → **10.26** (1.36×) |

3. **Differentiable fused `bias + GELU/SiLU + cast` (`kernels/bias_act.rs`, `backend/bias_act.rs`) and `SparseRefineLayer` decoder fusion (`kernels/reduce/bias_softmax.rs`, `backend/bias_softmax.rs`):**
   - `try_bias_act` (`BiasAct::{Gelu, Silu}`, `≤ 5` storage buffers, WebGPU baseline compatible, zero subgroups, zero atomics) fuses `x_no_bias + bias -> GELU/SiLU -> cast(out_dt)` into 1 dispatch (saving only compact native-dtype `x` and optional `bias` via `custom_op_only_saved`, zero intermediate `x + bias` buffer) and runs a single-read coalesced `(32, 8)` split-K `bias_act_bwd` + deterministic `split_col_sum_finish` (or 1-D `bias_act_bwd_dx` when only `d_x` is needed). Wired into `VitBlock::fc1` (`GELU`, across inference, training, and both passes of `grad_checkpoint`) and `SparseRefineLayer::ffn1` (`SiLU`).
   - `SparseRefineLayer` (`crates/folo-vision/src/model/v2/sparse_refine/layer.rs`) additionally wires `try_qkv_split_heads`, `matmul_scaled_as`, `try_bias_mask_softmax` (4 storage buffers, `vec4` 2-row warp-per-row `scores + geo_bias + optional mask -> softmax(-1)` with zero-copy `d_scores`/`d_bias` aliases via `softmax_bwd_rows`), `try_norm_residual_affine`, and `try_gated_residual_add`, preserving `F32` semantics and clean 8-buffer WebGPU fallback.

Run `FOLO_GPU_BACKEND=vulkan FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench vit_train` and `FOLO_GPU_BACKEND=vulkan FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench bias_act` for paired alternating A/B training and inference benchmarks. Measured on RTX 4080 SUPER (Vulkan, driver `621.01`, `FOLO_GPU_TENSOR_CORES=1`, 7 alternating pairs):

| Workload (`DINOv2-S reg4` 640×640 & `SparseRefineLayer` `B=24, K=300`) | unfused → fused (ms) | speedup (wins) | Dispatches | Peak VRAM | Max abs err |
|---|---:|---:|---:|---:|---:|
| Op: windowed QKV+FlashAttn+Unpart `B=16` F16 AMP fwd+bwd | 4.45 → **1.44** | **3.09×** (7/7) | 43 → 8 | 313 → 245 MB | `0.00e0` |
| Op: global QKV+FlashAttn `B=16` F16 AMP fwd+bwd | 7.03 → **5.85** | **1.20×** (7/7) | 15 → 6 | 293 → 205 MB | `0.00e0` |
| Op: `norm_res_affine` (`bias+ls1+LN`, F32 out) `B=16` F16 AMP fwd+bwd | 1.46 → **0.75** | **1.94×** (7/7) | 16 → 6 | 240 → 141 MB | `9.54e-7` |
| Op: `gated_res_add` (`bias+ls2+add`, F32 out) `B=16` F16 AMP fwd+bwd | 1.03 → **0.35** | **2.91×** (7/7) | 11 → 3 | 160 → 61 MB | `1.19e-7` |
| Op: `bias_act` GELU `DINOv2-S B=16` `[16,1604,1536]` F16 AMP fwd+bwd | 1.19 → **0.83** | **1.44×** (7/7) | 5 → 3 | 240 → 160 MB | `3.91e-3` |
| Op: `bias_act` GELU `DINOv2-S B=24` `[24,1604,1536]` F16 AMP fwd+bwd | 1.81 → **1.25** | **1.46×** (7/7) | 5 → 3 | 384 → 256 MB | `3.91e-3` |
| Op: `bias_act` SiLU `SparseFFN B=24` `[24,300,512]` F16 AMP fwd+bwd | 0.39 → **0.06** | **6.43×** (7/7) | 6 → 3 | 64 → 24 MB | `1.55e-3` |
| Op: `bias_mask_softmax` `[24,6,300,300]` F32 fwd+bwd (no mask / +CDN mask) | 0.86 → **0.60** / 1.09 → **0.59** | **1.43× / 1.86×** (6/7, 7/7) | 3/4 → 2 | 112 → 112 MB | `1.12e-8` |
| 12-block `DINOv2-S reg4` `B=16` F16 AMP train (uncheckpointed) | 173.34 → **138.87** | **1.25×** (−19.9%, 7/7) | 1184 → 532 | 9326 → 6802 MB | `2.11e-5` |
| 12-block `DINOv2-S reg4` `B=16` F16 AMP train (`grad_checkpoint`) | 229.96 → **171.26** | **1.34×** (−25.5%, 7/7) | 1460 → 696 | 1609 → 1361 MB | `2.27e-5` |
| 12-block `DINOv2-S reg4` `B=24` F16 AMP train (`grad_checkpoint`) | 383.26 → **281.98** | **1.36×** (−26.4%, 7/7) | 1460 → 696 | 2649 → 2242 MB | `2.23e-5` |
| 12-block `DINOv2-S reg4` `B=1` F16 / F32 inference (`no_grad`) | 3.10 → **2.42** / 8.22 → **6.81** | **1.28× / 1.21×** (7/7) | 412/344 → 176 | infer | `1.98e-5` |
| `SparseRefineLayer` `L=2` `folo2-l` `B=24, K=300, d=192, h=6` AMP (no mask / +mask) | 8.88 → **5.55** / 9.34 → **5.57** | **1.60× / 1.68×** (7/7) | 174/176 → 118 | 534 → 450 MB | `6.06e-5` |
| `SparseRefineLayer` `L=2` `folo2-x` `B=24, K=300, d=256, h=8` AMP | 11.51 → **7.81** | **1.47×** (7/7) | 168 → 112 | 750 → 636 MB | `5.71e-5` |
| `SparseRefineLayer` `L=2` `folo2-l` `B=24, K=300, d=192, h=6` F32 | 10.05 → **6.12** | **1.64×** (7/7) | 140 → 112 | 480 → 472 MB | `2.38e-7` |

### GEMM design

`kernels/gemm/` (`mod.rs`, `config.rs`, `shader.rs`, `tile.rs`, `thin.rs`, `split.rs`) holds the tiled GEMM generator plus the
thin-`M` warp-per-column and plain-GEMM Split-K paths.

- A workgroup of 32, 64, 128, or 256 threads computes a `BM × BN` tile of C. Each thread owns a `TM × TN` block of
  `vec4<f32>` accumulators held in individual registers, arranged as interleaved vec4 groups so that workgroup reads
  have no bank conflicts.
- K is walked in steps of `BK`. The next A and B tiles are prefetched from global memory into registers while
  the current ones are consumed from double-buffered workgroup memory, with one barrier per step. The main loop
  handles two K tiles per iteration, so every buffer index into workgroup memory is a constant.
- Tiles are stored k-major as `vec4`s (`As[k][m/4]`, `Bs[k][n/4]`), so the inner product reads four values with one
  load. A thread gathers all four values of a `vec4` and stores them together (`gemm/tile.rs`). It has to: in WGSL,
  writing one component of a `vec4` in workgroup memory may touch the other three, so two threads must never share one.
- Global loads are vec4 whenever the leading dimension, offsets and strides are multiples of 4; otherwise they are
  scalar. Bounds checks are compiled out when M, N and K are tile multiples.
- Transposes only change how a tile is fetched. Aᵀ and B load vec4s along the contiguous direction. A and Bᵀ are stored
  along k: a thread that owns enough of the tile loads four vec4s from four rows and transposes them, and otherwise it
  reads four rows at one k. Rows filled along k are one vec4 longer than the tile, so that neighbouring threads store
  into different memory banks.
- [Tile configs](#choosing-a-tile) range from 16×32 to 128×128. Every choice has a fallback that fits the 16 KiB of
  workgroup memory WebGPU guarantees.
- **Thin-`M` warp-per-column GEMM/GEMV** (`kernels::gemm::thin`, `gemm_thin`): for `!trans_a && trans_b` linear
  projections with `K ≥ 64` and `M ≤ 8` on F32/F16-noTC (or `M ≤ 4` on F16 Tensor Cores), such as `DiTWorldModel`
  AdaLN / `CondEmbed` / FiLM conditioning projections, 64-thread workgroups (`WARPS = 2` warps, 32 lanes per output
  column) stream coalesced `vec4` (or scalar) rows of `B` (`[N, K]`) directly into registers while broadcasting `A`
  (`ROWS ∈ {1, 2, 4, 8}`) from L1 and reducing along `K` with a barrier-free 32-wide `subgroupAdd` on native GPUs
  (256-byte shared-memory tree fallback on WebGPU/portable adapters). Supports `F32 → F32`, `F16 → F16`, and
  `F16 → F32` (`matmul_as`), two-level batching, `alpha`, row/column bias, and fused activations in 4 storage buffers.
- **Plain-GEMM Split-K** (`kernels::gemm::split`, `gemm_split_finish` / `gemm_split_finish_res`, shared by both
  regular `gemm` and tensor-core `coop_gemm`): when a dense-output plain GEMM (`CONV_MODE = 0`, `total_elems ≥ 4,096`)
  schedules fewer than 128 workgroups on long reductions (`k_tiles / MIN_CHUNK_TILES ≥ 2`, with `MIN_CHUNK_TILES = 8`
  for regular tiles and `7` for tensor-core `BK = 32`, e.g. `DiTWorldModel` SwiGLU `w_down` `K = 680/1024`), `K` is
  split into up to 8 `f32` partial slabs and reduced once in `gemm_split_finish[_res]` (`vec4` when `N % 4 == 0`),
  fusing `alpha`, row/column bias, optional residual, and activation in F32 registers before final dtype conversion.
- `CONV_MODE = 1` turns the same generator into implicit-GEMM conv. The B tile is gathered straight from the NCHW
  image. Each thread keeps four neighbouring output pixels for the whole K loop (one on tensor cores), and before the
  loop it builds each pixel's
  **tap mask** (bit `kh·KW + kw` set when the tap lies inside the image; windows of at most 32 taps) and the
  address of its window's top-left element, so each gathered element costs one division by the constant
  `KH·KW`, a bit test and an add instead of rebuilding the row and column and four bounds checks (both
  generators; larger windows keep the bounds-checked gather). That made the batch-16 forward GEMM time 4–5.5%
  shorter on tensor cores and the f32 forward's median throughput 1.8–2.7% higher (docs/notes/hill/r2-gpu-gemm.md).
  The gather's `k < K` test is compiled out only when M, N and K are all tile multiples. No im2col buffer is
  ever written.
- **Forward split-K** (`kernels::conv::split`, both generators). folo's 3×3 convs at 40 and 20 px have few output
  tiles but a long `K` (64–256 workgroups at batch 16 for 80 SMs, `K` up to 4608), and at batch 1 every layer
  below 160 px has only a handful. When a forward implicit-GEMM conv has fewer than 320 workgroups and at least 18
  `BK` tiles of `K` (plus severely under-occupied regular `BK ≤ 16` small-output convs with `128 ≤ out_elems < 8,000`,
  `groups ≤ 32`, and `k_tiles ≥ 36`, such as 64×64 P4/P5 3×3 convs on F32 and non-tensor-core F16), `K` is split into up to 8 chunks, aiming at about 480 workgroups. The count is capped at one
  chunk per 9 tiles of `K` (`splits <= k_tiles / 9`); that caps the count, not every chunk's length: the chunks
  are one length, a multiple of `BK`, and the last one ends short (`K = 441` at `BK = 16`: 28 tiles, 3 chunks of
  160, the last 121 long). Every chunk is a workgroup layer (`SPLIT = true`) that writes an f32 partial
  slab of the whole output without bias or activation, and `conv_split_finish` sums the slabs (unrolled, `vec4`
  when `OH·OW` is a multiple of 4) and applies the bias and activation, rounding to f16 for an f16 output. The
  slabs come from the buffer pool (at most 64 MiB). `ConvPlan::splits` forces a chunk count (tests, tuning);
  `cargo bench -p folo-gpu --bench conv_model` times folo-n / folo-s's weakest forward convs, and with
  `FOLO_CONV_TUNE=1` every regular tile config at 1–8 chunks (on tensor cores: every tensor-core config, then the
  picked one at 1–8 chunks). 1×1 stride-1 convs (the pointwise GEMM) and depthwise
  convs are not split; a strided 1×1 conv is implicit GEMM and is. An unsplit conv whose output buffer is also one
  of its inputs, and any conv whose output is also its bias or residual, writes to a pool buffer that is then
  copied over the output, since one buffer cannot be bound read-only and writable at once. For some single-image
  3×3 layers the dispatch also [halves the tile height](#fewer-rows-per-spatial-tile) while keeping the original
  K chunks.
- `CONV_MODE = 2` is the input gradient as a transposed conv: each thread owns one input pixel and, for
  `k = (c_out, kh, kw)`, reads the output-gradient pixel `((ih + PH - kh·DH) / SH, (iw + PW - kw·DW) / SW)` when
  the divisions are exact and in range (a strided conv leaves the rest zero); stride-1 windows of at most 32 taps
  use a per-column tap mask (`dx_tap_mask`, both generators) just like forward `CONV_MODE = 1`. `A` is the weight
  permuted once to `[groups, C_in/g, C_out/g, KH·KW]`.
- **Fused 2×2 sub-pixel stride-2 input gradient** (`CONV_MODE = 1` with `SUBPIXEL`, both generators): for 3×3
  stride-2 dilation-1 non-depthwise convs, pairing input pixels `(2u + qy, 2v + qx)` over `⌈H/2⌉ × ⌈W/2⌉` cells
  turns the transposed conv into a single 2×2 stride-1 conv (`C_out/g → 4·C_in/g`) over `dY` with shift
  `bh = ⌊(PH − 1)/2⌋`, `bw = ⌊(PW − 1)/2⌋` and `off = P − 2b ∈ {1, 2}` (handling every odd/even `H`/`W`, padding,
  and group count). `conv2d_subpixel_pack` packs the weight once into `[groups, 4·C_in/g, 4·C_out/g]` with row
  order `ci·4 + qy·2 + qx`, and the GEMM epilogue performs the 2×2 pixel shuffle directly into `dX` (aligned
  `vec4` stores when `W % 4 == 0`, scalar bounds-checked stores otherwise) with zero intermediate shuffle buffer —
  2 dispatches instead of 5. Tensor cores always take this path (on `C64X128_S4` from 512 groups when 128 columns
  do not pad, else on `C64X64`), while the regular generator uses it for `C_in/g ≤ 32` and switches to tap-masked
  stride phases above that where compute FLOPs (`1×` vs `16/9×`) dominate. Like WGSL shaders generally, this path
  assumes finite `dY` inputs: out-of-phase taps in the packed 2×2 weight are `0.0`, so an `±inf` in an adjacent
  `dY` pixel can yield `NaN` (`0 · inf`), whereas the CPU reference and stride-phase path skip out-of-phase taps.
- **Stride phases** (`CONV_MODE = 2` with `PHASE`): for other strided convs with dilation 1 (not depthwise), only
  the taps `kh ≡ (ih + PH) mod SH` (and likewise for `kw`) reach input row `ih`, so the plain transposed conv
  multiplies by zero for 3/4 of its `K` at 3×3 stride 2. The input pixels split into `SH·SW` phases by
  `((ih + PH) mod SH, (iw + PW) mod SW)`; each phase is a dense implicit GEMM with `K = C_out/g · th · tw` (1, 2, 2
  or 4 taps of the 9 at 3×3 s2, constants `PTH` / `PTW`), using a per-column tap mask (`phase_tap_mask`) for up to
  32 taps so its `B` gather drops per-tap bounds checks, and its epilogue writing column `j` to plane offset
  `(IH0 + SH·(j / WR))·W + IW0 + SW·(j mod WR)` (`ppix`). `conv2d_phase_pack` packs the weight per phase once
  (`[phase][g][C_in/g][C_out/g][th·tw]`, the `A` of each phase), replacing the permute. One dispatch per phase with
  taps: only the `min(SH, KH) · min(SW, KW)` such phases are packed and run, so scratch and host work do not grow
  with the stride; when the kernel is smaller than the stride, the input gradient is cleared first and the other
  phases' pixels stay zero. Both the regular and the tensor-core generator have it.
- **Pointwise 1×1 weight gradient** (`CONV_MODE = 0`, `TRANS_B = true`, both generators): for 1×1 stride-1
  unpadded non-depthwise convs with `H·W ≥ BK`, `N·groups ≤ 65535` and `N·weight_elements ≤ 16,777,216`,
  each image's spatial plane is contiguous, so `dW = ∑_n dY_n · X_nᵀ`
  runs as a division-free batched per-image split-K `A·Bᵀ` GEMM over `K = H·W` with `vec4` loads on both `dY` and
  `X` when `H·W % 4 == 0` (on [deep tiles](#choosing-a-tile); tensor cores use the 64-deep `C16X32` / `C16X64` /
  `C32X32` / `C32X64` / `C64X64`). When `splits > 1`,
  `conv2d_wgrad_reduce` sums the f32 partial slabs into `gw` using a zero-barrier 4×-unrolled flat 1-D
  `@workgroup_size(64)` `vec4` path for wide weights (`(wn/4 ≥ 4096 && splits ≤ 256) || (wn/4 ≥ 2048 && splits ≤ 64)`)
  and an 8-column coalesced 256-thread reducer for smaller weights (1-barrier 32-wide `subgroupShuffleDown` in
  1 KiB shared memory when subgroups are available, or a portable 5-barrier `@workgroup_size(8, 32)` tree otherwise;
  falling back to `reduce_cols` when `wn % 4 != 0`).
- **Wide pointwise weight gradients** keep the batch folded into K when per-image slabs exceed the cap.
  For ungrouped FOLO2-X projections at batch 32 (20×20 with 960, 1600 or 1920 inputs and 960 outputs,
  or 40×40 with 1280 inputs and 640 outputs), the cooperative `C128X64_S4` kernel uses `CONV_MODE = 3` with
  `VEC_B`. Each lane reads four contiguous pixels per input channel and stages them in the same shared tile
  as the scalar window loader. The image index is computed per vector because a 32-pixel tile can span two
  400-pixel planes. The split boundaries, f32 partials and reduction order stay the same.
- `CONV_MODE = 3` is the windowed weight gradient: when the target split count already reaches `N` (`PER_IMG =
  true`, both generators), `b1` indexes the image and `K = OH·OW`, eliminating `/ OHOW` and `% OHOW` from both `A`
  and `B` loads; otherwise `K = N·OH·OW` folds the batch into the reduction. A thread that owns few columns (at most 8
  on tensor cores, 16 in the regular generator) decodes their `(ci, kh, kw)` once before the K loop
  (`wgrad_b_setup`). The regular generator also builds one tap mask per pixel for windows of at most 32 taps, so each
  value costs a bit test instead of four comparisons. Tensor cores keep the comparisons: with masks their weight
  gradients ran up to 24% longer. The `B` tile is loaded in
  runs of pixels: neighbouring invocations take `min(bk, 16)` (8 on tensor cores) neighbouring `k` of one
  `(c_in, kh, kw)` column (of four columns in the regular generator), then the next
  columns (`conv::wgrad_b_units`), so a warp's gather reads a few contiguous pieces of image rows instead of one
  element per image plane (neighbouring columns are a whole plane apart: each invocation owned one column before,
  and a 1×1 layer's weight gradient ran at about 3 TFLOPS). The k-major workgroup tile is padded so these stores
  hit distinct banks: by one vec4 per row in the regular generator, while the tensor-core one's rows are already
  `bn + 8` halves apart (or
  column-major `bk + 8` halves when `B_COL` is active, counted in `workgroup_bytes_for`); a run of a whole warp
  along `k` made the f16 stores conflict 4-way and the tensor-core weight gradients 3× slower. The stem shape (per
  group: `C_out/groups ≤ 16` and `N = C_in/groups·KH·KW ≤ 32` columns, e.g. 3→16 with `N = 27`) runs on tensor
  cores with the 64-thread `C16X32` tile when tensor cores are enabled, and takes the 16×32 regular `STEM` tile
  (32 invocations, split-K up to 1024 chunks) when they are off; wider weights with `N ≤ 32`, such as `folo-s`'s 3→32
  stem, take 32×32 tiles (`C32X32` or `SQUARE32`).
  `SPLIT = true` splits `K` into chunks, one per extra workgroup layer, each writing a
  partial weight slab that `conv2d_wgrad_reduce` sums: early layers have only a few output tiles but hundreds of
  thousands of `K` steps. The spatial sizes (`IH`, `IW`, `OH`, `OW`) are specialisation constants here (in both
  generators), because the gather divides `k` by `OW` (and `OH·OW` when not `PER_IMG`): a constant divisor is a
  multiply and a shift, a runtime one a dozen instructions. That made the tensor-core weight gradients of a folo-n
  step about 5 ms faster (the AMP step 366 → 449 img/s); the f32 kernels are bound elsewhere and did not change.
  A training run compiles one weight-gradient pipeline per layer shape (a few dozen).

#### Choosing a tile

| Tile | `BM × BN × BK` | Outputs per thread | Threads |
|---|---|---|---|
| `LARGE` | 128×128×8 | 8×8 | 256 |
| `MEDIUM`, `WIDE_16K` | 64×128×16, ×8 | 8×8 | 128 |
| `SMALL`, `SMALL_16K` | 64×64×16, ×8 | 8×4 | 128 |
| `TALL_16K` | 128×64×8 | 8×8 | 128 |
| `SMALL_8X8` | 64×64×16 | 8×8 | 64 |
| `ROWS32` | 32×128×16 | 4×8 | 128 |
| `HALF`, `COMPACT_32X64` | 32×64×16 | 4×8, 4×4 | 64, 128 |
| `DEEP` | 32×64×32 | 8×4 | 64 |
| `ROWS16` | 16×64×32 | 4×4 | 64 |
| `POINTWISE`, `COMPACT_32X32` | 32×32×32, ×16 | 4×4 | 64 |
| `COMPACT_32X16` | 32×16×16 | 4×4 | 32 |
| `COMPACT_16X32_BK32`, `COMPACT_16X32` | 16×32×32, ×16 | 4×4 | 32 |

The rules come from timing sweeps on an RTX 4080 SUPER (80 cores), the only GPU they were measured on. Three things
decide which tile wins:

- **Occupancy.** A small grid leaves cores idle on wide tiles, so it runs faster on more, smaller groups. The rules
  count the groups of 64×128 over all batches.
- **Memory order.** A tile reads `BK` neighbouring values from every row it covers, then jumps ahead in memory. Where
  `K` runs along the stored rows of an operand (`A`, `Bᵀ`, and both operands of a weight gradient), a deeper tile reads
  memory in longer runs. With `Aᵀ · B` it runs across the rows of both, and wide tiles win.
- **Work per thread.** A thread that owns 8×8 outputs reuses each loaded value more than one with 4×4. That pays off
  once there are enough groups. More threads per group do not help beyond that: `MEDIUM` beats 128×128 tiles with
  the same 8×8 outputs on nearly every shape.

Which rule applies depends on the product. The rules are the same for F32 and F16:

- **Plain GEMMs** (`pick_config`): the `COMPACT_16X32` tiles or `ROWS16` for `M ≤ 16`. Above that, `MEDIUM` from 64
  groups if it pads neither side by more than 25%, `SMALL_8X8` where 128 columns would, and `DEEP` where 64 would too.
  Smaller grids take `DEEP`, and those below 24 groups of 64×128 `POINTWISE`, or `COMPACT_32X16` for `N ≤ 64`.
  `M ≤ 32` chooses among the 32-row tiles in the same way. `K < 32` keeps `SMALL`, or `WIDE_16K` when
  `ceil(N / 64) > 65,535`.
- **k×k convolutions and their stride-1 input gradients** (`pick_config_conv`): `COMPACT_32X16` and `COMPACT_32X32` for
  planes of at most 16 and 32 pixels. From 24 groups of 64×128, `MEDIUM` on planes from 4,096 pixels and `SMALL` on
  smaller ones, `HALF` when `M ≤ 32` or 64-row tiles would pad by over 25%, and `ROWS16` for `M ≤ 16`. Smaller grids take
  `SMALL`, or `COMPACT_32X64` below 8 groups. The halo kernels reuse the split of `K` that this choice implies.
- **1×1 convolutions, their input gradients, and each phase of a strided input gradient** (`pick_config_sparse_for`):
  `POINTWISE` below 64 groups if `K ≥ 32`. Otherwise `SMALL_8X8` from 1,024 pixels, for `M > 32` that 64-row tiles pad by
  at most 25%, and the k×k rule for the rest.
- **Weight gradients** (`conv/weight_grad.rs`): by the shape of the weight. k×k ones take `SMALL`, or `MEDIUM` from 256
  rows and more than 1,024 columns, and narrower tiles for `M ≤ 32` or `N ≤ 32`. 1×1 ones take `SMALL_8X8` on planes
  below 4,096 pixels and `DEEP` on larger ones, or 32×32 tiles for up to 64 channels and where 64 columns would pad.

`LARGE` only remains for outputs with more rows than 65,535 tiles of 64 cover. Devices with 16 KiB of workgroup memory
use `TALL_16K` for them.

Measured on that GPU (Vulkan, driver 621.01) in F32 against the previous generator, whose tiles were scalar, and its
rules. The builds alternated; each number is the lowest GPU time of 2 or 3 rounds in ms. The inference rows include the
[halo rules](#reusing-rows-in-the-image-detector) that changed with it.

| Workload, F32 | Before | After | Ratio |
|---|---:|---:|---:|
| folo-n training step, B=16, 640 px | 36.1 | **33.3** | 1.08× |
| folo-s training step, B=16, 640 px | 82.8 | **75.3** | 1.10× |
| folo2-n forward + backward, B=8, 640 px | 14.9 | **13.8** | 1.09× |
| folo2-s forward + backward, B=8, 640 px | 33.6 | **30.5** | 1.10× |
| folo2-l forward + backward, B=8, 640 px | 109.3 | **100.4** | 1.09× |
| UNet-n world model step, B=16, 64 px | 14.5 | **13.0** | 1.12× |
| UNet-n world model step, B=16, 128 px | 49.8 | **45.2** | 1.10× |
| DiT-S world model step, B=16, 64 px | 25.3 | **23.7** | 1.07× |
| folo-n inference, B=1 / B=16 | 0.87 / 7.14 | **0.82 / 6.60** | 1.06× / 1.08× |
| folo-s inference, B=1 / B=16 | 1.88 / 19.9 | **1.70 / 17.9** | 1.10× / 1.11× |
| DiT-M world model inference, B=1 | 3.14 | **2.67** | 1.18× |

The weight-gradient GEMMs of a training step gained most (1.18× in folo-n, 1.22× in folo-s), the input gradients 1.11×
and the forward convolutions 1.08–1.09×. Smaller tiles also give more workgroups, so half as many layers need their `K`
split and summed in a second pass. In F16 without tensor cores the detectors' inference is 1.04–1.11× faster, but a few single
shapes got slower: the 1×1 input gradient of 64 → 64 channels at 80×80 (303 → 337 µs at batch 16) and the 3 → 32 stem's
weight gradient (421 → 478 µs). Tensor cores have their own generator, whose shaders did not change.

The driver tells how many registers a kernel needs through `VK_KHR_pipeline_executable_properties`. That is worth a look
when a small change of the source moves the time of a kernel by 10% or more: the compiler then picked another schedule.
Two such cases are pinned in `TilePlan::new`.

#### Smaller workgroups for single-image projections

A 20×20 map projected to 256 channels gives a 256×400 product. 64×64
tiles cover it with 28 workgroups of 128 threads, 32×32 tiles with
104 groups of 64 threads. This lets more parts of a small image run at
once. Each thread still accumulates 4×4 outputs in increasing channel
order. Loading 32 channels instead of 16 per tile halves the number of
barriers for these projections. The selector conservatively requires
18,432 bytes of workgroup storage. It budgets one extra `vec4` per row of
both tiles. The generated pointwise shader pads only the first tile, so its
two buffers use `2 × 32 × (36 + 32) × 4 = 17,408` bytes in total.
Smaller tiles can load the same values more often. The [NVIDIA matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
discusses the balance between reuse and parallelism.

The 32×32 choice applies to portable 1×1 convolution on NVIDIA Vulkan
with gradients disabled, including a channel concatenation. It requires
a single image, row bias and SiLU, enough shared memory, 64–512 output
channels divisible by 16, 128–1024 input channels divisible by 32 and
128–6400 output sites divisible by four. The old grid estimate
`ceil(M/64) × ceil(N/64)` must be at most 100. Other models with matching
shapes can use the same dispatch. Explicit tile choices and cooperative
matrix dispatch still take priority.

**Small detector maps.** At 640 px, FOLO-n's last feature map (P5) has
20×20 sites. Its attention block also uses 1×1 convolutions with identity
activation. For a 256 → 128 projection the ordinary 64×64 tile gives
just 14 workgroups. A 32×16 tile gives 100 groups of one warp each.
Each thread still accumulates 4×4 outputs, with the same sequence of
F32 multiply-adds, bias, optional residual, activation and storage cast.

This narrower tile takes priority for a single image on NVIDIA Vulkan
with gradients disabled, a row bias, and 128–400 sites divisible by
four. Both channel counts must be multiples of 32, with 64–512 inputs
and 64–256 outputs. The depth of 32 needs a workgroup storage budget of
14,336 bytes. Within those guards, identity projections always select
32×16×32; SiLU projections select 32×16×32 only when `K < 128`
(measured against 64×64×16) or when `N % 32 == 16` (where 32×32×32 leaves
a half-empty column tile, such as 12×20 = 240 and 20×20 = 400). Other
`K ≥ 128` SiLU shapes keep 32×32×32 when its 18,432-byte budget fits,
avoiding extra weight reloads when no 32-column half-tile is eliminated.

Run `FOLO_BENCH_P5=1 FOLO_GPU_PROFILE=1 cargo bench --profile fast -p folo-gpu --bench pointwise`
to compare 12×20 and 20×20 projections against the preceding tiles on NVIDIA
Vulkan. The controls use 32×32×32 for `K ≥ 128` SiLU and `pick_config_conv`
for identity. The feed-forward row isolates the projection without
the residual addition.

On an RTX 4080 SUPER (driver 621.01), each number below is the sum of
nine projection times in µs, one per shape, with equal weight. For each
shape, GPU timestamps measure nine alternating pairs of 128 calls after
eight warm-ups per side. Take the median per call across the nine pairs,
then the median across three process launches.
All 108 comparisons were faster and had zero maximum absolute difference.
The sums measure the projections alone, without weighting them by how
often they run in a detector.

| Sites | F32 previous | F32 narrow | F16 previous | F16 narrow |
|---|---:|---:|---:|---:|
| 12×20 | 122.18 | 88.06 | 122.40 | 90.02 |
| 20×20 | 126.52 | 93.26 | 128.67 | 93.11 |

A separate RTX 4080 SUPER sweep across eight grids (`N ∈ {128, 144, 240, 260, 272, 280, 384, 400}`,
three launches per shape, 480 comparisons total, zero max absolute error) motivated the SiLU rule:
against 64×64×16, `K = 64` won 192/192 (−20.57% F32, −19.60% F16) and `K = 96` won 192/192
(−29.40% F32, −28.30% F16). Against 32×32×32 at `K ∈ {128, 384}`, half-tile grids (`N % 32 == 16`)
won 48/48 (−10.47% F32, −21.96% F16), whereas other grids won only 7/48 (+1.16% F32, +1.71% F16).
Identity projections at 14×20 and 16×24 won 48/48 against 64×64×16.

**Original 32×32 comparison.**

`cargo bench -p folo-gpu --bench pointwise` compares the previous
`pick_config_conv` with automatic dispatch on the same data. It uses
nine alternating pairs of 128 calls after eight warm-ups each, with
device synchronization around each timed group. It disables tensor
cores and uses F32 accumulation for both storage types.

On an RTX 4080 SUPER with Vulkan, driver 621.01, all 16 storage and geometry combinations
matched the original output exactly in all three launches. Each cell below is the median of
three process medians in microseconds per projection. Ratios divide those medians.

| Operation | Grid | Channels | F32 previous | F32 compact | Ratio | F16 previous | F16 compact | Ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SPPF | 20×20 | 512→256 | 46.44 | 23.54 | 1.97× | 48.48 | 29.01 | 1.67× |
| Neck | 20×20 | 384→256 | 35.97 | 17.50 | 2.06× | 35.36 | 22.79 | 1.55× |
| Neck | 12×20 | 384→256 | 33.73 | 15.60 | 2.16× | 35.34 | 18.25 | 1.94× |
| Neck | 30×30 | 384→256 | 34.11 | 21.50 | 1.59× | 35.96 | 24.26 | 1.48× |
| Neck | 40×40 | 384→256 | 41.70 | 29.76 | 1.40× | 40.87 | 28.01 | 1.46× |
| Projection | 20×20 | 256→128 | 22.41 | 8.85 | 2.53× | 21.30 | 7.94 | 2.68× |
| Upsample + skip | 40×40 | 384→128 | 34.54 | 20.74 | 1.67× | 32.59 | 18.24 | 1.79× |
| Upsample + skip | 80×80 | 192→64 | 22.05 | 16.52 | 1.33× | 20.79 | 15.08 | 1.38× |

The end-to-end comparison used a trained FOLO-n COCO v6 detector, Vulkan, one JPEG at a time.
The checkpoint SHA-256 was `3c2808a427c3ea038470f4a38917307796684fa3f92f40e485c4dc7ef8651a82`.
Run `folo predict --model folo-n-coco-v6.folo --device gpu:0 --precision f32 --imgsz 640 --json`
with the first 96 COCO val2017 JPGs in filename order. Repeat with `f16`. Rank adds
`--score dfl-rank --fusion sebf --iou 0.78 --max-det 1000`. Paired adds `--paired-imgsz 960` to Rank.
Keep the default confidence of 0.25. Total time includes decoding, preprocessing, inference and
postprocessing as reported by the CLI. The first eight images count toward the parity check but
not toward latency. Each number is the median of six process medians in ms. The process order
within each pair alternated. A win is a lower median total time for the new build.

| Mode | Storage | Previous inference | Compact inference | Previous total | Compact total | Ratio | Wins | Detections |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Default | F32 | 1.821 | 1.372 | 3.700 | 3.333 | 1.11× | 6/6 | 597 |
| Default | F16 | 1.792 | 1.343 | 3.655 | 3.307 | 1.11× | 5/6 | 595 |
| Rank | F32 | 1.894 | 1.448 | 3.810 | 3.368 | 1.13× | 6/6 | 688 |
| Rank | F16 | 1.851 | 1.426 | 3.745 | 3.438 | 1.09× | 6/6 | 688 |
| Paired | F32 | 4.194 | 3.770 | 6.519 | 6.140 | 1.06× | 6/6 | 775 |
| Paired | F16 | 4.100 | 3.736 | 6.451 | 6.048 | 1.07× | 6/6 | 776 |

At each precision all serialized boxes, scores, classes and their order matched the control.
A separate check at `--conf 0.001` on the first 48 images for Rank and Paired matched all 53,517
detections across both precisions. These are latency and numerical comparisons on one device.
Background load varied. One F16 default process was slower and the P90 improvement did not
repeat in every pair. The compact choice does not apply to batch 16.

The trained benchmark at square resolution (`gpu_trained`, `b1 640`) moved from 2.035 to 1.695 ms
for F32 and 1.890 to 1.590 ms for F16. All eight pairs improved. The control at batch 16 ran the
same kernels on both builds. Its square medians were 11.525 and 11.575 ms for F32, 10.320 and
10.520 ms for F16. The first row of the benchmark, which rotates different aspect ratios, varied
more from run to run. In one F16 pair it went from 2.70 to 3.24 ms. These figures include the
other desktop workloads on this GPU.

Use the [trained detector harness](../crates/folo-vision/benches/gpu_trained.rs) with
`FOLO_BENCH_SCALES=n`, `FOLO_BENCH_PRECISION=f32` or `f16`, `FOLO_BENCH_ITERS=96`,
`FOLO_BENCH_IMAGES_N=16`, `FOLO_BENCH_IMAGES` set to COCO val2017 and
`FOLO_BENCH_WEIGHTS` pointing to the same checkpoint. Each number is the median of four
process medians. The previous GPU code is from the tree of `15a9b0516`. An earlier trial
while the GPU was saturated was stopped before completing a pair and excluded from these runs.

#### Fewer rows per spatial tile

A 32-channel output on a 40×40 grid illustrates a different source of
wasted work. A 64×64 tile launches 256 threads and leaves half of the
output rows unused. With 32×64, 128 threads cover all 32 channels and
read the same input columns. In a 64-channel layer the smaller tile
instead doubles the number of workgroups. That gives more of the GPU
work to do, at the cost of reading some inputs twice.

The automatic choice starts from the existing 64×64×16 tile. It changes
only its first dimension. For 3×3 convolution with stride 1, padding 1
and dilation 1, write the implicit product as `M × K` by `K × N` with
`M = output channels`, `K = 9 × input channels` and `N = H × W`.
If the original plan splits K into `S` pieces then its grid has

```text
G = ceil(M / 64) × ceil(N / 64) × S
```

Use the smaller tile if `M ≤ 32` or `G < 128`. Both tilings must get
the same number **and length** of K chunks from the split planner. This
keeps the channel reduction order and temporary slab count fixed. Each
thread still computes 4×4 outputs. For example, at `M = 64`, `K = 576`
and `N = 400`, both plans use four partials of 144 products each.
The grid goes from 28 to 56 workgroups. A 64-channel layer at 80×80
already has 400 workgroups and keeps its original tile.

The strict cutoff matters. In the first trial, a 12×40 layer with
128 input and output channels, identity activation and 128 workgroups
ran **slower** with half-height tiles. All three launches and seven
repeats showed the regression at both precisions. The original tile took
about 16.9 µs in F32 and 16.7 µs in F16, against 17.2 and 17.5 µs with
half-height tiles. The final comparison keeps this layer as a control.

This is a measured heuristic for the tested image sizes on NVIDIA
Vulkan. It applies to single-image, ungrouped portable inference with
identity or SiLU, including a residual addition. Both channel counts
must be multiples of 16 in 16–256. The number of output sites must be
a multiple of four in 64–8192. Recording gradients or specifying either
part of a convolution plan preserves the regular choice. Cooperative
matrices, concatenations, sparse sites and upsampling keep their own
paths.

`cargo bench -p folo-gpu --bench spatial` times the explicit previous
tile and the automatic choice on the same data. The paired timing
protocol is the same as for [pointwise projections](#smaller-workgroups-for-single-image-projections).
The following are medians of three launches, in microseconds, on an
RTX 4080 SUPER. Each timed group includes all dispatches for the layer,
including the reduction when present. The benchmark also checks every
output. The last column counts faster launches at both precisions.

| Activation | H×W | Channels | F32 prior | F32 new | F16 prior | F16 new | Wins |
|---|---|---|---:|---:|---:|---:|---:|
| SiLU | 80×80 | 16 → 16 | 14.30 | 9.04 | 14.32 | 9.62 | 6/6 |
| SiLU | 80×80 | 32 → 32 | 22.21 | 14.28 | 21.98 | 14.39 | 6/6 |
| SiLU | 40×40 | 32 → 32 | 10.81 | 8.63 | 10.75 | 9.31 | 6/6 |
| SiLU | 40×40 | 64 → 32 | 16.02 | 10.58 | 15.91 | 11.03 | 6/6 |
| SiLU | 40×40 | 64 → 64 | 16.76 | 14.34 | 16.48 | 14.48 | 6/6 |
| SiLU | 20×20 | 64 → 64 | 11.15 | 8.74 | 10.87 | 9.41 | 6/6 |
| SiLU | 15×20 | 64 → 64 | 11.15 | 8.64 | 10.89 | 9.34 | 6/6 |
| SiLU | 30×30 | 64 → 64 | 11.68 | 10.76 | 11.28 | 11.17 | 6/6 |
| SiLU | 60×60 | 32 → 32 | 16.17 | 10.76 | 16.13 | 11.29 | 6/6 |
| SiLU | 80×80 | 64 → 64 (control) | 36.05 | 36.18 | 35.30 | 35.28 | 3/6 |
| Identity | 64×64 | 32 → 32 | 16.22 | 10.74 | 16.06 | 11.23 | 6/6 |
| Identity | 32×32 | 64 → 64 | 11.65 | 10.75 | 11.25 | 11.13 | 6/6 |
| Identity | 16×16 | 96 → 96 | 11.31 | 8.87 | 11.01 | 9.41 | 6/6 |
| Identity | 8×8 | 128 → 128 | 11.22 | 8.68 | 10.94 | 9.23 | 6/6 |
| Identity | 24×80 | 64 → 64 | 16.89 | 14.59 | 16.54 | 14.63 | 6/6 |
| Identity | 12×40 | 128 → 128 (control) | 16.90 | 16.91 | 16.68 | 16.67 | 2/6 |
| Identity | 8×8 | 256 → 256 | 18.52 | 13.78 | 17.93 | 14.85 | 6/6 |
| Identity | 48×160 | 64 → 64 (control) | 42.50 | 42.05 | 41.49 | 41.48 | 4/6 |

Across both precisions, 90 of 90 paired timings on the 15 selected
layers were faster. Maximum absolute difference was zero on every layer,
including the three controls. The 1×1 tests above also passed again.
Both benchmarks now fill the output with NaNs before each untimed check
to detect incomplete stores. The dispatch tests inspect the recorded tile
with cooperative matrices disabled.

**Trained workloads.** Both builds include the smaller 1×1 projections.
Use the same detector, commands and data as in the projection measurements
above. For the trained benchmark take the median of four process medians,
alternating the first build. Times are milliseconds per call. The `b1`
row rotates original image sizes. The two rows marked `640` use inputs
resized to 640×640. The batch of 16 uses the previous tile by design.

For [World](WORLD.md#batched-conditioning-and-guidance-in-a-recurrent-rollout),
set `FOLO_BENCH_GAMES=1` and use the trained Pong and Shooter checkpoints.
Each process times seven 16-frame rollouts per setting. All 12 configurations
across the two games, precisions and three schedules gave identical output
fingerprints in four paired launches. Every timed step replayed its plan.
The table shows two-step Euler without guidance. Guided time ratios ran
from 0.996× to 1.004×. The two-lane guidance path and the DiT model
exercise little or none of this dispatch.

For [Omni](OMNI.md#same-venue-forecast-check), take non-overlapping windows
0, 3, 6, 9, 12 and 15 from `Q1_side_60-90` at stride 5, with three real
frames and six forecast frames in each. Use `cargo bench -p folo-omni --bench color_feedback` with `OMNI_WEIGHTS`, `OMNI_RGB`, `OMNI_STEPS=1`,
`OMNI_HORIZON=6` and `OMNI_TIME_PAIRS=21`. Each cell is the median
of six window medians in ms per frame with feedback off. All timed
steps replayed. The per-frame CSV metrics matched for both settings of
RGB feedback. The camera models and games share a device with other
desktop workloads. These short tests measure latency and repeatability.

| Model | Previous | New | Ratio | Wins |
|---|---:|---:|---:|---:|
| FOLO-n F32 b1 | 1.345 | 1.310 | 1.027× | 3/4 |
| FOLO-n F32 b1 640 | 1.505 | 1.450 | 1.038× | 4/4 |
| FOLO-n F32 b16 640 | 10.270 | 10.415 | 0.986× | 0/4 |
| FOLO-n F16 b1 | 1.350 | 1.320 | 1.023× | 3/4 |
| FOLO-n F16 b1 640 | 1.510 | 1.445 | 1.045× | 4/4 |
| FOLO-n F16 b16 640 | 9.340 | 9.320 | 1.002× | 3/4 |
| Pong U-Net F32 | 2.070 | 2.014 | 1.028× | 3/4 |
| Shooter DiT F32 | 2.468 | 2.466 | 1.001× | 2/4 |
| Pong U-Net F16 | 2.072 | 2.049 | 1.011× | 3/4 |
| Shooter DiT F16 | 2.456 | 2.453 | 1.001× | 2/4 |
| Omni 320×96 F32 | 4.908 | 4.826 | 1.017× | 6/6 |
| Omni 640×192 F32 | 12.303 | 11.879 | 1.036× | 5/6 |

For the CLI, repeat the preceding [96-image comparison](#smaller-workgroups-for-single-image-projections)
with six launches per build, alternating order within each pair. Use the
1×1 improvement alone as the control. The table gives the median of the
six medians in milliseconds and the ratio of these totals. In both builds
the calling process used one logical CPU per performance core on the
i7-14700KF. Some runs shared the machine with compilation on its efficiency
cores.

| Mode | Storage | Previous inference | New inference | Previous total | New total | Ratio | Wins | Detections |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Default | F32 | 1.250 | 1.214 | 3.106 | 3.044 | 1.02× | 5/6 | 597 |
| Default | F16 | 1.268 | 1.251 | 3.077 | 3.049 | 1.01× | 3/6 | 595 |
| Rank | F32 | 1.389 | 1.313 | 3.241 | 3.210 | 1.01× | 5/6 | 688 |
| Rank | F16 | 1.344 | 1.324 | 3.185 | 3.173 | 1.00× | 3/6 | 688 |
| Paired | F32 | 3.345 | 3.221 | 5.511 | 5.324 | 1.04× | 5/6 | 775 |
| Paired | F16 | 3.220 | 3.124 | 5.338 | 5.249 | 1.02× | 5/6 | 776 |

The new choice reduced median end-to-end time in 26 of 36 pairs.
The 4,119 detections across the six configurations matched exactly, as did
all 53,517 detections for Rank and Paired at `--conf 0.001` on the first 48 images.
Single-view F16 was faster in half of its pairs. The workload
uses a single model and GPU. Small differences can change sign with load.

#### Sharing image rows in flow models

In the World and Omni U-Nets, adjacent output pixels read most of the
same 3×3 window. The direct kernel in `kernels/conv/halo.rs` computes
a 2×32 strip for 32 output channels. It loads four input channels at a
time. The four rows covering those windows are 34 pixels wide. Round
each row out to ten aligned `vec4` loads, with the unused lanes of
the two edge vectors discarded. Shared storage holds

- `4 × 4 × 10 = 160` input vectors, with zero padding at image edges,
- `32 × 4 × 9 / 4 = 288` weight vectors.

At F32 this uses 7,168 bytes per workgroup for either storage type.
The 640 input scalars cover 2,304 window entries for 64 pixels. These
counts describe reuse within one workgroup. Cache hits, other groups
and the original GEMM tile dimensions also affect memory traffic.
The [Im2win work by Fu et al.](https://arxiv.org/abs/2608.20725)
motivated testing how much of a patch to share. This implementation
stages the rows directly from NCHW in workgroup memory.

Each of the 128 invocations accumulates four adjacent pixels for each
of four filters. Given three consecutive aligned vectors `L, M, R`,
the horizontal taps are `[L.w, M.xyz]`, `M` and `[M.yzw, R.x]`.
Each thread repeats this pattern for three rows and four input
channels. Issuing the fixed loads explicitly with a common tail for
32 threads kept the small 64×64 case competitive.

Changing the summation order can affect recurrent predictions.
Ask the original implicit GEMM planner how it would partition K,
including the [smaller spatial tile](#fewer-rows-per-spatial-tile) rule.
For each full K interval the kernel starts from zero and applies
the same ordered F32 multiply-adds. Assign the first partial to a
running total, add subsequent partials in order, then add the bias
and optional residual before the storage cast. This removes the global
partial buffers and final reduction dispatch for split layers.
For example, a 64 → 64 convolution at 64×64 has four intervals of 144
taps. Keeping those four partials local avoids a 4 MiB scratch buffer.

Automatic dispatch applies on any adapter whose `max_workgroup_storage`
fits the strip (all strips use `<= 7,488` bytes, well under WebGPU's 16 KiB
floor) when gradient recording is disabled and a default convolution plan is
used, for any batch size with `N * m_tiles <= 65,535` (batch folded into
`group.z`). F16 cooperative matrices retain priority except on thin 3×3
layers (`C_out <= 8` or `C_in <= 8, C_out <= 16` for `HALO_SILU`, and
3-channel `Identity`/`Tanh` RGB heads for `HALO_OUT3` / `HALO_OUT3_TANH`).
For flow and VAE models, biased, ungrouped, stride-one 3×3 with padding and
dilation one and identity activation qualifies (`conv_halo` / `conv_halo_res`).
Filters may have 32, 64, 96, 128, 192 or 256 inputs and 32, 64, 96 or 128
outputs. The input offset (and per-image stride when `N > 1`) must be
four-element aligned. The image has even height ≥ 24, width ≥ 64 divisible by
32 and 3,840–262,144 pixels (`<= 1024` per side). In F32 it also needs
32 or 96 outputs or fewer than 4,096 pixels. Elsewhere the GEMM can use its
64×128 tile, which has been faster since tiles are stored as
[whole vectors](#gemm-design). Biased 3-channel RGB heads
(`C_in ∈ {16, 32, 64, 96, 128}`, `C_out = 3`, `Identity` or `Tanh`,
`8 | H`, `32 | W`, `4,096–262,144` pixels) dispatch the 64-thread `8×32×3`
strip (`conv_halo_out3` / `conv_halo_out3_tanh`, 6,832 B SMEM). Output aliases
and K partitions that cannot be covered by equal chunks of complete 36-tap
packets keep the original dispatch.

Run `cargo bench -p folo-gpu --bench halo` for synchronized microseconds
per call. A seeded batch runs both the ordinary gradient-enabled forward
and automatic inference on the same buffers with tensor cores off.
The benchmark fills the output with NaNs before each accuracy check
and reports the selected kernel from a dispatch trace. For each side
of nine alternating pairs it warms up eight times, times 128 calls and
reports the median. Results below are from one RTX 4080 SUPER on Vulkan,
measured against the GEMM of that time, whose tiles were still scalar.
The current one is faster, so run the benchmark for today's ratios.
The skip column marks a residual add.

| Kernel | Channels | H×W | Skip | F32 old | F32 auto | Ratio | F16 old | F16 auto | Ratio |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Strip | 64 → 64 | 64×64 | No | 31.11 | 22.29 | 1.40× | 28.61 | 20.53 | 1.39× |
| Strip | 64 → 64 | 64×64 | Yes | 31.16 | 22.45 | 1.39× | 28.72 | 20.54 | 1.40× |
| Strip | 128 → 64 | 64×64 | No | 48.73 | 39.09 | 1.25× | 46.47 | 38.04 | 1.22× |
| Strip | 64 → 64 | 96×320 | Yes | 126.43 | 91.80 | 1.38× | 120.64 | 81.30 | 1.48× |
| Strip | 128 → 64 | 96×320 | No | 240.81 | 168.69 | 1.43× | 235.64 | 159.45 | 1.48× |
| Strip | 96 → 96 | 48×160 | Yes | 111.92 | 56.72 | 1.97× | 106.47 | 54.77 | 1.94× |
| Strip | 192 → 96 | 48×160 | No | 210.54 | 107.93 | 1.95× | 211.71 | 104.96 | 2.02× |
| Strip | 128 → 128 | 48×160 | Yes | 124.77 | 90.62 | 1.38× | 122.58 | 84.15 | 1.46× |
| Strip | 256 → 128 | 48×160 | No | 231.82 | 175.30 | 1.32× | 228.66 | 163.68 | 1.40× |
| Strip | 64 → 64 | 192×640 | Yes | 490.45 | 353.36 | 1.39× | 439.46 | 312.35 | 1.41× |
| Strip | 128 → 64 | 192×640 | No | 908.01 | 714.95 | 1.27× | 857.73 | 635.78 | 1.35× |
| Strip | 128 → 128 | 24×160 | Yes | 77.78 | 50.87 | 1.53× | 75.82 | 47.56 | 1.59× |
| Strip | 256 → 128 | 24×160 | No | 148.34 | 95.43 | 1.55× | 145.02 | 91.97 | 1.58× |
| Control | 96 → 96 | 32×32 | No | 23.14 | 23.13 | 1.00× | 22.95 | 22.88 | 1.00× |
| Control | 64 → 64 | 80×80 | No | 36.28 | 36.30 | 1.00× | 35.77 | 35.67 | 1.00× |
| Control | 64 → 64 | 64×320 | No | 84.64 | 84.23 | 1.00× | 83.61 | 83.47 | 1.00× |

Every result was finite and the maximum absolute difference was zero.
The three controls respectively have too few pixels, an incomplete
horizontal strip and a K chunk of 192 that cannot be divided into
36-tap packets. Summing one call per selected shape gives
2.782 → 1.989 ms for F32 and 2.648 → 1.815 ms for F16. A full rollout
has a different mix of layers and includes other operations.

For [Omni](OMNI.md#same-venue-forecast-check) use the Court and Widefit
checkpoints, `Q1_side_60-90` windows 0, 3, 6, 9, 12 and 15 at stride 5,
three context frames and six predicted frames per window. With
`cargo bench -p folo-omni --bench color_feedback`, set `OMNI_STEPS=1`,
`OMNI_HORIZON=6`, `OMNI_TIME_PAIRS=21`, `OMNI_WEIGHTS` and
`OMNI_RGB`. Run each build once per window, pointing `OMNI_RGB` at
just that window's nine frames. A single invocation cycles over its
input windows and returns one median per feedback setting. Report
the six paired medians with feedback off. Both feedback settings
had byte-identical CSV metrics, with 126 timed plan replays per
setting per window. Model inputs and weights match across builds.

For [World](WORLD.md#batched-conditioning-and-guidance-in-a-recurrent-rollout)
use `cargo bench -p folo-world --bench guided` with `FOLO_BENCH_GAMES=1`
and the trained Pong and Shooter weights. Each process times seven
16-frame rollouts per configuration. The adjacent builds differ on
the ordinary inference path only by this kernel. The table reports
the median of six paired process medians in milliseconds per frame.
The starting build alternates within the six pairs. The World rows
use two unguided Euler steps.

| Workload | Ordinary | Shared rows | Ratio | Wins |
|---|---:|---:|---:|---:|
| Court F32, 320×96 | 4.727 | 4.271 | 1.11× | 6/6 |
| Widefit F32, 640×192 | 11.346 | 9.529 | 1.19× | 6/6 |
| Pong F32 | 2.0145 | 1.9125 | 1.05× | 5/6 |
| Pong F16 | 1.9775 | 1.9000 | 1.04× | 6/6 |

Pong's recorded operation count fell from 343 to 335 in F32 and from
351 to 343 in F16. The two-lane guided version and the Shooter DiT
had unchanged counts, with timing ratios from 0.996× to 1.023× on
this shared machine. The 72 World comparisons had identical rollout
fingerprints across both precisions, both games and all three schedules.
Every timed step used plan replay. These tests address numerical
agreement on those examples and latency on one GPU.

#### Reusing rows in the image detector

In FOLO-n, the first convolution has just three input channels and
16 filters. One 2×32 output strip needs 64 overlapping 3×3 windows.
At stride two those windows cover a 5×65 input patch in each color.
The workgroup fetches 17 aligned vectors per row, sharing the same
255 input vectors across all 16 filters. It loads the 27 scalar weights
of each filter once. There is no need to pad the channel count to four.

For four neighboring outputs, let `A, B, C` be three consecutive
four-pixel vectors in an input row. The left, center and right taps
at stride two use

```text
left   [A.w, B.y, B.w, C.y]
center [B.x, B.z, C.x, C.z]
right  [B.y, B.w, C.y, C.w]
```

One row of four results therefore needs three vector reads from the
shared patch. The last tap ends on the final lane. At stride one the
generator uses the [flow kernel's shifts](#sharing-image-rows-in-flow-models)
instead. The flow shaders keep their original instructions.

`conv/halo/shader.rs` generates six SiLU strip variants (`conv_halo_silu` and
residual-add `conv_halo_silu_res`). Each thread handles one row of four pixels
for two or four output channels. The footprint includes both the input and
filter arrays in F32, even with F16 storage. The table gives the output tile
per workgroup in rows × columns × filters.

| Layer | Stride | Channels in → out | Tile | Threads | Shared bytes |
|---|---:|---|---|---:|---:|
| RGB stem | 2 | 3 → 16 (non-TC / portable path) | 2×32×16 | 64 | 5,808 |
| Downsample | 2 | `16→32` (up to 64 KiB), `32→64` (b1, up to 32 KiB) | 4×8×32 | 64 | 7,488 |
| Narrow bottleneck | 1 | `16→8` or `8→16` (stride-1 F16 SiLU also bypasses tensor cores) | 4×16×8 | 32 | 3,456 |
| Wide stage2/3/head | 1 | `32→32`, `128→32` (`N > 1`) | 2×16×32 | 64 | 6,144 |
| Compact P5 (`20×20`) | 1 | `32→32`/`64→64` (`N ≥ 16`), `192→192` (`N ≥ 8`) | 4×20×32 | 160 | 7,296 |
| Other bottlenecks | 1 | `32→16`, `16→32`/`32→32`/`64→32` (up to 64 KiB), `32→64` (up to 32 KiB) | 2×8×16 | 32 | 3,328 |

The selector in `conv/halo.rs` runs on any adapter (including WebGPU) whose
`max_workgroup_storage` fits the strip (all six use `<= 7,488` bytes), for any
batch with `N * m_tiles <= 65,535`, an ordinary inference plan, a biased
ungrouped 3×3 convolution with SiLU, unit padding and dilation, and optional
residual add (`conv_halo_silu_res`, 5 storage bindings). Earlier
cooperative-matrix choices retain priority (including on the stride-2 RGB stem)
except on thin stride-1 F16 SiLU layers (`C_out <= 8` or `C_in <= 8, C_out <= 16`,
such as `16→8` / `8→16`). The input offset and batched stride must be four-element aligned, the
output grid must fit complete tiles and the input dimensions must be even at
stride two. A buffer that aliases the output rules this path out. The selector
bounds the area separately for each channel pair. The sizes in the table are
the bytes of one output channel over the whole batch, `N · H · W` times 4 in
F32 or 2 in F16. Beyond them the implicit GEMM has enough workgroups to fill
the GPU and is faster. It also takes `64→64` and `128→64` on every other plane
than 20×20, and all wider layers at stride two.

The RGB stem requires one 27-term sum. The other shapes read four
input channels per packet and use the original ordered F32 partials.
If a split would cut a 36-term packet or shorten the last chunk, the
implicit GEMM handles the layer. Bias and SiLU follow the last addition
and precede the final storage cast.

Run `cargo bench -p folo-gpu --bench halo` on the same NVIDIA Vulkan
adapter for both revisions. For the parent, copy just the updated
`benches/halo.rs` into the crate. Compare the **automatic** column.
The adjacent timing in each build is a separate, gradient-enabled
implicit GEMM control. The benchmark clears each output to NaNs before
checking it, traces the selected path, disables tensor cores, and takes
nine alternating pairs of 128 dispatches after eight warm-ups per side.

The RTX 4080 SUPER ran the new and parent benchmarks in both orders.
The table sums the per-shape medians across those two runs, in
microseconds for one call of each shape. Each shape carries equal
weight here, independent of its frequency in a model. The parent's GEMM
still had scalar tiles, and some of these shapes have since gone back to
the faster GEMM of today. The 22 selected
shapes were faster in both precisions. The largest absolute difference
from the implicit GEMM control was zero across all 42 shapes in both
precisions, including 16 flow-model cases. The four image controls
are 64 → 64 at stride two on 48×80 and 144×144, 32 → 32 on 52×52
at stride one, and 128 → 128 on 40×40 at stride two.

| Layer | Shapes | F32 parent | F32 strips | Ratio | F16 parent | F16 strips | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB | 3 | 79.00 | 41.08 | 1.92× | 82.90 | 38.84 | 2.13× |
| Downsample | 5 | 267.10 | 162.01 | 1.65× | 265.39 | 158.88 | 1.67× |
| Narrow | 6 | 169.75 | 51.01 | 3.33× | 184.94 | 48.17 | 3.84× |
| Other | 8 | 113.39 | 87.64 | 1.29× | 115.89 | 80.17 | 1.45× |
| All selected | 22 | 629.23 | 341.74 | 1.84× | 649.12 | 326.07 | 1.99× |
| Image controls | 4 | 167.47 | 167.34 | 1.00× | 165.78 | 165.82 | 1.00× |

**Trained detector.** Compare `folo predict` at batch one against
the previous GPU path using the [COCO v6 checkpoint](notes/pyramid-readout.md).
The reference CLI included four-view refinement from the working tree of
#1184, before its CLI help and status corrections. Its GPU library matches
`1aa5390019`. Both builds ran the same JSON inference options.
Use the same GPU, eight Rayon workers on eight physical performance
cores and `--device gpu:0 --precision f32 --conf 0.25 --json`, then repeat
with `--precision f16`. For each row and precision, run six matched
process pairs, alternating the first build. Sort COCO val2017 by
filename. Start every invocation with the same eight warm-up images,
then time one of six disjoint 64-image blocks from the remainder.
Report the median of the six per-process medians in milliseconds.
Each cell shows previous → strips. Wins count faster inference pairs.
Total includes preprocessing and postprocessing, and excludes startup.

| Mode | F32 inference | Wins | F32 total | F16 inference | Wins | F16 total |
|---|---:|---:|---:|---:|---:|---:|
| Default | 1.210 → 1.190 | 4/6 | 3.467 → 3.219 | 1.213 → 1.193 | 5/6 | 3.301 → 3.377 |
| Rank | 1.299 → 1.274 | 4/6 | 3.499 → 3.378 | 1.378 → 1.346 | 4/6 | 3.788 → 3.842 |
| Pair | 3.249 → 3.053 | 6/6 | 5.662 → 5.413 | 3.183 → 2.884 | 6/6 | 5.512 → 5.179 |
| Four | 6.811 → 6.231 | 6/6 | 9.825 → 9.422 | 6.769 → 6.205 | 6/6 | 9.924 → 9.434 |
| Refined | 6.831 → 6.281 | 6/6 | 10.244 → 9.714 | 6.793 → 6.112 | 6/6 | 10.257 → 9.108 |

Default uses a single 640 px view. The other rows add
`--score dfl-rank --fusion sebf --iou 0.78 --max-det 1000`.
Rank uses one 640 px view. Pair adds `--paired-imgsz 960`.
Four replaces the size flags with `--pyramid-sizes 576,640,832,1152`.
Refined adds `--refine-pyramid` to Four.

All 60 pairs had identical JSON box, class and score fingerprints.
Separately, a batch-one `folo val` with the Refined settings on all
5,000 COCO val2017 images reproduced the entire COCO metrics record
in each precision, including per-class results. AP was 44.15263 in F32
and 44.15742 in F16.
The four-view inference gains appeared in every pair. At 640 px,
inference improved by only 0.02–0.03 ms. CPU image preparation varied
by more than that, and both F16 single-view totals rose. The table
measures one machine and a frozen checkpoint. A different GPU or
batch size needs its own measurement.

#### Projecting coarse detector features

The two top-down stages of the detector neck double a feature grid, concatenate
it with higher-resolution features and apply a 1×1 convolution. All four
children of a coarse cell see the same first channels. For each output channel
the GPU can accumulate those channels once, copy the F32 accumulator into
four registers and continue each dot product with its own fine-grid inputs.
The second Small stage also reads detail features from P2. The shader adds bias
and applies SiLU after the last input channel, with one final storage conversion.

At an input size of 640×640 this saves `3 × H × W × C_in(coarse) × C_out`
multiply-adds per stage and avoids writing an expanded input tensor.

| Detector | Coarse grid | Coarse + fine channels | Outputs | MACs saved |
|---|---:|---:|---:|---:|
| Nano (v1) | 20×20 | 256 + 128 | 128 | 39,321,600 |
| Nano (v1) | 40×40 | 128 + 128 | 64 | 39,321,600 |
| Nano (v2 / v2-n-plus) | 20×20 | 192 + 128 | 128 | 29,491,200 |
| Nano (v2 / v2-n-plus) | 40×40 | 128 + 128 + 32 | 64 | 39,321,600 |
| Small (v1) | 20×20 | 512 + 256 | 256 | 157,286,400 |
| Small (v1) | 40×40 | 256 + 256 | 128 | 157,286,400 |
| Small (v2) | 20×20 | 384 + 256 | 256 | 117,964,800 |
| Small (v2) | 40×40 | 256 + 256 + 64 | 128 | 157,286,400 |

`project_upcat2x` assigns 128 threads to 64 output channels and 16 coarse
sites per batch item (`workgroup_id.z` indexes `0..B` with `B ∈ 1..=65535`).
Each lane projects two adjacent cells for four channels. A horizontal
`xxyy` swizzle and two copies of that vector seed the two child rows.
Coarse rows must have an even width. A partial workgroup zeroes inactive
loads and keeps every thread at the shared-memory barriers. The 16-channel
weight and input tiles use 8,256 bytes of workgroup storage.

Automatic selection works on any adapter with `max_storage_buffers >= 6` and
`max_workgroup_storage >= 8,256` (including WebGPU), requiring fused inference
without gradient recording, batch `1..=65,535` (with `u32` buffer indexing),
dense zero-offset tensors of one dtype and the channel layouts above. The coarse
grid has 128 to 6,400 sites, with neither dimension above 128. F16 requires native
`shader-f16` support and leaves the cooperative-matrix `coop_gemm_cat` route in
place when tensor cores are enabled (benchmarked faster across all 8 neck tuples
at `B=1` and `B=16` on RTX 4080 SUPER). F32 inputs
under F16 autocast use the existing concatenated convolution so it can cast
the inputs and weights. Other unsupported GPU cases also use nearest
expansion and the existing concatenated projection.
Training keeps its original operations. The [ONNX exporter](VISION.md#project-before-upsampling)
can project the coarse grid separately when you request `--project-neck`.

`cargo bench -p folo-gpu --bench project` sweeps `f32`, non-TC `f16`, and (with
`FOLO_GPU_TENSOR_CORES=1`) `f16tc` at `B = 1` and `B = 16` across all eight neck
tuples above, comparing `try_project_upcat2x` against `upsample_nearest2d(2)` +
`conv2d_act_cat` (verifying accuracy on every shape and precision). After two
warm-up pairs it reports median microseconds from nine alternating pairs of 32
calls, with synchronization after each group. The unit test checks selected
pixels separately with a scalar CPU loop and starts both GPU outputs with NaNs
to catch missing writes.

##### Colab T4 results

We measured both stages at 640×640 on NVIDIA Vulkan, driver 580.82.07,
with tensor cores disabled. The table shows microseconds per call.
All 48 combinations of shape, channel layout and precision in the benchmark
matched the reference bit for bit, including rectangles and partial tiles.

| Model | Grid | F32 before | F32 after | F16 before | F16 after |
|---|---:|---:|---:|---:|---:|
| Nano | 20×20 | 127.01 | 62.93 | 114.43 | 57.51 |
| Nano | 40×40 | 194.29 | 72.89 | 161.25 | 66.00 |
| Small | 20×20 | 257.28 | 159.65 | 227.00 | 146.81 |
| Small | 40×40 | 492.25 | 286.97 | 447.05 | 266.68 |

These two layers account for only part of prediction time. With the
[published models](BENCHMARKS.md#current-detector-downloads), the complete
path from decoded RGB pixels to final detections measured as follows.
Entries are milliseconds per image, taking the median of eight round medians.

| Model | F32 before | F32 after | F16 before | F16 after |
|---|---:|---:|---:|---:|
| Nano | 5.144 | 4.956 | 4.745 | 4.595 |
| Small | 12.695 | 12.438 | 11.986 | 11.780 |

These end-to-end timings predate the rebase onto the RGB edge refinement
changes. They compare two persistent predictors built with `--profile fast`
from development trees `025be766d` and `a48bcedf2`. The final revision has
additional prediction dispatch code and an autocast guard. A change to
initialization file checks in the second build ran before timing. Both
ran with `FOLO_GPU_TENSOR_CORES=0`, a square
640-pixel input, batch one, confidence 0.25, IoU 0.78, SEBF, DFL-Rank and
a 300-box cap. We used Python's `random.Random(2316).sample` to draw 64
images from sorted COCO val2017 JPEG paths and decoded them once. After
32 warm-up calls per process we alternated which process went first in each
round, starting at image `(13 × round) mod 64` and wrapping through all 64.
Each call included resizing and postprocessing, with GPU synchronization
before starting the clock and before stopping it.

In all four configurations, the new path won all eight paired rounds.
Detection counts and fingerprints of classes, scores and coordinates matched
in every round. These timings apply to the tested T4 and settings. With
tensor cores enabled, eligible F16 calls keep the cooperative kernel.

#### What was tried (RTX 4080 SUPER, Vulkan, square SGEMM, GFLOPS)

| Step | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| v1: 128×128×16 tiles, 8×8 per thread, register prefetch, double buffering, `for k` loop | 7 084 | 12 703 | 18 893 | 23 239 |
| + unroll the k loop in the generator | 10 120 | 16 003 | 24 582 | 29 568 |
| + 2-D workgroup tiles, two K tiles per iteration (constant buffer indices), retuned configs (final) | 12 577 | 23 651 | 28 037 | 31 308 |

Notes from the tuning runs:

- **Naga's loop guard was the biggest cost.** wgpu guards every WGSL loop with an iteration counter (infinite-loop
  protection, `force_loop_bounding`), and that stops the driver from unrolling the inner k loop. Turning the guard
  off through `create_shader_module_trusted`, which is `unsafe`, was worth 20–70%. Unrolling the loop in the
  generator gets all of that and more while staying safe, so no shader is created unchecked.
- **Index clamping on workgroup arrays.** With robust buffer access on Vulkan, wgpu leaves storage-buffer accesses
  unchecked, but every dynamic index into a workgroup array is still clamped. Turning those checks off too was
  worth a further 3–20%. Most of that was recovered safely by making the buffer and k indices constants and the
  remaining column index loop-invariant, so the clamps fold away or are hoisted out of the loop.
- **Tile shapes.** 128×256 and 256×128 tiles with 8×16 per thread were best before unrolling (24.3 TFLOPS at 4096).
  After unrolling they fell behind 128×128, presumably because of register pressure. BK = 8 beats 16 for
  128×128; BK = 32 never helped for 64×64.
- **Padding the workgroup-tile rows** by one vec4 removes a 2-way bank conflict in the A scatter. With scalar stores it
  was slightly slower overall and was dropped; the vector tiles that are filled along k have it again.
- **Tiles of scalars were the biggest cost left** in the convolutions, more than global memory. Reading one `vec4`
  took four loads, each with its own index clamp, and every store was scalar. With vector tiles, 3×3 layers at 80 px
  went from 22–26 to about 30 TFLOPS, against 46–52 for the multiply-adds alone.
- **DX12 (FXC)** reaches 9.7 / 15.4 / 20.9 / 25.2 TFLOPS on the same kernels.
- **Not tried yet in GEMM:** subgroup (warp) shuffles inside the non-cooperative tiled GEMM inner loop (subgroup
  reductions are now used in thin-`M` `gemm_thin`, reductions, softmax, BatchNorm, and optimizer kernels, and
  plain-GEMM split-K is now implemented via `kernels::gemm::split` above), and a persistent-kernel / stream-K
  schedule. Cooperative matrices (tensor cores) are the next section; they are native-only (not in stable WebGPU).

### Tensor cores (cooperative matrices)

`kernels/coop/` runs f16 GEMMs and convolutions on NVIDIA tensor cores through wgpu 30's experimental cooperative
matrices (`EXPERIMENTAL_COOPERATIVE_MATRIX`; WGSL `coop_mat16x16<f16, A>`, `coopLoadT`, `coopMultiplyAdd`,
`coopStoreT`; `SPV_KHR_cooperative_matrix` on Vulkan). f16 inputs, f32 accumulation, f16 or f32 output, and the
regular kernels' fused epilogue (`alpha`, row or column bias, any activation).

- **On where they were tested.** The adapter must report a 16×16×16 f16 × f16 → f32 configuration
  (`adapter.cooperative_matrix_properties()`), `shader-f16`, subgroups and 32-wide subgroups. The RTX 4080 SUPER on
  Vulkan does; DX12, Metal and the browser do not in wgpu 30. With NVIDIA's own Vulkan driver from version 580 on,
  that is enough (`coop::tested_on`): FOLO ran on tensor cores with 580.82.07 (Tesla T4), 595.112.07 (RTX 4090) and
  621.01 (RTX 4080 SUPER), not with every version in between. On other drivers, such as Mesa's NVK, a context uses
  them only when asked: `FOLO_GPU_TENSOR_CORES=1`, `GpuOptions::tensor_cores = Some(true)`,
  `folo_gpu::request_tensor_cores()` before the shared context exists, `--tensor-cores` on `folo predict` / `val` /
  `serve`, or `folo train --amp`. A wrong result would only fail the self-test, but a driver bug in an experimental
  feature can end the process. `FOLO_GPU_TENSOR_CORES=0`, `Some(false)` or `context::choose_tensor_cores(false)` keeps
  them off; the functions and the flags win over the variable.
- **What the default changes.** Only f16 work: `--half` inference and mixed-precision training. The fused folo-s forward
  in f16 takes 0.97 ms instead of 2.11 ms at batch 1 and 6.8 ms instead of 18.7 ms at batch 16 (640 px, RTX 4080 SUPER).
  f32 is the default precision, and its kernels run at the same speed on such a device. Creating a context takes about
  30 ms longer (the self-test), or about 4 s once when the driver's shader cache is cold (on a busy machine). So
  `folo predict`, `folo val` and `folo profile` leave tensor cores out (`context::leave_out_tensor_cores()`) unless f16
  or `--tensor-cores` is asked for, or `FOLO_GPU_TENSOR_CORES` is set to a non-blank value (blank or whitespace-only
  counts as unset). `ctx.device()` is `None` on a context with tensor cores
  (below), so a program that shares FOLO's `wgpu::Device` must pass `Some(false)`.
- **Self-test, then routing.** The device is created with the experimental feature, then a probe fragment and a
  ragged GEMM (70×90×75, row bias + SiLU, f16 and f32 output) run against the CPU before `caps().coop_f16` is set.
  Any error here, also a full GPU memory, keeps the whole process on the regular kernels. `ctx.tensor_cores_status()`
  then has the reason, and `folo` prints it when f16 inference starts.
  After that, `gemm::gemm` sends eligible f16 problems to the tensor-core kernel — except thin-`M` (`M ≤ 4`,
  `!trans_a && trans_b`, `K ≥ 64`) projections, which run on `gemm_thin` first — while `conv::conv2d` routes
  non-depthwise f16 convs there (1×1 stride-1 convs as its GEMM, other non-depthwise convs as its implicit-GEMM conv,
  except thin stride-1 3×3 SiLU and 3-channel RGB heads on `conv_halo_*`), and `conv::conv2d_backward_input` /
  `conv2d_backward_weight_as` send f16 gradients to its `CONV_MODE` 2 / 3 kernels (mixed-precision training,
  below). Depthwise convs and f32 keep the regular kernels; so do calls with an explicit `TileConfig`.
- **Gradients (mixed-precision training).** 3×3 stride-2 dilation-1 input gradients run as the fused 2×2 sub-pixel
  conv (`CONV_MODE = 1` with `SUBPIXEL` over `conv2d_subpixel_pack`, tiles as in the occupancy rules below);
  non-depthwise unpadded 1×1 stride-1 dilation-1 input gradients run directly as a `TRANS_A` GEMM without a separate
  weight-transpose dispatch (on tensor cores when enabled and accepted, falling back to the regular `TRANS_A` GEMM if
  cooperative encoding declines); other input gradients use
  `CONV_MODE = 2` (tap-masked for stride-1 and stride-phase windows up to 32 taps). For weight gradients, 1×1
  stride-1 unpadded convs that fit the per-image plan run as the division-free `vec4` per-image split-K `A·Bᵀ` GEMM
  (`CONV_MODE = 0`, `TRANS_B`, falling back to `C128X128` only when 64-row tiles exceed the 65,535 grid limit), and
  other convs run `CONV_MODE = 3` (with `PER_IMG` per-image
  split-K + hoisted column decoding up to 8 columns when `want ≥ N`, and `B_COL` column-major
  tiles). `K` runs along the image planes of both operands, so weight gradients use 64-deep tiles, which read twice as
  many neighbouring pixels before jumping to the next channel: `C16X32` for `M ≤ 16, N ≤ 32` stems, `C16X64` /
  `C32X32` / `C32X64` for other narrow weights and `C64X64` for every wider 1×1 one with at least 64 pixels. Wide k×k
  ones keep the 32-deep `C128X64_S4`. They reduce f32 partial slabs through
  `conv2d_wgrad_reduce`. The loop bounds derive from `workgroup_id` and uniforms, so they stay uniform. The weight
  gradient is written as f32 (straight to the f32 master weight, no f16 rounding or overflow) or f16.
  `src/tests/coop_conv/` checks both against an f64 CPU reference with the bound below, on every conv shape
  folo-n / s use plus odd/ragged sub-pixel shapes, paddings, dilation, rectangular kernels, groups, depthwise and
  split-K cases, with tensor cores and with the regular f16 kernels; long reductions run on small integers whose
  sums are exact so a dropped chunk fails.
- **Fallback.** Anything unexpected leaves the regular kernels in place: an adapter without the configuration, a
  device that refuses the feature (it is created again without it), a failed self-test (the experimental device is
  dropped and the context rebuilt on a plain one), or a tensor-core kernel
  that fails to build (tensor cores turn off for the context and the call runs on the regular kernel).
  `ctx.tensor_cores_status()` says which; `ctx.set_tensor_cores(bool)` switches them at run time (A/B tests and
  benchmarks).
- **The one `unsafe`.** `ExperimentalFeatures::enabled()` is called in exactly one place,
  `coop::experimental_opt_in`, whose doc comment states the safety conditions: the driver and capability checks
  above; cooperative loads and stores (in `kernels/coop/` and `kernels/flash_attn/{fwd_coop,bwd_coop}.rs`) touch only
  workgroup arrays of compile-time size, at offsets the generator proves in bounds (asserted for every fragment; the
  subgroup index is clamped to 0..8, or 0..4 / 0..2 / 0 for narrower configs), never a storage buffer, so
  wgpu's missing bounds checks on cooperative accesses cannot reach outside a binding (global memory goes through
  ordinary, bounds-checked loads and stores); every cooperative op runs in workgroup-uniform control flow (naga
  checks this and rejects the shader otherwise); the self-test passes first; and no other code gets the
  experimental device safely: `ctx.device()` is `None` on such a context (the raw device is behind the `unsafe`
  `device_unchecked`, whose contract is the two conditions before), and `ctx.destroy_device()` covers what tests
  used the raw device for.
- **Kernel.** 64, 128 or 256 invocations (2, 4 or 8 subgroups per workgroup), each
  owning `FM × FN` 16×16 f32 accumulators of a `BM × BN` tile (`subgroup_id` picks the subgroup's fragments, so
  they are uniform per subgroup). `K` is walked 32 at a time (or 16 with `BK = 16` when `K <= 16`, e.g. the 12-channel
  SPD stem) with the f32 generator's scheme: the next `A` / `B` tiles are loaded into registers (vec4 when aligned;
  3×3 forward conv `B` gathered division-free via `(k * 7282) >> 16`, incremental tap stepping, and `(r * 11) >> 5`
  when `K + BK <= 32768`) while the current ones, staged in workgroup memory (`DOUBLE_BUF`,
  below) with 8 halves of padding per row, feed
  `coopLoadT` (row-major plain operands) or `coopLoad` (column-major `A_COL` / `B_COL` tiles for `TRANS_A`, `TRANS_B`,
  and `CONV_MODE = 3` weight gradients whenever they fit workgroup storage, eliminating scalar shared-memory scatters)
  + `coopMultiplyAdd`. For `T` steps along `K`, a double-buffered loop runs `T` workgroup barriers (one before the
  first multiply, then one per step while the next tiles load) and a single-buffered one `2T − 1` (one after each
  load and one after each multiply but the last). A side whose vec4 loads
  are contiguous in its tile is staged as `array<vec4<f16>>`, one store per load instead of four; the others
  stay `array<f16>`. (Do not stage as `u32` or f32 vectors: driver 621.01 then reads elements 0, 1, 4, 5, 8, 9, … of
  each row.) Per-axis `CHECK_M` / `CHECK_N` /
  `CHECK_K` flags omit bounds checks on aligned dimensions. The K loop starts each half with a `break` check instead
  of wrapping it in an `if`, because naga treats values derived from the loop counter as non-uniform. Epilogue:
  cooperative matrices have no per-element access, so each subgroup stores one fragment at a time into its own
  1 KiB f32 scratch slice (synchronised per subgroup with `subgroupBarrier()` instead of workgroup-wide barriers in
  both GEMM and sub-pixel epilogues, since each subgroup owns a disjoint slice), and its 32 lanes apply `alpha`, bias
  and activation to 8 elements each and store them with bounds checks. Configs: 128×128 (4×2 fragments per subgroup,
  256 threads), 64×128 (2×2, 256 threads), `C64X128_S4` and `C128X64_S4` (2×4 and 4×2, 128 threads / 4 subgroups,
  single-buffered, under 24 KiB), 64×64 (2×2, 128 threads / 4 subgroups, 23–24 KiB workgroup memory),
  32×128 (2×2, 128 threads / 4 subgroups), 32×64 (1×2, 128 threads), 32×32 (1×1, 128 threads, 14 KiB), 16×256
  (1×2, 256 threads) for wide `M ≤ 16` spatial planes, 16×64 (1×1, 128 threads) and 16×32 (1×1, 64 threads / 2
  subgroups, 10 KiB) for shallow and stem weight gradients; `coop::pick_config` picks by `M`, `N`, and occupancy for
  plain GEMMs (keeping narrow `N ≤ 32` / `N ≤ 64` and low-occupancy `M ≤ 16` on `C16X32` / `C16X64` and `M ≤ 32` on
  `C32X32` / `C32X64` even at high batch, using `C16X32` / `C32X32` whenever `64×64` tiling would yield fewer than 80
  workgroups, plus shared plain-GEMM Split-K via `kernels::gemm::split` for long-`K` low-occupancy shapes),
  `pick_config_conv` / `pick_config_stride2_dx` pick for conv input gradients (see the occupancy rules
  below), and weight gradients have `pick_config_weight_grad` / `pick_config_pointwise_wgrad`. By default, forward
  convs (implicit GEMM, the 1×1 GEMM and the concatenation GEMM, routed or through `coop::conv2d` without a config)
  and input gradients pick through `coop::pick_config_conv_batched` (batch-1 `C32X32` at `n <= 400, 17 <= m <= 512`
  and `C32X64` at `401 <= n <= 1600, 33 <= m <= 256`, keeping long-`K > 1152` 3×3 split-K layers on
  `pick_config_conv`), giving flat tiles (`32×128` or `16×256`, with `BK = 16` when `K <= 16`) for `M ≤ 32`, and
  otherwise 64×64 or a 128-thread 128-long tile as below. An experimental opt-in
  (`FOLO_GPU_EXPERIMENTAL_SHORT_CONV_TILES=1`, or `ctx.set_experimental_short_conv_tiles(true)`, off by default and
  not yet benchmarked end to end) lets batch-1, ungrouped, no-grad inference `1×1` and stride-1 `3×3` (`pad = 1`)
  forward convs (excluding gradient paths including `conv2d_up2x_backward_input`, standalone `gemm_cat`, sparse
  `conv2d_sites`, `conv2d_up2x`, and explicit `ConvPlan` overrides) try `coop::pick_config_forward_experimental` when
  `1 ≤ M ≤ 32`,
  `N > 400`, and the wide tile yields fewer than 64 workgroups. That delegates to `pick_config(M, N, 1)`, which
  selects 32- or 64-column tiles only while they stay within 128 workgroups (so wider shapes such as `M ≤ 16, N > 8192`,
  and any multi-image or grouped call such as `16×6400` at batch 2, stay on the wide tile), and for `3×3` convs keeps
  the shorter tile only when it fits workgroup storage and preserves the exact default split-K count and chunk
  boundaries. Thin stride-1 3×3 F16 SiLU inference layers
  (`C_out <= 8` or `C_in <= 8, C_out <= 16`, such as `16→8` and `8→16`) bypass tensor cores and run on
  `conv_halo_silu`; stride-2 RGB stems stay on `coop_gemm`. On folo-n / folo-s's convs at batch 16, 128×128 was never
  the fastest and 64×64 took 14–63% less time than it at 40 and 20 px and on the stride-2 convs; the switch raised
  folo-s's batch-16 f16 tensor-core forward throughput by 25% (pipelined; batch-1 GPU time unchanged;
  docs/notes/hill/r2-gpu-gemm.md, PR 3). 45–48 KiB of workgroup memory at 128×128.
- **Occupancy.** With enough workgroups, single-buffered 128-thread groups under 24 KiB beat double-buffered
  256-thread ones of up to 48 KiB by 1.4–1.7× on ViT forward and input-gradient GEMMs. The likely reason is that
  several small groups share a shader core, so one multiplies while another stages its tiles. The thresholds
  below were measured on an RTX 4080 SUPER (80 cores). Tiles, where 128 columns (or rows) must pad at most 10%
  more than 64 (`fits_128`):
  - Plain GEMMs, 1×1 convs and stride-2 sub-pixel input gradients take `C64X128_S4` from 512 of its groups
    (`CROWDED`); 1×1 weight gradients that fold the batch into `K` take `C128X64_S4` under the same rule on their rows.
  - Windowed forward convs and weight gradients gather `B` one tap at a time, so a tall `C128X64_S4` tile shares
    each gather between more rows. Input gradients read the weight that way and take the wide `C64X128_S4`, which
    may pad up to 15% at stride 1. Forward convs and stride-1 input gradients switch from 240 groups of the
    larger tile (`BUSY`), windowed weight gradients at any count.
  - Below those counts (batch 1, small planes) and where 128 would pad more, tiles stay 64×64 or smaller.
  - A small output with `K ≥ 1536` keeps 64×64 tiles with split-K instead of 32×32 (`pick_gemm`), which more than
    halves a ViT-S `proj` weight gradient. Below that depth the reduction costs more than the tiles save.

  Buffering: every tile uses one buffer when `K ≤ BK`, and 128-thread tiles above 64×64 or 64 deep always do. For
  64×64×32:
  - GEMMs, 1×1 convs and weight gradients use two buffers below 512 groups and one from there (`double_buffered`).
  - Windowed forward convs and input gradients use one buffer at any group count, except unsplit launches of
    481–640 groups (401–640 for input gradients), which use two (`conv_double_buffered`). One buffer was up to 20%
    slower in that range and up to 38% faster outside it.
- **Accuracy.** Products of f16 values are exact in f32, so the only difference from the regular f16 kernels is
  the f32 summation order. `src/tests/coop.rs` checks the kernels against the f64 CPU on the same f16 inputs with a
  per-element bound of `K · 2^-23 · Σ|a·b|` (one ulp per addition, which also covers tensor cores that truncate
  while aligning addends) plus the activation's few ulps and, for f16 output, one rounding (`2^-11 · |y|`), with 2x
  slack: every config and transpose on ragged and aligned shapes, odd shapes from 1×1×1 up, a `K = 4608`
  reduction, every bias kind with SiLU / ReLU / sigmoid / identity and `alpha`, two-level batches with strides,
  offsets and padded leading dimensions, attention-shaped batched products, and every conv variant folo-n / s use
  (3×3 s1 / s2, the 3-channel stem, 1×1, ragged channel counts, groups, dilation, rectangular kernels) in f16 and
  f32 output, through the routing and explicitly. `crates/folo-vision/tests/gpu/main.rs` checks the whole
  detector (decoded scores within 1.1e-5 of f32 on a random folo-n) and the end-to-end predictor; trained-model
  mAP is within 0.002 of f32 (docs/BENCHMARKS.md).

#### How much FP16 saves

Milliseconds per call in FP32 and FP16, from decoded pictures in memory to boxes, with tensor cores on. A call is one
picture or one batch.

| GPU | Pictures | Nano | Small |
|---|---|---:|---:|
| Tesla T4 | 1 | 5.01 → 3.76 (1.3×) | 12.48 → 6.07 (2.1×) |
| Tesla T4 | batch of 8 | 34.38 → 14.74 (2.3×) | 83.10 → 31.58 (2.6×) |
| RTX 4080 SUPER | 1, 640×640 | 1.60 → 1.33 (1.2×) | 2.65 → 1.82 (1.5×) |
| RTX 4080 SUPER | 1 COCO photo, `rect` | 1.38 → 1.24 (1.1×) | 2.29 → 1.63 (1.4×) |
| RTX 4080 SUPER | batch of 16, 640×640 | 12.49 → 6.59 (1.9×) | 20.94 → 11.66 (1.8×) |
| RTX 4080 SUPER | batch of 16 COCO photos | 9.30 → 5.81 (1.6×) | 21.53 → 10.70 (2.0×) |

No row is from the models that FOLO downloads today. The T4 rows are from
[December 2026](notes/colab-detection.md#what-a-prediction-costs), with the earlier `models` release. The RTX 4080 SUPER
rows are from [November 13, 2026](BENCHMARKS.md#gpu-prediction-2026-11-13), with the networks of that time. Nano was larger
then than it is today.

- **Photos read from disk can gain less,** because reading and decoding them takes the same time in both precisions. We
  haven't timed that.
- **Without tensor cores the gain is small.** On the same RTX 4080 SUPER with its tensor cores unused, batches of 16 ran 9 to
  14% faster from pictures to boxes, for both models. Single pictures ran between 2% slower and 7% faster. These are
  medians from two benchmark runs, on [November 9](BENCHMARKS.md#gpu-inference) and
  [November 12](BENCHMARKS.md#gpu-inference-2026-11-12).
- **Not timed yet:** FP16 on AMD, Intel and Apple GPUs.

## Benchmarks

`cargo bench -p folo-gpu --bench gemm | tensor_core | conv | elementwise`. Times are wall-clock, best of three runs.
Submissions go out in groups of 8 so the GPU runs while the CPU encodes. RTX 4080 SUPER, Vulkan, driver 621.01,
release build:

| GEMM | GFLOPS |
|---|---|
| SGEMM 512³ | 12 577 |
| SGEMM 1024³ | 23 651 |
| SGEMM 2048³ | 28 037 |
| SGEMM 4096³ | 31 308 |
| 2048³ Aᵀ·B / A·Bᵀ / Aᵀ·Bᵀ | 28 098 / 27 150 / 27 017 |
| 1000³ (not a multiple of 4) | 18 095 |
| batched 64 × 256³ | 24 817 |
| HGEMM (f16 storage, f32 accumulation) 1024 / 2048 / 4096 | 20 603 / 26 582 / 31 997 |
| tensor-core HGEMM, under 60–70% load from another job (regular HGEMM in the same run: 17 269 / 15 239 / 18 072) 1024 / 2048 / 4096 | **22 565 / 30 298 / 37 091** |
| tensor-core 2048 Aᵀ·B / A·Bᵀ / Aᵀ·Bᵀ (column-major `coopLoad` tiles; before: 33 530 / 46 922 / 31 101) | **49 154 / 47 613 / 58 965** |

| Thin-`M` (`gemm_thin`) & Plain Split-K (`gemm_split_finish`), RTX 4080 SUPER Vulkan (`--bench gemm`) | Baseline (us) | Auto (us) | Speedup |
|---|---:|---:|---:|
| `f32` thin-`M` AdaLN `1×1536×256` / `1×2304×384` / `4×1536×256` (`Bᵀ`) | 21.30 / 23.90 / 17.30 | **4.92 / 4.66 / 5.30** | **4.33× / 5.13× / 3.27×** |
| `f32` Split-K DiT `w_down` `256×256×680` / `256×384×1024` (`Bᵀ`) | 43.55 / 62.22 | **16.41 / 27.38** | **2.65× / 2.27×** |
| `f16` (no TC) thin-`M` AdaLN `1×1536×256` / `1×2304×384` / `4×1536×256` (`Bᵀ`) | 17.13 / 23.61 / 16.55 | **4.95 / 4.36 / 4.46** | **3.46× / 5.42× / 3.71×** |
| `f16` (no TC) Split-K DiT `w_down` `256×256×680` / `256×384×1024` (`Bᵀ`) | 41.32 / 58.78 | **16.38 / 26.99** | **2.52× / 2.18×** |
| `f16` (TC) thin-`M` AdaLN `1×1536×256` / `1×2304×384` / `4×1536×256` (`Bᵀ`) | 9.77 / 13.16 / 9.59 | **5.70 / 7.09 / 4.49** | **1.71× / 1.86× / 2.14×** |
| `f16` (TC) Split-K DiT `w_down` `256×256×680` / `256×384×1024` (`Bᵀ`) | 17.30 / 16.82 | **8.38 / 11.26** | **2.06× / 1.49×** |

Tensor-core throughput at the shapes of a 640 px ViT + folo2-l AMP training step (`--bench tensor_core`), in TFLOP/s
before → after single-buffered 128-thread tiles and `vec4<f16>` staging. The peak is about 104 TFLOP/s at 2.55 GHz.
Best of 6–9 alternated runs per build, on a GPU shared with other jobs (runs started only when it was idle):

| Shape (F16 in, B = 24, 640 px) | Forward | Input gradient | Weight gradient |
|---|---|---|---|
| ViT-S qkv 38496×384→1152 | 51.0 → **82.3** (1.61×) | 51.3 → **78.0** (1.52×) | 51.4 → **55.8** (1.08×) |
| ViT-S proj 38496×384→384 | 53.9 → **81.9** (1.52×) | 53.8 → **79.4** (1.48×) | 26.6 → **68.8** (2.59×) |
| ViT-S fc1 38496×384→1536 | 53.5 → **85.2** (1.59×) | 52.2 → **78.4** (1.50×) | 65.2 → **73.6** (1.13×) |
| ViT-S fc2 38496×1536→384 | 52.8 → **84.6** (1.60×) | 54.0 → **83.1** (1.54×) | 65.6 → **71.9** (1.10×) |
| ViT-B qkv 38496×768→2304 | 58.5 → **88.6** (1.51×) | 57.3 → **81.8** (1.43×) | 56.8 → **76.1** (1.34×) |
| ViT-B proj 38496×768→768 | 55.0 → **85.0** (1.55×) | 55.3 → **81.9** (1.48×) | 66.6 → **73.8** (1.11×) |
| ViT-B fc1 38496×768→3072 | 58.7 → **90.2** (1.54×) | 57.2 → **83.9** (1.47×) | 53.4 → **68.6** (1.28×) |
| ViT-B fc2 38496×3072→768 | 57.8 → **88.5** (1.53×) | 58.0 → **84.7** (1.46×) | 52.7 → **68.8** (1.31×) |
| 1×1 s1 896→256@80 | 68.1 → **78.8** (1.16×) | 65.8 → **83.3** (1.27×) | 41.8 → **48.9** (1.17×) |
| 1×1 s1 480→384@80 | 69.0 → **86.5** (1.25×) | 64.0 → **75.6** (1.18×) | 47.2 → **51.9** (1.10×) |
| 1×1 s1 576→384@40 | 67.2 → **72.8** (1.08×) | 75.5 → **77.5** (1.03×) | 47.0 → **57.7** (1.23×) |
| 1×1 s1 768→384@20 | 55.9 → **67.8** (1.21×) | 64.2 → **74.3** (1.16×) | 49.9 → **61.5** (1.23×) |
| 1×1 s1 48→128@160 | 20.5 → **19.9** (0.97×) | 21.0 → **20.6** (0.98×) | 10.6 → **10.4** (0.98×) |
| 3×3 s1 128→128@80 | 61.2 → **78.7** (1.29×) | 55.0 → **57.9** (1.05×) | 60.4 → **73.5** (1.22×) |
| 3×3 s1 192→192@40 | 56.7 → **72.1** (1.27×) | 49.3 → **55.2** (1.12×) | 52.5 → **63.3** (1.21×) |
| 3×3 s1 192→192@20 | 40.4 → **46.4** (1.15×) | 36.4 → **39.9** (1.10×) | 46.0 → **57.4** (1.25×) |
| 3×3 s1 256→64@80 | 52.5 → **67.4** (1.28×) | 53.7 → **57.3** (1.07×) | 58.2 → **64.7** (1.11×) |
| 3×3 s2 48→48@320 | 32.5 → **42.5** (1.31×) | 28.3 → **34.9** (1.23×) | 25.2 → **30.7** (1.22×) |
| 3×3 s2 48→96@160 | 35.9 → **51.2** (1.43×) | 33.1 → **39.8** (1.20×) | 27.7 → **37.3** (1.35×) |
| 3×3 s2 256→256@80 | 52.9 → **77.4** (1.46×) | 35.6 → **42.7** (1.20×) | 52.5 → **68.7** (1.31×) |
| 3×3 s2 384→384@40 | 45.4 → **61.7** (1.36×) | 29.1 → **40.1** (1.38×) | 52.6 → **68.2** (1.30×) |

One-off measurement, with no benchmark in the repo: in a whole folo2-l + `dinov2_s_reg4` step (forward and backward
at 640 px, F16 AMP, a mean loss instead of the real one, no optimizer), GPU time went from 86.9 to 71.5 ms at batch 8
(1.22×, best of 3 runs) and from 177.8 to 161.7 ms at batch 16 (1.10×, best of 2). At batch 8 the GEMMs took 30.5 →
21.2 ms and the convs 15.4 → 12.0 ms of it.

| conv2d, N = 8, 80×80, 64 → 128 | ms | GFLOPS |
|---|---|---|
| 3×3 s1 p1 | 0.291 | 25 919 |
| 3×3 s2 p1 | 0.111 | 16 965 |
| 1×1 s1 | 0.041 | 20 579 |
| depthwise 3×3 s1, 128 ch | 0.069 | 1 707 (memory-bound) |
| f16: 3×3 s1 / 3×3 s2 / 1×1 / depthwise | 0.270 / 0.110 / 0.039 / 0.113 | 27 935 / 17 107 / 21 272 / 1 048 |
| depthwise with 4 outputs per invocation (hill/gpu-infer; old kernel in the same alternated runs): f32 / f16 | 0.063–0.068 / **0.044–0.051** (0.070–0.080 / 0.127–0.130) | 1 865 / 2 700 at best |
| tensor cores, under ~65% load (regular f16 in the same run: 0.584 / 0.177 / 0.101 ms): 3×3 s1 / 3×3 s2 / 1×1 | **0.288 / 0.118 / 0.044** | 26 191 / 15 937 / 19 239 |
| tensor cores, folo-n's stem at batch 16 (same run, regular f16 0.831 / 0.780 / 0.309 ms): 3→16 at 640, 16→32 at 320, 32→64 at 160, all 3×3 s2 | **0.245 / 0.250 / 0.097** | 5 783 / 15 104 / 39 097 |

| Training step (`b16`, `640×640`, SGD, RTX 4080 SUPER) | step ms | GPU backward ms | delta |
|---|---|---|---|
| `folo-n` AMP (tensor cores; before: 23.91 ms / 669 img/s, 14.75 ms GPU bwd) | **20.27** (**789 img/s**) | **13.58** (`conv_bwd_w` −14.4%, `conv_bwd_in` −10.0%) | **−15.2%** wall / **−7.9%** GPU bwd |
| `folo-s` AMP (tensor cores; before: 48.98 ms / 327 img/s, 32.10 ms GPU bwd) | **46.16** (**347 img/s**) | **29.34** (`conv_bwd_w` −8.7%, `conv_bwd_in` −15.6%, `wgrad_reduce` −27.1%) | **−5.8%** wall / **−8.6%** GPU bwd |
| `folo-n` f32 | **41.29** (was 43.37) | **30.36** (was 32.44) | **−4.8%** wall / −6.4% GPU bwd |
| `folo-s` f32 | **97.04** (was 100.92) | **71.05** (was 74.34) | **−3.8%** wall / −4.4% GPU bwd |

| Memory-bound, 64 Mi f32 | GB/s |
|---|---|
| buffer copy (reference) | 598 |
| unary relu / silu / exp | 577–579 |
| binary add (same shape) / mul by a `[1,C,1,1]` broadcast | 596 / 577 |
| bias + SiLU | 578 |
| sum over last dim / middle dim | 483 / 590 |
| softmax rows of 1024 | 446 |
| permute NCHW → NHWC / generic | 593 / 550 |
| concat, upsample 2× | 590, 576 |

### BatchNorm bands and depthwise row blocks

**BatchNorm** reads its operands twice: once for the per-channel sums and once to write the output. At
`[24, 64, 160, 160]` f16 the backward's `X`, `G` and `dX` take 225 MiB, far more than the 64 MB L2 of an RTX 4080 SUPER,
so the second read goes to VRAM again. `kernels/norm/banded.rs` walks the channels in bands of about 40 MiB (a single
channel larger than that is a band of its own). One dispatch writes band `k`'s output while it sums band `k + 1`, so
`B` bands take `B + 1` dispatches, plus a small one for the per-channel results. Dispatch count is not what limits these
layers: the same work in more dispatches is faster.

The forward switches later (96 MiB) than the backward (80 MiB) because the conv that just ran left `X` in the cache.
Both limits come from per-shape GPU timestamps of whole training steps on that one card; WebGPU does not report a cache
size. The forward tries the single-dispatch tiers first and bands only what they leave: more than 25,600 `vec4` units
per channel, or more than 6,400 with fewer than 64 channels. The backward bands everything above its limit that the
register-cached tier does not take. At 100 MiB of `X + Y`, just above the forward's limit, results are mixed:
`[8, 128, 160, 160]` went from 0.144 to 0.159 ms and `[16, 64, 160, 160]` from 0.524 to 0.488 ms.

The sums keep the same `f32` accuracy as the streaming tier: Welford/Chan statistics of `x` minus the channel's first
value. Every part of a channel uses that one anchor, so parts with different means still merge correctly far from zero.
With subgroups, writing a band takes 2 barriers (merge the parts, publish the result) and the other roles take 1.

**Depthwise row blocks** (`kernels/conv/dw_rows.rs`): one invocation computes 4 columns × 1, 2 or 4 rows of output and
reads each source row it touches once, instead of once per tap row. Widths that are multiples of 4 use `vec4` loads.
There is no workgroup memory in the forward and input gradient, and taps in the padding are skipped, not multiplied by
zero. Stores of pixels (other widths) use blocks of 1 row (`kh ≤ 5`) or 2, because taller ones were slower. Weight
gradients with any other stride or dilation read one pixel at a time. That costs windows with a vertical stride of 2 and
a horizontal stride of 1 the `vec4` loads they had before; no model here has such a layer.

`cargo bench -p folo-gpu --bench bn_dw_pool_train`, batch 24, 640 px, f16, RTX 4080 SUPER (Vulkan), ms before → after.
The two builds ran alternately; each value is the best of three or four rounds on a shared GPU, so differences under 5%
are noise:

| BatchNorm + SiLU | forward | backward |
|---|---|---|
| `[24, 32, 320, 320]` | 0.749 → **0.575** (1.30×) | 1.223 → **0.784** (1.56×) |
| `[24, 64, 320, 320]` | 1.482 → **1.160** (1.28×) | 2.420 → **1.583** (1.53×) |
| `[24, 32, 160, 160]` | same kernel | 0.299 → **0.202** (1.48×) |
| `[24, 64, 160, 160]` | 0.381 → **0.282** (1.35×) | 0.600 → **0.392** (1.53×) |
| `[24, 128, 80, 80]` | same kernel | 0.302 → **0.192** (1.57×) |
| `[24, 256, 80, 80]` | 0.375 → **0.276** (1.36×) | 0.612 → **0.386** (1.58×) |

| Depthwise, stride 1 | forward | `dX` | `dW` |
|---|---|---|---|
| 3×3 `[24, 64, 160, 160]` | 0.346 → **0.272** | 0.364 → **0.268** | 0.276 → **0.249** |
| 3×3 `[24, 128, 80, 80]` | 0.198 → **0.132** | 0.209 → **0.131** | 0.139 → **0.126** |
| 5×5 `[24, 128, 80, 80]` | 0.247 → **0.131** | 0.264 → **0.132** | 0.185 → **0.148** |
| 7×7 `[24, 128, 80, 80]` | 0.331 → **0.146** | 0.367 → **0.150** | 0.323 → **0.185** |
| 5×5 `[24, 256, 40, 40]` | 0.128 → **0.033** | 0.098 → **0.035** | 0.094 → **0.044** |
| 7×7 `[24, 512, 20, 20]` | 0.166 → **0.033** | 0.082 → **0.033** | 0.092 → **0.069** |

GPU time of all BatchNorm layers in one real training step (f16 AMP, 640 px, tensor cores, best of 3 to 6 runs per side):

| Model | BatchNorm forward, ms | BatchNorm backward, ms |
|---|---|---|
| `folo2-n`, batch 24 | 1.59 → 1.52 | 3.10 → **2.61** |
| `folo2-s`, batch 16 | 2.08 → 1.96 | 4.09 → **3.37** |
| `folo2-m`, batch 12 | 2.59 → 2.30 | 5.23 → **4.28** |
| `folo2-l` + DINOv2-S, batch 8 | 1.13 → 1.08 | 2.14 → **1.81** |

BatchNorm is a small part of those steps: the whole forward and backward gains about 3% on the CNNs and nothing
measurable with the DINOv2-S backbone, which also uses the depthwise kernels for only 0.05 ms.

## Adding a kernel

1. **Write the WGSL** in `src/shaders/<name>.wgsl`. Read parameters with `pu(i)` / `pf(i)` (words of the uniform
   block at `@binding(0)`) and bind storage buffers at `@binding(1..)`. Use `T` for the element type if the
   kernel should also have an f16 variant. Read specialisation constants as plain identifiers; they are declared
   for you. For a launch over many elements use `@workgroup_size(256)` and `linear_id(wid, nwg, lid, 256u)`.
2. **Declare it** in the matching `src/kernels/*.rs` as a `static KernelDef { name, storage, source }`.
   `storage` lists `Access::Read` / `Access::ReadWrite` per binding. `source` is `Source::Static(include_str!(..))`,
   or `Source::Generated(fn)` when the code depends on the spec, like GEMM. List it in that module's `DEFS` (a new
   module also goes into `all_defs` in `src/kernels/mod.rs`): kernel lists can only precompile registered kernels,
   and the tests that assert `kernels_without_registry()` is empty (`src/tests/precompile.rs`, the folo-nn and
   folo-vision GPU training tests) fail on a kernel they use that is missing. A generated source that grows with a
   spec constant also gets a bound in `precompilable` (`src/kernels/bounds.rs`).
3. **Add the Rust entry point.** Validate sizes with `check_buf`, check dtype support with `check_dtype`, return
   early on empty problems, then:
   ```rust
   let k = ctx.kernel(&MY_KERNEL, Spec::new().u32("OP", code).f16(dtype == DType::F16))?;
   let p = Params::new().uz(n)?.f(alpha);
   ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(n as u64, 256)?)
   ```
4. **Expose it on `GpuTensor`** if it is a tensor-level op: validate shapes, allocate the output with
   `GpuTensor::empty`, and call the entry point. For a folo-core op to run on the kernel, the `GpuBackend` method in
   `src/backend/ops.rs` must call it, tested with `check` (`src/tests/backend/fixtures.rs`) against the CPU backend;
   see "Run a folo-core op on the GPU" in the [folo-gpu README](../crates/folo-gpu/README.md).
5. **Test it** in `src/tests/<area>.rs` against a straightforward CPU loop. Use seeded random data
   (`tests::Rng`), include sizes that are not multiples of the tile or vector width, and state the tolerance. Start
   each test with `let ctx = gpu!();` so it skips when there is no adapter. Avoid WGSL loops in hot paths when the
   trip count is a constant: unroll them in the generator (see the loop-guard note above).
6. **If it is on a hot path**, add a case to a bench and put the numbers in the PR.

## Testing

`cargo test -p folo-gpu` runs every kernel against a CPU reference on seeded random data. That includes odd
sizes, ragged tiles, unaligned offsets, every transpose and batch layout, f16 variants and error paths. It takes
about 5 s on the RTX 4080 SUPER, most of it compiling pipelines.

- With no adapter (CI), each test prints `note: skipping GPU test, no adapter` and passes.
- Software adapters (WARP on Windows CI images, llvmpipe) are skipped too, because compiling shaders there is
  slow. Set `FOLO_GPU_TEST_SOFTWARE=1` to run on them: the suite passes on WARP in about 30 s.
- To cross-check another backend locally, run with `FOLO_GPU_BACKEND=dx12` or `FOLO_GPU_ADAPTER=<name>`. On DX12
  the STAL tests fail (see [known limitations](#known-limitations--follow-ups)), and because the tests of one process
  share a device, their errors can surface in other tests: run those one process per test.
- wgpu's own switches work too. Builds with debug assertions, such as tests, name every Vulkan object and load the
  validation layer when it is installed. `WGPU_DEBUG=0` turns the names off and `WGPU_VALIDATION=0` the layer. A crash
  of a debug build in the naming call (`set_debug_utils_object_name`) was reported on Linux; try the first one there.
- `src/wgsl_strict.rs` holds every shader that a library test renders or compiles to the
  [browser's WGSL rules](#in-the-browser). The portable shader sweeps and the specs of `kernels/bounds/tests.rs` need
  no adapter, so CI runs them.
- `tests/tint.mjs` asks Chrome itself, which also finds mistakes that check does not know. Run it after changing a
  kernel that a browser uses. The Chrome part takes under a minute:
  ```sh
  mkdir wgsl && FOLO_GPU_TEST_WGSL_DIR=$PWD/wgsl cargo test -p folo-gpu --lib
  node crates/folo-gpu/tests/tint.mjs wgsl
  ```

In `cargo test -p folo-gpu --test gpu`, each private fixture registers a fresh context. Both the core backend
registry and the GPU context registry keep the latest entry for each device ordinal. The test harness leases
one ordinal per live private fixture, including nested precision variants. A later fixture can replace that
entry once the guard drops, so the number of private entries tracks peak overlap across tests.
Keep the guard bound (use `_ctx` if unused) until the last operation on that device or its tensors.

## folo-core backend

`folo_gpu::init()` registers `GpuBackend` over `GpuContext::shared()` as `Device::Gpu(0)`; custom setups build
`GpuBackend::new(ctx, device)` and call `folo_core::backend::register_backend` themselves.
The thread-local cache for `folo_gpu::context_for` holds weak references. Replacing a registration invalidates
cached lookups without leaving a worker's stale snapshot responsible for destroying the old GPU queue at thread exit.
The separate `folo_core::backend::backend` cache can retain strong references for GPU ordinals 0 through 7.
The integration harness starts private ordinals at 10 to stay outside that range. If you replace a registration,
finish using the old device and its tensors first and serialize writers to the same ordinal. `folo_gpu::register`
updates the core backend and GPU context registries in separate steps.

```rust
let dev = folo_gpu::init()?;                          // Device::Gpu(0)
let x = Tensor::randn([16, 3, 640, 640], 0.0, 1.0, &mut rng).to_device(dev)?;
let w = w_cpu.to_device(dev)?.detach().requires_grad_();
let loss = x.conv2d(&w, None, 1, 1, 1, 1)?.silu()?.square()?.mean_all()?;
let grads = loss.backward()?;                         // every gradient op runs on the GPU too
println!("{}", loss.item::<f32>()?);                  // the only wait for the GPU
```

- **Storage.** `Storage::Device(DeviceStorage)` holds a `GpuStorage` (one pooled `GpuBuffer`) for every folo-core
  dtype: `f32` / `u32` one word per element, `f16` two and `u8` four per word (little-endian), `i64` two words.
  Elements start at byte 0; views add offsets and strides.
- **Views.** Elementwise ops (`unary`, `unary_backward`, `binary`, `where_cond`), `copy_strided`, `copy_into`,
  casts and `matmul` read strided and broadcast layouts in place: the shape is coalesced across all operands and a
  kernel walks up to 8 dims (a linear, vec4 path when everything is contiguous). `matmul` maps each operand to the
  GEMM's leading dimension / transpose / two-level batch strides (transposed views cost nothing; a shared right
  operand folds the batch into `M`) and copies an operand only when no such mapping exists. Non-depthwise convs
  read any input whose images are contiguous (a channel slice, `narrow` along dim 1) in place through the GEMM's
  `B` offset and batch stride. Every other kernel takes dense data, so a strided input is copied once first.
- **Concatenations read in place.** Both 1×1 `forward_cat` layers (C3k2, C3k, SPPF, C2PSA, neck Concat + C3k2) and
  general ungrouped k×k convs over channel concatenations (such as 3×3 `SpatialMemoryCell` gates and candidate convs)
  run via `conv2d_act_cat` (`backend/conv_fused.rs`) as one GEMM or implicit-GEMM conv whose `B` reads each part's rows
  from its own buffer (`kernels::gemm_cat`, `CAT` in the GEMM and tensor-core generators, including split-K): part 0
  binds where `B` does, parts 1–3 at `@binding(5..7)`, and uniform words 40–51 hold each part's channel end, offset,
  and image stride; the generated `cat_b(k, i, b1)` picks the part by channel. Up to four parts (`MAX_CAT_PARTS`), each
  a dense tensor or a channel slice with contiguous images; parts without channels are left out (one part left runs the
  plain conv on it). Anything else (grouped convs, more parts, strided images, a device with fewer than 7 storage
  buffers per stage) returns `NotSupported`, and folo-core concatenates first. The output must not share a buffer with
  a part, the weight or the bias (the backend always allocates a fresh one). Both inference and differentiable GPU
  training use this fused forward path without materialising a concatenated input buffer.
- **Op mapping.** Reductions: sum / max / min through the reduce kernels (`reduce` / `reduce_as` via `reduce_split_as`,
  split into two passes when long rows meet few outputs; without `shader-f16`, `reduce_as` casts `f16` operands/outputs
  around `f32` reduction), arg-reductions to `i64`. Softmax over any dim. `matmul` and `matmul_as` (`alpha * (a @ b)`
  via thin-`M` `gemm_thin`, compact low-occupancy tiles, plain-GEMM Split-K `gemm_split_finish`, Tensor Cores, or
  `OUT_F32` GEMM for `f16 × f16 → f32`, falling back to `f32` cast without `shader-f16`). conv2d
  forward is the existing kernel; its gradients are the `CONV_MODE` 2 / 3 GEMMs or the depthwise kernels. Pooling,
  upsampling, index ops and top-k use the kernels in the table above.
- **Fused ops** (folo-core's optional `Backend` hooks, each with a composite fallback on other backends):
  `conv2d_act` is the conv kernel with bias and activation in its epilogue (`Tensor::conv2d_act`, used by folo-nn's
  `ConvBnAct` in eval / fused mode, so a fused folo-n forward is one dispatch per conv), and reads a channel
  slice (`narrow` along dim 1, any view whose images are contiguous) in place through the GEMM's `B` offset and
  batch stride instead of gathering it first (depthwise convs still take dense inputs); `conv2d_act_cat` (see
  Concatenations read in place, above) runs 1×1 and general k×k ungrouped convs over a concatenation without writing it
  (both inference and GPU training); `conv2d_add` (`kernels::conv::conv2d_input_add`, `gemm_res` / `coop_gemm_res` /
  `conv_split_finish_res`, requiring `max_storage_buffers >= 5`) adds a dense residual in F32 registers before the
  final activation/store (eliminating separate residual `Add` dispatches in `AdaGnResBlock`, `GnResBlock`, and
  `SpatialMemoryCell`, and `WorldVae`); `conv2d_up2x` (`kernels::conv::up2x`, using the single-dispatch
  WebGPU-portable `4×16×32` halo strip `conv_halo_up2x` (`kernels::conv::halo_up2x`, 6,912 B SMEM,
  coalesced `vec4<T>` I/O, zero temporary packing buffer) for eligible inference calls and falling back to
  `conv2d_up2x_pack` + batched `CONV_MODE=1, UP2X=true` 4-quadrant `2×2` implicit GEMM with direct scatter
  or `conv_up2x_split_finish`, plus `conv2d_up2x_dx_pack` + exact `4×4 s2 p1` conv for `dX` and
  `4×4 s2 p1` F32 weight-grad + `conv2d_up2x_dw_fold` for `dW`) computes `Conv3x3(Upsample2x(x), w, bias)`
  algebraically identically with 2.25× fewer MACs and saves only coarse `x` on the autograd tape (used by
  `OmniDynamicsCore`, `FlowWorldModel` `UpStage`s, and `WorldVae` `Nearest` `VaeUpBlock`s);
  `batch_norm_act` / `batch_norm_act_backward` are the BatchNorm kernels above (`Tensor::batch_norm_act_train`,
  recorded by folo-nn's `BatchNorm2d` as one custom op); `layer_norm` / `layer_norm_backward`, `layer_norm_adaln` /
  `layer_norm_adaln_backward`, `rms_norm` / `rms_norm_backward`, `group_norm` / `group_norm_backward`,
  `group_norm_film_act` / `group_norm_film_act_backward`, `swiglu(_split)` / `swiglu(_split)_backward`, `rope2d`,
  `qkv_qk_norm_rope2d` / `qkv_qk_norm_rope2d_backward`, `flash_attn` / `flash_attn_backward`, and
  `peak_suppress` / `peak_suppress_backward`
  are the fused native F32/F16 normalisation, SwiGLU, 2-D spatial RoPE, QKV+QK-RMSNorm+RoPE2d, FlashAttention, and
  `PeakSuppress` kernels above (`Tensor::layer_norm`, `Tensor::layer_norm_adaln`, `Tensor::rms_norm`,
  `Tensor::group_norm`, `Tensor::group_norm_act`, `Tensor::group_norm_film_act`, `Tensor::swiglu`,
  `Tensor::swiglu_split`, `Tensor::rope2d`, `Tensor::qkv_qk_norm_rope2d`, `Tensor::flash_attn`,
  `Tensor::flash_attn_with`, `Tensor::fused_qkv_flash_attn`, `folo_gpu::try_flash_attn_key_mask`,
  `folo_gpu::try_vit_qkv_flash_attn_key_mask`, `folo_gpu::try_vit_qkv_bias_flash_attn_key_mask`, `Tensor::peak_suppress`, accepting F16 activations
  with either F32 AMP master parameters/tables — zero host or cast round trips — or F16 parameters/tables, accumulating
  statistics and parameter gradients in F32 and casting trainable F16 parameter gradients back to F16); `optimizer_step` is the update kernel
  (`Tensor::optimizer_step_`), `optimizer_step_many` / `optimizer_step_many_hetero` / `unscale_check_many` /
  `unscale_norm_clip_prepare` / `scaled_norm_many` its multi-tensor and fused AMP clipping forms
  (`Tensor::optimizer_step_many_`, `Tensor::optimizer_step_many_hetero_`, `Tensor::unscale_check_many_`,
  `Tensor::unscale_norm_clip_prepare_`, `Tensor::scaled_norm_many`), which folo-nn's SGD, AdamW (including
  heterogeneous LLRD parameter groups), high-packing EMA (`ema_update_many` up to 30 pairs/dispatch), gradient
  accumulation, clipping, and loss scaler use on the GPU: on a 505-tensor 14-LLRD ViT detector (`folo2-l + dinov2`),
  fusing unscale + L2-norm + early-exit clipping, packing heterogeneous LLRD `AdamW` groups, and raising `EMA` packing
  cuts the full AMP step from 210 to 101 dispatches and eliminates the second full-VRAM gradient pass. After each `AdamW`, `Sgd`, or `MuSgd` step on
  an `F16`-capable device, parameters that already held cached `F16` shadows are batch-repopulated via
  `Backend::cast_many_f32_to_f16` (`Tensor::prewarm_f16_caches`), replacing per-parameter lazy forward weight casts
  (e.g. refreshing all ~93 `folo-n` AMP conv weights/biases in 6 dispatches / `0.03 ms` with zero forward weight casts).
- **Half precision** (`Backend::computes_f16`, true with `shader-f16` unless `FOLO_GPU_NO_F16` is set): the forward
  ops folo-core lets `F16` through (elementwise and `where`, reductions, softmax, matmul, conv2d and the fused
  conv, max / average / adaptive pooling, upsampling, the letterbox output and `detect_candidates`) take f16
  operands and return f16 results, f32 inside as above; adaptive average pooling and the arg-reductions run on an f32
  copy (`avg_pool2d` runs natively in f16 when `shader-f16` is present; direct `GpuBackend::avg_pool2d` falls back to
  an f32 copy without `shader-f16`, while `Tensor::avg_pool2d` rejects f16 with `DTypeMismatch` before reaching the
  backend).
  `Tensor::to_dtype_` converts a storage in place (the dtype lives in the storage cell, like the device), so
  folo-nn's `Module::to_dtype(F16)` turns a fused model into an f16 one; folo-vision's `Predictor::new_f16` /
  `folo predict --half` build on it. With [tensor cores](#tensor-cores-cooperative-matrices) on, the matmuls and
  convs among them run on the tensor-core kernels. **Mixed-precision training** (folo-core's `autocast`, docs/MODEL.md §8.8)
  adds the f16 gradients it needs: conv2d input and weight gradients (tensor cores when on; the weight gradient
  written as f32 through `Backend::conv2d_backward_weight_as`), the fused BatchNorm, LayerNorm, RMSNorm, and
  GroupNorm kernels on f16 data with f32 (or f16) parameters and f32 statistics/parameter gradients, the max-pooling,
  average-pooling, and nearest-upsampling gradients, and the elementwise
  gradients (the strided kernel was f16 already). The other gradient kernels (adaptive average pooling, the index-op
  scatters) refuse f16 (`UnsupportedDType`); the detector does not use them. `src/tests/amp.rs` checks the BatchNorm,
  pooling and upsampling gradients and the autocast conv / matmul against f32 on the same f16-rounded operands. Without
  `shader-f16` folo-core refuses f16 compute (`DTypeMismatch`) and the predictor falls back
  to f32 (`predict::f16_unavailable` says why). `src/tests/f16.rs` checks every such op on f16 GPU tensors
  against the f32 CPU on the same f16-rounded inputs (`1e-3` relative for single roundings, `2e-3` plus a small
  absolute term for accumulations), and `crates/folo-vision/tests/gpu/main.rs` the detector (decoded boxes and
  scores, the end-to-end predictor, f16 exports loading as f16, the CPU fallback).
- **Prediction** (folo-core's detector hooks): `letterbox_rgb8`, `detect_candidates` / `detect_candidates_with_iou`,
  and `peak_suppress` are the vision/detector kernels above.
  `folo_vision::predict::Predictor` on the GPU uploads the decoded images as raw `u8` (a quarter of the f32
  bytes) in one `upload_with` (below: the pixels copied straight into reused mapped staging memory, each image at a
  4-byte aligned offset of one device buffer, which the letterbox kernel reads in place). The calling thread copies
  up to 1.25 MiB of packed RGB itself, and the thread pool copies anything larger or in another pixel format. The pool
  also takes over after the first 64 KiB if those took 50 µs or longer, as in slow upload memory (below). The
  predictor then letterboxes on the device, runs the forward, decodes into candidates, and downloads the per-image counts
  plus up to `CANDIDATE_READBACK` (1024) records per image in one readback (a second one only for an image with
  more): about 28 KiB per image instead of the 2.8 MB of a decoded `[A, 4 + nc]` head. Nothing waits on the GPU
  before that readback. `src/tests` has no tests for these two; they are tested against the CPU path in
  `crates/folo-vision/tests/gpu/main.rs` (letterbox bit for bit, candidates and detections to float rounding).
- **Readback (deferred & single-submission batched).** `download` decodes the mapped staging buffer straight into typed host storage
  (`GpuContext::read_with`), and `Tensor::to_vec` takes that storage without another copy. For pipelined workloads and
  multi-tensor readbacks, `GpuContext::read_deferred` / `read_batch_deferred` / `read_batch` / `read_batch_async`
  (returning `Readback` handles) and `folo_gpu::download_deferred` / `download_many_deferred` / `download_many` /
  `download_many_async` (returning `DeferredDownload` handles) validate all ranges up front, encode all staging copies
  into a single command buffer and queue submission (strided or unaligned views first encode gather dispatches into the
  open batch under `flush_interval`), and wait only on that submission's fence so subsequent GPU work can overlap the
  DMA transfer. Dropping an unfinished `Readback` / `DeferredDownload` unmaps and retires its staging buffer from the
  reuse pool so no later readback can reuse it before the original submission completes. `cargo bench -p folo-gpu --bench readback` times batched vs sequential
  multi-tensor readbacks and pipelined deferred vs synchronous readbacks.
- **No round trips.** Kernels only encode; nothing waits until a download (`to_vec`, `item`, `to_device(Cpu)`)
  or `folo_core::backend::synchronize(dev)`. Uploads flush the open batch; they do not wait. A YOLOv8n-shaped
  forward is 166 dispatches in 5 submissions; forward + backward is about 2 200 dispatches in 37 (`cargo bench -p
  folo-gpu --bench backend`).
- **Semantics.** The CPU backend is the reference and every op is tested against it (`src/tests/backend/`, with
  the tolerances stated there): stable sigmoid / softplus, Rust's NaN-ignoring `max` / `min`, C `powf`, rounding
  half away from zero, NaN-aware comparisons, first-index ties for max pooling, arg-reductions and top-k. One
  documented difference: index ops cannot report out-of-range indices without a host round trip, so
  `index_select` / `gather` return zeros and `index_add` / `scatter_add` skip such entries. The two scatter-adds sum
  repeated indices in source order, as the CPU does.
- **Autograd** is folo-core's, unchanged: `src/tests/backend_net.rs` runs a small conv net (conv, BatchNorm from
  composite ops, SiLU, max pooling, upsample, concat) on both devices and compares every gradient, runs
  folo-core's finite-difference `grad_check` through the GPU, and checks that folo-nn's SGD and AdamW steps on GPU
  parameters match the CPU. The fused ops are tested from folo-nn (`crates/folo-nn/tests/gpu/`: fused BatchNorm
  against composite ops and finite differences, Conv + BN + act inference parity, every optimizer variant, a moved
  training setup against the CPU) and folo-vision (`crates/folo-vision/tests/gpu/main.rs`: the detector's eval forward,
  a training step's loss and gradients, `.folo` loading onto the GPU).
- **Moving whole models**: `Tensor::to_device_` moves a storage in place (identity kept), and folo-nn's
  `Module::to_device` / `Optimizer::to_device` / `ModelEma::to_device` build on it (docs/NN.md).
- **Kernels outside the `Backend` trait.** `folo_gpu::register(ctx, device)` (which `init()` calls) also records the
  context, so `context_for(device)` finds it; `dense_buffer(&tensor)` returns the wgpu buffer of a dense GPU tensor
  and `tensor_from_buffer` wraps a pooled buffer as one. `folo_gpu::detect` uses them to run the task-aligned
  assigner and the detection loss straight on the head outputs: `detect::assign` returns the assignment as device
  tensors, `detect::detection_loss` the total as a custom op (its backward is the BCE and box backward kernels)
  plus a 12-float `stats` tensor (items, positives, target score sum) that the caller reads once. Both take `F32`
  or `F16` head outputs. The packed anchors, targets, and ignore regions of the last two batches stay on the device,
  found by comparing the packed words, so a step's heads share one upload (each upload would flush the open command
  batch). folo-vision's `detection_loss` takes this path for GPU tensors; `crates/folo-vision/tests/gpu/` (`loss.rs`, `loss_math.rs`) checks the assignment
  against the host assigner (identical positives, gts and labels, soft targets to 1e-5) and the loss and both
  gradients against the host loss. Likewise, `folo_gpu::distill::{distill_loss, distill_loss_with_context}` runs the
  fused class + DFL KL distillation term against a frozen f32 or f16 teacher (docs/MODEL.md §8.9) as a custom op
  (`stats [4]` read once, with optional GT verification via `distill_loss_with_context`, tested in
  `crates/folo-vision/tests/gpu/distill.rs`), and `folo_gpu::distill::{cwd_loss, vfm_cosine_loss}` run fused
  Channel-Wise neck feature KD and masked VFM cosine feature KD directly on native `F16`/`F32` tensors with zero
  `[B, C, H, W]` tape intermediates and zero host readbacks (wired transparently into `folo-vision`'s `cwd_loss` and
  `vfm_cosine_loss`, tested in `crates/folo-gpu/tests/gpu/distill_feat.rs` and `crates/folo-vision/tests/gpu/distill.rs`), `folo_gpu::{try_ws_repconv_fold, ws_repconv_fold}` run single-dispatch forward & backward `WsQARepConv3x3` weight-space folding via stateless `Tensor::custom_op_no_saved` (zero intermediate allocations, zero `[C, C]` `eye` cache, zero saved tensors on the tape, zero-copy `dw3x3`, wired into `WsQARepConv3x3::effective_weight` and tested in `crates/folo-gpu/tests/gpu/ws_repconv.rs`), and differentiable `folo_gpu::{try_fdr_summary, try_fdr_film_silu, try_fdr_edge_sample}` fuse `LoopedFdrHead` DFL localization summaries, per-step FiLM+SiLU modulations, and 4-edge bilinear feature sampling forward and backward with native-dtype saved inputs and zero `[B, C, H, W]` intermediates (tested in `crates/folo-gpu/tests/gpu/fdr_train.rs` and `folo-vision`'s `model/v2/fdr/{summary,edge_sample}.rs`), and with edge sampling on, `LoopedFdrHead` runs a whole refinement step as one autograd node over `folo_gpu::{fdr_edge_summary, fdr_dwfilm}` and two concatenated `1×1` convs (tested in `crates/folo-gpu/tests/gpu/fdr_refine.rs` and `folo-vision`'s `model/v2/fdr/fused.rs`), while `LazyAlignHead::forward_train` runs the box branch once for both assignment branches (`model/v2/head/shared_box.rs`, adding the two `F16` gradients with `folo_gpu::try_fdr_half_sum` so the sum cannot overflow), and `folo_gpu::try_channel_scale_f32_gate` trains the neck's `FullPadGate` and `BirkhoffNeckMix` gates with one forward and one backward dispatch, while `folo_gpu::try_bilinear_pts_sample` fuses `SparseQueryRefiner`'s 9-point multi-scale bilinear sampling forward (single dispatch for contiguous F32/F16-capable inputs, zero transpose, zero 4× intermediate) and bit-exact deterministic backward with zero floating-point atomics (`Tensor::custom_op_only_saved`, tested in `crates/folo-gpu/tests/gpu/bilinear_pts.rs` and `folo-vision`'s `model/v2/sparse_refine/tests_gpu.rs`), and `folo_gpu::try_sparse_geo_bias` fuses `SparseQueryRefiner`'s pairwise 5-D geometric relation features and 2-layer SiLU bias MLP forward (single dispatch writing `[B, heads, N, N]` directly from `[B, N, 4]` boxes with zero `[B, N, N, 5]` / chunked intermediates) and atomic-free bitwise-deterministic backward (`Tensor::custom_op_only_saved` saving only compact `(boxes, w1, b1, w2)`, tested in `crates/folo-gpu/tests/gpu/sparse_geo_bias.rs` and `folo-vision`'s `model/v2/sparse_refine/tests_gpu.rs`), and `folo_gpu::{try_sparse_cdn_decode, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss}` pair single-upload packed `DnBatch` staging (`10` host uploads `+ 1` GPU clear `→ 1` host upload, zero-copy offset views, `25 → 1` dispatches, `1.92–2.05 → 1.49 ms` (`1.28–1.38×`) at `B=24, N=100, nc=80`) with fused WebGPU-portable (`≤ 8` buffers, zero subgroups/atomics) CDN box+IoU and BCE/MAL/VFL/QFL classification loss forward/backward (cutting `B=24, N=100, nc=80, R=16, L=2` MAL/VFL/QFL from `4.16–5.66 ms` / `690–704` dispatches / `11.1–15.6 MB` tape VRAM down to `0.17–0.22 ms` (`19.5–32.4×`) / `16` dispatches / `0.02 MB` tape VRAM, and `L=3` MAL from `7.87–8.40 ms` / `1041` dispatches down to `0.24–0.26 ms` (`30.2–34.7×`) / `24` dispatches; ranges over two runs on an RTX 4080 SUPER while other builds used the CPU, so the times are upper estimates and the dispatch and VRAM counts are the stable figures; `cargo bench -p folo-gpu --bench cdn_loss`, tested in `crates/folo-gpu/tests/gpu/cdn_loss/{mod,edges}.rs` and `folo-vision`'s `model/v2/sparse_refine/{tests_cdn,tests_cdn_staging,tests_iter}.rs`).
- **Staged uploads.** `GpuContext::stage(&[u8])` copies host data into a new mapped-at-creation staging buffer and
  touches neither the command batch nor the queue, so another thread can prepare the next batch while the GPU runs;
  `upload_staged` then encodes one buffer copy into a pooled buffer in stream order (no flush, no wait). The
  trainer's feeder thread stages each `u8` batch this way (docs/MODEL.md §8.3).
- **Reused staging.** `GpuContext::upload_with(len, fill)` hands `fill` the mapped bytes of a host-visible staging
  buffer (`wgpu::WriteOnly`, re-exported as `folo_gpu::WriteOnly`; its fixed-size chunks are `Send`, so a caller
  can fill it from several threads), encodes the copy into a pooled buffer, submits, and maps the staging buffer
  again once the GPU is done with it; the last few (`STAGING_KEEP` = 4) stay mapped for the next upload of the same
  size class, and `release_memory` drops them. Against `upload` (`Queue::write_buffer`: a fresh wgpu staging
  allocation and a serial copy per call) the predictor's batch-16 upload went from about 12 ms to 3 ms
  (docs/notes/hill/gpu-infer.md).
- **Uploads on a shared GPU.** wgpu puts upload buffers into video memory that the CPU writes directly. Without
  resizable BAR that window is 256 MiB for all processes on the GPU. Once several processes have fragmented it,
  NVIDIA's Linux driver maps a block in pieces, and the kernel makes that mapping uncached: writes drop from
  gigabytes per second to between 10 and 200 MB/s for as long as the block lives. So upload memory starts with
  4 MiB blocks, which fit small gaps. A staging buffer larger than the current block size gets a mapping of its own;
  blocks grow from 4 to 128 MiB while more of them are in use. A new staging buffer of 4 MiB or more that the CPU
  still writes at less than 300 MB/s is replaced (`context/staging.rs`). That is measured on 64 KiB, before wgpu fills
  the whole buffer with zeros, which takes seconds in such memory. The search holds the slow ones, so that the driver
  runs out of that window and takes system memory, and gives up once they would add up to more than 256 MiB. In
  `/proc/<pid>/smaps` such a mapping of `/dev/nvidia*` lacks the `ar` flag. The missing flag alone proves nothing, fast
  mappings often lack it too. Only the measured speed does.
- **Room for small uploads.** Each `write_buffer` copies through a new upload buffer of wgpu's own, also for the
  parameters of a batch. With Vulkan, wgpu's allocator frees every empty memory block but the last. The staging buffers
  that a context keeps could fill a block to the last byte: eight 640×640 tiles take 10 MiB, the whole 1920×1080 image
  takes 6, and wgpu's third upload block has 16. Without room elsewhere, the first batch with parameters after each wait
  got a new block, and on an RTX 4080 SUPER the GPU started it about 2 ms late. Whether that happened depended on the
  blocks in use when the staging buffers were made, so a process was slow from start to end or not at all. Each staging
  buffer with a size class of up to 16 MiB now has 256 unused bytes at its end, unless the device's limit for a buffer
  leaves no room. With them, the sizes of up to four such buffers of 1 MiB or more, as many as are kept, don't add up to
  a whole block: at least 255 KiB stay free in a block that only they share. Larger buffers have no unused bytes. They
  often get a block of their own, where the bytes would make no room for anything. In a shared block, large buffers alone
  can still fill it exactly, for example 24 and 40 MiB a block of 64. Not covered either are other buffers in the block
  and sizes that the driver rounds up, as DirectX 12 does (not tried there). This has a price. Two that used to fill one
  block exactly now take two, so a context can reserve more upload memory. And a staging buffer of 4, 8 or 16 MiB no
  longer fits a block of its size. In rare combinations, later uploads then need a new block where they needed none
  before.

### Benchmark: a YOLOv8n-shaped network

`cargo bench -p folo-gpu --bench backend` builds a YOLOv8n-shaped network from plain folo-core ops (Conv-BN-SiLU,
C2f, SPPF, PAN neck with upsample + concat, a decoupled 3-scale head; 3.16 M parameters, 8.7 conv GFLOPs per
640×640 image) and times it, synchronised every iteration; medians of 30 runs on the GPU, 5 (batch 1) or 2
(batch 16) on the CPU:

- *infer*: inference forward with BatchNorm folded into the conv bias (conv + bias, then SiLU), `no_grad`;
- *train fwd*: forward with BatchNorm from batch statistics as composite ops, graph recorded;
- *train fwd+bwd*: the same plus `backward()` of a scalar loss over the three head outputs.

| 640×640 | device | infer | train fwd | train fwd+bwd |
|---|---|---|---|---|
| batch 1 | RTX 4080 SUPER (wgpu, Vulkan) | **4.3 ms** | 9.9 ms | **17.8 ms** |
| batch 1 | i7-14700KF (folo-core CPU, 28 threads) | 43.7 ms | 112 ms | 355 ms |
| batch 16 | RTX 4080 SUPER | **17.7 ms** (906 img/s) | 37.5 ms | **113 ms** (142 img/s) |
| batch 16 | i7-14700KF | 1 007 ms | 2 340 ms | 9 139 ms |

The GPU is 10x the CPU at batch 1 and 57x (inference) to 81x (training) at batch 16. Batch-1 inference spends
about 0.4 ms encoding on the CPU; repeated runs vary by about ±15% (GPU clocks on a shared desktop). This network is
built from plain ops: BatchNorm as composite ops is about ten full passes over each activation forward and twice
that backward, and SiLU is a separate pass. The real detector uses the fused kernels instead (folo-nn's `ConvBnAct`
on the GPU). `FOLO_BENCH_CPU=0` skips the CPU rows; `FOLO_BENCH_PROFILE=1` prints the encode / submit / wait split
of batch-1 inference.

### Benchmark: the folo-n / folo-s detector

`cargo bench -p folo-vision --bench gpu` runs the real detector (fused inference forward, end-to-end predict,
training step, peak memory); its numbers and the comparison with Ultralytics are in
[BENCHMARKS.md](BENCHMARKS.md#folo-on-the-gpu). The current numbers are in the
[FOLO targets](BENCHMARKS.md#folo-targets). In short, the original folo-n at 640 on the RTX 4080 SUPER after the third
optimization round (2026-11-13, build ffa0f8cb, [record](notes/hill/r3-fold-in.md)): a batch-1 forward takes 1.09 ms in
f32 and 0.85 ms in f16 on tensor cores. End to end through the predictor, with trained weights, batch 1 takes 1.60 ms in
f32 and 1.33 ms on tensor cores, and batch 16 reaches 1281 and 2428 img/s. The rest is from the round before
(2026-11-12), and the third round did not move it: a batch-16 forward at 2081 img/s in f32 and 4159 img/s on tensor
cores, a 380 img/s training step at batch 16 with a 3.4 GiB peak, and 594 img/s with mixed precision (`--amp`) at
2.0 GiB. The fused kernels' effect on the training step:
the SGD update went from 62 ms (about ten elementwise dispatches and copies per parameter) to 5 ms with the fused
update kernel, and to about 2 ms with the multi-tensor one. On the RTX 4080 SUPER with `FOLO_GPU_TENSOR_CORES=1`
(`f16tc`, `musgd`, release `folo-vision --bench gpu`): `folo-n` predict `b1` `1.17 ms` (`857 img/s`), `b16` `6.23 ms`
(`2567 img/s`), train AMP `23.68 ms` (`676 img/s`); `folo-s` predict `b1` `1.83 ms` (`548 img/s`), `b16` `11.41 ms`
(`1402 img/s`), train AMP `53.39 ms` (`300 img/s`). The training-step optimization round (submission every 64
dispatches, constant-size weight gradients, stride-phase input gradients, multi-tensor updates, weight-gradient
tiles by shape; docs/notes/hill/gpu-train.md) took the folo-n step from 226 to 307 img/s in f32 and 292 to 502 with AMP,
and folo-s from 105 to 140 / 167 to 246, on a host shared with other jobs (alternated A/B, medians of 3 rounds).

### Benchmark: the detection losses of a training step

`cargo bench -p folo-gpu --bench detect_loss` runs every detection loss of one FOLO v2 step, forward and backward:
`detection_loss_with_assignment` for the one-to-many, one-to-one, and SparseAux heads, two `iou_quality_loss`, and two
`go_lsd_loss`, at `B = 24`, 640 px (`A = 8400`), 80 classes, and `reg_max = 16`. Three prepared batches take turns, so
no step finds its targets already on the device and each step uploads them once. It also prints a hash of each
gradient's bits, so two builds can be compared for exactness as well as speed. With AMP, `F16` heads used to be cast
to `F32` before the loss; the kernels now read them directly.

Before and after on an RTX 4080 SUPER (Vulkan), alternating old and new binaries for 7 rounds (one new run failed for
lack of GPU memory while other programs used it), median round with the fastest sample in parentheses; every gradient
hash is identical:

| configuration | step ms | change | forward ms | dispatches | copies + clears | submissions | peak MiB |
|---|---|---|---|---|---|---|---|
| MAL 1.5 + CIoU + DFL, AMP | 3.77 (3.59) → **2.20** (2.02) | **1.7× faster** | 1.99 → 1.17 | 71 → 63 | 22 → 20 | 6 → 3 | 635.4 → 302.9 |
| full recipe (adds STAL, OT-DFL), AMP | 6.92 (6.49) → **2.68** (2.48) | **2.6× faster** | 2.11 → 1.31 | 74 → 66 | 22 → 20 | 5 → 3 | 635.4 → 302.9 |
| MAL 1.5 + CIoU + DFL, all `F32` | 2.83 (2.62) → 2.91 (2.76) | 3% slower | 1.39 → 1.38 | 63 → 63 | 22 → 20 | 5 → 3 | 479.8 → 479.4 |

By kernel, the AMP gain comes from the removed casts (0.98 ms), `det_bce_bwd` (0.71 → 0.42 ms), `det_bce_fwd`
(0.37 → 0.25 ms), and in the full recipe `det_box` (3.52 → 0.70 ms), where a few slots outside OT-DFL's `F32`-safe range
used to hold up the whole dispatch.

**All-`F32` training pays about 3%** in this run, and between 1% less and 8% more in others on the same, busy machine. It
had no casts to remove, and its passes read as many bytes as before. Per-kernel times show only `tal_decode` slower
(0.31 → 0.33 ms), which does not explain all of it.

For scale, the 12-block `B = 24` ViT training step [above](#differentiable-vit-block-training-fusions) takes 271 ms, so
these losses are a small part of a whole step. The reported class loss and total can change in the last digit
(at most `2.2e-7` relative in a 545-case sweep of loss modes, dtypes, and edge cases), because partial sums are grouped
differently; gradients do not depend on it.

## Known limitations / follow-ups

- **Mixed-precision training needs tensor cores.** Without them the f16
  GEMM and convs keep f32 tiles and f32 FMAs (f16 saves memory traffic, not arithmetic: on Ada, non-tensor f16
  math is no faster than f32), so it refuses to run. Transposed-operand
  and `CONV_MODE = 3` weight-gradient tensor-core GEMMs use column-major workgroup tiles (`coopLoad`) whenever they
  fit workgroup storage, avoiding scalar shared-memory scatters.
- Timings are wall-clock; GPU timestamp queries would make small-kernel numbers more precise.
- **No STAL on DX12.** With `stal_min_px > 0`, wgpu's default DX12 compiler (FXC) rejects `tal_topk.wgsl` and
  `tal_stal_rescue.wgsl`: their barriers sit under branches and loops that depend on storage reads, which WGSL counts
  as uniform and FXC as varying.
- `max_pool2d` has no `ceil_mode`; upsampling is nearest-only.
- Backend: no automatic compiler-level DAG fusion for arbitrary elementwise chains. Hand-fused kernels cover the hot
  detector, world, and training paths — including Conv + bias + activation (`conv2d_act`, `conv2d_act_cat`), fused
  residual convs (`conv2d_add`, `conv_halo_res`), 2× upsample convs (`conv2d_up2x`), `FlashAttention` (unmasked and key-padding masked),
  `qkv_qk_norm_rope2d`, `qk_rmsnorm_rope2d`, `vit_qkv_{split,split_bias,pack_bwd,pack_bias_bwd}`, `vit_win_unpart_{fwd,bwd}`, `bias_act_{fwd,bwd_dx,bwd}`, `softmax_bias_mask_fwd`, `layer_norm_adaln`, `norm_res_fwd`, `norm_res_train_fwd`, `norm_res_bwd_{dx,dwb}`, `norm_bwd_one_pass`, `norm_planes_{fwd,bwd}`, `cast_transpose_vec4`, `split_col_sum_finish`, `gated_res_add`, `gated_res_bwd[_dd]`, `adagn_act` (GroupNorm + FiLM + activation), `swiglu`,
  BatchNorm + activation, `sppf_maxpool3`, `project_upcat2x`, `peak_suppress`, `fdr_summary`, `fdr_film_silu`, `fdr_edge_summary`, `fdr_dwfilm`, `fdr_half_sum`, `channel_scale_f32_gate`, `conv1x1_sites_add`,
  `ws_repconv_fold`, `sparse_cdn_{decode,box,cls}`, detection loss (`folo_gpu::detect`), single-pass AMP unscale+clip (`unscale_check_and_norm_many`, `norm_scaled_{part,clip}`, `scale_many`), and
  multi-tensor optimizer & EMA updates (`optimizer_step_many`, `optimizer_step_many_hetero`, `ema_update_many`, `muon_step_many`); arbitrary un-specialised elementwise
  compositions and cross-microbatch gradient accumulation remain separate memory passes.
- Backend: strided convolution input gradients with dilation > 1 still run the transposed-conv GEMM over every
  tap (dilated strided convs keep the old path; the detector has none).
- Backend: index ops do not report out-of-range indices (see [folo-core backend](#folo-core-backend)).
- Backend: `Device::Gpu(0)` only; registering further adapters as `Gpu(1..)` is a few lines with
  `GpuBackend::new` but untested.
