//! [`GpuContext`]: adapter selection, device + queue, buffer pool, pipeline cache and command batching.

mod batch;
pub(crate) mod binds;
mod device;
mod memory;
mod plan;
mod precompile;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use precompile::stop_workers as stop_precompile_workers;
mod readback;
#[cfg(not(target_arch = "wasm32"))]
mod staging;
#[cfg(not(target_arch = "wasm32"))]
mod submit;
mod trace;
mod wait;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

#[cfg(doc)]
use crate::error::GpuError;
use crate::lock_unpoison;
use crate::pipeline::{Kernel, KernelKey, Params};
use crate::pool::BufferPool;
use crate::profile::Profiler;

pub use device::AdapterSummary;
pub use memory::staging_size;
#[cfg(test)]
pub(crate) use plan::plan_byte_limits as plan_byte_limits_for_test;
pub use plan::{Frozen, MAX_PLAN_BYTES, MAX_PLAN_BYTES_EACH, MAX_PLANS};
pub(crate) use plan::{Plan, PlanOutput};
pub use readback::Readback;

/// Stable id of a buffer for the bind-group cache.
pub(crate) fn buffer_id(buf: &wgpu::Buffer) -> u64 {
    binds::id_of(buf)
}

pub(super) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v != "0" && !v.is_empty())
}

pub(super) fn env_parse<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Environment variable picking the adapter by index or name substring.
pub const ENV_ADAPTER: &str = "FOLO_GPU_ADAPTER";
/// Environment variable restricting backends (comma-separated: `vulkan`, `dx12`, `metal`, `webgpu`).
pub const ENV_BACKEND: &str = "FOLO_GPU_BACKEND";
/// Environment variable disabling f16 kernels (`FOLO_GPU_NO_F16=1`).
pub const ENV_NO_F16: &str = "FOLO_GPU_NO_F16";
/// Environment variable for the tensor-core f16 kernels ([`GpuOptions::tensor_cores`]): `1` asks for them, `0` turns
/// them off.
pub const ENV_TENSOR_CORES: &str = "FOLO_GPU_TENSOR_CORES";
/// [`GpuContext::tensor_cores_status`] when the GPU has tensor cores that FOLO only uses on request.
pub const TENSOR_CORES_NOT_REQUESTED: &str = "off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)";
/// [`GpuContext::tensor_cores_status`] when [`GpuOptions::tensor_cores`] is `Some(false)`.
pub const TENSOR_CORES_TURNED_OFF: &str =
    "off (not requested: turned off, for example by FOLO_GPU_TENSOR_CORES=0)";
/// [`GpuContext::tensor_cores_status`] after [`leave_out_tensor_cores`].
pub const TENSOR_CORES_LEFT_OUT: &str =
    "off (not requested: this process calculates in f32, which does not use them)";
/// Environment variable disabling the bind-group cache (`FOLO_GPU_NO_BIND_CACHE=1`).
pub const ENV_NO_BIND_CACHE: &str = "FOLO_GPU_NO_BIND_CACHE";
/// Environment variable disabling forward plans (`FOLO_GPU_NO_PLAN=1`).
pub const ENV_NO_PLAN: &str = "FOLO_GPU_NO_PLAN";
/// Environment variable running the independent steps of new forward plans side by side (`FOLO_GPU_PLAN_LEVELS=1`).
pub const ENV_PLAN_LEVELS: &str = "FOLO_GPU_PLAN_LEVELS";
/// Environment variable keeping every queue submission on the calling thread (`FOLO_GPU_NO_SUBMIT_THREADS=1`).
pub const ENV_NO_SUBMIT_THREADS: &str = "FOLO_GPU_NO_SUBMIT_THREADS";
/// Environment variable overriding [`GpuContext::set_flush_interval`].
pub const ENV_FLUSH_EVERY: &str = "FOLO_GPU_FLUSH_EVERY";
/// Default dispatches encoded before auto-submitting the open batch.
pub const DEFAULT_FLUSH_INTERVAL: u32 = 64;
/// Largest flush interval.
pub const MAX_DISPATCHES_PER_BATCH: u32 = 1024;
/// Environment variable overriding [`GpuContext::set_wait_spin`] in microseconds.
pub const ENV_WAIT_SPIN_US: &str = "FOLO_GPU_WAIT_SPIN_US";
/// Environment variable overriding the soft VRAM pressure trim threshold in MiB (`0` disables).
pub const ENV_VRAM_SOFT_LIMIT_MB: &str = "FOLO_GPU_VRAM_SOFT_LIMIT_MB";
/// Ask wgpu to favor lower memory use when requesting a device.
pub const ENV_LOW_MEMORY: &str = "FOLO_GPU_LOW_MEMORY";
/// Experimental opt-in enabling shorter tensor-core tiles for batch-1 ungrouped inference convs
/// (`FOLO_GPU_EXPERIMENTAL_SHORT_CONV_TILES=1`).
pub const ENV_EXPERIMENTAL_SHORT_CONV_TILES: &str = "FOLO_GPU_EXPERIMENTAL_SHORT_CONV_TILES";
/// Default spin duration before blocking on a GPU wait.
pub const DEFAULT_WAIT_SPIN: std::time::Duration = std::time::Duration::from_millis(2);

const FIRST_DISPATCHES_PER_BATCH: u32 = 16;
const STAGING_KEEP: usize = 4;
// A 640px run with multi_scale=0.25 revisits 11 grids (480..=800 in steps of 32).
// Keep the whole range hot, including 800px base recipes (13 grids after rounding).
const MAX_ANCHOR_CACHE: usize = 16;
const UNIFORM_CHUNK: u64 = 64 * 1024;

/// What the process chose for its future contexts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TensorCores {
    On,
    Off,
    LeftOut,
}

static TENSOR_CORES_CHOICE: Mutex<Option<TensorCores>> = Mutex::new(None);
static SHARED_INIT: Mutex<()> = Mutex::new(());

/// Asks for tensor cores in future [`GpuOptions::from_env`] contexts (including [`GpuContext::shared`]), also on a GPU
/// or driver where they are off by default and when [`ENV_TENSOR_CORES`] is `0`.
/// Returns `false` if the shared context already exists without them.
pub fn request_tensor_cores() -> bool {
    choose_tensor_cores(true)
}

/// Turns tensor cores on, as [`request_tensor_cores`] does, or off in future [`GpuOptions::from_env`] contexts,
/// whatever [`ENV_TENSOR_CORES`] says. Returns `false` if the shared context already exists and differs.
pub fn choose_tensor_cores(on: bool) -> bool {
    choose(if on { TensorCores::On } else { TensorCores::Off })
}

/// Keeps tensor cores off like [`choose_tensor_cores`], for a process that calculates only in `f32`. It never uses
/// them, so skipping cooperative-matrix setup avoids an unnecessary self-test. The status is then
/// [`TENSOR_CORES_LEFT_OUT`].
pub fn leave_out_tensor_cores() -> bool {
    choose(TensorCores::LeftOut)
}

fn choose(choice: TensorCores) -> bool {
    let _creating = lock_unpoison(&SHARED_INIT);
    *lock_unpoison(&TENSOR_CORES_CHOICE) = Some(choice);
    choose_matches(SHARED.get().map(|r| r.as_ref().map(|c| c.caps().coop_f16).map_err(|_| ())), choice)
}

fn choose_matches(shared: Option<Result<bool, ()>>, choice: TensorCores) -> bool {
    match shared {
        Some(Ok(coop_f16)) => coop_f16 == (choice == TensorCores::On),
        Some(Err(())) => false,
        None => true,
    }
}

/// How to pick and configure the adapter.
#[derive(Clone, Debug)]
pub struct GpuOptions {
    /// Adapter filter (index into [`GpuContext::enumerate`] or name substring).
    pub adapter: Option<String>,
    /// Backends to consider (`None` = Vulkan, Metal, DX12, browser WebGPU).
    pub backends: Option<wgpu::Backends>,
    /// Power preference when no filter is given.
    pub power_preference: wgpu::PowerPreference,
    /// Request `shader-f16` when supported.
    pub enable_f16: bool,
    /// The cooperative-matrix f16 kernels, which wgpu calls experimental. `None` uses them on the GPUs and drivers FOLO
    /// was tested on, `Some(true)` on every adapter that has what they need, `Some(false)` never. In each case they
    /// must pass a self-test first.
    pub tensor_cores: Option<bool>,
    /// Enable per-kernel timestamp profiling ([`crate::profile`]).
    pub profile: bool,
    /// Persistent pipeline cache folder (`None` disables it).
    pub pipeline_cache_dir: Option<std::path::PathBuf>,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            adapter: None,
            backends: None,
            power_preference: wgpu::PowerPreference::HighPerformance,
            enable_f16: true,
            tensor_cores: None,
            profile: false,
            pipeline_cache_dir: crate::pipeline_cache::pipeline_cache_dir(),
        }
    }
}

impl GpuOptions {
    /// Defaults overridden by `FOLO_GPU_*` environment variables and [`choose_tensor_cores`] (including
    /// [`leave_out_tensor_cores`]).
    pub fn from_env() -> Self {
        Self::from_env_with_left_out().0
    }

    pub(super) fn from_env_with_left_out() -> (Self, bool) {
        let mut o = Self { adapter: adapter_from_env(), ..Self::default() };
        if let Ok(b) = std::env::var(ENV_BACKEND) {
            o.backends = parse_backends(&b);
        }
        if env_flag(ENV_NO_F16) {
            o.enable_f16 = false;
        }
        let chosen = *lock_unpoison(&TENSOR_CORES_CHOICE);
        let (tensor_cores, left_out) = resolve_tensor_cores(chosen, || std::env::var(ENV_TENSOR_CORES).ok());
        o.tensor_cores = tensor_cores;
        o.profile = env_flag(crate::profile::ENV_PROFILE);
        (o, left_out)
    }

    pub(super) fn from_env_configured(configure: impl FnOnce(&mut Self)) -> (Self, bool) {
        configure_env_options(Self::from_env_with_left_out(), configure)
    }
}

fn resolve_tensor_cores(
    chosen: Option<TensorCores>,
    env: impl FnOnce() -> Option<String>,
) -> (Option<bool>, bool) {
    let tensor_cores = chosen.map(|c| c == TensorCores::On).or_else(|| env().and_then(|v| parse_switch(&v)));
    (tensor_cores, chosen == Some(TensorCores::LeftOut))
}

fn configure_env_options(
    (mut options, left_out): (GpuOptions, bool),
    configure: impl FnOnce(&mut GpuOptions),
) -> (GpuOptions, bool) {
    let original = options.tensor_cores;
    configure(&mut options);
    let keep_left_out = left_out && options.tensor_cores == original;
    (options, keep_left_out)
}

/// The adapter that [`ENV_ADAPTER`] asks for, if it is set.
pub(crate) fn adapter_from_env() -> Option<String> {
    std::env::var(ENV_ADAPTER).ok().and_then(|a| asked_adapter(&a))
}

/// The adapter that a value of [`ENV_ADAPTER`] asks for: none when it is blank.
pub(crate) fn asked_adapter(value: &str) -> Option<String> {
    Some(value.trim()).filter(|a| !a.is_empty()).map(String::from)
}

/// Whether the value of [`ENV_TENSOR_CORES`] means on, in the words the CLI takes for a boolean variable. `None`, the
/// default, when it is empty or another word, which a note reports.
pub(crate) fn parse_switch(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "y" | "yes" | "t" | "true" | "on" => Some(true),
        "0" | "n" | "no" | "f" | "false" | "off" => Some(false),
        "" => None,
        _ => {
            eprintln!("note: {ENV_TENSOR_CORES}={s} is neither 0 nor 1; using the default");
            None
        }
    }
}

/// Parses `vulkan,dx12,...` into [`wgpu::Backends`]; `None` if empty or unrecognised.
pub fn parse_backends(s: &str) -> Option<wgpu::Backends> {
    let mut b = wgpu::Backends::empty();
    for part in s.split(',').map(|p| p.trim().to_ascii_lowercase()) {
        b |= match part.as_str() {
            "vulkan" | "vk" => wgpu::Backends::VULKAN,
            "dx12" | "d3d12" => wgpu::Backends::DX12,
            "metal" | "mtl" => wgpu::Backends::METAL,
            "webgpu" | "browser" => wgpu::Backends::BROWSER_WEBGPU,
            "all" => wgpu::Backends::all(),
            _ => continue,
        };
    }
    (!b.is_empty()).then_some(b)
}

/// Device capabilities the kernels consult.
#[derive(Clone, Copy, Debug)]
pub struct Capabilities {
    /// f16 kernels available (`shader-f16` enabled).
    pub shader_f16: bool,
    /// Cooperative-matrix f16 kernels enabled and self-tested.
    pub coop_f16: bool,
    /// Compute-shader subgroup operations enabled.
    pub subgroups: bool,
    /// Subgroup (warp / wave) size range `(min, max)`.
    pub subgroup_size: (u32, u32),
    /// Largest buffer in bytes.
    pub max_buffer_size: u64,
    /// Largest storage binding in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Workgroup memory in bytes.
    pub max_workgroup_storage: u32,
    /// Largest 1-D workgroup X dimension.
    pub max_workgroup_size_x: u32,
    /// Largest total invocations per workgroup.
    pub max_workgroup_invocations: u32,
    /// Workgroups per dispatch dimension.
    pub max_workgroups_per_dim: u32,
    /// Uniform buffer offset alignment.
    pub uniform_align: u32,
    /// Storage buffers one kernel can bind.
    pub max_storage_buffers: u32,
}

struct UniformChunk {
    buf: wgpu::Buffer,
    cpu: Vec<u8>,
}

struct Batch {
    encoder: Option<wgpu::CommandEncoder>,
    pass: Option<wgpu::ComputePass<'static>>,
    last_pipeline: Option<u64>,
    dispatches: u32,
    limit: u32,
    chunks: Vec<UniformChunk>,
    chunk: usize,
    cursor: u64,
    binds: binds::BindCache,
    pending_staging_remap: Vec<(wgpu::Buffer, u64)>,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            encoder: None,
            pass: None,
            last_pipeline: None,
            dispatches: 0,
            limit: FIRST_DISPATCHES_PER_BATCH,
            chunks: Vec::new(),
            chunk: 0,
            cursor: 0,
            binds: binds::BindCache::default(),
            pending_staging_remap: Vec::new(),
        }
    }
}

#[derive(Default)]
struct Counters {
    dispatches: AtomicU64,
    submissions: AtomicU64,
    bind_groups: AtomicU64,
    spin_waits: AtomicU64,
    blocked_waits: AtomicU64,
}

pub(super) fn device_buf(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
    mapped_at_creation: bool,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation })
}

pub(crate) fn default_vram_soft_limit(dedicated_bytes: u64) -> u64 {
    if dedicated_bytes == 0 {
        return 0;
    }
    let reserve = (dedicated_bytes / 8).max(256 << 20).min(dedicated_bytes / 2);
    dedicated_bytes.saturating_sub(reserve)
}

/// Lock-free snapshot of live, pooled, and peak live GPU buffer bytes ([`GpuContext::vram_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramStats {
    /// Bytes currently lent out to live [`crate::GpuBuffer`] handles.
    pub live_bytes: u64,
    /// Bytes currently sitting idle in the [`BufferPool`] free lists.
    pub pooled_bytes: u64,
    /// Highest [`Self::live_bytes`] observed since creation or peak reset.
    pub peak_live_bytes: u64,
    /// Dedicated VRAM reported by the adapter (`0` when unknown).
    pub dedicated_bytes: u64,
    /// Soft high-water VRAM trim threshold in bytes (`0` when disabled / unknown VRAM).
    pub soft_limit_bytes: u64,
    /// Number of proactive pool trims or OOM recovery reclaims performed.
    pub pressure_trims: u64,
}

struct Inner {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    summary: AdapterSummary,
    caps: Capabilities,
    pool: Arc<Mutex<BufferPool>>,
    vram: Arc<crate::pool::VramCounters>,
    retired: Arc<AtomicBool>,
    kernels: RwLock<binds::FxHashMap<KernelKey, Arc<Kernel>>>,
    batch: Mutex<Batch>,
    errors: Arc<Mutex<Vec<String>>>,
    oom: Arc<AtomicBool>,
    oom_error: Arc<Mutex<Option<String>>>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    oom_alloc_lock: Mutex<()>,
    lost: Arc<Mutex<wait::DeviceLoss>>,
    dummy: wgpu::Buffer,
    stats: Counters,
    tensor_cores: AtomicBool,
    tensor_cores_status: Mutex<String>,
    experimental: bool,
    experimental_short_conv_tiles: AtomicBool,
    tracing: AtomicBool,
    trace: Mutex<Vec<TracedOp>>,
    staging: Arc<Mutex<StagingFree>>,
    flush_every: AtomicU32,
    wait_spin_ns: AtomicU64,
    profiler: Option<Mutex<Profiler>>,
    pipeline_cache: Option<Arc<crate::pipeline_cache::DiskCache>>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    cache_dir: Option<std::path::PathBuf>,
    precompile: precompile::Precompile,
    plans: Mutex<plan::PlanStore>,
    anchors: Mutex<AnchorCache>,
    static_cache: Mutex<StaticCache>,
    plan_epoch: AtomicU64,
    plans_on: AtomicBool,
    plan_levels: AtomicBool,
    #[cfg(not(target_arch = "wasm32"))]
    submit_behind: AtomicBool,
    /// Started by the first full batch; `None` when no thread could be started.
    #[cfg(not(target_arch = "wasm32"))]
    submitter: OnceLock<Option<submit::Submitter>>,
    #[cfg(test)]
    pipeline_sets: AtomicU64,
    /// Bytes that new plan buffers may still take.
    #[cfg(test)]
    pub(crate) plan_room: AtomicU64,
}

#[derive(Default)]
struct StagingFree {
    bufs: Vec<wgpu::Buffer>,
    in_flight: usize,
    generation: u64,
}

struct AnchorEntry {
    key: u64,
    words: Vec<u32>,
    buf: wgpu::Buffer,
    used: u64,
}

#[derive(Default)]
struct AnchorCache {
    entries: Vec<AnchorEntry>,
    tick: u64,
}

struct StaticCacheEntry {
    namespace: u8,
    key: Vec<u64>,
    value: Arc<dyn std::any::Any + Send + Sync>,
}

#[derive(Default)]
struct StaticCache {
    entries: Vec<StaticCacheEntry>,
    generation: u64,
}

/// Host data in a pooled staging buffer made by [`GpuContext::stage`] and uploaded via [`GpuContext::upload_staged`].
pub struct Staged {
    buf: Option<wgpu::Buffer>,
    len: u64,
    ctx: Weak<Inner>,
    generation: u64,
    uploaded: AtomicBool,
    traced: AtomicBool,
}

impl Drop for Staged {
    fn drop(&mut self) {
        let Some(buf) = self.buf.take() else { return };
        if self.traced.load(Ordering::Acquire) {
            return;
        }
        let Some(inner) = self.ctx.upgrade() else { return };
        let ctx = GpuContext { inner };
        if ctx.is_lost() || ctx.staging().generation != self.generation {
            return;
        }
        if self.uploaded.load(Ordering::Acquire) {
            let mut b = ctx.batch();
            if b.encoder.is_some() {
                b.pending_staging_remap.push((buf, self.generation));
                return;
            }
        }
        ctx.recycle_after_submits(buf, self.generation);
    }
}

impl Staged {
    /// Bytes staged.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether nothing was staged.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// One operation recorded by [`GpuContext::trace_begin`], replayable with [`GpuContext::replay`].
#[derive(Clone)]
pub struct TracedOp {
    /// Kernel name, or `"copy"` / `"clear"`.
    pub name: &'static str,
    /// Specialisation constants description (empty for copy/clear).
    pub spec: String,
    /// Workgroups dispatched (`[bytes / 4, 1, 1]` for copy/clear).
    pub groups: [u32; 3],
    kind: TracedKind,
}

#[derive(Clone)]
enum TracedKind {
    Dispatch { kernel: Kernel, buffers: Vec<wgpu::Buffer>, params: Box<Params> },
    Copy { src: wgpu::Buffer, src_off: u64, dst: wgpu::Buffer, dst_off: u64, len: u64 },
    Clear { buf: wgpu::Buffer, bytes: u64 },
}

/// Work counters since context creation ([`GpuContext::work_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkStats {
    /// Compute dispatches encoded.
    pub dispatches: u64,
    /// Command buffers submitted to the queue, or handed to the submission threads for it.
    pub submissions: u64,
    /// Bind groups created (others reused the cache).
    pub bind_groups: u64,
    /// Waits satisfied during spin polling.
    pub spin_waits: u64,
    /// Waits that blocked in the driver.
    pub blocked_waits: u64,
}

/// A wgpu device and queue plus FOLO's buffer pool, pipeline cache and command batch.
#[derive(Clone)]
pub struct GpuContext {
    inner: Arc<Inner>,
}

/// A lookup cache must not keep an unregistered device alive.
pub(crate) struct WeakGpuContext(Weak<Inner>);

impl WeakGpuContext {
    pub(crate) fn upgrade(&self) -> Option<GpuContext> {
        self.0.upgrade().map(|inner| GpuContext { inner })
    }
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext").field("adapter", &self.inner.summary.name).finish()
    }
}

static SHARED: OnceLock<std::result::Result<GpuContext, String>> = OnceLock::new();

#[cfg(target_arch = "wasm32")]
const NO_BLOCKING: &str = "blocking GPU calls are not available in the browser; use the async variants \
     (GpuContext::shared_async, folo_gpu::init_async, folo_gpu::download_async)";

/// The browser has no threads: every batch is submitted by the page's own.
#[cfg(target_arch = "wasm32")]
impl GpuContext {
    /// Always `false` in the browser.
    pub fn submit_threads(&self) -> bool {
        false
    }

    /// Does nothing in the browser.
    pub fn set_submit_threads(&self, _on: bool) {}

    fn drain_submits(&self) {}

    fn recycle_after_submits(&self, buf: wgpu::Buffer, generation: u64) {
        self.recycle_staging(buf, generation);
    }
}

impl GpuContext {
    pub(crate) fn downgrade(&self) -> WeakGpuContext {
        WeakGpuContext(Arc::downgrade(&self.inner))
    }

    /// Whether f16 GEMM and conv kernels currently run on tensor cores.
    pub fn tensor_cores(&self) -> bool {
        self.inner.tensor_cores.load(Ordering::Relaxed)
    }

    /// Toggles tensor-core kernels at run time (no-op unless [`Capabilities::coop_f16`] is active).
    pub fn set_tensor_cores(&self, on: bool) -> bool {
        let status = self.inner.tensor_cores_status.lock().expect("status lock");
        let on = on && self.inner.caps.coop_f16 && *status == "on";
        self.inner.tensor_cores.store(on, Ordering::Relaxed);
        on
    }

    /// Whether experimental shorter tensor-core tiles are enabled for batch-1 ungrouped inference convs
    /// ([`ENV_EXPERIMENTAL_SHORT_CONV_TILES`]). Defaults to `false`.
    pub fn experimental_short_conv_tiles(&self) -> bool {
        self.inner.experimental_short_conv_tiles.load(Ordering::Relaxed)
    }

    /// Toggles experimental shorter tensor-core tiles for batch-1 ungrouped inference convs at run time.
    pub fn set_experimental_short_conv_tiles(&self, on: bool) {
        if self.inner.experimental_short_conv_tiles.swap(on, Ordering::Relaxed) != on {
            self.bump_plan_epoch();
        }
    }

    /// Whether [`GpuContext::set_tensor_cores`]`(true)` can enable tensor-core kernels.
    pub fn can_enable_tensor_cores(&self) -> bool {
        self.inner.caps.coop_f16 && *self.inner.tensor_cores_status.lock().expect("status lock") == "on"
    }

    /// `"on"`, or why tensor-core kernels are off.
    pub fn tensor_cores_status(&self) -> String {
        let status = self.inner.tensor_cores_status.lock().expect("status lock").clone();
        if status == "on" && !self.tensor_cores() {
            return "off (switched off at run time)".into();
        }
        status
    }

    pub(crate) fn disable_tensor_cores(&self, why: String) {
        let mut status = self.inner.tensor_cores_status.lock().expect("status lock");
        self.inner.tensor_cores.store(false, Ordering::Relaxed);
        self.bump_plan_epoch();
        *status = format!("off: {why}");
    }

    /// Adapter description for `folo doctor`.
    pub fn summary(&self) -> &AdapterSummary {
        &self.inner.summary
    }

    /// Device capabilities.
    pub fn caps(&self) -> &Capabilities {
        &self.inner.caps
    }

    /// The wgpu adapter.
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.inner.adapter
    }

    /// The wgpu device, or `None` when experimental cooperative matrices are enabled, as they are by default on some
    /// GPUs: create the context with [`GpuOptions::tensor_cores`] `Some(false)`, or use [`Self::device_unchecked`].
    pub fn device(&self) -> Option<&wgpu::Device> {
        (!self.inner.experimental).then_some(&self.inner.device)
    }

    /// The wgpu device, including when experimental cooperative matrices are enabled.
    ///
    /// # Safety
    /// Shaders must not use `enable wgpu_cooperative_matrix;` unless they uphold `kernels::coop::experimental_opt_in`.
    pub unsafe fn device_unchecked(&self) -> &wgpu::Device {
        &self.inner.device
    }

    #[cfg(test)]
    pub(crate) fn wgpu_device(&self) -> &wgpu::Device {
        &self.inner.device
    }

    /// Whether the device was created with experimental cooperative matrices enabled.
    pub fn experimental_features(&self) -> bool {
        self.inner.experimental
    }

    /// The wgpu queue, for work of your own.
    ///
    /// The call first submits every full batch that waits for a submission thread. It leaves the open, partly filled
    /// batch alone: [`Self::flush`] submits that too. Both only cover work encoded before them, so if you keep a
    /// clone of the queue, call `queue()` or `flush()` again after encoding more GPU work and before you use the
    /// clone's `write_buffer` or `submit`. Otherwise yours can overtake it.
    ///
    /// Callbacks of submitted work (`on_submitted_work_done`, `map_async`) can run on a submission thread. They may
    /// call `queue()` and [`Self::destroy_device`], but must not encode, flush or sync on this context.
    pub fn queue(&self) -> &wgpu::Queue {
        self.drain_submits();
        &self.inner.queue
    }

    pub(crate) fn dummy(&self) -> &wgpu::Buffer {
        &self.inner.dummy
    }

    /// Auto-submit the open batch after `dispatches` dispatches (clamped to `1..=MAX_DISPATCHES_PER_BATCH`).
    pub fn set_flush_interval(&self, dispatches: u32) {
        self.inner.flush_every.store(dispatches.clamp(1, MAX_DISPATCHES_PER_BATCH), Ordering::Relaxed);
    }

    /// Current flush interval ([`GpuContext::set_flush_interval`]).
    pub fn flush_interval(&self) -> u32 {
        self.inner.flush_every.load(Ordering::Relaxed)
    }

    /// How long GPU waits spin-poll before blocking in the driver (`0` blocks immediately).
    pub fn set_wait_spin(&self, spin: std::time::Duration) {
        self.inner.wait_spin_ns.store(spin.as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
    }

    /// Current wait spin duration ([`GpuContext::set_wait_spin`]).
    pub fn wait_spin(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.inner.wait_spin_ns.load(Ordering::Relaxed))
    }

    fn pool(&self) -> std::sync::MutexGuard<'_, BufferPool> {
        self.inner.pool.lock().expect("pool lock")
    }

    fn batch(&self) -> std::sync::MutexGuard<'_, Batch> {
        self.inner.batch.lock().expect("batch lock")
    }

    fn staging(&self) -> std::sync::MutexGuard<'_, StagingFree> {
        self.inner.staging.lock().expect("staging lock")
    }

    fn check_lost(&self) -> crate::error::Result<()> {
        match self.lost_reason() {
            Some(why) => Err(crate::error::GpuError::DeviceLost(why)),
            None => Ok(()),
        }
    }

    pub(super) fn create_buf(
        &self,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
        mapped: bool,
    ) -> wgpu::Buffer {
        device_buf(&self.inner.device, label, size, usage, mapped)
    }

    /// Lock-free snapshot of live, pooled, and peak live GPU buffer bytes and VRAM pressure settings.
    pub fn vram_stats(&self) -> VramStats {
        let v = &self.inner.vram;
        let live_bytes = v.live_bytes.load(Ordering::Acquire);
        let peak_live_bytes = v.peak_live_bytes.load(Ordering::Acquire);
        VramStats {
            live_bytes,
            pooled_bytes: v.pooled_bytes.load(Ordering::Relaxed),
            peak_live_bytes,
            dedicated_bytes: self.inner.summary.memory_bytes,
            soft_limit_bytes: v.soft_limit_bytes.load(Ordering::Relaxed),
            pressure_trims: v.pressure_trims.load(Ordering::Relaxed),
        }
    }

    /// Sets the soft VRAM high-water threshold that triggers proactive idle-pool trimming on pool misses.
    /// Pass `Some(0)` to disable proactive trimming, or `None` to restore the adapter's default (~87.5% VRAM).
    pub fn set_vram_soft_limit(&self, bytes: Option<u64>) {
        let limit = bytes.unwrap_or_else(|| default_vram_soft_limit(self.inner.summary.memory_bytes));
        self.inner.vram.soft_limit_bytes.store(limit, Ordering::Relaxed);
    }

    /// Dispatch, submission, bind-group, and wait counters.
    pub fn work_stats(&self) -> WorkStats {
        let s = &self.inner.stats;
        WorkStats {
            dispatches: s.dispatches.load(Ordering::Relaxed),
            submissions: s.submissions.load(Ordering::Relaxed),
            bind_groups: s.bind_groups.load(Ordering::Relaxed),
            spin_waits: s.spin_waits.load(Ordering::Relaxed),
            blocked_waits: s.blocked_waits.load(Ordering::Relaxed),
        }
    }

    #[cfg(test)]
    pub(crate) fn pipeline_sets(&self) -> u64 {
        self.inner.pipeline_sets.load(Ordering::Relaxed)
    }

    /// Whether two handles refer to the same device.
    pub fn same_device(&self, other: &GpuContext) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_options_preserves_exhaustive_public_layout() {
        let opts = GpuOptions {
            adapter: Some("0".into()),
            backends: Some(wgpu::Backends::VULKAN),
            power_preference: wgpu::PowerPreference::LowPower,
            enable_f16: false,
            tensor_cores: Some(false),
            profile: true,
            pipeline_cache_dir: None,
        };
        let GpuOptions {
            adapter,
            backends,
            power_preference,
            enable_f16,
            tensor_cores,
            profile,
            pipeline_cache_dir,
        } = opts;
        assert_eq!(adapter.as_deref(), Some("0"));
        assert_eq!(backends, Some(wgpu::Backends::VULKAN));
        assert_eq!(power_preference, wgpu::PowerPreference::LowPower);
        assert!(!enable_f16);
        assert_eq!(tensor_cores, Some(false));
        assert!(profile);
        assert!(pipeline_cache_dir.is_none());
    }

    #[test]
    fn resolve_tensor_cores_routes_left_out_without_reading_env() {
        let never = || -> Option<String> { panic!("process choice must win over env") };
        assert_eq!(resolve_tensor_cores(Some(TensorCores::On), never), (Some(true), false));
        assert_eq!(resolve_tensor_cores(Some(TensorCores::Off), never), (Some(false), false));
        assert_eq!(resolve_tensor_cores(Some(TensorCores::LeftOut), never), (Some(false), true));

        for blank in [None, Some(""), Some("  \t ")] {
            assert_eq!(resolve_tensor_cores(None, || blank.map(String::from)), (None, false), "{blank:?}");
        }
        for off in ["0", "off", "false", " 0 "] {
            assert_eq!(resolve_tensor_cores(None, || Some(off.into())), (Some(false), false), "{off}");
        }
        for on in ["1", "on", "true", " 1 "] {
            assert_eq!(resolve_tensor_cores(None, || Some(on.into())), (Some(true), false), "{on}");
        }
        assert_eq!(resolve_tensor_cores(None, || Some("ture".into())), (None, false));
    }

    #[test]
    fn configure_env_options_keeps_left_out_only_when_tensor_cores_unchanged() {
        let base = || (GpuOptions { tensor_cores: Some(false), ..GpuOptions::default() }, true);

        let (opts, left_out) = configure_env_options(base(), |o| o.adapter = Some("1".into()));
        assert_eq!(opts.adapter.as_deref(), Some("1"));
        assert_eq!(opts.tensor_cores, Some(false));
        assert!(left_out);

        for override_tc in [Some(true), None] {
            let (opts, left_out) = configure_env_options(base(), |o| o.tensor_cores = override_tc);
            assert_eq!(opts.tensor_cores, override_tc);
            assert!(!left_out);
        }

        let turned_off = (GpuOptions { tensor_cores: Some(false), ..GpuOptions::default() }, false);
        let (_, left_out) = configure_env_options(turned_off, |o| o.adapter = Some("1".into()));
        assert!(!left_out);
    }

    #[test]
    fn choose_matches_reports_agreement_with_shared_context() {
        for choice in [TensorCores::On, TensorCores::Off, TensorCores::LeftOut] {
            assert!(choose_matches(None, choice));
            assert!(!choose_matches(Some(Err(())), choice));
        }
        assert!(choose_matches(Some(Ok(true)), TensorCores::On));
        assert!(!choose_matches(Some(Ok(true)), TensorCores::Off));
        assert!(!choose_matches(Some(Ok(true)), TensorCores::LeftOut));
        assert!(!choose_matches(Some(Ok(false)), TensorCores::On));
        assert!(choose_matches(Some(Ok(false)), TensorCores::Off));
        assert!(choose_matches(Some(Ok(false)), TensorCores::LeftOut));
    }
}
