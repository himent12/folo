//! Adapter selection, device creation, [`AdapterSummary`], and the process-wide shared context.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[cfg(target_arch = "wasm32")]
use super::NO_BLOCKING;
#[cfg(not(target_arch = "wasm32"))]
use super::SHARED_INIT;
use super::{
    Capabilities, DEFAULT_FLUSH_INTERVAL, ENV_ADAPTER, ENV_FLUSH_EVERY, GpuContext, GpuOptions, Inner,
    MAX_DISPATCHES_PER_BATCH, SHARED, TENSOR_CORES_LEFT_OUT, TENSOR_CORES_NOT_REQUESTED,
    TENSOR_CORES_TURNED_OFF, env_flag,
};
use crate::error::{GpuError, Result};
#[cfg(not(target_arch = "wasm32"))]
use crate::lock_unpoison;
use crate::pool::{BufferPool, VramCounters};
use crate::profile::Profiler;

/// Adapter summary reported by `folo doctor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSummary {
    /// Index in [`GpuContext::enumerate`] order (usable as `FOLO_GPU_ADAPTER`).
    pub index: usize,
    /// Adapter name reported by the driver.
    pub name: String,
    /// PCI vendor id.
    pub vendor: u32,
    /// PCI device id.
    pub device: u32,
    /// `DiscreteGpu`, `IntegratedGpu`, `VirtualGpu`, `Cpu` or `Other`.
    pub device_type: String,
    /// Backend (`Vulkan`, `Dx12`, `Metal`, `Gl`, `BrowserWebGpu`).
    pub backend: String,
    /// Driver name.
    pub driver: String,
    /// Driver version / info string.
    pub driver_info: String,
    /// Whether `shader-f16` is supported.
    pub shader_f16: bool,
    /// Whether 16×16×16 f16 → f32 cooperative matrices are supported.
    pub tensor_cores: bool,
    /// Largest device-local heap on Vulkan in bytes, or `0` where unavailable.
    pub memory_bytes: u64,
    /// Largest buffer in bytes.
    pub max_buffer_size: u64,
    /// Largest storage buffer binding in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Workgroup storage in bytes.
    pub max_compute_workgroup_storage_size: u32,
    /// Invocations per workgroup.
    pub max_compute_invocations_per_workgroup: u32,
    /// Subgroup (warp / wave) size range.
    pub subgroup_size: (u32, u32),
}

impl AdapterSummary {
    fn new(index: usize, adapter: &wgpu::Adapter) -> Self {
        let (i, l) = (adapter.get_info(), adapter.limits());
        Self {
            index,
            name: i.name,
            vendor: i.vendor,
            device: i.device,
            device_type: format!("{:?}", i.device_type),
            backend: format!("{:?}", i.backend),
            driver: i.driver,
            driver_info: i.driver_info,
            shader_f16: adapter.features().contains(wgpu::Features::SHADER_F16),
            tensor_cores: crate::kernels::coop::adapter_supports(adapter),
            memory_bytes: device_memory(adapter),
            max_buffer_size: l.max_buffer_size,
            max_storage_buffer_binding_size: l.max_storage_buffer_binding_size,
            max_compute_workgroup_storage_size: l.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: l.max_compute_invocations_per_workgroup,
            subgroup_size: (i.subgroup_min_size, i.subgroup_max_size),
        }
    }

    /// Whether the adapter draws on the CPU, like llvmpipe and WARP. FOLO runs on it, but usually much slower than with its
    /// own CPU kernels.
    pub fn is_software(&self) -> bool {
        self.device_type == "Cpu"
    }

    /// The rule of [`crate::auto_may_use`], where `asked` gives [`GpuOptions::adapter`]. Only a software adapter needs it.
    pub(crate) fn suits_auto(&self, asked: impl FnOnce() -> Option<String>) -> bool {
        !self.is_software() || asked().is_some()
    }

    /// The text of [`crate::software_note`].
    pub(crate) fn software_note(
        &self,
        device: folo_core::Device,
        asked: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        let name = &self.name;
        (!self.suits_auto(asked))
            .then(|| format!("{device} runs on {name}, a software adapter; the CPU is usually faster"))
    }
}

fn device_memory(adapter: &wgpu::Adapter) -> u64 {
    // wgpu builds its Vulkan backend for neither the browser nor Apple systems.
    #[cfg(not(any(target_arch = "wasm32", target_vendor = "apple")))]
    // SAFETY: only reads physical device memory properties while `adapter` keeps the instance alive.
    if let Some(a) = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() } {
        let props = unsafe {
            a.shared_instance().raw_instance().get_physical_device_memory_properties(a.raw_physical_device())
        };
        const DEVICE_LOCAL: u32 = 0x1;
        return props
            .memory_heaps_as_slice()
            .iter()
            .filter(|h| h.flags.as_raw() & DEVICE_LOCAL != 0)
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
    }
    let _ = adapter;
    0
}

impl std::fmt::Display for AdapterSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let memory = match self.memory_bytes {
            0 => String::new(),
            b => format!("memory {:.1} GiB; ", b as f64 / (1u64 << 30) as f64),
        };
        let yn = |b| if b { "yes" } else { "no" };
        write!(
            f,
            "[{}] {} ({}, {}) driver {} {}; {memory}shader-f16 {}; tensor cores {}; max buffer {} MiB, storage binding \
             {} MiB, workgroup storage {} KiB, {} invocations/workgroup, subgroup {}..{}",
            self.index,
            self.name,
            self.backend,
            self.device_type,
            self.driver,
            self.driver_info,
            yn(self.shader_f16),
            yn(self.tensor_cores),
            self.max_buffer_size >> 20,
            self.max_storage_buffer_binding_size >> 20,
            self.max_compute_workgroup_storage_size >> 10,
            self.max_compute_invocations_per_workgroup,
            self.subgroup_size.0,
            self.subgroup_size.1,
        )
    }
}

fn instance(backends: wgpu::Backends) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    // Debug builds name every Vulkan object, and a crash in that call was reported on Linux: `WGPU_DEBUG=0` stops it.
    desc.flags = desc.flags.with_env();
    wgpu::Instance::new(desc)
}

fn default_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12 | wgpu::Backends::BROWSER_WEBGPU
}

// wgpu 30 enumerates Vulkan before DX12 on Windows. DX12 enumeration creates a D3D12
// device per adapter to query its capabilities. A discrete Vulkan GPU already beats
// every DX12 adapter at high performance, including a discrete one (see adapter_score).
#[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
async fn windows_adapters<A, F: Future<Output = Vec<A>>>(
    options: &GpuOptions,
    mut enumerate: impl FnMut(wgpu::Backends) -> F,
    device_type: impl Fn(&A) -> wgpu::DeviceType,
) -> Vec<A> {
    use wgpu::Backends;
    if options.adapter.is_some()
        || options.backends.is_some()
        || options.power_preference != wgpu::PowerPreference::HighPerformance
    {
        return enumerate(Backends::all()).await;
    }
    let mut adapters = enumerate(Backends::VULKAN).await;
    if !adapters.iter().any(|a| device_type(a) == wgpu::DeviceType::DiscreteGpu) {
        // Keep the full enumeration's indices and tie order without probing Vulkan twice.
        adapters.extend(enumerate(Backends::all() - Backends::VULKAN).await);
    }
    adapters
}

/// What [`pick`] goes by: the name, type and backend of an adapter.
type Candidate = (String, wgpu::DeviceType, wgpu::Backend);

fn adapter_score(&(_, device_type, backend): &Candidate, power: wgpu::PowerPreference) -> (u32, u32) {
    let ty = match (device_type, power) {
        (wgpu::DeviceType::DiscreteGpu, wgpu::PowerPreference::LowPower) => 3,
        (wgpu::DeviceType::IntegratedGpu, wgpu::PowerPreference::LowPower) => 4,
        (wgpu::DeviceType::DiscreteGpu, _) => 4,
        (wgpu::DeviceType::IntegratedGpu, _) => 3,
        (wgpu::DeviceType::VirtualGpu, _) => 2,
        (wgpu::DeviceType::Other, _) => 1,
        (wgpu::DeviceType::Cpu, _) => 0,
    };
    let backend = match backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::BrowserWebGpu => 3,
        wgpu::Backend::Dx12 => 2,
        _ => 1,
    };
    (ty, backend)
}

/// The index of the adapter that [`GpuOptions::adapter`] asks for, if there is one: an index, else the best whose name
/// contains it. Without it, the best of all, so a software adapter only when there is no other.
fn pick(adapters: &[Candidate], options: &GpuOptions) -> Option<usize> {
    let score = |i: &usize| adapter_score(&adapters[*i], options.power_preference);
    let all = 0..adapters.len();
    let Some(filter) = &options.adapter else {
        return all.max_by_key(|i| (score(i), std::cmp::Reverse(*i)));
    };
    if let Ok(i) = filter.parse::<usize>() {
        return all.contains(&i).then_some(i);
    }
    let name = filter.to_ascii_lowercase();
    all.filter(|&i| adapters[i].0.to_ascii_lowercase().contains(&name)).max_by_key(score)
}

fn tensor_cores_refusal(
    tensor_cores: Option<bool>,
    left_out: bool,
    unavailable: impl FnOnce() -> Option<String>,
    tested_on: impl FnOnce() -> bool,
) -> Option<String> {
    if tensor_cores == Some(false) {
        let why = if left_out { TENSOR_CORES_LEFT_OUT } else { TENSOR_CORES_TURNED_OFF };
        return Some(why.to_string());
    }
    if let Some(why) = unavailable() {
        return Some(format!("off: {why}"));
    }
    (tensor_cores.is_none() && !tested_on()).then(|| TENSOR_CORES_NOT_REQUESTED.to_string())
}

impl GpuContext {
    /// Lists adapters visible with `options.backends` (empty in the browser).
    pub fn enumerate(options: &GpuOptions) -> Vec<AdapterSummary> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let inst = instance(options.backends.unwrap_or_else(default_backends));
            pollster::block_on(inst.enumerate_adapters(wgpu::Backends::all()))
                .iter()
                .enumerate()
                .map(|(i, a)| AdapterSummary::new(i, a))
                .collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = options;
            Vec::new()
        }
    }

    /// Creates a context with [`GpuOptions::from_env`] (blocking; use [`Self::new_async`] in the browser).
    pub fn new() -> Result<Self> {
        let (options, left_out) = GpuOptions::from_env_with_left_out();
        Self::with_options_inner(&options, left_out)
    }

    /// Non-blocking [`GpuContext::new`].
    pub async fn new_async() -> Result<Self> {
        let (options, left_out) = GpuOptions::from_env_with_left_out();
        Self::with_options_async_inner(&options, left_out).await
    }

    /// Creates a context with [`GpuOptions::from_env`] adjusted by `configure` (blocking). Preserves the
    /// [`crate::context::TENSOR_CORES_LEFT_OUT`] status when [`crate::context::leave_out_tensor_cores`] set
    /// [`GpuOptions::tensor_cores`] and `configure` leaves it unchanged.
    pub fn from_env_with(configure: impl FnOnce(&mut GpuOptions)) -> Result<Self> {
        let (options, left_out) = GpuOptions::from_env_configured(configure);
        Self::with_options_inner(&options, left_out)
    }

    /// Process-wide shared context (blocking on native; returns the already-created context in the browser).
    pub fn shared() -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        let r = match SHARED.get() {
            Some(r) => r,
            None => {
                let _creating = lock_unpoison(&SHARED_INIT);
                SHARED.get_or_init(|| Self::new().map_err(|e| e.reason()))
            }
        };
        #[cfg(target_arch = "wasm32")]
        let r = SHARED.get().ok_or(GpuError::Unsupported(NO_BLOCKING))?;
        r.clone().map_err(GpuError::NoAdapter)
    }

    /// Non-blocking [`GpuContext::shared`].
    pub async fn shared_async() -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::shared()
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(r) = SHARED.get() {
                return r.clone().map_err(GpuError::NoAdapter);
            }
            let created = Self::new_async().await.map_err(|e| e.reason());
            SHARED.get_or_init(|| created).clone().map_err(GpuError::NoAdapter)
        }
    }

    /// Creates a context with explicit options (blocking; use [`Self::with_options_async`] in the browser).
    pub fn with_options(options: &GpuOptions) -> Result<Self> {
        Self::with_options_inner(options, false)
    }

    /// Non-blocking [`GpuContext::with_options`].
    pub async fn with_options_async(options: &GpuOptions) -> Result<Self> {
        Self::with_options_async_inner(options, false).await
    }

    pub(crate) fn with_options_inner(options: &GpuOptions, tensor_cores_left_out: bool) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            pollster::block_on(Self::with_options_async_inner(options, tensor_cores_left_out))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (options, tensor_cores_left_out);
            Err(GpuError::Unsupported(NO_BLOCKING))
        }
    }

    async fn with_options_async_inner(options: &GpuOptions, tensor_cores_left_out: bool) -> Result<Self> {
        let inst = instance(options.backends.unwrap_or_else(default_backends));
        #[cfg(windows)]
        let adapters =
            windows_adapters(options, |mask| inst.enumerate_adapters(mask), |a| a.get_info().device_type)
                .await;
        #[cfg(not(windows))]
        let adapters = inst.enumerate_adapters(wgpu::Backends::all()).await;
        let (index, adapter) = if adapters.is_empty() {
            if options.adapter.is_some() {
                return Err(GpuError::NoAdapter("adapter filter given but no adapters enumerate".into()));
            }
            let a = inst
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: options.power_preference,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
            (0, a)
        } else {
            let candidates: Vec<Candidate> = adapters
                .iter()
                .map(|a| a.get_info())
                .map(|info| (info.name, info.device_type, info.backend))
                .collect();
            let picked = pick(&candidates, options).and_then(|i| adapters.into_iter().enumerate().nth(i));
            picked.ok_or_else(|| {
                let filter = options.adapter.as_deref().unwrap_or_default();
                GpuError::NoAdapter(format!("{ENV_ADAPTER}={filter} matched no adapter"))
            })?
        };
        Self::from_adapter(index, adapter, options, tensor_cores_left_out).await
    }

    async fn from_adapter(
        index: usize,
        adapter: wgpu::Adapter,
        options: &GpuOptions,
        tensor_cores_left_out: bool,
    ) -> Result<Self> {
        let summary = AdapterSummary::new(index, &adapter);
        let limits = adapter.limits();
        let problems: Vec<&str> = [
            (limits.max_storage_buffers_per_shader_stage < 4, "fewer than 4 storage buffers per stage"),
            (limits.max_compute_workgroup_storage_size < 16 * 1024, "less than 16 KiB workgroup storage"),
            (
                limits.max_compute_invocations_per_workgroup < 256
                    || limits.max_compute_workgroup_size_x < 256,
                "fewer than 256 invocations per workgroup",
            ),
        ]
        .into_iter()
        .filter_map(|(bad, msg)| bad.then_some(msg))
        .collect();
        if !problems.is_empty() {
            return Err(GpuError::Requirements(format!("{}: {}", summary.name, problems.join(", "))));
        }
        let mut features = wgpu::Features::empty();
        if options.enable_f16 && adapter.features().contains(wgpu::Features::SHADER_F16) {
            features |= wgpu::Features::SHADER_F16;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if adapter.features().contains(wgpu::Features::SUBGROUP) {
            features |= wgpu::Features::SUBGROUP;
        }
        let cache_file = crate::pipeline_cache::wanted(&adapter, options.pipeline_cache_dir.as_deref());
        if cache_file.is_some() {
            features |= wgpu::Features::PIPELINE_CACHE;
        }
        let profile = options.profile && Profiler::supported(&adapter);
        if profile {
            features |= Profiler::features();
        }
        let refusal = tensor_cores_refusal(
            options.tensor_cores,
            tensor_cores_left_out,
            || crate::kernels::coop::unavailable_reason(&adapter, features),
            || crate::kernels::coop::tested_on(&adapter.get_info()),
        );
        let want_coop = refusal.is_none();
        let mut status = refusal.unwrap_or_default();
        // Keep the same allocation policy if the cooperative-matrix request needs a retry.
        let low_memory = env_flag(super::ENV_LOW_MEMORY);
        let request = |features, coop| {
            adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("folo-gpu"),
                required_features: features,
                required_limits: limits.clone(),
                experimental_features: if coop {
                    crate::kernels::coop::experimental_opt_in()
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                memory_hints: if low_memory {
                    wgpu::MemoryHints::MemoryUsage
                } else {
                    // `Performance` starts upload memory at one 64 MiB block, which rarely fits a gap in the window
                    // that all processes share (`staging.rs`). wgpu starts it at half the size given here.
                    wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: 8 << 20..256 << 20 }
                },
                trace: wgpu::Trace::Off,
            })
        };
        let mut coop = false;
        let (device, queue) = if want_coop {
            match request(features | crate::kernels::coop::FEATURES, true).await {
                Ok(dq) => {
                    coop = true;
                    dq
                }
                Err(e) => {
                    status = format!("off: the device refused cooperative matrices ({e})");
                    request(features, false).await.map_err(|e| GpuError::RequestDevice(e.to_string()))?
                }
            }
        } else {
            request(features, false).await.map_err(|e| GpuError::RequestDevice(e.to_string()))?
        };
        let errors: Arc<Mutex<Vec<String>>> = Arc::default();
        let oom: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let oom_error: Arc<Mutex<Option<String>>> = Arc::default();
        let (sink, oom_flag, oom_sink) = (errors.clone(), oom.clone(), oom_error.clone());
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| match e {
            wgpu::Error::OutOfMemory { source } => {
                if let Ok(mut slot) = oom_sink.lock() {
                    slot.get_or_insert_with(|| source.to_string());
                }
                oom_flag.store(true, Ordering::Release);
            }
            other => {
                if let Ok(mut v) = sink.lock() {
                    v.push(other.to_string());
                }
            }
        }));
        let lost: Arc<Mutex<super::wait::DeviceLoss>> = Arc::default();
        let flag = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            if let Ok(mut l) = flag.lock() {
                l.reason.get_or_insert_with(|| format!("{reason:?}: {msg}"));
            }
        });
        let dl = device.limits();
        let caps = Capabilities {
            shader_f16: device.features().contains(wgpu::Features::SHADER_F16),
            coop_f16: false,
            subgroups: device.features().contains(wgpu::Features::SUBGROUP),
            subgroup_size: summary.subgroup_size,
            max_buffer_size: dl.max_buffer_size,
            max_storage_buffer_binding_size: dl.max_storage_buffer_binding_size,
            max_workgroup_storage: dl.max_compute_workgroup_storage_size,
            max_workgroup_size_x: dl.max_compute_workgroup_size_x,
            max_workgroup_invocations: dl.max_compute_invocations_per_workgroup,
            max_workgroups_per_dim: dl.max_compute_workgroups_per_dimension,
            uniform_align: dl.min_uniform_buffer_offset_alignment,
            max_storage_buffers: dl.max_storage_buffers_per_shader_stage,
        };
        let profiler = profile.then(|| Mutex::new(Profiler::new(&device, &queue)));
        let pipeline_cache = cache_file
            .filter(|_| device.features().contains(wgpu::Features::PIPELINE_CACHE))
            .map(|path| crate::pipeline_cache::DiskCache::open(&device, &adapter.get_info(), path));
        let dummy = super::device_buf(&device, "folo-gpu dummy", 256, wgpu::BufferUsages::STORAGE, false);
        let vram = Arc::new(VramCounters::default());
        let soft_limit = super::env_parse::<u64>(super::ENV_VRAM_SOFT_LIMIT_MB)
            .map(|mb| mb.saturating_mul(1 << 20))
            .unwrap_or_else(|| super::default_vram_soft_limit(summary.memory_bytes));
        vram.soft_limit_bytes.store(soft_limit, Ordering::Relaxed);
        let pool = BufferPool::with_vram(2 << 30, vram.clone());
        let retired = pool.retired_flag();
        let env_flush = super::env_parse::<u32>(ENV_FLUSH_EVERY);
        let wait_spin_ns = super::env_parse::<u64>(super::ENV_WAIT_SPIN_US)
            .map_or(super::DEFAULT_WAIT_SPIN.as_nanos() as u64, |us| us.saturating_mul(1000));
        let is_discrete = adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu;
        let plan_store = super::plan::PlanStore::new(summary.memory_bytes, is_discrete);
        let ctx = Self {
            inner: Arc::new(Inner {
                adapter,
                device,
                queue,
                summary,
                caps,
                pool: Arc::new(Mutex::new(pool)),
                vram,
                retired,
                kernels: RwLock::default(),
                batch: Mutex::default(),
                errors,
                oom,
                oom_error,
                oom_alloc_lock: Mutex::new(()),
                lost,
                dummy,
                stats: Default::default(),
                tensor_cores: AtomicBool::new(false),
                tensor_cores_status: Mutex::new(status),
                experimental: coop,
                experimental_short_conv_tiles: AtomicBool::new(env_flag(
                    super::ENV_EXPERIMENTAL_SHORT_CONV_TILES,
                )),
                tracing: AtomicBool::new(false),
                trace: Mutex::default(),
                staging: Arc::default(),
                flush_every: AtomicU32::new(
                    env_flush.unwrap_or(DEFAULT_FLUSH_INTERVAL).clamp(1, MAX_DISPATCHES_PER_BATCH),
                ),
                wait_spin_ns: AtomicU64::new(wait_spin_ns),
                profiler,
                pipeline_cache,
                cache_dir: options.pipeline_cache_dir.clone(),
                precompile: Default::default(),
                plans: Mutex::new(plan_store),
                anchors: Mutex::default(),
                static_cache: Mutex::default(),
                plan_epoch: AtomicU64::new(0),
                plans_on: AtomicBool::new(!env_flag(super::ENV_NO_PLAN)),
                plan_levels: AtomicBool::new(env_flag(super::ENV_PLAN_LEVELS)),
                #[cfg(not(target_arch = "wasm32"))]
                submit_behind: AtomicBool::new(!env_flag(super::ENV_NO_SUBMIT_THREADS)),
                #[cfg(not(target_arch = "wasm32"))]
                submitter: Default::default(),
                #[cfg(test)]
                pipeline_sets: AtomicU64::new(0),
                #[cfg(test)]
                plan_room: AtomicU64::new(u64::MAX),
            }),
        };
        if env_flag(super::ENV_NO_BIND_CACHE) {
            ctx.set_bind_cache(false);
        }
        if !coop {
            return Ok(ctx);
        }
        let tested = crate::kernels::coop::self_test(&ctx);
        let mut inner = Arc::into_inner(ctx.inner).expect("the context is not shared during creation");
        match tested {
            Ok(()) => {
                inner.caps.coop_f16 = true;
                inner.tensor_cores = AtomicBool::new(true);
                inner.tensor_cores_status = Mutex::new("on".into());
                Ok(Self { inner: Arc::new(inner) })
            }
            Err(e) => {
                let adapter = inner.adapter.clone();
                drop(inner);
                let plain = GpuOptions { tensor_cores: Some(false), ..options.clone() };
                let ctx = Box::pin(Self::from_adapter(index, adapter, &plain, false)).await?;
                *ctx.inner.tensor_cores_status.lock().expect("status lock") =
                    format!("off: the tensor-core self-test failed ({e})");
                Ok(ctx)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn windows_selection_only_stops_at_an_unbeatable_vulkan_adapter() {
        use super::{GpuOptions, windows_adapters};
        use wgpu::Backends as B;
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, VirtualGpu};

        let probe = |options: &GpuOptions, devices: &[(B, wgpu::DeviceType)]| {
            let mut calls = Vec::new();
            let adapters = pollster::block_on(windows_adapters(
                options,
                |mask| {
                    calls.push(mask);
                    std::future::ready(devices.iter().copied().filter(|(b, _)| mask.contains(*b)).collect())
                },
                |a: &(B, wgpu::DeviceType)| a.1,
            ));
            (adapters, calls)
        };
        let default = GpuOptions::default();
        let devices = [
            (B::VULKAN, IntegratedGpu),
            (B::VULKAN, DiscreteGpu),
            (B::VULKAN, DiscreteGpu),
            (B::DX12, DiscreteGpu),
        ];
        assert_eq!(probe(&default, &devices), (devices[..3].to_vec(), vec![B::VULKAN]));

        let fallback =
            [(B::VULKAN, IntegratedGpu), (B::VULKAN, VirtualGpu), (B::VULKAN, Cpu), (B::DX12, DiscreteGpu)];
        for i in 0..=fallback.len() {
            let (adapters, calls) = probe(&default, &fallback[i..]);
            assert_eq!(adapters, &fallback[i..]);
            assert_eq!(calls, [B::VULKAN, B::all() - B::VULKAN]);
        }
        for options in [
            GpuOptions { adapter: Some("3".into()), ..default.clone() },
            GpuOptions { adapter: Some("name".into()), ..default.clone() },
            GpuOptions { backends: Some(B::DX12), ..default.clone() },
            GpuOptions { power_preference: wgpu::PowerPreference::LowPower, ..default },
        ] {
            assert_eq!(probe(&options, &devices), (devices.to_vec(), vec![B::all()]));
        }
    }

    fn sample() -> AdapterSummary {
        AdapterSummary {
            index: 0,
            name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            vendor: 0x10de,
            device: 0x2702,
            device_type: "DiscreteGpu".into(),
            backend: "Vulkan".into(),
            driver: "NVIDIA".into(),
            driver_info: "591.44".into(),
            shader_f16: true,
            tensor_cores: true,
            memory_bytes: 16_869_490_688,
            max_buffer_size: 1 << 32,
            max_storage_buffer_binding_size: 1 << 31,
            max_compute_workgroup_storage_size: 49_152,
            max_compute_invocations_per_workgroup: 1024,
            subgroup_size: (32, 32),
        }
    }

    #[test]
    fn auto_takes_a_software_adapter_only_by_name() {
        for (device_type, software) in [
            ("DiscreteGpu", false),
            ("IntegratedGpu", false),
            ("VirtualGpu", false),
            ("Other", false),
            ("Cpu", true),
        ] {
            let a = AdapterSummary { device_type: device_type.into(), ..sample() };
            assert_eq!(a.is_software(), software, "{device_type}");
            if software {
                assert!(!a.suits_auto(|| None));
                assert!(a.suits_auto(|| Some("0".into())) && a.suits_auto(|| Some("llvmpipe".into())));
            } else {
                assert!(a.suits_auto(|| unreachable!("a GPU needs no permission")), "{device_type}");
            }
        }
        let note = |a: &AdapterSummary, asked: Option<&str>| {
            a.software_note(folo_core::Device::Gpu(0), || asked.map(String::from))
        };
        let a = AdapterSummary { name: "llvmpipe".into(), device_type: "Cpu".into(), ..sample() };
        let text = "gpu:0 runs on llvmpipe, a software adapter; the CPU is usually faster";
        assert_eq!((note(&a, None).as_deref(), note(&a, Some("0"))), (Some(text), None));
        assert_eq!(note(&sample(), None), None);
        // As `new` writes it.
        assert_eq!(format!("{:?}", wgpu::DeviceType::Cpu), "Cpu");
    }

    #[test]
    fn a_software_adapter_is_the_last_choice() {
        use wgpu::{Backend as B, DeviceType as T};
        let software = || ("llvmpipe (LLVM 22.1.2, 256 bits)".to_string(), T::Cpu, B::Vulkan);
        let warp = || ("Microsoft Basic Render Driver".to_string(), T::Cpu, B::Dx12);
        let picked = |adapters: &[Candidate], adapter: Option<&str>| {
            pick(adapters, &GpuOptions { adapter: adapter.map(String::from), ..Default::default() })
        };
        // Any other adapter goes first, also through a backend that FOLO likes less, wherever it is in the list.
        for other in [T::DiscreteGpu, T::IntegratedGpu, T::VirtualGpu, T::Other] {
            for backend in [B::Vulkan, B::Dx12] {
                let gpu = ("Some GPU".to_string(), other, backend);
                assert_eq!(picked(&[software(), gpu.clone(), warp()], None), Some(1), "{other:?}");
                assert_eq!(picked(&[gpu.clone(), software()], None), Some(0), "{other:?}");
                // Unless the user asks for it, by index or by name.
                assert_eq!(picked(&[software(), gpu.clone()], Some("0")), Some(0));
                assert_eq!(picked(&[gpu, software()], Some("LLVMpipe")), Some(1));
            }
        }
        assert_eq!(picked(&[warp(), software(), software()], None), Some(1), "the first of the best");
        assert_eq!(picked(&[software(), software()], Some("llvm")), Some(1), "the last of equal names");
        // What matches nothing picks nothing, not another adapter.
        for wrong in ["2", "-1", "RTX"] {
            assert_eq!(picked(&[software(), warp()], Some(wrong)), None, "{wrong}");
        }
        assert_eq!(picked(&[], None), None);
    }

    #[test]
    fn an_adapter_line_names_its_memory_when_known() {
        let mut a = sample();
        assert!(a.to_string().contains("driver NVIDIA 591.44; memory 15.7 GiB; shader-f16 yes"), "{a}");
        a.memory_bytes = 0;
        assert!(!a.to_string().contains("memory"), "{a}");
    }

    #[test]
    fn tensor_cores_refusal_separates_left_out_from_turned_off_and_auto() {
        let no_probe = || -> Option<String> { panic!("must not probe adapter when explicitly off") };
        let no_driver = || -> bool { panic!("must not check driver when refusal is decided") };
        assert_eq!(
            tensor_cores_refusal(Some(false), true, no_probe, no_driver).as_deref(),
            Some(TENSOR_CORES_LEFT_OUT)
        );
        assert_eq!(
            tensor_cores_refusal(Some(false), false, no_probe, no_driver).as_deref(),
            Some(TENSOR_CORES_TURNED_OFF)
        );
        assert_eq!(
            tensor_cores_refusal(Some(true), true, || None, no_driver),
            None,
            "explicit Some(true) must not be blocked by left_out"
        );
        assert_eq!(
            tensor_cores_refusal(Some(true), false, || Some("no shader-f16".into()), no_driver).as_deref(),
            Some("off: no shader-f16")
        );
        assert_eq!(
            tensor_cores_refusal(None, false, || Some("no coop".into()), no_driver).as_deref(),
            Some("off: no coop")
        );
        assert_eq!(
            tensor_cores_refusal(None, false, || None, || false).as_deref(),
            Some(TENSOR_CORES_NOT_REQUESTED)
        );
        assert_eq!(tensor_cores_refusal(None, false, || None, || true), None);
    }
}
