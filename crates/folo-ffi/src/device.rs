//! Compute device enumeration, GPU backend registration (`auto`, `cpu`, `gpu:<n>`), and precision selection.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use folo_core::Device;
use folo_gpu::{AdapterSummary, GpuContext, GpuOptions};
use folo_vision::predict::{Precision, f16_unavailable};
use serde::Serialize;

use crate::error::{FfiError, FfiResult};

/// Requested compute precision (`f32`, `f16`, or `int8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RequestedPrecision {
    #[default]
    F32,
    F16,
    Int8,
}

impl RequestedPrecision {
    pub(crate) fn parse(s: &str) -> FfiResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "half" | "float16" => Ok(Self::F16),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            other => {
                Err(FfiError::invalid_config(format!("precision must be f32, f16, or int8, got `{other}`")))
            }
        }
    }
}

/// One device entry returned by `folo_devices_json`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DeviceEntry {
    pub(crate) id: String,
    pub(crate) kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ordinal: Option<usize>,
    pub(crate) name: String,
    pub(crate) backend: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) device_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_bytes: Option<u64>,
    pub(crate) shader_f16: bool,
    pub(crate) tensor_cores: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) int8_kernel: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) int8_fast: Option<bool>,
}

/// Top-level JSON response of `folo_devices_json`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DevicesReport {
    pub(crate) default_device: String,
    pub(crate) devices: Vec<DeviceEntry>,
}

fn api_backend_supported(name: &str) -> bool {
    matches!(name, "Vulkan" | "Dx12" | "Metal")
}

fn backend_rank(backend: &str) -> u8 {
    match backend {
        "Vulkan" | "Metal" => 0,
        "Dx12" => 1,
        _ => 2,
    }
}

fn adapter_rank(a: &AdapterSummary) -> (u8, u8, usize) {
    let ty = match a.device_type.as_str() {
        "DiscreteGpu" => 0,
        "IntegratedGpu" => 1,
        "VirtualGpu" => 2,
        _ => 3,
    };
    (ty, backend_rank(&a.backend), a.index)
}

/// Deduplicates multiple API backends per physical GPU model while preserving identical multi-GPU cards,
/// then orders the preferred `gpu:0` adapter (honoring an already-active `gpu:0` or `FOLO_GPU_ADAPTER`)
/// at ordinal `0` so enumeration and registration share one consistent adapter-to-ID mapping.
pub(crate) fn rank_and_dedup_gpus(
    raw: Vec<AdapterSummary>,
    active_gpu0: Option<&AdapterSummary>,
    adapter_filter: Option<&str>,
) -> Vec<AdapterSummary> {
    let mut physical: Vec<AdapterSummary> =
        raw.into_iter().filter(|a| a.device_type != "Cpu" && api_backend_supported(&a.backend)).collect();

    // Find the best backend available for each (vendor, device, name) hardware model.
    // If an active gpu:0 or numeric adapter filter explicitly picks a specific backend for that model,
    // prefer that backend so it stays representable without duplicate backend views.
    let mut best_backend: HashMap<(u32, u32, String), String> = HashMap::new();
    for a in &physical {
        let key = (a.vendor, a.device, a.name.clone());
        match best_backend.get(&key) {
            Some(cur) if backend_rank(cur) <= backend_rank(&a.backend) => {}
            _ => {
                best_backend.insert(key, a.backend.clone());
            }
        }
    }

    // If an active gpu:0 context already exists or numeric filter points to a specific adapter index,
    // ensure its backend is chosen for its hardware model.
    if let Some(active) = active_gpu0
        && active.device_type != "Cpu"
        && api_backend_supported(&active.backend)
    {
        best_backend.insert((active.vendor, active.device, active.name.clone()), active.backend.clone());
    } else if let Some(filter) = adapter_filter.map(str::trim).filter(|s| !s.is_empty())
        && let Ok(idx) = filter.parse::<usize>()
        && let Some(target) = physical.iter().find(|a| a.index == idx)
    {
        best_backend.insert((target.vendor, target.device, target.name.clone()), target.backend.clone());
    }

    // Keep ALL physical cards that match their model's chosen backend (preserving identical multi-GPUs!).
    physical
        .retain(|a| best_backend.get(&(a.vendor, a.device, a.name.clone())).is_some_and(|b| b == &a.backend));
    physical.sort_by_key(adapter_rank);

    // Move the active gpu:0 (or FOLO_GPU_ADAPTER match) to ordinal 0 so gpu:0 matches folo_gpu::init().
    let primary_pos = if let Some(active) = active_gpu0 {
        physical
            .iter()
            .position(|a| a.index == active.index)
            .or_else(|| physical.iter().position(|a| a.name == active.name && a.backend == active.backend))
    } else if let Some(filter) = adapter_filter.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(idx) = filter.parse::<usize>() {
            physical.iter().position(|a| a.index == idx)
        } else {
            let f = filter.to_ascii_lowercase();
            // Match `folo_gpu::GpuContext::with_options_async`, which uses `Iterator::max_by_key` on
            // `(device_type_score, backend_score)` and therefore breaks ties toward the LAST matching index.
            physical
                .iter()
                .enumerate()
                .filter(|(_, a)| a.name.to_ascii_lowercase().contains(&f))
                .min_by_key(|(_, a)| {
                    let (ty, backend, idx) = adapter_rank(a);
                    (ty, backend, std::cmp::Reverse(idx))
                })
                .map(|(pos, _)| pos)
        }
    } else {
        None
    };

    if let Some(pos) = primary_pos
        && pos > 0
    {
        let chosen = physical.remove(pos);
        physical.insert(0, chosen);
    }

    physical
}

/// Canonical physical GPUs in ordinal order (`gpu:0`, `gpu:1`, ...), shared by enumeration and registration.
fn canonical_gpus() -> &'static [AdapterSummary] {
    static GPUS: OnceLock<Vec<AdapterSummary>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let env_opts = GpuOptions::from_env();
        let raw = GpuContext::enumerate(&env_opts);
        let active_ctx = folo_core::backend::backend(Device::Gpu(0))
            .ok()
            .and_then(|_| folo_gpu::context_for(Device::Gpu(0)));
        let active_summary = active_ctx.as_ref().map(|c| c.summary());
        rank_and_dedup_gpus(raw, active_summary, env_opts.adapter.as_deref())
    })
}

/// Enumerates CPU and physical GPU devices as a serializable [`DevicesReport`].
pub(crate) fn devices_report() -> DevicesReport {
    let gpus = canonical_gpus();
    let mut devices = Vec::with_capacity(1 + gpus.len());
    devices.push(DeviceEntry {
        id: "cpu".into(),
        kind: "cpu",
        ordinal: None,
        name: "CPU".into(),
        backend: "cpu".into(),
        device_type: None,
        memory_bytes: None,
        shader_f16: false,
        tensor_cores: false,
        int8_kernel: Some(folo_core::cpu::q8::kernel_name().into()),
        int8_fast: Some(folo_core::cpu::q8::uses_vnni()),
    });
    for (ordinal, a) in gpus.iter().enumerate() {
        devices.push(DeviceEntry {
            id: format!("gpu:{ordinal}"),
            kind: "gpu",
            ordinal: Some(ordinal),
            name: a.name.clone(),
            backend: a.backend.to_ascii_lowercase(),
            device_type: Some(a.device_type.clone()),
            memory_bytes: (a.memory_bytes > 0).then_some(a.memory_bytes),
            shader_f16: a.shader_f16,
            tensor_cores: a.tensor_cores,
            int8_kernel: None,
            int8_fast: None,
        });
    }
    let default_device = if !gpus.is_empty() { "gpu:0".into() } else { "cpu".into() };
    DevicesReport { default_device, devices }
}

/// Ensures GPU ordinal `index` is registered in `folo-core`'s backend registry using [`canonical_gpus`].
fn ensure_gpu_registered(index: usize, tensor_cores: bool) -> FfiResult<Device> {
    let dev = Device::Gpu(index);
    if folo_core::backend::backend(dev).is_ok() {
        return Ok(dev);
    }

    static GPU_REG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = GPU_REG_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner());
    if folo_core::backend::backend(dev).is_ok() {
        return Ok(dev);
    }

    let gpus = canonical_gpus();
    let Some(summary) = gpus.get(index) else {
        let avail: Vec<String> =
            std::iter::once("cpu".to_string()).chain((0..gpus.len()).map(|i| format!("gpu:{i}"))).collect();
        return Err(FfiError::device_not_found(format!(
            "device gpu:{index} is not available; available devices: {}",
            avail.join(", ")
        )));
    };

    if index == 0 {
        if tensor_cores {
            folo_gpu::context::request_tensor_cores();
        }
        folo_gpu::init().map_err(|e| {
            FfiError::device_not_found(format!("device gpu:0 is not available: {e}; use `cpu` or `auto`"))
        })?;
        return Ok(dev);
    }

    // For index >= 1, keep tensor_cores local to this adapter's GpuOptions without mutating global state.
    let mut opts = GpuOptions::from_env();
    opts.adapter = Some(summary.index.to_string());
    opts.tensor_cores |= tensor_cores;
    let ctx = GpuContext::with_options(&opts).map_err(|e| {
        FfiError::device_not_found(format!("cannot initialize gpu:{index} ({}): {e}", summary.name))
    })?;
    folo_gpu::register(ctx, dev)
        .map_err(|e| FfiError::internal(format!("failed to register gpu:{index}: {e}")))?;
    Ok(dev)
}

/// Resolved target device and floating precision (or CPU int8).
pub(crate) struct ResolvedTarget {
    pub(crate) device: Device,
    pub(crate) precision: Precision,
    pub(crate) int8: bool,
    pub(crate) precision_fallback: Option<String>,
}

/// Resolves `device` (`auto`, `cpu`, `gpu`, `gpu:<n>`, `cuda`, `cuda:<n>`) and `precision` (`f32`, `f16`, `int8`).
pub(crate) fn resolve_target(
    device_spec: &str,
    precision: RequestedPrecision,
    tensor_cores: bool,
) -> FfiResult<ResolvedTarget> {
    let norm = device_spec.trim().to_ascii_lowercase();
    if precision == RequestedPrecision::Int8 {
        if !matches!(norm.as_str(), "" | "auto" | "cpu") {
            return Err(FfiError::invalid_config(format!(
                "precision `int8` runs on the CPU, not device `{device_spec}`; pass device `cpu` or `auto`"
            )));
        }
        return Ok(ResolvedTarget {
            device: Device::Cpu,
            precision: Precision::F32,
            int8: true,
            precision_fallback: None,
        });
    }

    let device = match norm.as_str() {
        "cpu" => Device::Cpu,
        "" | "auto" => {
            if folo_core::backend::backend(Device::Gpu(0)).is_ok() {
                Device::Gpu(0)
            } else if canonical_gpus().is_empty() {
                Device::Cpu
            } else {
                ensure_gpu_registered(0, tensor_cores).unwrap_or(Device::Cpu)
            }
        }
        "gpu" | "cuda" => ensure_gpu_registered(0, tensor_cores)?,
        other => {
            let ordinal = other
                .strip_prefix("gpu:")
                .or_else(|| other.strip_prefix("cuda:"))
                .and_then(|n| n.parse::<usize>().ok());
            match ordinal {
                Some(i) => ensure_gpu_registered(i, tensor_cores)?,
                None => {
                    return Err(FfiError::invalid_config(format!(
                        "device must be auto, cpu, gpu, or gpu:<n>, got `{device_spec}`"
                    )));
                }
            }
        }
    };

    let (eff_precision, precision_fallback) = match precision {
        RequestedPrecision::F32 => (Precision::F32, None),
        RequestedPrecision::F16 => match f16_unavailable(device) {
            Some(why) => (Precision::F32, Some(why)),
            None => (Precision::F16, None),
        },
        RequestedPrecision::Int8 => unreachable!("handled above"),
    };

    Ok(ResolvedTarget { device, precision: eff_precision, int8: false, precision_fallback })
}

/// Human-readable GPU adapter name for `device`, if running on a GPU.
pub(crate) fn adapter_name(device: Device) -> Option<String> {
    (!device.is_cpu()).then(|| folo_gpu::context_for(device).map(|ctx| ctx.summary().name.clone())).flatten()
}

/// Active tensor-core state and human-readable status for `device`.
pub(crate) fn tensor_core_info(device: Device) -> (bool, Option<String>) {
    if device.is_cpu() {
        return (false, None);
    }
    match folo_gpu::context_for(device) {
        Some(ctx) => (ctx.tensor_cores(), Some(ctx.tensor_cores_status())),
        None => (false, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FoloStatus;

    fn mock_adapter(
        index: usize,
        vendor: u32,
        device: u32,
        name: &str,
        device_type: &str,
        backend: &str,
    ) -> AdapterSummary {
        AdapterSummary {
            index,
            name: name.into(),
            vendor,
            device,
            device_type: device_type.into(),
            backend: backend.into(),
            driver: String::new(),
            driver_info: String::new(),
            shader_f16: true,
            tensor_cores: false,
            memory_bytes: 0,
            max_buffer_size: 0,
            max_storage_buffer_binding_size: 0,
            max_compute_workgroup_storage_size: 0,
            max_compute_invocations_per_workgroup: 0,
            subgroup_size: (32, 32),
        }
    }

    #[test]
    fn resolves_cpu_and_rejects_bad_device_and_precision_combos() {
        let target = resolve_target("cpu", RequestedPrecision::F32, false).unwrap();
        assert_eq!(target.device, Device::Cpu);
        assert_eq!(target.precision, Precision::F32);
        assert!(!target.int8);
        assert!(target.precision_fallback.is_none());

        let f16_cpu = resolve_target("cpu", RequestedPrecision::F16, false).unwrap();
        assert_eq!(f16_cpu.device, Device::Cpu);
        assert_eq!(f16_cpu.precision, Precision::F32);
        assert!(f16_cpu.precision_fallback.is_some());

        let int8_cpu = resolve_target("auto", RequestedPrecision::Int8, false).unwrap();
        assert_eq!(int8_cpu.device, Device::Cpu);
        assert!(int8_cpu.int8);

        let err = resolve_target("gpu:0", RequestedPrecision::Int8, false).err().unwrap();
        assert_eq!(err.status, FoloStatus::InvalidConfig);

        let err = resolve_target("tpu:0", RequestedPrecision::F32, false).err().unwrap();
        assert_eq!(err.status, FoloStatus::InvalidConfig);

        let err = resolve_target("gpu:9999", RequestedPrecision::F32, false).err().unwrap();
        assert_eq!(err.status, FoloStatus::DeviceNotFound);

        let err = RequestedPrecision::parse("bf16").unwrap_err();
        assert_eq!(err.status, FoloStatus::InvalidConfig);
    }

    #[test]
    fn rank_and_dedup_preserves_identical_multi_gpus_filters_cpu_and_honors_adapter_filter() {
        // Two identical RTX 4090 cards each visible on both Vulkan and Dx12, plus a software CPU adapter.
        let raw = vec![
            mock_adapter(0, 0x10de, 0x2684, "RTX 4090", "DiscreteGpu", "Vulkan"),
            mock_adapter(1, 0x10de, 0x2684, "RTX 4090", "DiscreteGpu", "Vulkan"),
            mock_adapter(2, 0x10de, 0x2684, "RTX 4090", "DiscreteGpu", "Dx12"),
            mock_adapter(3, 0x10de, 0x2684, "RTX 4090", "DiscreteGpu", "Dx12"),
            mock_adapter(4, 0x8086, 0x1234, "Intel UHD", "IntegratedGpu", "Vulkan"),
            mock_adapter(5, 0x1414, 0x008c, "Microsoft Basic Render Driver", "Cpu", "Dx12"),
        ];

        // Default ordering: both identical RTX 4090 Vulkan cards preserved, then Intel UHD; Dx12 views & Cpu dropped.
        let ranked = rank_and_dedup_gpus(raw.clone(), None, None);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked.iter().map(|a| a.index).collect::<Vec<_>>(), vec![0, 1, 4]);

        // FOLO_GPU_ADAPTER by substring ("intel") promotes Intel UHD to ordinal 0 without aliasing!
        let by_name = rank_and_dedup_gpus(raw.clone(), None, Some("intel"));
        assert_eq!(by_name.iter().map(|a| a.index).collect::<Vec<_>>(), vec![4, 0, 1]);

        // Ambiguous substring ("rtx") matching two identical cards breaks ties toward the last matching index
        // (`index 1`), matching `folo_gpu`'s `max_by_key` selection so `gpu:0` and `gpu:1` stay disjoint.
        let by_tied_name = rank_and_dedup_gpus(raw.clone(), None, Some("rtx"));
        assert_eq!(by_tied_name.iter().map(|a| a.index).collect::<Vec<_>>(), vec![1, 0, 4]);

        // FOLO_GPU_ADAPTER by numeric index ("1") promotes the 2nd RTX 4090 to ordinal 0 while keeping card 0 at ordinal 1!
        let by_idx = rank_and_dedup_gpus(raw.clone(), None, Some("1"));
        assert_eq!(by_idx.iter().map(|a| a.index).collect::<Vec<_>>(), vec![1, 0, 4]);

        // Software-only host produces empty physical GPU list (so `auto` chooses native CPU).
        let sw_only = vec![mock_adapter(0, 0x1414, 0x008c, "WARP", "Cpu", "Dx12")];
        assert!(rank_and_dedup_gpus(sw_only, None, None).is_empty());
    }
}
