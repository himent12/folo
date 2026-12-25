//! Compute device enumeration, GPU backend registration (`auto`, `cpu`, `gpu:<n>`), and precision selection.

use std::collections::HashSet;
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

fn adapter_rank(a: &AdapterSummary) -> (u8, u8) {
    let ty = match a.device_type.as_str() {
        "DiscreteGpu" => 0,
        "IntegratedGpu" => 1,
        "VirtualGpu" => 2,
        _ => 3,
    };
    (ty, u8::from(!matches!(a.backend.as_str(), "Vulkan" | "Metal")))
}

/// Physical GPU adapters in ranked, deduplicated order (ordinal `i` corresponds to `gpu:<i>`).
fn physical_gpus() -> &'static [AdapterSummary] {
    static GPUS: OnceLock<Vec<AdapterSummary>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let mut adapters: Vec<_> = GpuContext::enumerate(&GpuOptions::from_env())
            .into_iter()
            .filter(|a| a.device_type != "Cpu" && api_backend_supported(&a.backend))
            .collect();
        adapters.sort_by_key(adapter_rank);
        if folo_core::backend::backend(Device::Gpu(0)).is_ok()
            && let Ok(ctx) = GpuContext::shared()
        {
            let s = ctx.summary();
            if let Some(i) = adapters.iter().position(|a| a.name == s.name && a.backend == s.backend) {
                let active = adapters.remove(i);
                adapters.insert(0, active);
            }
        }
        let mut seen = HashSet::new();
        let mut dedup = Vec::new();
        for a in adapters {
            if seen.insert((a.vendor, a.device, a.name.clone())) {
                dedup.push(a);
            }
        }
        dedup
    })
}

/// Enumerates CPU and physical GPU devices as a serializable [`DevicesReport`].
pub(crate) fn devices_report() -> DevicesReport {
    let gpus = physical_gpus();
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
    let default_device = if gpus.is_empty() { "cpu".into() } else { "gpu:0".into() };
    DevicesReport { default_device, devices }
}

/// Ensures GPU ordinal `index` is registered in `folo-core`'s backend registry.
fn ensure_gpu_registered(index: usize) -> FfiResult<Device> {
    let dev = Device::Gpu(index);
    if folo_core::backend::backend(dev).is_ok() {
        return Ok(dev);
    }

    static GPU_REG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = GPU_REG_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner());
    if folo_core::backend::backend(dev).is_ok() {
        return Ok(dev);
    }

    if index == 0 {
        folo_gpu::init().map_err(|e| {
            FfiError::device_not_found(format!("device gpu:0 is not available: {e}; use `cpu` or `auto`"))
        })?;
        return Ok(dev);
    }

    let gpus = physical_gpus();
    let Some(summary) = gpus.get(index) else {
        let avail: Vec<String> =
            std::iter::once("cpu".to_string()).chain((0..gpus.len()).map(|i| format!("gpu:{i}"))).collect();
        return Err(FfiError::device_not_found(format!(
            "device gpu:{index} is not available; available devices: {}",
            avail.join(", ")
        )));
    };

    let mut opts = GpuOptions::from_env();
    opts.adapter = Some(summary.index.to_string());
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

    if tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }

    let device = match norm.as_str() {
        "cpu" => Device::Cpu,
        "" | "auto" => ensure_gpu_registered(0).unwrap_or(Device::Cpu),
        "gpu" | "cuda" => ensure_gpu_registered(0)?,
        other => {
            let ordinal = other
                .strip_prefix("gpu:")
                .or_else(|| other.strip_prefix("cuda:"))
                .and_then(|n| n.parse::<usize>().ok());
            match ordinal {
                Some(i) => ensure_gpu_registered(i)?,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FoloStatus;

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
}
