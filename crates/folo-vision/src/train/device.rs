//! The devices a run can use: placing a model ([`place_model`], [`can_place`]), mixed-precision checks
//! ([`amp_support`]), and recognising and explaining a lost GPU.

use std::path::Path;

use folo_core::Device;

use crate::error::{Error, Result};
use crate::model::{Detector, FoloModel};

/// Whether a run on `device` can use mixed precision (`amp`), switching tensor cores on if disabled.
pub fn amp_support(device: Device) -> Result<()> {
    amp_check(device, true)
}

/// [`amp_support`]'s answer without switching anything on.
pub fn amp_available(device: Device) -> Result<()> {
    amp_check(device, false)
}

fn amp_check(device: Device, activate: bool) -> Result<()> {
    let why = if device.is_cpu() {
        "the run is on the CPU".to_string()
    } else {
        match folo_gpu::context_for(device) {
            None => format!("{device} has no folo-gpu context"),
            Some(ctx) if ctx.can_enable_tensor_cores() && (!activate || ctx.set_tensor_cores(true)) => {
                return Ok(());
            }
            Some(ctx) => format!("{device} has tensor cores {}", ctx.tensor_cores_status()),
        }
    };
    Err(amp_not_supported(&why))
}

/// The `not_supported` error [`amp_support`] returns, naming `why`.
pub fn amp_not_supported(why: &str) -> Error {
    Error::NotSupported(format!(
        "mixed-precision training (amp) needs a GPU with tensor cores (f16 cooperative matrices): {why}; train \
         without amp (f32), or on such a GPU (`folo train --amp` asks for them; start `folo serve` or `folo mcp` with \
         `--tensor-cores`)"
    ))
}

fn place_on<M>(
    mut model: M,
    device: Device,
    move_fn: impl FnOnce(&mut M, Device) -> folo_nn::Result<()>,
) -> Result<M> {
    can_place(device)?;
    if !device.is_cpu() {
        move_fn(&mut model, device)?;
    }
    Ok(model)
}
/// Put a freshly built (CPU) [`FoloModel`] on `device`.
pub fn place_model(model: FoloModel, device: Device) -> Result<FoloModel> {
    place_on(model, device, FoloModel::to_device)
}
pub(super) fn place_detector(model: Detector, device: Device) -> Result<Detector> {
    place_on(model, device, Detector::to_device)
}
/// Whether [`place_model`] can put a model on `device`.
pub fn can_place(device: Device) -> Result<()> {
    if device.is_cpu() || folo_core::backend::backend(device).is_ok() {
        Ok(())
    } else {
        Err(device_not_found(device))
    }
}

/// The device of `auto`: the registered `gpu:0`, else the CPU. A software adapter is no reason to leave the CPU unless
/// `FOLO_GPU_ADAPTER` asks for it ([`folo_gpu::auto_may_use`]).
pub(crate) fn auto_device() -> Device {
    let gpu = Device::Gpu(0);
    let usable = folo_core::backend::backend(gpu).is_ok() && folo_gpu::auto_may_use(gpu);
    if usable { gpu } else { Device::Cpu }
}

/// Whether `spec` asks for all discovered local hardware GPUs (`gpu:all` / `cuda:all`).
pub fn is_all_gpus_spec(spec: &str) -> bool {
    matches!(spec.trim().to_ascii_lowercase().as_str(), "gpu:all" | "cuda:all")
}

fn adapter_type_rank(device_type: &str) -> u32 {
    match device_type {
        "DiscreteGpu" => 4,
        "IntegratedGpu" => 3,
        "VirtualGpu" => 2,
        "Other" => 1,
        _ => 0,
    }
}

fn adapter_backend_rank(backend: &str) -> u32 {
    match backend {
        "Vulkan" | "Metal" | "BrowserWebGpu" => 3,
        "Dx12" => 2,
        _ => 1,
    }
}

/// Filters enumerated wgpu adapters to physical (non-CPU) GPUs, keeping the highest-ranked
/// backend for each distinct `(vendor, device, name, device_type)` card signature and ordering
/// best-first (`DiscreteGpu` > `IntegratedGpu` > `VirtualGpu`, then `Vulkan`/`Metal` > `Dx12`,
/// then enumeration index). A card's position in the list is its `gpu:<n>` ordinal.
///
/// `adapter_filter` is `FOLO_GPU_ADAPTER` ([`folo_gpu::GpuOptions::adapter`], an enumeration index or a
/// name substring): the hardware adapter it picks moves to ordinal `0` on the backend it names, and the
/// others keep their order. Ordinal `0` is therefore always the card [`folo_gpu::init`] opens, as in
/// `folo serve` and `folo-ffi`.
///
/// Deduplicating per card signature eliminates cross-backend duplicates of the same physical GPU
/// (e.g. Vulkan + DX12 on Windows) while preserving both multiple identical cards on the same
/// backend (e.g. 4× or 8× identical Vulkan GPUs) and distinct cards exposed only through another
/// backend (e.g. a DX12-only discrete GPU alongside a Vulkan+DX12 discrete GPU).
pub fn select_hardware_adapters(
    adapters: &[folo_gpu::AdapterSummary],
    adapter_filter: Option<&str>,
) -> Vec<folo_gpu::AdapterSummary> {
    type CardKey<'a> = (u32, u32, &'a str, &'a str);
    type BestBackend<'a> = (u32, usize, &'a str);
    let mut best_backend_for_card: std::collections::BTreeMap<CardKey<'_>, BestBackend<'_>> =
        std::collections::BTreeMap::new();
    for a in adapters.iter().filter(|a| a.device_type != "Cpu") {
        let key = (a.vendor, a.device, a.name.as_str(), a.device_type.as_str());
        let rank = adapter_backend_rank(&a.backend);
        best_backend_for_card
            .entry(key)
            .and_modify(|cur| {
                if rank > cur.0 || (rank == cur.0 && a.index < cur.1) {
                    *cur = (rank, a.index, a.backend.as_str());
                }
            })
            .or_insert((rank, a.index, a.backend.as_str()));
    }
    let preferred = preferred_adapter(adapters, adapter_filter);
    if let Some(p) = preferred {
        let key = (p.vendor, p.device, p.name.as_str(), p.device_type.as_str());
        best_backend_for_card.insert(key, (adapter_backend_rank(&p.backend), p.index, p.backend.as_str()));
    }
    let mut selected: Vec<folo_gpu::AdapterSummary> = adapters
        .iter()
        .filter(|a| {
            a.device_type != "Cpu"
                && best_backend_for_card
                    .get(&(a.vendor, a.device, a.name.as_str(), a.device_type.as_str()))
                    .is_some_and(|(_, _, backend)| *backend == a.backend.as_str())
        })
        .cloned()
        .collect();
    selected.sort_by_key(|a| {
        (
            preferred.is_none_or(|p| p.index != a.index),
            std::cmp::Reverse(adapter_type_rank(&a.device_type)),
            std::cmp::Reverse(adapter_backend_rank(&a.backend)),
            a.index,
        )
    });
    selected
}

/// The hardware adapter `filter` picks, by the rules of [`folo_gpu::GpuContext::with_options`]: an index
/// into the enumeration, else the best name match (the last one of equals).
fn preferred_adapter<'a>(
    adapters: &'a [folo_gpu::AdapterSummary],
    filter: Option<&str>,
) -> Option<&'a folo_gpu::AdapterSummary> {
    let filter = filter.map(str::trim).filter(|f| !f.is_empty())?;
    let mut hardware = adapters.iter().filter(|a| a.device_type != "Cpu");
    if let Ok(index) = filter.parse::<usize>() {
        return hardware.find(|a| a.index == index);
    }
    let name = filter.to_ascii_lowercase();
    hardware
        .filter(|a| a.name.to_ascii_lowercase().contains(&name))
        .max_by_key(|a| (adapter_type_rank(&a.device_type), adapter_backend_rank(&a.backend)))
}

/// Selects hardware GPUs for `--device gpu:all` with their ordinals in [`select_hardware_adapters`]:
/// keeps only the top hardware tier present (for example all discrete GPUs, skipping a slow integrated
/// GPU alongside discrete cards, even one `adapter_filter` moved to ordinal `0`).
pub fn select_all_hardware_adapters(
    adapters: &[folo_gpu::AdapterSummary],
    adapter_filter: Option<&str>,
) -> Vec<(usize, folo_gpu::AdapterSummary)> {
    let selected = select_hardware_adapters(adapters, adapter_filter);
    let top = selected.iter().map(|a| adapter_type_rank(&a.device_type)).max();
    selected.into_iter().enumerate().filter(|(_, a)| Some(adapter_type_rank(&a.device_type)) == top).collect()
}

/// Discovers the physical (non-CPU) local GPUs in `gpu:<n>` order, each on its best backend, via
/// [`folo_gpu::GpuContext::enumerate`] and `FOLO_GPU_ADAPTER` ([`select_hardware_adapters`]).
pub fn discover_hardware_adapters() -> Vec<folo_gpu::AdapterSummary> {
    let opts = folo_gpu::GpuOptions::from_env();
    select_hardware_adapters(&folo_gpu::GpuContext::enumerate(&opts), opts.adapter.as_deref())
}

/// Discovers the homogeneous top-tier local hardware GPUs targeted by `--device gpu:all`, with their
/// `gpu:<n>` ordinals.
pub fn discover_all_hardware_adapters() -> Vec<(usize, folo_gpu::AdapterSummary)> {
    let opts = folo_gpu::GpuOptions::from_env();
    select_all_hardware_adapters(&folo_gpu::GpuContext::enumerate(&opts), opts.adapter.as_deref())
}

/// Parses a single- or multi-device training specification into an ordered list of [`Device`]s.
///
/// Accepted forms:
/// - Single devices (unchanged): `""` / `"auto"`, `"cpu"`, `"gpu"` / `"cuda"`, `"gpu:<n>"` / `"cuda:<n>"`.
/// - Multi-GPU lists: `"gpu:0,1"`, `"gpu:0,1,2,3"`, `"cuda:0,1"`, or `"gpu:0,gpu:1"`.
/// - All local hardware GPUs: `"gpu:all"` / `"cuda:all"`.
///
/// Rejects duplicates (`"gpu:0,0"`), mixed CPU/GPU lists (`"cpu,gpu:0"`), empty entries, invalid syntax,
/// and lists exceeding [`folo_api::MAX_SWARM_SIZE`] with [`Error::Config`]. Does not require GPU backends
/// to be registered yet; use [`resolve_devices`] to verify every GPU is registered and usable.
pub fn parse_device_list(spec: &str) -> Result<Vec<Device>> {
    if is_all_gpus_spec(spec) {
        let discovered = discover_all_hardware_adapters();
        if !discovered.is_empty() {
            parse_device_list_for(spec, discovered.len())?; // At most MAX_SWARM_SIZE.
            return Ok(discovered.into_iter().map(|(ordinal, _)| Device::Gpu(ordinal)).collect());
        }
        // Honor already-registered GPU backends (e.g. software GPU test adapters) when hardware
        // discovery returns none.
        let registered: Vec<Device> =
            folo_core::backend::available_devices().into_iter().filter(|d| !d.is_cpu()).collect();
        if !registered.is_empty() {
            let max = folo_api::MAX_SWARM_SIZE as usize;
            config_error_if!(
                registered.len() > max,
                "local multi-GPU swarm supports at most {max} GPUs, found {} in `{spec}`; select up to {max} explicitly (e.g. --device gpu:0,1,...)",
                registered.len()
            );
            return Ok(registered);
        }
        return Err(device_not_found(Device::Gpu(0)));
    }
    parse_device_list_for(spec, 0)
}

/// Like [`parse_device_list`], resolving `"gpu:all"` / `"cuda:all"` against an explicit `discovered_gpus`
/// count for deterministic testing on single-GPU or CPU-only machines.
pub fn parse_device_list_for(spec: &str, discovered_gpus: usize) -> Result<Vec<Device>> {
    let trimmed = spec.trim();
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "cpu" => return Ok(vec![Device::Cpu]),
        "auto" | "" => return Ok(vec![auto_device()]),
        "gpu" | "cuda" => return Ok(vec![Device::Gpu(0)]),
        "gpu:all" | "cuda:all" => {
            if discovered_gpus == 0 {
                return Err(device_not_found(Device::Gpu(0)));
            }
            let max = folo_api::MAX_SWARM_SIZE as usize;
            config_error_if!(
                discovered_gpus > max,
                "local multi-GPU swarm supports at most {max} GPUs, discovered {discovered_gpus} for `{spec}`; select up to {max} explicitly (e.g. --device gpu:0,1,...)"
            );
            return Ok((0..discovered_gpus).map(Device::Gpu).collect());
        }
        _ => {}
    }

    let invalid = || {
        Error::Config(format!("device must be auto, cpu, gpu:<n>, gpu:<n>,<m>,... or gpu:all, got `{spec}`"))
    };

    // Single `gpu:<n>` / `cuda:<n>` without commas.
    if !lower.contains(',') {
        return match lower
            .strip_prefix("gpu:")
            .or_else(|| lower.strip_prefix("cuda:"))
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(i) => Ok(vec![Device::Gpu(i)]),
            None => Err(invalid()),
        };
    }

    // Comma-separated list: either shorthand `gpu:0,1,2` / `cuda:0,1` or explicit `gpu:0,gpu:1`.
    let parts: Vec<&str> = lower.split(',').collect();
    if parts.iter().any(|p| p.trim().is_empty()) {
        return Err(Error::Config(format!("empty device entry in `{spec}`")));
    }

    let mut devices = Vec::with_capacity(parts.len());
    let mut seen_gpu = false;
    let mut shorthand_gpu = false;
    for (idx, raw) in parts.iter().enumerate() {
        let token = raw.trim();
        if token == "cpu" || token == "auto" {
            return Err(Error::Config(format!(
                "cannot combine `{token}` in multi-device list `{spec}`; pass only GPU ordinals (e.g. `gpu:0,1`) or `gpu:all`"
            )));
        }
        if matches!(token, "all" | "gpu:all" | "cuda:all") {
            return Err(Error::Config(format!(
                "`gpu:all` cannot be combined with other devices in `{spec}`"
            )));
        }
        let ordinal = if let Some(rest) = token.strip_prefix("gpu:").or_else(|| token.strip_prefix("cuda:")) {
            if idx == 0 {
                shorthand_gpu = true;
            }
            seen_gpu = true;
            rest.parse::<usize>().map_err(|_| invalid())?
        } else if idx > 0 && shorthand_gpu {
            token.parse::<usize>().map_err(|_| invalid())?
        } else {
            return Err(invalid());
        };
        let dev = Device::Gpu(ordinal);
        if devices.contains(&dev) {
            return Err(Error::Config(format!("duplicate device {dev} in `{spec}`")));
        }
        devices.push(dev);
    }

    if !seen_gpu || devices.is_empty() {
        return Err(invalid());
    }
    let max = folo_api::MAX_SWARM_SIZE as usize;
    config_error_if!(
        devices.len() > max,
        "local multi-GPU swarm supports at most {max} GPUs, got {} in `{spec}`",
        devices.len()
    );
    Ok(devices)
}

/// Parses `spec` with [`parse_device_list`] and verifies every selected GPU backend is registered.
pub fn resolve_devices(spec: &str) -> Result<Vec<Device>> {
    let devices = parse_device_list(spec)?;
    for &dev in &devices {
        if !dev.is_cpu() && folo_core::backend::backend(dev).is_err() {
            return Err(device_not_found(dev));
        }
    }
    Ok(devices)
}

/// Formats a non-empty device list back into canonical CLI form (`"cpu"`, `"gpu:0"`, `"gpu:0,1,2"`).
pub fn format_device_list(devices: &[Device]) -> String {
    match devices {
        [] => String::new(),
        [only] => only.to_string(),
        many if many.iter().all(|d| !d.is_cpu()) => {
            let ordinals: Vec<String> = many
                .iter()
                .map(|d| match d {
                    Device::Gpu(i) => i.to_string(),
                    Device::Cpu => unreachable!(),
                })
                .collect();
            format!("gpu:{}", ordinals.join(","))
        }
        many => many.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
    }
}
pub(crate) fn device_not_found(device: Device) -> Error {
    let have: Vec<String> = folo_core::backend::available_devices().iter().map(|d| d.to_string()).collect();
    let why = if have.len() > 1 { "this machine has no such GPU" } else { "no usable GPU adapter was found" };
    Error::DeviceNotFound(format!(
        "device {device} is not available: {why}; FOLO can use {}",
        have.join(", ")
    ))
}
pub(super) fn device_lost(e: &Error) -> bool {
    matches!(e, Error::Core(c) | Error::Nn(folo_nn::Error::Core(c)) if folo_gpu::is_device_lost(c))
}
pub(super) const LOSS_CAUSE_CHARS: usize = 120;
pub(super) const LOG_MESSAGE_CHARS: usize = 120;
pub(super) const SEE_LOG: &str = " (the whole command to resume with is in the run's log)";
/// How to continue a failed run from `last`, its newest checkpoint and that checkpoint's epoch.
pub(super) fn resume_advice(last: Option<(&Path, u32)>) -> String {
    match last {
        Some((p, n)) => folo_api::json::cli_command(
            &format!("resume from the state after epoch {n} with `folo train --resume {{checkpoint}}`"),
            &[("checkpoint", p)],
        ),
        None => "no checkpoint was written yet: start the run again".into(),
    }
}
pub(super) fn device_loss_message(e: &Error, last: Option<(&Path, u32)>) -> String {
    let cause = folo_api::codes::cap(&e.to_string(), LOSS_CAUSE_CHARS);
    format!("the GPU device was lost ({cause}); {}", resume_advice(last))
}
pub(super) fn failure_report(e: &Error, lost: bool) -> (String, String) {
    let code = e.code();
    if !lost {
        let summary = e.summary();
        return (
            format!("run failed ({code}): {}", folo_api::codes::cap(&summary, LOG_MESSAGE_CHARS)),
            summary,
        );
    }
    let (whole, max) = (e.to_string(), folo_api::codes::MAX_MESSAGE_CHARS);
    let status = if whole.chars().count() <= max {
        whole.clone()
    } else {
        format!("{}{SEE_LOG}", folo_api::codes::cap(&whole, max - SEE_LOG.chars().count() - 1))
    };
    (format!("run failed ({code}): {whole}"), status)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_adapter(index: usize, name: &str, device_type: &str, backend: &str) -> folo_gpu::AdapterSummary {
        folo_gpu::AdapterSummary {
            index,
            name: name.into(),
            vendor: 0x10de,
            device: 0x2684,
            device_type: device_type.into(),
            backend: backend.into(),
            driver: "NVIDIA".into(),
            driver_info: "580".into(),
            shader_f16: true,
            tensor_cores: true,
            memory_bytes: 24 << 30,
            max_buffer_size: 4 << 30,
            max_storage_buffer_binding_size: 2 << 30,
            max_compute_workgroup_storage_size: 49_152,
            max_compute_invocations_per_workgroup: 1024,
            subgroup_size: (32, 32),
        }
    }

    #[test]
    fn parse_device_list_handles_single_multi_all_and_rejects_invalid() {
        assert_eq!(parse_device_list("cpu").unwrap(), vec![Device::Cpu]);
        assert_eq!(parse_device_list(" CPU ").unwrap(), vec![Device::Cpu]);
        assert_eq!(parse_device_list("gpu").unwrap(), vec![Device::Gpu(0)]);
        assert_eq!(parse_device_list("cuda").unwrap(), vec![Device::Gpu(0)]);
        assert_eq!(parse_device_list("gpu:0").unwrap(), vec![Device::Gpu(0)]);
        assert_eq!(parse_device_list("cuda:3").unwrap(), vec![Device::Gpu(3)]);
        assert_eq!(parse_device_list("gpu:0,1").unwrap(), vec![Device::Gpu(0), Device::Gpu(1)]);
        assert_eq!(
            parse_device_list("gpu:0,1,2,3").unwrap(),
            vec![Device::Gpu(0), Device::Gpu(1), Device::Gpu(2), Device::Gpu(3)]
        );
        assert_eq!(
            parse_device_list("cuda:0, 2, 1").unwrap(),
            vec![Device::Gpu(0), Device::Gpu(2), Device::Gpu(1)]
        );
        assert_eq!(
            parse_device_list("gpu:0,gpu:1,cuda:2").unwrap(),
            vec![Device::Gpu(0), Device::Gpu(1), Device::Gpu(2)]
        );

        // `gpu:all` / `cuda:all` resolution across 0..=9 discovered GPUs.
        assert!(matches!(parse_device_list_for("gpu:all", 0), Err(Error::DeviceNotFound(_))));
        assert_eq!(parse_device_list_for("gpu:all", 1).unwrap(), vec![Device::Gpu(0)]);
        assert_eq!(
            parse_device_list_for("CUDA:ALL", 4).unwrap(),
            vec![Device::Gpu(0), Device::Gpu(1), Device::Gpu(2), Device::Gpu(3)]
        );
        assert_eq!(parse_device_list_for("gpu:all", 8).unwrap().len(), 8);
        assert!(matches!(parse_device_list_for("gpu:all", 9), Err(Error::Config(_))));

        // Reject duplicates, mixed cpu/gpu, empty entries, bad syntax, and > MAX_SWARM_SIZE.
        for bad in [
            "gpu:0,0",
            "gpu:1,0,1",
            "gpu:0,gpu:0",
            "gpu:0,cuda:0",
            "cpu,gpu:0",
            "gpu:0,cpu",
            "auto,gpu:0",
            "gpu:0,auto",
            "cpu,cpu",
            ",",
            "gpu:",
            "gpu:0,",
            "gpu:,1",
            "gpu:0,,1",
            "gpu:0, ",
            "gpu:-1",
            "gpu:abc",
            "gpu:0,abc",
            "gpu:all,0",
            "gpu:0,all",
            "tpu:0",
            "0,1",
            "gpu:0,1,2,3,4,5,6,7,8",
        ] {
            let err = parse_device_list(bad).expect_err(&format!("expected `{bad}` to fail"));
            assert!(matches!(err, Error::Config(_)), "expected Config error for `{bad}`, got {err:?}");
        }

        // Canonical formatting round-trips cleanly.
        assert_eq!(format_device_list(&[Device::Cpu]), "cpu");
        assert_eq!(format_device_list(&[Device::Gpu(0)]), "gpu:0");
        assert_eq!(format_device_list(&[Device::Gpu(0), Device::Gpu(2), Device::Gpu(3)]), "gpu:0,2,3");
    }

    #[test]
    fn select_hardware_adapters_deduplicates_backends_and_preserves_multi_gpu() {
        // Windows 1x discrete + 1x iGPU exposed on both Vulkan and DX12, plus software CPU driver.
        let win_1gpu = vec![
            fake_adapter(0, "RTX 4080 SUPER", "DiscreteGpu", "Vulkan"),
            fake_adapter(1, "Intel UHD 770", "IntegratedGpu", "Vulkan"),
            fake_adapter(2, "RTX 4080 SUPER", "DiscreteGpu", "Dx12"),
            fake_adapter(3, "Intel UHD 770", "IntegratedGpu", "Dx12"),
            fake_adapter(4, "Microsoft Basic Render Driver", "Cpu", "Dx12"),
        ];
        assert_eq!(
            select_hardware_adapters(&win_1gpu, None).iter().map(|a| a.index).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(
            select_all_hardware_adapters(&win_1gpu, None).iter().map(|(_, a)| a.index).collect::<Vec<_>>(),
            vec![0]
        );

        // Linux 4x identical RTX 5090 + llvmpipe software adapter.
        let linux_4gpu = vec![
            fake_adapter(0, "NVIDIA RTX 5090", "DiscreteGpu", "Vulkan"),
            fake_adapter(1, "NVIDIA RTX 5090", "DiscreteGpu", "Vulkan"),
            fake_adapter(2, "NVIDIA RTX 5090", "DiscreteGpu", "Vulkan"),
            fake_adapter(3, "NVIDIA RTX 5090", "DiscreteGpu", "Vulkan"),
            fake_adapter(4, "llvmpipe", "Cpu", "Vulkan"),
        ];
        assert_eq!(
            select_all_hardware_adapters(&linux_4gpu, None).iter().map(|(_, a)| a.index).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );

        // Windows 2x discrete + 1x iGPU -> `gpu:all` picks only the 2 discrete GPUs.
        let win_2gpu = vec![
            fake_adapter(0, "Intel UHD", "IntegratedGpu", "Vulkan"),
            fake_adapter(1, "RTX 4090", "DiscreteGpu", "Vulkan"),
            fake_adapter(2, "RTX 4090", "DiscreteGpu", "Vulkan"),
            fake_adapter(3, "RTX 4090", "DiscreteGpu", "Dx12"),
            fake_adapter(4, "RTX 4090", "DiscreteGpu", "Dx12"),
        ];
        assert_eq!(
            select_hardware_adapters(&win_2gpu, None).iter().map(|a| a.index).collect::<Vec<_>>(),
            vec![1, 2, 0]
        );
        assert_eq!(
            select_all_hardware_adapters(&win_2gpu, None).iter().map(|(_, a)| a.index).collect::<Vec<_>>(),
            vec![1, 2]
        );

        // Windows mixed-backend discrete GPUs: Card A on Vulkan+DX12 and Card B only on DX12.
        let mut dx12_only = fake_adapter(3, "Intel Arc A770", "DiscreteGpu", "Dx12");
        dx12_only.vendor = 0x8086;
        dx12_only.device = 0x56a0;
        let win_mixed_discrete = vec![
            fake_adapter(0, "RTX 4090", "DiscreteGpu", "Vulkan"),
            fake_adapter(1, "RTX 4090", "DiscreteGpu", "Dx12"),
            fake_adapter(2, "Intel UHD", "IntegratedGpu", "Dx12"),
            dx12_only,
        ];
        assert_eq!(
            select_hardware_adapters(&win_mixed_discrete, None).iter().map(|a| a.index).collect::<Vec<_>>(),
            vec![0, 3, 2]
        );
        assert_eq!(
            select_all_hardware_adapters(&win_mixed_discrete, None)
                .iter()
                .map(|(_, a)| a.index)
                .collect::<Vec<_>>(),
            vec![0, 3]
        );

        // CPU-only runner: no hardware GPUs.
        let cpu_only = vec![fake_adapter(0, "llvmpipe", "Cpu", "Vulkan")];
        assert!(select_hardware_adapters(&cpu_only, None).is_empty());
        assert!(select_all_hardware_adapters(&cpu_only, None).is_empty());
    }

    #[test]
    fn folo_gpu_adapter_moves_its_card_to_ordinal_zero_for_every_spec() {
        let adapters = vec![
            fake_adapter(0, "RTX 4090", "DiscreteGpu", "Vulkan"),
            fake_adapter(1, "RTX 4090", "DiscreteGpu", "Vulkan"),
            fake_adapter(2, "RTX 4090", "DiscreteGpu", "Dx12"),
            fake_adapter(3, "RTX 4090", "DiscreteGpu", "Dx12"),
            fake_adapter(4, "Intel UHD", "IntegratedGpu", "Vulkan"),
            fake_adapter(5, "Microsoft Basic Render Driver", "Cpu", "Dx12"),
        ];
        // (FOLO_GPU_ADAPTER, adapter index of gpu:0, gpu:1, ..., ordinals of gpu:all). The orders are those
        // of `rank_and_dedup_gpus` in folo-ffi, so the Python SDK numbers the cards alike.
        for (filter, order, all) in [
            (None, vec![0, 1, 4], vec![0, 1]),
            (Some("  "), vec![0, 1, 4], vec![0, 1]),
            (Some("1"), vec![1, 0, 4], vec![0, 1]),
            (Some("rtx"), vec![1, 0, 4], vec![0, 1]),
            // An explicit DX12 view replaces the Vulkan views of the same model.
            (Some("3"), vec![3, 2, 4], vec![0, 1]),
            // gpu:all still means the discrete cards, under the ordinals they have alone.
            (Some("intel"), vec![4, 0, 1], vec![1, 2]),
            // Software adapters and filters without a match do not renumber the hardware.
            (Some("5"), vec![0, 1, 4], vec![0, 1]),
            (Some("no-such-adapter"), vec![0, 1, 4], vec![0, 1]),
        ] {
            let selected = select_hardware_adapters(&adapters, filter);
            assert_eq!(selected.iter().map(|a| a.index).collect::<Vec<_>>(), order, "{filter:?}");
            let every = select_all_hardware_adapters(&adapters, filter);
            assert_eq!(every.iter().map(|(ordinal, _)| *ordinal).collect::<Vec<_>>(), all, "{filter:?}");
            assert!(every.iter().all(|(ordinal, a)| selected[*ordinal] == *a), "{filter:?}");
        }
    }
}
