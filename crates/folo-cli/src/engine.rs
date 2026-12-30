//! Glue between the CLI and the engine: opening datasets, GPU backend init, and engine error mapping.

use std::path::Path;

use crate::output::{CliError, ExitCode};

/// Opens a dataset folder or YAML/JSON/XML file with all splits and returns `(dataset, display_name)`.
pub fn open_dataset(
    arg: &str,
    format: folo_data::Format,
) -> Result<(folo_data::LoadedDataset, String), CliError> {
    open_dataset_splits(arg, format, &folo_data::Split::ALL)
}

/// Short display name for a dataset path (the folder name, or its parent folder's name for a file).
pub(crate) fn dataset_name(path: &Path) -> String {
    let abs = folo_data::paths::normalize(path);
    let dir = if path.is_dir() { abs.as_path() } else { abs.parent().unwrap_or(abs.as_path()) };
    dir.file_name().map_or_else(|| "dataset".to_string(), |n| n.to_string_lossy().into_owned())
}

/// [`open_dataset`] loading only `splits` (other splits remain empty).
pub fn open_dataset_splits(
    arg: &str,
    format: folo_data::Format,
    splits: &[folo_data::Split],
) -> Result<(folo_data::LoadedDataset, String), CliError> {
    open_dataset_splits_inner(Path::new(arg), arg, format, splits)
}

/// [`open_dataset_splits`] accepting a filesystem [`Path`] directly.
pub fn open_dataset_splits_path(
    path: &Path,
    format: folo_data::Format,
    splits: &[folo_data::Split],
) -> Result<(folo_data::LoadedDataset, String), CliError> {
    let display = folo_api::json::path(path);
    open_dataset_splits_inner(path, &display, format, splits)
}

fn open_dataset_splits_inner(
    path: &Path,
    display: &str,
    format: folo_data::Format,
    splits: &[folo_data::Split],
) -> Result<(folo_data::LoadedDataset, String), CliError> {
    if !path.exists() {
        return Err(CliError::new(
            ExitCode::NotFound,
            "dataset_not_found",
            format!("{display} does not exist"),
        )
        .hint("pass a YOLO, COCO or Pascal VOC dataset folder, data.yaml, COCO .json or VOC .xml"));
    }
    let opts = folo_data::OpenOptions { format, ..folo_data::OpenOptions::default() };
    let ds = folo_data::open_splits(path, &opts, splits).map_err(|e| match e {
        e @ folo_data::DataError::Unfinished(_) => {
            CliError::new(ExitCode::Runtime, "dataset_unfinished", e.to_string())
                .hint(folo_data::unfinished::HINT)
        }
        e => CliError::new(ExitCode::Runtime, "invalid_dataset", e.to_string())
            .hint("see docs/DATA.md for the supported layouts"),
    })?;
    Ok((ds, dataset_name(path)))
}

/// Maps an engine error of `folo <command>` to a CLI error with stable code, exit code, and actionable hint.
pub fn engine_error(command: &str, e: folo_vision::Error) -> CliError {
    let code = e.code();
    let hint = match code {
        "invalid_config" => Some(format!("see `folo describe {command} --json` for the accepted ranges")),
        "training_failed" => {
            Some("the last completed epoch's checkpoint is in <run>/weights/last.folo".into())
        }
        "gpu_out_of_memory" => {
            Some("lower --batch or --imgsz, or use a smaller --model (folo-n, folo-s)".into())
        }
        "device_not_found" => Some(format!(
            "this machine has {}; use --device auto (the GPU when there is one) or --device cpu",
            folo_server::system::available_devices()
        )),
        _ => None,
    };
    let mut message = e.summary();
    if matches!(&e, folo_vision::Error::Config(reason) if reason == folo_vision::LoadedRankTable::EMBEDDED_ALPHA_ERROR)
    {
        message.push_str(" (pass --iou-alpha 0 or --no-embedded-tables)");
    }
    let err = CliError::new(ExitCode::of(code), code, message);
    hint.map_or(err.clone(), |h| err.hint(h))
}

/// Registers the GPU backend(s) when `--device` may use one or more GPUs (`auto`, `gpu`, `gpu:<n>`,
/// `gpu:0,1,...`, or `gpu:all`).
pub fn init_device(device: &str) {
    let _ = init_train_device(device);
}

/// Like [`init_device`], also returning the resolved hardware device list for `gpu:all` / `cuda:all`
/// when all discovered GPUs registered cleanly so `folo train` can normalize `cfg.device` once
/// without repeating `GpuContext::enumerate` probes.
///
/// Ordinal mapping rules:
/// - Implicit GPU specs (`auto`, `gpu`, `cuda`) use [`folo_gpu::init`], honoring `FOLO_GPU_ADAPTER`.
/// - Explicit ordinals (`gpu:<n>`, `gpu:0,1,...`) always index the deduplicated hardware adapter
///   list consistently (even when `FOLO_GPU_ADAPTER` is set), taking the zero-extra-enumeration
///   [`folo_gpu::init`] fast path only for `gpu:0` with no `FOLO_GPU_ADAPTER` override.
/// - `gpu:all` / `cuda:all` always registers each discovered top-tier hardware adapter by explicit
///   index (including when only 1 hardware GPU is present, so `FOLO_GPU_ADAPTER` or software
///   adapters cannot hijack it).
pub(crate) fn init_train_device(device: &str) -> Option<Vec<folo_core::Device>> {
    let d = device.trim().to_ascii_lowercase();
    if d == "cpu" {
        return None;
    }
    if d == "auto" || d.is_empty() || matches!(d.as_str(), "gpu" | "cuda") {
        let explicit = d.starts_with("gpu") || d.starts_with("cuda");
        if let Err(e) = folo_gpu::init()
            && explicit
        {
            eprintln!("warning: no usable GPU: {e}");
        }
        return None;
    }
    if folo_vision::train::is_all_gpus_spec(&d) {
        let adapters = folo_vision::train::discover_all_hardware_adapters();
        if adapters.is_empty() {
            eprintln!("warning: no usable GPU found for `{device}`");
            return None;
        }
        let max = folo_api::MAX_SWARM_SIZE as usize;
        if adapters.len() > max {
            return None;
        }
        let mut registered = Vec::with_capacity(adapters.len());
        for (ordinal, summary) in adapters.iter().enumerate() {
            if register_gpu_ordinal(ordinal, summary) {
                registered.push(folo_core::Device::Gpu(ordinal));
            }
        }
        return (registered.len() == adapters.len()).then_some(registered);
    }
    let Ok(devices) = folo_vision::train::parse_device_list(&d) else {
        return None;
    };
    let ordinals: Vec<usize> = devices
        .into_iter()
        .filter_map(|dev| match dev {
            folo_core::Device::Gpu(i) => Some(i),
            folo_core::Device::Cpu => None,
        })
        .collect();
    if ordinals.is_empty() {
        return None;
    }
    let adapter_override =
        std::env::var(folo_gpu::context::ENV_ADAPTER).ok().is_some_and(|v| !v.trim().is_empty());
    if ordinals == [0] && !adapter_override {
        if let Err(e) = folo_gpu::init() {
            eprintln!("warning: no usable GPU: {e}");
        }
        return None;
    }
    let adapters = folo_vision::train::discover_hardware_adapters();
    if adapters.is_empty() {
        eprintln!("warning: no usable GPU found for `{device}`");
        return None;
    }
    for ordinal in ordinals {
        if let Some(summary) = adapters.get(ordinal) {
            let _ = register_gpu_ordinal(ordinal, summary);
        }
    }
    None
}

fn register_gpu_ordinal(ordinal: usize, summary: &folo_gpu::AdapterSummary) -> bool {
    let dev = folo_core::Device::Gpu(ordinal);
    if folo_core::backend::backend(dev).is_ok() {
        return true;
    }
    let opts =
        folo_gpu::GpuOptions { adapter: Some(summary.index.to_string()), ..folo_gpu::GpuOptions::from_env() };
    match folo_gpu::GpuContext::with_options(&opts) {
        Ok(ctx) => match folo_gpu::register(ctx, dev) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("warning: failed to register {dev} ({}): {e}", summary.name);
                false
            }
        },
        Err(e) => {
            eprintln!("warning: failed to initialize {dev} ({}): {e}", summary.name);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    #[test]
    fn dataset_name_resolves_bare_and_relative_yaml_to_parent_folder() {
        let cwd_name = std::env::current_dir().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        for p in ["data.yaml", "./data.yaml", "."] {
            assert_eq!(dataset_name(Path::new(p)), cwd_name);
        }
        let dir = TestDir::new("cli-engine-name");
        let ds = dir.join("my_widgets");
        std::fs::create_dir_all(ds.join("sub")).unwrap();
        let yaml = ds.join("data.yaml");
        std::fs::write(&yaml, "names: [widget]\n").unwrap();
        for p in [ds.as_path(), yaml.as_path(), &ds.join("sub/../data.yaml")] {
            assert_eq!(dataset_name(p), "my_widgets");
        }
    }
}
