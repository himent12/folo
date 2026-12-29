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

/// Registers the GPU backend when `--device` may use a GPU (`auto`, `gpu`, `gpu:<n>`).
pub fn init_device(device: &str) {
    let d = device.trim().to_ascii_lowercase();
    let explicit = d.starts_with("gpu") || d.starts_with("cuda");
    if (explicit || d == "auto" || d.is_empty())
        && let Err(e) = folo_gpu::init()
        && explicit
    {
        eprintln!("warning: no usable GPU: {e}");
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
