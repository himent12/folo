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
pub(super) fn device_loss_message(e: &Error, last: Option<(&Path, u32)>) -> String {
    let resume = match last {
        Some((p, n)) => folo_api::json::cli_command(
            &format!("resume from the state after epoch {n} with `folo train --resume {{checkpoint}}`"),
            &[("checkpoint", p)],
        ),
        None => "no checkpoint was written yet: start the run again".into(),
    };
    format!("the GPU device was lost ({}); {resume}", folo_api::codes::cap(&e.to_string(), LOSS_CAUSE_CHARS))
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
