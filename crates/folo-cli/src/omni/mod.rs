//! `folo omni`: unified Vision + World Model (`FoloOmniModel`) CLI commands — box-annotated synth,
//! joint/vision-only/self-supervised training, single-frame & temporal predictive detection,
//! action-conditioned rollouts, object-aware MPC planning, 6-axis benchmarking, and weight export.

mod bench;
mod bench_entry;
mod detect;
mod diagnose;
mod export;
mod plan;
mod readiness;
mod rl;
mod rollout;
mod synth;
mod train;

use std::path::Path;

use folo_api::{ScoredBox, json};
use folo_core::Device;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniActorCritic, OmniActorCriticMeta, OmniError, OmniModel,
    OmniWeightsMeta, load_omni_actor_critic, load_omni_weights_with_extra, vae_fingerprint,
};
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{WorldActionConfig, WorldVae};

use crate::bench::{io_err, not_found_err, rt_err};
use crate::cli::OmniCommand;
use crate::output::{CliError, Out};
use crate::world::plan::SharedWorldModel;
use crate::world::vae::load_world_vae_model;
use crate::world::{
    check_action_space_compat_raw, check_non_empty_path, invalid_config, resolve_default_action_space,
    world_data_error, world_error,
};

pub(super) use crate::world::load_rgb_image;

/// Dispatches `folo omni <subcommand>`.
pub fn run(cmd: OmniCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        OmniCommand::Synth(a) => synth::synth(a, out),
        OmniCommand::Train(a) => train::train(a, out),
        OmniCommand::RlTrain(a) => rl::rl_train(a, out),
        OmniCommand::RlFit(a) => rl::rl_fit(a, out),
        OmniCommand::Detect(a) => detect::detect(a, out),
        OmniCommand::Diagnose(a) => diagnose::diagnose(a, out),
        OmniCommand::Rollout(a) => rollout::rollout(a, out),
        OmniCommand::Plan(a) => plan::plan(a, out),
        OmniCommand::Bench(a) => bench::bench(a, out),
        OmniCommand::Readiness(a) => readiness::readiness(a, out),
        OmniCommand::Export(a) => export::export(a, out),
    }
}

impl<M: OmniModel + 'static> OmniModel for SharedWorldModel<M> {
    fn omni_model(&self) -> &FoloOmniModel {
        self.inner().omni_model()
    }

    fn detect_image(
        &self,
        image: &Image,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> folo_omni::Result<Vec<Detection>> {
        self.inner().detect_image(image, nms, iou_alpha)
    }
}

/// Loaded `folo omni` runtime model in either pixel space or VAE latent space.
#[allow(clippy::large_enum_variant)]
pub(super) enum LoadedOmniModel {
    Pixel(FoloOmniModel),
    Latent(LatentOmniModel),
}

/// Dispatch an expression generically over either pixel- or latent-space [`LoadedOmniModel`].
macro_rules! with_omni_model {
    ($loaded:expr, |$m:ident| $body:expr) => {
        match $loaded {
            crate::omni::LoadedOmniModel::Pixel($m) => $body,
            crate::omni::LoadedOmniModel::Latent($m) => $body,
        }
    };
}
pub(super) use with_omni_model;

/// Request tensor cores when enabled, then resolve the device for this command.
pub(super) fn request_tc_and_device(cmd: &str, tensor_cores: bool, dev: &str) -> Result<Device, CliError> {
    if tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    crate::world::resolve_world_device(cmd, dev)
}

/// Use the checkpoint stem as the entry name, falling back to its model scale.
pub(super) fn entry_name_for(path: &Path, meta: &OmniWeightsMeta) -> String {
    path.file_stem()
        .map_or_else(|| meta.model.scale.as_str().to_string(), |s| s.to_string_lossy().into_owned())
}

/// Validate that `--vae` presence matches whether the checkpoint operates in latent space
/// (`latent_space` / `latent_downsample > 1`).
pub(super) fn check_omni_vae_presence(
    model_path: &Path,
    meta: &OmniWeightsMeta,
    vae: Option<&Path>,
) -> Result<(), CliError> {
    let is_latent = meta.model.latent_space || meta.model.latent_downsample > 1;
    if is_latent && vae.is_none() {
        return Err(invalid_config(format!(
            "{} is a latent-space omni model (latent_channels={}, latent_downsample={}); pass `--vae <PATH>` with the matching WorldVae",
            json::path(model_path),
            meta.model.latent_channels,
            meta.model.latent_downsample,
        ))
        .hint("pass `--vae <PATH>` pointing to the `.folo` WorldVae used to train this model"));
    }
    if !is_latent && vae.is_some() {
        return Err(invalid_config(format!(
            "{} is a pixel-space omni model; omit `--vae`",
            json::path(model_path),
        )));
    }
    Ok(())
}

/// Pair a loaded latent-space [`FoloOmniModel`] with its matching [`WorldVae`] on the same device
/// and dtype, verifying structural downsample/channel compatibility first and then saved
/// `folo.omni.vae_latent_scale` / `folo.omni.vae_fingerprint` metadata on CPU before uploading
/// the VAE to GPU.
pub(super) fn attach_omni_vae(
    model: FoloOmniModel,
    model_path: &Path,
    extra: &std::collections::BTreeMap<String, String>,
    vae_path: &Path,
    command: &str,
) -> Result<LatentOmniModel, CliError> {
    let (mut vae, _vae_meta) = load_world_vae_model(vae_path, Device::Cpu)?;
    validate_latent_vae_structure(model.config(), model_path, &vae, vae_path)?;
    validate_latent_vae_against_extra(model_path, extra, &vae, command)?;
    let model_dtype = model.weight_dtype();
    if vae.weight_dtype() != model_dtype {
        vae.to_dtype(model_dtype).map_err(|e| omni_error(command, e.into()))?;
    }
    let dev = model.device();
    if !dev.is_cpu() {
        vae.to_device(dev).map_err(|e| omni_error(command, e.into()))?;
    }
    vae.eval();
    LatentOmniModel::new(model, vae).map_err(|e| omni_error(command, e))
}

fn validate_latent_vae_structure(
    mcfg: &folo_omni::OmniModelConfig,
    model_path: &Path,
    vae: &WorldVae,
    vae_path: &Path,
) -> Result<(), CliError> {
    let vcfg = vae.config();
    if mcfg.latent_channels != vcfg.latent_channels {
        return Err(invalid_config(format!(
            "--vae {} has latent_channels={} but {} expects latent_channels={}",
            json::path(vae_path),
            vcfg.latent_channels,
            json::path(model_path),
            mcfg.latent_channels,
        )));
    }
    if mcfg.latent_downsample != vcfg.downsample {
        return Err(invalid_config(format!(
            "--vae {} has downsample={} but {} expects latent_downsample={}",
            json::path(vae_path),
            vcfg.downsample,
            json::path(model_path),
            mcfg.latent_downsample,
        )));
    }
    let [w, h] = mcfg.image_size;
    let ds = vcfg.downsample;
    if ds == 0 || !w.is_multiple_of(ds) || !h.is_multiple_of(ds) {
        return Err(invalid_config(format!(
            "{} image_size {}x{} is not divisible by --vae downsample={ds}",
            json::path(model_path),
            w,
            h,
        )));
    }
    Ok(())
}

/// Verify loaded [`WorldVae`] pairing metadata (`folo.omni.vae_latent_scale` /
/// `folo.omni.vae_fingerprint`) from `extra` (captured from the same opened `FoloFile` as the
/// loaded omni weights).
pub(super) fn validate_latent_vae_against_extra(
    weights_path: &Path,
    extra: &std::collections::BTreeMap<String, String>,
    vae: &WorldVae,
    command: &str,
) -> Result<(), CliError> {
    if let Some(raw_scale) = extra.get("folo.omni.vae_latent_scale") {
        let saved_scale = raw_scale.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
            invalid_config(format!(
                "{} has invalid `folo.omni.vae_latent_scale` metadata {raw_scale:?}",
                json::path(weights_path)
            ))
        })?;
        if vae.config().latent_scale.to_bits() != saved_scale.to_bits() {
            return Err(invalid_config(format!(
                "--vae latent_scale {} does not match {} latent_scale {saved_scale}",
                vae.config().latent_scale,
                json::path(weights_path)
            )));
        }
    }
    if let Some(raw_fp) = extra.get("folo.omni.vae_fingerprint") {
        let saved_fp = raw_fp.parse::<u64>().map_err(|_| {
            invalid_config(format!(
                "{} has invalid `folo.omni.vae_fingerprint` metadata {raw_fp:?}",
                json::path(weights_path)
            ))
        })?;
        let cur_fp = vae_fingerprint(vae).map_err(|e| omni_error(command, e))?;
        if cur_fp != saved_fp {
            return Err(invalid_config(format!(
                "--vae config or weights do not match {} (WorldVae fingerprint mismatch)",
                json::path(weights_path)
            )));
        }
    }
    Ok(())
}

/// Load a `.folo` (`folo.task = "omni"`) model onto `device` in eval mode, pairing `--vae` into a
/// [`LatentOmniModel`] for latent checkpoints and rejecting `--vae` for pixel checkpoints.
pub(super) fn load_omni_model(
    path: &Path,
    vae: Option<&Path>,
    device: Device,
    command: &str,
) -> Result<(LoadedOmniModel, OmniWeightsMeta), CliError> {
    load_omni_model_checked(path, vae, device, command, |_| Ok(()))
}

/// Run command-specific metadata checks before suggesting a VAE for a latent model.
fn load_omni_model_checked(
    path: &Path,
    vae: Option<&Path>,
    device: Device,
    command: &str,
    check: impl FnOnce(&OmniWeightsMeta) -> Result<(), CliError>,
) -> Result<(LoadedOmniModel, OmniWeightsMeta), CliError> {
    if let Some(vae_path) = vae {
        check_non_empty_path("--vae", vae_path)?;
    }
    let (model, meta, extra) = load_omni_model_any_with_extra(path, device)?;
    check(&meta)?;
    check_omni_vae_presence(path, &meta, vae)?;
    let loaded = match vae {
        Some(vae_path) => LoadedOmniModel::Latent(attach_omni_vae(model, path, &extra, vae_path, command)?),
        None => LoadedOmniModel::Pixel(model),
    };
    Ok((loaded, meta))
}

/// Load any `.folo` (`folo.task = "omni"`) pixel- or latent-space model onto `device` in eval mode,
/// also returning the raw custom `folo.*` metadata read from the exact same opened `FoloFile`.
pub(super) fn load_omni_model_any_with_extra(
    path: &Path,
    device: Device,
) -> Result<(FoloOmniModel, OmniWeightsMeta, std::collections::BTreeMap<String, String>), CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass a `.folo` omni weights or checkpoint file written by `folo omni train` or `folo omni export`"));
    }
    let (mut model, meta, extra) =
        load_omni_weights_with_extra(path).map_err(|e| omni_weights_error(path, e))?;
    if !device.is_cpu() {
        model.to_device(device).map_err(|e| omni_error("omni", OmniError::Nn(e)))?;
    }
    model.eval();
    Ok((model, meta, extra))
}

/// Load a `.folo` (`folo.task = "omni-rl"`) [`OmniActorCritic`] policy onto `device` in eval mode.
pub(super) fn load_omni_policy(
    path: &Path,
    device: Device,
) -> Result<(OmniActorCritic, OmniActorCriticMeta), CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path))).hint(
            "pass a `.folo` (`omni-rl`) policy file written by `folo omni rl-train` or `folo omni rl-fit`",
        ));
    }
    load_omni_actor_critic(path, device).map_err(|e| omni_rl_weights_error(path, e))
}

fn omni_file_error(path: &Path, e: OmniError, kind: &str, readable_kind: &str, hint: &str) -> CliError {
    match e {
        OmniError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
            not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
        }
        OmniError::Nn(folo_nn::Error::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
        }
        OmniError::Invalid(msg) => rt_err(
            "invalid_weights",
            folo_api::codes::cap(
                &format!("{} is not a valid {kind} file ({msg})", json::path(path)),
                folo_api::codes::MAX_MESSAGE_CHARS,
            ),
        )
        .hint(hint),
        OmniError::Nn(nn_err) => rt_err(
            "invalid_weights",
            folo_api::codes::cap(
                &format!("{} is not a readable `.folo` {readable_kind} file ({nn_err})", json::path(path)),
                folo_api::codes::MAX_MESSAGE_CHARS,
            ),
        )
        .hint(hint),
        other => omni_error("omni", other),
    }
}

pub(super) fn omni_rl_weights_error(path: &Path, e: OmniError) -> CliError {
    omni_file_error(
        path,
        e,
        "omni-rl `.folo` policy",
        "policy",
        "pass a `.folo` file with `folo.task = \"omni-rl\"` produced by `folo omni rl-train` or `folo omni rl-fit`",
    )
}

pub(super) fn omni_weights_error(path: &Path, e: OmniError) -> CliError {
    omni_file_error(
        path,
        e,
        "omni `.folo`",
        "weights",
        "pass a `.folo` file with `folo.task = \"omni\"` produced by `folo omni train` or `folo omni export`",
    )
}

/// Map any `folo_omni::OmniError` to a CLI error with stable code and actionable hint.
pub(super) fn omni_error(command: &str, e: OmniError) -> CliError {
    let msg = folo_api::codes::cap(&e.to_string(), folo_api::codes::MAX_MESSAGE_CHARS);
    match e {
        OmniError::Invalid(_) => {
            invalid_config(msg).hint(format!("see `folo describe {command} --json` for accepted options"))
        }
        OmniError::Data(d) => world_data_error(d, Path::new("")),
        OmniError::Io(_) => io_err(msg),
        OmniError::Vision(v) => crate::engine::engine_error(command, v),
        OmniError::Nn(nn) => crate::engine::engine_error(command, nn.into()),
        OmniError::Core(core) => crate::engine::engine_error(command, core.into()),
        OmniError::World(w) => match w {
            folo_world::WorldError::Invalid(_) => {
                invalid_config(msg).hint(format!("see `folo describe {command} --json` for accepted options"))
            }
            folo_world::WorldError::Io(_) => io_err(msg),
            folo_world::WorldError::Stopped => rt_err("interrupted", msg),
            other => world_error(command, other),
        },
        OmniError::Stopped => rt_err("interrupted", msg),
    }
}

/// Convert engine [`Detection`]s from `from_size` pixel coordinates into wire [`ScoredBox`]es
/// scaled and clamped to `to_size` pixel coordinates, sorted highest score first.
pub(super) fn detections_to_scored_boxes(
    dets: &[Detection],
    class_names: &[String],
    from_size: [u32; 2],
    to_size: [u32; 2],
) -> Vec<ScoredBox> {
    let sx = to_size[0] as f32 / from_size[0].max(1) as f32;
    let sy = to_size[1] as f32 / from_size[1].max(1) as f32;
    let (max_x, max_y) = (to_size[0] as f32, to_size[1] as f32);
    let mut out: Vec<ScoredBox> = dets
        .iter()
        .filter_map(|d| {
            let (x1, y1) = ((d.bbox.x1 * sx).clamp(0.0, max_x), (d.bbox.y1 * sy).clamp(0.0, max_y));
            let (x2, y2) = ((d.bbox.x2 * sx).clamp(0.0, max_x), (d.bbox.y2 * sy).clamp(0.0, max_y));
            if !(x2 > x1 && y2 > y1) {
                return None;
            }
            let name =
                class_names.get(d.class as usize).cloned().unwrap_or_else(|| format!("class_{}", d.class));
            Some(ScoredBox { class: d.class, name, score: d.score, x1, y1, x2, y2 })
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

pub(super) fn resolve_omni_action_space(meta: &OmniWeightsMeta) -> ActionSpace {
    resolve_default_action_space(meta.action_space.as_ref(), &meta.model.action)
}

pub(super) fn check_omni_action_space_compat(
    meta: &OmniWeightsMeta,
    candidate: &ActionSpace,
    source_label: &str,
) -> Result<(), CliError> {
    check_action_space_compat_raw(meta.action_space.as_ref(), &meta.model.action, candidate, source_label)
}

pub(super) fn default_action(action_cfg: &WorldActionConfig) -> Action {
    match action_cfg {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; *dim]),
    }
}

pub(super) fn describe_action(action: &Action, space: Option<&ActionSpace>) -> String {
    match (action, space) {
        (Action::Discrete(idx), Some(ActionSpace::Discrete { names })) => {
            names.get(*idx as usize).cloned().unwrap_or_else(|| format!("action_{idx}"))
        }
        (Action::Discrete(idx), _) => format!("action_{idx}"),
        (Action::Continuous(vals), _) => {
            let parts: Vec<String> = vals.iter().map(|v| format!("{v:.3}")).collect();
            format!("[{}]", parts.join(", "))
        }
    }
}

pub(super) fn model_size_u32(meta: &OmniWeightsMeta) -> [u32; 2] {
    [meta.model.image_size[0] as u32, meta.model.image_size[1] as u32]
}
