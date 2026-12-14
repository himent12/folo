//! `folo omni`: unified Vision + World Model (`FoloOmniModel`) CLI commands — box-annotated synth,
//! joint/vision-only/self-supervised training, single-frame & temporal predictive detection,
//! action-conditioned rollouts, object-aware MPC planning, 6-axis benchmarking, and weight export.

mod bench;
mod bench_entry;
mod detect;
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
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticMeta, OmniError, OmniModel, OmniWeightsMeta,
    load_omni_actor_critic, load_omni_weights,
};
use folo_vision::nms::Detection;
use folo_world::WorldActionConfig;

use crate::bench::{io_err, not_found_err, rt_err};
use crate::cli::OmniCommand;
use crate::output::{CliError, Out};
use crate::world::plan::SharedWorldModel;
use crate::world::{
    check_action_space_compat_raw, invalid_config, resolve_default_action_space, world_data_error,
    world_error,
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
        OmniCommand::Rollout(a) => rollout::rollout(a, out),
        OmniCommand::Plan(a) => plan::plan(a, out),
        OmniCommand::Bench(a) => bench::bench(a, out),
        OmniCommand::Readiness(a) => readiness::readiness(a, out),
        OmniCommand::Export(a) => export::export(a, out),
    }
}

pub(super) type SharedOmniModel = SharedWorldModel<FoloOmniModel>;

impl OmniModel for SharedOmniModel {
    fn omni_model(&self) -> &FoloOmniModel {
        self.inner()
    }
}

/// Load a `.folo` (`folo.task = "omni"`) pixel-space model onto `device` in eval mode.
pub(super) fn load_omni_model(
    path: &Path,
    device: Device,
) -> Result<(FoloOmniModel, OmniWeightsMeta), CliError> {
    let (model, meta) = load_omni_model_any(path, device)?;
    if meta.model.latent_space {
        return Err(invalid_config(format!(
            "{} is a latent-space omni model (latent_channels={}), which requires a paired spatial VAE not yet supported by this CLI command",
            json::path(path),
            meta.model.latent_channels,
        )));
    }
    Ok((model, meta))
}

/// Load any `.folo` (`folo.task = "omni"`) pixel- or latent-space model onto `device` in eval mode.
pub(super) fn load_omni_model_any(
    path: &Path,
    device: Device,
) -> Result<(FoloOmniModel, OmniWeightsMeta), CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass a `.folo` omni weights or checkpoint file written by `folo omni train` or `folo omni export`"));
    }
    let (mut model, meta) = load_omni_weights(path).map_err(|e| omni_weights_error(path, e))?;
    if !device.is_cpu() {
        model.to_device(device).map_err(|e| omni_error("omni", OmniError::Nn(e)))?;
    }
    model.eval();
    Ok((model, meta))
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
