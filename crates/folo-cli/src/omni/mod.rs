//! `folo omni`: unified Vision + World Model (`FoloOmniModel`) CLI commands — box-annotated synth,
//! joint/vision-only/self-supervised training, single-frame & temporal predictive detection,
//! action-conditioned rollouts, object-aware MPC planning, 6-axis benchmarking, and weight export.

mod bench;
mod bench_entry;
mod detect;
mod export;
mod plan;
mod rl;
mod rollout;
mod synth;
mod train;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::{ScoredBox, json};
use folo_core::{DType, Device, Tensor};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticMeta, OmniError, OmniModel, OmniWeightsMeta,
    load_omni_actor_critic, load_omni_weights,
};
use folo_vision::nms::Detection;
use folo_world::{SpatialCodec, VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig};

use crate::bench::{io_err, not_found_err, rt_err};
use crate::cli::OmniCommand;
use crate::output::{CliError, Out};
use crate::world::{describe_action_space, invalid_config, world_data_error};

/// Dispatches `folo omni <subcommand>`.
pub fn run(cmd: OmniCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        OmniCommand::Synth(a) => synth::synth(a, out),
        OmniCommand::Train(a) => train::train(a, out),
        OmniCommand::RlTrain(a) => rl::rl_train(a, out),
        OmniCommand::Detect(a) => detect::detect(a, out),
        OmniCommand::Rollout(a) => rollout::rollout(a, out),
        OmniCommand::Plan(a) => plan::plan(a, out),
        OmniCommand::Bench(a) => bench::bench(a, out),
        OmniCommand::Export(a) => export::export(a, out),
    }
}

/// Arc-backed [`OmniModel`] wrapper so [`folo_omni::OmniRolloutEngine`],
/// [`folo_omni::TemporalDetectEngine`], and [`folo_omni::OmniPlanner`] can share one loaded
/// [`FoloOmniModel`] without cloning parameter storage.
pub(super) struct SharedOmniModel(Arc<FoloOmniModel>);

impl SharedOmniModel {
    pub(super) fn new(model: FoloOmniModel) -> Self {
        Self(Arc::new(model))
    }
}

impl Clone for SharedOmniModel {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl Module for SharedOmniModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("", self.0.as_ref());
    }
}

impl WorldModel for SharedOmniModel {
    fn config(&self) -> &WorldModelConfig {
        self.0.world_config()
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        WorldModel::predict_velocity(self.0.as_ref(), x_t, context, t, tau, action)
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        WorldModel::memory_shape(self.0.as_ref(), batch, latent_hw)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> folo_world::Result<VelocityOutput> {
        WorldModel::predict_velocity_with_memory(self.0.as_ref(), x_t, context, t, tau, action, memory)
    }

    fn supports_action_history(&self) -> bool {
        WorldModel::supports_action_history(self.0.as_ref())
    }

    fn codec(&self) -> &dyn SpatialCodec {
        WorldModel::codec(self.0.as_ref())
    }

    fn device(&self) -> Device {
        self.0.device()
    }

    fn weight_dtype(&self) -> DType {
        self.0.weight_dtype()
    }
}

impl OmniModel for SharedOmniModel {
    fn omni_model(&self) -> &FoloOmniModel {
        self.0.as_ref()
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
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass a `.folo` (`omni-rl`) policy file written by `folo omni rl-train`"));
    }
    load_omni_actor_critic(path, device).map_err(|e| omni_rl_weights_error(path, e))
}

/// Map a `.folo` `omni-rl` policy loading failure to a stable CLI error.
pub(super) fn omni_rl_weights_error(path: &Path, e: OmniError) -> CliError {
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
                &format!("{} is not a valid omni-rl `.folo` policy file ({msg})", json::path(path)),
                folo_api::codes::MAX_MESSAGE_CHARS,
            ),
        )
        .hint("pass a `.folo` file with `folo.task = \"omni-rl\"` produced by `folo omni rl-train`"),
        OmniError::Nn(nn_err) => rt_err(
            "invalid_weights",
            folo_api::codes::cap(
                &format!("{} is not a readable `.folo` policy file ({nn_err})", json::path(path)),
                folo_api::codes::MAX_MESSAGE_CHARS,
            ),
        )
        .hint("pass a `.folo` file with `folo.task = \"omni-rl\"` produced by `folo omni rl-train`"),
        other => omni_error("omni", other),
    }
}

/// Map a `.folo` omni weights loading/inspection failure to a stable CLI error.
pub(super) fn omni_weights_error(path: &Path, e: OmniError) -> CliError {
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
                &format!("{} is not a valid omni `.folo` file ({msg})", json::path(path)),
                folo_api::codes::MAX_MESSAGE_CHARS,
            ),
        )
        .hint("pass a `.folo` file with `folo.task = \"omni\"` produced by `folo omni train` or `folo omni export`"),
        OmniError::Nn(nn_err) => rt_err(
            "invalid_weights",
            folo_api::codes::cap(
                &format!("{} is not a readable `.folo` weights file ({nn_err})", json::path(path)),
                folo_api::codes::MAX_MESSAGE_CHARS,
            ),
        )
        .hint("pass a `.folo` file with `folo.task = \"omni\"` produced by `folo omni train` or `folo omni export`"),
        other => omni_error("omni", other),
    }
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
            folo_world::WorldError::Data(d) => world_data_error(d, Path::new("")),
            folo_world::WorldError::Io(_) => io_err(msg),
            folo_world::WorldError::Nn(nn) => crate::engine::engine_error(command, nn.into()),
            folo_world::WorldError::Core(core) => crate::engine::engine_error(command, core.into()),
            folo_world::WorldError::Stopped => rt_err("interrupted", msg),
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
            let x1 = (d.bbox.x1 * sx).clamp(0.0, max_x);
            let y1 = (d.bbox.y1 * sy).clamp(0.0, max_y);
            let x2 = (d.bbox.x2 * sx).clamp(0.0, max_x);
            let y2 = (d.bbox.y2 * sy).clamp(0.0, max_y);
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

/// Resolve an [`ActionSpace`] from `OmniWeightsMeta` (falling back to synthetic action names/bounds).
pub(super) fn resolve_omni_action_space(meta: &OmniWeightsMeta) -> ActionSpace {
    if let Some(ref space) = meta.action_space {
        return space.clone();
    }
    match meta.model.action {
        WorldActionConfig::Discrete { num_actions } => {
            ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => ActionSpace::Continuous {
            dim,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}

/// Verify that `candidate` action space matches the omni model's stored action space / config.
pub(super) fn check_omni_action_space_compat(
    meta: &OmniWeightsMeta,
    candidate: &ActionSpace,
    source_label: &str,
) -> Result<(), CliError> {
    if let Some(ref expected) = meta.action_space {
        if expected != candidate {
            return Err(invalid_config(format!(
                "{source_label} action space ({}) does not match model action space ({})",
                describe_action_space(candidate),
                describe_action_space(expected),
            )));
        }
        return Ok(());
    }
    let cand_cfg =
        WorldActionConfig::from_action_space(candidate).map_err(|e| omni_error("omni", e.into()))?;
    if cand_cfg != meta.model.action {
        return Err(invalid_config(format!(
            "{source_label} action space {cand_cfg:?} does not match model {:?}",
            meta.model.action
        )));
    }
    Ok(())
}

/// Default no-op / zero action for `action_cfg`.
pub(super) fn default_action(action_cfg: &WorldActionConfig) -> Action {
    match action_cfg {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; *dim]),
    }
}

/// Human-readable description of `action` using optional `ActionSpace`.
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

/// Decode a single RGB image file from disk.
pub(super) fn load_rgb_image(path: &Path) -> Result<Image, CliError> {
    if !path.exists() {
        return Err(not_found_err("image_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass a readable `.png`, `.jpg`, `.jpeg`, `.bmp`, or `.webp` image path"));
    }
    let dyn_img = image::open(path).map_err(|e| {
        rt_err("image_decode_failed", format!("cannot decode image {}: {e}", json::path(path)))
    })?;
    let rgb = dyn_img.to_rgb8();
    Image::from_raw(rgb.width(), rgb.height(), rgb.into_raw())
        .map_err(|e| rt_err("image_decode_failed", format!("invalid RGB image {}: {e}", json::path(path))))
}

/// List supported image files inside a directory in deterministic sorted order.
pub(super) fn list_frame_files(dir: &Path) -> Result<Vec<PathBuf>, CliError> {
    if !dir.exists() {
        return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(dir)))
            .hint("pass a directory containing `.png` / `.jpg` frames for `--frames`"));
    }
    if !dir.is_dir() {
        return Err(invalid_config(format!("--frames {} is not a directory", json::path(dir)))
            .hint("pass a directory of image frames"));
    }
    let mut files = Vec::new();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| io_err(format!("cannot read --frames {}: {e}", json::path(dir))))?;
    for entry in entries {
        let entry = entry.map_err(|e| io_err(format!("cannot list --frames {}: {e}", json::path(dir))))?;
        let p = entry.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp" | "webp")
            })
        {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!(
                "--frames {} contains no supported image files (.png/.jpg/.jpeg/.bmp/.webp)",
                json::path(dir)
            ),
        )
        .hint("add at least one PNG/JPEG frame to the directory"));
    }
    Ok(files)
}

/// Target `[width, height]` as `u32` from `OmniWeightsMeta`.
#[inline]
pub(super) fn model_size_u32(meta: &OmniWeightsMeta) -> [u32; 2] {
    [meta.model.image_size[0] as u32, meta.model.image_size[1] as u32]
}
