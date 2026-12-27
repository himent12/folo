//! Agent-first FOLO-Omni real-world inspection & dataset compatibility tools:
//! - `mod.rs`: `inspect_omni_model` (header-only `.folo` architecture & real-world readiness diagnostics, zero GPU init)
//! - `compat.rs`: `check_omni_dataset_compat` (pre-flight model/world-dataset compatibility validation & fix hints)
//! - `world_inspect.rs`: bounded, handle-confined world-dataset & sidecar metadata reader (zero full-shard RAM loads)

mod compat;
mod world_inspect;

use std::collections::{BTreeMap, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use folo_data::world::ActionSpace;
use folo_nn::io::safetensors::Container;
use folo_nn::io::{FileKind, FileMetadata, FloatDType, Namespace};
use folo_omni::{OMNI_TASK, OmniModelConfig, OmniWeightsMeta, omni_task_kind, validate_omni_header_tensors};
use folo_world::{OdeSolver, WorldActionConfig};
use http::StatusCode;

use super::dispatch::run_blocking;
use super::results::{Output, out, summary_classes};
use crate::errors::{Error, io_error, path_not_found};
use crate::paths::{ConfinedFile, PathPolicy};
use crate::server::Inner;
use crate::types::*;

/// Pixel area threshold (`256 * 256`) above which pixel-space bottleneck attention warns on compute/VRAM scaling.
const HIGH_RES_PIXEL_AREA: u64 = 256 * 256;
/// Native runtime tensor element size (`F32` = 4 bytes) used by `FoloFile::load_for_inference` and `OmniRolloutEngine`.
const NATIVE_RUNTIME_ELEM_BYTES: u64 = 4;

/// Parsed header-only summary of a FOLO-Omni `.folo` file (zero tensor payload decode, zero GPU init).
pub(super) struct OmniHeaderInfo {
    pub(super) resolved_path: PathBuf,
    pub(super) file_kind: FileKind,
    pub(super) dtype: FloatDType,
    pub(super) meta: OmniWeightsMeta,
    pub(super) tensor_count: u64,
    pub(super) model_tensor_count: u64,
    pub(super) has_ema: bool,
    /// Stored byte size of active model/EMA tensor payloads in the `.folo` file's storage dtype.
    pub(super) approx_weight_bytes: u64,
    /// Estimated runtime byte size of active weights when loaded into native F32 tensors.
    pub(super) estimated_weights_bytes: u64,
    /// Estimated runtime byte size of the temporal context ring + recurrent memory buffer in native F32 precision.
    pub(super) estimated_context_bytes: u64,
    pub(super) file_bytes: u64,
    pub(super) vae_fingerprint: Option<String>,
}

impl Inner {
    pub(super) async fn inspect_omni_model(&self, a: InspectOmniModelArgs) -> Result<Output, Error> {
        let policy = self.paths.clone();
        let raw_path = a.path;
        let res = run_blocking(move || {
            let joined = policy.join_path(&raw_path)?;
            build_inspect_result(&policy, &joined)
        })
        .await?;
        let warn_str = match res.readiness_warnings.len() {
            0 => "no warnings".to_string(),
            1 => "1 warning".to_string(),
            n => format!("{n} warnings"),
        };
        let summary = format!(
            "{} {}x{} ({}, {}, ctx={}, mem={}, {})",
            res.scale,
            res.image_size[0],
            res.image_size[1],
            if res.latent_space { "latent" } else { "pixel" },
            res.dtype,
            res.context_len,
            res.memory_channels,
            warn_str,
        );
        out(&res, summary)
    }

    pub(super) async fn check_omni_dataset_compat(
        &self,
        a: CheckOmniDatasetCompatArgs,
    ) -> Result<Output, Error> {
        let policy = self.paths.clone();
        let raw_model = a.model_path;
        let raw_dataset = a.dataset_path;
        let res = run_blocking(move || {
            let model_path = policy.join_path(&raw_model)?;
            let dataset_path = policy.join_path(&raw_dataset)?;
            compat::build_compat_result(&policy, &model_path, &dataset_path)
        })
        .await?;
        let verdict = if res.compatible { "compatible" } else { "incompatible" };
        let summary = format!(
            "{verdict}: {} vs {} ({} error(s), {} warning(s))",
            res.model.scale,
            res.dataset.environment.as_deref().unwrap_or("world"),
            res.error_count,
            res.warning_count,
        );
        out(&res, summary)
    }
}

fn invalid_weights(msg: impl Into<String>, hint: impl Into<String>) -> Error {
    Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_weights", msg).hint(hint)
}

fn strip_ema(name: &str) -> Option<&str> {
    name.strip_prefix("ema.").filter(|rest| !rest.starts_with("__"))
}

fn map_nn_err(path: &Path, err: folo_nn::Error) -> Error {
    match err {
        folo_nn::Error::Io { source, .. } if source.kind() == ErrorKind::NotFound => path_not_found(path),
        folo_nn::Error::Io { source, .. } => {
            io_error(format!("cannot read {}: {source}", folo_api::json::path(path)))
        }
        other => invalid_weights(
            format!("invalid FOLO-Omni weights {}: {other}", folo_api::json::path(path)),
            "pass a valid FOLO-Omni (.folo, task=omni) weights or checkpoint file",
        ),
    }
}

pub(super) fn read_omni_header(policy: &PathPolicy, path: &Path) -> Result<OmniHeaderInfo, Error> {
    let (file, resolved_path) = match policy.open_confined_file(path, None)? {
        ConfinedFile::File(f, p) => (f, p),
        ConfinedFile::NotRegularFile(p) => {
            return Err(invalid_weights(
                format!("{} is not a regular file", folo_api::json::path(&p)),
                "pass a .folo FOLO-Omni weights or checkpoint file",
            ));
        }
    };
    let shown = folo_api::json::path(&resolved_path);
    let file_bytes = file.metadata().map_err(|e| io_error(format!("cannot stat {shown}: {e}")))?.len();
    let container =
        Container::read_header_from_file(file, &resolved_path).map_err(|e| map_nn_err(&resolved_path, e))?;
    let empty = BTreeMap::new();
    let raw = container.metadata.as_ref().unwrap_or(&empty);
    let file_meta = FileMetadata::from_map(raw).map_err(|e| map_nn_err(&resolved_path, e))?;

    if file_meta.task() != omni_task_kind() {
        return Err(invalid_weights(
            format!("{shown} has folo.task = `{}`, expected `{OMNI_TASK}`", file_meta.task()),
            "inspect_omni_model and check_omni_dataset_compat only accept FOLO-Omni (.folo, task=omni) files",
        ));
    }
    let cm = file_meta.as_custom().ok_or_else(|| {
        invalid_weights(
            format!("{shown} is missing CustomMetadata"),
            "pass a valid FOLO-Omni (.folo, task=omni) file",
        )
    })?;
    let meta: OmniWeightsMeta = cm.parse_config().map_err(|e| map_nn_err(&resolved_path, e))?;
    meta.validate().map_err(|e| {
        invalid_weights(
            format!("{shown} has invalid Omni metadata: {e}"),
            "re-export or re-save the checkpoint with a compatible FOLO build",
        )
    })?;
    validate_omni_header_tensors(&container, &meta).map_err(|e| {
        invalid_weights(
            format!("{shown} failed Omni tensor validation: {e}"),
            "pass a complete FOLO-Omni (.folo, task=omni) weights or checkpoint file",
        )
    })?;
    if cm.kind == FileKind::Weights
        && let Some(bad) = container
            .tensors
            .iter()
            .find(|t| !matches!(Namespace::of(&t.name), Namespace::Model | Namespace::Ema))
    {
        return Err(invalid_weights(
            format!("{shown} (folo.kind=weights) contains unexpected non-model tensor `{}`", bad.name),
            "re-export clean weights or save as a checkpoint",
        ));
    }

    let vae_fingerprint = cm
        .extra
        .get("folo.omni.vae_fingerprint")
        .map(|raw_fp| {
            raw_fp.parse::<u64>().map(|_| raw_fp.clone()).map_err(|_| {
                invalid_weights(
                    format!("{shown} has invalid `folo.omni.vae_fingerprint` metadata value {raw_fp:?} (expected u64)"),
                    "re-save the latent Omni checkpoint with a valid numeric WorldVae fingerprint",
                )
            })
        })
        .transpose()?;
    if let Some(raw_scale) = cm.extra.get("folo.omni.vae_latent_scale")
        && !raw_scale.parse::<f32>().is_ok_and(|v| v.is_finite() && v > 0.0)
    {
        return Err(invalid_weights(
            format!(
                "{shown} has invalid `folo.omni.vae_latent_scale` metadata value {raw_scale:?} (expected positive finite f32)"
            ),
            "re-save the latent Omni checkpoint with a valid positive WorldVae latent_scale",
        ));
    }

    let tensor_count = container.tensors.len() as u64;
    let ema_names: HashSet<&str> = container.tensors.iter().filter_map(|t| strip_ema(&t.name)).collect();
    let has_ema = !ema_names.is_empty();

    let (mut model_tensor_count, mut approx_weight_bytes, mut estimated_weights_bytes) = (0u64, 0u64, 0u64);
    for t in &container.tensors {
        let is_float = t.dtype.to_core().is_some_and(|d| d.is_float());
        let active = if has_ema {
            strip_ema(&t.name).is_some()
                || (Namespace::of(&t.name) == Namespace::Model
                    && !is_float
                    && !ema_names.contains(t.name.as_str()))
        } else {
            Namespace::of(&t.name) == Namespace::Model
        };
        if active {
            model_tensor_count = model_tensor_count.saturating_add(1);
            let stored_bytes = (t.offsets.1.saturating_sub(t.offsets.0)) as u64;
            approx_weight_bytes = approx_weight_bytes.saturating_add(stored_bytes);
            // Native `FoloFile::load_for_inference` loads floating-point tensors into F32 parameters.
            let runtime_bytes = if is_float {
                (t.numel() as u64).saturating_mul(NATIVE_RUNTIME_ELEM_BYTES)
            } else {
                stored_bytes
            };
            estimated_weights_bytes = estimated_weights_bytes.saturating_add(runtime_bytes);
        }
    }

    let [op_w, op_h] = meta.model.operating_size();
    let frame_ctx = (meta.model.context_len as u64)
        .saturating_mul(meta.model.latent_channels as u64)
        .saturating_mul(op_w as u64)
        .saturating_mul(op_h as u64)
        .saturating_mul(NATIVE_RUNTIME_ELEM_BYTES);
    let mem_ctx = (meta.model.memory_channels as u64)
        .saturating_mul((op_w / 8) as u64)
        .saturating_mul((op_h / 8) as u64)
        .saturating_mul(NATIVE_RUNTIME_ELEM_BYTES);
    let estimated_context_bytes = frame_ctx.saturating_add(mem_ctx);

    Ok(OmniHeaderInfo {
        resolved_path,
        file_kind: cm.kind,
        dtype: cm.dtype,
        meta,
        tensor_count,
        model_tensor_count,
        has_ema,
        approx_weight_bytes,
        estimated_weights_bytes,
        estimated_context_bytes,
        file_bytes,
        vae_fingerprint,
    })
}

fn solver_name(solver: OdeSolver) -> &'static str {
    match solver {
        OdeSolver::Euler => "euler",
        OdeSolver::Midpoint => "midpoint",
        OdeSolver::Heun => "heun",
        OdeSolver::UniPc2 => "unipc2",
    }
}

/// Report the discrete choices or continuous dimensions of an Omni action space.
pub(super) fn summarize_action_space(space: &ActionSpace) -> OmniActionSummary {
    match space {
        ActionSpace::Discrete { names } => {
            summarize_model_action(&WorldActionConfig::Discrete { num_actions: names.len() }, Some(space))
        }
        ActionSpace::Continuous { dim, .. } => {
            summarize_model_action(&WorldActionConfig::Continuous { dim: *dim }, Some(space))
        }
    }
}

pub(super) fn summarize_model_action(
    cfg: &WorldActionConfig,
    space: Option<&ActionSpace>,
) -> OmniActionSummary {
    let (kind, size, passive, names, low, high) = match cfg {
        WorldActionConfig::Discrete { num_actions } => (
            "discrete",
            *num_actions as u32,
            *num_actions == 1,
            match space {
                Some(ActionSpace::Discrete { names }) => Some(summary_classes(names)),
                _ => None,
            },
            None,
            None,
        ),
        WorldActionConfig::Continuous { dim } => {
            let (names, low, high) = match space {
                Some(ActionSpace::Continuous { names, low, high, .. }) => (
                    Some(summary_classes(names)),
                    Some(low.iter().take(100).copied().collect()),
                    Some(high.iter().take(100).copied().collect()),
                ),
                _ => (None, None, None),
            };
            ("continuous", *dim as u32, false, names, low, high)
        }
    };
    OmniActionSummary { kind: kind.into(), size, passive, names, low, high }
}

fn build_readiness_diagnostics(
    model: &OmniModelConfig,
    meta: &OmniWeightsMeta,
    has_ema: bool,
    vae_fingerprint: Option<&str>,
) -> (OmniCapabilities, Vec<String>) {
    let passive = matches!(model.action, WorldActionConfig::Discrete { num_actions: 1 });
    let action_kind = if passive {
        "passive"
    } else if model.action.is_continuous() {
        "continuous"
    } else {
        "discrete"
    };
    let capabilities = OmniCapabilities {
        temporal_memory: model.memory_channels > 0,
        occlusion_recovery: model.predictive_fusion,
        object_conditioned_dynamics: model.object_prior,
        latent_space: model.latent_space,
        reward_done_prediction: model.predict_reward_done,
        iou_quality_head: model.iou_head,
        nms_free_o2o: model.o2o_head,
        action_conditioned: !passive,
        action_kind: action_kind.into(),
        has_named_classes: !model.class_names.is_empty(),
        has_named_actions: meta.action_space.is_some(),
        has_ema_weights: has_ema,
    };

    let [w, h] = model.image_size;
    let pixel_area = (w as u64).saturating_mul(h as u64);
    let warnings = [
        (model.memory_channels == 0).then(|| format!(
            "SpatialMemoryCell is disabled (memory_channels=0): checkpoint only conditions on the last {} frame(s) and cannot retain occluded objects beyond its temporal context window",
            model.context_len
        )),
        (model.context_len <= 2).then(|| format!(
            "short temporal context window (context_len={}): limited velocity/acceleration context for fast-moving entities",
            model.context_len
        )),
        (!model.latent_space && pixel_area >= HIGH_RES_PIXEL_AREA).then(|| format!(
            "pixel-space high-resolution model ({w}x{h}, {} bottleneck tokens): quadratic O(N^2) attention compute and high-resolution feature-map VRAM scale much faster than VAE latent mode (latent_space=true)",
            ((w / 8) as u64).saturating_mul((h / 8) as u64)
        )),
        (!model.predictive_fusion).then(|| "predictive_fusion (PredictiveFusionGate) is disabled: World->Vision temporal occlusion recovery is inactive during streaming detection".into()),
        (!model.object_prior).then(|| "object_prior (ObjectPriorInjector) is disabled: Vision->World entity conditioning into dynamics is inactive".into()),
        passive.then(|| "single-action passive discrete space (size=1): counterfactual action-conditioned planning and MPC branching are inactive".into()),
        (!model.predict_reward_done).then(|| "reward/done head is disabled (predict_reward_done=false): neural reward and termination scoring are unavailable without external object objectives".into()),
        (model.latent_space && vae_fingerprint.is_none()).then(|| "latent-space checkpoint has no paired VAE fingerprint metadata (folo.omni.vae_fingerprint): caller must supply the matching WorldVae explicitly".into()),
        model.class_names.is_empty().then(|| format!(
            "class_names metadata is omitted (num_classes={}): dataset class-name ordering checks fall back to class-count only",
            model.num_classes
        )),
    ]
    .into_iter()
    .flatten()
    .collect();

    (capabilities, warnings)
}

fn build_inspect_result(policy: &PathPolicy, path: &Path) -> Result<InspectOmniModelResult, Error> {
    let info = read_omni_header(policy, path)?;
    let m = &info.meta.model;
    let [op_w, op_h] = m.operating_size();
    let (capabilities, readiness_warnings) =
        build_readiness_diagnostics(m, &info.meta, info.has_ema, info.vae_fingerprint.as_deref());
    let file_kind = match info.file_kind {
        FileKind::Weights => "weights",
        FileKind::Checkpoint => "checkpoint",
    };
    Ok(crate::map_fields!(info => InspectOmniModelResult {
        tensor_count, model_tensor_count, approx_weight_bytes, estimated_weights_bytes,
        estimated_context_bytes, file_bytes, vae_fingerprint;
        path: folo_api::json::path(&info.resolved_path),
        file_kind: file_kind.into(),
        dtype: info.dtype.as_str().into(),
        scale: m.scale.as_str().into(),
        image_size: [m.image_size[0] as u32, m.image_size[1] as u32],
        operating_size: [op_w as u32, op_h as u32],
        num_classes: m.num_classes as u32,
        class_names: summary_classes(&m.class_names),
        context_len: m.context_len as u32,
        latent_space: m.latent_space,
        latent_channels: m.latent_channels as u32,
        effective_downsample: m.effective_downsample() as u32,
        memory_channels: m.memory_channels as u32,
        has_object_prior: m.object_prior,
        has_predictive_fusion: m.predictive_fusion,
        has_reward_done: m.predict_reward_done,
        has_iou_head: m.iou_head,
        has_o2o: m.o2o_head,
        action_space: summarize_model_action(&m.action, info.meta.action_space.as_ref()),
        default_solver: solver_name(info.meta.default_solver).into(),
        default_denoise_steps: info.meta.default_denoise_steps as u32,
        format_spec: info.meta.spec,
        capabilities,
        readiness_warnings,
    }))
}
