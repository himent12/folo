//! `folo val`, `folo predict`, `folo profile` and `folo export`.
//!
//! - `mod.rs`: shared model loading, arg checks, atomic writes, and `val`.
//! - `diag.rs`: `folo val --diagnostics` / `--worst` per-image error diagnosis.
//! - `export.rs`: `folo export` (`.folo` and ONNX with independent dynamic axes and `folo2-*` support).
//! - `predict/`: `predict` (static images/folders, `--stdin-rgb24` / `--reset-tags`, HTTP/HTTPS MJPEG streams, ByteTrack `--track`, `--save`).
//! - `profile.rs`: `profile` (device/model preset profiler and latency-budget recommender).
//! - `tensor_cores.rs`: the note when `f16` runs without the GPU's tensor cores.
//! - `thresholds.rs`: calibrated per-class F1 threshold persistence (`--save-thresholds`) and loading (`--thresholds`).

mod diag;
mod export;
mod predict;
mod profile;
mod tensor_cores;
mod thresholds;

pub use export::export;
pub(crate) use export::{ExportSource, ExportTarget, fused_source_error};
pub use predict::predict;
pub(crate) use predict::{
    Inputs, cut_off_warning, image_line, problem_files, read_rgb24_record, resolve_classes,
};
pub use profile::profile;

use std::path::Path;
use std::sync::Arc;

use folo_api::json;
use folo_core::Device;
use folo_data::{Dataset, Split};
use folo_nn::io::ModelFile;
use folo_vision::predict::f16_unavailable;
use folo_vision::preset::{MultiViewMode, ResolvedInference, resolve_inference};
use folo_vision::train::{can_place, resolve_device};
use folo_vision::val::{ValConfig, check_config_detector, val_metrics, validate_detector};
use folo_vision::{Detector, Precision};
use serde_json::json;

use crate::bench::{rt_err, usage_err};
use crate::cli::{InferRuntimeArgs, PrecisionArg, ScoreArg, ValArgs, bounds};
use crate::engine::{engine_error, open_dataset_splits};
use crate::output::{CliError, ExitCode, Out, record_path};
use crate::weights::Epochs;

const TC_F16_NOTE: &str =
    "note: --tensor-cores only affects f16 inference (--half on a GPU); running without them";

pub(super) fn nn_error(command: &str, e: folo_nn::Error) -> CliError {
    engine_error(command, e.into())
}

/// A file that cannot be opened as a detector's: `invalid_weights` saying which task it is for, or that it is not a
/// weights file. Not for what fails later with a file of a task that `command` supports.
pub(crate) fn weights_error(command: &str, path: &Path, e: folo_nn::Error) -> CliError {
    let mut err = nn_error(command, e);
    if err.code == "invalid_weights" {
        if let Some(other_task) = crate::task::unsupported(command, path) {
            return other_task;
        }
        err.message = folo_api::codes::cap(
            &format!("{} is not a .folo weights file ({})", json::path(path), err.message),
            folo_api::codes::MAX_MESSAGE_CHARS,
        );
        err = err.hint(
            "pass a .folo file written by `folo train` (runs/<name>/weights/best.folo) or `folo export`",
        );
    }
    err
}

pub(crate) fn class_name(classes: &[String], class: u32) -> String {
    classes.get(class as usize).cloned().unwrap_or_else(|| class.to_string())
}

pub(super) fn invalid_config(command: &str, message: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", message)
        .hint(format!("see `folo describe {command} --json` for the accepted ranges"))
}

pub(super) fn check_unit(command: &str, flag: &str, v: f32) -> Result<(), CliError> {
    bounds::UNIT_INTERVAL
        .contains_f64(f64::from(v))
        .then_some(())
        .ok_or_else(|| invalid_config(command, format!("{flag} must be in 0..=1, got {v}")))
}

pub(super) fn check_pos(command: &str, flag: &str, v: u64) -> Result<(), CliError> {
    bounds::POSITIVE_INT
        .contains_u64(v)
        .then_some(())
        .ok_or_else(|| invalid_config(command, format!("{flag} must be at least 1")))
}

/// Prints the human-readable mAP/P/R table shared by `folo val` and `folo train` summaries.
pub(crate) fn print_metrics_table(
    out: Out,
    header_suffix: &str,
    all: Option<&folo_api::ValMetrics>,
    per_class: &[folo_api::ClassMetrics],
    names: &[String],
) {
    out.human(format!(
        "  {:<16} {:>7} {:>9} {:>7} {:>7}{header_suffix}",
        "class", "mAP50", "mAP50-95", "P", "R"
    ));
    let row = |label: &str, m50: f32, m50_95: f32, p: f32, r: f32| {
        out.human(format!("  {label:<16} {m50:>7.3} {m50_95:>9.3} {p:>7.3} {r:>7.3}"));
    };
    if let Some(m) = all {
        row("all", m.map50, m.map50_95, m.precision, m.recall);
    }
    for c in per_class {
        row(&class_name(names, c.class), c.map50, c.map50_95, c.precision, c.recall);
    }
}

pub(super) fn precision_of(model: &Detector) -> &'static str {
    if model.int8().is_some() {
        "int8"
    } else if model.dtype() == Precision::F16.dtype() {
        Precision::F16.as_str()
    } else {
        Precision::F32.as_str()
    }
}

/// Check the inference canvas side and name the offending flag in a usage error.
pub(crate) fn check_infer_imgsz_usage(imgsz: u32, from: &str) -> Result<(), CliError> {
    bounds::INFER_IMGSZ.contains_u64(u64::from(imgsz)).then_some(()).ok_or_else(|| {
        usage_err(format!("{from} {imgsz} must be a multiple of 32 in 32..={}", bounds::INFER_IMGSZ_MAX))
    })
}

pub(super) fn check_fusion_iou(v: f32) -> Result<(), CliError> {
    bounds::UNIT_INTERVAL
        .contains_f64(f64::from(v))
        .then_some(())
        .ok_or_else(|| usage_err(format!("--fusion-iou must be in 0..=1, got {v}")))
}

pub(super) fn has_explicit(explicit: &[String], id: &str) -> bool {
    explicit.iter().any(|s| s == id)
}

fn check_auto_batch(command: &str, auto_size: bool, batch: u32) -> Result<(), CliError> {
    if auto_size && batch != 1 {
        Err(invalid_config(command, "--auto-size requires --batch 1"))
    } else {
        Ok(())
    }
}

fn check_val_views(args: &ValArgs) -> Result<(), CliError> {
    check_paired_size("val", args.imgsz, args.paired_imgsz)?;
    check_auto_batch("val", args.auto_size, args.batch)
}

pub(super) use crate::output_file::{ensure_parent, write_atomic};

/// A model and the epochs of the file it was read from. A running training can replace that file at any time.
type Opened = (Detector, Option<Epochs>);

/// Opens weights for inference (EMA when present, fused) on `rt.device` in the requested precision.
pub(super) fn open_model(
    command: &str,
    path: &Path,
    rt: &InferRuntimeArgs,
    shape: &str,
) -> Result<Opened, CliError> {
    let path = &crate::weights::resolve(path)?;
    if rt.precision == Some(PrecisionArg::Int8) {
        return open_int8(command, path, &rt.device, rt.tensor_cores);
    }
    let (device, precision) = place(command, rt)?;
    let file = ModelFile::open(path).map_err(|e| weights_error(command, path, e))?;
    folo_vision::precompile::precompile_inference(&file, device, precision.dtype(), command, shape);
    let model = Detector::from_file_for_inference(&file, device, precision.dtype())
        .map_err(|e| nn_error(command, e))?;
    Ok((model, Epochs::of(&file)))
}

/// The device and the precision that the flags of `folo <command>` ask for: `f32` where `f16` cannot run.
pub(crate) fn place(command: &str, rt: &InferRuntimeArgs) -> Result<(Device, Precision), CliError> {
    let half = rt.half || rt.precision == Some(PrecisionArg::F16);
    if rt.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    crate::engine::init_device(&rt.device);
    let device = resolve_device(&rt.device).map_err(|e| engine_error(command, e))?;
    can_place(device).map_err(|e| engine_error(command, e))?;
    let fallback = half.then(|| f16_unavailable(device)).flatten();
    if let Some(why) = &fallback {
        eprintln!("note: --half: {why}");
    }
    let precision = if half && fallback.is_none() { Precision::F16 } else { Precision::F32 };
    if precision != Precision::F16 {
        if rt.tensor_cores {
            eprintln!("{TC_F16_NOTE}");
        }
    } else if let Some(ctx) = folo_gpu::context_for(device)
        && !ctx.tensor_cores()
    {
        let can_run = || folo_gpu::kernels::coop::adapter_unavailable_reason(ctx.adapter()).is_none();
        if let Some(note) = tensor_cores::note(rt.tensor_cores, &ctx.tensor_cores_status(), can_run) {
            eprintln!("{note}");
        }
    }
    Ok((device, precision))
}

fn open_int8(command: &str, path: &Path, device: &str, tensor_cores: bool) -> Result<Opened, CliError> {
    if !matches!(device.trim().to_ascii_lowercase().as_str(), "auto" | "" | "cpu") {
        return Err(usage_err(format!("--precision int8 runs on the CPU, not --device {device}"))
            .hint("pass --device cpu (or auto)"));
    }
    if let Some(note) =
        int8_kernel_note(&folo_server::system::cpu_simd(), crate::doctor::SimdOverrides::from_env())
    {
        eprintln!("{note}");
    }
    if tensor_cores {
        eprintln!("{TC_F16_NOTE}");
    }
    let file = ModelFile::open(path).map_err(|e| weights_error(command, path, e))?;
    let cal_err = |why: String| {
        rt_err("invalid_weights", format!("{}: {why}", json::path(path)))
            .hint("run `folo quantize --model <weights> --data <dataset>` and use the file it writes")
    };
    let cal = match folo_vision::model::quant::Calibration::from_metadata(file.metadata()) {
        Ok(Some(cal)) => cal,
        Ok(None) => return Err(cal_err("no int8 calibration".into())),
        Err(e) => return Err(cal_err(format!("unreadable int8 calibration ({e})"))),
    };
    let cpu = resolve_device("cpu").map_err(|e| engine_error(command, e))?;
    let mut model = Detector::from_file_for_inference(&file, cpu, Precision::F32.dtype())
        .map_err(|e| nn_error(command, e))?;
    model.set_int8(Some(cal)).map_err(|e| cal_err(e.to_string()))?;
    Ok((model, Epochs::of(&file)))
}

/// Returns a stderr note when `--precision int8` is not running on a fast VNNI kernel.
fn int8_kernel_note(
    simd: &folo_server::system::CpuSimd,
    overrides: crate::doctor::SimdOverrides,
) -> Option<String> {
    if simd.int8_fast {
        return None;
    }
    let active = overrides.active_names();
    let (has_x86, has_vnni) =
        (simd.avx2 || simd.avx_vnni || simd.avx512_vnni, simd.avx_vnni || simd.avx512_vnni);
    let extra =
        |show: bool| if show { format!("; overrides set: {}", active.join(", ")) } else { String::new() };
    let (why, tail) = if simd.int8_kernel == "portable" {
        if overrides.scalar && has_x86 {
            (
                format!("fast SIMD disabled by FOLO_Q8_SCALAR{}", extra(active.len() > 1)),
                "expect slower than f32",
            )
        } else {
            ("this CPU lacks AVX-512 VNNI, AVX-VNNI, and AVX2".into(), "expect several times slower than f32")
        }
    } else if overrides.no_vnni && has_vnni {
        (format!("VNNI disabled by FOLO_Q8_NO_VNNI{}", extra(active.len() > 1)), "slower than VNNI")
    } else {
        (
            format!("this CPU lacks AVX-512 VNNI / AVX-VNNI{}", extra(!active.is_empty() && has_x86)),
            "slower than VNNI",
        )
    };
    Some(format!("note: --precision int8: using {} kernel ({why}); {tail}", simd.int8_kernel))
}

pub(super) fn check_iou_args(command: &str, iou_alpha: f32, iou_rank_blend: f32) -> Result<(), CliError> {
    if !bounds::IOU_ALPHA.contains_f64(f64::from(iou_alpha)) {
        return Err(invalid_config(command, format!("--iou-alpha must be in [0, 1), got {iou_alpha}")));
    }
    check_unit(command, "--iou-rank-blend", iou_rank_blend)?;
    if iou_rank_blend > 0.0 && iou_alpha > 0.0 {
        return Err(invalid_config(
            command,
            format!(
                "--iou-rank-blend ({iou_rank_blend}) requires --iou-alpha 0.0, got --iou-alpha {iou_alpha}"
            ),
        ));
    }
    Ok(())
}

pub(super) fn check_edge_max_area_frac(command: &str, frac: Option<f32>) -> Result<(), CliError> {
    if let Some(v) = frac
        && !bounds::EDGE_MAX_AREA_FRAC.contains_f64(f64::from(v))
    {
        return Err(invalid_config(command, format!("--edge-max-area-frac must be in (0, 1], got {v}")));
    }
    Ok(())
}

pub(crate) fn load_edge_table(
    command: &str,
    path: Option<&Path>,
    refine_edges: bool,
) -> Result<Option<Arc<folo_vision::LoadedEdgeTable>>, CliError> {
    let Some(path) = path else { return Ok(None) };
    if !refine_edges {
        return Err(invalid_config(command, "--edge-table requires --refine-edges"));
    }
    let shown = thresholds::InputFile::Edge(command).check(path)?;
    let table = folo_vision::LoadedEdgeTable::from_json_file(path)
        .map_err(|e| invalid_config(command, format!("--edge-table {shown}: {e}")))?;
    Ok(Some(Arc::new(table)))
}

pub(crate) fn load_rank_table(
    command: &str,
    path: Option<&Path>,
    explicit_score: Option<ScoreArg>,
    iou_alpha: f32,
) -> Result<Option<Arc<folo_vision::LoadedRankTable>>, CliError> {
    let Some(path) = path else { return Ok(None) };
    if let Some(score) = explicit_score
        && score != ScoreArg::DflRank
    {
        return Err(invalid_config(
            command,
            format!(
                "--rank-table requires --score dfl-rank, got --score {}",
                folo_vision::fusion::ScoreRule::from(score).as_str()
            ),
        ));
    }
    let shown = thresholds::InputFile::Rank(command).check(path)?;
    let table = folo_vision::LoadedRankTable::from_file(path)
        .map_err(|e| invalid_config(command, format!("--rank-table {shown}: {e}")))?;
    if table.is_iou_aware() && iou_alpha > 0.0 {
        return Err(invalid_config(
            command,
            format!("27-feature IoU --rank-table requires --iou-alpha 0.0, got --iou-alpha {iou_alpha}"),
        ));
    }
    Ok(Some(Arc::new(table)))
}

/// Validates `--conf`, `--iou`, `--max-det`, `--imgsz`, and optional `--batch` upfront.
pub(crate) fn check_infer_args(
    command: &str,
    conf: f32,
    iou: f32,
    max_det: u32,
    imgsz: Option<u32>,
    imgsz_bounds: bounds::NumericBounds,
    batch: Option<u32>,
) -> Result<(), CliError> {
    check_unit(command, "--conf", conf)?;
    check_unit(command, "--iou", iou)?;
    check_pos(command, "--max-det", u64::from(max_det))?;
    check_imgsz(command, imgsz, imgsz_bounds)?;
    if let Some(b) = batch {
        check_pos(command, "--batch", u64::from(b))?;
    }
    Ok(())
}

fn check_imgsz(
    command: &str,
    imgsz: Option<u32>,
    imgsz_bounds: bounds::NumericBounds,
) -> Result<(), CliError> {
    if let Some(s) = imgsz
        && !imgsz_bounds.contains_u64(u64::from(s))
    {
        let msg = match imgsz_bounds.max {
            Some(bounds::BoundValue::Int(max)) => {
                format!("--imgsz must be a multiple of 32 in 32..={max}, got {s}")
            }
            _ => format!("--imgsz must be a positive multiple of 32, got {s}"),
        };
        return Err(invalid_config(command, msg));
    }
    Ok(())
}

/// Return the four pyramid sides after checking bounds and incompatible modes, or None if omitted.
pub(super) fn pyramid_sizes(
    command: &str,
    sizes: &[u32],
    adaptive: bool,
    adaptive_pair: bool,
) -> Result<Option<[u32; 4]>, CliError> {
    if sizes.is_empty() {
        return Ok(None);
    }
    let sides: [u32; 4] = sizes.try_into().map_err(|_| {
        invalid_config(command, "--pyramid-sizes needs exactly four comma-separated sides".to_string())
    })?;
    for side in sides {
        if !bounds::INFER_IMGSZ.contains_u64(u64::from(side)) {
            return Err(invalid_config(
                command,
                format!("--pyramid-sizes requires multiples of 32 in 32..=8192, got {side}"),
            ));
        }
    }
    if adaptive_pair && !sides.windows(2).all(|s| s[0] < s[1]) {
        return Err(invalid_config(command, "--adaptive-pair requires four strictly increasing sizes"));
    }
    if adaptive && sides[..3].iter().any(|&s| s >= sides[3]) {
        return Err(invalid_config(command, "--adaptive-pyramid requires the fourth size to be the largest"));
    }
    Ok(Some(sides))
}

/// View flags after checking the sizes. Tiling and scale TTA are prediction-only fallbacks.
#[derive(Clone, Copy)]
struct Views {
    auto_size: bool,
    fit_area: bool,
    paired: Option<u32>,
    pyramid: Option<[u32; 4]>,
    refine_pyramid: bool,
    adaptive_pyramid: bool,
    adaptive_pair: bool,
    tta_hflip: bool,
}

#[derive(Default)]
struct ViewCounts {
    canvases: folo_vision::val::CanvasCounts,
    fourth: usize,
    chosen: [usize; 3],
}

impl Views {
    fn mode(&self, fallback: MultiViewMode) -> MultiViewMode {
        if self.pyramid.is_some() {
            MultiViewMode::Pyramid
        } else if self.paired.is_some() {
            MultiViewMode::Paired
        } else {
            fallback
        }
    }

    fn shape(&self, mut shape: String, rect: bool) -> String {
        if self.auto_size {
            shape.push_str(" auto-size");
        } else if self.fit_area {
            shape.push_str(" fit-area");
        } else if rect {
            shape.push_str(" rect");
        } else if let Some(side) = self.paired {
            shape.push_str(&format!(" paired {side}"));
        } else if let Some(sides) = self.pyramid {
            shape.push_str(&format!(" pyramid {sides:?}"));
        }
        if self.tta_hflip {
            shape.push_str(" tta-hflip");
        }
        shape
    }

    fn override_size(&self, model: &Detector) -> Result<Option<u32>, folo_vision::Error> {
        if self.auto_size { model.max_auto_size().map(Some) } else { Ok(self.pyramid.map(|s| s[0])) }
    }

    fn report(
        &self,
        out: Option<Out>,
        record: &mut serde_json::Value,
        counts: &ViewCounts,
        resolved: &ResolvedInference,
    ) {
        let say = |msg: String| {
            if let Some(o) = out {
                o.human(msg);
            }
        };
        let validation = resolved.task == folo_api::InferenceTask::Val;
        let imgsz = resolved.imgsz;
        if self.auto_size {
            if validation {
                record["imgsz"] = serde_json::Value::Null;
            }
            report_auto_size(out, record, &counts.canvases);
        } else if self.fit_area {
            record["fit_area"] = json!(true);
            say(format!("fit one view to a {imgsz}×{imgsz} pixel budget per image"));
        } else if validation && resolved.rect {
            record["rect"] = json!(true);
            say("trimmed padding for batches with matching canvas sizes".into());
        }
        if resolved.refine_edges {
            record["refine_edges"] = json!(true);
            say("refined box edges from RGB pixels".into());
        } else if let Some(side) = self.paired {
            record["paired_imgsz"] = json!(side);
            say(format!("paired square views at {imgsz}px and {side}px mirrored"));
        } else if let Some(sides) = self.pyramid {
            report_pyramid(
                out,
                record,
                sides,
                self.refine_pyramid,
                self.adaptive_pyramid.then_some(counts.fourth),
                self.adaptive_pair.then_some(counts.chosen),
            );
        }
        if self.tta_hflip {
            record["tta_hflip"] = json!(true);
            let note = match (
                self.pyramid.is_some(),
                self.adaptive_pair,
                self.adaptive_pyramid,
                self.paired.is_some(),
            ) {
                (true, true, _, _) => "horizontal-flip TTA enabled (4 views: adaptive 2 scales × 2 flips)",
                (true, false, true, _) => {
                    "horizontal-flip TTA enabled (6–8 views: adaptive 3–4 scales × 2 flips)"
                }
                (true, false, false, _) => "horizontal-flip TTA enabled (8 views: 4 scales × 2 flips)",
                (false, _, _, true) => "horizontal-flip TTA enabled (4 views: 2 scales × 2 flips)",
                (false, _, _, false) => "horizontal-flip TTA enabled (2 views: original + mirrored)",
            };
            say(note.into());
        }
    }
}

fn report_pyramid(
    out: Option<Out>,
    record: &mut serde_json::Value,
    sides: [u32; 4],
    refined: bool,
    fourth: Option<usize>,
    chosen: Option<[usize; 3]>,
) {
    record["pyramid_sizes"] = json!(sides);
    if refined || fourth.is_some() || chosen.is_some() {
        record["refine_pyramid"] = json!(true);
    }
    let msg = if let Some(counts) = chosen {
        record["adaptive_pair"] = json!(true);
        record["second_view_images"] = json!(counts);
        format!(
            "adaptive pair from {} px, second views at {:?} px on {counts:?} images respectively, scores and edges refined",
            sides[0],
            &sides[1..]
        )
    } else if let Some(n) = fourth {
        record["adaptive_pyramid"] = json!(true);
        record["fourth_view_images"] = json!(n);
        let unit = if n == 1 { "image" } else { "images" };
        format!("adaptive pyramid at {sides:?} px, fourth view on {n} {unit}, scores and edges refined")
    } else {
        let mode = if refined { ", scores and edges refined" } else { "" };
        format!("four square views at {sides:?} px, second and fourth mirrored{mode}")
    };
    if let Some(o) = out {
        o.human(msg);
    }
}

/// Check both canvas sizes when a mirrored view is requested.
pub(super) fn check_paired_size(
    command: &str,
    base: Option<u32>,
    mirror: Option<u32>,
) -> Result<(), CliError> {
    if let Some(side) = mirror {
        for (flag, size) in [("--paired-imgsz", Some(side)), ("--imgsz", base)] {
            if let Some(s) = size
                && !bounds::INFER_IMGSZ.contains_u64(u64::from(s))
            {
                return Err(invalid_config(
                    command,
                    format!("{flag} for paired views must be a multiple of 32 in 32..=8192, got {s}"),
                ));
            }
        }
    }
    Ok(())
}

fn report_auto_size(
    out: Option<Out>,
    record: &mut serde_json::Value,
    counts: &folo_vision::val::CanvasCounts,
) {
    let images: usize = counts.values().sum();
    let pixels: f64 = counts.iter().map(|(&[w, h], &n)| f64::from(w * h) * n as f64).sum();
    let mean = pixels / images.max(1) as f64;
    record["auto_size"] = json!(true);
    record["mean_input_pixels"] = json!(mean);
    record["canvases"] = json!(
        counts
            .iter()
            .map(|(&[w, h], &n)| { json!({ "width": w, "height": h, "images": n }) })
            .collect::<Vec<_>>()
    );
    if let Some(out) = out {
        out.human(format!("one RGB-selected canvas per image, {mean:.0} input pixels on average"));
    }
}

/// Validates shared `ValArgs` / `PredictArgs` fields and builds `(Views, PresetOverrides)`.
macro_rules! prepare_common_infer {
    ($cmd:expr, $a:expr, $imgsz_bounds:expr, $rect_override:expr, $check_views:path) => {{
        let cmd: &str = $cmd;
        let a = &$a;
        crate::infer::check_fusion_iou(a.fusion.fusion_iou.unwrap_or(folo_vision::fusion::FUSION_IOU))?;
        crate::infer::check_iou_args(cmd, a.iou_alpha, a.iou_rank_blend)?;
        crate::infer::check_edge_max_area_frac(cmd, a.edge_max_area_frac)?;
        let rank_table = crate::infer::load_rank_table(cmd, a.rank_table.as_deref(), a.score, a.iou_alpha)?;
        let edge_table = crate::infer::load_edge_table(cmd, a.edge_table.as_deref(), a.refine_edges)?;
        crate::infer::check_infer_args(
            cmd,
            a.conf,
            a.iou.unwrap_or(folo_vision::preset::FAST_IOU),
            a.max_det,
            a.imgsz,
            $imgsz_bounds,
            Some(a.batch),
        )?;
        // Predict and val report invalid combinations in different orders.
        $check_views(a)?;
        let pyramid =
            crate::infer::pyramid_sizes(cmd, &a.pyramid_sizes, a.adaptive_pyramid, a.adaptive_pair)?;
        let views = crate::infer::Views {
            auto_size: a.auto_size,
            fit_area: a.fit_area,
            paired: a.paired_imgsz,
            pyramid,
            refine_pyramid: a.refine_pyramid,
            adaptive_pyramid: a.adaptive_pyramid,
            adaptive_pair: a.adaptive_pair,
            tta_hflip: a.tta_hflip,
        };
        let overrides = folo_vision::preset::PresetOverrides {
            imgsz: a.imgsz,
            rect: $rect_override,
            conf: crate::infer::has_explicit(&a.explicit, "conf").then_some(a.conf),
            iou: a.iou,
            max_det: crate::infer::has_explicit(&a.explicit, "max_det").then_some(a.max_det as usize),
            head: a.head.map(Into::into),
            fusion: a.fusion.fusion.map(Into::into),
            fusion_iou: a.fusion.fusion_iou,
            score: a.score.map(Into::into),
            iou_alpha: crate::infer::has_explicit(&a.explicit, "iou_alpha").then_some(a.iou_alpha),
            iou_rank_blend: crate::infer::has_explicit(&a.explicit, "iou_rank_blend")
                .then_some(a.iou_rank_blend),
            rank_table,
            refine_edges: crate::infer::profile::toggle(a.refine_edges, a.no_refine_edges),
            edge_max_area_frac: a.edge_max_area_frac,
            edge_table,
            ignore_embedded_tables: a.no_embedded_tables,
            multi_view: views.mode(folo_vision::preset::MultiViewMode::SinglePass),
            ..folo_vision::preset::PresetOverrides::default()
        };
        Ok::<_, crate::output::CliError>((views, overrides))
    }};
}
pub(super) use prepare_common_infer;

/// What `--agnostic-nms` still does for a one-to-one head.
fn agnostic_note(head: folo_vision::model::HeadMode) -> Option<String> {
    (head == folo_vision::model::HeadMode::O2o).then(|| {
        "the o2o head runs no NMS, so --agnostic-nms only applies where several views or tiles are merged"
            .into()
    })
}

pub fn val(args: ValArgs, out: Out) -> Result<(), CliError> {
    if let Some(file) = crate::task::open(&args.model) {
        return file.val(&args, out);
    }
    let eng = |e| engine_error("val", e);
    let imgsz_bounds = if args.fit_area { bounds::INFER_IMGSZ } else { bounds::VAL_IMGSZ };
    let (views, ov) =
        prepare_common_infer!("val", args, imgsz_bounds, args.rect.then_some(true), check_val_views)?;
    let pyramid = views.pyramid;
    let diag_settings = diag::check_diag_args(&args)?;
    let (save_th, save_js) = (args.save_thresholds.as_deref(), args.save_json.as_deref());
    thresholds::check_save_thresholds_path(save_th, &args.model, save_js)?;
    for (flag, path) in
        [("--rank-table", args.rank_table.as_deref()), ("--edge-table", args.edge_table.as_deref())]
    {
        thresholds::check_table_output_collisions(flag, path, save_th, save_js)?;
    }
    let resolved_model = crate::weights::resolve(&args.model)?;
    if resolved_model != args.model {
        thresholds::check_save_thresholds_path(save_th, &resolved_model, save_js)?;
    }
    let shape =
        views.shape(format!("imgsz {:?} batch {} head {:?}", args.imgsz, args.batch, args.head), args.rect);
    let (model, epochs) = open_model("val", &resolved_model, &args.runtime, &shape)?;
    let mut checkpoint = model.checkpoint_profile();
    if let Some(size) = views.override_size(&model).map_err(eng)? {
        checkpoint.imgsz = size;
    }
    let resolved =
        resolve_inference(&checkpoint, Some(args.preset.into()), folo_api::InferenceTask::Val, &ov)
            .and_then(|r| r.with_model_tables(&model))
            .map_err(eng)?;
    let imgsz = resolved.imgsz;
    if args.fit_area && !bounds::INFER_IMGSZ.contains_u64(u64::from(imgsz)) {
        return Err(invalid_config(
            "val",
            format!("--fit-area needs --imgsz in 32..=8192 in steps of 32, model default is {imgsz}"),
        ));
    }
    let split: Split = args.split.into();
    let (ds, _) = open_dataset_splits(&args.data, folo_data::Format::Auto, &[split])?;
    let part = ds.split(split);
    if part.is_empty() {
        let hint = if !ds.report.issues.is_empty() {
            json::cli_command(
                "run `folo dataset check {data}` to inspect missing/corrupt images or malformed labels",
                &[("data", Path::new(&args.data))],
            )
        } else {
            "pass --split train, val or test for a split that has images".into()
        };
        // The report can also have problems of other splits. This one names its split.
        let missing = format!("{} path ", split.as_str());
        let why = ds.report.issues.iter().find(|i| i.message.starts_with(&missing));
        let why = why.map(|i| format!(": {}", i.message)).unwrap_or_default();
        let message = format!("{} has no {} images{why}", json::path(&args.data), split.as_str());
        return Err(rt_err("invalid_dataset", message).hint(hint));
    }
    if let Some(warning) = ds.report.left_out_warning() {
        out.human(format!("warning: {warning}"));
    }
    let mut cfg = ValConfig {
        imgsz,
        samples: 0,
        workers: args.workers.unwrap_or_else(folo_vision::train::default_workers),
        keep_detections: args.coco || save_js.is_some() || diag_settings.is_some(),
        tta_hflip: args.tta_hflip,
        ..resolved.val_config(args.batch as usize)
    };
    cfg.nms.agnostic = args.agnostic_nms;
    check_config_detector(&model, part.class_names().len(), &cfg).map_err(eng)?;
    let coco_ctx = if args.coco || save_js.is_some() {
        let gt = crate::coco::ground_truth(&args.data, split)?;
        let cats = crate::coco::validate_categories(
            &args.data,
            &gt,
            &ds.classes,
            &ds.report.issues,
            model.classes(),
        )?;
        Some((gt, cats))
    } else {
        if ds.classes != model.classes() {
            out.human(format!(
                "warning: the dataset's classes {:?} differ from the model's {:?}; class ids are compared as is",
                ds.classes,
                model.classes()
            ));
        }
        None
    };
    let (device, precision, head) = (model.device().to_string(), precision_of(&model), resolved.head);
    if let Some(path) = save_js {
        crate::coco::prepare_results(path)?;
    }
    if let Some(path) = save_th {
        thresholds::check_save_thresholds_path(Some(path), &resolved_model, save_js)?;
        thresholds::create_parent(path)?;
    }
    use folo_vision::val as v;
    let dataset = Arc::new(part.clone());
    let mut view_counts = ViewCounts::default();
    let r = if let Some(sides) = pyramid {
        if args.adaptive_pair {
            v::validate_adaptive_pair_detector(&model, dataset, &cfg, sides).map(|(r, c)| {
                view_counts.chosen = c;
                r
            })
        } else if args.adaptive_pyramid {
            v::validate_adaptive_pyramid_detector(&model, dataset, &cfg, sides).map(|(r, n)| {
                view_counts.fourth = n;
                r
            })
        } else if args.refine_pyramid {
            v::validate_refined_pyramid_detector(&model, dataset, &cfg, sides)
        } else {
            v::validate_pyramid_detector(&model, dataset, &cfg, sides)
        }
    } else if let Some(side) = args.paired_imgsz {
        v::validate_paired_detector(&model, dataset, &cfg, side)
    } else if args.auto_size {
        v::validate_auto_size_detector(&model, dataset, &cfg, resolved.refine_edges).map(|(r, c)| {
            view_counts.canvases = c;
            r
        })
    } else if args.fit_area {
        v::validate_fit_area_detector(&model, dataset, &cfg, resolved.refine_edges)
    } else if resolved.rect {
        v::validate_rect_detector(&model, dataset, &cfg, resolved.refine_edges)
    } else if resolved.refine_edges {
        v::validate_refined_edges_detector(&model, dataset, &cfg)
    } else {
        validate_detector(&model, dataset, &cfg)
    }
    .map_err(eng)?;
    let (m, cal, names) = (val_metrics(&r.report), r.thresholds(), model.classes());
    if let Some(path) = save_th {
        let settings = thresholds::ThresholdSettings::from_resolved(&resolved);
        thresholds::save_thresholds(path, cal, names, &settings)?;
    }
    let (mut coco, mut coco_text) = (serde_json::Value::Null, None);
    if let Some((gt, cats)) = &coco_ctx {
        if let Some(path) = save_js {
            let n = crate::coco::write_results(path, gt, cats, part, &r.detections)?;
            out.human(format!("wrote {n} detections to {}", json::path(path)));
        }
        if args.coco {
            let c = crate::coco::evaluate(gt, cats, part, &r.detections);
            let s = &c.stats;
            let pc: Vec<_> = s
                .per_class
                .iter()
                .map(|p| json!({ "class": p.class, "name": class_name(names, p.class), "truths": p.truths, "ap": p.ap, "ap50": p.ap50 }))
                .collect();
            coco = json!({
                "ap": s.ap, "ap50": s.ap50, "ap75": s.ap75, "ap_small": s.ap_small, "ap_medium": s.ap_medium,
                "ap_large": s.ap_large, "ar1": s.ar1, "ar10": s.ar10, "ar100": s.ar100, "ar_small": s.ar_small,
                "ar_medium": s.ar_medium, "ar_large": s.ar_large, "images": s.images, "truths": s.truths,
                "crowd": s.crowd, "detections": s.detections, "missing_images": c.missing_images,
                "annotations": json::path(&gt.path), "per_class": pc,
            });
            coco_text = Some(s.summary());
        }
    }
    let diag_out = diag_settings.map(|s| s.diagnose(part, &ds.root, &r.detections, args.coco));
    let per_class: Vec<_> = m
        .per_class
        .iter()
        .map(|c| json!({ "class": c.class, "name": class_name(names, c.class), "map50": c.map50, "map50_95": c.map50_95, "precision": c.precision, "recall": c.recall }))
        .collect();
    let mut effective = resolved.to_api();
    if args.fit_area || args.auto_size {
        effective.rect = true;
    }
    if args.agnostic_nms {
        effective.notes.extend(agnostic_note(head));
    }
    let mut record = json!({
        "model": json::path(&args.model), "data": json::path(&args.data), "split": split.as_str(),
        "imgsz": imgsz, "images": r.report.num_images, "skipped_images": ds.report.left_out(),
        "boxes": r.report.num_truths,
        "map50": m.map50, "map50_95": m.map50_95, "precision": m.precision, "recall": m.recall,
        "best_f1_conf": m.best_f1_conf, "thresholds": thresholds::thresholds_json(cal, names),
        "per_class": per_class, "device": device, "dtype": precision, "head": head,
        "preset": effective.preset, "fusion": cfg.nms.fusion.as_str(), "score": cfg.nms.score.as_str(),
        "iou_alpha": cfg.iou_alpha, "effective": effective, "seconds": r.seconds, "coco": coco,
    });
    Epochs::report(epochs.as_ref(), &mut record);
    if cfg.nms.iou_rank_blend > 0.0 {
        record["iou_rank_blend"] = json!(cfg.nms.iou_rank_blend);
    }
    if args.agnostic_nms {
        record["agnostic_nms"] = json!(true);
    }
    thresholds::report_tables(&mut record, &resolved, args.rank_table.as_deref(), args.edge_table.as_deref());
    views.report(Some(out), &mut record, &view_counts, &resolved);
    if let Some(path) = save_th {
        record["thresholds_saved"] = json!(record_path(path));
    }
    if let Some(d) = &diag_out {
        record["diagnostics"] = json!(d);
    }
    out.record(&record);
    profile::print_effective_human(out, &effective);
    let size = if args.auto_size { "automatic sizes".to_string() } else { format!("{imgsz}px") };
    let trained = epochs.map_or(String::new(), |e| format!(" ({e})"));
    out.human(format!(
        "{}{trained} on {} ({} images, {} boxes) at {size} on {device} ({precision}, head {head}) in {:.1}s",
        json::path(&args.model),
        split.as_str(),
        r.report.num_images,
        r.report.num_truths,
        r.seconds
    ));
    let at = m.best_f1_conf.map_or(String::new(), |c| format!("  (P and R at conf {c:.3}, the best F1)"));
    print_metrics_table(out, &at, Some(&m), &m.per_class, names);
    out.human_lines(thresholds::human_val_lines(cal, names, save_th));
    if let Some(text) = coco_text {
        out.human_lines(["COCOeval (pycocotools-exact, original-image boxes):", text.trim_end()]);
    }
    if let Some(d) = diag_out {
        out.human_lines(diag::human_lines(&d));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_infer_args_validates_thresholds_and_sizes() {
        check_infer_args("predict", 0.0, 0.0, 1, Some(32), bounds::INFER_IMGSZ, None).unwrap();
        check_infer_args("predict", 1.0, 1.0, 300, Some(8192), bounds::INFER_IMGSZ, None).unwrap();
        check_infer_args("val", 1.0, 1.0, 300, Some(8224), bounds::VAL_IMGSZ, Some(1)).unwrap();

        for (conf, iou, max_det, imgsz, imgsz_bounds, batch, flag) in [
            (-0.01, 0.5, 10, None, bounds::INFER_IMGSZ, None, "--conf"),
            (1.01, 0.5, 10, None, bounds::INFER_IMGSZ, None, "--conf"),
            (f32::NAN, 0.5, 10, None, bounds::INFER_IMGSZ, None, "--conf"),
            (f32::INFINITY, 0.5, 10, None, bounds::INFER_IMGSZ, None, "--conf"),
            (0.25, -0.1, 10, None, bounds::INFER_IMGSZ, None, "--iou"),
            (0.25, 1.5, 10, None, bounds::INFER_IMGSZ, None, "--iou"),
            (0.25, f32::NAN, 10, None, bounds::INFER_IMGSZ, None, "--iou"),
            (0.25, 0.7, 0, None, bounds::INFER_IMGSZ, None, "--max-det"),
            (0.25, 0.7, 10, Some(0), bounds::INFER_IMGSZ, None, "--imgsz"),
            (0.25, 0.7, 10, Some(33), bounds::INFER_IMGSZ, None, "--imgsz"),
            (0.25, 0.7, 10, Some(8224), bounds::INFER_IMGSZ, None, "--imgsz"),
            (0.25, 0.7, 10, Some(33), bounds::VAL_IMGSZ, Some(1), "--imgsz"),
            (0.25, 0.7, 10, Some(64), bounds::VAL_IMGSZ, Some(0), "--batch"),
        ] {
            let e = check_infer_args("predict", conf, iou, max_det, imgsz, imgsz_bounds, batch).unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "invalid_config"), "{flag}: {e:?}");
            assert!(
                e.message.contains(flag)
                    && e.hint.as_deref().is_some_and(|h| h.contains("folo describe predict --json"))
            );
        }
    }

    #[test]
    fn int8_kernel_note_names_active_kernel_and_overrides() {
        use crate::doctor::SimdOverrides;
        use folo_server::system::CpuSimd;

        let mk = |avx2, avx_vnni, neon, int8_fast, k: &str| CpuSimd {
            avx2,
            avx_vnni,
            avx512_vnni: false,
            neon,
            int8_fast,
            int8_kernel: k.into(),
        };
        let ov = |scalar, no_vnni, no_avx512| SimdOverrides { scalar, no_vnni, no_avx512 };
        assert_eq!(int8_kernel_note(&mk(true, true, false, true, "AVX-VNNI"), ov(false, false, false)), None);

        let cases: &[(_, _, &[&str], &[&str])] = &[
            (
                mk(true, true, false, false, "AVX2"),
                ov(false, true, false),
                &["AVX2", "FOLO_Q8_NO_VNNI"],
                &["portable"],
            ),
            (
                mk(true, true, false, false, "portable"),
                ov(true, false, false),
                &["portable", "FOLO_Q8_SCALAR"],
                &["lacks"],
            ),
            (
                mk(true, false, false, false, "portable"),
                ov(true, true, false),
                &["disabled by FOLO_Q8_SCALAR;", "overrides set: FOLO_Q8_SCALAR, FOLO_Q8_NO_VNNI"],
                &[],
            ),
            (
                mk(true, false, false, false, "AVX2"),
                ov(false, false, false),
                &["using AVX2 kernel", "lacks AVX-512 VNNI / AVX-VNNI"],
                &[],
            ),
            (
                mk(true, false, false, false, "AVX2"),
                ov(false, false, true),
                &["lacks AVX-512 VNNI / AVX-VNNI; overrides set: FOLO_Q8_NO_AVX512"],
                &[],
            ),
            (
                mk(false, false, true, false, "portable"),
                ov(false, true, false),
                &["portable"],
                &["FOLO_Q8_NO_VNNI"],
            ),
        ];
        for &(ref simd, o, has, lacks) in cases {
            let note = int8_kernel_note(simd, o).unwrap();
            assert!(
                has.iter().all(|s| note.contains(s)) && lacks.iter().all(|s| !note.contains(s)),
                "{note}"
            );
        }
    }
}
