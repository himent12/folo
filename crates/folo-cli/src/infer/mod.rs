//! `folo val`, `folo predict`, `folo profile` and `folo export`.
//!
//! - `mod.rs`: shared model loading, arg checks, atomic writes, and `val`.
//! - `diag.rs`: `folo val --diagnostics` / `--worst` per-image error diagnosis.
//! - `export.rs`: `folo export` (`.folo` and ONNX with independent dynamic axes and `folo2-*` support).
//! - `predict/`: `predict` (static images/folders, `--stdin-rgb24` / `--reset-tags`, HTTP/HTTPS MJPEG streams, ByteTrack `--track`, `--save`).
//! - `profile.rs`: `profile` (device/model preset profiler and latency-budget recommender).
//! - `thresholds.rs`: calibrated per-class F1 threshold persistence (`--save-thresholds`) and loading (`--thresholds`).

mod diag;
mod export;
mod predict;
mod profile;
mod thresholds;

pub use export::export;
pub use predict::predict;
pub use profile::profile;

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use folo_api::json;
use folo_data::{Dataset, Split};
use folo_nn::io::ModelFile;
use folo_vision::predict::f16_unavailable;
use folo_vision::preset::{FAST_IOU, MultiViewMode, PresetOverrides, resolve_inference};
use folo_vision::train::{can_place, resolve_device};
use folo_vision::val::{ValConfig, check_config_detector, val_metrics, validate_detector};
use folo_vision::{Detector, Precision};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{InferRuntimeArgs, PrecisionArg, ScoreArg, ValArgs, bounds};
use crate::engine::{engine_error, open_dataset_splits};
use crate::output::{CliError, ExitCode, Out, record_path};

const TC_F16_NOTE: &str =
    "note: --tensor-cores only affects f16 inference (--half on a GPU); running without them";

pub(super) fn nn_error(command: &str, e: folo_nn::Error) -> CliError {
    engine_error(command, e.into())
}

/// A weights file that cannot be read: `invalid_weights` saying what the file is not.
pub(crate) fn weights_error(command: &str, path: &Path, e: folo_nn::Error) -> CliError {
    let mut err = nn_error(command, e);
    if err.code == "invalid_weights" {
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

pub(super) fn class_name(classes: &[String], class: u32) -> String {
    classes.get(class as usize).cloned().unwrap_or_else(|| class.to_string())
}

pub(super) fn invalid_config(command: &str, message: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", message)
        .hint(format!("see `folo describe {command} --json` for the accepted ranges"))
}

pub(super) fn check_unit(command: &str, flag: &str, v: f32) -> Result<(), CliError> {
    if bounds::UNIT_INTERVAL.contains_f64(f64::from(v)) {
        return Ok(());
    }
    Err(invalid_config(command, format!("{flag} must be in 0..=1, got {v}")))
}

pub(super) fn check_pos(command: &str, flag: &str, v: u64) -> Result<(), CliError> {
    if bounds::POSITIVE_INT.contains_u64(v) {
        return Ok(());
    }
    Err(invalid_config(command, format!("{flag} must be at least 1")))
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

pub(super) fn ensure_parent(path: &Path) -> std::io::Result<()> {
    match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => std::fs::create_dir_all(parent),
        None => Ok(()),
    }
}

/// Atomically writes `bytes` to `dst` through a unique short-named sibling temp file (`sync_all` + `rename_over`).
pub(super) fn write_atomic(dst: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    write_atomic_with(dst, bytes, &NEXT)
}

pub(super) fn write_atomic_with(dst: &Path, bytes: &[u8], next: &AtomicU64) -> std::io::Result<()> {
    let dir = dst.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let dst_name = dst.file_name().map(|n| n.to_string_lossy().to_lowercase());
    let (tmp, mut f) = loop {
        let name = format!(
            "{}{}-{}.tmp",
            folo_nn::io::TEMP_PREFIX,
            std::process::id(),
            next.fetch_add(1, Ordering::Relaxed)
        );
        if Some(name.to_lowercase()) == dst_name {
            continue;
        }
        let candidate = dir.join(&name);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let res = (|| -> std::io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        folo_nn::io::rename_over(&tmp, dst)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Opens weights for inference (EMA when present, fused) on `rt.device` in the requested precision.
pub(super) fn open_model(
    command: &str,
    path: &Path,
    rt: &InferRuntimeArgs,
    shape: &str,
) -> Result<Detector, CliError> {
    let path = &crate::weights::resolve(path)?;
    if rt.precision == Some(PrecisionArg::Int8) {
        return open_int8(command, path, &rt.device, rt.tensor_cores);
    }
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
    if rt.tensor_cores {
        if precision != Precision::F16 {
            eprintln!("{TC_F16_NOTE}");
        } else if let Some(ctx) = folo_gpu::context_for(device)
            && !ctx.tensor_cores()
        {
            eprintln!("note: --tensor-cores: {}", ctx.tensor_cores_status());
        }
    }
    let file = ModelFile::open(path).map_err(|e| weights_error(command, path, e))?;
    folo_vision::precompile::precompile_inference(&file, device, precision.dtype(), command, shape);
    Detector::from_file_for_inference(&file, device, precision.dtype()).map_err(|e| nn_error(command, e))
}

fn open_int8(command: &str, path: &Path, device: &str, tensor_cores: bool) -> Result<Detector, CliError> {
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
    Ok(model)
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

pub(super) fn precision_of(model: &Detector) -> &'static str {
    if model.int8().is_some() {
        "int8"
    } else if model.dtype() == Precision::F16.dtype() {
        Precision::F16.as_str()
    } else {
        Precision::F32.as_str()
    }
}

pub(super) fn check_fusion_iou(v: f32) -> Result<(), CliError> {
    if bounds::UNIT_INTERVAL.contains_f64(f64::from(v)) {
        return Ok(());
    }
    Err(usage_err(format!("--fusion-iou must be in 0..=1, got {v}")))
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

const MAX_RANK_TABLE_BYTES: u64 = 4 * 1024 * 1024;
const RANK_TABLE_HINT: &str =
    "pass a 25- or 27-feature DFL-Rank JSON table emitted by `bench/fusion/train_rank.py`";
const MAX_EDGE_TABLE_BYTES: u64 = 1024 * 1024;
const EDGE_TABLE_HINT: &str =
    "pass a Box-Edges v1 JSON table emitted by `bench/fusion/train_edges.py --json`";

pub(super) fn check_edge_max_area_frac(command: &str, frac: Option<f32>) -> Result<(), CliError> {
    if let Some(v) = frac
        && !bounds::EDGE_MAX_AREA_FRAC.contains_f64(f64::from(v))
    {
        return Err(invalid_config(command, format!("--edge-max-area-frac must be in (0, 1], got {v}")));
    }
    Ok(())
}

pub(super) fn load_edge_table(
    command: &str,
    path: Option<&Path>,
    refine_edges: bool,
) -> Result<Option<Arc<folo_vision::LoadedEdgeTable>>, CliError> {
    let Some(path) = path else { return Ok(None) };
    if !refine_edges {
        return Err(invalid_config(command, "--edge-table requires --refine-edges"));
    }
    if path.as_os_str().is_empty() {
        return Err(usage_err("--edge-table file path must not be empty").hint(EDGE_TABLE_HINT));
    }
    let shown = json::path(path);
    let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            not_found_err("path_not_found", format!("--edge-table {shown} does not exist"))
                .hint(EDGE_TABLE_HINT)
        }
        _ => io_err(format!("cannot read {shown}: {e}")),
    })?;
    if !meta.is_file() {
        return Err(usage_err(format!("--edge-table {shown} is not a file")).hint(EDGE_TABLE_HINT));
    }
    if meta.len() > MAX_EDGE_TABLE_BYTES {
        return Err(invalid_config(
            command,
            format!("--edge-table {shown} is too large ({} bytes, max {MAX_EDGE_TABLE_BYTES})", meta.len()),
        ));
    }
    let table = folo_vision::LoadedEdgeTable::from_json_file(path)
        .map_err(|e| invalid_config(command, format!("--edge-table {shown}: {e}")))?;
    Ok(Some(Arc::new(table)))
}

pub(super) fn load_rank_table(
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
    if path.as_os_str().is_empty() {
        return Err(usage_err("--rank-table file path must not be empty").hint(RANK_TABLE_HINT));
    }
    let shown = json::path(path);
    let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            not_found_err("path_not_found", format!("--rank-table {shown} does not exist"))
                .hint(RANK_TABLE_HINT)
        }
        _ => io_err(format!("cannot read {shown}: {e}")),
    })?;
    if !meta.is_file() {
        return Err(usage_err(format!("--rank-table {shown} is not a file")).hint(RANK_TABLE_HINT));
    }
    if meta.len() > MAX_RANK_TABLE_BYTES {
        return Err(invalid_config(
            command,
            format!("--rank-table {shown} is too large ({} bytes, max {MAX_RANK_TABLE_BYTES})", meta.len()),
        ));
    }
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
pub(super) fn check_infer_args(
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
    if let Some(b) = batch {
        check_pos(command, "--batch", u64::from(b))?;
    }
    Ok(())
}

fn pyramid_sizes(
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
    if let Some(counts) = chosen {
        record["adaptive_pair"] = json!(true);
        record["second_view_images"] = json!(counts);
        if let Some(out) = out {
            out.human(format!("adaptive pair from {} px, second views at {:?} px on {counts:?} images respectively, scores and edges refined",sides[0],&sides[1..]));
        }
        return;
    }
    if let Some(n) = fourth {
        record["adaptive_pyramid"] = json!(true);
        record["fourth_view_images"] = json!(n);
        let unit = if n == 1 { "image" } else { "images" };
        if let Some(out) = out {
            out.human(format!(
                "adaptive pyramid at {sides:?} px, fourth view on {n} {unit}, scores and edges refined"
            ));
        }
        return;
    }
    let mode = if refined { ", scores and edges refined" } else { "" };
    if let Some(out) = out {
        out.human(format!("four square views at {sides:?} px, second and fourth mirrored{mode}"));
    }
}

fn check_paired_size(command: &str, base: Option<u32>, mirror: Option<u32>) -> Result<(), CliError> {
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

pub(super) fn has_explicit(explicit: &[String], id: &str) -> bool {
    explicit.iter().any(|s| s == id)
}

pub fn val(args: ValArgs, out: Out) -> Result<(), CliError> {
    let eng = |e| engine_error("val", e);
    check_fusion_iou(args.fusion.fusion_iou.unwrap_or(folo_vision::fusion::FUSION_IOU))?;
    check_iou_args("val", args.iou_alpha, args.iou_rank_blend)?;
    check_edge_max_area_frac("val", args.edge_max_area_frac)?;
    let rank_table = load_rank_table("val", args.rank_table.as_deref(), args.score, args.iou_alpha)?;
    let edge_table = load_edge_table("val", args.edge_table.as_deref(), args.refine_edges)?;
    check_infer_args(
        "val",
        args.conf,
        args.iou.unwrap_or(FAST_IOU),
        args.max_det,
        args.imgsz,
        if args.fit_area { bounds::INFER_IMGSZ } else { bounds::VAL_IMGSZ },
        Some(args.batch),
    )?;
    check_paired_size("val", args.imgsz, args.paired_imgsz)?;
    if args.auto_size && args.batch != 1 {
        return Err(invalid_config("val", "--auto-size requires --batch 1"));
    }
    let pyramid = pyramid_sizes("val", &args.pyramid_sizes, args.adaptive_pyramid, args.adaptive_pair)?;
    let diag_settings = diag::check_diag_args(&args)?;
    let (save_th, save_js) = (args.save_thresholds.as_deref(), args.save_json.as_deref());
    thresholds::check_save_thresholds_path(save_th, &args.model, save_js)?;
    thresholds::check_table_output_collisions("--rank-table", args.rank_table.as_deref(), save_th, save_js)?;
    thresholds::check_table_output_collisions("--edge-table", args.edge_table.as_deref(), save_th, save_js)?;
    let resolved_model = crate::weights::resolve(&args.model)?;
    if resolved_model != args.model {
        thresholds::check_save_thresholds_path(save_th, &resolved_model, save_js)?;
    }
    let mut shape = format!("imgsz {:?} batch {} head {:?}", args.imgsz, args.batch, args.head);
    if args.auto_size {
        shape.push_str(" auto-size");
    } else if args.fit_area {
        shape.push_str(" fit-area");
    } else if args.rect {
        shape.push_str(" rect");
    } else if let Some(side) = args.paired_imgsz {
        shape.push_str(&format!(" paired {side}"));
    } else if let Some(sides) = pyramid {
        shape.push_str(&format!(" pyramid {sides:?}"));
    }
    if args.tta_hflip {
        shape.push_str(" tta-hflip");
    }
    let model = open_model("val", &resolved_model, &args.runtime, &shape)?;
    let multi_view = if pyramid.is_some() {
        MultiViewMode::Pyramid
    } else if args.paired_imgsz.is_some() {
        MultiViewMode::Paired
    } else {
        MultiViewMode::SinglePass
    };
    let refine_edges_ov = if args.refine_edges {
        Some(true)
    } else if args.no_refine_edges {
        Some(false)
    } else {
        None
    };
    let ov = PresetOverrides {
        imgsz: args.imgsz,
        rect: args.rect.then_some(true),
        conf: has_explicit(&args.explicit, "conf").then_some(args.conf),
        iou: args.iou,
        max_det: has_explicit(&args.explicit, "max_det").then_some(args.max_det as usize),
        head: args.head.map(Into::into),
        fusion: args.fusion.fusion.map(Into::into),
        fusion_iou: args.fusion.fusion_iou,
        score: args.score.map(Into::into),
        iou_alpha: has_explicit(&args.explicit, "iou_alpha").then_some(args.iou_alpha),
        iou_rank_blend: has_explicit(&args.explicit, "iou_rank_blend").then_some(args.iou_rank_blend),
        rank_table: rank_table.clone(),
        refine_edges: refine_edges_ov,
        edge_max_area_frac: args.edge_max_area_frac,
        edge_table: edge_table.clone(),
        multi_view,
        ..PresetOverrides::default()
    };
    let mut checkpoint = model.checkpoint_profile();
    if args.auto_size {
        checkpoint.imgsz = model.max_auto_size().map_err(eng)?;
    } else if let Some(sides) = pyramid {
        checkpoint.imgsz = sides[0];
    }
    let resolved =
        resolve_inference(&checkpoint, Some(args.preset.into()), folo_api::InferenceTask::Val, &ov)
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
        return Err(
            rt_err("invalid_dataset", format!("the dataset has no {} images", split.as_str())).hint(hint)
        );
    }
    let cfg = ValConfig {
        imgsz,
        samples: 0,
        workers: args.workers.unwrap_or_else(folo_vision::train::default_workers),
        keep_detections: args.coco || save_js.is_some() || diag_settings.is_some(),
        tta_hflip: args.tta_hflip,
        ..resolved.val_config(args.batch as usize)
    };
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
    let dataset = Arc::new(part.clone());
    let mut fourth = None;
    let mut chosen = None;
    let mut canvases = None;
    let r = if let Some(sides) = pyramid {
        if args.adaptive_pair {
            folo_vision::val::validate_adaptive_pair_detector(&model, dataset, &cfg, sides).map(
                |(result, counts)| {
                    chosen = Some(counts);
                    result
                },
            )
        } else if args.adaptive_pyramid {
            folo_vision::val::validate_adaptive_pyramid_detector(&model, dataset, &cfg, sides).map(
                |(result, n)| {
                    fourth = Some(n);
                    result
                },
            )
        } else if args.refine_pyramid {
            folo_vision::val::validate_refined_pyramid_detector(&model, dataset, &cfg, sides)
        } else {
            folo_vision::val::validate_pyramid_detector(&model, dataset, &cfg, sides)
        }
    } else if let Some(side) = args.paired_imgsz {
        folo_vision::val::validate_paired_detector(&model, dataset, &cfg, side)
    } else if args.auto_size {
        folo_vision::val::validate_auto_size_detector(&model, dataset, &cfg, resolved.refine_edges).map(
            |(result, counts)| {
                canvases = Some(counts);
                result
            },
        )
    } else if args.fit_area {
        folo_vision::val::validate_fit_area_detector(&model, dataset, &cfg, resolved.refine_edges)
    } else if resolved.rect {
        folo_vision::val::validate_rect_detector(&model, dataset, &cfg, resolved.refine_edges)
    } else if resolved.refine_edges {
        folo_vision::val::validate_refined_edges_detector(&model, dataset, &cfg)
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
    let diag_out = diag_settings.map(|s| diag::compute(part, &ds.root, &r.detections, s));
    let per_class: Vec<_> = m
        .per_class
        .iter()
        .map(|c| json!({ "class": c.class, "name": class_name(names, c.class), "map50": c.map50, "map50_95": c.map50_95, "precision": c.precision, "recall": c.recall }))
        .collect();
    let mut effective = resolved.to_api();
    if args.fit_area || args.auto_size {
        effective.rect = true;
    }
    let mut record = json!({
        "model": json::path(&args.model), "data": json::path(&args.data), "split": split.as_str(),
        "imgsz": imgsz, "images": r.report.num_images, "boxes": r.report.num_truths,
        "map50": m.map50, "map50_95": m.map50_95, "precision": m.precision, "recall": m.recall,
        "best_f1_conf": m.best_f1_conf, "thresholds": thresholds::thresholds_json(cal, names),
        "per_class": per_class, "device": device, "dtype": precision, "head": head,
        "preset": effective.preset, "fusion": cfg.nms.fusion.as_str(), "score": cfg.nms.score.as_str(),
        "iou_alpha": cfg.iou_alpha, "effective": effective, "seconds": r.seconds, "coco": coco,
    });
    if cfg.nms.iou_rank_blend > 0.0 {
        record["iou_rank_blend"] = json!(cfg.nms.iou_rank_blend);
    }
    if let (Some(path), Some(table)) = (args.rank_table.as_deref(), rank_table.as_deref()) {
        record["rank_table"] = json!(record_path(path));
        record["rank_table_features"] = json!(table.num_features());
    }
    if let Some(max_frac) = resolved.edge_max_area_frac {
        record["edge_max_area_frac"] = json!(max_frac);
    }
    if let (Some(path), Some(table)) = (args.edge_table.as_deref(), edge_table.as_deref()) {
        record["edge_table"] = json!(record_path(path));
        record["edge_table_fingerprint"] = json!(table.fingerprint());
    }
    if let Some(counts) = canvases {
        record["imgsz"] = serde_json::Value::Null;
        report_auto_size(Some(out), &mut record, &counts);
    } else if args.fit_area {
        record["fit_area"] = json!(true);
        out.human(format!("fit one view to a {imgsz}×{imgsz} pixel budget per image"));
    } else if resolved.rect {
        record["rect"] = json!(true);
        out.human("trimmed padding for batches with matching canvas sizes");
    }
    if resolved.refine_edges {
        record["refine_edges"] = json!(true);
        out.human("refined box edges from RGB pixels");
    } else if let Some(side) = args.paired_imgsz {
        record["paired_imgsz"] = json!(side);
        out.human(format!("paired square views at {imgsz}px and {side}px mirrored"));
    } else if let Some(sides) = pyramid {
        report_pyramid(Some(out), &mut record, sides, args.refine_pyramid, fourth, chosen);
    }
    if args.tta_hflip {
        record["tta_hflip"] = json!(true);
        let note = if pyramid.is_some() {
            if args.adaptive_pair {
                "horizontal-flip TTA enabled (4 views: adaptive 2 scales × 2 flips)"
            } else if args.adaptive_pyramid {
                "horizontal-flip TTA enabled (6–8 views: adaptive 3–4 scales × 2 flips)"
            } else {
                "horizontal-flip TTA enabled (8 views: 4 scales × 2 flips)"
            }
        } else if args.paired_imgsz.is_some() {
            "horizontal-flip TTA enabled (4 views: 2 scales × 2 flips)"
        } else {
            "horizontal-flip TTA enabled (2 views: original + mirrored)"
        };
        out.human(note);
    }
    if let Some(path) = save_th {
        record["thresholds_saved"] = json!(record_path(path));
    }
    if let Some(d) = &diag_out {
        record["diagnostics"] = d.json.clone();
    }
    out.record(&record);
    profile::print_effective_human(out, &effective);
    let size = if args.auto_size { "automatic sizes".to_string() } else { format!("{imgsz}px") };
    out.human(format!(
        "{} on {} ({} images, {} boxes) at {size} on {device} ({precision}, head {head}) in {:.1}s",
        json::path(&args.model),
        split.as_str(),
        r.report.num_images,
        r.report.num_truths,
        r.seconds
    ));
    let at = m.best_f1_conf.map_or(String::new(), |c| format!("  (P and R at conf {c:.3}, the best F1)"));
    print_metrics_table(out, &at, Some(&m), &m.per_class, names);
    for line in thresholds::human_val_lines(cal, names, save_th) {
        out.human(line);
    }
    if let Some(text) = coco_text {
        out.human("COCOeval (pycocotools-exact, original-image boxes):");
        out.human(text.trim_end());
    }
    if let Some(d) = diag_out {
        for line in d.lines {
            out.human(line);
        }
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

        for (simd, o, has, lacks) in [
            (
                mk(true, true, false, false, "AVX2"),
                ov(false, true, false),
                &["AVX2", "FOLO_Q8_NO_VNNI"][..],
                &["portable"][..],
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
        ] {
            let note = int8_kernel_note(&simd, o).unwrap();
            assert!(
                has.iter().all(|s| note.contains(s)) && lacks.iter().all(|s| !note.contains(s)),
                "{note}"
            );
        }
    }
}
