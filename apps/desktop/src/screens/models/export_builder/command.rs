//! Pure CLI command builder and server-export capability checks for the Model Detail
//! Export & Inference Command Builder (`docs/CLI.md`).

use crate::api::{Head, Model, ModelExportOptions, ModelSource, Split};

/// Server feature flag advertising split dynamic ONNX axes (`dynamic_batch`, `dynamic_hw`).
pub const FEATURE_EXPORT_DYNAMIC_AXES: &str = "export_dynamic_axes";

macro_rules! cli_enum {
    ($(#[$meta:meta])* pub enum $name:ident { $( $(#[$vm:meta])* $var:ident => $lbl:literal ),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
        pub enum $name { $($(#[$vm])* $var,)+ }
        impl $name {
            pub const ALL: [Self; [$($lbl),+].len()] = [$(Self::$var),+];
            pub const LABELS: [&'static str; [$($lbl),+].len()] = [$($lbl),+];
            #[allow(dead_code)]
            pub fn label(self) -> &'static str { Self::LABELS[self as usize] }
        }
    };
    ($(#[$meta:meta])* pub enum $name:ident { $( $(#[$vm:meta])* $var:ident => ($lbl:literal, $cli:literal) ),+ $(,)? }) => {
        cli_enum!($(#[$meta])* pub enum $name { $( $(#[$vm])* $var => $lbl ),+ });
        impl $name {
            pub fn cli_value(self) -> &'static str { [$($cli),+][self as usize] }
        }
    };
}

cli_enum! {
    /// Active tab of the Model Detail CLI builder.
    pub enum ModelCliMode { #[default] Export => "Export", Validate => "Validate", Predict => "Predict" }
}
cli_enum! {
    /// Export format / workflow in the Model Detail CLI builder.
    pub enum CliExportFormat {
        #[default] Onnx => "ONNX", FoloF16 => "FOLO f16", FoloF32 => "FOLO f32",
        Weights => "Weights", Int8Quantize => "INT8 quantize",
    }
}
cli_enum! {
    /// Calibration method for `folo quantize`.
    pub enum QuantMethod { #[default] Percentile => "percentile", MinMax => "minmax", Mse => "mse" }
}
cli_enum! {
    /// Selective-`f32` layer-skip policy for `folo quantize` (`docs/CLI.md`, `#779`/`#788`).
    pub enum QuantF32Policy {
        /// Sensitivity-ranked promotion within `--max-f32-macs` and `--sqnr-threshold` (CLI default).
        #[default] Auto => ("Auto", "auto"),
        /// Keep the P5 neck tail (`neck.out5.*`) in `f32`.
        P5Tail => ("P5 tail", "p5-tail"),
        /// Quantize every eligible conv to int8 with no selective `f32` layers.
        None => ("None", "none"),
    }
}
cli_enum! {
    /// MAC-fraction budget preset for `--f32-policy auto` (`--max-f32-macs`, CLI default `0.05`).
    pub enum QuantF32MacBudget {
        #[default] Pct5 => ("5%", "0.05"), Pct10 => ("10%", "0.10"), Pct15 => ("15%", "0.15"),
    }
}
cli_enum! {
    /// Precision option for `folo predict`.
    pub enum PredictPrecision { #[default] F32 => "f32", F16 => "f16", Int8 => "int8" }
}
cli_enum! {
    /// Which checkpoint `folo predict --precision int8` targets when the opened model is already an
    /// INT8 checkpoint (`-int8*.folo`): either the existing file as-is, or the recalibrated output.
    pub enum PredictInt8Target { #[default] Current => "Current checkpoint", QuantizedOutput => "Quantized output" }
}

/// Slider ranges `(min, max, step)` for `folo predict` thresholds.
pub const MODEL_CLI_CONF: (f32, f32, f32) = (0.05, 0.95, 0.05);
pub const MODEL_CLI_IOU: (f32, f32, f32) = (0.30, 0.95, 0.05);

/// Interactive configuration state for the Model Detail Export & CLI builder.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCliState {
    pub mode: ModelCliMode,
    pub export_format: CliExportFormat,
    pub onnx_dynamic_batch: bool,
    pub onnx_dynamic_hw: bool,
    pub onnx_decode: bool,
    pub onnx_half: bool,
    pub onnx_head_o2m: bool,
    pub quant_method: QuantMethod,
    pub quant_f32_policy: QuantF32Policy,
    pub quant_f32_macs: QuantF32MacBudget,
    pub val_split: Split,
    pub val_save_thresholds: bool,
    pub predict_sahi: bool,
    pub predict_tta: bool,
    pub predict_track: bool,
    pub predict_use_thresholds: bool,
    pub predict_precision: PredictPrecision,
    pub predict_int8_target: Option<PredictInt8Target>,
    pub predict_conf: f32,
    pub predict_iou: f32,
}

impl Default for ModelCliState {
    fn default() -> Self {
        Self {
            mode: ModelCliMode::Export,
            export_format: CliExportFormat::Onnx,
            onnx_dynamic_batch: false,
            onnx_dynamic_hw: false,
            onnx_decode: false,
            onnx_half: false,
            onnx_head_o2m: false,
            quant_method: QuantMethod::Percentile,
            quant_f32_policy: QuantF32Policy::Auto,
            quant_f32_macs: QuantF32MacBudget::Pct5,
            val_split: Split::Val,
            val_save_thresholds: true,
            predict_sahi: false,
            predict_tta: false,
            predict_track: false,
            predict_use_thresholds: false,
            predict_precision: PredictPrecision::F32,
            predict_int8_target: None,
            predict_conf: 0.25,
            predict_iou: 0.70,
        }
    }
}

/// Whether the current server can execute `opts` directly and deliver the artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerExportSupport {
    /// Supported on the connected server.
    Supported(ModelExportOptions),
    /// Server lacks required feature flags or cannot deliver the artifact over `/weights`.
    Unsupported(&'static str),
}

/// Checks whether the connected server's advertised `features` and locality (`is_remote`)
/// safely support executing `opts` via `POST /api/models/{id}/export`.
pub fn check_server_export_support(
    opts: ModelExportOptions,
    features: &[String],
    is_remote: bool,
) -> ServerExportSupport {
    if opts.format != "onnx" {
        return ServerExportSupport::Supported(opts);
    }
    let has = |f: &str| features.iter().any(|x| x == f);
    let split = opts.dynamic_batch != opts.dynamic_hw;
    let uniform = opts.decode || opts.half || (opts.dynamic_batch && opts.dynamic_hw);
    for (blocked, msg) in [
        (
            split && !has(FEATURE_EXPORT_DYNAMIC_AXES),
            "This server doesn't advertise single-axis dynamic ONNX export; copy the CLI command instead.",
        ),
        (
            (uniform || (split && (opts.decode || opts.half)))
                && !has(folo_api::FEATURE_EXPORT_ONNX_SWITCHES),
            "This server doesn't advertise ONNX export switches (--dynamic/--decode/--half); copy the CLI command instead.",
        ),
        (
            is_remote && !has(folo_api::FEATURE_WEIGHTS_ONNX),
            "This remote server doesn't advertise ONNX weight downloads; copy the CLI command instead.",
        ),
        (
            is_remote && split,
            "Remote servers can't download single-axis dynamic ONNX via /weights; enable both Dynamic batch and Dynamic H×W (--dynamic), or run the CLI command on the server.",
        ),
    ] {
        if blocked {
            return ServerExportSupport::Unsupported(msg);
        }
    }
    ServerExportSupport::Supported(opts)
}

/// Generated command and metadata ready for display, copy, and optional server export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltCliCommand {
    pub command: String,
    pub quote_note: Option<String>,
    pub hint: Option<String>,
    pub server_export: Option<ModelExportOptions>,
}

/// True when `--iou` affects `folo predict` output: always for `o2m`, and also for `o2o` with `--tta`.
pub fn predict_uses_iou(m: &Model, state: &ModelCliState) -> bool {
    m.head != Head::O2o || state.predict_tta
}

fn strip_ascii_suffix_ignore_case<'a>(s: &'a str, suffix: &[u8]) -> Option<&'a str> {
    let bytes = s.as_bytes();
    (bytes.len() >= suffix.len() && bytes[bytes.len() - suffix.len()..].eq_ignore_ascii_case(suffix))
        .then(|| &s[..s.len() - suffix.len()])
}

fn format_int8_suffix(method: QuantMethod, policy: QuantF32Policy, macs: QuantF32MacBudget) -> String {
    let tag = match policy {
        QuantF32Policy::Auto => [None, Some("f32-10"), Some("f32-15")][macs as usize],
        QuantF32Policy::P5Tail => Some("p5-tail"),
        QuantF32Policy::None => Some("full"),
    };
    match tag {
        Some(tag) => format!("int8-{}-{tag}", method.label()),
        None => format!("int8-{}", method.label()),
    }
}

fn strip_int8_stem_suffix(stem: &str) -> Option<&str> {
    let s = strip_ascii_suffix_ignore_case(stem, b"-recal").unwrap_or(stem);
    let s = [b"-f32-10".as_slice(), b"-f32-15", b"-p5-tail", b"-full"]
        .into_iter()
        .find_map(|sfx| strip_ascii_suffix_ignore_case(s, sfx))
        .unwrap_or(s);
    if let Some(base) = [b"-int8-percentile".as_slice(), b"-int8-minmax", b"-int8-mse", b"-int8"]
        .into_iter()
        .find_map(|sfx| strip_ascii_suffix_ignore_case(s, sfx))
    {
        return Some(base);
    }
    let bytes = s.as_bytes();
    let end = bytes.iter().rposition(|b| !b.is_ascii_digit()).map_or(0, |i| i + 1);
    (end < bytes.len()).then(|| strip_ascii_suffix_ignore_case(&s[..end], b"-int8-")).flatten()
}

/// True when `path` already names an INT8-calibrated `.folo` checkpoint (`-int8*.folo`).
pub fn is_int8_model_path(path: &str) -> bool {
    strip_ascii_suffix_ignore_case(path, b".folo").and_then(strip_int8_stem_suffix).is_some()
}

/// True when `m` already points to a calibrated INT8 `.folo` file on disk.
pub fn model_is_int8_file(m: &Model) -> bool {
    m.path.as_deref().filter(|p| !p.trim().is_empty()).is_some_and(is_int8_model_path)
}

/// Derives an explicit per-method/policy INT8 output path shared by `folo quantize --output` and
/// `folo predict --precision int8`.
pub(super) fn derive_quant_output_path(
    path: &str,
    method: QuantMethod,
    policy: QuantF32Policy,
    macs: QuantF32MacBudget,
) -> String {
    let stem = strip_ascii_suffix_ignore_case(path, b".folo").unwrap_or(path);
    let base = strip_int8_stem_suffix(stem).filter(|b| !b.is_empty()).unwrap_or(if stem.is_empty() {
        "model"
    } else {
        stem
    });
    let suffix = format_int8_suffix(method, policy, macs);
    let derived = format!("{base}-{suffix}.folo");
    if derived.eq_ignore_ascii_case(path) { format!("{base}-{suffix}-recal.folo") } else { derived }
}

/// Resolves which INT8 checkpoint `folo predict --precision int8` targets.
pub fn effective_predict_int8_target(m: &Model, state: &ModelCliState) -> PredictInt8Target {
    state.predict_int8_target.unwrap_or_else(|| {
        if model_is_int8_file(m) { PredictInt8Target::Current } else { PredictInt8Target::QuantizedOutput }
    })
}

fn quote_or_note(candidate: &str, placeholder: &str, notes: &mut Vec<String>) -> String {
    match folo_api::json::quote_path(candidate) {
        Some(quoted) => quoted,
        None => {
            notes.push(format!("Replace {placeholder} with this path, quoted for your shell: {candidate}"));
            placeholder.into()
        }
    }
}

fn resolve_dataset_arg(run_dataset_path: Option<&str>, notes: &mut Vec<String>) -> String {
    run_dataset_path
        .filter(|p| !p.trim().is_empty())
        .map_or_else(|| "<dataset>".into(), |p| quote_or_note(p, "<dataset>", notes))
}

fn resolved_model_path(
    m: &Model,
    quantized: bool,
    state: &ModelCliState,
    suffix: &str,
) -> Option<(String, bool)> {
    if let Some(path) = m.path.as_deref().filter(|p| !p.trim().is_empty()) {
        let p = if quantized {
            derive_quant_output_path(path, state.quant_method, state.quant_f32_policy, state.quant_f32_macs)
        } else {
            path.to_string()
        };
        return Some((p, true));
    }
    (m.source == Some(ModelSource::Published))
        .then(|| (if quantized { format!("{}-{suffix}.folo", m.id) } else { m.id.clone() }, false))
}

fn resolve_model_path_arg(
    m: &Model,
    quantized: bool,
    state: &ModelCliState,
    placeholder: &str,
    notes: &mut Vec<String>,
) -> String {
    let suffix = format_int8_suffix(state.quant_method, state.quant_f32_policy, state.quant_f32_macs);
    match resolved_model_path(m, quantized, state, &suffix) {
        Some((cand, true)) => quote_or_note(&cand, placeholder, notes),
        Some((cand, false)) => folo_api::json::quote_path(&cand).unwrap_or_else(|| {
            if quantized { format!("<model-{suffix}.folo>") } else { "<model.folo>".into() }
        }),
        None if quantized => format!("<model-{suffix}.folo>"),
        None => "<model.folo>".into(),
    }
}

fn push_flags(parts: &mut Vec<String>, flags: &[(bool, &str)]) {
    parts.extend(flags.iter().filter(|(on, _)| *on).map(|(_, f)| (*f).into()));
}

fn push_precision_flag(parts: &mut Vec<String>, precision: PredictPrecision) {
    if precision != PredictPrecision::F32 {
        parts.push(format!("--precision {}", precision.label()));
    }
}

fn push_thresholds_arg(
    parts: &mut Vec<String>,
    notes: &mut Vec<String>,
    flag: &str,
    m: &Model,
    state: &ModelCliState,
    use_quantized_output: bool,
) {
    let quantized = state.predict_precision == PredictPrecision::Int8 && use_quantized_output;
    let suffix = format_int8_suffix(state.quant_method, state.quant_f32_policy, state.quant_f32_macs);
    let stem = match resolved_model_path(m, quantized, state, &suffix) {
        Some((res, _)) => strip_ascii_suffix_ignore_case(&res, b".folo").unwrap_or(&res).to_string(),
        None if quantized => format!("model-{suffix}"),
        None => String::new(),
    };
    let stem_is_int8 = is_int8_model_path(&format!("{stem}.folo"));
    let prec_tag = match state.predict_precision {
        PredictPrecision::F32 if stem_is_int8 => "-f32",
        PredictPrecision::F16 => "-f16",
        PredictPrecision::Int8 if !use_quantized_output && !stem_is_int8 => "-int8",
        _ => "",
    };
    let split_ext = match state.val_split {
        Split::Val => "",
        Split::Test => ".test",
        Split::Train => ".train",
    };
    let cand = if stem.is_empty() {
        format!("thresholds{prec_tag}{split_ext}.json")
    } else {
        format!("{stem}{prec_tag}-thresholds{split_ext}.json")
    };
    parts.extend([flag.into(), quote_or_note(&cand, "<thresholds.json>", notes)]);
}

pub(super) fn fmt_thresh(v: f32) -> String {
    format!("{:.2}", v.clamp(0.0, 1.0))
}

/// Builds the exact, shell-safe CLI command matching `docs/CLI.md` for `m` under `state`.
#[cfg(test)]
pub fn build_model_cli(m: &Model, run_dataset_path: Option<&str>, state: &ModelCliState) -> BuiltCliCommand {
    build_model_cli_with_arch(m, crate::arch::ModelArch::v1(m.arch), run_dataset_path, state)
}

/// Builds the exact, shell-safe CLI command matching `docs/CLI.md` for `m` under `state`
/// with its canonical architecture (`folo-*` or `folo2-*`).
pub fn build_model_cli_with_arch(
    m: &Model,
    model_arch: crate::arch::ModelArch,
    run_dataset_path: Option<&str>,
    state: &ModelCliState,
) -> BuiltCliCommand {
    let int8_predict = matches!(state.mode, ModelCliMode::Validate | ModelCliMode::Predict)
        && state.predict_precision == PredictPrecision::Int8;
    let effective_target = effective_predict_int8_target(m, state);
    let use_quantized_output = effective_target == PredictInt8Target::QuantizedOutput;
    let quantized_model = int8_predict && use_quantized_output;
    let mut notes = Vec::new();
    let model_arg = resolve_model_path_arg(
        m,
        quantized_model,
        state,
        if quantized_model { "<model-int8>" } else { "<model>" },
        &mut notes,
    );

    let (mut parts, mut server_export): (Vec<String>, Option<ModelExportOptions>) = (Vec::new(), None);
    let hint: String = match state.mode {
        ModelCliMode::Export => match state.export_format {
            CliExportFormat::Int8Quantize => {
                let data_arg = resolve_dataset_arg(run_dataset_path, &mut notes);
                let out_arg = resolve_model_path_arg(m, true, state, "<output-int8>", &mut notes);
                parts.extend([
                    "folo quantize".into(),
                    "--model".into(),
                    model_arg,
                    "--data".into(),
                    data_arg,
                ]);
                if state.quant_method != QuantMethod::Percentile {
                    parts.push(format!("--method {}", state.quant_method.label()));
                }
                match state.quant_f32_policy {
                    QuantF32Policy::Auto if state.quant_f32_macs != QuantF32MacBudget::Pct5 => {
                        parts.extend([
                            "--f32-policy auto".into(),
                            format!("--max-f32-macs {}", state.quant_f32_macs.cli_value()),
                        ]);
                    }
                    QuantF32Policy::Auto => {}
                    p => parts.push(format!("--f32-policy {}", p.cli_value())),
                }
                parts.extend(["--output".into(), out_arg]);
                match (state.quant_f32_policy, model_arch.is_v2()) {
                    (QuantF32Policy::Auto, true) => format!(
                        "FOLO v2 selective-f32 auto policy (≤{} MACs in f32, SQNR < 35 dB, keeps P5 head & bottleneck pairs); calibrates 512 images on CPU.",
                        state.quant_f32_macs.label()
                    ),
                    (QuantF32Policy::Auto, false) => format!(
                        "Selective-f32 auto policy (≤{} MACs in f32, SQNR < 35 dB, keeps neck.out5.cv2 & bottleneck pairs); calibrates 512 images on CPU.",
                        state.quant_f32_macs.label()
                    ),
                    (QuantF32Policy::P5Tail, true) => "Keeps the FOLO v2 P5 neck tail in f32 (`--f32-policy p5-tail`); calibrates 512 images on CPU.".into(),
                    (QuantF32Policy::P5Tail, false) => "Keeps the P5 neck tail (neck.out5.*) in f32 (`--f32-policy p5-tail`); calibrates 512 images on CPU.".into(),
                    (QuantF32Policy::None, _) => "Quantizes every eligible conv to int8 (`--f32-policy none`); fastest CPU int8 path with no selective f32 fallback.".into(),
                }
            }
            fmt => {
                parts.extend(["folo export".into(), "--model".into(), model_arg, "--format".into()]);
                match fmt {
                    CliExportFormat::Onnx => {
                        parts.push("onnx".into());
                        push_flags(
                            &mut parts,
                            &[
                                (state.onnx_dynamic_batch && state.onnx_dynamic_hw, "--dynamic"),
                                (state.onnx_dynamic_batch && !state.onnx_dynamic_hw, "--dynamic-batch"),
                                (!state.onnx_dynamic_batch && state.onnx_dynamic_hw, "--dynamic-hw"),
                                (state.onnx_decode, "--decode"),
                                (state.onnx_half, "--half"),
                            ],
                        );
                        if m.head == Head::O2o && state.onnx_head_o2m {
                            parts.push("--head o2m".into());
                        } else {
                            server_export = Some(ModelExportOptions {
                                format: "onnx",
                                decode: state.onnx_decode,
                                dynamic_batch: state.onnx_dynamic_batch,
                                dynamic_hw: state.onnx_dynamic_hw,
                                half: state.onnx_half,
                            });
                        }
                        if m.head == Head::O2o && !state.onnx_head_o2m && state.onnx_decode {
                            "ONNX opset 17 · end-to-end [B, K, 6] output (no NMS needed)."
                        } else if state.onnx_decode {
                            "ONNX opset 17 · decoded [B, A, 4 + nc] output in input pixels."
                        } else {
                            "ONNX opset 17 · fused Conv+BN graph for onnxruntime, TensorRT, or OpenVINO."
                        }
                        .into()
                    }
                    CliExportFormat::FoloF16 => {
                        parts.push("folo-f16".into());
                        server_export = Some(ModelExportOptions::plain("folo-f16"));
                        "Fused half-precision .folo weights for fast GPU inference.".into()
                    }
                    CliExportFormat::FoloF32 => {
                        parts.push("folo".into());
                        "Fused f32 .folo weights (run in terminal).".into()
                    }
                    CliExportFormat::Weights => {
                        parts.push("weights".into());
                        if m.fused == Some(true) {
                            "Unfused weights export requires a training checkpoint (this file is already fused)."
                        } else {
                            "Unfused EMA f32 weights without optimizer state, ready for fine-tuning or sharing."
                        }
                        .into()
                    }
                    CliExportFormat::Int8Quantize => unreachable!(),
                }
            }
        },
        ModelCliMode::Validate => {
            let data_arg = resolve_dataset_arg(run_dataset_path, &mut notes);
            parts.extend(["folo val".into(), "--model".into(), model_arg, "--data".into(), data_arg]);
            if state.val_split != Split::Val {
                parts.push(format!("--split {}", state.val_split.as_str()));
            }
            push_precision_flag(&mut parts, state.predict_precision);
            if state.val_save_thresholds {
                push_thresholds_arg(
                    &mut parts,
                    &mut notes,
                    "--save-thresholds",
                    m,
                    state,
                    use_quantized_output,
                );
            }
            let int8_note = if effective_target == PredictInt8Target::Current {
                "Validates this checkpoint as-is on CPU int8 (requires an int8-calibrated .folo file)."
            } else {
                "Validates the `--output` file written by `folo quantize` for the selected calibration method and selective-f32 policy (CPU only)."
            };
            match (state.predict_precision == PredictPrecision::Int8, state.val_save_thresholds) {
                (true, true) => format!(
                    "{int8_note} Sweeps per-class F1 thresholds and saves JSON matching `folo predict --thresholds`."
                ),
                (true, false) => int8_note.into(),
                (false, true) => "Sweeps per-class optimal F1 confidence thresholds and saves JSON compatible with `folo predict --thresholds` and Playground Import.".into(),
                (false, false) => "Evaluates mAP50-95, mAP50, precision, and recall on the chosen dataset split.".into(),
            }
        }
        ModelCliMode::Predict => {
            parts.extend(["folo predict".into(), "--model".into(), model_arg, "<images>".into()]);
            if state.predict_use_thresholds {
                push_thresholds_arg(&mut parts, &mut notes, "--thresholds", m, state, use_quantized_output);
            } else {
                let conf = state.predict_conf.clamp(MODEL_CLI_CONF.0, MODEL_CLI_CONF.1);
                if (conf - 0.25).abs() > 0.004 {
                    parts.push(format!("--conf {}", fmt_thresh(conf)));
                }
            }
            let iou = state.predict_iou.clamp(MODEL_CLI_IOU.0, MODEL_CLI_IOU.1);
            if predict_uses_iou(m, state) && (iou - 0.70).abs() > 0.004 {
                parts.push(format!("--iou {}", fmt_thresh(iou)));
            }
            push_precision_flag(&mut parts, state.predict_precision);
            push_flags(
                &mut parts,
                &[
                    (state.predict_sahi, "--tile 640"),
                    (!state.predict_sahi && state.predict_tta, "--tta"),
                    (state.predict_track, "--track"),
                ],
            );
            if state.predict_use_thresholds {
                "Applies calibrated per-class thresholds from `folo val --save-thresholds` or Playground Export (--thresholds replaces --conf)."
            } else if state.predict_precision == PredictPrecision::Int8 {
                if effective_target == PredictInt8Target::Current {
                    "Runs CPU int8 inference with this checkpoint as-is (requires an int8-calibrated .folo file)."
                } else {
                    "Matches the `--output` file written by `folo quantize` for the selected calibration method and selective-f32 policy (CPU only)."
                }
            } else if m.head == Head::O2o && state.predict_tta {
                "End-to-end (o2o) with TTA uses --iou to merge detections across augmented views."
            } else if m.head == Head::O2o {
                "End-to-end (o2o) head predicts without NMS; --iou is unused unless TTA is on."
            } else if state.predict_sahi {
                "SAHI slices large images into overlapping 640 px tiles (mutually exclusive with --tta)."
            } else if state.predict_tta {
                "TTA runs multi-scale + horizontal-flip ensembling (mutually exclusive with --tile)."
            } else if state.predict_track {
                "ByteTrack assigns persistent track IDs across ordered images or folders."
            } else {
                "Replace <images> with an image file or folder path."
            }
            .into()
        }
    };

    BuiltCliCommand {
        command: parts.join(" "),
        quote_note: (!notes.is_empty()).then(|| notes.join(" ")),
        hint: Some(hint),
        server_export,
    }
}
