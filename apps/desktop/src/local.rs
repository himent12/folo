//! In-process Playground inference on local GPU (`folo-gpu`) or CPU, plus canonical model
//! architectures (`arch`) across FOLO v1 (`folo-n..x`) and FOLO v2 (`folo2-n..x`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use folo_core::{DType, Device};
use folo_nn::io::ModelFile;
use folo_vision::preset::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ProfileConfig, profile_predictor_while,
    resolve_inference,
};
use folo_vision::{Detector, PredictConfig, Predictor};

use crate::api::{
    ApiError, ApiResult, Backend, ImageData, ImageSize, InferenceProfileReport, InferenceProfileRequest,
    InferenceTask, PredictInput, PredictRequest, PredictResponse, Weights,
};

pub mod arch {
    //! Canonical model architectures across FOLO v1 (`folo-n..x`) and FOLO v2 (`folo2-n..x`).

    use crate::api::Arch;

    /// Feature flag advertised on `/api/system` when `folo2-*` training & inference are supported.
    pub const FEATURE_FOLO2_ARCH: &str = "folo2_arch";

    /// Model architecture family: FOLO v1 (`folo-*`) or FOLO v2-Iso (`folo2-*`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum ArchFamily {
        #[default]
        Folo,
        Folo2,
    }

    impl ArchFamily {
        pub const fn label(self) -> &'static str {
            match self {
                ArchFamily::Folo => "FOLO v1",
                ArchFamily::Folo2 => "FOLO v2",
            }
        }
        pub const fn short_label(self) -> &'static str {
            match self {
                ArchFamily::Folo => "v1",
                ArchFamily::Folo2 => "v2",
            }
        }
        pub const fn is_v2(self) -> bool {
            matches!(self, ArchFamily::Folo2)
        }
    }

    /// Full architecture identity (`folo-n..x` or `folo2-n..x`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct ModelArch {
        pub family: ArchFamily,
        pub scale: Arch,
    }

    impl Default for ModelArch {
        fn default() -> Self {
            Self::v1(Arch::default())
        }
    }

    /// `(name, suffix, fused_params, gflops_640, act_mib_640)` per family and scale.
    struct ArchSpec(&'static str, &'static str, f64, f64, f64);

    const SPECS: [[ArchSpec; 5]; 2] = [
        [
            ArchSpec("folo-n", "n", 2.62e6, 6.54, 210.0),
            ArchSpec("folo-s", "s", 9.46e6, 21.59, 390.0),
            ArchSpec("folo-m", "m", 20.1e6, 68.10, 740.0),
            ArchSpec("folo-l", "l", 25.4e6, 87.15, 960.0),
            ArchSpec("folo-x", "x", 57.0e6, 195.27, 1650.0),
        ],
        [
            ArchSpec("folo2-n", "folo2-n", 1.98e6, 5.43, 180.0),
            ArchSpec("folo2-s", "folo2-s", 7.18e6, 18.20, 330.0),
            ArchSpec("folo2-m", "folo2-m", 18.2e6, 48.46, 620.0),
            ArchSpec("folo2-l", "folo2-l", 25.1e6, 83.32, 840.0),
            ArchSpec("folo2-x", "folo2-x", 47.2e6, 135.57, 1350.0),
        ],
    ];
    const V2_TRAIN_PARAMS: [f64; 5] = [2.58e6, 9.05e6, 23.9e6, 33.3e6, 63.4e6];

    impl ModelArch {
        #[cfg(test)]
        pub const ALL_V1: [ModelArch; 5] =
            [Self::v1(Arch::N), Self::v1(Arch::S), Self::v1(Arch::M), Self::v1(Arch::L), Self::v1(Arch::X)];
        #[cfg(test)]
        pub const ALL_V2: [ModelArch; 5] =
            [Self::v2(Arch::N), Self::v2(Arch::S), Self::v2(Arch::M), Self::v2(Arch::L), Self::v2(Arch::X)];

        pub const fn new(family: ArchFamily, scale: Arch) -> Self {
            Self { family, scale }
        }
        pub const fn v1(scale: Arch) -> Self {
            Self::new(ArchFamily::Folo, scale)
        }
        pub const fn v2(scale: Arch) -> Self {
            Self::new(ArchFamily::Folo2, scale)
        }
        pub const fn is_v2(self) -> bool {
            self.family.is_v2()
        }
        const fn scale_idx(self) -> usize {
            match self.scale {
                Arch::N => 0,
                Arch::S => 1,
                Arch::M => 2,
                Arch::L => 3,
                Arch::X => 4,
            }
        }
        const fn spec(self) -> &'static ArchSpec {
            &SPECS[self.is_v2() as usize][self.scale_idx()]
        }
        pub const fn as_str(self) -> &'static str {
            self.spec().0
        }
        pub const fn name_suffix(self) -> &'static str {
            self.spec().1
        }
        pub const fn wire_override(self) -> Option<&'static str> {
            if self.is_v2() { Some(self.as_str()) } else { None }
        }
        pub const fn params_f64(self) -> f64 {
            self.spec().2
        }
        pub const fn train_params_f64(self) -> f64 {
            if self.is_v2() { V2_TRAIN_PARAMS[self.scale_idx()] } else { self.params_f64() }
        }
        pub const fn gflops_640(self) -> f64 {
            self.spec().3
        }
        pub const fn act_mib_640(self) -> f64 {
            self.spec().4
        }

        pub fn parse(raw: &str) -> Option<Self> {
            let s = raw.trim().to_ascii_lowercase();
            let (family, rest) = match s.strip_prefix("folo2-") {
                Some(r) => (ArchFamily::Folo2, r),
                None => (ArchFamily::Folo, s.strip_prefix("folo-")?),
            };
            let scale = match rest {
                "n" => Arch::N,
                "s" => Arch::S,
                "m" => Arch::M,
                "l" => Arch::L,
                "x" => Arch::X,
                _ => return None,
            };
            Some(Self { family, scale })
        }

        pub fn from_cli_argv(argv: &[String]) -> Option<Self> {
            let mut iter = argv.iter();
            while let Some(arg) = iter.next() {
                if arg == "--model" || arg == "--arch" {
                    return iter.next().and_then(|v| Self::parse(v));
                }
                if let Some(rest) = arg.strip_prefix("--model=").or_else(|| arg.strip_prefix("--arch=")) {
                    return Self::parse(rest);
                }
            }
            None
        }

        pub fn matches_query(self, q_lower: &str) -> bool {
            self.as_str().contains(q_lower)
                || self.family.short_label() == q_lower
                || self.family.label().to_ascii_lowercase().contains(q_lower)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parse_and_format_round_trip_for_v1_and_v2() {
            for arch in ModelArch::ALL_V1.into_iter().chain(ModelArch::ALL_V2) {
                assert_eq!(ModelArch::parse(arch.as_str()), Some(arch));
                assert_eq!(ModelArch::parse(&arch.as_str().to_uppercase()), Some(arch));
                assert_eq!(arch.is_v2(), arch.as_str().starts_with("folo2-"));
                assert_eq!(arch.wire_override().is_some(), arch.is_v2());
            }
            assert_eq!((ModelArch::parse("folo3-n"), ModelArch::parse("yolo26n")), (None, None));
            assert_eq!(
                (ModelArch::v1(Arch::S).name_suffix(), ModelArch::v2(Arch::S).name_suffix()),
                ("s", "folo2-s")
            );
        }

        #[test]
        fn from_cli_argv_reads_both_flag_forms() {
            let argv = |a: &[&str]| a.iter().map(|s| (*s).into()).collect::<Vec<String>>();
            assert_eq!(
                ModelArch::from_cli_argv(&argv(&["folo", "train", "--model", "folo2-m", "--epochs", "50"])),
                Some(ModelArch::v2(Arch::M))
            );
            assert_eq!(
                ModelArch::from_cli_argv(&argv(&["folo", "train", "--model=folo2-x"])),
                Some(ModelArch::v2(Arch::X))
            );
            assert_eq!(ModelArch::from_cli_argv(&argv(&["folo", "train", "--weights", "a.folo"])), None);
        }

        #[test]
        fn v2_specs_scale_monotonically_and_are_more_compact_than_v1() {
            let mut prev = (0.0, 0.0, 0.0);
            for (v1, v2) in ModelArch::ALL_V1.into_iter().zip(ModelArch::ALL_V2) {
                assert!(v2.params_f64() > prev.0 && v2.gflops_640() > prev.1 && v2.act_mib_640() > prev.2);
                prev = (v2.params_f64(), v2.gflops_640(), v2.act_mib_640());
                assert!(
                    v2.params_f64() < v1.params_f64()
                        && v2.gflops_640() < v1.gflops_640()
                        && v2.act_mib_640() < v1.act_mib_640()
                );
            }
        }
    }
}

/// Where a local prediction runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Gpu,
    Cpu,
}

const KEEP: usize = 2;

struct Loaded {
    server: String,
    model_id: String,
    target: Target,
    etag: String,
    predictor: Arc<Mutex<Predictor>>,
}

static CACHE: Mutex<Vec<Loaded>> = Mutex::new(Vec::new());
static LOAD: Mutex<()> = Mutex::new(());
static GENERATION: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation(u64);

pub fn generation() -> Generation {
    Generation(GENERATION.load(Ordering::SeqCst))
}

#[derive(Clone, Debug)]
pub struct Ticket {
    line: Arc<AtomicU64>,
    n: u64,
}

impl Ticket {
    pub fn take(line: &Arc<AtomicU64>) -> Ticket {
        Ticket { line: line.clone(), n: line.fetch_add(1, Ordering::SeqCst) + 1 }
    }

    fn superseded() -> ApiError {
        ApiError::new("superseded", "A newer request replaced this one")
    }

    fn check(&self) -> ApiResult<()> {
        if self.line.load(Ordering::SeqCst) == self.n { Ok(()) } else { Err(Self::superseded()) }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Shared local GPU device and adapter name (initializes `folo-gpu` once; call off UI thread).
pub fn gpu() -> Result<(Device, String), String> {
    static GPU: OnceLock<Result<(Device, String), String>> = OnceLock::new();
    GPU.get_or_init(|| {
        let device = folo_gpu::init().map_err(|e| e.to_string())?;
        let ctx = folo_gpu::GpuContext::shared().map_err(|e| e.to_string())?;
        Ok((device, ctx.summary().name.clone()))
    })
    .clone()
}

fn engine_error(e: impl Into<folo_vision::Error>) -> ApiError {
    let e = e.into();
    match e.code() {
        "gpu_out_of_memory" => ApiError::new("gpu_out_of_memory", e.summary())
            .with_hint("Run it on the Local CPU, or on the server."),
        code @ ("invalid_weights" | "invalid_config") => ApiError::new(code, e.summary()),
        _ => ApiError::new("local_inference_failed", e.summary()),
    }
}

fn device(target: Target) -> ApiResult<(Device, String)> {
    match target {
        Target::Cpu => Ok((Device::Cpu, "CPU".into())),
        Target::Gpu => gpu().map(|(d, name)| (d, crate::ui::short_gpu(&name))).map_err(|e| {
            ApiError::new("no_gpu", format!("No GPU for local inference: {e}"))
                .with_hint("Choose Local CPU, or run on the server.")
        }),
    }
}

fn predictor_with(
    server: &str,
    model_id: &str,
    target: Target,
    generation: Generation,
    fetch: impl FnOnce(Option<&str>) -> ApiResult<Option<Weights>>,
) -> ApiResult<Arc<Mutex<Predictor>>> {
    let _loading = lock(&LOAD);
    let is = |l: &Loaded| l.server == server && l.model_id == model_id && l.target == target;
    let held = lock(&CACHE).iter().find(|l| is(l)).map(|l| (l.etag.clone(), l.predictor.clone()));
    let fresh = match (fetch(held.as_ref().map(|h| h.0.as_str())), held) {
        (Ok(Some(w)), _) => w,
        (Ok(None), Some(h)) => return Ok(touch(&h.1)),
        (Err(e), Some(h)) if e.code == "server_unreachable" => return Ok(touch(&h.1)),
        (Ok(None), None) => return Err(ApiError::new("bad_response", "The server sent no weights")),
        (Err(e), _) => return Err(e),
    };
    let (device, _) = device(target)?;
    let file = ModelFile::from_bytes(fresh.bytes).map_err(engine_error)?;
    let model = Detector::from_file_for_inference(&file, device, DType::F32).map_err(engine_error)?;
    let cfg = PredictConfig { imgsz: model.imgsz(), ..PredictConfig::default() };
    let s = cfg.imgsz;
    let predictor = Predictor::from_detector(model, cfg).map_err(engine_error)?;
    if target == Target::Gpu {
        predictor.predict(&folo_data::Image::new(s, s, [114; 3])).map_err(engine_error)?;
    }
    let predictor = Arc::new(Mutex::new(predictor));
    let mut cache = lock(&CACHE);
    if self::generation() != generation {
        return Ok(predictor);
    }
    cache.retain(|l| !is(l));
    cache.push(Loaded {
        server: server.into(),
        model_id: model_id.into(),
        target,
        etag: fresh.etag,
        predictor: predictor.clone(),
    });
    while cache.len() > KEEP {
        cache.remove(0);
    }
    Ok(predictor)
}

fn touch(p: &Arc<Mutex<Predictor>>) -> Arc<Mutex<Predictor>> {
    let mut cache = lock(&CACHE);
    if let Some(i) = cache.iter().position(|l| Arc::ptr_eq(&l.predictor, p)) {
        let l = cache.remove(i);
        cache.push(l);
    }
    p.clone()
}

/// Drop all cached predictors and bump generation so in-flight loads do not publish.
pub fn forget_all() {
    // App tests also switch backends. Keep those switches out of a cache test's
    // generation while its worker threads race one another.
    #[cfg(test)]
    let _serial = lock(&tests::SERIAL);
    invalidate_cache();
}

fn invalidate_cache() {
    GENERATION.fetch_add(1, Ordering::SeqCst);
    lock(&CACHE).clear();
}

/// Run a prediction locally (`device` reported as `"local:<name>"`).
pub fn predict(
    api: &dyn Backend,
    req: &PredictRequest,
    target: Target,
    generation: Generation,
    ticket: &Ticket,
) -> ApiResult<PredictResponse> {
    ticket.check()?;
    let (_, name) = device(target)?;
    let encoded;
    let bytes: &[u8] = match &req.input {
        PredictInput::File { bytes, .. } => bytes,
        PredictInput::Dataset { dataset_id, image_id } => match api.image(dataset_id, image_id, None)? {
            ImageData::Encoded(b) => {
                encoded = b;
                &encoded
            }
            ImageData::Rgba { .. } => {
                return Err(ApiError::new("not_supported", "Local inference needs an encoded image"));
            }
        },
    };
    let pred = predictor_with(&api.describe(), &req.model_id, target, generation, |etag| {
        ticket.check()?;
        api.model_weights(&req.model_id, etag)
    })?;
    run(&pred, bytes, req, &name, ticket)
}

/// Profile `fast`, `balanced`, and `accurate` presets locally on GPU or CPU (`device` reported as `"local:<name>"`).
pub fn profile(
    api: &dyn Backend,
    model_id: &str,
    probe: Option<&PredictInput>,
    req: &InferenceProfileRequest,
    target: Target,
    generation: Generation,
    ticket: &Ticket,
) -> ApiResult<InferenceProfileReport> {
    ticket.check()?;
    let (_, name) = device(target)?;
    let probe_img =
        match probe {
            Some(PredictInput::File { bytes, .. }) => Some(folo_data::decode(bytes).map_err(|e| {
                ApiError::new("image_decode_failed", format!("Could not read the image: {e}"))
            })?),
            Some(PredictInput::Dataset { dataset_id, image_id }) => {
                match api.image(dataset_id, image_id, None)? {
                    ImageData::Encoded(bytes) => Some(folo_data::decode(&bytes).map_err(|e| {
                        ApiError::new("image_decode_failed", format!("Could not read the image: {e}"))
                    })?),
                    ImageData::Rgba { .. } => None,
                }
            }
            None => None,
        };
    let pred = predictor_with(&api.describe(), model_id, target, generation, |etag| {
        ticket.check()?;
        api.model_weights(model_id, etag)
    })?;
    let mut p = lock(&pred);
    ticket.check()?;
    let cfg = ProfileConfig {
        budget_ms: req.budget_ms,
        override_preset: req.override_preset,
        task: req.task.unwrap_or(InferenceTask::Predict),
        overrides: PresetOverrides {
            imgsz: req.imgsz,
            rect: req.rect,
            conf: req.conf,
            max_det: req.max_det.map(|m| m as usize),
            ..PresetOverrides::default()
        },
        warmup: req.warmup.map(|w| w as usize),
        repeats: req.repeats.map(|r| r as usize),
        model_id: Some(model_id.to_string()),
        device_label: Some(format!("local:{name}")),
    };
    let imgs = probe_img.map(|im| [im]);
    profile_predictor_while(&mut p, imgs.as_ref().map(|a| &a[..]), &cfg, || ticket.check().is_ok())
        .map_err(engine_error)?
        .ok_or_else(Ticket::superseded)
}

fn run(
    predictor: &Mutex<Predictor>,
    bytes: &[u8],
    req: &PredictRequest,
    name: &str,
    ticket: &Ticket,
) -> ApiResult<PredictResponse> {
    let mut p = lock(predictor);
    ticket.check()?;
    let t = Instant::now();
    let img = folo_data::decode(bytes)
        .map_err(|e| ApiError::new("image_decode_failed", format!("Could not read the image: {e}")))?;
    let decode_ms = t.elapsed().as_secs_f64() * 1000.;
    let multi_view = if req.options.tile.is_some() {
        MultiViewMode::Tile
    } else if req.options.tta.is_some() {
        MultiViewMode::Tta
    } else {
        MultiViewMode::SinglePass
    };
    let profile = CheckpointProfile::from_detector(p.detector());
    let overrides = PresetOverrides {
        conf: Some(req.conf),
        iou: (req.iou_override || req.preset.is_none()).then_some(req.iou),
        max_det: Some(req.max_det.max(1) as usize),
        multi_view,
        ..PresetOverrides::default()
    };
    let resolved =
        resolve_inference(&profile, req.preset, InferenceTask::Predict, &overrides).map_err(engine_error)?;
    let mut options = req.options.clone();
    if let Some(tile) = &mut options.tile {
        tile.max_det = tile.max_det.min(resolved.max_det);
    }
    if let Some(tta) = &mut options.tta {
        tta.max_det = Some(tta.max_det.map_or(resolved.max_det, |n| n.min(resolved.max_det)));
    }
    let final_max_det = if let Some(tile) = &options.tile {
        tile.max_det
    } else if let Some(tta) = &options.tta {
        tta.max_det.unwrap_or(resolved.max_det)
    } else {
        resolved.max_det
    };
    p.apply_resolved(&resolved).map_err(engine_error)?;
    p.set_per_class_conf(req.per_class_conf.as_ref().filter(|m| !m.is_empty()).cloned())
        .map_err(engine_error)?;
    p.set_conf_inclusive(req.conf_inclusive);
    let mut out = if multi_view == MultiViewMode::SinglePass {
        p.predict(&img).map_err(engine_error)?
    } else {
        p.predict_with_options(&img, &options).map_err(engine_error)?
    };
    out.detections.truncate(final_max_det);
    let timing = folo_vision::Timing::new(
        out.timing.preprocess_ms + decode_ms,
        out.timing.inference_ms,
        out.timing.postprocess_ms,
    );
    let mut effective = resolved.to_api();
    effective.max_det = final_max_det as u32;
    Ok(PredictResponse {
        model_id: req.model_id.clone(),
        image: ImageSize { width: out.width, height: out.height },
        boxes: out.scored_boxes(p.classes()),
        timing: timing.to_api(),
        device: format!("local:{name}"),
        cold: false,
        effective: Some(Box::new(effective)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) static SERIAL: Mutex<()> = Mutex::new(());

    fn weights() -> Vec<u8> {
        static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
        BYTES
            .get_or_init(|| {
                let mut m =
                    folo_vision::FoloModel::new(folo_vision::ModelConfig::new("n", 2).unwrap()).unwrap();
                m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
                m.set_imgsz(64);
                let path = folo_test_support::TestFile::new("desktop-local", "m.folo");
                m.export(&path, folo_nn::io::FloatDType::F16).unwrap();
                std::fs::read(&path).unwrap()
            })
            .clone()
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 128]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    fn test_req(model_id: &str, bytes: Vec<u8>) -> PredictRequest {
        PredictRequest {
            model_id: model_id.into(),
            input: PredictInput::File { name: "x.png".into(), bytes: Arc::new(bytes) },
            preset: Some(crate::api::InferencePreset::Balanced),
            conf: 0.05,
            iou: 0.7,
            iou_override: false,
            max_det: 300,
            per_class_conf: None,
            conf_inclusive: false,
            options: Default::default(),
        }
    }

    #[test]
    fn folo2_weights_load_and_predict_locally() {
        let _serial = lock(&SERIAL);
        let mut m = folo_vision::FoloV2Model::new(folo_vision::FoloV2Config::new("n", 2).unwrap()).unwrap();
        m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
        m.set_imgsz(64);
        let path = folo_test_support::TestFile::new("desktop-local-v2", "m_v2.folo");
        m.export(&path, folo_nn::io::FloatDType::F16).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let p = predictor_with("test-v2", "m_v2", Target::Cpu, generation(), |_| {
            Ok(Some(Weights { bytes: bytes.clone(), etag: "\"v2\"".into() }))
        })
        .unwrap();
        let img = png(64, 48);
        let r = run(&p, &img, &test_req("m_v2", img.clone()), "CPU", &Ticket::take(&Arc::default())).unwrap();
        assert_eq!((r.image.width, r.image.height, r.device.as_str()), (64, 48, "local:CPU"));
        let eff = r.effective.as_ref().expect("effective settings");
        assert_eq!(
            (eff.preset, eff.nms_sigma, eff.multi_label),
            (Some(crate::api::InferencePreset::Balanced), None, false)
        );

        // Supersede during warmup, then during the interleaved timed rounds.
        for warmup in [2, 0] {
            let line = Arc::default();
            let ticket = Ticket::take(&line);
            let mut passes = 0;
            let cfg = ProfileConfig { warmup: Some(warmup), repeats: Some(3), ..Default::default() };
            let mut predictor = lock(&p);
            let original = predictor.config().clone();
            let report = profile_predictor_while(&mut predictor, None, &cfg, || {
                passes += 1;
                if passes == 2 {
                    Ticket::take(&line);
                }
                ticket.check().is_ok()
            })
            .unwrap();
            assert_eq!(passes, 2);
            assert!(report.is_none());
            assert_eq!(predictor.config(), &original);
        }

        // Tile and TTA cap effective.max_det consistently with resolved.max_det.
        let mut tile_req = test_req("m_v2", img.clone());
        tile_req.max_det = 120;
        let mut tile = folo_vision::TileConfig::new(64);
        tile.max_det = 40;
        tile_req.options = folo_vision::PredictOptions::with_tile(tile);
        let tile_res = run(&p, &img, &tile_req, "CPU", &Ticket::take(&Arc::default())).unwrap();
        assert_eq!(tile_res.effective.as_ref().unwrap().max_det, 40);

        let mut tta_req = test_req("m_v2", img.clone());
        tta_req.max_det = 50;
        let tta = folo_vision::TtaConfig { max_det: Some(200), ..Default::default() };
        tta_req.options = folo_vision::PredictOptions::with_tta(tta);
        let tta_res = run(&p, &img, &tta_req, "CPU", &Ticket::take(&Arc::default())).unwrap();
        assert_eq!(tta_res.effective.as_ref().unwrap().max_det, 50);
    }

    #[test]
    fn weights_load_once_and_revalidate_by_etag() {
        let _serial = lock(&SERIAL);
        let bytes = weights();
        let fresh = |etag: &str| Ok(Some(Weights { bytes: bytes.clone(), etag: etag.into() }));
        let srv = "test-local";
        let first = predictor_with(srv, "m_1", Target::Cpu, generation(), |held| {
            assert_eq!(held, None);
            fresh("\"a\"")
        })
        .unwrap();
        let same = predictor_with(srv, "m_1", Target::Cpu, generation(), |held| {
            assert_eq!(held, Some("\"a\""));
            Ok(None)
        })
        .unwrap();
        assert!(Arc::ptr_eq(&first, &same));
        assert!(Arc::ptr_eq(
            &first,
            &predictor_with(srv, "m_1", Target::Cpu, generation(), |_| Err(ApiError::new(
                "server_unreachable",
                "x"
            )))
            .unwrap()
        ));
        assert_eq!(
            predictor_with(srv, "m_1", Target::Cpu, generation(), |_| Err(ApiError::new(
                "model_not_found",
                "x"
            )))
            .err()
            .map(|e| e.code),
            Some("model_not_found".into())
        );
        let retrained = predictor_with(srv, "m_1", Target::Cpu, generation(), |_| fresh("\"b\"")).unwrap();
        assert!(!Arc::ptr_eq(&first, &retrained));
        assert!(
            predictor_with("elsewhere", "m_1", Target::Cpu, generation(), |held| {
                assert_eq!(held, None);
                fresh("\"a\"")
            })
            .is_ok()
        );
        let (img, ticket) = (png(64, 48), Ticket::take(&Arc::default()));
        let req = test_req("m_1", img.clone());
        let r = run(&retrained, &img, &req, "CPU", &ticket).unwrap();
        assert_eq!((r.image.width, r.image.height, r.device.as_str()), (64, 48, "local:CPU"));
        assert!(
            r.timing.total_ms > 0. && r.boxes.iter().all(|b| b.score >= 0.05 && b.x1 >= 0. && b.x2 <= 64.)
        );
        assert_eq!(
            run(&retrained, b"not an image", &req, "CPU", &ticket).err().map(|e| e.code),
            Some("image_decode_failed".into())
        );
    }

    #[test]
    fn superseded_runs_queued_behind_the_predictor_are_skipped() {
        let _serial = lock(&SERIAL);
        let bytes = weights();
        let p = predictor_with("test-ticket", "m_t", Target::Cpu, generation(), |_| {
            Ok(Some(Weights { bytes: bytes.clone(), etag: "\"t\"".into() }))
        })
        .unwrap();
        let (image, line) = (png(64, 48), Arc::default());
        let req = test_req("m_t", image.clone());
        let busy = lock(&*p);
        let tickets: Vec<Ticket> = (0..5).map(|_| Ticket::take(&line)).collect();
        let (shared, image, req) = (&*p, &image, &req);
        let answers: Vec<ApiResult<PredictResponse>> = std::thread::scope(|s| {
            let waiting: Vec<_> =
                tickets.iter().map(|t| s.spawn(move || run(shared, image, req, "CPU", t))).collect();
            std::thread::sleep(std::time::Duration::from_millis(50));
            drop(busy);
            waiting.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let codes: Vec<Option<String>> =
            answers.iter().map(|a| a.as_ref().err().map(|e| e.code.clone())).collect();
        assert_eq!(codes[..4], vec![Some("superseded".to_string()); 4][..], "only the newest runs");
        assert!(answers[4].is_ok());

        let stale = Ticket::take(&line);
        Ticket::take(&line);
        let api = crate::api::mock::MockBackend::new(0, true);
        assert_eq!(
            predict(&api, req, Target::Cpu, generation(), &stale).err().map(|e| e.code),
            Some("superseded".into())
        );

        let loading = lock(&LOAD);
        let waiting = Ticket::take(&line);
        let answer = std::thread::scope(|s| {
            let h = s.spawn(|| predict(&api, req, Target::Cpu, generation(), &waiting));
            std::thread::sleep(std::time::Duration::from_millis(50));
            Ticket::take(&line);
            drop(loading);
            h.join().unwrap()
        });
        assert_eq!(answer.err().map(|e| e.code), Some("superseded".into()));
    }

    #[test]
    fn concurrent_requests_build_the_model_once() {
        let _serial = lock(&SERIAL);
        let (bytes, fresh_loads, started) =
            (weights(), std::sync::atomic::AtomicUsize::new(0), std::sync::Barrier::new(2));
        let (a, b) = std::thread::scope(|s| {
            let load = || {
                started.wait();
                predictor_with("test-race", "m_r", Target::Cpu, generation(), |held| match held {
                    None => {
                        fresh_loads.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        Ok(Some(Weights { bytes: bytes.clone(), etag: "\"r\"".into() }))
                    }
                    Some(e) => {
                        assert_eq!(e, "\"r\"");
                        Ok(None)
                    }
                })
                .unwrap()
            };
            let (a, b) = (s.spawn(load), s.spawn(load));
            (a.join().unwrap(), b.join().unwrap())
        });
        assert_eq!(fresh_loads.load(Ordering::SeqCst), 1, "one download, one model");
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn a_load_across_a_backend_switch_is_not_kept() {
        let _serial = lock(&SERIAL);
        let (bytes, srv) = (weights(), "test-switch");
        assert!(
            predictor_with(srv, "m_s", Target::Cpu, generation(), |_| {
                invalidate_cache();
                Ok(Some(Weights { bytes: bytes.clone(), etag: "\"s\"".into() }))
            })
            .is_ok()
        );
        assert!(!lock(&CACHE).iter().any(|l| l.server == srv));
        let scheduled = generation();
        invalidate_cache();
        assert!(
            predictor_with(srv, "m_s", Target::Cpu, scheduled, |_| Ok(Some(Weights {
                bytes: bytes.clone(),
                etag: "\"s\"".into()
            })))
            .is_ok()
        );
        assert!(!lock(&CACHE).iter().any(|l| l.server == srv));
    }

    #[test]
    #[ignore]
    fn real_server_local_matches_the_server() {
        use crate::api::{Backend, ImageQuery, http::HttpBackend};
        let api = HttpBackend::new(&std::env::var("FOLO_SERVER").unwrap_or("http://127.0.0.1:7878".into()));
        let (model, ds) = (
            api.models().unwrap().into_iter().next().expect("a trained model"),
            api.datasets().unwrap().into_iter().next().expect("a dataset"),
        );
        let image = api
            .images(&ds.id, &ImageQuery { split: None, offset: 0, limit: 1, class: None })
            .unwrap()
            .images
            .remove(0);
        let req = PredictRequest {
            model_id: model.id,
            input: PredictInput::Dataset { dataset_id: ds.id, image_id: image.id },
            preset: Some(crate::api::InferencePreset::Balanced),
            conf: 0.05,
            iou: 0.7,
            iou_override: false,
            max_det: 300,
            per_class_conf: None,
            conf_inclusive: false,
            options: Default::default(),
        };
        let server = api.predict(&req).unwrap();
        let top = |r: &PredictResponse| r.boxes.iter().filter(|b| b.score >= 0.25).count();
        for target in [Target::Cpu, Target::Gpu] {
            if target == Target::Gpu && gpu().is_err() {
                continue;
            }
            for _ in 0..2 {
                let local =
                    predict(&api, &req, target, generation(), &Ticket::take(&Arc::default())).unwrap();
                assert_eq!(
                    (local.image.width, local.image.height),
                    (server.image.width, server.image.height)
                );
                let n = top(&server) as i64;
                assert!((top(&local) as i64 - n).abs() <= (n / 5).max(1), "{} vs {n}", top(&local));
                assert_eq!(local.boxes.is_empty(), server.boxes.is_empty());
                if let Some(a) = server.boxes.first() {
                    let b = &local.boxes[0];
                    assert!(
                        a.class == b.class
                            && (a.score - b.score).abs() < 0.05
                            && (a.x1 - b.x1).abs() < 2.
                            && (a.y2 - b.y2).abs() < 2.
                    );
                }
            }
        }
    }
}
