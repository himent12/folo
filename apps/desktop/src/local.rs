//! In-process Playground inference on local GPU (`folo-gpu`) or CPU, with ETag-revalidated weights.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use folo_core::{DType, Device};
use folo_nn::io::ModelFile;
use folo_vision::{Detector, PredictConfig, Predictor};

use crate::api::{
    ApiError, ApiResult, Backend, ImageData, ImageSize, PredictInput, PredictRequest, PredictResponse,
    Weights,
};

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
/// Serializes weight downloads/revalidations and model builds so peak RAM/VRAM stays bounded.
static LOAD: Mutex<()> = Mutex::new(());
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Cache generation captured when a request is scheduled so backend switches discard stale loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation(u64);

pub fn generation() -> Generation {
    Generation(GENERATION.load(Ordering::SeqCst))
}

/// Latest-wins ticket for a Playground line so superseded queued runs skip inference.
#[derive(Clone, Debug)]
pub struct Ticket {
    line: Arc<AtomicU64>,
    n: u64,
}

impl Ticket {
    pub fn take(line: &Arc<AtomicU64>) -> Ticket {
        Ticket { line: line.clone(), n: line.fetch_add(1, Ordering::SeqCst) + 1 }
    }

    fn check(&self) -> ApiResult<()> {
        if self.line.load(Ordering::SeqCst) == self.n {
            Ok(())
        } else {
            Err(ApiError::new("superseded", "A newer prediction replaced this one"))
        }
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

fn predictor(
    api: &dyn Backend,
    model_id: &str,
    target: Target,
    generation: Generation,
    ticket: &Ticket,
) -> ApiResult<Arc<Mutex<Predictor>>> {
    predictor_with(&api.describe(), model_id, target, generation, |etag| {
        ticket.check()?;
        api.model_weights(model_id, etag)
    })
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
    run(&*predictor(api, &req.model_id, target, generation, ticket)?, bytes, req, &name, ticket)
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
    let cfg = PredictConfig {
        conf: req.conf,
        iou: req.iou,
        max_det: req.max_det.max(1) as usize,
        ..p.config().clone()
    };
    p.set_config(cfg).map_err(engine_error)?;
    p.set_per_class_conf(req.per_class_conf.as_ref().filter(|m| !m.is_empty()).cloned())
        .map_err(engine_error)?;
    p.set_conf_inclusive(req.conf_inclusive);
    let out = p.predict(&img).map_err(engine_error)?;
    let timing = folo_vision::Timing::new(
        out.timing.preprocess_ms + decode_ms,
        out.timing.inference_ms,
        out.timing.postprocess_ms,
    );
    Ok(PredictResponse {
        model_id: req.model_id.clone(),
        image: ImageSize { width: out.width, height: out.height },
        boxes: out.scored_boxes(p.classes()),
        timing: timing.to_api(),
        device: format!("local:{name}"),
        cold: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    static SERIAL: Mutex<()> = Mutex::new(());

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
            conf: 0.05,
            iou: 0.7,
            max_det: 300,
            per_class_conf: None,
            conf_inclusive: false,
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
        let req = test_req("m_v2", img.clone());
        let r = run(&p, &img, &req, "CPU", &Ticket::take(&Arc::default())).unwrap();
        assert_eq!((r.image.width, r.image.height, r.device.as_str()), (64, 48, "local:CPU"));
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
        let offline = predictor_with(srv, "m_1", Target::Cpu, generation(), |_| {
            Err(ApiError::new("server_unreachable", "x"))
        });
        assert!(Arc::ptr_eq(&first, &offline.unwrap()));
        let gone = predictor_with(srv, "m_1", Target::Cpu, generation(), |_| {
            Err(ApiError::new("model_not_found", "x"))
        });
        assert_eq!(gone.err().map(|e| e.code), Some("model_not_found".into()));
        let retrained = predictor_with(srv, "m_1", Target::Cpu, generation(), |_| fresh("\"b\"")).unwrap();
        assert!(!Arc::ptr_eq(&first, &retrained));
        assert!(
            predictor_with("elsewhere", "m_1", Target::Cpu, generation(), |held| {
                assert_eq!(held, None);
                fresh("\"a\"")
            })
            .is_ok()
        );
        let img = png(64, 48);
        let req = test_req("m_1", img.clone());
        let ticket = Ticket::take(&Arc::default());
        let r = run(&retrained, &img, &req, "CPU", &ticket).unwrap();
        assert_eq!((r.image.width, r.image.height, r.device.as_str()), (64, 48, "local:CPU"));
        assert!(r.timing.total_ms > 0.);
        assert!(r.boxes.iter().all(|b| b.score >= 0.05 && b.x1 >= 0. && b.x2 <= 64.));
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
        let image = png(64, 48);
        let req = test_req("m_t", image.clone());
        let line = Arc::default();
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
        let bytes = weights();
        let fresh_loads = std::sync::atomic::AtomicUsize::new(0);
        let started = std::sync::Barrier::new(2);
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
        let bytes = weights();
        let srv = "test-switch";
        let p = predictor_with(srv, "m_s", Target::Cpu, generation(), |_| {
            forget_all();
            Ok(Some(Weights { bytes: bytes.clone(), etag: "\"s\"".into() }))
        });
        assert!(p.is_ok());
        assert!(!lock(&CACHE).iter().any(|l| l.server == srv));
        let scheduled = generation();
        forget_all();
        let late = predictor_with(srv, "m_s", Target::Cpu, scheduled, |_| {
            Ok(Some(Weights { bytes: bytes.clone(), etag: "\"s\"".into() }))
        });
        assert!(late.is_ok());
        assert!(!lock(&CACHE).iter().any(|l| l.server == srv));
    }

    #[test]
    #[ignore]
    fn real_server_local_matches_the_server() {
        use crate::api::{Backend, ImageQuery, http::HttpBackend};
        let api = HttpBackend::new(&std::env::var("FOLO_SERVER").unwrap_or("http://127.0.0.1:7878".into()));
        let model = api.models().unwrap().into_iter().next().expect("a trained model");
        let ds = api.datasets().unwrap().into_iter().next().expect("a dataset");
        let image = api
            .images(&ds.id, &ImageQuery { split: None, offset: 0, limit: 1, class: None })
            .unwrap()
            .images
            .remove(0);
        let req = PredictRequest {
            model_id: model.id,
            input: PredictInput::Dataset { dataset_id: ds.id, image_id: image.id },
            conf: 0.05,
            iou: 0.7,
            max_det: 300,
            per_class_conf: None,
            conf_inclusive: false,
        };
        let server = api.predict(&req).unwrap();
        let top = |r: &PredictResponse| r.boxes.iter().filter(|b| b.score >= 0.25).count();
        println!(
            "server  {:>3} boxes, {:>3} >= 0.25, {:.1} ms on {}",
            server.boxes.len(),
            top(&server),
            server.timing.total_ms,
            server.device
        );
        for target in [Target::Cpu, Target::Gpu] {
            if target == Target::Gpu && gpu().is_err() {
                println!("no GPU: {:?}", gpu().err());
                continue;
            }
            for _ in 0..2 {
                let local =
                    predict(&api, &req, target, generation(), &Ticket::take(&Arc::default())).unwrap();
                println!(
                    "{:<7} {:>3} boxes, {:>3} >= 0.25, {:.1} ms on {}",
                    format!("{target:?}"),
                    local.boxes.len(),
                    top(&local),
                    local.timing.total_ms,
                    local.device
                );
                assert_eq!(
                    (local.image.width, local.image.height),
                    (server.image.width, server.image.height)
                );
                let n = top(&server) as i64;
                assert!((top(&local) as i64 - n).abs() <= (n / 5).max(1), "{} vs {n}", top(&local));
                assert_eq!(local.boxes.is_empty(), server.boxes.is_empty());
                if let Some(a) = server.boxes.first() {
                    let b = &local.boxes[0];
                    assert_eq!(a.class, b.class);
                    assert!(
                        (a.score - b.score).abs() < 0.05
                            && (a.x1 - b.x1).abs() < 2.
                            && (a.y2 - b.y2).abs() < 2.
                    );
                }
            }
        }
    }
}
