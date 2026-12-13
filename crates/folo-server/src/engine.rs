//! Device selection, GPU enumeration, engine error mapping, and the LRU predictor cache.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::SystemTime;

use axum::http::StatusCode;
use folo_api::{AmpSupport, Capabilities, GpuBackend, GpuInfo, TensorCoreSupport};
use folo_core::Device;
use folo_nn::io::ModelFile;
use folo_vision::predict::f16_unavailable;
use folo_vision::train::{can_place, resolve_device};
use folo_vision::{Detector, Precision, PredictConfig, Predictor};

use crate::error::{Error, Result};
use crate::util::Flight;

/// Loaded models kept by [`Predictors`] (LRU).
pub const PREDICTOR_CACHE: usize = 4;

/// Maps an engine error to the API envelope.
pub fn engine_error(e: folo_vision::Error) -> Error {
    use folo_vision::Error as E;
    let msg = e.summary();
    match &e {
        E::Config(_) => Error::new(StatusCode::BAD_REQUEST, "invalid_config", msg).hint(
            "TrainConfig in docs/API.md lists every field's accepted values (over MCP: the train tool's inputSchema)",
        ),
        E::Dataset(_) => Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", msg),
        E::DeviceNotFound(_) => Error::new(StatusCode::NOT_FOUND, "device_not_found", msg).hint(format!(
            "this machine has {}; use device `auto` (the GPU when there is one) or `cpu`",
            crate::system::available_devices()
        )),
        _ if e.is_gpu_out_of_memory() => Error::new(StatusCode::INSUFFICIENT_STORAGE, "gpu_out_of_memory", msg)
            .hint("lower `batch` or `imgsz`, or use a smaller `arch` (folo-n, folo-s)"),
        E::Unsupported(_) => Error::new(StatusCode::NOT_IMPLEMENTED, "not_implemented", msg),
        E::NotSupported(_) => Error::new(StatusCode::NOT_IMPLEMENTED, "not_supported", msg).hint(
            "set `amp: false` to train in f32, or restart this server with tensor cores (`folo serve \
             --tensor-cores`, or FOLO_GPU_TENSOR_CORES=1) on a GPU that has them; GET /api/system's \
             `capabilities.amp` says when amp is available",
        ),
        _ if e.code() == "invalid_weights" => Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_weights", msg),
        _ => {
            let code = e.code();
            let status = folo_api::codes::find(code)
                .and_then(|c| StatusCode::from_u16(c.status).ok())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            Error::new(status, code, msg)
        }
    }
}

/// Maps a `folo-nn` error through [`engine_error`].
pub fn nn_error(e: folo_nn::Error) -> Error {
    engine_error(e.into())
}

pub(crate) fn train_config_from_api(
    config: &folo_api::TrainConfig,
    arch_override: Option<&str>,
) -> folo_vision::Result<folo_vision::TrainConfig> {
    folo_vision::TrainConfig::from_api_with_arch(config, arch_override)
}

fn is_auto(device: &str) -> bool {
    matches!(device.trim().to_ascii_lowercase().as_str(), "" | "auto")
}

fn init_gpu_for(device: &str) {
    let d = device.trim().to_ascii_lowercase();
    if (is_auto(&d) || d.starts_with("gpu") || d.starts_with("cuda"))
        && let Err(e) = folo_gpu::init()
    {
        tracing::debug!("no GPU backend: {e}");
    }
}

/// Resolves `device` (`auto`, `cpu`, `gpu`, `gpu:<n>`) and checks placement.
pub fn resolve(device: &str) -> Result<Device> {
    init_gpu_for(device);
    let d = resolve_device(device).map_err(engine_error)?;
    if is_auto(device) && can_place(d).is_err() {
        return Ok(Device::Cpu);
    }
    can_place(d).map_err(engine_error)?;
    Ok(d)
}

/// Human-readable device description for `Run.device`.
pub fn describe(device: Device) -> String {
    match device {
        Device::Cpu => format!("{} (cpu)", crate::system::host_info().cpu_name),
        Device::Gpu(_) => folo_gpu::GpuContext::shared().map_or_else(
            |_| device.to_string(),
            |ctx| format!("{} ({})", ctx.summary().name, ctx.summary().backend.to_ascii_lowercase()),
        ),
    }
}

fn api_backend(name: &str) -> Option<GpuBackend> {
    match name {
        "Vulkan" => Some(GpuBackend::Vulkan),
        "Dx12" => Some(GpuBackend::Dx12),
        "Metal" => Some(GpuBackend::Metal),
        _ => None,
    }
}

fn adapter_rank(a: &folo_gpu::AdapterSummary) -> (u8, u8) {
    let ty = match a.device_type.as_str() {
        "DiscreteGpu" => 0,
        "IntegratedGpu" => 1,
        "VirtualGpu" => 2,
        _ => 3,
    };
    (ty, u8::from(!matches!(a.backend.as_str(), "Vulkan" | "Metal")))
}

/// Physical GPU adapters enumerated once per process, best first.
pub fn adapters() -> &'static [folo_gpu::AdapterSummary] {
    static ADAPTERS: OnceLock<Vec<folo_gpu::AdapterSummary>> = OnceLock::new();
    ADAPTERS.get_or_init(|| {
        let mut adapters: Vec<_> = folo_gpu::GpuContext::enumerate(&folo_gpu::GpuOptions::from_env())
            .into_iter()
            .filter(|a| a.device_type != "Cpu" && api_backend(&a.backend).is_some())
            .collect();
        adapters.sort_by_key(adapter_rank);
        adapters
    })
}

/// Deduplicated physical GPUs for `/api/system`, with the active adapter at ordinal 0.
pub fn gpus() -> Vec<GpuInfo> {
    static GPUS: OnceLock<Vec<GpuInfo>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let mut adapters = adapters().to_vec();
        if folo_core::backend::backend(Device::Gpu(0)).is_ok()
            && let Ok(ctx) = folo_gpu::GpuContext::shared()
        {
            let s = ctx.summary();
            if let Some(i) = adapters.iter().position(|a| a.name == s.name && a.backend == s.backend) {
                let a = adapters.remove(i);
                adapters.insert(0, a);
            }
        }
        let (mut seen, mut out) = (HashSet::new(), Vec::new());
        for a in adapters {
            if seen.insert((a.vendor, a.device, a.name.clone())) {
                out.push(GpuInfo {
                    ordinal: out.len() as u32,
                    name: a.name,
                    backend: api_backend(&a.backend).expect("filtered above"),
                    memory_bytes: a.memory_bytes,
                    util: None,
                });
            }
        }
        out
    })
    .clone()
}

/// Compute capabilities of `device: auto` for `/api/system`.
pub fn capabilities() -> Capabilities {
    let device = resolve("auto").unwrap_or(Device::Cpu);
    let tensor_cores = match (!device.is_cpu()).then(|| folo_gpu::context_for(device)).flatten() {
        Some(ctx) => {
            let enabled = ctx.tensor_cores();
            TensorCoreSupport {
                available: ctx.summary().tensor_cores,
                enabled,
                reason: (!enabled).then(|| ctx.tensor_cores_status()),
            }
        }
        None => TensorCoreSupport {
            available: false,
            enabled: false,
            reason: Some(match folo_gpu::init() {
                Err(e) => format!("off: no usable GPU ({e})"),
                Ok(_) => "off: device auto runs on the CPU".into(),
            }),
        },
    };
    let amp = match folo_vision::train::amp_available(device) {
        Ok(()) => AmpSupport { available: true, reason: None },
        Err(e) => AmpSupport { available: false, reason: Some(e.to_string()) },
    };
    Capabilities {
        device: device.to_string(),
        shader_f16: f16_unavailable(device).is_none(),
        tensor_cores,
        amp,
    }
}

/// Reads a `.folo` file into memory (avoiding mmap so Windows checkpoints can be replaced in place).
pub fn read_model_file(path: &Path) -> Result<ModelFile> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::new(
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("{} no longer exists", path.display()),
            )
        } else {
            Error::internal(format!("reading {}: {e}", path.display()))
        }
    })?;
    ModelFile::from_bytes(bytes).map_err(nn_error)
}

/// Throughput-table [`crate::throughput::DeviceId`] for `device`.
pub fn device_id(device: Device) -> crate::throughput::DeviceId {
    static CPU_NAME: OnceLock<String> = OnceLock::new();
    let device_name = match device {
        Device::Cpu => CPU_NAME.get_or_init(|| crate::system::host_info().cpu_name).clone(),
        Device::Gpu(_) => {
            folo_gpu::context_for(device).map_or_else(|| device.to_string(), |c| c.summary().name.clone())
        }
    };
    crate::throughput::DeviceId { device: device.to_string(), device_name }
}

/// True when tensor-core kernels are active on `device`.
pub fn tensor_cores_on(device: Device) -> bool {
    folo_gpu::context_for(device).is_some_and(|c| c.tensor_cores())
}

/// Releases pooled GPU memory back to the driver if a context exists for `device`.
pub fn release_gpu_memory(device: Device) {
    let Some(ctx) = (!device.is_cpu()).then(|| folo_gpu::context_for(device)).flatten() else { return };
    match ctx.release_memory() {
        Ok(bytes) if bytes > 0 => {
            tracing::debug!(
                "released {:.1} MiB of pooled GPU memory on {device}",
                bytes as f64 / (1 << 20) as f64
            )
        }
        Ok(_) => {}
        Err(e) => tracing::warn!("releasing GPU memory on {device}: {e}"),
    }
}

/// GPU buffer pool stats for `gpu:0` if its context already exists.
pub fn gpu_pool() -> Option<folo_api::GpuPool> {
    let s = folo_gpu::context_for(Device::Gpu(0))?.pool_stats();
    Some(folo_api::GpuPool {
        device: Device::Gpu(0).to_string(),
        live_bytes: s.live_bytes,
        cached_bytes: s.cached_bytes,
        peak_live_bytes: s.peak_live_bytes,
    })
}

/// Opens `.folo` weights for fused eval inference on `device` at `precision`.
pub fn open_model(path: &Path, device: Device, precision: Precision) -> Result<Detector> {
    let file = read_model_file(path)?;
    let dtype = effective_precision(device, precision).dtype();
    folo_vision::precompile::precompile_inference(&file, device, dtype, "serve", "");
    can_place(device).map_err(engine_error)?;
    Detector::from_file_for_inference(&file, device, dtype).map_err(nn_error)
}

/// Falls back from f16 to f32 (with a warning) when `device` lacks f16 compute.
pub fn effective_precision(device: Device, wanted: Precision) -> Precision {
    match (wanted, f16_unavailable(device)) {
        (Precision::F16, Some(why)) => {
            tracing::warn!("precision f16: {why}");
            Precision::F32
        }
        (p, _) => p,
    }
}

/// Identity of a weights file on disk (path, size, mtime).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileKey {
    /// File path.
    pub path: PathBuf,
    /// Size in bytes.
    pub len: u64,
    /// Modification time.
    pub modified: Option<SystemTime>,
}

impl FileKey {
    /// Reads current metadata of `path` into a [`FileKey`].
    pub fn of(path: &Path) -> std::io::Result<FileKey> {
        let m = std::fs::metadata(path)?;
        Ok(FileKey { path: path.to_path_buf(), len: m.len(), modified: m.modified().ok() })
    }
}

/// Cached predictor and whether it has completed its first warm-up inference.
pub struct Loaded {
    /// The predictor.
    pub predictor: Predictor,
    /// True after at least one prediction.
    pub warm: bool,
}

type PredictorKey = (FileKey, Device, Precision);
type Cached = (FileKey, Device, Precision, Arc<Mutex<Loaded>>);
type PredictorFlight = Arc<Flight<Result<Arc<Mutex<Loaded>>>>>;

#[derive(Default)]
struct PredictorCache {
    entries: Vec<Cached>,
    in_flight: HashMap<PredictorKey, PredictorFlight>,
}

/// Single-flight LRU cache of loaded predictors keyed by `(FileKey, Device, Precision)`.
#[derive(Default)]
pub struct Predictors {
    cache: Mutex<PredictorCache>,
}

impl Predictors {
    fn lock(&self) -> MutexGuard<'_, PredictorCache> {
        self.cache.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Returns or loads the predictor for `(path, device, precision)`.
    pub fn get(&self, path: &Path, device: Device, precision: Precision) -> Result<Arc<Mutex<Loaded>>> {
        let key =
            FileKey::of(path).map_err(|e| Error::internal(format!("reading {}: {e}", path.display())))?;
        self.get_or_load(key, device, precision, || {
            let model = open_model(path, device, precision)?;
            let cfg = PredictConfig { imgsz: model.imgsz(), ..PredictConfig::default() };
            let predictor = Predictor::from_detector(model, cfg).map_err(engine_error)?;
            Ok(Arc::new(Mutex::new(Loaded { predictor, warm: false })))
        })
    }

    fn get_or_load(
        &self,
        key: FileKey,
        device: Device,
        precision: Precision,
        mut load: impl FnMut() -> Result<Arc<Mutex<Loaded>>>,
    ) -> Result<Arc<Mutex<Loaded>>> {
        let fkey = (key.clone(), device, precision);
        loop {
            let role = {
                let mut cache = self.lock();
                if let Some(i) =
                    cache.entries.iter().position(|(k, d, q, _)| *k == key && *d == device && *q == precision)
                {
                    let hit = cache.entries.remove(i);
                    let p = hit.3.clone();
                    cache.entries.push(hit);
                    return Ok(p);
                }
                if let Some(existing) = cache.in_flight.get(&fkey).cloned() {
                    Err(existing)
                } else {
                    let created = Flight::new();
                    cache.in_flight.insert(fkey.clone(), created.clone());
                    Ok(created)
                }
            };
            match role {
                Err(existing) => {
                    if let Some(res) = existing.wait() {
                        return res;
                    }
                }
                Ok(mine) => {
                    struct Cleanup<'a> {
                        predictors: &'a Predictors,
                        key: PredictorKey,
                        flight: PredictorFlight,
                        done: bool,
                    }
                    impl Drop for Cleanup<'_> {
                        fn drop(&mut self) {
                            if !self.done {
                                let mut cache = self.predictors.lock();
                                if cache
                                    .in_flight
                                    .get(&self.key)
                                    .is_some_and(|f| Arc::ptr_eq(f, &self.flight))
                                {
                                    cache.in_flight.remove(&self.key);
                                }
                                drop(cache);
                                self.flight.abort();
                            }
                        }
                    }
                    let mut guard =
                        Cleanup { predictors: self, key: fkey.clone(), flight: mine.clone(), done: false };
                    let outcome = load();
                    {
                        let mut cache = self.lock();
                        if cache.in_flight.get(&fkey).is_some_and(|f| Arc::ptr_eq(f, &mine)) {
                            cache.in_flight.remove(&fkey);
                            if let Ok(p) = &outcome {
                                cache.entries.retain(|(k, d, q, _)| {
                                    !(k.path == key.path && *d == device && *q == precision)
                                });
                                cache.entries.push((key.clone(), device, precision, p.clone()));
                                while cache.entries.len() > PREDICTOR_CACHE {
                                    cache.entries.remove(0);
                                }
                            }
                        }
                    }
                    mine.finish(outcome.clone());
                    guard.done = true;
                    return outcome;
                }
            }
        }
    }

    /// Drops every cached predictor and returns whether any cached or in-flight entry used a GPU.
    pub fn clear(&self) -> bool {
        let (dropped, in_flight_gpu) = {
            let mut cache = self.lock();
            let dropped = std::mem::take(&mut cache.entries);
            let in_flight_gpu = cache.in_flight.keys().any(|(_, d, _)| !d.is_cpu());
            cache.in_flight.clear();
            (dropped, in_flight_gpu)
        };
        dropped.iter().any(|(_, d, _, _)| !d.is_cpu()) || in_flight_gpu
    }

    /// Drops every cached or in-flight predictor for `path`.
    pub fn forget(&self, path: &Path) {
        let mut cache = self.lock();
        cache.entries.retain(|(k, _, _, _)| k.path != path);
        cache.in_flight.retain(|(k, _, _), _| k.path != path);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use folo_vision::FoloModel;

    use super::*;

    fn tiny_loaded() -> Arc<Mutex<Loaded>> {
        let mut m = FoloModel::with_rng(
            folo_nn::io::ModelConfig::new("n", 1).unwrap(),
            &mut folo_core::rng::Rng::seed(1),
        )
        .unwrap();
        m.set_classes(vec!["cat".into()]).unwrap();
        m.set_imgsz(64);
        let predictor = Predictor::new(m, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
        Arc::new(Mutex::new(Loaded { predictor, warm: false }))
    }

    fn key(name: &str) -> FileKey {
        FileKey { path: PathBuf::from(name), len: 1, modified: None }
    }

    fn wait_parked(predictors: &Predictors, name: &str) -> bool {
        let fk = (key(name), Device::Cpu, Precision::F32);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if predictors.lock().in_flight[&fk].waiters() >= 1 {
                return true;
            }
            std::thread::yield_now();
        }
        false
    }

    #[test]
    fn predictors_singleflight_deduplicates_same_key_and_runs_distinct_keys_in_parallel() {
        let predictors = Predictors::default();
        let (loads, entered, release, loaded) =
            (AtomicUsize::new(0), Barrier::new(2), Barrier::new(2), tiny_loaded());
        let (p1, p2) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                predictors
                    .get_or_load(key("a.folo"), Device::Cpu, Precision::F32, || {
                        loads.fetch_add(1, Ordering::SeqCst);
                        entered.wait();
                        release.wait();
                        Ok(loaded.clone())
                    })
                    .unwrap()
            });
            entered.wait();
            let h2 = s.spawn(|| {
                predictors
                    .get_or_load(key("a.folo"), Device::Cpu, Precision::F32, || {
                        loads.fetch_add(1, Ordering::SeqCst);
                        Ok(loaded.clone())
                    })
                    .unwrap()
            });
            let parked = wait_parked(&predictors, "a.folo");
            release.wait();
            let res = (h1.join().unwrap(), h2.join().unwrap());
            assert!(parked, "waiter did not park in Flight::wait");
            res
        });
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&p1, &p2));

        let both = crate::util::Rendezvous::new();
        std::thread::scope(|s| {
            let handles: Vec<_> = ["b.folo", "c.folo"]
                .into_iter()
                .map(|name| {
                    let (preds, both, loaded) = (&predictors, &both, &loaded);
                    s.spawn(move || {
                        let mut met = false;
                        preds
                            .get_or_load(key(name), Device::Cpu, Precision::F32, || {
                                met = both.arrive(std::time::Duration::from_secs(5));
                                Ok(loaded.clone())
                            })
                            .unwrap();
                        assert!(met, "distinct predictor keys did not load concurrently");
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn predictors_singleflight_recovers_from_panic_and_respects_forget() {
        let predictors = Predictors::default();
        let (entered, release, loaded, panicking) =
            (Barrier::new(2), Barrier::new(2), tiny_loaded(), AtomicBool::new(true));
        std::thread::scope(|s| {
            let leader = s.spawn(|| {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = predictors.get_or_load(key("panic.folo"), Device::Cpu, Precision::F32, || {
                        entered.wait();
                        release.wait();
                        if panicking.swap(false, Ordering::SeqCst) {
                            panic!("boom");
                        }
                        unreachable!()
                    });
                }));
            });
            entered.wait();
            let waiter = s.spawn(|| {
                predictors
                    .get_or_load(key("panic.folo"), Device::Cpu, Precision::F32, || Ok(loaded.clone()))
                    .unwrap()
            });
            let parked = wait_parked(&predictors, "panic.folo");
            release.wait();
            leader.join().unwrap();
            let got = waiter.join().unwrap();
            assert!(parked, "waiter did not park in Flight::wait");
            assert!(Arc::ptr_eq(&got, &loaded));
        });

        let (entered, release) = (Barrier::new(2), Barrier::new(2));
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                predictors
                    .get_or_load(key("stale.folo"), Device::Cpu, Precision::F32, || {
                        entered.wait();
                        release.wait();
                        Ok(loaded.clone())
                    })
                    .unwrap()
            });
            entered.wait();
            predictors.forget(Path::new("stale.folo"));
            release.wait();
            h.join().unwrap();
        });
        assert!(predictors.lock().entries.iter().all(|(k, _, _, _)| k.path != Path::new("stale.folo")));
    }

    #[test]
    fn engine_errors_keep_their_codes() {
        use folo_vision::Error as E;
        let e = engine_error(E::NotSupported("mixed-precision training (amp) needs tensor cores".into()));
        assert_eq!((e.status, e.body.code.as_str()), (StatusCode::NOT_IMPLEMENTED, "not_supported"));
        assert!(e.body.hint.is_some());
        for err in [E::Config("x".into()), E::Unsupported("x".into()), E::Failed("x".into())] {
            let code = err.code();
            let got = engine_error(err);
            assert_eq!(
                (got.body.code.as_str(), got.status.as_u16()),
                (code, folo_api::codes::find(code).unwrap().status)
            );
        }
    }
}
