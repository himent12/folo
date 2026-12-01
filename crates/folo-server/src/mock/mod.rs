//! `MockStore`: deterministic, realistic data for UI work before (or without) the engine.
//!
//! Three procedural datasets, six models, six finished runs (one stopped, one failed) with full metric histories,
//! and one live run that advances in real time (100 epochs in ~10 minutes, then it loops). Runs created through the
//! API are simulated the same way. Datasets registered from disk are scanned for real.
//!
//! Files: `store` is the [`Store`] implementation; `catalog` seeds the datasets, runs and models; `datasets`
//! (procedural and registered datasets), `scene` (procedural images and their exact labels), `runs/` (simulated
//! runs: curves, clock, events, the shared training slot), `models` (fake detections and evaluations), `val`
//! (`POST /api/val`), `weights` (generated `.folo` files), `throughput` (fixed throughput table) and `cloud`
//! (simulated cloud compute, [`MockCloud`]).

mod catalog;
mod cloud;
mod datasets;
mod models;
mod runs;
mod scene;
mod store;
mod throughput;
mod val;
mod weights;

use std::sync::{Arc, Mutex, RwLock};

use axum::http::StatusCode;
use folo_api::{
    AmpSupport, Capabilities, CloudAvailability, CloudConnection, CloudInstance, CloudOffer, CloudProvider,
    Compute, GpuBackend, Model, Optimizer, TensorCoreSupport, TrainConfig,
};

use crate::error::{Error, Result};
use crate::store::Store;
use datasets::DatasetEntry;
use models::StaticModel;
use runs::SimRun;

pub use cloud::{ENV_MOCK_CLOUD, MockCloud, PHASE_S};
pub use runs::TICK;

const DEVICE: &str = "NVIDIA GeForce RTX 4080 SUPER (vulkan)";
const MOCK_GPU: &str = "NVIDIA GeForce RTX 4080 SUPER";
const LIVE_RUN: &str = "run_3c02";
const CLOUD_RUN: &str = "run_3c01";

/// The mock store. See the module docs.
pub struct MockStore {
    datasets: RwLock<Vec<Arc<DatasetEntry>>>,
    retired: RwLock<Vec<(Option<std::path::PathBuf>, folo_api::DatasetFormat, String)>>,
    models: RwLock<Vec<StaticModel>>,
    runs: RwLock<Vec<(Arc<SimRun>, Arc<DatasetEntry>)>>,
    queue: Mutex<Vec<Arc<SimRun>>>,
    weights: weights::MockWeights,
    tensor_cores: MockTensorCores,
    throughput: crate::throughput::Throughput,
    cloud: MockCloud,
    connections: RwLock<Vec<CloudConnection>>,
}

/// Environment variable that picks the mock GPU's tensor-core state ([`MockTensorCores`]): `on`, `off`, or `none`.
pub const ENV_MOCK_TENSOR_CORES: &str = "FOLO_MOCK_TENSOR_CORES";

/// The mock GPU's tensor cores, as `/api/system`'s `capabilities` reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MockTensorCores {
    /// Vulkan with `--tensor-cores`: tensor cores and `amp` available.
    #[default]
    On,
    /// Vulkan without `--tensor-cores`: available but not enabled, so no `amp`.
    Off,
    /// DX12 without cooperative matrices: neither tensor cores nor `amp`.
    None,
}

impl MockTensorCores {
    /// [`ENV_MOCK_TENSOR_CORES`], or [`MockTensorCores::On`] when unset or unrecognised.
    pub fn from_env() -> Self {
        Self::parse(&std::env::var(ENV_MOCK_TENSOR_CORES).unwrap_or_default())
    }

    /// Parses an [`ENV_MOCK_TENSOR_CORES`] value (case-insensitive).
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Self::Off,
            "none" | "0" | "false" | "no" => Self::None,
            _ => Self::On,
        }
    }

    fn backend(self) -> GpuBackend {
        if self == Self::None { GpuBackend::Dx12 } else { GpuBackend::Vulkan }
    }

    fn capabilities(self) -> Capabilities {
        let reason = match self {
            Self::On => None,
            Self::Off => Some(folo_gpu::context::TENSOR_CORES_NOT_REQUESTED.to_string()),
            Self::None => Some(format!("off: {MOCK_GPU} (Dx12) has no cooperative matrices in wgpu")),
        };
        let amp = match &reason {
            None => AmpSupport { available: true, reason: None },
            Some(s) => AmpSupport {
                available: false,
                reason: Some(
                    folo_vision::train::amp_not_supported(&format!("gpu:0 has tensor cores {s}")).to_string(),
                ),
            },
        };
        Capabilities {
            device: "gpu:0".into(),
            shader_f16: true,
            tensor_cores: TensorCoreSupport {
                available: self != Self::None,
                enabled: reason.is_none(),
                reason,
            },
            amp,
        }
    }
}

fn mock_weights(id: &str) -> String {
    if folo_api::weights::find(id).is_some() { id.to_string() } else { format!("~/.folo/models/{id}.folo") }
}

pub(super) fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn steps_per_epoch(train: u64, batch: u32) -> u64 {
    train.div_ceil(batch.max(1) as u64).max(1)
}

pub(super) fn run_device(offer: Option<&CloudOffer>, dev: &str) -> String {
    match (offer, dev) {
        (Some(o), _) => format!("NVIDIA GeForce {} (vulkan)", o.gpu),
        (None, "cpu") => "CPU".into(),
        _ => DEVICE.into(),
    }
}

pub(super) fn model_bytes(params: u64, f16: bool) -> u64 {
    params * if f16 { 2 } else { 4 } + 18_432
}

fn quality_of(model: &Model) -> f32 {
    model.metrics.map_or(0.5, |m| m.map50)
}

impl Default for MockStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MockStore {
    /// The tensor-core state `/api/system`'s `capabilities` reports (default: [`MockTensorCores::from_env`]).
    pub fn with_tensor_cores(mut self, tensor_cores: MockTensorCores) -> Self {
        self.tensor_cores = tensor_cores;
        self
    }

    fn providers(&self) -> Result<Vec<CloudProvider>> {
        if self.cloud == MockCloud::Off {
            return Err(cloud::off());
        }
        Ok(folo_cloud::providers().iter().map(|p| p.info()).collect())
    }

    fn connection(&self, id: &str) -> Result<CloudConnection> {
        self.providers()?;
        self.connections
            .read()
            .unwrap()
            .iter()
            .find(|c| c.id == id)
            .cloned()
            .ok_or_else(|| crate::cloud::connection_not_found(id))
    }

    fn offers_of(c: &CloudConnection) -> Vec<CloudOffer> {
        if c.provider == "remote" {
            return vec![CloudOffer {
                id: "gpu".into(),
                gpu: "NVIDIA GeForce RTX 3090".into(),
                gpu_count: 1,
                vram_bytes: 24 << 30,
                price_per_hour: None,
                region: None,
                detail: None,
                availability: CloudAvailability::High,
            }];
        }
        cloud::offers()
    }

    fn cloud_offer(&self, config: &TrainConfig, compute: &Compute) -> Result<CloudOffer> {
        crate::cloud::check_device(config)?;
        crate::cloud::check_limits(compute)?;
        crate::cloud::find_offer(Self::offers_of(&self.connection(&compute.connection_id)?), compute)
    }

    fn instances(&self) -> Vec<CloudInstance> {
        let mut all: Vec<CloudInstance> =
            self.runs.read().unwrap().iter().filter_map(|(r, _)| r.instance()).collect();
        all.sort_by(|a, b| {
            (b.status.is_alive(), &b.created, &b.id).cmp(&(a.status.is_alive(), &a.created, &a.id))
        });
        all
    }

    fn dataset(&self, id: &str) -> Result<Arc<DatasetEntry>> {
        self.datasets
            .read()
            .unwrap()
            .iter()
            .find(|d| d.meta().id == id)
            .cloned()
            .ok_or_else(|| Error::not_found("dataset", id))
    }

    fn run(&self, id: &str) -> Result<(Arc<SimRun>, Arc<DatasetEntry>)> {
        self.runs
            .read()
            .unwrap()
            .iter()
            .find(|r| r.0.id == id)
            .cloned()
            .ok_or_else(|| Error::not_found("run", id))
    }

    fn all_models_with_arch(&self) -> Vec<(Model, String)> {
        let mut out: Vec<(Model, String)> = self
            .models
            .read()
            .unwrap()
            .iter()
            .map(|m| (m.model.clone(), m.model.arch.as_str().to_string()))
            .collect();
        for (run, ds) in self.runs.read().unwrap().iter().filter(|r| r.0.user) {
            let snap = run.snap();
            if let Some(id) = run.current_model(&snap) {
                out.push(run.build_model(
                    id,
                    format!("{}-best", run.config.name),
                    ds.meta().classes.clone(),
                    &snap,
                ));
            }
        }
        out.sort_by(|(a, _), (b, _)| b.created.cmp(&a.created).then(a.id.cmp(&b.id)));
        out
    }

    fn validate(&self, c: &TrainConfig) -> Result<()> {
        let bad = |f: &str, why: &str| {
            Err(Error::new(StatusCode::BAD_REQUEST, "invalid_config", format!("{f}: {why}")))
        };
        if !(1..=10_000).contains(&c.epochs) {
            return bad("epochs", "must be in 1..=10000");
        }
        if !(1..=1024).contains(&c.batch) {
            return bad("batch", "must be in 1..=1024");
        }
        if !(32..=4096).contains(&c.imgsz) || !c.imgsz.is_multiple_of(32) {
            return bad("imgsz", "must be a multiple of 32 in 32..=4096");
        }
        if !(c.lr0.is_finite() && c.lr0 > 0.0 && c.lr0 < 10.0) {
            return bad("lr0", "must be in (0, 10)");
        }
        if c.optimizer == Optimizer::Unknown {
            return bad("optimizer", "unknown value (this build knows auto, sgd, adamw and musgd)");
        }
        let gpu_ord = c.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok());
        if !(c.device == "auto" || c.device == "cpu" || gpu_ord.is_some()) {
            return bad("device", "must be auto, cpu or gpu:<n>");
        }
        if c.compute.is_none()
            && let Some(n) = gpu_ord
            && n != 0
        {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "device_not_found",
                format!("gpu:{n} does not exist (this mock server has only gpu:0)"),
            )
            .hint("use auto, cpu or gpu:0"));
        }
        folo_vision::TrainConfig::from_api(c)
            .and_then(|v| {
                v.augment.validate().map_err(|e| folo_vision::Error::Config(format!("augment: {e}")))
            })
            .map_err(crate::engine::engine_error)?;
        if let Some(w) = &c.weights {
            self.get_model(w)?;
        }
        Ok(())
    }

    fn check_amp(&self, c: &TrainConfig) -> Result<()> {
        if c.compute.is_some() || !c.amp || (c.device != "cpu" && self.tensor_cores == MockTensorCores::On) {
            return Ok(());
        }
        let why = if c.device == "cpu" {
            "the run is on the CPU".to_string()
        } else {
            format!(
                "gpu:0 has tensor cores {}",
                self.tensor_cores.capabilities().tensor_cores.reason.unwrap_or_default()
            )
        };
        Err(crate::engine::engine_error(folo_vision::train::amp_not_supported(&why)))
    }

    /// `(subscribers, ticker running)` of a run's event hub. For tests that check streams do not leak.
    #[doc(hidden)]
    pub fn hub_state(&self, id: &str) -> (usize, bool) {
        let (run, _) = self.run(id).unwrap();
        (run.subscribers(), run.ticking())
    }

    /// Lets `d` pass at once for every live run (test support).
    #[doc(hidden)]
    pub fn pass_time(&self, d: std::time::Duration) {
        for (run, _) in self.runs.read().unwrap().iter() {
            run.pass_time(d);
        }
    }
}
