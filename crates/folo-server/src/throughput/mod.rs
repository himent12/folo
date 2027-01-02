//! Measured throughput and run-time estimates (docs/API.md, *Throughput and estimates*).
//!
//! Files: `recording` ([`Throughput`]), `api_table`, [`reference`](mod@reference), `run_estimate`, and `tests`.

mod api_table;
mod recording;
pub mod reference;
mod run_estimate;

use std::time::Duration;

use folo_api::{Arch, InferPrecision, PhaseKind, Rate};
use serde::{Deserialize, Serialize};

pub use api_table::{REFERENCE_SIZES, infer_row, table, train_row};
pub use recording::Throughput;
pub use run_estimate::{EstimateInput, estimate, latency_growth, scale_rate, slowdown};

/// File name under the data dir.
pub const FILE: &str = "throughput.json";
/// Recent samples kept per series (older ones only count in `samples`).
pub const WINDOW: usize = 32;
/// Prediction samples are flushed at most this often.
const WRITE_EVERY: Duration = Duration::from_secs(10);
/// Batch size the reference rows are listed at.
pub const REFERENCE_BATCH: u32 = 16;

/// Recent values of one measurement.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Series {
    pub values: Vec<f64>,
    pub count: u64,
}

impl Series {
    crate::util::delegate_methods! {
        /// True when no values have been recorded.
        pub fn is_empty(&self) -> bool => self.values.is_empty();
    }

    /// Adds a finite positive value, retaining at most [`WINDOW`] recent samples.
    pub fn push(&mut self, v: f64) {
        if v.is_finite() && v > 0.0 {
            self.values.push(v);
            if self.values.len() > WINDOW {
                self.values.remove(0);
            }
            self.count += 1;
        }
    }

    fn sorted(&self) -> Vec<f64> {
        let mut v = self.values.clone();
        v.sort_by(f64::total_cmp);
        v
    }

    /// Median of the recent values.
    pub fn median(&self) -> Option<f64> {
        let v = self.sorted();
        let n = v.len();
        (n > 0).then(|| if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
    }

    /// 10th and 90th percentiles (nearest rank), or min/max with fewer than 10 samples.
    pub fn spread(&self) -> Option<(f64, f64)> {
        let v = self.sorted();
        let n = v.len();
        (n > 0).then(|| {
            if n < 10 {
                (v[0], v[n - 1])
            } else {
                let rank = |p: f64| v[((p * n as f64).ceil() as usize).clamp(1, n) - 1];
                (rank(0.1), rank(0.9))
            }
        })
    }

    /// The API [`Rate`] summary.
    pub fn rate(&self) -> Option<Rate> {
        let (low, high) = self.spread()?;
        Some(Rate { imgs_per_s: r1(self.median()?), low: r1(low), high: r1(high), samples: self.count })
    }
}

crate::util::delegate_methods! {
    fn r1(x: f64) -> f64 => (x * 10.0).round() / 10.0;
    fn r2(x: f64) -> f64 => (x * 100.0).round() / 100.0;
    fn version() -> u32 => 1;
}

/// A device as the table keys it (`gpu:<n>` or `cpu` plus adapter/CPU name).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceId {
    pub device: String,
    pub device_name: String,
}

impl DeviceId {
    crate::util::delegate_methods! {
        /// True when this device is a GPU.
        pub fn is_gpu(&self) -> bool => self.device.starts_with("gpu");
    }
}

/// Key of a training row.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrainKey {
    #[serde(flatten)]
    pub device: DeviceId,
    pub arch: Arch,
    pub imgsz: u32,
    pub batch: u32,
    pub amp: bool,
}

/// Key of an inference row.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InferKey {
    #[serde(flatten)]
    pub device: DeviceId,
    pub arch: Arch,
    pub imgsz: u32,
    pub precision: InferPrecision,
    pub tensor_cores: bool,
}

/// A measured training row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainRecord {
    #[serde(flatten)]
    pub key: TrainKey,
    #[serde(default)]
    pub mosaic: Series,
    #[serde(default)]
    pub close_mosaic: Series,
    #[serde(default)]
    pub val: Series,
    #[serde(default)]
    pub startup: Series,
    pub peak_vram_bytes: Option<u64>,
    #[serde(default)]
    pub probes: u64,
    pub updated: String,
}

/// A measured inference row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferRecord {
    #[serde(flatten)]
    pub key: InferKey,
    #[serde(default)]
    pub total: Series,
    #[serde(default)]
    pub inference: Series,
    pub updated: String,
}

/// Persisted `throughput.json` contents.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TableFile {
    #[serde(default = "version")]
    pub version: u32,
    #[serde(default)]
    pub training: Vec<TrainRecord>,
    #[serde(default)]
    pub inference: Vec<InferRecord>,
}

/// One measured epoch (or probe) of training.
#[derive(Clone, Debug)]
pub struct TrainSample {
    pub key: TrainKey,
    pub phase: PhaseKind,
    pub train_imgs_per_s: Option<f64>,
    pub val_imgs_per_s: Option<f64>,
    pub startup_s: Option<f64>,
    pub peak_vram_bytes: Option<u64>,
    pub probe: bool,
}

/// One measured prediction.
#[derive(Clone, Debug)]
pub struct InferSample {
    pub key: InferKey,
    pub total_ms: f64,
    pub inference_ms: f64,
}

/// Builds a [`folo_api::RunEstimate`] with its CLI command and cloud/swarm cost adjustments.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_run_estimate(
    tp: &Throughput,
    device: DeviceId,
    config: &folo_api::TrainConfig,
    options: &crate::store::RunOptions,
    close_mosaic_epochs: u32,
    train_images: u64,
    val_images: u64,
    cli: folo_api::CliCommand,
    cloud: Option<(&folo_api::CloudOffer, f32)>,
) -> folo_api::RunEstimate {
    let mut estimate = tp.estimate(&EstimateInput {
        device,
        arch: config.arch,
        imgsz: config.imgsz,
        amp: config.amp,
        batch: config.batch,
        epochs: config.epochs,
        mosaic: config.augment.mosaic > 0.0,
        close_mosaic_epochs,
        train_images,
        val_images: if val_images == 0 { train_images } else { val_images },
    });
    estimate.cli =
        crate::cli::with_swarm_options(cli, config, options.arch.as_deref(), options.max_preempt_retries)
            .ok()
            .map(|c| c.cli);
    if let Some(c) = config.compute.as_ref().filter(|c| c.swarm_size > 1) {
        return crate::cloud::swarm_estimate(estimate, c.swarm_size, config.device == "hybrid");
    }
    match cloud {
        Some((offer, max_hours)) => crate::cloud::cloud_estimate(estimate, offer, max_hours),
        None => estimate,
    }
}

#[cfg(test)]
mod tests;
