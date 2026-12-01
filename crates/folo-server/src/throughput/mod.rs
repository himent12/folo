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
    /// Adds a finite positive value, retaining at most [`WINDOW`] recent samples.
    pub fn push(&mut self, v: f64) {
        if !(v.is_finite() && v > 0.0) {
            return;
        }
        self.values.push(v);
        if self.values.len() > WINDOW {
            self.values.remove(0);
        }
        self.count += 1;
    }

    /// True when no values have been recorded.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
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
        if n == 0 {
            return None;
        }
        if n < 10 {
            return Some((v[0], v[n - 1]));
        }
        let rank = |p: f64| v[((p * n as f64).ceil() as usize).clamp(1, n) - 1];
        Some((rank(0.1), rank(0.9)))
    }

    /// The API [`Rate`] summary.
    pub fn rate(&self) -> Option<Rate> {
        let (low, high) = self.spread()?;
        Some(Rate { imgs_per_s: r1(self.median()?), low: r1(low), high: r1(high), samples: self.count })
    }
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// A device as the table keys it (`gpu:<n>` or `cpu` plus adapter/CPU name).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceId {
    pub device: String,
    pub device_name: String,
}

impl DeviceId {
    /// True when this device is a GPU.
    pub fn is_gpu(&self) -> bool {
        self.device.starts_with("gpu")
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
    #[serde(default)]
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

fn version() -> u32 {
    1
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

#[cfg(test)]
mod tests;
