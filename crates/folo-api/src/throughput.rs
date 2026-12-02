//! Measured speed and time estimates (docs/API.md, *Throughput and estimates*): `GET /api/system/throughput`,
//! `POST /api/system/benchmark` and `POST /api/runs/estimate`.

use serde::{Deserialize, Serialize};

use crate::Arch;

/// [`SystemResponse::features`](crate::SystemResponse::features): `GET /api/system/throughput` exists.
pub const FEATURE_THROUGHPUT: &str = "throughput";
/// [`SystemResponse::features`](crate::SystemResponse::features): `POST /api/runs/estimate` exists.
pub const FEATURE_RUN_ESTIMATE: &str = "run_estimate";
/// [`SystemResponse::features`](crate::SystemResponse::features): `POST /api/system/benchmark` exists.
pub const FEATURE_BENCHMARK: &str = "benchmark";

api_enums! {
    /// Where a number comes from.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    ThroughputSource {
        Measured => "Measured on this server: training runs, `/api/predict` calls, `POST /api/system/benchmark` probes.",
        #[default] Reference => "docs/BENCHMARKS.md's reference numbers (another machine, or this one at another time), possibly scaled to the size asked for; `note` says which.",
    }
    /// How far to trust an estimate.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    Confidence {
        High => "Measured with these settings at least 3 times.",
        Medium => "Measured, but fewer than 3 times or with other settings (scaled by the reference shape).",
        #[default] Low => "Reference numbers only, or a measurement far from these settings.",
    }
    /// Inference precision of a throughput row (`folo serve --precision`, after the f32 fallback of devices without f16).
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    InferPrecision { #[default] F32 => "f32.", F16 => "f16 weights and activations, f32 accumulation." }
    /// One phase of an estimated run.
    #[serde(rename_all = "snake_case")]
    [Hash]
    PhaseKind {
        Mosaic => "Epochs with mosaic.",
        CloseMosaic => "The last epochs, without mosaic (`augment.close_mosaic`; every epoch when `mosaic` is 0).",
    }
}

api_structs! {
    /// A rate with its spread: the median of the recent samples and their 10th / 90th percentiles (min / max with fewer than 10). Reference rates carry the range the reference is expected to hold in.
    [Copy, Default]
    Rate {
        pub imgs_per_s: f64 => "Images per second.",
        pub low: f64 => "Low end of the range, images per second.",
        pub high: f64 => "High end of the range, images per second.",
        pub samples: u64 => "Samples behind it (epochs, probes); 0 for a reference.",
    }
    /// Training speed for one (device, arch, imgsz, batch, amp).
    TrainThroughput {
        pub device: String => "The device of this server the row is for: `gpu:<n>` or `cpu`.",
        pub measured_on: String => "The adapter or CPU the numbers were measured on (for a reference: the machine of docs/BENCHMARKS.md).",
        pub arch: Arch => "Architecture.", pub imgsz: u32 => "Training image size.",
        pub batch: u32 => "Training batch.", pub amp: bool => "Mixed precision.",
        pub imgs_per_s: f64 => "The headline training rate: the mosaic epochs' median when measured, else the close-mosaic epochs'.",
        pub mosaic: Option<Rate> => "Steady-state training rate in epochs with mosaic (the first epoch of a session and validation excluded).",
        pub close_mosaic: Option<Rate> => "The same in epochs without mosaic (the close-mosaic phase, or runs with `mosaic: 0`).",
        pub val: Option<Rate> => "Validation pass rate (validation images per second of an epoch's validation).",
        pub startup_s: Option<f64> => "Extra seconds of a session's first epoch over a steady one (pipeline compilation, allocations).",
        pub peak_vram_bytes: Option<u64> => "Peak GPU memory in bytes (GPU rows only; the buffer pool's peak, like torch's `max_memory_allocated`).",
        pub source: ThroughputSource => "Measured or reference.",
        pub samples: u64 => "Samples behind the row (epochs and probes); 0 for a reference.",
        #[serde(default)] pub probes: u64 => "Of those, `POST /api/system/benchmark` probes.",
        pub updated: Option<String> => "RFC 3339 time of the last sample; `null` for a reference.",
        pub note: Option<String> => "Where a reference comes from (and how it was scaled); `null` for measured rows.",
    }
    /// Inference speed (`POST /api/predict`, batch 1) for one (device, arch, imgsz, precision, tensor cores).
    InferThroughput {
        pub device: String => "The device of this server the row is for: `gpu:<n>` or `cpu`.",
        pub measured_on: String => "The adapter or CPU the numbers were measured on.",
        pub arch: Arch => "Architecture.", pub imgsz: u32 => "The model's image size.",
        pub batch: u32 => "Always 1 (`/api/predict` predicts one image).",
        pub precision: InferPrecision => "Precision it ran in.",
        pub tensor_cores: bool => "The tensor-core kernels were on.",
        pub latency_ms: f64 => "Median end-to-end latency (`timing.total_ms`: image decode, letterbox, forward, decode, NMS).",
        pub latency_ms_low: f64 => "Low end of the range (10th percentile, or min).",
        pub latency_ms_high: f64 => "High end of the range (90th percentile, or max).",
        pub inference_ms: Option<f64> => "Median forward pass alone (`timing.inference_ms`), when known.",
        pub imgs_per_s: f64 => "`1000 / latency_ms`.",
        pub source: ThroughputSource => "Measured or reference.",
        pub samples: u64 => "Predictions behind the row; 0 for a reference.",
        pub updated: Option<String> => "RFC 3339 time of the last sample; `null` for a reference.",
        pub note: Option<String> => "Where a reference comes from; `null` for measured rows.",
    }
    /// `GET /api/system/throughput`.
    [Default]
    ThroughputTable {
        pub device: String => "What `device: auto` resolves to (`gpu:0` or `cpu`).",
        pub device_name: String => "Its adapter or CPU name.",
        pub training: Vec<TrainThroughput> => "Measured rows first (newest first), then the reference rows no measured row covers.",
        pub inference: Vec<InferThroughput> => "Measured rows first (newest first), then the reference rows no measured row covers.",
    }
    /// [`RunEstimate::phases`].
    EstimatePhase {
        pub phase: PhaseKind => "Which phase.", pub epochs: u32 => "Epochs in it.",
        pub train_imgs_per_s: f64 => "Training rate used.",
        pub train_s: f64 => "Seconds of training per epoch.",
        pub val_s: f64 => "Seconds of validation per epoch.", pub epoch_s: f64 => "`train_s + val_s`.",
    }
    /// What an estimate is based on.
    EstimateBasis {
        pub source: ThroughputSource => "Measured or reference.",
        pub arch: Arch => "The row used: its architecture.", pub imgsz: u32 => "Its image size.",
        pub batch: u32 => "Its batch.", pub amp: bool => "Its precision.",
        pub measured_on: String => "Where it was measured.", pub samples: u64 => "Samples behind it.",
        pub updated: Option<String> => "Its last sample, `null` for a reference.",
        pub exact: bool => "The row has exactly the run's arch, imgsz, batch and amp (else it was carried over, see `note`).",
        pub note: String => "How the numbers were derived, in a sentence.",
    }
    /// `POST /api/runs/estimate`: how long a run would take.
    RunEstimate {
        pub device: String => "The device the run would train on (`gpu:<n>` or `cpu`).",
        pub device_name: String => "Its name.",
        pub train_images: u64 => "Training images (one epoch).",
        pub val_images: u64 => "Images of each validation pass (the val split, or the training split when there is none).",
        pub batches_per_epoch: u64 => "Batches per epoch, `ceil(train_images / batch)`.",
        pub epochs: u32 => "Epochs.",
        pub phases: Vec<EstimatePhase> => "Mosaic epochs, then close-mosaic epochs (phases with no epochs are left out).",
        pub val_imgs_per_s: f64 => "Validation rate used.",
        pub startup_s: f64 => "Extra seconds of the first epoch (pipeline compilation, allocations).",
        pub est_epoch_s: f64 => "Mean seconds per epoch, validation included (`(est_total_s - startup_s) / epochs`).",
        pub est_total_s: f64 => "Estimated wall time of the run, seconds.",
        pub est_total_s_low: f64 => "Low end of the range.", pub est_total_s_high: f64 => "High end of the range.",
        pub source: ThroughputSource => "Source of the training rate (the bulk of the time).",
        pub confidence: Confidence => "How far to trust `est_total_s`.",
        pub basis: EstimateBasis => "The throughput row behind the training rate.",
        pub val_source: ThroughputSource => "Source of the validation rate.",
        pub est_peak_vram_bytes: Option<u64> => "Peak GPU memory of training in bytes (`null` on the CPU).",
        pub vram_source: Option<ThroughputSource> => "Source of `est_peak_vram_bytes` (`null` with it).",
        #[serde(default)] pub close_mosaic: u32 =>
            "Close-mosaic epochs the run would train with (`augment.close_mosaic` capped at half the run; the `close_mosaic` phase's epochs). Additive: 0 from older servers.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub cli: Option<String> =>
            "The `folo train` command that trains this config on the server's machine (dataset and weights as paths there, published weights by name; docs/API.md, CLI command). Left out by older servers.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub cost: Option<crate::CostEstimate> =>
            "What the run would cost on its `compute` offer; absent for a run on this machine and for an offer without a price.",
    }
    /// `POST /api/system/benchmark` body. Every field has a default.
    #[serde(default)]
    BenchmarkRequest {
        pub arch: Arch => "Architecture to probe.",
        pub imgsz: u32 => "Image size (a multiple of 32 in 64..=1280).",
        pub batch: u32 => "Training batch.",
        pub amp: bool => "Probe mixed-precision training (needs tensor cores, like a run).",
        pub budget_s: f64 => "Seconds of measuring, 1..=10 (setup comes on top: building the model, compiling GPU pipelines).",
    }
    /// `POST /api/system/benchmark` response: what the probe measured and the rows it updated.
    BenchmarkReport {
        pub device: String => "The device probed (the server's inference device).",
        pub device_name: String => "Its name.",
        pub train_imgs_per_s: f64 => "Training images per second over the measured batches (warm-up excluded, no validation).",
        pub train_batches: u64 => "Training batches measured.",
        pub latency_ms: f64 => "Median `/api/predict`-path latency over the measured calls.",
        pub predictions: u64 => "Predictions measured.",
        pub elapsed_s: f64 => "Wall time of the probe, setup included.",
        pub training: TrainThroughput => "The training row after the probe.",
        pub inference: InferThroughput => "The inference row after the probe.",
    }
}

impl Default for BenchmarkRequest {
    fn default() -> Self {
        BenchmarkRequest { arch: Arch::N, imgsz: 320, batch: 16, amp: false, budget_s: 4.0 }
    }
}
