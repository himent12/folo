//! Reference throughput figures from docs/BENCHMARKS.md on the reference hardware (RTX 4080 SUPER / i7-14700KF).

use folo_api::{Arch, InferPrecision, InferThroughput, Rate, ThroughputSource, TrainThroughput};

use super::run_estimate::{compute, latency_growth, scale_rate, slowdown};
use super::{DeviceId, REFERENCE_BATCH, r1, r2};

/// Reference GPU name.
pub const GPU_NAME: &str = "NVIDIA GeForce RTX 4080 SUPER";
/// Reference CPU name.
pub const CPU_NAME: &str = "Intel(R) Core(TM) i7-14700KF";

const GPU_TRAIN: &[(Arch, u32, bool, f64, f64, &str)] = &[
    (Arch::N, 640, false, 208.0, 215.0, "FOLO trainer, COCO train2017 (50 epochs, batch 16)"),
    (Arch::N, 320, false, 440.0, 470.0, "FOLO trainer, shapes (30 epochs, batch 16)"),
    (Arch::S, 640, false, 105.0, 110.0, "FOLO trainer, 1080p JPEGs (300 epochs, batch 16)"),
    (Arch::N, 320, true, 406.0, 430.0, "FOLO trainer with amp, shapes (30 epochs, batch 16)"),
    (Arch::N, 640, true, 258.0, 267.0, "the f32 trainer rate times the amp / f32 training-step ratio (1.24)"),
    (Arch::S, 640, true, 169.0, 177.0, "the f32 trainer rate times the amp / f32 training-step ratio (1.61)"),
];
const CPU_TRAIN: &[(Arch, u32, bool, f64, f64, &str)] = &[(
    Arch::N,
    320,
    false,
    14.0,
    20.0,
    "FOLO trainer on the CPU under load from other jobs, shapes (30 epochs, batch 16)",
)];
const GPU_VAL: (u32, f64) = (640, 275.0);
const CPU_VAL: (u32, f64) = (320, 60.0);
const GPU_INFER: &[(Arch, f64, f64)] = &[(Arch::N, 5.18, 2.99), (Arch::S, 7.87, 5.51)];
const CPU_INFER: &[(Arch, f64, f64)] = &[(Arch::N, 26.9, 21.4)];

/// A reference training rate.
#[derive(Clone, Debug)]
pub struct RefTrain {
    pub mosaic: f64,
    pub close_mosaic: f64,
    pub val: f64,
    pub startup_s: f64,
    pub note: String,
}

crate::util::delegate_methods! {
    fn ref_device(gpu: bool) -> &'static str => if gpu { GPU_NAME } else { CPU_NAME };
    /// Learnable parameters at 80 classes (docs/MODEL.md §4).
    pub fn params(arch: Arch) -> u64 => arch_specs(arch).0;
    /// True when `d` matches the reference hardware.
    pub fn same_hardware(d: &DeviceId) -> bool => d.device_name.contains(if d.is_gpu() { "RTX 4080 SUPER" } else { "i7-14700KF" });
    /// Time multipliers `(low, high)` for a reference estimate.
    pub fn band(d: &DeviceId) -> (f64, f64) => if same_hardware(d) { (0.7, 1.6) } else { (0.4, 3.0) };
}

fn rate(v: f64, d: &DeviceId) -> Rate {
    let (lo, hi) = band(d);
    Rate { imgs_per_s: r1(v), low: r1(v / hi), high: r1(v / lo), samples: 0 }
}

fn arch_specs(arch: Arch) -> (u64, f64, f64) {
    match arch {
        Arch::N => (2_624_064, 214.6, 0.577),
        Arch::S => (9_458_736, 399.8, 0.558),
        Arch::M => (20_114_672, 757.0, 0.56),
        Arch::L => (25_372_144, 989.0, 0.56),
        Arch::X => (56_966_160, 1683.0, 0.56),
    }
}

/// Reference peak training GPU memory in bytes.
pub fn memory(arch: Arch, imgsz: u32, batch: u32, amp: bool) -> u64 {
    let (p, act, amp_factor) = arch_specs(arch);
    p * 16
        + (batch as f64
            * act
            * (1u64 << 20) as f64
            * (imgsz as f64 / 640.0).powi(2)
            * if amp { amp_factor } else { 1.0 }) as u64
}

/// Reference training rate of `(arch, imgsz, amp)` scaled from the nearest compute anchor.
pub fn train(gpu: bool, arch: Arch, imgsz: u32, amp: bool) -> RefTrain {
    let (anchors, (val_imgsz, val), startup_s) =
        if gpu { (GPU_TRAIN, GPU_VAL, 6.0) } else { (CPU_TRAIN, CPU_VAL, 1.0) };
    let amp = amp && gpu;
    let c = compute(arch, imgsz);
    let &(a_arch, a_imgsz, _, mosaic, close, a_note) = anchors
        .iter()
        .filter(|a| a.2 == amp)
        .min_by(|x, y| (compute(x.0, x.1) / c).ln().abs().total_cmp(&(compute(y.0, y.1) / c).ln().abs()))
        .expect("an anchor per device and precision");
    let (from, to, device) = ((a_arch, a_imgsz), (arch, imgsz), ref_device(gpu));
    let note = if from == to {
        format!("docs/BENCHMARKS.md: {a_note} on an {device}")
    } else {
        format!(
            "docs/BENCHMARKS.md: {} {a_imgsz} px ({a_note}) on an {device}, scaled to {} {imgsz} px by compute",
            a_arch.as_str(),
            arch.as_str()
        )
    };
    RefTrain {
        mosaic: scale_rate(mosaic, from, to),
        close_mosaic: scale_rate(close, from, to),
        val: scale_rate(val, (Arch::N, val_imgsz), to),
        startup_s,
        note,
    }
}

/// Reference batch-1 latency: `(end-to-end ms, forward ms, note)`.
pub fn infer(gpu: bool, arch: Arch, imgsz: u32, precision: InferPrecision) -> (f64, f64, String) {
    let anchors = if gpu { GPU_INFER } else { CPU_INFER };
    let c = compute(arch, imgsz);
    let &(a_arch, lat, fwd) = anchors
        .iter()
        .min_by(|x, y| (compute(x.0, 640) / c).ln().abs().total_cmp(&(compute(y.0, 640) / c).ln().abs()))
        .expect("an anchor per device");
    let q = c / compute(a_arch, 640);
    let k = if gpu { latency_growth(q) } else { slowdown(q) };
    let what =
        if gpu { "GPU end to end, batch 1, f32" } else { "CPU end to end, batch 1, 28 threads, under load" };
    let mut note =
        format!("docs/BENCHMARKS.md: {} 640 px, {what}, on an {}", a_arch.as_str(), ref_device(gpu));
    if (a_arch, 640) != (arch, imgsz) {
        note.push_str(&format!(", scaled to {} {imgsz} px by compute", arch.as_str()));
    }
    if precision == InferPrecision::F16 {
        note.push_str("; f16 ties f32 at batch 1");
    }
    note.push_str("; excludes decoding the image file");
    (lat * k, fwd * k, note)
}

/// Reference training API row at [`REFERENCE_BATCH`].
pub fn train_row(d: &DeviceId, arch: Arch, imgsz: u32, amp: bool) -> TrainThroughput {
    let gpu = d.is_gpu();
    let t = train(gpu, arch, imgsz, amp);
    TrainThroughput {
        device: d.device.clone(),
        measured_on: ref_device(gpu).to_string(),
        arch,
        imgsz,
        batch: REFERENCE_BATCH,
        amp,
        imgs_per_s: r1(t.mosaic),
        mosaic: Some(rate(t.mosaic, d)),
        close_mosaic: Some(rate(t.close_mosaic, d)),
        val: Some(rate(t.val, d)),
        startup_s: Some(t.startup_s),
        peak_vram_bytes: gpu.then(|| memory(arch, imgsz, REFERENCE_BATCH, amp)),
        source: ThroughputSource::Reference,
        samples: 0,
        probes: 0,
        updated: None,
        note: Some(t.note),
    }
}

/// Reference inference API row.
pub fn infer_row(d: &DeviceId, arch: Arch, imgsz: u32, precision: InferPrecision) -> InferThroughput {
    let gpu = d.is_gpu();
    let (latency, forward, note) = infer(gpu, arch, imgsz, precision);
    let (lo, hi) = band(d);
    InferThroughput {
        device: d.device.clone(),
        measured_on: ref_device(gpu).to_string(),
        arch,
        imgsz,
        batch: 1,
        precision,
        tensor_cores: false,
        latency_ms: r2(latency),
        latency_ms_low: r2(latency * lo),
        latency_ms_high: r2(latency * hi),
        inference_ms: Some(r2(forward)),
        imgs_per_s: r1(1000.0 / latency),
        source: ThroughputSource::Reference,
        samples: 0,
        updated: None,
        note: Some(note),
    }
}
