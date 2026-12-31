//! Strict loads of packed detectors into preallocated CPU F32 and F16 parameters.
//! `cargo bench -p folo-nn --bench packed_load -- folo-n.folo folo-s.folo`
//!
//! Without paths it loads generated weights, one set for each bit width and group size. Only public API, so the same
//! file builds on an older commit: build it on both, then alternate the two binaries. `FOLO_BENCH_LOADS` sets the
//! number of measured loads (default 31).

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::io::{
    FileKind, FloatDType, LoadOptions, Metadata, ModelConfig, ModelFile, Purpose, pack_lut1_bytes,
};
use folo_nn::{Module, TensorKind};

struct Target(Vec<(String, Tensor)>);

impl Module for Target {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, tensor) in &self.0 {
            visit(name, tensor, TensorKind::Parameter);
        }
    }
}

impl Target {
    fn like(file: &ModelFile, dtype: DType) -> Self {
        assert!(file.is_packed());
        let zeros = |shape: &[usize]| Tensor::zeros_with(shape, dtype, Device::Cpu).unwrap();
        Self(file.tensor_infos().iter().map(|t| (t.name.clone(), zeros(&t.shape))).collect())
    }

    fn hash(&self) -> u64 {
        let mut hash = DefaultHasher::new();
        for (_, tensor) in &self.0 {
            tensor
                .to_dtype(DType::F32)
                .unwrap()
                .with_f32_slice(|v| v.iter().for_each(|x| x.to_bits().hash(&mut hash)))
                .unwrap();
        }
        hash.finish()
    }

    /// Median and p90 of loads from the files that `open` gives.
    fn time(&self, open: impl Fn() -> Option<ModelFile>, opened: &ModelFile) -> (f64, f64) {
        let loads =
            std::env::var("FOLO_BENCH_LOADS").ok().and_then(|v| v.parse().ok()).unwrap_or(31usize).max(1);
        let opts = LoadOptions::strict(Purpose::Inference);
        let mut samples = Vec::new();
        for i in 0..loads + 3 {
            let start = Instant::now();
            let file = open();
            let report = black_box(file.as_ref().unwrap_or(opened).load(self, &opts).unwrap());
            drop(file);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(report.loaded.len(), self.0.len());
            if i >= 3 {
                samples.push(ms);
            }
        }
        samples.sort_by(f64::total_cmp);
        (samples[samples.len() / 2], samples[samples.len() * 9 / 10])
    }
}

fn report(name: &str, (median, p90): (f64, f64), target: &Target) {
    println!("{name}: median {median:.3} ms, p90 {p90:.3} ms, F32 bits {:016x}", target.hash());
}

fn measure(path: &str) {
    let file = ModelFile::open(path).unwrap();
    let target = Target::like(&file, DType::F32);
    report(
        &format!("{path} open + load"),
        target.time(|| Some(ModelFile::open(path).unwrap()), &file),
        &target,
    );
    report(&format!("{path} load"), target.time(|| None, &file), &target);
    let target = Target::like(&file, DType::F16);
    report(&format!("{path} load F16"), target.time(|| None, &file), &target);
}

/// About two million weights, packed at the width that tensors of this name and shape get.
fn generated(label: &str, name: &str, shape: &[usize], rng: &mut Rng) {
    let count = (2 << 20) / shape.iter().product::<usize>();
    let tensors: Vec<(String, Tensor)> = (0..count)
        .map(|i| {
            let t = Tensor::randn(shape, 0.0, 0.05, rng).to_dtype(DType::F16).unwrap();
            (format!("{name}{i}.weight"), t)
        })
        .collect();
    let mut meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("l", 1).unwrap(), vec!["a".into()], 640).unwrap();
    (meta.fused, meta.dtype) = (true, FloatDType::F16);
    let (bytes, summary) = pack_lut1_bytes(&meta, &tensors).unwrap();
    assert_eq!(summary.packed_tensors, count);
    let file = ModelFile::from_bytes(bytes).unwrap();
    for (dtype, suffix) in [(DType::F32, ""), (DType::F16, ", F16")] {
        let target = Target::like(&file, dtype);
        report(&format!("{label}{suffix}"), target.time(|| None, &file), &target);
    }
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).filter(|p| p != "--bench").collect();
    println!("folo-nn packed_load bench, {} rayon threads", rayon::current_num_threads());
    paths.iter().for_each(|p| measure(p));
    if paths.is_empty() {
        let rng = &mut Rng::seed(0);
        for (label, name, shape) in [
            ("4 bits, groups of 128", "neck.", &[512usize, 512][..]),
            ("4 bits, groups of 108", "neck.", &[256, 192, 3, 3]),
            ("5 bits, groups of 128", "neck.", &[256, 256]),
            ("5 bits, groups of 108", "neck.", &[128, 96, 3, 3]),
            ("6 bits, groups of 128", "head.", &[256, 256]),
            ("6 bits, groups of 108", "head.", &[128, 96, 3, 3]),
            ("8 bits, groups of 128", "neck.", &[64, 256]),
            ("8 bits, groups of 80", "neck.", &[80, 80]),
            ("8 bits, groups of 48", "neck.", &[128, 48]),
        ] {
            generated(label, name, shape, rng);
        }
    }
}
