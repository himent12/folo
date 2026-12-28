//! Strict CPU loads from an already open dense file into reusable destination tensors.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::time::Instant;

use folo_core::{DType, Device, Tensor};
use folo_nn::io::{FloatDType, LoadOptions, ModelFile, Namespace, Purpose};
use folo_nn::{Module, TensorKind};

struct Target(Vec<(String, Tensor)>);

impl Module for Target {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, tensor) in &self.0 {
            visit(name, tensor, TensorKind::Parameter);
        }
    }
}

fn measure(file: &ModelFile, dtype: DType) {
    let target = Target(
        file.names(Namespace::Model)
            .into_iter()
            .map(|name| {
                let info = file.info(name).unwrap();
                let src = info.dtype.to_core().unwrap();
                let dst = if src.is_float() { dtype } else { src };
                (name.to_owned(), Tensor::zeros_with(info.shape.as_slice(), dst, Device::Cpu).unwrap())
            })
            .collect(),
    );
    let opts = LoadOptions::strict(Purpose::Inference);
    let mut samples = Vec::new();
    for i in 0..34 {
        let start = Instant::now();
        let report = black_box(file.load(&target, &opts).unwrap());
        let ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(report.loaded.len(), target.0.len());
        if i >= 3 {
            samples.push(ms);
        }
    }
    samples.sort_by(f64::total_cmp);
    let mut hash = DefaultHasher::new();
    for (_, tensor) in &target.0 {
        tensor.to_cpu_storage().unwrap().as_bytes().hash(&mut hash);
    }
    println!(
        "  {dtype}: median {:.3} ms, p90 {:.3} ms, bits {:016x}",
        samples[samples.len() / 2],
        samples[samples.len() * 9 / 10],
        hash.finish()
    );
}

fn main() {
    let mut paths = std::env::args_os().skip(1).filter(|p| p != "--bench").peekable();
    if paths.peek().is_none() {
        println!("Pass dense .folo paths to measure strict CPU loading");
    }
    for path in paths {
        let file = ModelFile::open(&path).unwrap();
        assert!(!file.is_packed(), "use packed_load for LUT1 files");
        println!("{}", std::path::Path::new(&path).display());
        measure(&file, DType::F32);
        if file.metadata().dtype == FloatDType::F16 {
            measure(&file, DType::F16);
        }
    }
}
