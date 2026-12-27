//! Open and strictly load real packed detectors into preallocated CPU F32 parameters.
//! `cargo bench -p folo-nn --bench packed_load -- folo-n.folo folo-s.folo`

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use folo_core::Tensor;
use folo_nn::io::{LoadOptions, ModelFile, Purpose};
use folo_nn::{Module, TensorKind};

struct Target(Vec<(String, Tensor)>);

impl Module for Target {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, tensor) in &self.0 {
            visit(name, tensor, TensorKind::Parameter);
        }
    }
}

fn measure(path: &Path) {
    let file = ModelFile::open(path).unwrap();
    assert!(file.is_packed());
    let model = Target(
        file.tensor_infos().iter().map(|t| (t.name.clone(), Tensor::zeros(t.shape.as_slice()))).collect(),
    );
    drop(file);
    let opts = LoadOptions::strict(Purpose::Inference);
    let mut samples = Vec::new();
    for i in 0..34 {
        let start = Instant::now();
        let report = black_box(ModelFile::open(path).unwrap().load(&model, &opts).unwrap());
        let ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(report.loaded.len(), model.0.len());
        if i >= 3 {
            samples.push(ms);
        }
    }
    samples.sort_by(f64::total_cmp);
    let mut hash = DefaultHasher::new();
    for (_, tensor) in &model.0 {
        tensor.with_f32_slice(|v| v.iter().for_each(|x| x.to_bits().hash(&mut hash))).unwrap();
    }
    println!(
        "{}: median {:.3} ms, p90 {:.3} ms, F32 bits {:016x}",
        path.display(),
        samples[samples.len() / 2],
        samples[samples.len() * 9 / 10],
        hash.finish()
    );
}

fn main() {
    let mut paths = std::env::args_os().skip(1).filter(|p| p != "--bench").peekable();
    if paths.peek().is_none() {
        println!("Pass paths to packed .folo weights to measure open + strict load");
    }
    for path in paths {
        measure(Path::new(&path));
    }
}
