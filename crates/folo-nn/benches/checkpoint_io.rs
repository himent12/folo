//! `.folo` checkpoint save, load and resume at a folo2-l-like size (28.2M parameters, 452 MB with EMA and AdamW state):
//! `cargo bench -p folo-nn --bench checkpoint_io`.
//!
//! Only public API, so the same file builds on an older commit: build it on both, then alternate the two
//! binaries (docs/NN.md, "Benchmarks"). Name filters follow `--`, e.g. `-- resume` or `-- "gpu load" "gpu resume"`.
//! The `gpu` cases run when an adapter is found; `FOLO_BENCH_RUNS` sets the measured runs. `write memory` is a save
//! into a writer of the caller, without the disk. `write file` (the same into a file, without fsync) and `durable` (a
//! whole `save_checkpoint`) mostly measure the disk, so they run only when named.
//! `FOLO_BENCH_FILE` names a checkpoint to write once and then share between runs; else it goes to `FOLO_TEST_TMP`.

use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{Device, Grads, Tensor};
use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FloatDType, FoloFile, LoadOptions, Metadata, ModelConfig, Purpose,
    RngState, SoupOptions, checkpoint_contents, safetensors, save_checkpoint, soup_to_bytes,
};
use folo_nn::optim::{AdamW, Optimizer, ParamGroup};
use folo_nn::{DecayKind, EmaState, LrSchedule, ModelEma, Module, TensorKind};
use folo_test_support::TestDir;

/// `(out, in, kernel, count)` of the conv and linear weights; each is followed by four BatchNorm tensors.
const CONVS: &[(usize, usize, usize, usize)] = &[
    (512, 512, 3, 4),
    (256, 256, 3, 12),
    (512, 512, 1, 20),
    (256, 256, 1, 38),
    (128, 128, 3, 16),
    (128, 128, 1, 60),
    (64, 64, 3, 12),
    (64, 64, 1, 17),
];

struct Net(Vec<(String, Tensor, TensorKind)>);

impl Module for Net {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t, k)| visit(n, t, *k));
    }
}

impl Net {
    fn new(device: Device, rng: &mut Rng) -> Self {
        let (mut out, mut i) = (Vec::new(), 0);
        for &(o, c, k, count) in CONVS {
            for _ in 0..count {
                let mut add = |suffix: &str, shape: &[usize], kind| {
                    // Cheap, incompressible-looking values: the payload only has to be distinct.
                    let base = rng.uniform(-1.0, 1.0);
                    let v = (0..shape.iter().product()).map(|j: usize| base + j as f32 * 1e-7).collect();
                    let t = Tensor::from_vec(v, shape).unwrap().to_device(device).unwrap();
                    let t = if kind == TensorKind::Parameter { t.requires_grad_() } else { t };
                    out.push((format!("backbone.stage.{i}.{suffix}"), t, kind));
                };
                add("conv.weight", &[o, c, k, k], TensorKind::Parameter);
                add("bn.weight", &[o], TensorKind::Parameter);
                add("bn.bias", &[o], TensorKind::Parameter);
                add("bn.running_mean", &[o], TensorKind::Buffer);
                add("bn.running_var", &[o], TensorKind::Buffer);
                i += 1;
            }
        }
        Net(out)
    }
}

fn runs() -> usize {
    std::env::var("FOLO_BENCH_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(7).max(1)
}

/// Copies what it is given, 1 MiB at a time, as a buffered file write does without the disk.
struct Copied(Vec<u8>);

impl Write for Copied {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = bytes.len().min(self.0.len());
        self.0[..n].copy_from_slice(&bytes[..n]);
        black_box(&mut self.0);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Best and median after one warm-up call.
fn report(name: &str, mut f: impl FnMut()) {
    f();
    let mut v: Vec<f64> = (0..runs())
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(f64::total_cmp);
    println!("{name:<34} best {:9.2} median {:9.2} ms", v[0], v[v.len() / 2]);
}

struct Run {
    net: Net,
    ema: ModelEma<Net>,
    opt: AdamW,
    schedule: LrSchedule,
}

impl Run {
    fn new(device: Device) -> Self {
        let mut rng = Rng::seed(7);
        let net = Net::new(device, &mut rng);
        let ema = ModelEma::new(Net::new(device, &mut rng), &net).unwrap();
        let params: Vec<(String, Tensor)> = net
            .0
            .iter()
            .filter(|t| t.2 == TensorKind::Parameter)
            .map(|t| (t.0.clone(), t.1.clone()))
            .collect();
        let mut grads = Grads::default();
        params.iter().for_each(|(_, p)| {
            grads.insert(p, Tensor::full_with(p.shape(), 1e-3, p.dtype(), device).unwrap())
        });
        let mut opt = AdamW::new(vec![ParamGroup::new("decay", params).lr(1e-3).weight_decay(1e-4)]).unwrap();
        opt.step(&grads).unwrap();
        let mut schedule = LrSchedule::new(DecayKind::Cosine, 10, 100, 0.01, 0.0, 0.0, 0.9).unwrap();
        schedule.advance();
        Run { net, ema, opt, schedule }
    }

    fn with_parts<R>(&self, f: impl FnOnce(&CheckpointParts<'_>) -> R) -> R {
        let (rng, train_config) = (RngState::default(), serde_json::json!({}));
        f(&CheckpointParts {
            model: &self.net,
            ema: Some(&self.ema as &dyn EmaState),
            optimizer: &self.opt,
            schedule: &self.schedule,
            rng: &rng,
            epoch: 1,
            best: BestState::default(),
            train_config: &train_config,
        })
    }
}

fn main() {
    let filters: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect();
    let named = |name: &str| filters.iter().any(|f| name.contains(f.as_str()));
    let on = |name: &str| filters.is_empty() || named(name);
    let dir = TestDir::new("nn-bench-checkpoint-io");
    let meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), vec!["a".into()], 640).unwrap();
    let gpu = std::env::var_os("FOLO_BENCH_NO_GPU").is_none().then(|| folo_gpu::init().ok()).flatten();
    println!("folo-nn checkpoint_io bench, {} rayon threads, gpu {gpu:?}", rayon::current_num_threads());

    for (tag, device) in [("cpu", Some(Device::Cpu)), ("gpu", gpu)] {
        let Some(device) = device else { continue };
        let names = [
            "write memory",
            "write file",
            "open",
            "load strict",
            "resume",
            "durable",
            "soup of 3",
            "export f16",
        ]
        .map(|n| format!("{tag} {n}"));
        if !names.iter().any(|n| on(n)) {
            continue;
        }
        let mut run = Run::new(device);
        let path = std::env::var_os("FOLO_BENCH_FILE").map_or_else(|| dir.join("in.folo"), Into::into);
        let write_file = |run: &Run, path: &Path| {
            let (map, tensors) = run.with_parts(|p| checkpoint_contents(&meta, p)).unwrap();
            let mut w = BufWriter::with_capacity(1 << 20, File::create(path).unwrap());
            safetensors::write(&mut w, Some(&map), &tensors).unwrap();
            w.flush().unwrap();
        };
        if !path.exists() {
            write_file(&run, &path);
        }
        println!("{tag}: {:.1} MB", std::fs::metadata(&path).unwrap().len() as f64 / 1e6);
        if on(&names[0]) {
            let mut out = Copied(vec![0; 1 << 20]);
            report(&names[0], || {
                let (map, tensors) = run.with_parts(|p| checkpoint_contents(&meta, p)).unwrap();
                safetensors::write(&mut out, Some(&map), &tensors).unwrap();
            });
        }
        let out = dir.join(format!("{tag}-out.folo"));
        if named(&names[1]) {
            report(&names[1], || write_file(&run, &out));
        }
        if named(&names[5]) {
            report(&names[5], || run.with_parts(|p| save_checkpoint(&out, &meta, p)).unwrap());
        }
        if on(&names[2]) {
            report(&names[2], || drop(black_box(FoloFile::open(&path).unwrap())));
        }
        let sync = || folo_core::backend::synchronize(device).unwrap();
        if on(&names[3]) {
            report(&names[3], || {
                let file = FoloFile::open(&path).unwrap();
                file.load(&run.net, &LoadOptions::strict(Purpose::Training)).unwrap();
                sync();
            });
        }
        if tag == "cpu" && on(&names[6]) {
            let inputs = vec![(path.clone(), 1.0f32); 3];
            report(&names[6], || drop(black_box(soup_to_bytes(&inputs, &SoupOptions::default()).unwrap())));
        }
        if tag == "cpu" && on(&names[7]) {
            report(&names[7], || {
                let file = FoloFile::open(&path).unwrap();
                file.export_to(&mut std::io::sink(), FloatDType::F16, true).unwrap();
            });
        }
        if on(&names[4]) {
            let Run { net, ema, opt, .. } = &mut run;
            report(&names[4], || {
                let file = FoloFile::open(&path).unwrap();
                file.resume(net, opt, Some(ema)).unwrap();
                sync();
            });
        }
    }
}
