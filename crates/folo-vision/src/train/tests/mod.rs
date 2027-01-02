//! Unit tests of the trainer's internals on micro runs.

mod calibration;
mod checksum;
mod class_weights;
mod damaged_start;
mod freeze_and_lr;
mod image_cache;
mod image_cache_end;
mod local_swarm;
mod object_size;
mod optim_and_loss;
mod plots;
mod recipe;
mod rect;
mod sources;
mod start_record;
mod swarm;
mod time_limit;
mod transfer;
mod view;

use std::path::Path;

use folo_api::RunEvent;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_nn::Module;

use super::checkpoint::{DOWNLOAD_CHUNK, download_all_chunked};
use super::device::{device_loss_message, device_lost};
use super::epoch::{Clock, eta_s};
use super::*;
use crate::error::Error;

pub(super) fn synthetic_data(images: usize, classes: &[&str], seed: u64, val_fraction: f32) -> TrainData {
    let shapes = SyntheticConfig {
        images,
        classes: classes.iter().map(|s| (*s).into()).collect(),
        imgsz: 64,
        seed,
        val_fraction,
        ..SyntheticConfig::default()
    };
    let split = |s| Arc::new(SyntheticDataset::new(shapes.clone(), s).unwrap());
    TrainData {
        train: split(folo_data::Split::Train),
        val: split(folo_data::Split::Val),
        classes: shapes.classes,
    }
}

pub(super) use crate::test_util::test_gpu as gpu_device_or_skip;

pub(super) fn snap_bytes(m: &dyn Module, prefix: &str) -> Vec<(String, Vec<u8>)> {
    m.named_tensors()
        .into_iter()
        .filter(|nt| nt.name.starts_with(prefix))
        .map(|nt| (nt.name, nt.tensor.to_cpu_storage().unwrap().as_bytes().to_vec()))
        .collect()
}

pub(super) fn rewrite_checkpoint_meta(
    src: &Path,
    dst: &Path,
    mutate: impl FnOnce(&mut folo_nn::io::Metadata, &mut std::collections::BTreeMap<String, String>),
) {
    let f = folo_nn::io::ModelFile::open(src).unwrap();
    let mut meta = f.metadata().clone();
    let tensors: Vec<(String, folo_core::Tensor)> = [
        folo_nn::io::Namespace::Model,
        folo_nn::io::Namespace::Ema,
        folo_nn::io::Namespace::Optim,
        folo_nn::io::Namespace::Sched,
    ]
    .into_iter()
    .flat_map(|ns| f.names(ns))
    .map(|n| (n.to_string(), f.tensor(n).unwrap()))
    .collect();
    let mut hdr = meta.to_map();
    mutate(&mut meta, &mut hdr);
    folo_nn::io::safetensors::write_file(dst, Some(&hdr), &tensors).unwrap();
}

pub(super) fn small_cfg(optimizer: OptimizerChoice) -> TrainConfig {
    TrainConfig {
        epochs: 2,
        batch: 2,
        nbs: 2,
        imgsz: 64,
        device: "cpu".into(),
        optimizer,
        lr0: 0.01,
        warmup_epochs: 0.0,
        workers: 0,
        augment: folo_data::AugmentConfig::none(),
        ..TrainConfig::default()
    }
}

/// A trainer on 8 synthetic 64 px training images (2 batches of 4), on the CPU.
pub(super) fn micro(epochs: u32, patience: u32, opts: TrainOptions) -> Trainer {
    micro_on("cpu", epochs, patience, opts)
}

pub(super) fn micro_on(device: &str, epochs: u32, patience: u32, opts: TrainOptions) -> Trainer {
    let cfg = TrainConfig {
        epochs,
        patience,
        batch: 4,
        nbs: 64,
        device: device.into(),
        lr0: 0.002,
        workers: 2,
        ..small_cfg(OptimizerChoice::Adamw)
    };
    Trainer::new(cfg, synthetic_data(10, &["circle", "square"], 3, 0.2), opts).unwrap()
}

/// Build a [`Trainer`] with default [`TrainOptions`].
pub(in crate::train) fn new_tr(cfg: TrainConfig, data: TrainData) -> Trainer {
    Trainer::new(cfg, data, TrainOptions::default()).unwrap()
}

/// Build [`TrainOptions`] targeting `dir` with default settings.
pub(in crate::train) fn opts_dir(dir: &Path) -> TrainOptions {
    TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() }
}

/// Build [`TrainOptions`] targeting `dir` and stopping cleanly after `after_epoch`.
pub(in crate::train) fn opts_stop(dir: &Path, after_epoch: u32) -> TrainOptions {
    TrainOptions { after_epoch: Some(Box::new(StopAfter(after_epoch))), ..opts_dir(dir) }
}

/// Resume a [`Trainer`] from `path` with default [`ResumeOverrides`].
pub(in crate::train) fn resume_plain(
    path: impl AsRef<Path>,
    data: TrainData,
    opts: TrainOptions,
) -> Result<Trainer> {
    Trainer::resume(path, data, opts, ResumeOverrides::default())
}

/// Resume a [`LocalSwarmTrainer`] from `path` with default [`ResumeOverrides`].
pub(in crate::train) fn swarm_resume(
    path: impl AsRef<Path>,
    devices: Vec<Device>,
    data: TrainData,
    opts: TrainOptions,
) -> Result<LocalSwarmTrainer> {
    LocalSwarmTrainer::resume(path, devices, data, opts, ResumeOverrides::default())
}

/// Read and parse a JSON file at `path`.
pub(in crate::train) fn read_json(path: impl AsRef<Path>) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Build an event collector returning `(captured_events, event_sink)`.
pub(in crate::train) fn collect_events() -> (Arc<std::sync::Mutex<Vec<RunEvent>>>, EventSink) {
    let events = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = events.clone();
    (events, Box::new(move |e: &RunEvent| sink.lock().unwrap().push(e.clone())))
}

/// Sorted filenames directly inside `dir`.
pub(in crate::train) fn sorted_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

macro_rules! delegate_dataset {
    ($ty:ty, $inner:tt { $($body:item)* }) => {
        impl folo_data::Dataset for $ty {
            fn boxes(&self, index: usize) -> &[folo_data::BBox] {
                self.$inner.boxes(index)
            }
            fn class_names(&self) -> &[String] {
                self.$inner.class_names()
            }
            fn split(&self) -> folo_data::Split {
                self.$inner.split()
            }
            $($body)*
        }
    };
}
pub(super) use delegate_dataset;

pub(super) struct StopAfter(pub(super) u32);
impl EpochHook for StopAfter {
    fn pauses(&mut self, epoch: u32) -> bool {
        epoch == self.0
    }
    fn pause(&mut self, _epoch: u32, stop: &AtomicBool) {
        stop.store(true, Ordering::Relaxed);
    }
}

#[track_caller]
pub(super) fn assert_bit_exact_resume(
    cfg: TrainConfig,
    data: TrainData,
    dir_tag: &str,
    mid_check: impl FnOnce(&Trainer),
) -> Trainer {
    let mut cont = new_tr(cfg.clone(), data.clone());
    assert_eq!(cont.run().unwrap().epochs_completed, 2);
    let dir = folo_test_support::TestDir::new(dir_tag);
    let mut part = Trainer::new(cfg, data.clone(), opts_stop(&dir, 1)).unwrap();
    assert_eq!(part.run().unwrap().epochs_completed, 1);
    mid_check(&part);
    let mut res = resume_plain(dir.join("weights/last.folo"), data, TrainOptions::default()).unwrap();
    assert_eq!(res.run().unwrap().epochs_completed, 2);
    assert_eq!(snap_bytes(cont.model(), ""), snap_bytes(res.model(), ""));
    cont
}

#[test]
fn prefetched_epoch_does_not_outlive_the_run() {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let opts = TrainOptions {
        events: Some(Box::new(move |e: &RunEvent| {
            if matches!(e, RunEvent::Epoch(_)) {
                flag.store(true, Ordering::Relaxed);
            }
        })),
        stop,
        ..TrainOptions::default()
    };
    let mut t = micro(3, 100, opts);
    let s = t.run().unwrap();
    assert_eq!((s.status, s.epochs_completed, t.prefetched.is_none()), (RunStatus::Stopped, 1, true));
    let mut t = micro(3, 1, TrainOptions::default());
    let s = t.run().unwrap();
    assert!(s.early_stopped && s.epochs_completed == 2 && t.prefetched.is_none());
    let mut t = micro(2, 0, TrainOptions::default());
    let s = t.run().unwrap();
    assert_eq!(
        (s.status, s.epochs_completed, s.early_stopped, t.prefetched.is_none()),
        (RunStatus::Completed, 2, false, true)
    );
    // A panic after the next epoch started feeding, caught by a caller that keeps the trainer.
    let events: EventSink = Box::new(|e: &RunEvent| assert!(!matches!(e, RunEvent::Epoch(_)), "sink panics"));
    let mut t = micro(3, 100, TrainOptions { events: Some(events), ..TrainOptions::default() });
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.run())).is_err());
    assert!(t.prefetched.is_none());
}

#[test]
fn download_all_keeps_every_byte() {
    let Some(dev) = gpu_device_or_skip() else { return };
    let mut rng = folo_core::rng::Rng::seed(9);
    let (a, b) = (
        folo_core::Tensor::rand_uniform([3, 5, 7], -1.0, 1.0, &mut rng),
        folo_core::Tensor::rand_uniform([4, 6], 0.0, 9.0, &mut rng),
    );
    let host = vec![
        ("a".into(), a),
        ("b".into(), b.clone()),
        ("bt".into(), b.transpose(0, 1).unwrap()),
        ("n".into(), folo_core::Tensor::from_vec((0..11u32).collect(), [11]).unwrap()),
        ("e".into(), folo_core::Tensor::from_vec(Vec::<f32>::new(), [0, 3]).unwrap()),
        ("c".into(), folo_core::Tensor::rand_uniform([2], 0.0, 1.0, &mut rng)),
    ];
    let mut tensors: Vec<_> = host
        .iter()
        .map(|(n, t): &(String, folo_core::Tensor)| {
            (n.clone(), if n == "c" { t.clone() } else { t.to_device(dev).unwrap() })
        })
        .collect();
    tensors[2].1 = tensors[1].1.transpose(0, 1).unwrap();
    for chunk in [DOWNLOAD_CHUNK, 400, 1] {
        let mut copy = tensors.clone();
        download_all_chunked(&mut copy, chunk).unwrap();
        for ((n, got), (_, want)) in copy.iter().zip(&host) {
            assert!(got.device().is_cpu() && got.dims() == want.dims() && got.dtype() == want.dtype(), "{n}");
            assert_eq!(
                got.to_cpu_storage().unwrap().as_bytes(),
                want.to_cpu_storage().unwrap().as_bytes(),
                "{n}"
            );
        }
    }
}

#[test]
fn eta_by_mosaic_phase() {
    let mut c = Clock { batches: [100, 0], wall: [20.0, 0.0], step: [8.0, 0.0], ..Clock::default() };
    c.ended_epoch(1.0, 0.0);
    let phase = |ep: u32| usize::from(ep >= 8);
    assert!((eta_s(&c, 100, 1, 0, 10, phase) - (99.0 * 0.2 + 600.0 * 0.2 + 200.0 * 0.08 + 9.0)).abs() < 1e-9);
    (c.batches[1], c.wall[1], c.step[1]) = (50, 5.0, 4.0);
    assert!((eta_s(&c, 100, 8, 49, 10, phase) - (150.0 * 0.1 + 2.0)).abs() < 1e-9);
    c.ended_epoch(1.0, 1.0);
    c.ended_epoch(3.0, 2.0);
    assert!((eta_s(&c, 100, 8, 49, 10, phase) - (150.0 * 0.1 + 2.0 * (2.0 + 1.25))).abs() < 1e-9);
    assert_eq!(eta_s(&Clock::default(), 100, 0, 0, 10, |_| 1), 0.0);
}

#[test]
fn resuming_from_an_unreadable_checkpoint_names_the_file() {
    let dir = folo_test_support::TestDir::new("train-cut-checkpoint");
    // The name of this folder must not turn a file error into `gpu_out_of_memory`.
    let folder = dir.join("out of memory");
    std::fs::create_dir(&folder).unwrap();
    let file = |name: &str, header: &str, data: &[u8]| {
        let path = folder.join(name);
        std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), data].concat())
            .unwrap();
        path
    };
    // A header of 64 bytes is announced, and the file ends there.
    let cut = folder.join("cut.folo");
    std::fs::write(&cut, 64u64.to_le_bytes()).unwrap();
    // The container is fine, and its packed weights are not.
    let packed = r#"{"__metadata__":{"folo.packing":"lut1","folo.kind":"weights","folo.fused":"true","folo.dtype":"F16"},
        "a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let packed = file("packed.folo", packed, &[0]);
    // An intact file of a later FOLO: a new copy would not help.
    let newer = file("newer.folo", r#"{"__metadata__":{"folo.format":"2"}}"#, &[]);

    let data = synthetic_data(4, &["circle"], 1, 0.5);
    for (path, reason, damaged) in [
        (&cut, "past the end of the 8-byte file", true),
        (&packed, "copy it again (invalid LUT1 weight block)", true),
        (&newer, "folo.format `2` is not supported", false),
    ] {
        let single = resume_plain(path, data.clone(), TrainOptions::default());
        let swarm = swarm_resume(path, vec![Device::Cpu; 2], data.clone(), TrainOptions::default());
        for err in [single.err().unwrap(), swarm.err().unwrap()] {
            assert_eq!(err.code(), "invalid_weights");
            let (message, shown) = (err.summary(), folo_api::json::path(path));
            assert!(message.contains(&shown) && message.contains(reason), "{message}");
            assert_eq!(message.contains("copy it again"), damaged, "{message}");
        }
    }
}

#[test]
fn resumes_keep_their_close_mosaic() {
    let cfg = TrainConfig { epochs: 8, ..TrainConfig::default() };
    let old = serde_json::to_value(&cfg).unwrap();
    assert_eq!(resumed_close_mosaic(&old, &cfg), 8);
    let mut new = old;
    new[CLOSE_MOSAIC_KEY] = serde_json::json!(cfg.augment.close_mosaic_epochs(cfg.epochs));
    assert_eq!(resumed_close_mosaic(&new, &cfg), 4);
    assert!(serde_json::from_value::<TrainConfig>(new).is_ok());
}

#[test]
fn resolved_musgd_is_what_the_optimizer_holds() {
    let contract = |musgd: serde_json::Value, cls: f64| -> folo_nn::optim::OptimContract {
        serde_json::from_value(serde_json::json!({
            "type": "musgd", "step": 0, "musgd": musgd,
            "groups": [
                { "name": "decay", "params": [], "lr": 0.01, "weight_decay": 0.0005 },
                { "name": "decay.cls", "params": [], "lr": cls, "weight_decay": 0.0005 },
            ],
        }))
        .unwrap()
    };
    let m = config::musgd_in_use(&contract(serde_json::json!({ "muon": 0.3, "sgd": 0.7 }), 0.04), 3.0);
    assert!((m.muon, m.sgd) == (0.3, 0.7) && (m.cls_lr - 4.0).abs() < 1e-12);
    let m = config::musgd_in_use(&contract(serde_json::Value::Null, 0.01 * 3.0), 3.0);
    assert_eq!((m.muon, m.sgd, m.cls_lr), (0.2, 1.0, 3.0));
}

#[test]
fn device_loss_is_explained_and_reported() {
    let lost = |msg: String| Error::Core(folo_gpu::GpuError::DeviceLost(msg).into());
    let other: folo_core::Error = folo_gpu::GpuError::Wgpu("validation".into()).into();
    assert!(
        device_lost(&lost("Destroyed".into()))
            && device_lost(&Error::Nn(folo_nn::Error::Core(
                folo_gpu::GpuError::DeviceLost("Destroyed".into()).into()
            )))
            && !device_lost(&Error::Core(other))
            && !device_lost(&Error::Failed("GPU device lost".into()))
    );
    let p = Path::new("runs/shapes/weights/last.folo");
    let m = device_loss_message(&lost("Destroyed".into()), Some((p, 266)));
    assert!(
        m.contains("GPU device lost")
            && m.contains("after epoch 266")
            && m.contains(&format!("--resume {}", p.display()))
            && device_loss_message(&lost("Destroyed".into()), None).contains("no checkpoint was written yet")
    );

    let reported = |e: Error, last: Option<(&Path, u32)>| {
        let (events, sink) = collect_events();
        let mut t = micro(1, 100, TrainOptions { events: Some(sink), ..TrainOptions::default() });
        t.last_saved = last.map(|(p, n)| (p.to_path_buf(), n));
        assert!(t.report_end(Err(e)).is_err());
        let ev = events.lock().unwrap();
        let line = ev.iter().rev().find_map(|e| match e {
            RunEvent::Log(l) if l.level == folo_api::LogLevel::Error => Some(l.message.clone()),
            _ => None,
        });
        let Some(RunEvent::Status(s)) =
            ev.last().filter(|e| matches!(e, RunEvent::Status(s) if s.status == RunStatus::Failed))
        else {
            panic!("expected failed status");
        };
        (line.expect("error log"), s.error.clone().expect("status error"))
    };
    let big_lost = || lost("x".repeat(40_000));
    let resume = |p: &Path, q: &str| {
        format!("resume from the state after epoch 266 with `folo train --resume {q}{}{q}`", p.display())
    };
    let p = Path::new("D:/projects/one long folder name/runs/shapes-folo-s-640-batch-16/weights/last.folo");
    let (line, status) = reported(big_lost(), Some((p, 266)));
    let head = "run failed (training_failed): training failed: the GPU device was lost (";
    assert!(
        line.starts_with(head)
            && line.ends_with(&resume(p, "\""))
            && line.chars().count() < 400
            && line.ends_with(&status)
    );
    let deep_s = format!("/data/{}runs/shapes/weights/last.folo", format!("{}/", "a".repeat(170)).repeat(3));
    let deep = Path::new(&deep_s);
    let (line, status) = reported(big_lost(), Some((deep, 266)));
    assert!(
        line.starts_with(head)
            && line.ends_with(&resume(deep, ""))
            && status.chars().count() <= folo_api::codes::MAX_MESSAGE_CHARS
            && status.ends_with("… (the whole command to resume with is in the run's log)")
    );
    let (line, status) = reported(Error::Failed("y".repeat(300)), Some((p, 266)));
    assert_eq!(
        (line, status),
        (
            format!("run failed (training_failed): training failed: {}…", "y".repeat(103)),
            format!("training failed: {}", "y".repeat(300))
        )
    );
}

#[test]
fn early_stopping() {
    let fit = [0.1, 0.3, 0.2, 0.2, 0.9];
    let run = |b: &mut BestState, from: u32| {
        (from..fit.len() as u32).find(|&e| update_best(b, e, fit[e as usize], 2).1).unwrap_or(u32::MAX)
    };
    let mut best = BestState::default();
    assert_eq!((run(&mut best, 0), best), (3, BestState { epoch: 1, fitness: Some(0.3) }));
    let mut at2 = BestState::default();
    (0..3).for_each(|e| {
        update_best(&mut at2, e, fit[e as usize], 2);
    });
    assert_eq!(run(&mut at2, 3), 3);
    assert_eq!(update_best(&mut BestState { epoch: 0, fitness: Some(0.5) }, 1, 0.5, 10), (false, false));
}
