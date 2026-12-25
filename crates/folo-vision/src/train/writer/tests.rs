//! Checkpoint writer tests: off-thread writing, event ordering, failure handling, drop join, hooks, and snapshots.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use folo_api::RunEvent;
use folo_test_support::TestDir;
use serde_json::Value;

use super::super::tests::{gpu_device_or_skip, micro, micro_on};
use super::super::{EpochHook, TrainOptions, TrainSummary, event_record};
use super::EpochFiles;
use crate::error::Result;

static WRITERS: Mutex<Vec<(PathBuf, ThreadId)>> = Mutex::new(Vec::new());
static INLINE: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
static GATES: Mutex<Vec<(PathBuf, u32, Arc<Gate>)>> = Mutex::new(Vec::new());
const GATE_TIMEOUT: Duration = Duration::from_secs(10);

pub(super) struct Gate {
    polls: u32,
    state: Mutex<(u32, bool, bool)>,
    cv: Condvar,
}

impl Gate {
    pub(super) fn polled(&self) {
        self.state.lock().unwrap().0 += 1;
        self.cv.notify_all();
    }
    pub(super) fn dropped(&self) {
        self.state.lock().unwrap().1 = true;
        self.cv.notify_all();
    }
    fn wait(&self) {
        let deadline = Instant::now() + GATE_TIMEOUT;
        let mut s = self.state.lock().unwrap();
        while s.0 < self.polls && !s.1 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                s.2 = true;
                break;
            }
            s = self.cv.wait_timeout(s, left).unwrap().0;
        }
    }
    fn state(&self) -> (u32, bool, bool) {
        *self.state.lock().unwrap()
    }
}

fn gate(dir: &Path, epoch: u32, polls: u32) -> Arc<Gate> {
    let g = Arc::new(Gate { polls, state: Mutex::default(), cv: Condvar::new() });
    GATES.lock().unwrap().push((dir.to_path_buf(), epoch, g.clone()));
    g
}
fn inline(dir: &Path) {
    INLINE.lock().unwrap().push(dir.to_path_buf());
}
pub(super) fn knobs(last: &Path, epoch: u32) -> (bool, Option<Arc<Gate>>) {
    let Some(dir) = last.parent().and_then(Path::parent) else { return (false, None) };
    let mut gates = GATES.lock().unwrap();
    let g = gates.iter().position(|(d, e, _)| d == dir && *e == epoch).map(|i| gates.remove(i).2);
    (INLINE.lock().unwrap().iter().any(|d| d == dir), g)
}
pub(super) fn wrote(f: &EpochFiles) {
    WRITERS.lock().unwrap().push((f.last.clone(), std::thread::current().id()));
    if let Some(g) = &f.gate {
        g.wait();
    }
}

fn canonical(mut v: Value) -> Value {
    let o = v.as_object_mut().unwrap();
    ["imgs_per_s", "eta_s", "duration_s", "t"].into_iter().for_each(|k| {
        o.remove(k);
    });
    if let Some(Value::String(m)) = o.get_mut("message") {
        *m = m.chars().fold(String::with_capacity(m.len()), |mut out, c| {
            if !c.is_ascii_digit() {
                out.push(c);
            } else if !out.ends_with('#') {
                out.push('#');
            }
            out
        });
    }
    v
}
fn ckpt_epoch(dir: &Path) -> u64 {
    folo_nn::io::ModelFile::open(dir.join("weights/last.folo")).unwrap().checkpoint().unwrap().epoch
}
fn writers_in(dir: &Path) -> Vec<ThreadId> {
    WRITERS.lock().unwrap().iter().filter(|(p, _)| p.starts_with(dir)).map(|(_, t)| *t).collect()
}
fn label(v: &Value) -> String {
    match v["event"].as_str().unwrap() {
        "step" => format!("step {}/{}", v["epoch"], v["step"]),
        "epoch" => format!("epoch {}", v["epoch"]),
        "status" => format!("status {}", v["status"].as_str().unwrap()),
        other => other.to_string(),
    }
}

type Probe = Box<dyn FnMut(&RunEvent) + Send>;

fn run_in(
    dir: &Path,
    hook: Option<Box<dyn EpochHook>>,
    mut probe: Option<Probe>,
) -> (Result<TrainSummary>, Vec<Value>) {
    let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
    let (log, rd) = (seen.clone(), dir.to_path_buf());
    let sink = move |e: &RunEvent| {
        if let RunEvent::Epoch(ep) = e {
            assert_eq!(ckpt_epoch(&rd), u64::from(ep.epoch));
            assert!(rd.join(format!("samples/epoch_{:03}.json", ep.epoch)).is_file());
        }
        if let Some(p) = &mut probe {
            p(e);
        }
        log.lock().unwrap().push(canonical(event_record(e)));
    };
    let opts = TrainOptions {
        run_dir: Some(dir.to_path_buf()),
        events: Some(Box::new(sink)),
        step_interval: Duration::ZERO,
        after_epoch: hook,
        ..TrainOptions::default()
    };
    let r = micro(3, 100, opts).run();
    (r, seen.lock().unwrap().clone())
}

fn reference() -> &'static [Value] {
    static EVENTS: OnceLock<Vec<Value>> = OnceLock::new();
    EVENTS.get_or_init(|| {
        let dir = TestDir::new("train-writer-inline");
        inline(&dir);
        let (r, seen) = run_in(&dir, None, None);
        assert_eq!(r.unwrap().epochs_completed, 3);
        let mine = writers_in(&dir);
        assert!(mine.len() == 3 && mine.iter().all(|&t| t == std::thread::current().id()));
        seen
    })
}
fn reference_before(upto: &str) -> &'static [Value] {
    let r = reference();
    &r[..r.iter().position(|v| label(v) == upto).unwrap()]
}
fn assert_failed(seen: &[Value], code: &str) {
    let [log, status] = &seen[seen.len() - 2..] else { unreachable!() };
    assert_eq!((label(log), label(status)), ("log".into(), "status failed".into()));
    assert!(log["message"].as_str().unwrap().starts_with(&format!("run failed ({code})")));
}

#[test]
fn epoch_files_are_written_while_the_next_epoch_trains() {
    let (want, dir) = (reference(), TestDir::new("train-writer"));
    let (g, at) = (gate(&dir, 1, 2), Arc::new(AtomicU32::new(0)));
    let (pg, at_c) = (g.clone(), at.clone());
    let probe: Probe = Box::new(move |e| {
        if matches!(e, RunEvent::Epoch(ep) if ep.epoch == 1) {
            at_c.store(pg.state().0, Ordering::SeqCst);
        }
    });
    let (r, seen) = run_in(&dir, None, Some(probe));
    assert!(
        r.unwrap().epochs_completed == 3 && !g.state().2 && at.load(Ordering::SeqCst) == 2 && seen == want
    );
    let labels: Vec<_> = seen.iter().map(label).filter(|l| l != "log").collect();
    assert_eq!(
        labels,
        [
            "status running",
            "step 1/1",
            "step 1/2",
            "epoch 1",
            "step 2/3",
            "step 2/4",
            "epoch 2",
            "step 3/5",
            "step 3/6",
            "epoch 3",
            "status completed"
        ]
    );
    let file: Vec<Value> = std::fs::read_to_string(dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| canonical(serde_json::from_str(l).unwrap()))
        .collect();
    let mine = writers_in(&dir);
    assert!(file == seen && mine.len() == 3 && mine.iter().all(|&t| t != std::thread::current().id()));
}

#[test]
fn failed_writes_fail_at_their_epoch_without_epoch_event() {
    let check_fail = |tag: &str, block_rel: &str, ep: u32, upto: &str| {
        let dir = TestDir::new(tag);
        std::fs::create_dir_all(dir.join(block_rel)).unwrap();
        let g = gate(&dir, ep, 2);
        let (r, seen) = run_in(&dir, None, None);
        assert_eq!(r.unwrap_err().code(), "io_error");
        assert!(g.state().0 >= 2 && !g.state().2);
        assert_eq!(&seen[..seen.len() - 2], reference_before(upto));
        assert_failed(&seen, "io_error");
        dir
    };
    check_fail("train-writer-fail", "weights/last.folo/x", 1, "epoch 1");
    let dir2 = check_fail("train-writer-fail-samples", "samples/epoch_002.json/x", 2, "epoch 2");
    assert_eq!(ckpt_epoch(&dir2), 2);
    let mut names: Vec<_> = std::fs::read_dir(dir2.join("samples"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["epoch_001.json", "epoch_002.json"]);
}

#[test]
fn a_dropped_trainer_joins_its_writer() {
    struct Panics;
    impl EpochHook for Panics {
        fn pauses(&mut self, _: u32) -> bool {
            panic!("test: unwinding with a checkpoint write in flight")
        }
        fn pause(&mut self, _: u32, _: &AtomicBool) {}
    }
    let dir = TestDir::new("train-writer-drop");
    let (g, epochs) = (gate(&dir, 1, u32::MAX), Arc::new(AtomicU32::new(0)));
    let n = epochs.clone();
    let probe: Probe = Box::new(move |e| {
        if matches!(e, RunEvent::Epoch(_)) {
            n.fetch_add(1, Ordering::SeqCst);
        }
    });
    assert!(catch_unwind(AssertUnwindSafe(|| run_in(&dir, Some(Box::new(Panics)), Some(probe)))).is_err());
    assert!(g.state().1 && !g.state().2 && ckpt_epoch(&dir) == 1);
    assert!(dir.join("samples/epoch_001.json").is_file() && epochs.load(Ordering::SeqCst) == 0);
}

struct Hook {
    asked: Arc<Mutex<Vec<u32>>>,
    pause_at: Option<u32>,
    delivered: Arc<AtomicU32>,
    paused: Arc<Mutex<Vec<(u32, u32)>>>,
}
impl EpochHook for Hook {
    fn pauses(&mut self, epoch: u32) -> bool {
        self.asked.lock().unwrap().push(epoch);
        self.pause_at == Some(epoch)
    }
    fn pause(&mut self, epoch: u32, stop: &AtomicBool) {
        self.paused.lock().unwrap().push((epoch, self.delivered.load(Ordering::SeqCst)));
        stop.store(true, Ordering::SeqCst);
    }
}

#[test]
fn only_a_pause_waits_for_the_write() {
    let run = |pause_at: Option<u32>, dir: &Path| {
        let delivered = Arc::new(AtomicU32::new(0));
        let hook =
            Hook { asked: Arc::default(), pause_at, delivered: delivered.clone(), paused: Arc::default() };
        let (asked, paused) = (hook.asked.clone(), hook.paused.clone());
        let probe: Probe = Box::new(move |e| {
            if let RunEvent::Epoch(ep) = e {
                delivered.store(ep.epoch, Ordering::SeqCst);
            }
        });
        let (r, seen) = run_in(dir, Some(Box::new(hook)), Some(probe));
        (r.unwrap(), seen, asked.lock().unwrap().clone(), paused.lock().unwrap().clone())
    };
    let dir = TestDir::new("train-writer-hook");
    let g = gate(&dir, 1, 2);
    let (s, seen, asked, paused) = run(None, &dir);
    assert!(
        s.epochs_completed == 3
            && !g.state().2
            && asked == [1, 2, 3]
            && paused.is_empty()
            && seen == reference()
    );

    let dir = TestDir::new("train-writer-pause");
    let (s, seen, asked, paused) = run(Some(1), &dir);
    assert_eq!(
        (s.status, s.epochs_completed, asked, paused),
        (folo_api::RunStatus::Stopped, 1, vec![1], vec![(1, 1)])
    );
    assert_eq!(&seen[..seen.len() - 2], reference_before("step 2/3"));
}

fn the_snapshot_does_not_change_when_training_goes_on(device: &str) {
    let bytes = |t: &[(String, folo_core::Tensor)]| -> Vec<(String, Vec<u8>)> {
        t.iter().map(|(n, x)| (n.clone(), x.to_cpu_storage().unwrap().as_bytes().to_vec())).collect()
    };
    let mut t = micro_on(device, 1, 100, TrainOptions::default());
    let (_, at_start) = t.checkpoint_snapshot().unwrap();
    let start = bytes(&at_start);
    assert_eq!(
        bytes(&micro_on(device, 1, 100, TrainOptions::default()).checkpoint_snapshot().unwrap().1),
        start
    );
    t.run().unwrap();
    let (_, after_one) = t.checkpoint_snapshot().unwrap();
    let one = bytes(&after_one);
    let optim = |t: &[(String, Vec<u8>)]| {
        t.iter().filter(|(n, _)| n.starts_with("optim.")).map(|(_, b)| b.clone()).collect::<Vec<_>>()
    };
    assert!(!optim(&one).is_empty() && optim(&one) != optim(&start));
    t.cfg.epochs = 2;
    t.run().unwrap();
    assert_eq!((t.epoch, bytes(&at_start), bytes(&after_one)), (2, start, one.clone()));
    assert_ne!(bytes(&t.checkpoint_snapshot().unwrap().1), one);
}

#[test]
fn the_snapshot_does_not_change_when_training_goes_on_cpu() {
    the_snapshot_does_not_change_when_training_goes_on("cpu");
}
#[test]
fn the_snapshot_does_not_change_when_training_goes_on_gpu() {
    if gpu_device_or_skip().is_some() {
        the_snapshot_does_not_change_when_training_goes_on("gpu:0");
    }
}

#[test]
fn epoch_checkpoint_matches_save_checkpoint() {
    let dir = TestDir::new("train-writer-bytes");
    let mut t = micro(2, 100, TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() });
    t.run().unwrap();
    let other = dir.join("again.folo");
    t.save_checkpoint(&other).unwrap();
    let blank = |mut b: Vec<u8>| {
        let key = b"folo.created";
        if let Some(i) = b.windows(key.len()).position(|w| w == key) {
            b[i..i + key.len() + 26].fill(0);
        }
        b
    };
    let (a, b) = (std::fs::read(dir.join("weights/last.folo")).unwrap(), std::fs::read(&other).unwrap());
    assert!(a.len() == b.len() && blank(a) == blank(b));
}

#[test]
fn promote_best_preserves_prior_best_when_last_overwritten() {
    let dir = TestDir::new("train-writer-hardlink");
    let weights = dir.join("weights");
    std::fs::create_dir_all(&weights).unwrap();
    let (last, best) = (weights.join("last.folo"), weights.join("best.folo"));
    let write_last = |val: f32| {
        let t = folo_core::Tensor::from_slice(&[val, val + 1.0], [2]).unwrap();
        folo_nn::io::safetensors::write_file(&last, None, &[("w".into(), t)]).unwrap();
    };
    let read_w = |p: &Path| {
        let bytes = std::fs::read(p).unwrap();
        let c = folo_nn::io::safetensors::Container::parse(&bytes).unwrap();
        folo_nn::io::safetensors::decode(&c.tensors[0], c.data(&bytes, &c.tensors[0]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    write_last(1.0);
    super::promote_best(&last, &best).unwrap();
    assert_eq!((read_w(&last), read_w(&best)), (vec![1.0, 2.0], vec![1.0, 2.0]));
    write_last(2.0);
    assert_eq!((read_w(&last), read_w(&best)), (vec![2.0, 3.0], vec![1.0, 2.0]));
    write_last(3.0);
    super::promote_best(&last, &best).unwrap();
    assert_eq!(read_w(&best), vec![3.0, 4.0]);
    assert!(
        std::fs::read_dir(&weights)
            .unwrap()
            .filter_map(|e| e.ok())
            .all(|e| !e.file_name().to_string_lossy().contains(".tmp"))
    );
}

#[test]
fn epoch_snapshot_name_parsing_pruning_and_tensor_filtering() {
    for (name, want) in [
        ("epoch_001.folo", Some(1)),
        ("epoch_010.folo", Some(10)),
        ("epoch_999.folo", Some(999)),
        ("epoch_1000.folo", Some(1000)),
        ("epoch_7.folo", Some(7)),
        ("last.folo", None),
        ("best.folo", None),
        ("step.folo", None),
        ("epoch_.folo", None),
        ("epoch_+1.folo", None),
        ("epoch_-1.folo", None),
        ("epoch_001.folo.tmp", None),
        (".epoch_001.folo", None),
        ("epoch_001.json", None),
        ("epoch_001_extra.folo", None),
        ("epoch_99999999999999999999.folo", None),
    ] {
        assert_eq!(super::parse_epoch_snapshot_name(name), want, "{name}");
    }

    let dir = TestDir::new("train-writer-prune");
    let weights = dir.join("weights");
    std::fs::create_dir_all(weights.join("epoch_000.folo")).unwrap();
    for f in [
        "last.folo",
        "best.folo",
        "step.folo",
        ".epoch_001.folo.99.tmp",
        "epoch_001.folo.tmp",
        "epoch_998.folo",
        "epoch_999.folo",
        "epoch_1000.folo",
        "epoch_1001.folo",
    ] {
        std::fs::write(weights.join(f), b"x").unwrap();
    }
    super::prune_epoch_snapshots(&weights.join("epoch_1001.folo"), 2).unwrap();
    let names = |d: &Path| {
        let mut v: Vec<String> = std::fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    };
    assert_eq!(
        names(&weights),
        [
            ".epoch_001.folo.99.tmp",
            "best.folo",
            "epoch_000.folo",
            "epoch_001.folo.tmp",
            "epoch_1000.folo",
            "epoch_1001.folo",
            "last.folo",
            "step.folo",
        ]
    );

    // Never removes the file just written even when higher-numbered snapshots already exist.
    std::fs::write(weights.join("epoch_001.folo"), b"x").unwrap();
    super::prune_epoch_snapshots(&weights.join("epoch_001.folo"), 2).unwrap();
    assert!(weights.join("epoch_001.folo").is_file());
    assert!(!weights.join("epoch_1000.folo").exists());
    assert!(weights.join("epoch_1001.folo").is_file());

    // Keep = 1 leaves only the newly written snapshot among `epoch_<digits>.folo`.
    super::prune_epoch_snapshots(&weights.join("epoch_001.folo"), 1).unwrap();
    assert!(weights.join("epoch_001.folo").is_file());
    assert!(!weights.join("epoch_1001.folo").exists());

    // Tensor filter keeps Model + non-counter Ema and drops all training-only namespaces.
    let z = || folo_core::Tensor::from_slice(&[1.0_f32], [1]).unwrap();
    let filtered = super::super::checkpoint::filter_weights_snapshot_tensors(vec![
        ("backbone.stem.conv.weight".into(), z()),
        ("ema.backbone.stem.conv.weight".into(), z()),
        ("ema.__updates".into(), z()),
        ("ema.__custom".into(), z()),
        ("optim.backbone.stem.conv.weight.momentum_buffer".into(), z()),
        ("optim.__step".into(), z()),
        ("sched.__step".into(), z()),
        ("distill_adapter.cwd.p3.weight".into(), z()),
        ("aux_head.box.p3.out.weight".into(), z()),
        ("__reserved".into(), z()),
    ]);
    let kept: Vec<&str> = filtered.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(kept, ["backbone.stem.conv.weight", "ema.backbone.stem.conv.weight"]);
}
