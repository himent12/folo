//! Images that the disk cache cannot write once a run has stopped: another worker, or the loader of an epoch that never
//! starts, may still be loading them.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use folo_api::RunStatus;
use folo_data::disk_cache::{DISK_CACHE_SPARE, free_space};
use folo_data::{BBox, CacheMode, LoaderConfig, Sample, Split};
use folo_test_support::TestDir;

use super::*;

/// Holds the loaders of a [`Gated`] dataset while it is shut.
#[derive(Default)]
struct Gate {
    /// Whether it is shut, and how many loaders it has held.
    state: Mutex<(bool, usize)>,
    changed: Condvar,
}

impl Gate {
    fn set(&self, shut: bool) {
        self.state.lock().unwrap().0 = shut;
        self.changed.notify_all();
    }

    /// Waits until `done`, which another thread brings about. The limit is there only so that a broken test ends.
    fn wait(&self, done: impl Fn(&(bool, usize)) -> bool) {
        let state = self.state.lock().unwrap();
        let limit = Duration::from_secs(60);
        let (_state, waited) = self.changed.wait_timeout_while(state, limit, |s| !done(s)).unwrap();
        assert!(!waited.timed_out(), "a thread of the test did not get here");
    }

    fn wait_for_a_loader(&self) {
        self.wait(|&(_, held)| held > 0);
    }

    fn pass(&self) {
        let mut state = self.state.lock().unwrap();
        if state.0 {
            state.1 += 1;
            drop(state);
            self.changed.notify_all();
            self.wait(|&(shut, _)| !shut);
        }
    }
}

/// The first two of `images`, which are loaded only while the gate is open.
struct Gated {
    images: Arc<dyn Dataset>,
    gate: Arc<Gate>,
}

impl Dataset for Gated {
    fn len(&self) -> usize {
        2
    }
    fn get(&self, index: usize) -> folo_data::Result<Sample> {
        self.images.get(index)
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.images.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        self.images.class_names()
    }
    fn split(&self) -> Split {
        self.images.split()
    }
    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        self.images.image_size(index)
    }
    fn encoded_image(&self, index: usize) -> Option<&Path> {
        self.gate.pass();
        self.images.encoded_image(index)
    }
}

fn data(dir: &Path, gate: &Arc<Gate>) -> TrainData {
    let data = super::image_cache::data(dir);
    TrainData { train: Arc::new(Gated { images: data.train, gate: gate.clone() }), ..data }
}

/// Stops the run after its first epoch, once the gate holds a loader.
struct StopAtGate(Arc<Gate>);

impl EpochHook for StopAtGate {
    fn pauses(&mut self, epoch: u32) -> bool {
        epoch == 1
    }
    fn pause(&mut self, _epoch: u32, stop: &AtomicBool) {
        self.0.wait_for_a_loader();
        stop.store(true, Ordering::Relaxed);
    }
}

/// What the log says about the cache, and the end of the run.
type Logs = Arc<Mutex<Vec<(LogLevel, String)>>>;

fn record(logs: &Logs, e: &RunEvent) {
    let line = match e {
        RunEvent::Log(l) if l.message.starts_with("disk cache ") || l.level == LogLevel::Error => {
            (l.level, l.message.clone())
        }
        RunEvent::Status(s) if s.status != RunStatus::Running => (LogLevel::Info, "the end".into()),
        _ => return,
    };
    logs.lock().unwrap().push(line);
}

fn failed((level, text): &(LogLevel, String)) -> bool {
    *level == LogLevel::Warn && text.contains(" images could not be written so far")
}

fn options(cache: &Path, events: EventSink) -> TrainOptions {
    TrainOptions {
        cache: CacheMode::Disk,
        cache_dir: Some(cache.to_path_buf()),
        events: Some(events),
        ..TrainOptions::default()
    }
}

/// A loader that shares the cache of a run on `data`.
fn loader(cache: &Path, data: &TrainData) -> DataLoader {
    let cfg = LoaderConfig {
        imgsz: 64,
        cache: CacheMode::Disk,
        cache_dir: Some(cache.to_path_buf()),
        ..LoaderConfig::default()
    };
    DataLoader::new(data.train.clone(), cfg).unwrap()
}

/// The first worker says how the run ended while a loader still holds an image, whose write then fails.
#[test]
fn writes_that_fail_after_the_last_epoch_are_reported_once() {
    // One worker that has loaded the next epoch ahead, and is stopped or stops early. Two of which one is stopped while
    // the other is in the next epoch.
    for (workers, patience, epochs) in [(1, 100, 1), (1, 1, 2), (2, 100, 1)] {
        let dir = TestDir::new("train-disk-cache-end");
        let roomy = free_space(&dir).is_none_or(|free| free > DISK_CACHE_SPARE + (1 << 30));
        let (cache, gate, logs) = (dir.join("cache"), Arc::new(Gate::default()), Logs::default());
        let data = data(&dir, &gate);
        let writer = loader(&cache, &data);
        let shared = writer.disk_cache().unwrap().clone();
        let (at, sink) = (gate.clone(), logs.clone());
        let events = Box::new(move |e: &RunEvent| {
            record(&sink, e);
            match e {
                // The next epoch is loaded ahead from here on.
                RunEvent::Step(s) if workers == 1 && s.step == epochs * s.steps_per_epoch => at.set(true),
                // Nothing is loaded ahead. The other worker waits for this one before it starts the next epoch.
                RunEvent::Epoch(e) if workers == 2 && u64::from(e.epoch) == epochs => at.set(true),
                RunEvent::Log(l)
                    if l.message.starts_with("stopped after ") || l.message.starts_with("finished ") =>
                {
                    at.wait_for_a_loader();
                    writer.flush_disk_cache();
                    std::fs::remove_dir_all(writer.disk_cache().unwrap().dir()).unwrap();
                    at.set(false);
                }
                _ => {}
            }
        });
        let mut opts = options(&cache, events);
        if patience > 1 {
            opts.after_epoch = Some(Box::new(StopAtGate(gate)));
        }
        let cfg = TrainConfig {
            epochs: 4,
            patience,
            workers: usize::from(workers == 1),
            ..small_cfg(OptimizerChoice::Adamw)
        };
        let summary = if workers == 1 {
            let mut t = Trainer::new(cfg, data, opts).unwrap();
            assert!(Arc::ptr_eq(&shared, t.loader.disk_cache().unwrap()));
            t.run().unwrap()
        } else {
            let mut t = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; workers], data, opts).unwrap();
            assert!(Arc::ptr_eq(&shared, t.trainers[1].loader.disk_cache().unwrap()));
            t.run().unwrap()
        };
        assert_eq!((u64::from(summary.epochs_completed), summary.early_stopped), (epochs, patience == 1));
        let logs = logs.lock().unwrap();
        // On a drive that is almost full the run starts with another warning, and the rest is the same.
        let full =
            !roomy && logs[0].1.contains(" need 0 MiB, but it can take only 0 MiB and leave 10.0 GiB ");
        assert!(
            logs.len() == 3
                && (logs[0].0 == LogLevel::Info || full)
                && failed(&logs[1])
                && logs[2].1 == "the end",
            "{workers} workers, patience {patience}: {logs:?}"
        );
    }
}

/// Before the error, which stays what it was.
#[test]
fn a_run_that_fails_reports_its_failed_writes_too() {
    let dir = TestDir::new("train-disk-cache-error");
    let (cache, logs) = (dir.join("cache"), Logs::default());
    let sink = logs.clone();
    let opts = options(&cache, Box::new(move |e| record(&sink, e)));
    let mut t = Trainer::new(small_cfg(OptimizerChoice::Adamw), data(&dir, &Arc::default()), opts).unwrap();
    std::fs::remove_dir(&cache).unwrap();
    t.loader.epoch(0).for_each(|batch| drop(batch.unwrap()));
    let e = t.report_end(Err(Error::Failed("the cause".into()))).unwrap_err();
    assert!(matches!(&e, Error::Failed(text) if text == "the cause"), "{e}");
    let logs = logs.lock().unwrap();
    assert!(
        logs.len() == 3
            && failed(&logs[0])
            && logs[1].0 == LogLevel::Error
            && logs[1].1.contains("the cause")
            && logs[2].1 == "the end",
        "{logs:?}"
    );
}

/// Once the first epoch is over, and its checkpoint is being written, no image can be written any more.
struct FailsWrites(DataLoader);

impl EpochHook for FailsWrites {
    fn pauses(&mut self, _epoch: u32) -> bool {
        self.0.flush_disk_cache();
        std::fs::remove_dir_all(self.0.disk_cache().unwrap().dir()).unwrap();
        self.0.epoch(0).for_each(|batch| drop(batch.unwrap()));
        self.0.flush_disk_cache();
        false
    }
    fn pause(&mut self, _epoch: u32, _stop: &AtomicBool) {}
}

/// What the run says while a checkpoint is written is held back, and dropped if that fails.
#[test]
fn a_failed_checkpoint_does_not_take_the_warning_along() {
    let dir = TestDir::new("train-disk-cache-checkpoint");
    let (cache, run_dir, logs) = (dir.join("cache"), dir.join("run"), Logs::default());
    std::fs::create_dir_all(run_dir.join("weights/last.folo/a-folder-in-the-way")).unwrap();
    let data = data(&dir, &Arc::default());
    let sink = logs.clone();
    let mut opts = options(&cache, Box::new(move |e| record(&sink, e)));
    opts.after_epoch = Some(Box::new(FailsWrites(loader(&cache, &data))));
    opts.run_dir = Some(run_dir.clone());
    let cfg = TrainConfig { epochs: 3, ..small_cfg(OptimizerChoice::Adamw) };
    let mut t = Trainer::new(cfg, data, opts).unwrap();
    // The checkpoint of the first epoch fails once the second one has trained its last batch.
    let batches = t.batches_per_epoch() as u32;
    let checkpoint = crate::train::writer::tests::gate(&run_dir, 1, batches);
    let e = t.run().unwrap_err();
    assert_eq!((e.code(), checkpoint.state()), ("io_error", (batches, false, false)), "{e}");
    let logs = logs.lock().unwrap();
    assert!(
        logs.len() == 4
            && failed(&logs[1])
            && logs[2].0 == LogLevel::Error
            && logs[2].1.starts_with("run failed (io_error)")
            && logs[3].1 == "the end",
        "{logs:?}"
    );
}

/// It may be half-used. The writes fail, but nobody is left to tell.
#[test]
fn a_sink_that_panicked_is_not_called_again() {
    let dir = TestDir::new("train-disk-cache-panic");
    let cache = dir.join("cache");
    let mut panicked = false;
    let events = Box::new(move |e: &RunEvent| {
        assert!(!panicked, "called again with {e:?}");
        panicked = matches!(e, RunEvent::Epoch(_));
        assert!(!panicked, "the sink panics");
    });
    let (cfg, data) = (small_cfg(OptimizerChoice::Adamw), data(&dir, &Arc::default()));
    let mut t = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; 2], data, options(&cache, events)).unwrap();
    std::fs::remove_dir(&cache).unwrap();
    let e = t.run().unwrap_err();
    assert!(e.to_string().contains("swarm worker 1 panicked"), "{e}");
}
