//! `plots`: what a run draws, that a resumed run continues it, and that a plot that fails does not stop a run.

use std::sync::Mutex;

use folo_api::LogLevel;
use folo_core::DType;
use folo_data::{Image, read_image};
use folo_test_support::TestDir;

use super::super::plots::{RunPlots, TRAIN_BATCH_FILE, input_image};
use super::*;
use crate::metrics::{Evaluator, Truth};
use crate::nms::Detection;
use crate::plots::{self, BoxOverlay, EpochRecord};

const EVAL_FILES: [&str; 4] =
    [plots::CONFUSION_FILE, plots::CONFUSION_NORMALIZED_FILE, plots::F1_CURVE_FILE, plots::PR_CURVE_FILE];

fn cfg() -> TrainConfig {
    TrainConfig { plots: true, epochs: 3, batch: 4, ..small_cfg(OptimizerChoice::Adamw) }
}

fn data() -> TrainData {
    synthetic_data(10, &["circle", "square"], 3, 0.2)
}

fn opts(dir: &Path) -> TrainOptions {
    TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() }
}

fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort_unstable();
    names
}

/// The image of `3 * h * w` bytes, one colour after the other.
fn image_of(planes: &[u8], w: usize, h: usize) -> Image {
    let mut out = Image::new(w as u32, h as u32, [0; 3]);
    let n = w * h;
    (0..3 * n).for_each(|i| out.data[i % n * 3 + i / n] = planes[i]);
    out
}

/// `results.png` of these epochs.
fn results(epochs: &[folo_api::Epoch]) -> Image {
    plots::plot_training_results(&epochs.iter().map(EpochRecord::from).collect::<Vec<_>>())
}

#[test]
fn a_run_draws_its_plots_and_a_resumed_run_continues_them() {
    let (dir, plain) = (TestDir::new("train-plots"), TestDir::new("train-no-plots"));
    let mut off =
        Trainer::new(TrainConfig { plots: false, epochs: 1, ..cfg() }, data(), opts(&plain)).unwrap();
    off.run().unwrap();
    assert_eq!(files(&plain), ["config.json", "metrics.jsonl", "samples", "weights"]);

    let stop = TrainOptions { after_epoch: Some(Box::new(StopAfter(2))), ..opts(&dir) };
    let mut t = Trainer::new(cfg(), data(), stop).unwrap();
    let mut epochs = t.run().unwrap().epochs;
    let mut want = [&files(&plain)[..], &EVAL_FILES.map(String::from)].concat();
    want.extend([plots::LABELS_FILE, plots::RESULTS_FILE, TRAIN_BATCH_FILE].map(String::from));
    want.sort_unstable();
    assert_eq!(files(&dir), want);

    let read = |name: &str| read_image(&dir.join(name)).unwrap();
    for name in EVAL_FILES {
        let img = read(name);
        assert!(img.data.iter().any(|v| *v != img.data[0]), "{name} shows nothing");
    }
    assert!(read(plots::RESULTS_FILE) == results(&epochs));
    let (train, classes) = (data().train, data().classes);
    let boxes: Vec<_> = (0..train.len()).map(|i| train.boxes(i)).collect();
    assert!(read(plots::LABELS_FILE) == plots::plot_label_correlogram(&boxes, &classes));

    // The first batch of the run, as the loader makes it.
    let batch = t.loader.epoch(0).next().unwrap().unwrap();
    let [_, _, h, w] = batch.shape;
    let pixels: Vec<_> = batch.images.iter().map(|v| (v * 255.0).round() as u8).collect();
    let images: Vec<_> = pixels.chunks_exact(3 * h * w).map(|px| image_of(px, w, h)).collect();
    let label = |t: &Truth| BoxOverlay { bbox: t.bbox, class: t.class, conf: None };
    let labels: Vec<Vec<_>> =
        crate::val::batch_truths(&batch).iter().map(|b| b.iter().map(label).collect()).collect();
    assert!(images.len() == 4 && labels.iter().any(|l| !l.is_empty()));
    plots::write_plot(&plain.join("batch.jpg"), &plots::plot_batch_mosaic(&images, &labels, &classes, 16))
        .unwrap();
    let bytes = |path: PathBuf| std::fs::read(path).unwrap();
    assert!(bytes(dir.join(TRAIN_BATCH_FILE)) == bytes(plain.join("batch.jpg")));

    // The resumed run keeps the plots of the start, and those of the best epoch unless it finds a better one.
    drop(t);
    for name in [plots::LABELS_FILE, TRAIN_BATCH_FILE, plots::PR_CURVE_FILE] {
        std::fs::write(dir.join(name), name).unwrap();
    }
    let last = dir.join("weights/last.folo");
    let mut t = Trainer::resume(&last, data(), opts(&dir), ResumeOverrides::default()).unwrap();
    epochs.extend(t.run().unwrap().epochs);
    assert_eq!(epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2, 3]);
    assert!(read(plots::RESULTS_FILE) == results(&epochs));
    let kept = |name: &str| bytes(dir.join(name)) == name.as_bytes();
    assert!(kept(plots::LABELS_FILE) && kept(TRAIN_BATCH_FILE));
    assert_eq!(kept(plots::PR_CURVE_FILE), t.best().epoch < 2);
    assert_eq!(files(&dir), want);
}

#[test]
fn plots_that_cannot_be_written_do_not_stop_a_run() {
    let dir = TestDir::new("train-plots-blocked");
    // On every system, a folder in the place of a file is in the way.
    let blocked = [plots::LABELS_FILE, TRAIN_BATCH_FILE, plots::RESULTS_FILE].map(|f| dir.join(f));
    blocked.iter().for_each(|f| std::fs::create_dir(f).unwrap());
    let warnings: Arc<Mutex<Vec<String>>> = Arc::default();
    let log = warnings.clone();
    let sink: EventSink = Box::new(move |e| {
        if let RunEvent::Log(l) = e
            && l.level == LogLevel::Warn
            && l.message.contains("could not be drawn")
        {
            log.lock().unwrap().push(l.message.clone());
        }
    });
    let mut t = Trainer::new(cfg(), data(), TrainOptions { events: Some(sink), ..opts(&dir) }).unwrap();
    let summary = t.run().unwrap();
    assert!(summary.epochs.len() == 3 && summary.best_weights.is_some());
    let warnings = warnings.lock().unwrap();
    let starts = ["labels.png", "train_batch0.jpg", "the plots of the run"];
    assert_eq!(warnings.len(), 3, "{warnings:?}");
    assert!(warnings.iter().zip(starts).all(|(w, start)| w.starts_with(start)), "{warnings:?}");
    // The blocked `results.png` does not cost the other plots.
    assert!(blocked.iter().all(|f| f.is_dir()) && EVAL_FILES.iter().all(|f| dir.join(f).is_file()));
    assert_eq!(files(&dir).len(), 11, "{:?}", files(&dir));
}

/// An evaluation with one detection, which is right.
fn report(score: f32) -> crate::metrics::EvalReport {
    let mut ev = Evaluator::new(2);
    let bbox = crate::boxes::Xyxy::new(0.0, 0.0, 10.0, 10.0);
    let truth = Truth { bbox, class: 1 };
    ev.add_image(&[Detection { bbox, class: 1, score }], &[truth, Truth { class: 0, ..truth }]);
    ev.compute()
}

fn epoch(n: u32) -> folo_api::Epoch {
    let val = folo_api::ValMetrics {
        map50: 0.5,
        map50_95: 0.25,
        precision: 0.5,
        recall: 0.5,
        per_class: Vec::new(),
        best_f1_conf: None,
    };
    let train_loss = folo_api::Loss { box_: 1.0, cls: 2.0, dfl: 3.0, total: 6.0 };
    folo_api::Epoch { epoch: n, train_loss, val, duration_s: 1.0 }
}

#[test]
fn the_plots_show_the_best_epoch_and_keep_it_until_it_is_written() {
    let dir = TestDir::new("train-plots-best");
    let (out, classes) = (dir.join("run"), ["a".to_string(), "b".to_string()]);
    let shows = |score: f32| {
        read_image(&out.join(plots::F1_CURVE_FILE)).unwrap() == plots::plot_f1_curve(&report(score), &classes)
    };
    assert!(plots::plot_f1_curve(&report(0.9), &classes) != plots::plot_f1_curve(&report(0.3), &classes));

    // A file in the place of the folder: nothing can be written, which is reported once.
    std::fs::write(&out, "in the way").unwrap();
    let mut p = RunPlots::new(out.clone(), &classes, Vec::new());
    let warned: Vec<_> = (1..=2).filter_map(|n| p.add(&epoch(n), (n == 1).then(|| report(0.3)))).collect();
    let end = p.finish();
    assert_eq!(warned.len() + usize::from(end.is_some()), 1, "{warned:?} {end:?}");

    // The same again, with the folder back before the end.
    let mut p = RunPlots::new(out.clone(), &classes, Vec::new());
    assert_eq!(p.add(&epoch(1), Some(report(0.3))), None);
    assert!(p.settle(true).is_some());
    assert_eq!((p.add(&epoch(2), None), p.settle(true)), (None, None), "reported once");
    std::fs::remove_file(&out).unwrap();
    std::fs::create_dir(&out).unwrap();
    assert_eq!(p.finish(), None);
    assert!(shows(0.3));

    // A better epoch replaces the plots and a worse one leaves them.
    let mut p = RunPlots::new(out.clone(), &classes, Vec::new());
    p.add(&epoch(1), Some(report(0.3)));
    p.add(&epoch(2), Some(report(0.9)));
    p.add(&epoch(3), None);
    assert_eq!(p.finish(), None);
    assert!(shows(0.9));
    assert!(read_image(&out.join(plots::RESULTS_FILE)).unwrap() == results(&[1, 2, 3].map(epoch)));
}

/// In a process with one Rayon worker, because the size of the pool is fixed once it is used.
#[test]
fn a_run_on_the_only_rayon_worker_can_wait_for_its_plots() {
    const CHILD: &str = "FOLO_TEST_ONE_RAYON_WORKER";
    if std::env::var_os(CHILD).is_none() {
        let (_, module) = module_path!().split_once("::").unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("{module}::a_run_on_the_only_rayon_worker_can_wait_for_its_plots")])
            .envs([(CHILD, "1"), ("RAYON_NUM_THREADS", "1")])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
        return;
    }
    let dir = TestDir::new("train-plots-one-worker");
    let mut p = RunPlots::new(dir.to_path_buf(), &["a".into(), "b".into()], Vec::new());
    let (send, ended) = std::sync::mpsc::channel();
    rayon::spawn(move || {
        assert_eq!(rayon::current_num_threads(), 1);
        p.add(&epoch(1), Some(report(0.5)));
        send.send(p.finish()).unwrap();
    });
    assert_eq!(ended.recv_timeout(std::time::Duration::from_secs(60)), Ok(None));
    assert_eq!(files(&dir).len(), 5);
}

#[test]
fn an_input_becomes_the_image_it_was_made_of() {
    // Two images of 16 by 11 pixels with every byte value.
    let (w, h) = (16, 11);
    let pixels: Vec<u8> = (0..2 * 3 * h * w).map(|i| (i * 7 % 256) as u8).collect();
    let check = |device: Device, dtype| {
        let x = pixels.iter().map(|v| f32::from(*v) / 255.0).collect::<Vec<_>>();
        let x =
            Tensor::from_vec(x, [2, 3, h, w]).unwrap().to_dtype(dtype).unwrap().to_device(device).unwrap();
        for (i, px) in pixels.chunks_exact(3 * h * w).enumerate() {
            assert!(input_image(&x, i).unwrap() == image_of(px, w, h), "{device} {dtype:?} {i}");
        }
    };
    check(Device::Cpu, DType::F32);
    check(Device::Cpu, DType::F16);
    if let Some(gpu) = gpu_device_or_skip() {
        check(gpu, DType::F32);
    }
}
