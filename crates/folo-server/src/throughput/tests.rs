//! Unit tests of the throughput table and estimates.

use super::*;
use folo_api::{Confidence, ThroughputSource};
use folo_test_support::TestDir;

fn gpu() -> DeviceId {
    DeviceId { device: "gpu:0".into(), device_name: "NVIDIA GeForce RTX 4080 SUPER".into() }
}

fn series(values: &[f64]) -> Series {
    let mut s = Series::default();
    values.iter().for_each(|&v| s.push(v));
    s
}

fn record(arch: Arch, imgsz: u32, amp: bool, mosaic: &[f64], close: &[f64], val: &[f64]) -> TrainRecord {
    TrainRecord {
        key: TrainKey { device: gpu(), arch, imgsz, batch: 16, amp },
        mosaic: series(mosaic),
        close_mosaic: series(close),
        val: series(val),
        startup: series(&[4.0]),
        peak_vram_bytes: Some(3_000_000_000),
        probes: 0,
        updated: "2026-11-08T06:00:00Z".into(),
    }
}

fn input(arch: Arch, imgsz: u32, amp: bool) -> EstimateInput {
    EstimateInput {
        device: gpu(),
        arch,
        imgsz,
        amp,
        batch: 16,
        epochs: 100,
        mosaic: true,
        close_mosaic_epochs: 10,
        train_images: 8000,
        val_images: 1000,
    }
}

#[test]
fn series_median_and_spread() {
    let s = series(&[3.0, 1.0, 2.0, f64::NAN, -1.0, 4.0]);
    assert_eq!((s.count, s.median(), s.spread()), (4, Some(2.5), Some((1.0, 4.0))));
    let s = series(&(1..=40).map(f64::from).collect::<Vec<_>>());
    assert_eq!(
        (s.values.len(), s.count, s.spread(), s.median()),
        (WINDOW, 40, Some((12.0, 37.0)), Some(24.5))
    );
}

#[test]
fn estimate_matches_a_hand_computed_case() {
    let rec = record(Arch::N, 640, false, &[190.0, 200.0, 210.0], &[250.0; 3], &[500.0; 3]);
    let e = estimate(&[rec], &input(Arch::N, 640, false));
    assert_eq!(e.phases.len(), 2);
    assert_eq!(
        (e.phases[0].phase, e.phases[0].epochs, e.phases[0].epoch_s, e.phases[0].train_s, e.phases[0].val_s),
        (PhaseKind::Mosaic, 90, 42.0, 40.0, 2.0)
    );
    assert_eq!(
        (e.phases[1].phase, e.phases[1].epochs, e.phases[1].epoch_s),
        (PhaseKind::CloseMosaic, 10, 34.0)
    );
    assert_eq!((e.est_total_s, e.est_epoch_s, e.batches_per_epoch), (4124.0, 41.2, 500));
    assert_eq!(
        (e.source, e.val_source, e.confidence, e.basis.exact),
        (ThroughputSource::Measured, ThroughputSource::Measured, Confidence::High, true)
    );
    assert_eq!((e.est_total_s_low, e.est_total_s_high), (r1(4124.0 * 0.9), r1(4124.0 * 1.1)));
    assert_eq!(
        (e.est_peak_vram_bytes, e.vram_source),
        (Some(3_000_000_000), Some(ThroughputSource::Measured))
    );
}

#[test]
fn no_mosaic_trains_every_epoch_at_the_close_mosaic_rate() {
    let rec = record(Arch::N, 640, false, &[200.0; 3], &[250.0; 3], &[500.0; 3]);
    let e = estimate(&[rec], &EstimateInput { mosaic: false, ..input(Arch::N, 640, false) });
    assert_eq!(
        (e.phases.len(), e.phases[0].phase, e.phases[0].epochs, e.est_total_s),
        (1, PhaseKind::CloseMosaic, 100, 4.0 + 100.0 * 34.0)
    );
}

#[test]
fn without_measurements_the_estimate_is_the_labelled_reference() {
    let e = estimate(&[], &input(Arch::N, 640, false));
    assert_eq!(
        (e.source, e.val_source, e.confidence, e.vram_source),
        (
            ThroughputSource::Reference,
            ThroughputSource::Reference,
            Confidence::Low,
            Some(ThroughputSource::Reference)
        )
    );
    assert!(e.basis.note.contains("docs/BENCHMARKS.md"), "{}", e.basis.note);
    assert!((e.phases[0].epoch_s - (8000.0 / 208.0 + 1000.0 / 275.0)).abs() < 0.06);
    let near = |a: f64, b: f64| (a - b).abs() <= 0.2;
    assert!(near(e.est_total_s_low, e.est_total_s * 0.7) && near(e.est_total_s_high, e.est_total_s * 1.6));
    let mib = e.est_peak_vram_bytes.unwrap() as f64 / (1u64 << 20) as f64;
    assert!((mib - 3474.0).abs() < 2.0, "{mib}");
    let other = DeviceId { device: "gpu:0".into(), device_name: "AMD Radeon RX 7900 XTX".into() };
    let e2 = estimate(&[], &EstimateInput { device: other, ..input(Arch::N, 640, false) });
    assert_eq!(e2.est_total_s, e.est_total_s);
    assert!(
        near(e2.est_total_s_high, e.est_total_s * 3.0)
            && e2.basis.note.contains("not measured on this device")
    );
}

#[test]
fn a_nearby_measurement_is_carried_by_the_reference_shape() {
    let rec = record(Arch::N, 640, false, &[416.0; 5], &[], &[]);
    let e = estimate(std::slice::from_ref(&rec), &input(Arch::N, 320, false));
    assert_eq!(
        (e.source, e.confidence, e.basis.exact, e.basis.arch, e.basis.imgsz, e.val_source),
        (ThroughputSource::Measured, Confidence::Medium, false, Arch::N, 640, ThroughputSource::Reference)
    );
    assert_eq!(
        (e.phases[0].train_imgs_per_s, e.phases[1].train_imgs_per_s),
        (880.0, r1(416.0 * 470.0 / 208.0))
    );

    let e = estimate(std::slice::from_ref(&rec), &input(Arch::N, 640, true));
    assert_eq!(
        (e.source, e.confidence, e.phases[0].train_imgs_per_s),
        (ThroughputSource::Measured, Confidence::Low, r1(416.0 * 258.0 / 208.0))
    );

    let e = estimate(std::slice::from_ref(&rec), &EstimateInput { batch: 8, ..input(Arch::N, 640, false) });
    assert_eq!(
        (e.source, e.confidence, e.basis.exact, e.basis.batch, e.phases[0].train_imgs_per_s),
        (ThroughputSource::Measured, Confidence::Medium, false, 16, 416.0)
    );
    let want = 3e9 * reference::memory(Arch::N, 640, 8, false) as f64
        / reference::memory(Arch::N, 640, 16, false) as f64;
    assert_eq!((e.est_peak_vram_bytes, e.vram_source), (Some(want as u64), Some(ThroughputSource::Measured)));

    let mut other_dev = rec;
    other_dev.key.device.device = "cpu".into();
    assert_eq!(estimate(&[other_dev], &input(Arch::N, 640, false)).source, ThroughputSource::Reference);
}

#[test]
fn slowdown_is_continuous_and_monotonic() {
    let (mut last_s, mut last_g) = (0.0, 0.0);
    for i in 1..400 {
        let q = i as f64 / 20.0;
        let (s, g) = (slowdown(q), latency_growth(q));
        assert!(s > last_s && g > last_g, "{q}");
        (last_s, last_g) = (s, g);
    }
    assert!((slowdown(1.0) - 1.0).abs() < 1e-12);
    assert!((slowdown(4.0) - 4f64.powf(0.55)).abs() < 1e-12);
    assert!((slowdown(0.25) * 4f64.powf(0.55) - 1.0).abs() < 1e-12);
    assert!((latency_growth(1.0) - 1.0).abs() < 1e-12 && latency_growth(0.25) > 0.85);
}

#[test]
fn table_labels_references_and_lets_measured_rows_shadow_them() {
    let mut file = TableFile::default();
    file.training.push(record(Arch::N, 640, false, &[200.0; 3], &[], &[300.0; 3]));
    let cpu = DeviceId { device: "cpu".into(), device_name: "Some CPU".into() };
    let t = table(&file, &gpu(), &[gpu(), cpu]);
    let measured: Vec<_> = t.training.iter().filter(|r| r.source == ThroughputSource::Measured).collect();
    assert_eq!((measured.len(), measured[0].samples, measured[0].note.as_deref()), (1, 3, None));
    assert_eq!(
        t.training
            .iter()
            .filter(|r| r.device == "gpu:0" && r.arch == Arch::N && r.imgsz == 640 && !r.amp)
            .count(),
        1
    );
    assert_eq!((t.training.len(), t.inference.len()), (30, 30));
    for r in t.training.iter().filter(|r| r.source == ThroughputSource::Reference) {
        assert_eq!((r.samples, r.updated.as_ref()), (0, None));
        assert!(r.note.as_ref().is_some_and(|n| n.contains("docs/BENCHMARKS.md")));
    }

    let mut old = record(Arch::S, 640, false, &[100.0; 3], &[], &[]);
    old.key.device.device_name = "AMD Radeon RX 7900 XTX".into();
    file.training.push(old);
    let mut empty = record(Arch::M, 640, false, &[], &[], &[]);
    empty.peak_vram_bytes = None;
    file.training.push(empty);
    let t = table(&file, &gpu(), &[gpu()]);
    let s640: Vec<_> = t.training.iter().filter(|r| r.arch == Arch::S && r.imgsz == 640 && !r.amp).collect();
    assert_eq!(s640.len(), 2);
    assert!(s640.iter().any(|r| r.source == ThroughputSource::Reference && r.measured_on.contains("4080")));
    assert!(s640.iter().any(|r| r.source == ThroughputSource::Measured && r.measured_on.contains("7900")));
    let m640: Vec<_> = t.training.iter().filter(|r| r.arch == Arch::M && r.imgsz == 640 && !r.amp).collect();
    assert_eq!((m640.len(), m640[0].source), (1, ThroughputSource::Reference));
    assert!(t.inference.iter().all(|r| r.source == ThroughputSource::Reference));
}

#[test]
fn a_row_with_more_probes_than_samples_still_estimates() {
    let dir = TestDir::new("throughput-probes");
    let path = dir.join(FILE);
    let mut rec = record(Arch::N, 640, false, &[400.0; 3], &[], &[]);
    rec.probes = 5;
    std::fs::write(
        &path,
        serde_json::to_vec(&TableFile { training: vec![rec], ..Default::default() }).unwrap(),
    )
    .unwrap();
    let t = Throughput::open(path);
    assert_eq!(t.file().training[0].probes, 5);
    let e = t.estimate(&input(Arch::N, 640, false));
    assert_eq!(e.source, ThroughputSource::Measured);
    assert!(e.basis.note.contains("3 benchmark probes") && !e.basis.note.contains("epochs"));
}

#[test]
fn the_table_round_trips_through_its_file() {
    let dir = TestDir::new("throughput");
    let path = dir.join(FILE);
    let t = Throughput::open(path.clone());
    let key = TrainKey { device: gpu(), arch: Arch::S, imgsz: 640, batch: 8, amp: true };
    for (i, phase) in [PhaseKind::Mosaic, PhaseKind::Mosaic, PhaseKind::CloseMosaic].into_iter().enumerate() {
        t.record_train(TrainSample {
            key: key.clone(),
            phase,
            train_imgs_per_s: Some(150.0 + i as f64),
            val_imgs_per_s: Some(300.0),
            startup_s: (i == 0).then_some(5.0),
            peak_vram_bytes: Some(3_900_000_000 + i as u64),
            probe: i == 1,
        });
    }
    let ikey = InferKey {
        device: gpu(),
        arch: Arch::N,
        imgsz: 640,
        precision: InferPrecision::F16,
        tensor_cores: true,
    };
    t.record_infer(InferSample { key: ikey.clone(), total_ms: 6.0, inference_ms: 3.0 });
    t.record_infer(InferSample { key: ikey, total_ms: 8.0, inference_ms: 4.0 });
    assert!(Throughput::open(path.clone()).file().inference.is_empty());
    t.flush();
    let back = Throughput::open(path.clone()).file();
    assert_eq!(back, t.file());
    let r = &back.training[0];
    assert_eq!(
        (r.mosaic.count, r.close_mosaic.count, r.val.count, r.startup.count, r.probes, r.peak_vram_bytes),
        (2, 1, 3, 1, 1, Some(3_900_000_002))
    );
    let row = train_row(r);
    assert_eq!(
        (
            row.source,
            row.batch,
            row.measured_on.as_str(),
            row.imgs_per_s,
            row.mosaic.unwrap().imgs_per_s,
            row.samples
        ),
        (ThroughputSource::Measured, 8, "NVIDIA GeForce RTX 4080 SUPER", 150.5, 150.5, 3)
    );
    let irow = infer_row(&back.inference[0]);
    assert_eq!((irow.latency_ms, irow.samples, irow.inference_ms, irow.batch), (7.0, 2, Some(3.5), 1));
    std::fs::write(&path, b"{ not json").unwrap();
    assert_eq!(Throughput::open(path).file(), TableFile::default());
}
