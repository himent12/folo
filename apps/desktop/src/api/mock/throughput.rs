//! Speed: the throughput table (what the demo measured, and reference rows), benchmarks, and run estimates.

use crate::api::time;
use crate::api::*;

use super::{CPU_NAME, GPU_NAME, MOCK_NOW, MockBackend, REF_CPU, REF_GPU, REF_NOTE, ensure, err};

/// `(gflops_at_640, ref_train_imgs_per_s, ref_latency_ms)` for each FOLO scale.
fn arch_ref(arch: Arch) -> (f64, f64, f64) {
    match arch.as_str() {
        "folo-n" => (6.6, 420., 4.2),
        "folo-s" => (21.5, 260., 6.1),
        "folo-m" => (48.0, 140., 9.8),
        "folo-l" => (104.0, 80., 15.0),
        _ => (165.0, 52., 22.0),
    }
}

pub(super) fn reference_train(arch: Arch, imgsz: u32, amp: bool, cpu: bool) -> f64 {
    arch_ref(arch).1 * (640. / imgsz as f64).powi(2).min(3.6) * if amp { 1.15 } else { 1. }
        / if cpu { 25. } else { 1. }
}

pub(super) fn reference_latency(arch: Arch, imgsz: u32, f16: bool, cpu: bool) -> f64 {
    arch_ref(arch).2
        * (imgsz as f64 / 640.).powi(2).max(0.3)
        * if f16 { 0.7 } else { 1. }
        * if cpu { 12. } else { 1. }
}

fn train_row(
    dev: &str,
    on: &str,
    (arch, imgsz, batch, amp): (Arch, u32, u32, bool),
    imgs_per_s: f64,
    source: ThroughputSource,
) -> TrainThroughput {
    TrainThroughput {
        device: dev.into(),
        measured_on: on.into(),
        arch,
        imgsz,
        batch,
        amp,
        imgs_per_s,
        mosaic: None,
        close_mosaic: None,
        val: None,
        startup_s: None,
        peak_vram_bytes: None,
        source,
        samples: 0,
        probes: 0,
        updated: None,
        note: (source == ThroughputSource::Reference).then(|| REF_NOTE.into()),
    }
}

fn infer_row(
    dev: &str,
    on: &str,
    (arch, imgsz, f16): (Arch, u32, bool),
    latency: f64,
    source: ThroughputSource,
) -> InferThroughput {
    InferThroughput {
        device: dev.into(),
        measured_on: on.into(),
        arch,
        imgsz,
        batch: 1,
        precision: if f16 { InferPrecision::F16 } else { InferPrecision::F32 },
        tensor_cores: f16,
        latency_ms: latency,
        latency_ms_low: latency * 0.9,
        latency_ms_high: latency * 1.2,
        inference_ms: Some(latency * 0.8),
        imgs_per_s: 1000. / latency,
        source,
        samples: 0,
        updated: None,
        note: (source == ThroughputSource::Reference).then(|| REF_NOTE.into()),
    }
}

pub(super) fn mock_measured() -> (Vec<TrainThroughput>, Vec<InferThroughput>) {
    let at = |hrs: f64| Some(time::format(MOCK_NOW - (hrs * 3600.) as i64));
    let training = [
        (Arch::N, 640, 16, false, 431.8, 37, 0, 4.0),
        (Arch::S, 640, 32, false, 247.3, 118, 0, 9.0),
        (Arch::N, 320, 16, true, 1392.0, 1, 1, 26.0),
    ]
    .into_iter()
    .map(|(a, sz, b, amp, rate, samples, probes, hrs)| TrainThroughput {
        samples,
        probes,
        updated: at(hrs),
        ..train_row("gpu:0", GPU_NAME, (a, sz, b, amp), rate, ThroughputSource::Measured)
    })
    .collect();
    let inference = vec![InferThroughput {
        samples: 54,
        updated: at(2.0),
        ..infer_row("gpu:0", GPU_NAME, (Arch::N, 640, false), 4.6, ThroughputSource::Measured)
    }];
    (training, inference)
}

pub(super) fn with_reference(
    mut training: Vec<TrainThroughput>,
    mut inference: Vec<InferThroughput>,
) -> ThroughputTable {
    training.sort_by(|a, b| b.updated.cmp(&a.updated));
    inference.sort_by(|a, b| b.updated.cmp(&a.updated));
    let (mut ref_t, mut ref_i) = (Vec::new(), Vec::new());
    for (dev, cpu) in [("gpu:0", false), ("cpu", true)] {
        let (on, here) = if cpu { (REF_CPU, CPU_NAME) } else { (REF_GPU, GPU_NAME) };
        for arch in Arch::ALL {
            for sz in [640, 320] {
                for amp in [false, true] {
                    if cpu && amp {
                        continue;
                    }
                    if !training.iter().any(|t| {
                        (t.device.as_str(), t.measured_on.as_str(), t.arch, t.imgsz, t.batch, t.amp)
                            == (dev, here, arch, sz, 16, amp)
                    }) {
                        let r = reference_train(arch, sz, amp, cpu);
                        ref_t.push(train_row(dev, on, (arch, sz, 16, amp), r, ThroughputSource::Reference));
                    }
                    let prec = if amp { InferPrecision::F16 } else { InferPrecision::F32 };
                    if !inference.iter().any(|i| {
                        (i.device.as_str(), i.measured_on.as_str(), i.arch, i.imgsz, i.precision)
                            == (dev, here, arch, sz, prec)
                    }) {
                        let l = reference_latency(arch, sz, amp, cpu);
                        ref_i.push(infer_row(dev, on, (arch, sz, amp), l, ThroughputSource::Reference));
                    }
                }
            }
        }
    }
    training.extend(ref_t);
    inference.extend(ref_i);
    ThroughputTable { device: "gpu:0".into(), device_name: GPU_NAME.into(), training, inference }
}

impl MockBackend {
    pub(super) fn benchmark_for(&self, req: &BenchmarkRequest) -> ApiResult<BenchmarkReport> {
        self.check()?;
        let busy = self.runs().unwrap_or_default().into_iter().any(|r| {
            !self.fixture_runs.contains(&r.id) && matches!(r.status, RunStatus::Queued | RunStatus::Running)
        });
        ensure!(
            !busy,
            err("run_active", "A run is queued or training").with_hint("Measure when the queue is empty.")
        );
        ensure!(
            req.imgsz.is_multiple_of(32)
                && (64..=1280).contains(&req.imgsz)
                && (1..=64).contains(&req.batch)
                && req.budget_s.is_finite()
                && (1.0..=10.0).contains(&req.budget_s),
            err("invalid_body", "imgsz must be a multiple of 32 in 64..=1280, batch 1..=64, budget_s 1..=10")
        );
        let r = reference_train(req.arch, req.imgsz, req.amp, false) * 0.97;
        let lat = reference_latency(req.arch, req.imgsz, req.amp, false) * 1.04;
        let now = time::format(self.sim_now());
        let mut m = self.measured.lock().unwrap();
        let key_t = ("gpu:0", req.arch, req.imgsz, req.batch, req.amp);
        let train =
            match m.0.iter().position(|t| (t.device.as_str(), t.arch, t.imgsz, t.batch, t.amp) == key_t) {
                Some(i) => {
                    let mut t = m.0.remove(i);
                    t.imgs_per_s = (t.imgs_per_s * t.samples as f64 + r) / (t.samples + 1) as f64;
                    (t.samples, t.probes, t.updated) = (t.samples + 1, t.probes + 1, Some(now.clone()));
                    t
                }
                None => TrainThroughput {
                    samples: 1,
                    probes: 1,
                    updated: Some(now.clone()),
                    ..train_row(
                        "gpu:0",
                        GPU_NAME,
                        (req.arch, req.imgsz, req.batch, req.amp),
                        r,
                        ThroughputSource::Measured,
                    )
                },
            };
        m.0.insert(0, train.clone());
        let predictions = (req.budget_s * 0.4 * 1000. / lat).round() as u64;
        let prec = if req.amp { InferPrecision::F16 } else { InferPrecision::F32 };
        let infer = match m.1.iter().position(|i| {
            (i.device.as_str(), i.arch, i.imgsz, i.precision) == ("gpu:0", req.arch, req.imgsz, prec)
        }) {
            Some(i) => {
                let mut row = m.1.remove(i);
                let n = row.samples as f64;
                row.latency_ms = (row.latency_ms * n + lat * predictions as f64) / (n + predictions as f64);
                row.imgs_per_s = 1000. / row.latency_ms;
                (row.samples, row.updated) = (row.samples + predictions, Some(now));
                row
            }
            None => InferThroughput {
                samples: predictions,
                updated: Some(now),
                ..infer_row(
                    "gpu:0",
                    GPU_NAME,
                    (req.arch, req.imgsz, req.amp),
                    lat,
                    ThroughputSource::Measured,
                )
            },
        };
        m.1.insert(0, infer.clone());
        Ok(BenchmarkReport {
            device: "gpu:0".into(),
            device_name: GPU_NAME.into(),
            train_imgs_per_s: r,
            train_batches: (r * req.budget_s * 0.42 / req.batch as f64).round() as u64,
            latency_ms: lat,
            predictions,
            elapsed_s: req.budget_s + 4.0,
            training: train,
            inference: infer,
        })
    }

    pub(super) fn estimate_for(
        &self,
        config: &TrainConfig,
        arch_override: Option<&str>,
    ) -> ApiResult<RunEstimate> {
        self.check()?;
        let model_arch = self.check_arch_cloud(config, arch_override)?;
        let ds = self
            .datasets
            .iter()
            .find(|d| d.ds.id == config.dataset_id)
            .ok_or_else(|| err("dataset_not_found", "No such dataset"))?;
        let (train, val) =
            (ds.ds.splits.train, if ds.ds.splits.val > 0 { ds.ds.splits.val } else { ds.ds.splits.train });
        let cpu = config.device == "cpu";
        let (mut secs, mut vram_gib) = crate::overlays::estimate_arch(
            model_arch,
            config.epochs as f32,
            config.batch,
            config.imgsz,
            train as u32,
        );
        if cpu {
            secs *= 25.;
        }
        if config.amp {
            vram_gib *= 0.58;
        }
        let epochs = config.epochs.max(1);
        let close =
            if config.augment.mosaic <= 0. { epochs } else { config.augment.close_mosaic.min(epochs / 2) };
        let startup = 6.0;
        let offer =
            config.compute.as_ref().map(|c| self.compute_offer(c, config).map(|(_, o)| o)).transpose()?;
        let (device, here) = match &offer {
            Some(o) => ("cloud", o.gpu.as_str()),
            None if cpu => ("cpu", CPU_NAME),
            None => ("gpu:0", GPU_NAME),
        };
        let rows: Vec<TrainThroughput> = if model_arch.is_v2() {
            Vec::new()
        } else {
            self.measured
                .lock()
                .unwrap()
                .0
                .iter()
                .filter(|t| t.device == device && t.measured_on == here)
                .cloned()
                .collect()
        };
        let compute = |arch: Arch, sz: u32| arch_ref(arch).0 * (sz as f64 / 640.).powi(2);
        let want = compute(config.arch, config.imgsz);
        let exact = rows.iter().find(|t| {
            (t.arch, t.imgsz, t.batch, t.amp) == (config.arch, config.imgsz, config.batch, config.amp)
        });
        let nearest = exact.or_else(|| {
            rows.iter().min_by(|a, b| {
                let key = |t: &TrainThroughput| {
                    (
                        t.amp != config.amp,
                        (compute(t.arch, t.imgsz) / want).ln().abs(),
                        (t.batch.max(1) as f64 / config.batch.max(1) as f64).ln().abs(),
                    )
                };
                let (ka, kb) = (key(a), key(b));
                ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1)).then(ka.2.total_cmp(&kb.2))
            })
        });
        let exact = exact.is_some();
        let measured = nearest.map(|m| {
            let carried = if exact {
                m.imgs_per_s
            } else {
                m.imgs_per_s * reference_train(config.arch, config.imgsz, config.amp, cpu)
                    / reference_train(m.arch, m.imgsz, m.amp, cpu)
            };
            let near = m.amp == config.amp && (compute(m.arch, m.imgsz) / want).ln().abs() <= 4f64.ln();
            (m.clone(), carried, near)
        });
        let ref_epoch_s = secs / epochs as f64;
        let val_s = ref_epoch_s * 0.08;
        let (rate, train_s) = match &measured {
            Some((_, r, _)) => (*r, train as f64 / r.max(1e-6)),
            None => (train as f64 / (ref_epoch_s * 0.92), ref_epoch_s * 0.92),
        };
        let (epoch_s, total_s) = (train_s + val_s, (train_s + val_s) * epochs as f64 + startup);
        let phases = [(PhaseKind::Mosaic, epochs - close), (PhaseKind::CloseMosaic, close)]
            .into_iter()
            .filter(|(_, n)| *n > 0)
            .map(|(phase, epochs)| EstimatePhase {
                phase,
                epochs,
                train_imgs_per_s: rate,
                train_s,
                val_s,
                epoch_s,
            })
            .collect();
        let (source, confidence, lo, hi) = match &measured {
            Some((m, _, _)) if exact && m.samples >= 3 => {
                (ThroughputSource::Measured, Confidence::High, 0.9, 1.1)
            }
            Some(_) if exact => (ThroughputSource::Measured, Confidence::Medium, 0.8, 1.3),
            Some((_, _, true)) => (ThroughputSource::Measured, Confidence::Medium, 0.75, 1.4),
            Some(_) => (ThroughputSource::Measured, Confidence::Low, 0.6, 1.8),
            None if (if cpu { REF_CPU } else { REF_GPU }) == here => {
                (ThroughputSource::Reference, Confidence::Low, 0.7, 1.6)
            }
            None => (ThroughputSource::Reference, Confidence::Low, 0.4, 3.0),
        };
        let basis = match &measured {
            Some((m, _, _)) => {
                let note = if exact {
                    let unit = if m.samples == 1 { "sample" } else { "samples" };
                    format!("Measured on this machine at these settings ({} {unit}).", m.samples)
                } else {
                    let amp = if m.amp { " (mixed precision)" } else { "" };
                    format!(
                        "Carried from {} at {} px, batch {}{amp} measured on this machine, by the reference's ratio.",
                        m.arch.as_str(),
                        m.imgsz,
                        m.batch
                    )
                };
                EstimateBasis {
                    source,
                    arch: m.arch,
                    imgsz: m.imgsz,
                    batch: m.batch,
                    amp: m.amp,
                    measured_on: m.measured_on.clone(),
                    samples: m.samples,
                    updated: m.updated.clone(),
                    exact,
                    note,
                }
            }
            None => EstimateBasis {
                source,
                arch: config.arch,
                imgsz: 640,
                batch: 16,
                amp: false,
                measured_on: if cpu { REF_CPU } else { REF_GPU }.into(),
                samples: 0,
                updated: None,
                exact: false,
                note: match &offer {
                    Some(o) => format!(
                        "Reference rates of FOLO's reference machine ({}), scaled to this config; the {} may be faster or slower.",
                        crate::ui::short_gpu(REF_GPU),
                        o.gpu
                    ),
                    None => "Reference rates for this architecture at 640 px and batch 16, scaled to this config; nothing has been measured at these settings on this machine.".into(),
                },
            },
        };
        let cost = offer.as_ref().zip(config.compute.as_ref()).and_then(|(o, c)| {
            let price = o.price_per_hour?;
            let usd = |s: f64| price * s / 3600.;
            Some(CostEstimate {
                price_per_hour: price,
                est_usd: usd(total_s),
                est_usd_low: usd(total_s * lo),
                est_usd_high: usd(total_s * hi),
                max_usd: price * c.max_hours as f64,
            })
        });
        Ok(RunEstimate {
            device: device.into(),
            device_name: here.to_string(),
            train_images: train,
            val_images: val,
            batches_per_epoch: train.div_ceil(config.batch.max(1) as u64),
            epochs,
            phases,
            val_imgs_per_s: val as f64 / val_s.max(1e-6),
            startup_s: startup,
            est_epoch_s: epoch_s,
            est_total_s: total_s,
            est_total_s_low: total_s * lo,
            est_total_s_high: total_s * hi,
            source,
            confidence,
            basis,
            val_source: ThroughputSource::Reference,
            est_peak_vram_bytes: (!cpu).then_some((vram_gib as f64 * (1u64 << 30) as f64) as u64),
            vram_source: (!cpu).then_some(ThroughputSource::Reference),
            close_mosaic: close,
            cli: Some(self.cli_for(config, arch_override).cli),
            cost,
        })
    }
}
