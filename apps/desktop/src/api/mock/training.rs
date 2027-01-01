//! Simulated training curves, logs, resolved configs, throughput tables, benchmarks, and run estimates.

use std::time::Instant;

use crate::api::time;
use crate::api::*;
use crate::arch::ModelArch;
use crate::synth::{Rng, hash};

use super::cloud::{COLLECT_S, CloudSim};
use super::{
    CPU_DEVICE, CPU_NAME, GPU_DEVICE, GPU_NAME, LIVE_ID, MOCK_NOW, MockBackend, REF_CPU, REF_GPU, REF_NOTE,
    STEP_DT, ensure, err, log_line,
};

#[derive(Clone)]
pub(super) struct Curve {
    pub(super) seed: u64,
    pub(super) epochs: u32,
    pub(super) spe: u64,
    pub(super) lr0: f32,
    pub(super) batch: u32,
    pub(super) map_max: f32,
    pub(super) ips: f32,
    pub(super) classes: u32,
    pub(super) close_mosaic: u32,
}

impl Curve {
    pub(super) fn new(
        seed: u64,
        c: &TrainConfig,
        spe: u64,
        lr0: f32,
        map_max: f32,
        ips: f32,
        classes: u32,
    ) -> Self {
        Self {
            seed,
            epochs: c.epochs,
            spe,
            lr0,
            batch: c.batch,
            map_max,
            ips,
            classes,
            close_mosaic: c.augment.close_mosaic,
        }
    }

    fn noise(&self, i: u64, k: u64) -> f32 {
        Rng::new(self.seed ^ i.wrapping_mul(0x2545_F491) ^ k).normal()
    }

    fn lr(&self, frac: f32) -> f32 {
        if frac < 3.0 {
            self.lr0 * (0.1 + 0.9 * frac / 3.0)
        } else {
            self.lr0 * (1.0 - 0.99 * ((frac - 3.0) / (self.epochs as f32 - 3.0)).clamp(0.0, 1.0))
        }
    }

    fn loss_at(&self, frac: f32) -> Loss {
        let e = self.epochs as f32;
        let k = 1.0 - 0.1 * (frac - (e - self.close_mosaic as f32)).clamp(0.0, 1.0);
        let box_ = (0.92 + 1.38 * (-frac / (e * 0.2)).exp()) * k;
        let cls = (0.40 + 2.7 * (-frac / (e * 0.1)).exp()) * k;
        let dfl = (0.86 + 0.58 * (-frac / (e * 0.24)).exp()) * k;
        Loss { box_, cls, dfl, total: box_ + cls + dfl }
    }

    pub(super) fn step(&self, i: u64) -> Step {
        let frac = i as f32 / self.spe as f32;
        let base = self.loss_at(frac);
        let j = |k| 1.0 + 0.045 * self.noise(i, k);
        let (box_, cls, dfl) = (base.box_ * j(1), base.cls * j(2), base.dfl * j(3));
        Step {
            epoch: ((i.max(1) - 1) / self.spe + 1) as u32,
            step: i,
            lr: self.lr(frac),
            loss: Loss { box_, cls, dfl, total: box_ + cls + dfl },
            imgs_per_s: self.ips * (1.0 + 0.025 * self.noise(i, 4)),
            eta_s: (self.epochs as u64 * self.spe).saturating_sub(i) as f64 * STEP_DT,
            steps_per_epoch: self.spe,
            epochs: self.epochs,
        }
    }

    pub(super) fn quality(&self, epoch: u32) -> f32 {
        let (e, n, cm) = (epoch as f32, self.epochs as f32, self.close_mosaic as f32);
        let closing = if cm == 0.0 { 0.0 } else { (e - (n - cm)).clamp(0.0, cm) / cm };
        ((1.0 - (-e / (n * 0.17)).exp()) * (1.0 + 0.012 * self.noise(epoch as u64, 9)) + 0.025 * closing)
            .min(1.02)
    }

    pub(super) fn epoch(&self, epoch: u32) -> Epoch {
        let q = self.quality(epoch);
        let m = (self.map_max * q).clamp(0.0, 0.99);
        let (map50, denom) = ((m * 1.22 + 0.05 * (1.0 - m)).min(0.985), self.map_max.max(0.01));
        let per_class = (0..self.classes)
            .map(|c| {
                let d = 1.0 + 0.09 * Rng::new(self.seed ^ c as u64).normal() - 0.03 * c as f32;
                let cm = (m * d * (1.0 + 0.02 * self.noise(epoch as u64, 40 + c as u64))).clamp(0.0, 0.99);
                ClassMetrics {
                    class: c,
                    map50: (cm * 1.22 + 0.05 * (1.0 - cm)).min(0.99),
                    map50_95: cm,
                    precision: (0.42 + 0.56 * cm / denom * 0.93).min(0.99),
                    recall: (0.35 + 0.6 * cm / denom * 0.9).min(0.99),
                }
            })
            .collect();
        Epoch {
            epoch,
            train_loss: self.loss_at(epoch as f32 - 0.5),
            val: ValMetrics {
                map50,
                map50_95: m,
                precision: (0.42 + 0.52 * q).min(0.98),
                recall: (0.33 + 0.56 * q).min(0.97),
                per_class,
                best_f1_conf: Some(
                    ((0.12 + 0.35 * map50 + 0.02 * self.noise(epoch as u64, 22)).clamp(0.001, 0.999)
                        * 1000.0)
                        .round()
                        / 1000.0,
                ),
            },
            duration_s: (self.spe * self.batch as u64) as f64 / self.ips as f64 + 2.4,
        }
    }
}

pub(super) struct RunFixture {
    pub(super) run: Run,
    pub(super) curve: Curve,
    pub(super) live: Option<(u64, Instant)>,
    pub(super) step: u64,
    pub(super) logs: Vec<LogLine>,
    pub(super) cloud: Option<CloudSim>,
}

impl RunFixture {
    pub(super) fn new(
        id: String,
        config: TrainConfig,
        status: RunStatus,
        created: String,
        spe: u64,
        curve: Curve,
        dataset: Option<RunDataset>,
    ) -> Self {
        let device = if config.device == "cpu" { CPU_DEVICE } else { GPU_DEVICE }.into();
        let run = Run {
            id,
            name: config.name.clone(),
            status,
            created,
            started: None,
            finished: None,
            paused_s: None,
            epoch: 0,
            epochs: config.epochs,
            step: 0,
            steps_per_epoch: spe,
            eta_s: None,
            best: None,
            device,
            model_id: None,
            error: None,
            error_code: None,
            resolved: None,
            queue_position: None,
            cloud: None,
            dataset,
            config,
        };
        Self { run, curve, live: None, step: 0, logs: Vec::new(), cloud: None }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Clock {
    pub(super) frozen: bool,
    pub(super) started: Instant,
}

impl Clock {
    pub(super) fn now(&self) -> f64 {
        MOCK_NOW as f64 + if self.frozen { 0. } else { self.started.elapsed().as_secs_f64() }
    }
}

pub(super) fn epoch_line(e: u32, epochs: u32, ep: &Epoch) -> String {
    format!(
        "epoch {e}/{epochs} · mAP50-95 {:.3} · mAP50 {:.3} · {:.1} s",
        ep.val.map50_95, ep.val.map50, ep.duration_s
    )
}

pub(super) fn log_cloud_end(f: &mut RunFixture) {
    if let Some(now) = f.cloud.as_ref().map(|s| s.elapsed()) {
        log_cloud_end_at(f, now);
    }
}

pub(super) fn log_cloud_end_at(f: &mut RunFixture, now: f64) {
    let Some(sim) = &f.cloud else { return };
    if sim.ended.is_some_and(|(e, _)| e < sim.train_at()) {
        return;
    }
    let Some(done) = sim.trained_by(now) else { return };
    let lost = sim.lost_at.unwrap_or(f64::INFINITY);
    let mut lines = vec![(done, "cloud: the run ended on the worker; copying its weights")];
    if sim.base.instance_id.is_some() {
        lines.push((done + COLLECT_S, "cloud: terminating the instance"));
    }
    for (at, msg) in lines {
        if now >= at && at < lost && !f.logs.iter().any(|l| l.message == msg) {
            f.logs.push(log_line(sim.at(at), LogLevel::Info, msg));
        }
    }
}

pub(super) fn initial_logs(f: &RunFixture, arch: ModelArch, created: i64) -> Vec<LogLine> {
    use LogLevel::{Debug, Error, Info, Warn};
    let c = &f.run.config;
    let r = f.run.resolved.clone().unwrap_or_else(|| {
        let nc = f.run.dataset.as_ref().map_or(1, |d| d.classes.len().max(1));
        resolve(c, arch, f.run.steps_per_epoch * c.batch.max(1) as u64, nc)
    });
    let m = arch.train_params_f64() / 1e6;
    let params = if m < 10.0 { format!("{m:.2} M") } else { format!("{m:.1} M") };
    let opt = match r.optimizer {
        ResolvedOptimizer::Sgd => "SGD",
        ResolvedOptimizer::Adamw => "AdamW",
        ResolvedOptimizer::Musgd => "MuSGD",
        _ => "unknown",
    };
    let (a, auto, sched) = (
        arch.as_str(),
        if c.optimizer == Optimizer::Auto { " (auto)" } else { "" },
        if r.cos_lr { "cosine" } else { "linear" },
    );
    let mut logs = vec![
        (
            0,
            Info,
            format!(
                "folo train {a} on {} ({} epochs, batch {}, imgsz {})",
                c.dataset_id, c.epochs, c.batch, c.imgsz
            ),
        ),
        (1, Info, format!("device: {}", MockBackend::snapshot(f).device)),
        (2, Debug, "dataloader: 8 workers, prefetch 4 batches, mosaic 1.0".into()),
        (3, Info, format!("model: {a} · {params} params · fused BN off (training)")),
        (
            4,
            Info,
            format!(
                "optimizer: {opt}(lr={}, wd={}){auto}, {sched} schedule, warmup {} steps",
                r.lr0, r.weight_decay, r.warmup_iters
            ),
        ),
    ];
    if f.run.status == RunStatus::Failed {
        logs.push((40, Warn, "GPU memory at 97% after epoch 2 (15.5 / 16.0 GiB)".into()));
        logs.push((48, Error, f.run.error.clone().unwrap_or_default()));
    }
    if f.run.status == RunStatus::Stopped {
        logs.push((900, Warn, "stop requested; finishing current step".into()));
        logs.push((901, Info, "saved last checkpoint (epoch 37)".into()));
    }
    if f.run.id == LIVE_ID {
        logs.push((120, Warn, "label 'img_03417' has a box outside the image; clipped".into()));
    }
    let stamp = |entries: Vec<(i64, LogLevel, String)>, from: i64| {
        entries.into_iter().map(move |(dt, lvl, msg)| log_line(time::format(from + dt), lvl, msg))
    };
    let Some(sim) = &f.cloud else { return stamp(logs, created + 5).collect() };
    let ([provision, boot, _], train_at) = (sim.pre.map(|s| s as i64), sim.train_at() as i64);
    let pod = sim.instance(&f.run.id).and_then(|i| i.provider_ref).unwrap_or_default();
    let (size, unit) = crate::ui::bytes(sim.upload_bytes);
    let (offer, price) =
        (crate::ui::offer_line(&sim.base.offer), crate::ui::fmt_price(sim.base.offer.price_per_hour));
    let cloud = vec![
        (0, Info, format!("cloud: launching {offer} at {price}")),
        (provision, Info, format!("cloud: instance {pod} is up; waiting for its worker")),
        (provision + boot, Info, format!("cloud: worker ready; uploading the dataset ({size} {unit})")),
        (train_at, Info, "cloud: upload done; training on the instance".into()),
    ];
    let elapsed = sim.elapsed() as i64;
    let trained = if elapsed >= train_at { logs } else { Vec::new() };
    stamp(cloud.into_iter().filter(|(dt, _, _)| *dt <= elapsed).collect(), created)
        .chain(stamp(trained, created + train_at + 5))
        .collect()
}

/// The settings a run resolves to, as the trainer would (docs/MODEL.md §8.2, §8.4 and §11.5).
pub(super) fn resolve(
    config: &TrainConfig,
    model_arch: ModelArch,
    train_images: u64,
    classes: usize,
) -> ResolvedTrain {
    let (nbs, batch) = (64u32, config.batch.max(1));
    let accumulate = ((nbs as f64 / batch as f64).round() as u32).max(1);
    let spe = train_images.div_ceil(batch as u64).max(1).div_ceil(accumulate as u64);
    let (optimizer, lr0, momentum, warmup_bias_lr) = match config.optimizer {
        Optimizer::Sgd => (ResolvedOptimizer::Sgd, config.lr0 as f64, 0.937, 0.1),
        Optimizer::Adamw => (ResolvedOptimizer::Adamw, config.lr0 as f64, 0.937, 0.1),
        Optimizer::Musgd => (ResolvedOptimizer::Musgd, config.lr0 as f64, 0.937, 0.1),
        Optimizer::Auto | Optimizer::Unknown => {
            let a = folo_nn::optim::auto_optimizer(
                train_images as usize,
                batch as usize,
                nbs as usize,
                config.epochs as usize,
                classes,
            );
            let kind = match a.kind {
                folo_nn::optim::OptimKind::Sgd => ResolvedOptimizer::Sgd,
                folo_nn::optim::OptimKind::AdamW => ResolvedOptimizer::Adamw,
                folo_nn::optim::OptimKind::MuSgd => ResolvedOptimizer::Musgd,
            };
            let lr0 = if model_arch.is_v2() && config.weights.is_none() {
                folo_nn::optim::AUTO_V2_SCRATCH_LR0
            } else {
                a.lr0
            };
            (kind, lr0, a.momentum, a.warmup_bias_lr)
        }
    };
    let (ema_decay, ema_tau) = match config.weights {
        Some(_) => folo_nn::ema_for_run(config.epochs as u64 * spe, 0.25),
        None => (folo_nn::EMA_DECAY, folo_nn::EMA_TAU),
    };
    let musgd = (optimizer == ResolvedOptimizer::Musgd).then(|| {
        let w = if config.optimizer != Optimizer::Musgd && config.weights.is_none() {
            folo_nn::optim::AUTO_MUSGD_SCRATCH_WEIGHTS
        } else {
            folo_nn::optim::MuSgdWeights::default()
        };
        folo_api::ResolvedMusgd { muon: w.muon, sgd: w.sgd, cls_lr: folo_vision::train::MUSGD_CLS_LR_FACTOR }
    });
    let base_wd = if model_arch.is_v2() && optimizer != ResolvedOptimizer::Adamw {
        folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY
    } else {
        0.0005
    };
    ResolvedTrain {
        optimizer,
        lr0,
        lrf: 0.01,
        cos_lr: false,
        momentum,
        betas: (optimizer == ResolvedOptimizer::Adamw).then_some([momentum, 0.999]),
        weight_decay: base_wd * batch as f64 * accumulate as f64 / nbs as f64,
        batch,
        accumulate,
        nbs,
        optimizer_steps_per_epoch: spe,
        warmup_iters: folo_nn::warmup_iters_floor(3.0, config.epochs as u64, spe, 0),
        warmup_epochs: 3.0,
        warmup_momentum: 0.8,
        warmup_bias_lr,
        close_mosaic: Some(config.augment.close_mosaic.min(config.epochs / 2)),
        ema_decay: Some(ema_decay),
        ema_tau: Some(ema_tau),
        musgd,
    }
}

fn arch_ref(arch: Arch) -> (f64, f64, f64) {
    match arch.as_str() {
        "folo-n" => (6.6, 420., 4.2),
        "folo-s" => (21.5, 260., 6.1),
        "folo-m" => (48.0, 140., 9.8),
        "folo-l" => (104.0, 80., 15.0),
        _ => (165.0, 52., 22.0),
    }
}

fn reference_train(arch: Arch, imgsz: u32, amp: bool, cpu: bool) -> f64 {
    arch_ref(arch).1 * (640. / imgsz as f64).powi(2).min(3.6) * if amp { 1.15 } else { 1. }
        / if cpu { 25. } else { 1. }
}

fn reference_latency(arch: Arch, imgsz: u32, f16: bool, cpu: bool) -> f64 {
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
                        ref_t.push(train_row(
                            dev,
                            on,
                            (arch, sz, 16, amp),
                            reference_train(arch, sz, amp, cpu),
                            ThroughputSource::Reference,
                        ));
                    }
                    let prec = if amp { InferPrecision::F16 } else { InferPrecision::F32 };
                    if !inference.iter().any(|i| {
                        (i.device.as_str(), i.measured_on.as_str(), i.arch, i.imgsz, i.precision)
                            == (dev, here, arch, sz, prec)
                    }) {
                        ref_i.push(infer_row(
                            dev,
                            on,
                            (arch, sz, amp),
                            reference_latency(arch, sz, amp, cpu),
                            ThroughputSource::Reference,
                        ));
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
    fn check_arch_cloud(&self, config: &TrainConfig, arch_override: Option<&str>) -> ApiResult<ModelArch> {
        let arch = arch_override
            .and_then(ModelArch::parse)
            .or_else(|| ModelArch::parse(self.model_archs.lock().unwrap().get(config.weights.as_deref()?)?))
            .unwrap_or_else(|| ModelArch::v1(config.arch));
        ensure!(
            !(arch.is_v2() && config.compute.is_some()),
            err(
                "invalid_config",
                "folo2 architectures are not supported for cloud runs yet (train locally, or use folo-n..folo-x for cloud compute)"
            )
        );
        Ok(arch)
    }

    pub(super) fn create_run_inner(
        &self,
        config: TrainConfig,
        arch_override: Option<&str>,
        retries: Option<u32>,
    ) -> ApiResult<Run> {
        self.check()?;
        if let Some(n) = retries {
            ensure!(
                config.compute.is_some() && n <= crate::cloud::MAX_RETRIES,
                err("invalid_config", "max_preempt_retries requires cloud compute and a value from 0 to 20")
            );
        }
        let model_arch = self.check_arch_cloud(&config, arch_override)?;
        let ds = self.fixture(&config.dataset_id)?;
        let target = match &config.compute {
            Some(c) => {
                let (conn, offer) = self.compute_offer(c, &config)?;
                ensure!(
                    offer.availability != CloudAvailability::None,
                    err(
                        "cloud_refused",
                        format!("{} has no {} available right now", conn.name, crate::ui::offer_line(&offer))
                    )
                    .with_hint("Pick another GPU, or try again in a few minutes.")
                );
                Some((c.clone(), conn, offer))
            }
            None => None,
        };
        let mut runs = self.runs.lock().unwrap();
        let id = format!("run_{:04x}", hash(&format!("{}{}", config.name, runs.len())) & 0xFFFF);
        let spe = (ds.ds.splits.train / config.batch.max(1) as u64).max(1);
        let resolved = resolve(&config, model_arch, ds.ds.splits.train, ds.ds.classes.len());
        let curve =
            Curve::new(hash(&id), &config, spe, resolved.lr0 as f32, 0.66, 380.0, ds.ds.classes.len() as u32);
        let now = self.sim_now();
        let now_str = time::format(now);
        let rds = Some(RunDataset { name: ds.ds.name.clone(), classes: ds.ds.classes.clone() });
        let mut f = RunFixture::new(id.clone(), config, RunStatus::Running, now_str.clone(), spe, curve, rds);
        f.run.started = Some(now_str);
        f.run.resolved = target.is_none().then_some(resolved);
        if let Some((compute, conn, offer)) = target {
            let base =
                super::cloud::launch_state(&id, &compute, &conn.provider, offer, conn.provider != "remote");
            let mut sim = CloudSim::new(base, self.clock, self.clock.now(), f.run.epochs as u64 * spe);
            sim.upload_bytes = ds.ds.splits.total() * 180_000;
            sim.max_retries = retries.unwrap_or(crate::cloud::DEFAULT_RETRIES);
            f.cloud = Some(sim);
        } else if !self.frozen {
            f.live = Some((0, Instant::now()));
        }
        f.logs = initial_logs(&f, model_arch, if f.cloud.is_some() { now } else { now - 5 });
        let run = Self::snapshot(&f);
        runs.insert(0, f);
        drop(runs);
        if model_arch.is_v2() {
            self.run_archs.lock().unwrap().insert(id, model_arch.as_str().into());
        }
        Ok(run)
    }

    pub(super) fn cli_for(&self, c: &TrainConfig, arch_override: Option<&str>) -> CliCommand {
        let ds = self
            .datasets
            .iter()
            .find(|d| d.ds.id == c.dataset_id)
            .map_or(c.dataset_id.clone(), |d| d.ds.path.replace('\\', "/"));
        let (ep, b, sz) = (c.epochs.to_string(), c.batch.to_string(), c.imgsz.to_string());
        let arch = arch_override.unwrap_or_else(|| c.arch.as_str());
        let mut argv: Vec<String> = [
            "folo", "train", "--data", &ds, "--arch", arch, "--epochs", &ep, "--batch", &b, "--imgsz", &sz,
            "--device", &c.device,
        ]
        .into_iter()
        .map(Into::into)
        .collect();
        if c.amp {
            argv.push("--amp".into());
        }
        if c.head == Head::O2o {
            argv.extend(["--head".into(), "o2o".into()]);
        }
        let cli = argv
            .iter()
            .map(|a| if a.contains(' ') { format!("'{a}'") } else { a.clone() })
            .collect::<Vec<_>>()
            .join(" ");
        CliCommand { cli, argv, warning: None }
    }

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
            Some((m, _, _)) => EstimateBasis {
                source, arch: m.arch, imgsz: m.imgsz, batch: m.batch, amp: m.amp,
                measured_on: m.measured_on.clone(), samples: m.samples, updated: m.updated.clone(), exact,
                note: if exact {
                    format!("Measured on this machine at these settings ({} {}).", m.samples, if m.samples == 1 { "sample" } else { "samples" })
                } else {
                    format!(
                        "Carried from {} at {} px, batch {}{} measured on this machine, by the reference's ratio.",
                        m.arch.as_str(), m.imgsz, m.batch, if m.amp { " (mixed precision)" } else { "" }
                    )
                },
            },
            None => EstimateBasis {
                source, arch: config.arch, imgsz: 640, batch: 16, amp: false,
                measured_on: if cpu { REF_CPU } else { REF_GPU }.into(), samples: 0, updated: None, exact: false,
                note: match &offer {
                    Some(o) => format!(
                        "Reference rates of FOLO's reference machine ({}), scaled to this config; the {} may be faster or slower.",
                        crate::ui::short_gpu(REF_GPU), o.gpu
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
