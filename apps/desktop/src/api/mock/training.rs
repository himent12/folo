//! Simulated training: learning curves, the demo clock, run logs, resolved settings, and CLI commands.

use std::time::Instant;

use crate::api::time;
use crate::api::*;
use crate::arch::ModelArch;
use crate::synth::{Rng, hash};

use super::cloud::{COLLECT_S, CloudSim};
use super::{CPU_DEVICE, GPU_DEVICE, LIVE_ID, MOCK_NOW, MockBackend, STEP_DT, ensure, err, log_line};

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
                best_f1_conf: Some(best_f1_conf(map50, self.noise(epoch as u64, 22))),
            },
            duration_s: (self.spe * self.batch as u64) as f64 / self.ips as f64 + 2.4,
        }
    }
}

pub(super) fn best_f1_conf(map50: f32, jitter: f32) -> f32 {
    ((0.12 + 0.35 * map50 + 0.02 * jitter).clamp(0.001, 0.999) * 1000.0).round() / 1000.0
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
        // The engine's own rule (docs/MODEL.md §8.2 & §11.5); the real server refuses an unknown optimizer.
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
    // MuSGD's step weights: `auto` from scratch takes rule 5+'s, anything else the configured default.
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

impl MockBackend {
    pub(super) fn check_arch_cloud(
        &self,
        config: &TrainConfig,
        arch_override: Option<&str>,
    ) -> ApiResult<ModelArch> {
        let arch = arch_override
            .and_then(ModelArch::parse)
            .or_else(|| {
                let wid = config.weights.as_deref()?;
                ModelArch::parse(self.model_archs.lock().unwrap().get(wid)?)
            })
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
    ) -> ApiResult<Run> {
        self.check()?;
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
                super::cloud::launch_state(&id, &compute, &conn.provider, offer, conn.provider == "runpod");
            let mut sim = CloudSim::new(base, self.clock, self.clock.now(), f.run.epochs as u64 * spe);
            sim.upload_bytes = ds.ds.splits.total() * 180_000;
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
        CliCommand { cli, argv }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::ModelArch;

    #[test]
    fn resolve_matches_v2_rule6_and_cautious_wd_defaults() {
        let mut cfg: TrainConfig =
            serde_json::from_value(serde_json::json!({ "dataset_id": "ds_8f2c", "batch": 8, "epochs": 30 }))
                .unwrap();

        let v1 = resolve(&cfg, ModelArch::v1(Arch::N), 1000, 3);
        assert_eq!(v1.optimizer, ResolvedOptimizer::Musgd);
        assert!((v1.lr0 - 0.01).abs() < 1e-12);
        assert!((v1.weight_decay - 0.0005).abs() < 1e-12);

        let v2_scratch = resolve(&cfg, ModelArch::v2(Arch::N), 1000, 3);
        assert_eq!(v2_scratch.optimizer, ResolvedOptimizer::Musgd);
        assert!((v2_scratch.lr0 - folo_nn::optim::AUTO_V2_SCRATCH_LR0).abs() < 1e-12);
        assert!((v2_scratch.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
        let ms = v2_scratch.musgd.unwrap();
        assert_eq!((ms.muon, ms.sgd), (0.5, 0.5));

        cfg.weights = Some("m_7c12".into());
        let v2_transfer = resolve(&cfg, ModelArch::v2(Arch::N), 1000, 3);
        assert!((v2_transfer.lr0 - 0.01).abs() < 1e-12);
        assert!((v2_transfer.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
        let mt = v2_transfer.musgd.unwrap();
        assert_eq!((mt.muon, mt.sgd), (0.2, 1.0));

        cfg.weights = None;
        cfg.optimizer = Optimizer::Adamw;
        let v2_adamw = resolve(&cfg, ModelArch::v2(Arch::N), 1000, 3);
        assert_eq!(v2_adamw.optimizer, ResolvedOptimizer::Adamw);
        assert!((v2_adamw.weight_decay - 0.0005).abs() < 1e-12);

        // Creating a local v2 mock run populates `Run.resolved` immediately for the Config panel.
        let mock = MockBackend::new(0, true);
        let req: TrainConfig = serde_json::from_value(serde_json::json!({
            "dataset_id": "ds_8f2c",
            "name": "v2-created",
            "batch": 8,
            "epochs": 10
        }))
        .unwrap();
        let created = mock.create_run_inner(req, Some("folo2-n")).unwrap();
        let cr = created.resolved.expect("local created mock run populates resolved");
        assert!((cr.lr0 - folo_nn::optim::AUTO_V2_SCRATCH_LR0).abs() < 1e-12);
        assert!((cr.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
    }
}
