//! Deterministic metric curves (losses, learning rate, validation metrics), architecture specs, and run unit tests.

use folo_api::{Arch, BestEpoch, ClassMetrics, Epoch, Loss, Step, TrainConfig, ValMetrics};

use crate::util::noise;

/// Per-architecture constants: (params, GFLOPs, train imgs/s at 640 on the mock GPU, inference ms at 640).
pub(super) fn arch_spec(arch: Arch) -> (u64, f64, f32, f64) {
    match arch {
        Arch::N => (2_620_000, 6.5, 410.0, 3.1),
        Arch::S => (9_410_000, 21.5, 265.0, 5.4),
        Arch::M => (20_050_000, 68.0, 132.0, 10.8),
        Arch::L => (25_310_000, 86.9, 88.0, 16.2),
        Arch::X => (56_870_000, 194.9, 46.0, 26.0),
    }
}

/// Per-architecture constants for a canonical architecture name (`folo-*` or compact `folo2-*`).
pub(super) fn arch_spec_name(arch_name: &str, fallback: Arch) -> (u64, f64, f32, f64) {
    match arch_name {
        "folo2-n" => (1_980_992, 5.43, 440.0, 2.7),
        "folo2-s" => (7_179_024, 18.20, 290.0, 4.7),
        "folo2-m" => (18_159_872, 48.46, 155.0, 8.9),
        "folo2-l" => (25_059_616, 83.32, 92.0, 15.6),
        "folo2-x" => (47_235_760, 135.57, 56.0, 21.5),
        _ => arch_spec(fallback),
    }
}

pub(super) fn r3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}
pub(super) fn r4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

/// Deterministic metric curves of one run.
#[derive(Clone, Debug)]
pub(super) struct Curve {
    pub(super) seed: u64,
    pub(super) quality: f32,
    nc: usize,
    pub(super) epochs: u32,
    pub(super) spe: u64,
    lr0: f32,
    ips: f32,
    batch: u32,
    close_mosaic: u32,
}

impl Curve {
    pub(super) fn new(seed: u64, quality: f32, nc: usize, config: &TrainConfig, spe: u64) -> Curve {
        let scale = (640.0 / config.imgsz.max(32) as f32).powi(2);
        Curve {
            seed,
            quality,
            nc,
            epochs: config.epochs,
            spe,
            lr0: config.lr0,
            ips: arch_spec(config.arch).2 * scale,
            batch: config.batch,
            close_mosaic: config.augment.close_mosaic,
        }
    }

    pub(super) fn total_steps(&self) -> u64 {
        self.epochs as u64 * self.spe
    }

    pub(super) fn lr(&self, step: u64) -> f32 {
        let warm = (3.min(self.epochs.div_ceil(2)) as u64 * self.spe).max(1);
        let s = step.saturating_sub(1);
        if s < warm {
            self.lr0 * (s + 1) as f32 / warm as f32
        } else {
            let t = (s - warm) as f32 / (self.total_steps() - warm).max(1) as f32;
            self.lr0 * (0.01 + 0.99 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos()))
        }
    }

    fn base_loss(&self, e: f32) -> (f32, f32, f32) {
        let (q, tau, p) = (self.quality, (self.epochs as f32 * 0.15).max(1.5), e / self.epochs as f32);
        let mut boxl = 0.95 + 0.35 * (1.0 - q) + 1.5 * (-e / tau).exp() - 0.15 * p;
        let mut cls = 0.42 + 0.6 * (1.0 - q) + 2.8 * (-e / (0.7 * tau)).exp() - 0.1 * p;
        let mut dfl = 0.88 + 0.15 * (1.0 - q) + 0.65 * (-e / tau).exp() - 0.05 * p;
        if e > (self.epochs.saturating_sub(self.close_mosaic)) as f32 {
            (boxl, cls, dfl) = (boxl * 0.93, cls * 0.9, dfl * 0.96);
        }
        (boxl, cls, dfl)
    }

    pub(super) fn step_loss(&self, step: u64) -> Loss {
        let (b, c, d) = self.base_loss(step as f32 / self.spe as f32);
        let n = |k: u64| 1.0 + 0.055 * noise(&[self.seed, step, k]);
        let (b, c, d) = (b * n(1), c * n(2), d * n(3));
        Loss { box_: r4(b), cls: r4(c), dfl: r4(d), total: r4(b + c + d) }
    }

    pub(super) fn step(&self, step: u64, eta_s: f64) -> Step {
        let warm = (step as f32 / 8.0).min(1.0);
        let ips = self.ips * (0.6 + 0.4 * warm) * (1.0 + 0.03 * noise(&[self.seed, step, 9]));
        Step {
            epoch: step.div_ceil(self.spe).max(1) as u32,
            step,
            lr: ((self.lr(step) as f64 * 1e7).round() / 1e7) as f32,
            loss: self.step_loss(step),
            imgs_per_s: (ips * 10.0).round() / 10.0,
            eta_s,
            steps_per_epoch: self.spe,
            epochs: self.epochs,
        }
    }

    pub(super) fn real_epoch_s(&self) -> f64 {
        self.spe as f64 * self.batch as f64 / self.ips as f64 * 1.12
    }

    fn map50_95(&self, e: u32) -> f32 {
        let (tau, x) = (self.epochs as f32 * 0.14 + 1.0, e as f32);
        let mut m = self.quality * (1.0 - (-x / tau).exp()).powf(1.6);
        if e > self.epochs.saturating_sub(self.close_mosaic) {
            m += 0.012 * self.quality;
        }
        let jitter = 0.014 * (1.0 - 0.6 * x / self.epochs as f32);
        r4((m + jitter * noise(&[self.seed, e as u64, 20])).clamp(0.0, 0.99))
    }

    pub(super) fn val(&self, e: u32) -> ValMetrics {
        let to50 = |m: f32| (1.0 - (1.0 - m).powf(1.6)).clamp(0.0, 0.995);
        let pr = |m50: f32, k: u64| {
            let p = (m50 * 1.04 + 0.02 * noise(&[self.seed, e as u64, k])).clamp(0.0, 0.995);
            let r = (m50 * 0.93 + 0.02 * noise(&[self.seed, e as u64, k + 1])).clamp(0.0, 0.995);
            (p, r)
        };
        let m = self.map50_95(e);
        let raw: Vec<f32> = (0..self.nc as u64).map(|c| 0.16 * noise(&[self.seed, c, 30])).collect();
        let mean_dev = raw.iter().sum::<f32>() / raw.len().max(1) as f32;
        let dev: Vec<f32> = raw.iter().map(|d| d - mean_dev).collect();
        let room = dev
            .iter()
            .filter(|&&d| d > 0.0)
            .map(|d| (0.99 - m).max(0.0) / (m.max(1e-6) * d))
            .fold(1.0, f32::min);
        let per_class: Vec<ClassMetrics> = dev
            .iter()
            .enumerate()
            .map(|(c, d)| {
                let cm = (m * (1.0 + room * d)).clamp(0.0, 0.99);
                let c50 = to50(cm);
                let (precision, recall) = pr(c50, 40 + 2 * c as u64);
                ClassMetrics {
                    class: c as u32,
                    map50: r4(c50),
                    map50_95: r4(cm),
                    precision: r4(precision),
                    recall: r4(recall),
                }
            })
            .collect();
        let mean = |f: fn(&ClassMetrics) -> f32| {
            r4(per_class.iter().map(f).sum::<f32>() / per_class.len().max(1) as f32)
        };
        let m50 = if per_class.is_empty() { to50(m) } else { mean(|c| c.map50) };
        let (precision, recall) =
            if per_class.is_empty() { pr(m50, 21) } else { (mean(|c| c.precision), mean(|c| c.recall)) };
        let conf = 0.12 + 0.35 * m50 + 0.02 * noise(&[self.seed, e as u64, 22]);
        ValMetrics {
            map50: r4(m50),
            map50_95: r4(m),
            precision: r4(precision),
            recall: r4(recall),
            per_class,
            best_f1_conf: Some(r3(conf.clamp(0.001, 0.999))),
        }
    }

    pub(super) fn epoch(&self, e: u32, duration_s: f64) -> Epoch {
        let (first, n) = ((e as u64 - 1) * self.spe + 1, self.spe as f32);
        let mut s = Loss { box_: 0.0, cls: 0.0, dfl: 0.0, total: 0.0 };
        for step in first..first + self.spe {
            let l = self.step_loss(step);
            (s.box_, s.cls, s.dfl, s.total) =
                (s.box_ + l.box_ / n, s.cls + l.cls / n, s.dfl + l.dfl / n, s.total + l.total / n);
        }
        let train_loss = Loss { box_: r4(s.box_), cls: r4(s.cls), dfl: r4(s.dfl), total: r4(s.total) };
        Epoch { epoch: e, train_loss, val: self.val(e), duration_s }
    }

    pub(super) fn best(&self, done: u32) -> Option<BestEpoch> {
        (1..=done)
            .map(|e| BestEpoch { epoch: e, map50_95: self.map50_95(e) })
            .max_by(|a, b| a.map50_95.total_cmp(&b.map50_95).then(b.epoch.cmp(&a.epoch)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use folo_api::{CloudPhase, Dataset, RunStatus};

    use super::*;
    use crate::mock::cloud::{PHASE_S, SimCloud, offers};
    use crate::mock::runs::{LiveClock, STOP_S, SimRun, Timeline};
    use crate::store::RunOptions;

    fn config(epochs: u32) -> TrainConfig {
        serde_json::from_value(serde_json::json!({ "dataset_id": "ds", "epochs": epochs })).unwrap()
    }

    fn test_ds() -> Dataset {
        serde_json::from_value(serde_json::json!({
            "id": "ds", "name": "ds", "path": "mock://ds", "format": "yolo",
            "classes": ["a"], "created": "2026-10-01T00:00:00Z", "splits": { "train": 160, "val": 0, "test": 0 }
        }))
        .unwrap()
    }

    fn user_run(offset_s: f64) -> SimRun {
        let tl = Timeline::Live(Mutex::new(LiveClock::new(1.0, 0.0, 0.0, false, offset_s)));
        SimRun::for_dataset(
            "run_x".into(),
            config(10),
            &test_ds(),
            (3, 0.5),
            "cpu".into(),
            Some("m_x".into()),
            (true, tl, RunOptions::default(), None),
        )
    }

    #[test]
    fn stopped_runs_keep_a_checkpoint_after_an_epoch() {
        let early = user_run(0.5);
        assert!(early.stop() && early.snap().status == RunStatus::Stopping);
        early.pass_time(Duration::from_secs_f64(STOP_S + 0.1));
        assert_eq!((early.snap().status, early.current_model(&early.snap())), (RunStatus::Stopped, None));

        let later = user_run(2.5);
        assert!(later.current_model(&later.snap()).is_none() && later.stop());
        later.pass_time(Duration::from_secs_f64(STOP_S + 0.1));
        assert_eq!(
            (later.snap().status, later.to_api().model_id.as_deref()),
            (RunStatus::Stopped, Some("m_x"))
        );
    }

    #[test]
    fn curves_are_plausible() {
        let c = Curve::new(1, 0.7, 3, &config(100), 50);
        assert!(c.lr(1) < c.lr(100) && (c.lr(150) - 0.01).abs() < 1e-4 && c.lr(5000) < 0.0002);
        let (e1, e100) = (c.epoch(1, 1.0), c.epoch(100, 1.0));
        let l = &e100.train_loss;
        assert!(l.total < e1.train_loss.total * 0.6 && (l.total - (l.box_ + l.cls + l.dfl)).abs() < 1e-3);
        assert!(c.val(1).map50_95 < 0.1 && (c.val(100).map50_95 - 0.7).abs() < 0.04);
        assert!(
            c.val(100).map50 > c.val(100).map50_95
                && c.val(5).per_class.len() == 3
                && c.best(100).unwrap().epoch > 60
        );
    }

    #[test]
    fn live_clock_phases_and_stop() {
        let curve = Curve::new(2, 0.5, 1, &config(10), 10);
        let mut clock = LiveClock::new(1.0, 2.0, 3.0, true, 0.0);
        let t0 = clock.origin();
        let at = |c: &mut LiveClock, s: f64| c.snap(&curve, t0 + Duration::from_secs_f64(s));
        assert_eq!(at(&mut clock, 1.0).status, RunStatus::Queued);
        let s = at(&mut clock, 4.55);
        assert_eq!((s.status, s.step), (RunStatus::Running, 25));
        assert_eq!(at(&mut clock, 12.5).status, RunStatus::Completed);
        let s = at(&mut clock, 15.5);
        assert_eq!((s.status, s.cycle), (RunStatus::Queued, 1));
        clock.set_stop_at(Some(0.5));
        assert_eq!(at(&mut clock, 18.0).status, RunStatus::Stopped);
        let s = at(&mut clock, 21.0);
        assert_eq!((s.status, s.cycle), (RunStatus::Queued, 2));
    }

    #[test]
    fn stop_sequence() {
        let curve = Curve::new(2, 0.5, 1, &config(10), 10);
        let mut clock = LiveClock::new(1.0, 0.0, 100.0, false, 0.0);
        let t0 = clock.origin();
        clock.set_stop_at(Some(5.0));
        let s = clock.snap(&curve, t0 + Duration::from_secs_f64(5.5));
        assert_eq!((s.status, s.step), (RunStatus::Stopping, 50));
        let s = clock.snap(&curve, t0 + Duration::from_secs_f64(8.0));
        assert_eq!((s.status, s.step, s.finished.is_some()), (RunStatus::Stopped, 50, true));
    }

    fn cloud_end(stop: Option<f64>, lost: Option<f64>) -> (RunStatus, Vec<CloudPhase>) {
        let mut clock = LiveClock::new(6.0, 3.0 * PHASE_S, 0.0, false, 0.0).with_tail(2.0 * PHASE_S);
        clock.set_stop_at(stop);
        clock.set_lost_at(lost);
        let t0 = clock.origin();
        let sc = SimCloud::new("run_x", "cc_x", "runpod", offers().remove(0), 1.0);
        let run = SimRun::for_dataset(
            "run_x".into(),
            config(3),
            &test_ds(),
            (3, 0.5),
            "cpu".into(),
            None,
            (true, Timeline::Live(Mutex::new(clock)), RunOptions::default(), Some(sc)),
        );
        let from = [stop, lost].into_iter().flatten().reduce(f64::min).unwrap_or(0.0);
        let (mut status, mut seen) = (RunStatus::Queued, Vec::new());
        for i in 0..400 {
            let snap = run.snap_live_at(t0 + Duration::from_secs_f64(from + i as f64 * 0.25));
            status = snap.status;
            if let Some(p) = run.cloud_at(&snap).unwrap().ended_in
                && seen.last() != Some(&p)
            {
                seen.push(p);
            }
        }
        (status, seen)
    }

    #[test]
    fn a_cloud_run_ends_in_the_phase_its_end_was_decided_in() {
        use CloudPhase::*;
        use RunStatus::{Completed, Failed, Stopped};
        for (k, phase) in [Provisioning, Booting, Syncing].into_iter().enumerate() {
            let mid = (k as f64 + 0.5) * PHASE_S;
            assert_eq!(cloud_end(Some(mid), None), (Stopped, vec![phase]));
            assert_eq!(cloud_end(None, Some(mid)), (Failed, vec![phase]));
        }
        for (stop, lost, status, phase) in [
            (None, Some(10.0), Failed, Training),
            (Some(10.0), None, Stopped, Collecting),
            (Some(5.9), Some(6.5), Failed, Syncing),
            (Some(10.0), Some(10.5), Failed, Collecting),
            (None, Some(25.0), Failed, Collecting),
            (None, None, Completed, Collecting),
        ] {
            assert_eq!(cloud_end(stop, lost), (status, vec![phase]));
        }
    }
}
