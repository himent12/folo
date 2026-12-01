//! The demo cloud: simulated cloud run lifecycle, RunPod connection/offers, and compute validation.

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::training::Clock;
use super::{MOCK_NOW, MockBackend, STEP_DT, ensure, err, log_line};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ended {
    Stopped,
    InstanceLost,
}

#[derive(Clone)]
pub(super) struct CloudSim {
    pub(super) base: RunCloud,
    clock: Clock,
    pub(super) t0: f64,
    pub(super) pre: [f64; 3],
    pub(super) upload_bytes: u64,
    pub(super) step_dt: f64,
    pub(super) anchor: (f64, u64),
    pub(super) total: u64,
    pub(super) ended: Option<(f64, Ended)>,
    pub(super) lost_at: Option<f64>,
    pub(super) release_error: Option<String>,
    pub(super) silent_since: Option<f64>,
    pub(super) preempted: bool,
    pub(super) read: (usize, u32),
}

pub(super) const COLLECT_S: f64 = 1.;
pub(super) const RELEASE_S: f64 = 0.5;
pub(super) const RUNPOD_CONNECTION: &str = "cc_4d2a";
pub(super) const RTX4090_OFFER: &str = "NVIDIA GeForce RTX 4090@secure";
pub(super) const L40S_OFFER: &str = "NVIDIA L40S@secure";
pub(super) const A100_OFFER: &str = "NVIDIA A100 80GB PCIe@secure";

impl CloudSim {
    pub(super) fn new(base: RunCloud, clock: Clock, t0: f64, total: u64) -> Self {
        Self {
            base,
            clock,
            t0,
            pre: [2., 2., 2.],
            upload_bytes: 600 << 20,
            step_dt: STEP_DT,
            anchor: (6., 0),
            total,
            ended: None,
            lost_at: None,
            release_error: None,
            silent_since: None,
            preempted: false,
            read: (0, 0),
        }
    }

    pub(super) fn elapsed(&self) -> f64 {
        (self.clock.now() - self.t0).max(0.)
    }
    pub(super) fn train_at(&self) -> f64 {
        self.pre.iter().sum()
    }
    pub(super) fn step_at(&self, step: u64) -> f64 {
        self.anchor.0 + (step as f64 - self.anchor.1 as f64) * self.step_dt
    }
    pub(super) fn at(&self, secs: f64) -> String {
        time::format((self.t0 + secs) as i64)
    }

    pub(super) fn steps(&self) -> u64 {
        let t = self.ended.map_or(self.elapsed(), |(e, _)| self.elapsed().min(e));
        if t < self.train_at() {
            return 0;
        }
        (self.anchor.1 + ((t - self.anchor.0).max(0.) / self.step_dt) as u64).min(self.total)
    }

    pub(super) fn trained_by(&self, now: f64) -> Option<f64> {
        let natural = self.anchor.0 + self.total.saturating_sub(self.anchor.1) as f64 * self.step_dt;
        let end = self.ended.map_or(natural, |(e, _)| e.min(natural)).max(self.train_at());
        (now >= end).then_some(end)
    }

    pub(super) fn released_at(&self) -> Option<f64> {
        self.released_by(self.elapsed())
    }

    pub(super) fn released_by(&self, now: f64) -> Option<f64> {
        if self.lost_at.is_some() {
            return self.lost_at;
        }
        match self.ended {
            Some((e, how)) if how == Ended::InstanceLost || e < self.train_at() => Some(e),
            _ => self.trained_by(now).map(|t| t + COLLECT_S + RELEASE_S).filter(|r| now >= *r),
        }
    }

    fn phase(&self) -> (CloudPhase, Option<TransferProgress>) {
        let (t, [provision, boot, sync]) = (self.elapsed(), self.pre);
        if self.released_at().is_some() {
            return (CloudPhase::Released, None);
        }
        if let Some(done) = self.trained_by(t) {
            return if t < done + COLLECT_S {
                let total_bytes = 80 << 20;
                let done_bytes = (total_bytes as f64 * (t - done) / COLLECT_S) as u64;
                (CloudPhase::Collecting, Some(TransferProgress { done_bytes, total_bytes }))
            } else {
                (CloudPhase::Releasing, None)
            };
        }
        if t < provision {
            (CloudPhase::Provisioning, None)
        } else if t < provision + boot {
            (CloudPhase::Booting, None)
        } else if t < self.train_at() {
            let done_bytes = (self.upload_bytes as f64 * (t - provision - boot) / sync) as u64;
            (CloudPhase::Syncing, Some(TransferProgress { done_bytes, total_bytes: self.upload_bytes }))
        } else {
            (CloudPhase::Training, None)
        }
    }

    fn stuck(&self) -> bool {
        let t = self.elapsed();
        self.release_error.is_some() && self.trained_by(t).is_some_and(|d| t >= d + COLLECT_S)
    }

    fn lifetime(&self) -> f64 {
        if self.stuck() { self.elapsed() } else { self.released_at().unwrap_or(self.elapsed()) }
    }

    fn cost(&self, secs: f64) -> Option<f64> {
        self.base.offer.price_per_hour.map(|p| p * secs / 3600.)
    }

    fn deadline_at(&self, t: f64) -> Option<String> {
        (t >= self.pre[0]).then(|| self.at(self.base.max_hours as f64 * 3600.))
    }

    pub(super) fn apply(&self, run: &mut Run) {
        let ((phase, progress), elapsed, train_at) = (self.phase(), self.elapsed(), self.train_at());
        let t = elapsed.min(self.ended.map_or(f64::MAX, |e| e.0));
        let synced = match self.trained_by(elapsed) {
            Some(done) if phase >= CloudPhase::Releasing => Some(done + COLLECT_S),
            _ if t >= train_at + 600. => Some(train_at + ((t - train_at) / 600.).floor() * 600.),
            _ => None,
        };
        let cloud = RunCloud {
            phase,
            progress,
            deadline: self.deadline_at(elapsed),
            cost_usd: self.cost(self.released_at().unwrap_or(elapsed)),
            synced: synced.map(|s| self.at(s)),
            unanswered_since: self.silent_since.filter(|_| phase == CloudPhase::Training).map(|s| self.at(s)),
            ..self.base.clone()
        };
        let (lost, stopped) = (
            self.ended.is_some_and(|(_, h)| h == Ended::InstanceLost),
            self.ended.is_some_and(|(_, h)| h == Ended::Stopped),
        );
        run.status = match cloud.phase {
            _ if lost => RunStatus::Failed,
            CloudPhase::Released if stopped => RunStatus::Stopped,
            CloudPhase::Released => RunStatus::Completed,
            _ if stopped => RunStatus::Stopping,
            p if p >= CloudPhase::Training => RunStatus::Running,
            _ => RunStatus::Queued,
        };
        let training = elapsed >= train_at && !self.ended.is_some_and(|(e, _)| e < train_at);
        run.started = training.then(|| self.at(train_at));
        run.finished = self.released_at().map(|r| self.at(r));
        run.device = if training {
            format!("{} (vulkan)", self.base.offer.id.split('@').next().unwrap_or(&self.base.offer.gpu))
        } else {
            String::new()
        };
        if lost {
            let inst = self.base.instance_id.as_deref().unwrap_or("of this run");
            run.error = Some(format!(
                "The instance {inst} was terminated by hand; the checkpoints copied so far are kept."
            ));
            run.error_code = Some("cloud_instance_lost".into());
        }
        if !run.status.is_active() {
            run.eta_s = None;
        }
        run.cloud = Some(cloud);
    }

    fn base_instance(
        &self,
        id: String,
        name: String,
        run_id: &str,
        status: CloudInstanceStatus,
    ) -> CloudInstance {
        CloudInstance {
            id,
            connection_id: self.base.connection_id.clone(),
            provider: self.base.provider.clone(),
            provider_ref: None,
            name,
            run_id: Some(run_id.into()),
            offer: self.base.offer.clone(),
            status,
            created: self.at(0.),
            ended: None,
            deadline: None,
            cost_usd: None,
            error: None,
        }
    }

    pub(super) fn instance(&self, run_id: &str) -> Option<CloudInstance> {
        let id = self.base.instance_id.clone()?;
        let (phase, _) = self.phase();
        let (stuck, t, life) = (self.stuck(), self.elapsed(), self.lifetime());
        let status = match phase {
            _ if stuck => CloudInstanceStatus::Terminating,
            CloudPhase::Released => CloudInstanceStatus::Terminated,
            CloudPhase::Releasing => CloudInstanceStatus::Terminating,
            CloudPhase::Provisioning => CloudInstanceStatus::Launching,
            CloudPhase::Booting => CloudInstanceStatus::Starting,
            _ => CloudInstanceStatus::Running,
        };
        let mut ci =
            self.base_instance(id, format!("folo-{run_id}-{:04x}", hash(run_id) & 0xFFFF), run_id, status);
        ci.provider_ref =
            (t >= self.pre[0]).then(|| format!("{:016x}", hash(&format!("pod{run_id}")))[..14].into());
        ci.ended = (status == CloudInstanceStatus::Terminated).then(|| self.at(life));
        ci.deadline = self.deadline_at(t);
        ci.cost_usd = self.cost(life);
        ci.error = self.release_error.clone().filter(|_| stuck);
        Some(ci)
    }

    pub(super) fn prior_instances(&self, run_id: &str) -> Vec<CloudInstance> {
        let Some(base_id) = self.base.instance_id.as_deref().filter(|_| self.preempted) else {
            return Vec::new();
        };
        let ended_at = (self.train_at() + 900.).min(self.elapsed()).max(self.train_at());
        let mut ci = self.base_instance(
            format!("{base_id}_p1"),
            format!("folo-{run_id}-p1"),
            run_id,
            CloudInstanceStatus::Terminated,
        );
        ci.provider_ref = Some(format!("{:016x}", hash(&format!("pod-p1-{run_id}")))[..14].into());
        ci.ended = Some(self.at(ended_at));
        ci.deadline = Some(self.at(self.base.max_hours as f64 * 3600.));
        ci.cost_usd = self.cost(ended_at);
        vec![ci]
    }
}

pub(super) fn launch_state(
    run_id: &str,
    compute: &Compute,
    provider: &str,
    offer: CloudOffer,
    provisions: bool,
) -> RunCloud {
    RunCloud {
        connection_id: compute.connection_id.clone(),
        provider: provider.into(),
        offer,
        instance_id: provisions.then(|| format!("ci_{:04x}", hash(run_id) & 0xFFFF)),
        phase: CloudPhase::Provisioning,
        progress: None,
        max_hours: compute.max_hours,
        deadline: None,
        cost_usd: None,
        synced: None,
        ended_in: None,
        unanswered_since: None,
    }
}

/// The providers as `folo serve` lists them: `info()` of `folo-cloud`'s RunPod and remote server, word for word.
pub(super) fn cloud_providers() -> Vec<CloudProvider> {
    let field = |k: &str, l: &str, secret, required, ph: Option<&str>, help: &str| CloudField {
        key: k.into(),
        label: l.into(),
        secret,
        required,
        placeholder: ph.map(Into::into),
        help: Some(help.into()),
    };
    vec![
        CloudProvider {
            id: "runpod".into(),
            name: "RunPod".into(),
            about: "Rents an on-demand GPU pod on RunPod for each run and terminates it when the run ends.".into(),
            docs_url: Some("https://www.runpod.io/console/user/settings".into()),
            fields: vec![
                field("api_key", "API key", true, true, Some("rpa_…"),
                    "RunPod console → Settings → API Keys; the key needs read and write access to pods."),
                field("worker_base_url", "Worker download URL", false, false, Some("https://example.com/folo"),
                    "Where instances download FOLO from (install.sh and the release archive) when not the \
                     public release of this version: a mirror, or your own build."),
            ],
            provisions: true,
            self_terminates: true,
        },
        CloudProvider {
            id: "remote".into(),
            name: "Remote FOLO server".into(),
            about: "A FOLO server you run yourself (`folo serve --host 0.0.0.0 --token …`), on a workstation or a \
                    VM at any cloud.".into(),
            docs_url: None,
            fields: vec![
                field("url", "Server URL", false, true, Some("https://gpu-box.example.com:7878"),
                    "The address of its `folo serve`; use https:// (a TLS proxy or a tunnel) across networks you \
                     do not control."),
                field("token", "Token", true, false, None,
                    "Its `--token` (or FOLO_TOKEN); empty when it runs without one."),
            ],
            provisions: false,
            self_terminates: false,
        },
    ]
}

pub(super) fn runpod_offers() -> Vec<CloudOffer> {
    use CloudAvailability as A;
    [
        ("NVIDIA RTX A4000@community", "RTX A4000", 16, 0.17, A::High),
        ("NVIDIA GeForce RTX 3090@community", "RTX 3090", 24, 0.22, A::Medium),
        ("NVIDIA GeForce RTX 4090@community", "RTX 4090", 24, 0.34, A::None),
        (RTX4090_OFFER, "RTX 4090", 24, 0.69, A::High),
        ("NVIDIA RTX 6000 Ada Generation@secure", "RTX 6000 Ada", 48, 0.77, A::Low),
        (L40S_OFFER, "L40S", 48, 0.86, A::Medium),
        (A100_OFFER, "A100 80GB", 80, 1.64, A::Medium),
        ("NVIDIA H100 80GB HBM3@secure", "H100 SXM", 80, 2.99, A::Low),
    ]
    .into_iter()
    .map(|(id, gpu, vram, price, availability)| CloudOffer {
        id: id.into(),
        gpu: gpu.into(),
        gpu_count: 1,
        vram_bytes: vram << 30,
        price_per_hour: Some(price),
        region: None,
        detail: Some(if id.ends_with("@secure") { "Secure Cloud" } else { "Community Cloud" }.into()),
        availability,
    })
    .collect()
}

pub(super) fn runpod_connection() -> CloudConnection {
    CloudConnection {
        id: RUNPOD_CONNECTION.into(),
        provider: "runpod".into(),
        name: "RunPod".into(),
        created: time::format(MOCK_NOW - 3 * 86_400),
        status: CloudConnectionStatus::Ok,
        account: Some("you@example.com".into()),
        balance_usd: Some(42.17),
        error: None,
        note: None,
        checked: Some(time::format(MOCK_NOW - 20 * 60)),
        values: [("api_key".into(), "••••a1b2".into())].into(),
    }
}

pub(super) fn secret_hint(s: &str) -> String {
    let tail: String = s.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect();
    format!("••••{tail}")
}

pub(super) fn unencrypted(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else { return false };
    let host = rest.split(['/', ':']).next().unwrap_or_default();
    !["localhost", "127.", "10.", "192.168.", "["].iter().any(|p| host.starts_with(p))
        && !host
            .strip_prefix("172.")
            .and_then(|r| r.split('.').next()?.parse::<u8>().ok())
            .is_some_and(|b| (16..32).contains(&b))
}

pub(super) fn offers_of(conn: &CloudConnection) -> ApiResult<Vec<CloudOffer>> {
    ensure!(
        conn.status != CloudConnectionStatus::Error,
        err("cloud_auth_failed", conn.error.clone().unwrap_or_default())
            .with_hint("Check the connection again in Settings › Cloud.")
    );
    if conn.provider == "runpod" {
        return Ok(runpod_offers());
    }
    Ok(vec![CloudOffer {
        id: "gpu:0".into(),
        gpu: "RTX 4080 SUPER".into(),
        gpu_count: 1,
        vram_bytes: 16 << 30,
        price_per_hour: None,
        region: None,
        detail: conn.account.clone(),
        availability: CloudAvailability::Unknown,
    }])
}

pub(super) fn no_connection(id: &str) -> ApiError {
    err("connection_not_found", format!("No cloud connection {id}"))
        .with_hint("Settings › Cloud lists the connections.")
}

pub(super) fn no_instance(id: &str) -> ApiError {
    err("instance_not_found", format!("No cloud instance {id}"))
        .with_hint("Settings › Cloud lists the instances.")
}

impl MockBackend {
    /// Marks the active training cloud run as having recovered from a spot preemption.
    pub fn cloud_preempted(self) -> Self {
        self.with_active_cloud(|f| {
            let sim = f.cloud.as_mut().unwrap();
            sim.preempted = true;
            let t = sim.at((sim.train_at() + 900.).min(sim.elapsed()).max(sim.train_at()));
            let ep = ((sim.steps() / f.run.steps_per_epoch.max(1)).saturating_sub(2)).max(1);
            f.logs.push(log_line(
                t,
                LogLevel::Warn,
                format!("worker preempted or lost (spot instance reclaimed); auto-resuming from synced checkpoint weights/last.folo (epoch {ep}, attempt 1/3 after 10.0s backoff)"),
            ));
        })
    }

    pub(super) fn connection(&self, id: &str) -> ApiResult<CloudConnection> {
        self.connections.lock().unwrap().iter().find(|c| c.id == id).cloned().ok_or_else(|| no_connection(id))
    }

    pub(super) fn compute_offer(
        &self,
        c: &Compute,
        config: &TrainConfig,
    ) -> ApiResult<(CloudConnection, CloudOffer)> {
        ensure!(
            config.device == "auto",
            err(
                "invalid_config",
                format!(
                    "device must be auto for a cloud run (got {}): the worker picks its GPU",
                    config.device
                )
            )
        );
        ensure!(
            (folo_api::MIN_MAX_HOURS..=folo_api::MAX_MAX_HOURS).contains(&c.max_hours),
            err("invalid_config", format!("max_hours must be from 0.25 to 720 (got {})", c.max_hours))
        );
        let conn = self.connection(&c.connection_id)?;
        let offer = offers_of(&conn)?.into_iter().find(|o| o.id == c.offer_id).ok_or_else(|| {
            err("offer_not_found", format!("{} has no offer {}", conn.name, c.offer_id))
                .with_hint("Offers change: pick one from the list again.")
        })?;
        Ok((conn, offer))
    }
}
