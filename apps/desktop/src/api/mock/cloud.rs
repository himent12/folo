//! Simulated cloud lifecycle, RunPod providers/offers, compute validation, and live run event streams.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::time::{Duration, Instant};

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::training::{Clock, Curve, epoch_line, log_cloud_end, log_cloud_end_at};
use super::{MOCK_NOW, MockBackend, STEP_DT, ensure, err, find_run, log_line};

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
                (
                    CloudPhase::Collecting,
                    Some(TransferProgress {
                        done_bytes: (total_bytes as f64 * (t - done) / COLLECT_S) as u64,
                        total_bytes,
                    }),
                )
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
            id: "colab".into(),
            name: "Google Colab".into(),
            about: "Provisions a GPU runtime through the Google Colab API using your Colab Pro / Pro+ / Google AI \
                    Ultra compute units and deletes it when the run ends."
                .into(),
            docs_url: Some("https://colab.research.google.com/".into()),
            fields: vec![
                field(
                    "credentials_key",
                    "Google OAuth ADC JSON",
                    true,
                    true,
                    Some("{\"type\":\"authorized_user\",…}"),
                    "Contents of application_default_credentials.json created with a Desktop OAuth client \
                     (`gcloud auth application-default login --client-id-file=client_secret.json \
                     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
                     https://www.googleapis.com/auth/userinfo.email,\
                     https://www.googleapis.com/auth/colaboratory`) after enabling colaboratory.googleapis.com \
                     (refreshable user credentials are required so FOLO can always delete the runtime when a \
                     run ends).",
                ),
                field(
                    "quota_project",
                    "Quota project ID",
                    false,
                    false,
                    Some("my-gcp-project"),
                    "Optional Google Cloud project ID with colaboratory.googleapis.com enabled for the \
                     `x-goog-user-project` header (auto-detected from application_default_credentials.json when \
                     omitted).",
                ),
                field(
                    "worker_base_url",
                    "Worker download URL",
                    false,
                    false,
                    Some("https://example.com/folo"),
                    "Where runtimes download FOLO from (install.sh and the release archive) when not the public \
                     release of this version: a mirror, or your own build.",
                ),
            ],
            provisions: true,
            self_terminates: false,
        },
        CloudProvider {
            id: "gcp".into(),
            name: "Google Cloud".into(),
            about: "Launches an on-demand or Spot GPU VM on Google Compute Engine (uses your GCP project and \
                    credits) with native HTTPS and terminates it when the run ends."
                .into(),
            docs_url: Some("https://console.cloud.google.com/compute/instances".into()),
            fields: vec![
                field(
                    "project",
                    "Project ID",
                    false,
                    true,
                    Some("my-folo-project"),
                    "Google Cloud project ID with Compute Engine API enabled and GPU quota.",
                ),
                field(
                    "zone",
                    "Zone",
                    false,
                    false,
                    Some("us-central1-a"),
                    "Compute Engine zone where GPU VMs launch (defaults to us-central1-a).",
                ),
                field(
                    "credentials_key",
                    "Credentials JSON or token",
                    true,
                    true,
                    Some("{\"type\":\"authorized_user\",…}"),
                    "Contents of application_default_credentials.json (`gcloud auth application-default login`), \
                     a Service Account JSON key, or an OAuth2 access token.",
                ),
                field(
                    "worker_base_url",
                    "Worker download URL",
                    false,
                    false,
                    Some("https://example.com/folo"),
                    "Where instances download FOLO from (install.sh and the release archive) when not the public \
                     release of this version: a mirror, or your own build.",
                ),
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
                field("token", "Token", true, false, None, "Its `--token` (or FOLO_TOKEN); empty when it runs without one."),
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

pub(super) fn colab_offers() -> Vec<CloudOffer> {
    [
        ("T4@SHAPE_STANDARD", "Tesla T4", 16, "Colab Compute Units · Standard RAM"),
        ("L4@SHAPE_STANDARD", "L4", 24, "Colab Compute Units · Standard RAM"),
        ("A100@SHAPE_HIGHMEM", "A100", 40, "Colab Compute Units · High-RAM"),
        ("H100@SHAPE_HIGHMEM", "H100", 80, "Colab Compute Units · High-RAM"),
    ]
    .into_iter()
    .map(|(id, gpu, vram, detail)| CloudOffer {
        id: id.into(),
        gpu: gpu.into(),
        gpu_count: 1,
        vram_bytes: vram << 30,
        price_per_hour: None,
        region: None,
        detail: Some(detail.into()),
        availability: CloudAvailability::High,
    })
    .collect()
}

pub(super) fn gcp_offers() -> Vec<CloudOffer> {
    [
        ("nvidia-tesla-t4@spot", "Tesla T4", 16, 0.16, "Spot (preemptible) · n1-standard-4"),
        ("nvidia-l4@spot", "L4", 24, 0.28, "Spot (preemptible) · g2-standard-4"),
        ("nvidia-tesla-t4@standard", "Tesla T4", 16, 0.54, "Standard · n1-standard-4"),
        ("nvidia-l4@standard", "L4", 24, 0.71, "Standard · g2-standard-4"),
        ("nvidia-a100-80gb@spot", "A100 80GB", 80, 1.51, "Spot (preemptible) · a2-ultragpu-1g"),
        ("nvidia-h100-80gb@spot", "H100 80GB", 80, 3.32, "Spot (preemptible) · a3-highgpu-1g"),
    ]
    .into_iter()
    .map(|(id, gpu, vram, price, detail)| CloudOffer {
        id: id.into(),
        gpu: gpu.into(),
        gpu_count: 1,
        vram_bytes: vram << 30,
        price_per_hour: Some(price),
        region: Some("us-central1-a".into()),
        detail: Some(detail.into()),
        availability: CloudAvailability::High,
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
    match conn.provider.as_str() {
        "runpod" => Ok(runpod_offers()),
        "colab" => Ok(colab_offers()),
        "gcp" => Ok(gcp_offers()),
        _ => Ok(vec![CloudOffer {
            id: "gpu:0".into(),
            gpu: "RTX 4080 SUPER".into(),
            gpu_count: 1,
            vram_bytes: 16 << 30,
            price_per_hour: None,
            region: None,
            detail: conn.account.clone(),
            availability: CloudAvailability::Unknown,
        }]),
    }
}

pub(super) fn no_connection(id: &str) -> ApiError {
    err("connection_not_found", format!("No cloud connection {id}"))
        .with_hint("Settings › Cloud lists the connections.")
}

pub(super) fn no_instance(id: &str) -> ApiError {
    err("instance_not_found", format!("No cloud instance {id}"))
        .with_hint("Settings › Cloud lists the instances.")
}

fn send_status(tx: &Sender<RunEvent>, status: RunStatus, epochs: u32, spe: u64) {
    let _ = tx.send(RunEvent::Status(StatusEvent::new(status, None).with_length(epochs, spe)));
}

fn emit_steps(
    tx: &Sender<RunEvent>,
    curve: &Curve,
    spe: u64,
    epochs: u32,
    sent: &mut u64,
    target: u64,
    mut log_time: impl FnMut(u64, u32) -> Option<String>,
) -> bool {
    while *sent < target {
        *sent += 1;
        if tx.send(RunEvent::Step(curve.step(*sent))).is_err() {
            return false;
        }
        if (*sent).is_multiple_of(spe) {
            let e = (*sent / spe) as u32;
            let ep = curve.epoch(e);
            let msg = epoch_line(e, epochs, &ep);
            if tx.send(RunEvent::Epoch(ep)).is_err() {
                return false;
            }
            if let Some(t) = log_time(*sent, e)
                && tx.send(RunEvent::Log(log_line(t, LogLevel::Info, msg))).is_err()
            {
                return false;
            }
        }
    }
    true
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
        self.compute_offer_for_device(c, &config.device)
    }

    pub(super) fn compute_offer_for_device(
        &self,
        c: &Compute,
        device: &str,
    ) -> ApiResult<(CloudConnection, CloudOffer)> {
        ensure!(
            device == "auto",
            err(
                "invalid_config",
                format!("device must be auto for a cloud run (got {device}): the worker picks its GPU")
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

    pub(super) fn events_for(&self, id: &str) -> ApiResult<Subscription> {
        self.check()?;
        let (tx, rx) = channel();
        let (sub, cancel) = Subscription::new(rx);
        let (live, curve, spe, epochs, snap, log_mark, cloud) = {
            let runs = self.runs.lock().unwrap();
            let f = find_run(&runs, id)?;
            (
                f.live,
                f.curve.clone(),
                f.run.steps_per_epoch,
                f.run.epochs,
                Self::snapshot(f),
                f.logs.len(),
                f.cloud.is_some(),
            )
        };
        send_status(&tx, snap.status, epochs, spe);
        if cloud && !self.frozen {
            self.stream_cloud(id, snap, curve, log_mark, tx, cancel);
            return Ok(sub);
        }
        let Some((base, at)) = live else { return Ok(sub) };
        let (total, start_secs, runs, run_id) =
            (epochs as u64 * spe, self.sim_now(), self.runs.clone(), id.to_string());
        let mut sent = (base + (at.elapsed().as_secs_f64() / STEP_DT) as u64).min(total);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(100));
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let (target, stop) = {
                    let runs = runs.lock().unwrap();
                    match runs.iter().find(|f| f.run.id == run_id) {
                        None => (sent, Some(Vec::new())),
                        Some(f) if f.live.is_none() => (
                            f.step.min(total),
                            Some(f.logs.get(log_mark..).map(<[LogLine]>::to_vec).unwrap_or_default()),
                        ),
                        Some(f) => (Self::current_step(f), None),
                    }
                };
                if let Some(lines) = stop {
                    let _ = emit_steps(&tx, &curve, spe, epochs, &mut sent, target, |_, _| None);
                    for l in lines {
                        let _ = tx.send(RunEvent::Log(l));
                    }
                    send_status(&tx, RunStatus::Stopped, epochs, spe);
                    return;
                }
                if !emit_steps(&tx, &curve, spe, epochs, &mut sent, target, |_, _| {
                    Some(time::format(start_secs + at.elapsed().as_secs() as i64))
                }) {
                    return;
                }
                if sent >= total {
                    send_status(&tx, RunStatus::Completed, epochs, spe);
                    return;
                }
            }
        });
        Ok(sub)
    }

    fn stream_cloud(
        &self,
        id: &str,
        first: Run,
        curve: Curve,
        log_mark: usize,
        tx: Sender<RunEvent>,
        cancel: Arc<AtomicBool>,
    ) {
        let (runs, run_id, clock) = (self.runs.clone(), id.to_string(), self.clock);
        std::thread::spawn(move || {
            let (spe, epochs) = (first.steps_per_epoch, first.epochs);
            let (mut sent, mut status, mut logs) = (first.step, first.status, log_mark);
            let (mut cloud, mut cloud_at) = (first.cloud, Instant::now());
            loop {
                std::thread::sleep(Duration::from_millis(100));
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let (now, sim_snap, pending_logs) = {
                    let mut runs = runs.lock().unwrap();
                    let Some(f) = runs.iter_mut().find(|f| f.run.id == run_id) else { return };
                    log_cloud_end(f);
                    let now = Self::snapshot(f);
                    let sim_snap = f.cloud.clone();
                    logs = logs.max(sim_snap.as_ref().map_or(0, |s| s.read.0));
                    let pending_logs: Vec<LogLine> = f.logs.iter().skip(logs).cloned().collect();
                    logs = logs.max(f.logs.len());
                    (now, sim_snap, pending_logs)
                };
                let _ = emit_steps(&tx, &curve, spe, epochs, &mut sent, now.step, |st, e| {
                    sim_snap.as_ref().is_none_or(|s| e > s.read.1).then(|| {
                        sim_snap
                            .as_ref()
                            .map_or_else(|| time::format(clock.now() as i64), |s| s.at(s.step_at(st)))
                    })
                });
                for l in pending_logs {
                    let _ = tx.send(RunEvent::Log(l));
                }
                let phase_changed = now.cloud.as_ref().map(|c| c.phase) != cloud.as_ref().map(|c| c.phase);
                if now.cloud != cloud && (phase_changed || cloud_at.elapsed() >= Duration::from_secs(1)) {
                    cloud.clone_from(&now.cloud);
                    cloud_at = Instant::now();
                    if let Some(c) = cloud.clone()
                        && tx.send(RunEvent::Cloud(Box::new(c))).is_err()
                    {
                        return;
                    }
                }
                if now.status != status {
                    status = now.status;
                    let ev = StatusEvent::new(status, now.error.clone())
                        .with_length(epochs, spe)
                        .with_error_code(now.error_code.clone());
                    let _ = tx.send(RunEvent::Status(ev));
                }
                if !status.is_active() && cloud.as_ref().is_some_and(|c| c.phase == CloudPhase::Released) {
                    return;
                }
            }
        });
    }

    pub(super) fn connect_cloud_impl(&self, req: &ConnectCloud) -> ApiResult<CloudConnection> {
        self.check()?;
        let provider = cloud_providers().into_iter().find(|p| p.id == req.provider).ok_or_else(|| {
            err("provider_not_found", format!("No cloud provider {}", req.provider))
                .with_hint("GET /api/cloud/providers lists them.")
        })?;
        let val = |k: &str| req.values.get(k).map(|v| v.trim()).filter(|v| !v.is_empty());
        if let Some(f) = provider.fields.iter().find(|f| f.required && val(&f.key).is_none()) {
            return Err(err("invalid_body", format!("{} is missing", f.label)));
        }
        if provider.fields.iter().any(|f| f.secret && val(&f.key).is_some_and(|v| v.contains("bad"))) {
            return Err(err("cloud_auth_failed", format!("{} rejected these credentials", provider.name))
                .with_hint("Check that the key is current and allowed to manage pods."));
        }
        let now = time::format(self.sim_now());
        let url = val("url").map(str::to_string);
        let mut conns = self.connections.lock().unwrap();
        let base = if req.name.trim().is_empty() { provider.name.clone() } else { req.name.trim().into() };
        let name = (1..)
            .map(|n| if n == 1 { base.clone() } else { format!("{base} {n}") })
            .find(|n| !conns.iter().any(|c| &c.name == n))
            .unwrap_or(base);
        let conn = CloudConnection {
            id: format!("cc_{:04x}", hash(&format!("{name}{}", conns.len())) & 0xFFFF),
            provider: provider.id.clone(),
            name,
            created: now.clone(),
            status: CloudConnectionStatus::Ok,
            account: Some(match provider.id.as_str() {
                "remote" => match &url {
                    Some(u) => u.split("://").nth(1).unwrap_or(u).trim_end_matches('/').into(),
                    None => "gpu-box.example.com".into(),
                },
                "colab" => "Colab Pro+ / AI Ultra".into(),
                "gcp" => format!("{} ({})", val("project").unwrap_or("my-folo-project"), val("zone").unwrap_or("us-central1-a")),
                _ => "you@example.com".into(),
            }),
            balance_usd: (provider.id == "runpod").then_some(42.17),
            error: None,
            note: url.as_deref().filter(|u| unencrypted(u)).map(|_| {
                "Unencrypted http://: the token and the data cross the network in the clear. Use https:// (a TLS proxy or a tunnel).".into()
            }),
            checked: Some(now),
            values: provider.fields.iter().filter_map(|f| val(&f.key).map(|v| (f.key.clone(), if f.secret { secret_hint(v) } else { v.into() }))).collect(),
        };
        conns.push(conn.clone());
        Ok(conn)
    }

    pub(super) fn check_cloud_impl(&self, id: &str) -> ApiResult<CloudConnection> {
        self.check()?;
        let mut conns = self.connections.lock().unwrap();
        let c = conns.iter_mut().find(|c| c.id == id).ok_or_else(|| no_connection(id))?;
        c.checked = Some(time::format(self.sim_now()));
        Ok(c.clone())
    }

    pub(super) fn disconnect_cloud_impl(&self, id: &str) -> ApiResult<()> {
        self.check()?;
        let name = self.connection(id)?.name;
        let in_use = self.runs.lock().unwrap().iter().any(|f| {
            f.cloud.as_ref().is_some_and(|s| s.base.connection_id == id)
                && (Self::snapshot(f).status.is_active()
                    || f.cloud
                        .as_ref()
                        .and_then(|s| s.instance(&f.run.id))
                        .is_some_and(|i| i.status.is_alive()))
        });
        if in_use {
            return Err(err("connection_in_use", format!("{name} has a live instance or an active run"))
                .with_hint("Terminate its instances in Settings › Cloud, or wait for its runs to end."));
        }
        self.connections.lock().unwrap().retain(|c| c.id != id);
        Ok(())
    }

    pub(super) fn cloud_offers_impl(&self, connection: &str) -> ApiResult<CloudOfferList> {
        self.check()?;
        Ok(CloudOfferList {
            offers: offers_of(&self.connection(connection)?)?,
            fetched: time::format(self.sim_now()),
        })
    }

    pub(super) fn cloud_instances_impl(&self) -> ApiResult<Vec<CloudInstance>> {
        self.check()?;
        Self::take_fault(&self.faults.fail_instances)?;
        self.list_or_empty("instances", || {
            let week_ago = time::format(self.sim_now() - 7 * 86_400);
            let mut list: Vec<CloudInstance> = self
                .runs
                .lock()
                .unwrap()
                .iter()
                .filter_map(|f| f.cloud.as_ref().map(|s| (s, &f.run.id)))
                .flat_map(|(s, id)| s.instance(id).into_iter().chain(s.prior_instances(id)))
                .filter(|i| i.ended.as_ref().is_none_or(|e| *e >= week_ago))
                .collect();
            list.sort_by(|a, b| {
                b.status.is_alive().cmp(&a.status.is_alive()).then(b.created.cmp(&a.created))
            });
            list
        })
    }

    pub(super) fn terminate_instance_impl(&self, id: &str) -> ApiResult<CloudInstance> {
        self.check()?;
        let mut runs = self.runs.lock().unwrap();
        let f = runs
            .iter_mut()
            .find(|f| f.cloud.as_ref().is_some_and(|s| s.base.instance_id.as_deref() == Some(id)))
            .ok_or_else(|| no_instance(id))?;
        let run_id = f.run.id.clone();
        if let Some(sim) =
            f.cloud.as_mut().filter(|s| s.instance(&run_id).is_some_and(|i| i.status.is_alive()))
        {
            let now = sim.elapsed();
            sim.release_error = None;
            if sim.released_by(now).is_none() {
                log_cloud_end_at(f, now);
                let sim = f.cloud.as_mut().unwrap();
                sim.ended = Some((sim.ended.map_or(now, |(e, _)| e.min(now)), Ended::InstanceLost));
                sim.lost_at = Some(now);
                let t = sim.at(now);
                f.logs.push(log_line(
                    t,
                    LogLevel::Error,
                    format!("cloud: instance {id} was terminated by hand"),
                ));
            }
        }
        f.cloud.as_ref().and_then(|s| s.instance(&run_id)).ok_or_else(|| no_instance(id))
    }
}
