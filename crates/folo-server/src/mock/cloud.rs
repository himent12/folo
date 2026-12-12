//! The mock's cloud compute (docs/API.md, Mock mode -> Cloud): providers, demo connection/offers,
//! pure-function cloud run simulation ([`SimCloud`]), and [`MockStore`] cloud operations.

use std::collections::BTreeMap;

use axum::http::StatusCode;
use folo_api::{
    CloudAvailability, CloudConnection, CloudConnectionStatus, CloudInstance, CloudInstanceStatus,
    CloudOffer, CloudPhase, CloudProvider, Compute, ConnectCloud, RunCloud, RunStatus, TrainConfig,
    TransferProgress,
};

use super::runs::Snap;
use super::{MockStore, r2};
use crate::error::{Error, Result};
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

/// Environment variable that picks how much of the cloud the mock serves ([`MockCloud`]).
pub const ENV_MOCK_CLOUD: &str = "FOLO_MOCK_CLOUD";
/// The demo's RunPod connection.
pub const CONNECTION: &str = "cc_4d2a";
/// The offer the seeded cloud run (`run_3c01`) rented.
pub const SEEDED_OFFER: &str = "NVIDIA GeForce RTX 4090@secure";
/// Seconds of each phase around the training: provisioning, booting, syncing, collecting, and releasing.
pub const PHASE_S: f64 = 2.0;

const UPLOAD_BYTES: u64 = 48_000_000;
const WEIGHTS_BYTES: u64 = 21_000_000;

/// How much of the cloud the mock serves ([`ENV_MOCK_CLOUD`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MockCloud {
    /// Everything, with the demo connection.
    #[default]
    On,
    /// The `cloud` feature without a connection (`none`).
    NoConnection,
    /// No `cloud` feature (`off`).
    Off,
}

impl MockCloud {
    /// [`ENV_MOCK_CLOUD`], or [`MockCloud::On`] when unset or unrecognised.
    pub fn from_env() -> Self {
        Self::parse(&std::env::var(ENV_MOCK_CLOUD).unwrap_or_default())
    }

    /// Parses an [`ENV_MOCK_CLOUD`] value (case-insensitive).
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::NoConnection,
            "off" => Self::Off,
            _ => Self::On,
        }
    }
}

pub fn off() -> Error {
    Error::not_implemented("cloud compute").hint(format!("the mock serves it unless {ENV_MOCK_CLOUD}=off"))
}

pub fn offers() -> Vec<CloudOffer> {
    use CloudAvailability::{High, Low, Medium, None as Unavail};
    [
        ("NVIDIA RTX A4000@community", "RTX A4000", 16, 0.17, "Community Cloud", High),
        ("NVIDIA GeForce RTX 3090@community", "RTX 3090", 24, 0.22, "Community Cloud", Medium),
        ("NVIDIA GeForce RTX 4090@community", "RTX 4090", 24, 0.34, "Community Cloud", Low),
        (SEEDED_OFFER, "RTX 4090", 24, 0.69, "Secure Cloud", High),
        ("NVIDIA L40S@secure", "L40S", 48, 0.86, "Secure Cloud", Medium),
        ("NVIDIA A100 80GB PCIe@secure", "A100 PCIe", 80, 1.64, "Secure Cloud", Unavail),
        ("NVIDIA H100 80GB HBM3@secure", "H100 SXM", 80, 2.99, "Secure Cloud", High),
    ]
    .into_iter()
    .map(|(id, gpu, vram, price, detail, availability)| CloudOffer {
        id: id.into(),
        gpu: gpu.into(),
        gpu_count: 1,
        vram_bytes: vram << 30,
        price_per_hour: Some(price),
        region: None,
        detail: Some(detail.into()),
        availability,
    })
    .collect()
}

pub fn colab_offers() -> Vec<CloudOffer> {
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

pub fn gcp_offers() -> Vec<CloudOffer> {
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

pub fn seeded(now: f64) -> CloudConnection {
    CloudConnection {
        id: CONNECTION.into(),
        provider: "runpod".into(),
        name: "RunPod".into(),
        created: rfc3339(now - 12.0 * 86_400.0),
        status: CloudConnectionStatus::Ok,
        account: Some("you@example.com".into()),
        balance_usd: Some(42.17),
        error: None,
        note: None,
        checked: Some(rfc3339(now - 180.0)),
        values: BTreeMap::from([("api_key".into(), "••••a1b2".into())]),
    }
}

fn connect(
    req: ConnectCloud,
    provider: &CloudProvider,
    id: String,
    taken: &[CloudConnection],
    now: f64,
) -> Result<CloudConnection> {
    let mut values = BTreeMap::new();
    for f in &provider.fields {
        let v = req.values.get(&f.key).map(|v| v.trim()).unwrap_or_default();
        if v.is_empty() {
            if f.required {
                return Err(Error::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_body",
                    format!("`{}` is required", f.key),
                ));
            }
            continue;
        }
        if f.secret && v.contains("bad") {
            let msg = format!("{} rejected the {}", provider.name, f.label.to_lowercase());
            return Err(Error::new(StatusCode::UNPROCESSABLE_ENTITY, "cloud_auth_failed", msg)
                .hint("check the credentials in the provider's console, then connect again"));
        }
        values.insert(f.key.clone(), if f.secret { crate::cloud::redact(v) } else { v.to_string() });
    }
    let name = match req.name.trim() {
        "" => (1..)
            .map(|i| if i == 1 { provider.name.clone() } else { format!("{} {i}", provider.name) })
            .find(|n| !taken.iter().any(|c| &c.name == n))
            .expect("some suffix is free"),
        n => n.to_string(),
    };
    let (account, balance_usd) = match provider.id.as_str() {
        "remote" => ("gpu-box.example.com".to_string(), None),
        "colab" => ("Colab Pro+ / AI Ultra".to_string(), None),
        "gcp" => (
            format!(
                "{} ({})",
                values.get("project").map(String::as_str).unwrap_or("my-folo-project"),
                values.get("zone").map(String::as_str).unwrap_or("us-central1-a"),
            ),
            None,
        ),
        _ => ("you@example.com".to_string(), Some(42.17)),
    };
    Ok(CloudConnection {
        id,
        provider: provider.id.clone(),
        name,
        created: rfc3339(now),
        status: CloudConnectionStatus::Ok,
        account: Some(account),
        balance_usd,
        error: None,
        note: None,
        checked: Some(rfc3339(now)),
        values,
    })
}

#[derive(Clone, Debug)]
pub struct SimCloud {
    pub connection_id: String,
    pub provider: String,
    pub offer: CloudOffer,
    pub max_hours: f32,
    pub instance_id: String,
    name: String,
    provider_ref: String,
}

impl SimCloud {
    pub fn new(run_id: &str, connection_id: &str, provider: &str, offer: CloudOffer, max_hours: f32) -> Self {
        let suffix = run_id.strip_prefix("run_").unwrap_or(run_id);
        let h = fnv1a(run_id.as_bytes());
        Self {
            connection_id: connection_id.into(),
            provider: provider.into(),
            offer,
            max_hours,
            instance_id: format!("ci_{suffix}"),
            name: format!("folo-{run_id}-{:04x}", h & 0xffff),
            provider_ref: format!("{:014x}", h >> 8),
        }
    }

    pub fn at(&self, snap: &Snap, trained: Option<f64>, epoch_s: f64, done: u32) -> RunCloud {
        let (launched, t) = (snap.created, snap.at - snap.created);
        let part = |from: f64, bytes: u64| {
            let tenths = ((snap.at - from) / PHASE_S * 10.0).floor().clamp(0.0, 10.0) as u64;
            Some(TransferProgress { done_bytes: bytes * tenths / 10, total_bytes: bytes })
        };
        let (phase, progress) = match snap.status {
            RunStatus::Queued if t < PHASE_S => (CloudPhase::Provisioning, None),
            RunStatus::Queued if t < 2.0 * PHASE_S => (CloudPhase::Booting, None),
            RunStatus::Queued => (CloudPhase::Syncing, part(launched + 2.0 * PHASE_S, UPLOAD_BYTES)),
            RunStatus::Stopping => (CloudPhase::Releasing, None),
            RunStatus::Running => match trained {
                Some(end) if snap.at >= end + PHASE_S => (CloudPhase::Releasing, None),
                Some(end) if snap.at >= end => (CloudPhase::Collecting, part(end, WEIGHTS_BYTES)),
                _ => (CloudPhase::Training, None),
            },
            _ => (CloudPhase::Released, None),
        };
        let end = snap.finished.unwrap_or(snap.at);
        let cost = self.offer.price_per_hour.map(|p| r2((end - launched) / 3600.0 * p));
        let synced = (done > 0).then(|| snap.started.map(|s| rfc3339(s + done as f64 * epoch_s))).flatten();
        let ended_in = matches!(phase, CloudPhase::Releasing | CloudPhase::Released).then(|| {
            let ended = [snap.stop_requested, snap.finished].into_iter().flatten().fold(snap.at, f64::min);
            match (snap.started.filter(|&s| s <= ended), trained) {
                (_, Some(end)) if ended >= end => CloudPhase::Collecting,
                (Some(_), _) if snap.stop_requested == Some(ended) => CloudPhase::Collecting,
                (Some(_), _) => CloudPhase::Training,
                _ if ended - launched < PHASE_S => CloudPhase::Provisioning,
                _ if ended - launched < 2.0 * PHASE_S => CloudPhase::Booting,
                _ => CloudPhase::Syncing,
            }
        });
        RunCloud {
            connection_id: self.connection_id.clone(),
            provider: self.provider.clone(),
            offer: self.offer.clone(),
            instance_id: Some(self.instance_id.clone()),
            phase,
            progress,
            max_hours: self.max_hours,
            deadline: Some(rfc3339(launched + self.max_hours as f64 * 3600.0)),
            cost_usd: cost,
            synced,
            ended_in,
            unanswered_since: None,
        }
    }

    pub fn instance(&self, run_id: &str, snap: &Snap, cloud: &RunCloud) -> CloudInstance {
        let status = match cloud.phase {
            CloudPhase::Provisioning => CloudInstanceStatus::Launching,
            CloudPhase::Booting => CloudInstanceStatus::Starting,
            CloudPhase::Releasing => CloudInstanceStatus::Terminating,
            CloudPhase::Released | CloudPhase::Unknown => CloudInstanceStatus::Terminated,
            _ => CloudInstanceStatus::Running,
        };
        CloudInstance {
            id: self.instance_id.clone(),
            connection_id: self.connection_id.clone(),
            provider: self.provider.clone(),
            provider_ref: (status != CloudInstanceStatus::Launching).then(|| self.provider_ref.clone()),
            name: self.name.clone(),
            run_id: Some(run_id.into()),
            offer: self.offer.clone(),
            status,
            created: rfc3339(snap.created),
            ended: (!status.is_alive()).then(|| snap.finished.map(rfc3339)).flatten(),
            deadline: cloud.deadline.clone(),
            cost_usd: cloud.cost_usd,
            error: None,
        }
    }

    pub fn phase_line(&self, phase: CloudPhase, cost: Option<f64>) -> Option<String> {
        let provider_name = match self.provider.as_str() {
            "runpod" => "RunPod",
            "colab" => "Google Colab",
            "gcp" => "Google Cloud",
            "remote" => "Remote FOLO server",
            other => other,
        };
        Some(match phase {
            CloudPhase::Provisioning => format!("launching {} at {provider_name}", self.offer.gpu),
            CloudPhase::Booting => "waiting for the instance to start".into(),
            CloudPhase::Syncing => "uploading the dataset".into(),
            CloudPhase::Training => "the worker took the run".into(),
            CloudPhase::Collecting => "the run ended on the worker; copying its weights".into(),
            CloudPhase::Releasing => "terminating the instance".into(),
            CloudPhase::Released => cost.map_or_else(
                || "terminated the instance".into(),
                |c| format!("terminated the instance; it cost about ${c:.2}"),
            ),
            CloudPhase::Unknown => return None,
        })
    }
}

impl MockStore {
    pub(super) fn providers(&self) -> Result<Vec<CloudProvider>> {
        if self.cloud == MockCloud::Off {
            return Err(off());
        }
        Ok(folo_cloud::providers().iter().map(|p| p.info()).collect())
    }

    pub(super) fn connection(&self, id: &str) -> Result<CloudConnection> {
        self.providers()?;
        self.connections
            .read()
            .unwrap()
            .iter()
            .find(|c| c.id == id)
            .cloned()
            .ok_or_else(|| crate::cloud::connection_not_found(id))
    }

    pub(super) fn offers_of(c: &CloudConnection) -> Vec<CloudOffer> {
        match c.provider.as_str() {
            "remote" => vec![CloudOffer {
                id: "gpu".into(),
                gpu: "NVIDIA GeForce RTX 3090".into(),
                gpu_count: 1,
                vram_bytes: 24 << 30,
                price_per_hour: None,
                region: None,
                detail: None,
                availability: CloudAvailability::High,
            }],
            "colab" => colab_offers(),
            "gcp" => gcp_offers(),
            _ => offers(),
        }
    }

    pub(super) fn cloud_offer(&self, config: &TrainConfig, compute: &Compute) -> Result<CloudOffer> {
        crate::cloud::check_device(config)?;
        crate::cloud::check_limits(compute)?;
        let connection = self.connection(&compute.connection_id)?;
        if compute.swarm_size > 1 && connection.provider != "colab" {
            return Err(Error::bad_request("compute.swarm_size above 1 requires Google Colab"));
        }
        crate::cloud::find_offer(Self::offers_of(&connection), compute)
    }

    pub(super) fn instances(&self) -> Vec<CloudInstance> {
        let runs: Vec<_> = self.runs.read().unwrap().iter().map(|(r, _)| r.clone()).collect();
        let mut all: Vec<CloudInstance> = runs.into_iter().filter_map(|r| r.instance()).collect();
        all.sort_by(|a, b| {
            (b.status.is_alive(), &b.created, &b.id).cmp(&(a.status.is_alive(), &a.created, &a.id))
        });
        all
    }

    pub(super) fn connect_cloud_impl(&self, req: ConnectCloud) -> Result<CloudConnection> {
        let provider = self.providers()?.into_iter().find(|p| p.id == req.provider).ok_or_else(|| {
            Error::not_found("provider", &req.provider).hint("GET /api/cloud/providers lists the providers")
        })?;
        let mut list = self.connections.write().unwrap();
        let id = unique_id("cc", fnv1a(req.provider.as_bytes()) ^ unix_now().to_bits(), |id| {
            list.iter().any(|c| c.id == id)
        });
        let c = connect(req, &provider, id, &list, unix_now())?;
        list.push(c.clone());
        Ok(c)
    }

    pub(super) fn check_cloud_impl(&self, id: &str) -> Result<CloudConnection> {
        self.connection(id)?;
        let mut list = self.connections.write().unwrap();
        let c = list.iter_mut().find(|c| c.id == id).ok_or_else(|| crate::cloud::connection_not_found(id))?;
        c.checked = Some(rfc3339(unix_now()));
        Ok(c.clone())
    }

    pub(super) fn disconnect_cloud_impl(&self, id: &str) -> Result<()> {
        self.connection(id)?;
        let runs: Vec<_> = self
            .runs
            .read()
            .unwrap()
            .iter()
            .filter(|(r, _)| r.cloud().is_some_and(|c| c.connection_id == id))
            .map(|(r, _)| r.clone())
            .collect();
        let busy: Vec<String> = runs
            .into_iter()
            .filter(|r| r.is_active() || r.instance().is_some_and(|i| i.status.is_alive()))
            .map(|r| r.id.clone())
            .collect();
        if !busy.is_empty() {
            let msg = format!("connection '{id}' has active run(s) {}", busy.join(", "));
            return Err(Error::conflict("connection_in_use", msg).hint(
                "stop its runs and wait until GET /api/cloud/instances shows its instances terminated",
            ));
        }
        self.connections.write().unwrap().retain(|c| c.id != id);
        Ok(())
    }

    pub(super) fn terminate_instance_impl(&self, id: &str) -> Result<CloudInstance> {
        self.providers()?;
        let run = self
            .runs
            .read()
            .unwrap()
            .iter()
            .find(|(r, _)| r.cloud().is_some_and(|c| c.instance_id == id))
            .map(|(r, _)| r.clone())
            .ok_or_else(|| crate::cloud::instance_not_found(id))?;
        run.lose();
        Ok(run.instance().expect("a cloud run has its instance"))
    }
}
