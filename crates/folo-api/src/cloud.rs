//! Cloud compute (docs/CLOUD.md; docs/API.md, *Cloud compute* and *Uploads*): providers, connections, offers and
//! instances of `/api/cloud`, a run's `compute` request and `cloud` state, and the upload sessions a control plane
//! sends datasets and weights to a worker with.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{Dataset, DatasetFormat, Model, WorldDataset};

/// [`SystemResponse::features`](crate::SystemResponse::features): `/api/cloud` exists, `TrainConfig.compute` is honoured, runs carry `cloud` and streams send `cloud` events.
pub const FEATURE_CLOUD: &str = "cloud";
/// A controller can run one detector on several paid Colab runtimes.
pub const FEATURE_COLAB_SWARM: &str = "colab_swarm";
/// Maximum simultaneous runtimes in one Colab training run. Google may allow fewer.
pub const MAX_SWARM_SIZE: u32 = 8;

fn single_worker(n: &u32) -> bool {
    *n == 1
}
/// [`SystemResponse::features`](crate::SystemResponse::features): `/api/uploads` exists.
pub const FEATURE_UPLOADS: &str = "uploads";
/// [`SystemResponse::features`](crate::SystemResponse::features): `/metrics` takes `after_step` / `after_epoch`, `/logs` takes `after` and answers `total`, and `/weights` answers `Range` requests.
pub const FEATURE_RUN_CURSORS: &str = "run_cursors";
/// [`SystemResponse::features`](crate::SystemResponse::features): `POST /api/runs` takes `checkpoint`.
pub const FEATURE_RUN_CHECKPOINT: &str = "run_checkpoint";

/// Default of [`Compute::max_hours`].
pub const DEFAULT_MAX_HOURS: f32 = 12.0;
/// Smallest [`Compute::max_hours`] (15 minutes).
pub const MIN_MAX_HOURS: f32 = 0.25;
/// Largest [`Compute::max_hours`] (30 days).
pub const MAX_MAX_HOURS: f32 = 720.0;

defaults! { fn default_max_hours() -> f32 = DEFAULT_MAX_HOURS; }

api_enums! {
    /// Whether a connection's credentials work.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    CloudConnectionStatus {
        #[default] Ok => "The last check passed.",
        Error => "The last check failed; `error` says why.",
    }
    /// How likely an offer is to start now.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    CloudAvailability {
        High => "Plenty.", Medium => "Some.", Low => "Few left.",
        None => "None right now: launching would be refused.",
        #[default] #[serde(other)] Unknown => "The provider does not say (also a level this version does not know).",
    }
    /// Where an instance is in its life.
    #[serde(rename_all = "lowercase")]
    [Hash]
    CloudInstanceStatus {
        Launching => "The provider is being asked for it.",
        Starting => "The provider has it; its worker does not answer yet.",
        Running => "Its worker answers.",
        Terminating => "Termination was requested and is not confirmed yet (`error` says why when requests fail; they are retried).",
        Terminated => "The provider confirmed it is gone.",
        Lost => "The provider no longer has it although FOLO did not terminate it (it failed, or was removed elsewhere).",
        #[serde(other)] Unknown => "A status this version does not know (a newer server's). Counted as alive: it may cost money.",
    }
    /// Where a cloud run is in its lifecycle (docs/CLOUD.md).
    #[serde(rename_all = "lowercase")]
    [Hash, PartialOrd, Ord]
    CloudPhase {
        Provisioning => "Asking the provider for an instance.",
        Booting => "Waiting for the instance and its worker.",
        Syncing => "Uploading the dataset and weights.",
        Training => "The worker trains.",
        Collecting => "Copying the final weights back.",
        Releasing => "Terminating the instance.",
        Released => "Done: nothing of the run is left at the provider.",
        #[serde(other)] Unknown => "A phase this version does not know (a newer server's), so a client still reads the run. Never sent by this version.",
    }
    /// What an upload becomes.
    #[serde(rename_all = "lowercase")]
    [Hash]
    UploadKind {
        Dataset => "A tar archive of a dataset folder; registered as a dataset.",
        Model => "A `.folo` file; listed as a model.",
        #[serde(rename = "world_dataset")]
        WorldDataset => "A tar archive of a world episode dataset folder; registered as a world dataset.",
    }
}

impl CloudInstanceStatus {
    /// True until the instance is `terminated` or `lost`: it may still cost money.
    pub fn is_alive(self) -> bool {
        !matches!(self, CloudInstanceStatus::Terminated | CloudInstanceStatus::Lost)
    }
}

enum_str!(CloudPhase [ALL] {
    Provisioning => "provisioning", Booting => "booting", Syncing => "syncing", Training => "training",
    Collecting => "collecting", Releasing => "releasing", Released => "released",
} extra { Unknown => "unknown" });

/// `POST /api/cloud/connections` body.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConnectCloud {
    /// Provider id ([`CloudProvider::id`]).
    pub provider: String,
    /// Display name; empty means the provider's name (with ` 2`, ` 3`, ... when taken).
    #[serde(default)]
    pub name: String,
    /// A value per [`CloudField::key`]; empty values count as missing.
    #[serde(default)]
    pub values: BTreeMap<String, String>,
}

// Not derived: `values` holds credentials, which must not reach a log through `{:?}`.
impl std::fmt::Debug for ConnectCloud {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConnectCloud")
            .field("provider", &self.provider)
            .field("name", &self.name)
            .field("values", &self.values.keys().collect::<Vec<_>>())
            .finish()
    }
}

api_structs! {
    /// `GET /api/cloud/providers`.
    CloudProviderList { pub providers: Vec<CloudProvider> => "Every provider this server knows, in display order." }
    /// A kind of compute FOLO can use, with the fields a connection to it takes.
    [Eq]
    CloudProvider {
        pub id: String => "Stable id: `runpod`, `remote`.",
        pub name: String => "Display name, e.g. `RunPod`.",
        pub about: String => "One sentence on what it is.",
        #[serde(default)] pub docs_url: Option<String> => "Where its credentials are made (a page of the provider's console or docs), if there is one.",
        pub fields: Vec<CloudField> => "What a connection asks for, in form order.",
        pub provisions: bool => "It launches an instance per run and terminates it afterwards (`false`: it uses a machine that already runs).",
        pub self_terminates: bool => "Its instances terminate themselves after a run's deadline, also while this server is off.",
    }
    /// One field of a connection ([`CloudProvider::fields`], [`ConnectCloud::values`]).
    [Eq]
    CloudField {
        pub key: String => "Key in [`ConnectCloud::values`], e.g. `api_key`.",
        pub label: String => "Form label, e.g. `API key`.",
        pub secret: bool => "A credential: entered masked, never returned (connections show only a hint of it).",
        pub required: bool => "A connection cannot be made without it.",
        #[serde(default)] pub placeholder: Option<String> => "Example value.",
        #[serde(default)] pub help: Option<String> => "One line of help.",
    }
    /// `GET /api/cloud/connections`.
    CloudConnectionList { pub connections: Vec<CloudConnection> => "Connections, oldest first." }
    /// A provider with credentials.
    CloudConnection {
        pub id: String => "Opaque id, e.g. `cc_1f2e`.",
        pub provider: String => "Provider id.", pub name: String => "Display name.",
        pub created: String => "RFC 3339 creation time.", pub status: CloudConnectionStatus => "Result of the last check.",
        #[serde(default)] pub account: Option<String> => "Who the credentials belong to, as the provider names them (an email, a host); `null` when unknown.",
        #[serde(default)] pub balance_usd: Option<f64> => "The account's balance in US dollars, where the provider reports one.",
        #[serde(default)] pub error: Option<String> => "Why the last check failed (`status: error`).",
        #[serde(default)] pub note: Option<String> => "Something the user should know about a working connection (e.g. an unencrypted `http://` URL).",
        #[serde(default)] pub checked: Option<String> => "RFC 3339 time of the last check.",
        #[serde(default)] pub values: BTreeMap<String, String> =>
            "The connection's values by [`CloudField::key`]: fields that are not secret as entered, secrets as a hint (`••••` and their last 4 characters).",
    }
    /// `GET /api/cloud/connections/{id}/offers`.
    CloudOfferList {
        pub offers: Vec<CloudOffer> => "What the connection can run on, cheapest first (offers without a price first).",
        pub fetched: String => "RFC 3339 time the provider was asked (answers are cached for a minute).",
    }
    /// Something a connection can run on: a GPU type with its price.
    CloudOffer {
        pub id: String => "Opaque id, unique within the connection (`Compute.offer_id`).",
        pub gpu: String => "GPU name, e.g. `RTX 4090`.",
        #[serde(default = "crate::default_one_u32")] pub gpu_count: u32 => "GPUs of the instance (a run trains on one).",
        #[serde(default)] pub vram_bytes: u64 => "Memory of one GPU in bytes (0 when unknown).",
        #[serde(default)] pub price_per_hour: Option<f64> => "US dollars per hour. Absent for Colab compute units and for your own machine.",
        #[serde(default)] pub region: Option<String> => "Region or data centre, when the provider names one.",
        #[serde(default)] pub detail: Option<String> => "A qualifier of the offer, e.g. `Secure Cloud` or `Community Cloud`.",
        #[serde(default)] pub availability: CloudAvailability => "How likely it is to start now.",
    }
    /// `GET /api/cloud/instances`.
    CloudInstanceList { pub instances: Vec<CloudInstance> => "Instances that are alive, then those that ended in the last 7 days, newest first." }
    /// A machine FOLO launched at a provider.
    CloudInstance {
        pub id: String => "Opaque id, e.g. `ci_8a2f`.",
        pub connection_id: String => "The connection it was launched with.",
        pub provider: String => "Provider id.",
        #[serde(default)] pub provider_ref: Option<String> => "The provider's own id of it (a RunPod pod id), to find it in the provider's console; `null` while `launching`.",
        pub name: String => "Its name at the provider, `folo-<run id>-<nonce>`.",
        #[serde(default)] pub run_id: Option<String> => "The run it was launched for.",
        pub offer: CloudOffer => "What it is.", pub status: CloudInstanceStatus => "Where it is in its life.",
        pub created: String => "RFC 3339 time of the launch request.",
        #[serde(default)] pub ended: Option<String> => "RFC 3339 time it was confirmed gone.",
        #[serde(default)] pub deadline: Option<String> => "RFC 3339 time it is terminated at the latest (the run's `max_hours`).",
        #[serde(default)] pub cost_usd: Option<f64> => "Estimated cost so far in US dollars (`price_per_hour` times its lifetime); `null` without a price.",
        #[serde(default)] pub error: Option<String> => "The last failure of a provider request about it (e.g. a termination that is being retried).",
    }
    /// `TrainConfig.compute`: train on a cloud connection instead of this machine.
    Compute {
        pub connection_id: String => "The connection to run on.",
        pub offer_id: String => "One of its offers.",
        #[serde(default = "default_max_hours")] pub max_hours: f32 => "The run is stopped and its instance terminated after this many hours at the latest (0.25 to 720).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub disk_gb: Option<u32> =>
            "Disk of the instance in GB; `null` sizes it for the dataset (twice its size plus 20 GB).",
        #[serde(default = "crate::default_one_u32", skip_serializing_if = "single_worker")]
        #[cfg_attr(feature = "schema", schemars(range(min = 1, max = 8)))]
        pub swarm_size: u32 => "Colab GPU runtimes training one detector (1 to 8, default 1). More than one requires a paid account with a positive compute-unit balance. Each runtime consumes units.",
    }
    /// Bytes moved of a transfer ([`RunCloud::progress`]).
    [Copy, Default, Eq]
    TransferProgress {
        pub done_bytes: u64 => "Bytes sent or received so far.",
        pub total_bytes: u64 => "Bytes in total (0 when unknown).",
    }
    /// `Run.cloud` and the SSE `cloud` event: where a cloud run executes and how far it is.
    RunCloud {
        pub connection_id: String => "The connection it runs on.",
        pub provider: String => "Provider id.",
        pub offer: CloudOffer => "The offer it runs on, as it was when the run started.",
        #[serde(default)] pub instance_id: Option<String> => "Its instance (`GET /api/cloud/instances`); `null` before one is launched and for providers that launch none.",
        pub phase: CloudPhase => "Where it is.",
        #[serde(default)] pub progress: Option<TransferProgress> => "Progress of the phase's transfer (`syncing`, `collecting`), else `null`.",
        pub max_hours: f32 => "The run's time limit ([`Compute::max_hours`]).",
        #[serde(default)] pub deadline: Option<String> => "RFC 3339 time the limit ends; `null` until the instance exists.",
        #[serde(default)] pub cost_usd: Option<f64> => "Estimated cost so far in US dollars (final once `released`); `null` without a price.",
        #[serde(default)] pub synced: Option<String> => "RFC 3339 time `weights/last.folo` was last copied to this machine.",
        #[serde(default)] pub ended_in: Option<CloudPhase> =>
            "The phase the hand-over was in when the run ended (when it went to `releasing`): where a failed run failed, and which phases it never reached. `null` until then, and from servers before it.",
        #[serde(default)] pub unanswered_since: Option<String> =>
            "RFC 3339 time since when the worker has not answered while the run trains (it may still train there; the run fails as `cloud_instance_lost` when the worker stays silent and its instance is gone, or a remote server is silent for 10 minutes). `null` while it answers, and from servers before it.",
    }
    /// `RunEstimate.cost`: what a cloud run would cost.
    [Copy]
    CostEstimate {
        pub price_per_hour: f64 => "The offer's price, US dollars per hour.",
        pub est_usd: f64 => "`price_per_hour` times `est_total_s` (training only: booting and the upload come on top).",
        pub est_usd_low: f64 => "The same for `est_total_s_low`.",
        pub est_usd_high: f64 => "The same for `est_total_s_high`.",
        pub max_usd: f64 => "The most the run can cost: `price_per_hour` times `compute.max_hours`.",
    }
    /// `POST /api/uploads` body.
    [Eq]
    CreateUpload {
        pub kind: UploadKind => "What is uploaded.",
        pub name: String => "Name of the dataset or model.",
        #[serde(default)] pub format: DatasetFormat => "Dataset format (`kind: dataset`).",
        #[serde(default)] pub fingerprint: Option<String> =>
            "An opaque identity of the content (at most 128 characters). When the server already holds an upload of this kind with it, it answers with that (`existing`) and nothing needs to be sent.",
        #[serde(default)] pub bytes: Option<u64> => "Total bytes of the stream, when known (for progress; not checked).",
    }
    /// An upload session.
    [Eq]
    Upload {
        pub id: String => "Opaque id, e.g. `up_5c1d`.",
        pub kind: UploadKind => "What is uploaded.", pub name: String => "Name of the dataset or model.",
        pub part: u32 => "Index of the next part the server expects (0-based).",
        pub received_bytes: u64 => "Bytes received so far.",
        pub max_part_bytes: u64 => "Largest part the server takes, in bytes.",
        pub expires: String => "RFC 3339 time the session is dropped unless a part arrives first.",
    }
    /// `POST /api/uploads` response: a session to send parts to, or what the server already has for the fingerprint.
    UploadCreated {
        #[serde(default)] pub upload: Option<Upload> => "The new session (`201`); `null` when `existing` is set.",
        #[serde(default)] pub existing: Option<Uploaded> => "The dataset or model already uploaded with this fingerprint (`200`).",
    }
    /// What an upload became (`POST /api/uploads/{id}/complete`): exactly one of the fields.
    [Default]
    Uploaded {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub dataset: Option<Dataset> => "The registered dataset (`kind: dataset`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub model: Option<Model> => "The listed model (`kind: model`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub world_dataset: Option<WorldDataset> => "The registered world dataset (`kind: world_dataset`).",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connect_debug_hides_values() {
        let c = ConnectCloud {
            provider: "runpod".into(),
            name: String::new(),
            values: BTreeMap::from([("api_key".to_string(), "rpa_SECRET".to_string())]),
        };
        let shown = format!("{c:?}");
        assert!(shown.contains("api_key") && !shown.contains("SECRET"), "{shown}");
    }

    #[test]
    fn compute_defaults_and_phase_spellings() {
        let c: Compute = serde_json::from_str(r#"{"connection_id":"cc_1","offer_id":"o"}"#).unwrap();
        assert_eq!((c.max_hours, c.disk_gb), (DEFAULT_MAX_HOURS, None));
        assert_eq!(c.swarm_size, 1);
        assert!(!serde_json::to_string(&c).unwrap().contains("swarm_size"));
        let multi = Compute { swarm_size: 3, ..c.clone() };
        let value = serde_json::to_value(&multi).unwrap();
        assert_eq!(value["swarm_size"], 3);
        assert_eq!(serde_json::from_value::<Compute>(value).unwrap(), multi);
        assert!(!serde_json::to_string(&c).unwrap().contains("disk_gb"));
        for p in CloudPhase::ALL {
            assert_eq!(serde_json::to_value(p).unwrap(), p.as_str());
        }
        assert!(CloudPhase::Syncing < CloudPhase::Training);
        assert!(CloudInstanceStatus::Terminating.is_alive() && !CloudInstanceStatus::Lost.is_alive());
        assert_eq!(serde_json::from_str::<CloudPhase>(r#""migrating""#).unwrap(), CloudPhase::Unknown);
        let status: CloudInstanceStatus = serde_json::from_str(r#""paused""#).unwrap();
        assert!(status == CloudInstanceStatus::Unknown && status.is_alive());
        assert_eq!(
            serde_json::from_str::<CloudAvailability>(r#""plenty""#).unwrap(),
            CloudAvailability::Unknown
        );
    }
}
