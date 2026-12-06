//! [`Gcp`] as a [`Provider`]: check project/zone, list GPU offers, ensure firewall, launch/poll/find/delete GCE VMs.

use std::collections::BTreeMap;
use std::time::Instant;

use folo_api::{CloudOffer, CloudProvider};
use serde_json::json;

use super::offers::parse_offer;
use super::{
    AccessConfig, COMPUTE_SCOPE, CreateInstance, DEFAULT_ZONE, Disk, DiskInit, FIREWALL_NAME,
    GUEST_ATTR_CERT_KEY, GUEST_ATTR_FAILED_KEY, GUEST_ATTR_NAMESPACE, GceDuration, GceOperation, Gcp,
    GuestAccelerator, GuestAttributes, GuestState, IMAGE_ENV, Instance, InstanceList, LABEL_NAME,
    MAX_OP_POLLS, METADATA_TOKEN_KEY, Metadata, MetadataItem, NetworkInterface, PROJECT_FIELD, Scheduling,
    Tags, WORKER_TAG, ZONE_FIELD, bootstrap_script, gce_name,
};
use crate::bootstrap;
use crate::google_auth::{CREDENTIALS_FIELD, Credentials, STATIC_TOKEN_NOTE};
use crate::{
    Account, Error, ErrorKind, InstanceState, LaunchSpec, Provider, Result, Values, WORKER_BASE_URL_FIELD,
    WORKER_PORT, cloud_field,
};

impl Provider for Gcp {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "gcp".into(),
            name: "Google Cloud".into(),
            about:
                "Launches an on-demand or Spot GPU VM on Google Compute Engine (uses your GCP project and \
                    credits) with native HTTPS and terminates it when the run ends."
                    .into(),
            docs_url: Some("https://console.cloud.google.com/compute/instances".into()),
            fields: vec![
                cloud_field(
                    PROJECT_FIELD,
                    "Project ID",
                    false,
                    true,
                    Some("my-folo-project"),
                    "Google Cloud project ID with Compute Engine API enabled and GPU quota.",
                ),
                cloud_field(
                    ZONE_FIELD,
                    "Zone",
                    false,
                    false,
                    Some(DEFAULT_ZONE),
                    "Compute Engine zone where GPU VMs launch (defaults to us-central1-a).",
                ),
                cloud_field(
                    CREDENTIALS_FIELD,
                    "Credentials JSON or token",
                    true,
                    true,
                    Some("{\"type\":\"authorized_user\",…}"),
                    "Contents of application_default_credentials.json (`gcloud auth application-default login`), \
                     a Service Account JSON key, or an OAuth2 access token.",
                ),
                cloud_field(
                    WORKER_BASE_URL_FIELD,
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
        }
    }

    fn check(&self, values: &Values) -> Result<Account> {
        let (project, zone, creds) = self.parse_connection(values)?;
        if let Some(url) = values.get(WORKER_BASE_URL_FIELD) {
            bootstrap::check_base_url(url)?;
        }
        let base_url = crate::worker_base_url(values, env!("CARGO_PKG_VERSION"));
        bootstrap::check_base_url(&base_url)?;
        let token = self.token(&creds)?;
        let url = format!("{}/projects/{project}/zones/{zone}", self.compute_base);
        let reply = self.api.get_with_headers(&url, &token, &[], &creds.secrets())?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let mut notes = Vec::new();
        if creds.is_static_token() {
            notes.push(STATIC_TOKEN_NOTE.to_string());
        }
        if let Some(problem) = self.download_problem(&base_url) {
            notes.push(sentence(&problem));
        }
        let label = match creds.email() {
            Some(email) => format!("{project} ({zone}) · {email}"),
            None => format!("{project} ({zone})"),
        };
        Ok(Account {
            label: Some(label),
            balance_usd: None,
            note: (!notes.is_empty()).then(|| notes.join(" ")),
        })
    }

    fn offers(&self, values: &Values) -> Result<Vec<CloudOffer>> {
        let (project, zone, creds) = self.parse_connection(values)?;
        let token = self.token(&creds)?;
        self.catalog(&token, &creds, &project, &zone)
    }

    fn launch(&self, values: &Values, spec: &LaunchSpec) -> Result<String> {
        let (project, zone, creds) = self.parse_connection(values)?;
        let (profile, tier) = parse_offer(&spec.offer_id).ok_or_else(|| {
            Error::new(
                ErrorKind::NoOffer,
                format!(
                    "Google Cloud has no offer `{}` (offers are `<accelerator>@spot` or `<accelerator>@standard`)",
                    spec.offer_id
                ),
            )
        })?;
        if spec.token.is_empty() {
            return Err(Error::new(ErrorKind::Invalid, "a worker needs a token"));
        }
        if spec.disk_gb == 0 {
            return Err(Error::new(ErrorKind::Invalid, "a GCE VM needs at least 1 GB of disk"));
        }
        let startup = bootstrap_script(&spec.worker_base_url, WORKER_PORT, spec.lifetime_s)?;
        if let Some(problem) = self.download_problem(&spec.worker_base_url) {
            return Err(Error::new(ErrorKind::NoWorker, problem));
        }
        let token = self.token(&creds)?;
        self.ensure_firewall(&token, &creds, &project)?;

        let vm_name = gce_name(&spec.name);
        let image = std::env::var(IMAGE_ENV)
            .ok()
            .filter(|i| !i.trim().is_empty())
            .map(|i| i.trim().to_string())
            .unwrap_or_else(|| profile.default_image.to_string());
        let guest_accelerators = if profile.attach_accelerator {
            vec![GuestAccelerator {
                accelerator_type: format!("zones/{zone}/acceleratorTypes/{}", profile.accelerator),
                accelerator_count: 1,
            }]
        } else {
            Vec::new()
        };
        // Deep Learning VM images require at least 50 GB boot disk.
        let disk_gb = spec.disk_gb.max(50);
        let max_run_s = spec.lifetime_s.saturating_add(bootstrap::GRACE_S);
        let body = CreateInstance {
            name: &vm_name,
            machine_type: format!("zones/{zone}/machineTypes/{}", profile.machine_type),
            guest_accelerators,
            scheduling: Scheduling {
                on_host_maintenance: "TERMINATE",
                automatic_restart: false,
                provisioning_model: tier.provisioning_model(),
                instance_termination_action: "DELETE",
                max_run_duration: GceDuration { seconds: max_run_s.to_string() },
            },
            disks: vec![Disk {
                boot: true,
                auto_delete: true,
                initialize_params: DiskInit {
                    source_image: image,
                    disk_size_gb: disk_gb.to_string(),
                    disk_type: format!("zones/{zone}/diskTypes/pd-balanced"),
                },
            }],
            network_interfaces: vec![NetworkInterface {
                network: "global/networks/default",
                access_configs: vec![AccessConfig { kind: "ONE_TO_ONE_NAT", name: "External NAT" }],
            }],
            tags: Tags { items: vec![WORKER_TAG] },
            labels: BTreeMap::from([(LABEL_NAME, vm_name.clone())]),
            metadata: Metadata {
                items: vec![
                    MetadataItem { key: "enable-guest-attributes", value: "TRUE".into() },
                    MetadataItem { key: "install-nvidia-driver", value: "True".into() },
                    MetadataItem { key: METADATA_TOKEN_KEY, value: spec.token.clone() },
                    MetadataItem { key: "startup-script", value: startup },
                ],
            },
        };
        let url = format!("{}/projects/{project}/zones/{zone}/instances", self.compute_base);
        let mut extra = creds.secrets();
        extra.push(&spec.token);
        let reply = self.api.post_with_secrets(&url, &token, &body, &extra)?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let op: GceOperation = reply.json()?;
        let op_prefix = format!("{}/projects/{project}/zones/{zone}/operations", self.compute_base);
        self.wait_operation(&token, &creds, &op_prefix, op, false)?;
        Ok(vm_name)
    }

    fn state(&self, values: &Values, provider_ref: &str) -> Result<InstanceState> {
        let (project, zone, creds) = self.parse_connection(values)?;
        check_vm_name(provider_ref)?;
        let token = self.token(&creds)?;
        let url = format!("{}/projects/{project}/zones/{zone}/instances/{provider_ref}", self.compute_base);
        let reply = self.api.get_with_headers(&url, &token, &[], &creds.secrets())?;
        if reply.status == 404 {
            return Ok(InstanceState::Gone);
        }
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let inst: Instance = reply.json()?;
        match inst.status.as_str() {
            "PROVISIONING" | "STAGING" => Ok(InstanceState::Starting),
            "RUNNING" => {
                let Some(ip) = inst.external_ip() else {
                    return Ok(InstanceState::Starting);
                };
                match self.guest_state(&token, &creds, &project, &zone, provider_ref)? {
                    GuestState::Failed => Ok(InstanceState::Stopped),
                    GuestState::Ready(cert_pem) => Ok(InstanceState::Running {
                        url: format!("https://{ip}:{WORKER_PORT}"),
                        tls_ca_pem: Some(cert_pem),
                    }),
                    GuestState::Starting => Ok(InstanceState::Starting),
                }
            }
            "STOPPING" | "STOPPED" | "SUSPENDING" | "SUSPENDED" | "TERMINATED" => Ok(InstanceState::Stopped),
            other => Err(Error::new(
                ErrorKind::Unavailable,
                format!(
                    "Google Cloud reports VM {provider_ref} as `{}`, a status FOLO does not know",
                    reply.scrub(other)
                ),
            )),
        }
    }

    fn find(&self, values: &Values, name: &str) -> Result<Vec<String>> {
        let (project, zone, creds) = self.parse_connection(values)?;
        let token = self.token(&creds)?;
        let sanitized = gce_name(name);
        let filter = folo_client::encode(&format!("labels.{LABEL_NAME}={sanitized}"));
        let url = format!("{}/projects/{project}/zones/{zone}/instances?filter={filter}", self.compute_base);
        let reply = self.api.get_with_headers(&url, &token, &[], &creds.secrets())?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let list: InstanceList = reply.json()?;
        // Include TERMINATED/stopped VMs as well: in GCE a stopped VM still exists and bills for its boot disk until deleted.
        let mut ids = Vec::new();
        for inst in list.items {
            check_vm_name(&inst.name)?;
            ids.push(inst.name);
        }
        Ok(ids)
    }

    fn terminate(&self, values: &Values, provider_ref: &str) -> Result<()> {
        let (project, zone, creds) = self.parse_connection(values)?;
        check_vm_name(provider_ref)?;
        self.guest_attr_cache.lock().unwrap().remove(&format!("{project}/{zone}/{provider_ref}"));
        let token = self.token(&creds)?;
        let url = format!("{}/projects/{project}/zones/{zone}/instances/{provider_ref}", self.compute_base);
        let reply = self.api.delete_with_headers(&url, &token, &[], &creds.secrets())?;
        if reply.status == 404 {
            return Ok(());
        }
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        if !reply.body.is_empty()
            && let Ok(op) = serde_json::from_slice::<GceOperation>(&reply.body)
            && !op.name.is_empty()
        {
            let op_prefix = format!("{}/projects/{project}/zones/{zone}/operations", self.compute_base);
            self.wait_operation(&token, &creds, &op_prefix, op, true)?;
        }
        Ok(())
    }
}

impl Gcp {
    fn parse_connection(&self, values: &Values) -> Result<(String, String, Credentials)> {
        let creds = Credentials::from_values(values, self.default_token_uri())?;
        let project = values
            .get(PROJECT_FIELD)
            .or_else(|| creds.quota_project_id())
            .ok_or_else(|| Error::new(ErrorKind::Invalid, format!("`{PROJECT_FIELD}` is required")))?;
        check_gcp_id(PROJECT_FIELD, project)?;
        let zone = values.get(ZONE_FIELD).unwrap_or(DEFAULT_ZONE);
        check_gcp_id(ZONE_FIELD, zone)?;
        Ok((project.to_string(), zone.to_string(), creds))
    }

    fn token(&self, creds: &Credentials) -> Result<String> {
        self.tokens.access_token(&self.api, creds, COMPUTE_SCOPE, self.token_url_override.as_deref())
    }

    fn wait_operation(
        &self,
        initial_token: &str,
        creds: &Credentials,
        op_prefix: &str,
        mut op: GceOperation,
        ignore_not_found: bool,
    ) -> Result<()> {
        let mut last_token = initial_token.to_string();
        for _ in 0..MAX_OP_POLLS {
            if op.status == "DONE" {
                if let Some(err) = op.error
                    && !err.errors.is_empty()
                {
                    if ignore_not_found && err.errors.iter().all(|e| e.code == "RESOURCE_NOT_FOUND") {
                        return Ok(());
                    }
                    let summary = err
                        .errors
                        .iter()
                        .map(|e| match (e.code.is_empty(), e.message.is_empty()) {
                            (false, false) => format!("{}: {}", e.code, e.message),
                            (false, true) => e.code.clone(),
                            (true, false) => e.message.clone(),
                            (true, true) => "unknown error".into(),
                        })
                        .collect::<Vec<_>>()
                        .join("; ");
                    let mut secrets = creds.secrets();
                    secrets.push(last_token.as_str());
                    let scrubbed = crate::scrub(&summary, secrets.iter().copied());
                    let is_refused = err.errors.iter().any(|e| {
                        matches!(
                            e.code.as_str(),
                            "QUOTA_EXCEEDED"
                                | "ZONE_RESOURCE_POOL_EXHAUSTED"
                                | "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS"
                                | "RESOURCE_IN_USE_BY_ANOTHER_RESOURCE"
                                | "CONDITION_NOT_MET"
                                | "INVALID_FIELD_VALUE"
                                | "RESOURCE_ALREADY_EXISTS"
                        )
                    });
                    let kind = if is_refused && !ignore_not_found {
                        ErrorKind::Refused
                    } else {
                        ErrorKind::Unavailable
                    };
                    return Err(Error::new(kind, format!("Google Cloud operation failed: {scrubbed}")));
                }
                return Ok(());
            }
            if op.name.is_empty() {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    "Google Cloud returned an incomplete operation without a name",
                ));
            }
            std::thread::sleep(self.op_poll_interval);
            // Refresh the OAuth token inside the poll loop and always map poll failures to `Unavailable`
            // so the control plane keeps its ledger entry armed when an accepted create's outcome is unknown.
            last_token = self.token(creds).map_err(|e| Error::new(ErrorKind::Unavailable, e.message))?;
            let url = format!("{op_prefix}/{}", folo_client::encode(&op.name));
            let reply = self.api.get_with_headers(&url, &last_token, &[], &creds.secrets())?;
            if !reply.is_success() {
                let err = self.failure(&reply, creds);
                return Err(Error::new(ErrorKind::Unavailable, err.message));
            }
            op = reply.json()?;
        }
        Err(Error::new(ErrorKind::Unavailable, "Google Cloud operation timed out"))
    }

    fn ensure_firewall(&self, token: &str, creds: &Credentials, project: &str) -> Result<()> {
        let get_url = format!("{}/projects/{project}/global/firewalls/{FIREWALL_NAME}", self.compute_base);
        let reply = self.api.get_with_headers(&get_url, token, &[], &creds.secrets())?;
        if reply.is_success() {
            return Ok(());
        }
        if reply.status != 404 {
            if reply.status == 403 {
                return Ok(());
            }
            return Err(self.failure(&reply, creds));
        }
        let post_url = format!("{}/projects/{project}/global/firewalls", self.compute_base);
        let rule = json!({
            "name": FIREWALL_NAME,
            "description": "Allow HTTPS traffic to FOLO cloud worker port 7878",
            "network": "global/networks/default",
            "direction": "INGRESS",
            "priority": 1000,
            "sourceRanges": ["0.0.0.0/0"],
            "targetTags": [WORKER_TAG],
            "allowed": [{ "IPProtocol": "tcp", "ports": [WORKER_PORT.to_string()] }],
        });
        let created = self.api.post_with_secrets(&post_url, token, &rule, &creds.secrets())?;
        match created.status {
            200..=299 => {
                if !created.body.is_empty()
                    && let Ok(op) = serde_json::from_slice::<GceOperation>(&created.body)
                    && !op.name.is_empty()
                {
                    let op_prefix = format!("{}/projects/{project}/global/operations", self.compute_base);
                    if let Err(err) = self.wait_operation(token, creds, &op_prefix, op, false) {
                        // Tolerate a concurrent create race if the firewall rule now exists.
                        let fresh_token = self.token(creds).unwrap_or_else(|_| token.to_string());
                        if self
                            .api
                            .get_with_headers(&get_url, &fresh_token, &[], &creds.secrets())
                            .is_ok_and(|r| r.is_success())
                        {
                            return Ok(());
                        }
                        return Err(err);
                    }
                }
                Ok(())
            }
            409 | 403 => Ok(()),
            _ => Err(self.failure(&created, creds)),
        }
    }

    fn guest_state(
        &self,
        token: &str,
        creds: &Credentials,
        project: &str,
        zone: &str,
        name: &str,
    ) -> Result<GuestState> {
        let cache_key = format!("{project}/{zone}/{name}");
        if !self.guest_attr_interval.is_zero() {
            let guard = self.guest_attr_cache.lock().unwrap();
            if let Some((at, cached)) = guard.get(&cache_key)
                && at.elapsed() < self.guest_attr_interval
            {
                return Ok(cached.clone());
            }
        }
        let url = format!(
            "{}/projects/{project}/zones/{zone}/instances/{name}/getGuestAttributes?queryPath={GUEST_ATTR_NAMESPACE}/",
            self.compute_base
        );
        let reply = self.api.get_with_headers(&url, token, &[], &creds.secrets())?;
        let state = if reply.status == 404 {
            GuestState::Starting
        } else if !reply.is_success() {
            return Err(self.failure(&reply, creds));
        } else {
            let attrs: GuestAttributes = reply.json()?;
            let items: Vec<_> = attrs.query_value.into_iter().flat_map(|q| q.items).collect();
            if items.iter().any(|i| i.key == GUEST_ATTR_FAILED_KEY && !i.value.trim().is_empty()) {
                GuestState::Failed
            } else {
                let cert = items
                    .into_iter()
                    .find(|i| i.key == GUEST_ATTR_CERT_KEY)
                    .map(|i| i.value)
                    .filter(|pem| pem.contains("BEGIN CERTIFICATE"));
                match cert {
                    Some(pem) => GuestState::Ready(pem),
                    None => GuestState::Starting,
                }
            }
        };
        if !self.guest_attr_interval.is_zero() {
            let mut guard = self.guest_attr_cache.lock().unwrap();
            if guard.len() >= 64 {
                let min_iv = self.guest_attr_interval;
                guard.retain(|_, (at, _)| at.elapsed() < min_iv);
            }
            guard.insert(cache_key, (Instant::now(), state.clone()));
        }
        Ok(state)
    }
}

fn check_gcp_id(field: &str, value: &str) -> Result<()> {
    let valid = !value.is_empty()
        && value.len() <= 63
        && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && value.bytes().next().is_some_and(|b| b.is_ascii_lowercase())
        && value.bytes().last().is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    valid.then_some(()).ok_or_else(|| {
        Error::new(
            ErrorKind::Invalid,
            format!("`{field}` must be lowercase letters, digits and hyphens (got `{value}`)"),
        )
    })
}

fn check_vm_name(name: &str) -> Result<()> {
    check_gcp_id("instance", name)
}

fn sentence(message: &str) -> String {
    let mut chars = message.chars();
    let first = chars.next().map(|c| c.to_uppercase().collect::<String>()).unwrap_or_default();
    format!("{first}{}.", chars.as_str().trim_end_matches('.'))
}
