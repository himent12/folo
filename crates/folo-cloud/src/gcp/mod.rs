//! Google Cloud Compute Engine provider (`gcp`, docs/CLOUD.md): launches on-demand or Spot GPU VMs with
//! native HTTPS (`folo serve --tls-cert --tls-key`, cert verified via GCE Guest Attributes) and deadline
//! self-termination.

mod offers;
mod provider;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::bootstrap;
use crate::google_auth::{DEFAULT_TOKEN_URI, TokenCache};
use crate::http::Api;
use crate::{Error, ErrorKind, WorkerDownload};

/// Compute Engine REST API base URL.
pub const COMPUTE_BASE_URL: &str = "https://compute.googleapis.com/compute/v1";
/// OAuth2 scope needed to check zones, list GPU types, ensure firewall rules, and launch/delete VMs.
pub const COMPUTE_SCOPE: &str = "https://www.googleapis.com/auth/compute";
/// Default zone when the connection leaves `zone` blank.
pub const DEFAULT_ZONE: &str = "us-central1-a";
/// Default GCP Deep Learning VM image with NVIDIA drivers preinstalled.
pub const IMAGE: &str =
    "projects/deeplearning-platform-release/global/images/family/common-cu129-ubuntu-2204-nvidia-580";
/// Overrides [`IMAGE`] for testing or custom GPU images.
pub const IMAGE_ENV: &str = "FOLO_CLOUD_GCP_IMAGE";
/// Network tag + firewall rule allowing inbound HTTPS to FOLO workers on port 7878.
pub const WORKER_TAG: &str = "folo-worker";
pub const FIREWALL_NAME: &str = "folo-worker-allow-7878";

pub(crate) const PROJECT_FIELD: &str = "project";
pub(crate) const ZONE_FIELD: &str = "zone";
pub(crate) const LABEL_NAME: &str = "folo-name";
pub(crate) const METADATA_TOKEN_KEY: &str = "folo-token";
pub(crate) const GUEST_ATTR_NAMESPACE: &str = "folo";
pub(crate) const GUEST_ATTR_CERT_KEY: &str = "tls-cert";

/// Google Cloud Compute Engine provider (`id: "gcp"`).
#[derive(Clone)]
pub struct Gcp {
    pub(crate) api: Api,
    pub(crate) compute_base: String,
    pub(crate) token_url_override: Option<String>,
    pub(crate) check_download: bool,
    pub(crate) tokens: Arc<TokenCache>,
}

impl std::fmt::Debug for Gcp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gcp").field("compute_base", &self.compute_base).finish_non_exhaustive()
    }
}

impl Default for Gcp {
    fn default() -> Gcp {
        Gcp::new()
    }
}

impl Gcp {
    /// The provider talking to Google Cloud Compute Engine.
    pub fn new() -> Gcp {
        Gcp {
            api: Api::new("Google Cloud"),
            compute_base: COMPUTE_BASE_URL.into(),
            token_url_override: None,
            check_download: true,
            tokens: Arc::new(TokenCache::default()),
        }
    }

    /// A provider aimed at a test fixture instead of Google Cloud (`check_download: false`).
    #[cfg(test)]
    pub(crate) fn with_urls(compute_base: impl Into<String>, token_url: impl Into<String>) -> Gcp {
        Gcp {
            api: Api::new("Google Cloud"),
            compute_base: compute_base.into().trim_end_matches('/').into(),
            token_url_override: Some(token_url.into()),
            check_download: false,
            tokens: Arc::new(TokenCache::default()),
        }
    }

    pub(crate) fn default_token_uri(&self) -> &str {
        self.token_url_override.as_deref().unwrap_or(DEFAULT_TOKEN_URI)
    }

    pub(crate) fn download_problem(&self, base_url: &str) -> Option<String> {
        self.check_download.then(|| crate::worker_download(base_url)).and_then(|d| d.problem())
    }

    pub(crate) fn failure(
        &self,
        reply: &crate::http::Reply,
        creds: &crate::google_auth::Credentials,
    ) -> Error {
        let detail = parse_google_error(reply).map(|d| crate::scrub(&d, creds.secrets()));
        let with_detail = |base: &str| match &detail {
            Some(d) => format!("{base}: {d}"),
            None => base.to_string(),
        };
        match reply.status {
            401 => Error::new(ErrorKind::Auth, with_detail("Google Cloud rejected the credentials")),
            403 => {
                let lower = detail.as_deref().unwrap_or_default().to_ascii_lowercase();
                if lower.contains("billing") || lower.contains("quota") || lower.contains("not enabled") {
                    Error::new(ErrorKind::Refused, with_detail("Google Cloud refused the request"))
                } else {
                    Error::new(
                        ErrorKind::Auth,
                        with_detail("Google Cloud denied permission (check IAM roles and OAuth scopes)"),
                    )
                }
            }
            400 | 404 | 409 | 412 => {
                Error::new(ErrorKind::Refused, with_detail("Google Cloud refused the request"))
            }
            429 => Error::new(ErrorKind::Refused, with_detail("Google Cloud rate-limited the request")),
            _ => Error::new(
                ErrorKind::Unavailable,
                with_detail(&format!("Google Cloud answered {}", reply.status)),
            ),
        }
    }
}

#[derive(Deserialize)]
struct GoogleErrorEnvelope {
    error: Option<GoogleErrorBody>,
}

#[derive(Deserialize)]
struct GoogleErrorBody {
    message: Option<String>,
    status: Option<String>,
}

pub(crate) fn parse_google_error(reply: &crate::http::Reply) -> Option<String> {
    let parsed = serde_json::from_slice::<GoogleErrorEnvelope>(&reply.body).ok()?;
    let body = parsed.error?;
    let raw = match (body.status, body.message) {
        (Some(s), Some(m)) if !m.trim().is_empty() => format!("{s}: {}", m.trim()),
        (_, Some(m)) if !m.trim().is_empty() => m.trim().to_string(),
        (Some(s), _) if !s.trim().is_empty() => s.trim().to_string(),
        _ => return None,
    };
    Some(reply.scrub(&raw))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CreateInstance<'a> {
    pub name: &'a str,
    pub machine_type: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub guest_accelerators: Vec<GuestAccelerator>,
    pub scheduling: Scheduling<'a>,
    pub disks: Vec<Disk>,
    pub network_interfaces: Vec<NetworkInterface<'a>>,
    pub service_accounts: Vec<ServiceAccount<'a>>,
    pub tags: Tags<'a>,
    pub labels: std::collections::BTreeMap<&'a str, String>,
    pub metadata: Metadata<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GuestAccelerator {
    pub accelerator_type: String,
    pub accelerator_count: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Scheduling<'a> {
    pub on_host_maintenance: &'a str,
    pub automatic_restart: bool,
    pub provisioning_model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_termination_action: Option<&'a str>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Disk {
    pub boot: bool,
    pub auto_delete: bool,
    pub initialize_params: DiskInit,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DiskInit {
    pub source_image: String,
    pub disk_size_gb: String,
    pub disk_type: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NetworkInterface<'a> {
    pub network: &'a str,
    pub access_configs: Vec<AccessConfig<'a>>,
}

#[derive(Serialize)]
pub(crate) struct AccessConfig<'a> {
    #[serde(rename = "type")]
    pub kind: &'a str,
    pub name: &'a str,
}

#[derive(Serialize)]
pub(crate) struct ServiceAccount<'a> {
    pub email: &'a str,
    pub scopes: Vec<&'a str>,
}

#[derive(Serialize)]
pub(crate) struct Tags<'a> {
    pub items: Vec<&'a str>,
}

#[derive(Serialize)]
pub(crate) struct Metadata<'a> {
    pub items: Vec<MetadataItem<'a>>,
}

#[derive(Serialize)]
pub(crate) struct MetadataItem<'a> {
    pub key: &'a str,
    pub value: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Instance {
    pub name: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub network_interfaces: Vec<InstanceNet>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct InstanceNet {
    #[serde(default)]
    pub access_configs: Vec<InstanceAccess>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct InstanceAccess {
    #[serde(rename = "natIP")]
    pub nat_ip: Option<String>,
}

impl Instance {
    pub fn external_ip(&self) -> Option<&str> {
        self.network_interfaces
            .iter()
            .flat_map(|n| &n.access_configs)
            .find_map(|a| a.nat_ip.as_deref())
            .filter(|ip| !ip.trim().is_empty())
    }
}

#[derive(Deserialize)]
pub(crate) struct InstanceList {
    #[serde(default)]
    pub items: Vec<Instance>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GuestAttributes {
    pub query_value: Option<GuestQueryValue>,
}

#[derive(Deserialize)]
pub(crate) struct GuestQueryValue {
    #[serde(default)]
    pub items: Vec<GuestAttrItem>,
}

#[derive(Deserialize)]
pub(crate) struct GuestAttrItem {
    pub key: String,
    pub value: String,
}

/// Sanitizes a FOLO instance name (`folo-run_abc-1234`) into a valid GCE RFC-1035 instance name / label value.
pub(crate) fn gce_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(63));
    for c in raw.chars() {
        let lower = c.to_ascii_lowercase();
        let ch = if lower.is_ascii_lowercase() || lower.is_ascii_digit() { lower } else { '-' };
        if out.is_empty() && !ch.is_ascii_lowercase() {
            out.push('f');
        }
        if out.len() < 63 {
            out.push(ch);
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() { "folo-worker".into() } else { out }
}

/// Startup script run on a GCE GPU VM: arms self-deletion watchdog, configures Vulkan + NVIDIA ICD,
/// installs `folo`, generates a self-signed TLS cert for its external IP, publishes the cert PEM in GCE
/// Guest Attributes, and launches `folo serve --tls-cert --tls-key`.
pub(crate) fn bootstrap_script(base_url: &str, port: u16, lifetime_s: u64) -> crate::Result<String> {
    bootstrap::check_base_url(base_url)?;
    let base = bootstrap::quote(base_url.trim_end_matches('/'));
    let watchdog_s = lifetime_s.saturating_add(bootstrap::GRACE_S);
    Ok(format!(
        r#"#!/bin/bash
# A FOLO Google Cloud worker (generated by folo-cloud; docs/CLOUD.md).
set -euo pipefail

BASE={base}
PORT={port}
META="http://metadata.google.internal/computeMetadata/v1"

log() {{ printf '[folo-gcp-worker] %s %s\n' "$(date -u +%H:%M:%S)" "$*"; }}
meta() {{ curl -fsS -H "Metadata-Flavor: Google" "$META/$1"; }}

self_terminate() {{
  local inst zone proj tok
  inst="$(meta instance/name || true)"
  zone="$(meta instance/zone | awk -F/ '{{print $NF}}' || true)"
  proj="$(meta project/project-id || true)"
  tok="$(meta instance/service-accounts/default/token 2>/dev/null | sed -n 's/.*"access_token":"\([^"]*\)".*/\1/p' || true)"
  if [ -n "$inst" ] && [ -n "$zone" ] && [ -n "$proj" ] && [ -n "$tok" ]; then
    curl -fsS -X DELETE -H "Authorization: Bearer $tok" \
      "https://compute.googleapis.com/compute/v1/projects/$proj/zones/$zone/instances/$inst" >/dev/null && return 0
  fi
  if command -v gcloud >/dev/null 2>&1 && [ -n "$inst" ] && [ -n "$zone" ]; then
    gcloud compute instances delete "$inst" --zone="$zone" --quiet && return 0
  fi
  return 1
}}

terminate_instance() {{
  local attempt
  for attempt in 1 2 3 4 5; do
    log "terminating this GCE instance (attempt $attempt)"
    if self_terminate; then
      return 0
    fi
    sleep 30
  done
  log "error: could not self-delete GCE instance; powering off"
  poweroff || true
  return 1
}}

# 1. Arm the deadline watchdog first so a broken boot never idles at GPU prices.
log "deadline watchdog: terminating in {watchdog_s} s"
( sleep {watchdog_s}; log "deadline reached"; terminate_instance ) &

on_exit() {{
  local status=$?
  set +e
  log "the worker stopped (exit status $status); terminating this instance in 60 s"
  sleep 60
  terminate_instance
}}
trap on_exit EXIT

# 2. Packages needed for HTTPS certificates, Vulkan, and FOLO install.
export DEBIAN_FRONTEND=noninteractive
export HOME="${{HOME:-/root}}"
apt_install() {{
  apt-get update -q && apt-get install -y -q --no-install-recommends ca-certificates curl libvulkan1 openssl
}}
if ! apt_install; then
  log "apt-get failed; retrying in 15 s"
  sleep 15
  apt_install
fi

# 3. Wait briefly if Deep Learning VM is still finishing NVIDIA driver initialization.
for _ in $(seq 1 30); do
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    break
  fi
  sleep 5
done

# 4. Ensure NVIDIA Vulkan ICD manifest exists.
if [ -e /etc/vulkan/icd.d/nvidia_icd.json ] || [ -e /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
  log "the Vulkan ICD manifest is present"
elif ldconfig -p | grep 'libGLX_nvidia\.so\.0' >/dev/null; then
  mkdir -p /etc/vulkan/icd.d
  cat > /etc/vulkan/icd.d/nvidia_icd.json <<'EOF_ICD'
{{ "file_format_version": "1.0.0", "ICD": {{ "library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0" }} }}
EOF_ICD
fi

# 5. Install folo via install.sh (SHA-256 verified).
log "installing folo from $BASE"
cd "$(mktemp -d)"
curl -fsSL --retry 3 --proto '=https,http' -o install.sh "$BASE/install.sh"
sh install.sh --base-url "$BASE" --dir /usr/local/bin

# 6. Verify Vulkan GPU visibility, falling back to NVIDIA EGL ICD if headless GLX finds no GPU.
has_gpu() {{
  local doctor
  doctor="$(folo doctor --json 2>/dev/null || true)"
  case "$doctor" in *'"vendor":4318'*) return 0 ;; *) return 1 ;; esac
}}
if ! has_gpu; then
  mkdir -p /usr/local/share/folo
  cat > /usr/local/share/folo/nvidia_egl_icd.json <<'EOF_EGL'
{{ "file_format_version": "1.0.0", "ICD": {{ "library_path": "libEGL_nvidia.so.0", "api_version": "1.3.0" }} }}
EOF_EGL
  export VK_DRIVER_FILES=/usr/local/share/folo/nvidia_egl_icd.json
  export VK_ICD_FILENAMES=/usr/local/share/folo/nvidia_egl_icd.json
  if ! has_gpu; then
    unset VK_DRIVER_FILES VK_ICD_FILENAMES
    log "warning: folo finds no NVIDIA GPU"
  fi
fi

# 7. Generate a per-instance TLS certificate for the VM external IP and publish it in Guest Attributes.
EXT_IP="$(meta instance/network-interfaces/0/access-configs/0/external-ip)"
mkdir -p /etc/folo
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout /etc/folo/key.pem -out /etc/folo/cert.pem \
  -days 7 -subj "/CN=$EXT_IP" -addext "subjectAltName=IP:$EXT_IP" >/dev/null 2>&1
chmod 600 /etc/folo/key.pem
curl -fsS -X PUT -H "Metadata-Flavor: Google" --data-binary @/etc/folo/cert.pem \
  "$META/instance/guest-attributes/{GUEST_ATTR_NAMESPACE}/{GUEST_ATTR_CERT_KEY}"

# 8. Read the worker bearer token from instance metadata and start folo serve over HTTPS.
FOLO_TOKEN="$(meta instance/attributes/{METADATA_TOKEN_KEY})"
export FOLO_TOKEN
if [ -z "$FOLO_TOKEN" ]; then
  log "error: {METADATA_TOKEN_KEY} metadata is empty"
  exit 1
fi
folo doctor --tensor-cores || log "warning: folo doctor failed"
log "starting folo serve with native TLS on $EXT_IP:$PORT"
folo serve --host 0.0.0.0 --port "$PORT" --tensor-cores \
  --tls-cert /etc/folo/cert.pem --tls-key /etc/folo/key.pem
"#
    ))
}

#[allow(dead_code)]
fn _keep_worker_download_import(_: WorkerDownload) {}
