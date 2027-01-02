//! Google Cloud Compute Engine provider (`gcp`, docs/CLOUD.md): launches on-demand or Spot GPU VMs with
//! native HTTPS (`folo serve --tls-cert --tls-key`, verified via per-instance CA published in GCE Guest
//! Attributes) and GCE-enforced `maxRunDuration` self-deletion.

mod offers;
mod provider;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::Error;
use crate::bootstrap;
use crate::google_auth::{Credentials, DEFAULT_TOKEN_URI, TokenCache};
use crate::http::Api;

/// Compute Engine REST API base URL.
pub const COMPUTE_BASE_URL: &str = "https://compute.googleapis.com/compute/v1";
/// OAuth2 scope needed to check zones, list GPU types, ensure firewall rules, and launch/delete VMs.
pub const COMPUTE_SCOPE: &str = "https://www.googleapis.com/auth/compute";
/// Default zone when the connection leaves `zone` blank.
pub const DEFAULT_ZONE: &str = "us-central1-a";
/// Default GCP Deep Learning VM image with NVIDIA drivers preinstalled (N1/A2/A3).
pub const IMAGE: &str =
    "projects/deeplearning-platform-release/global/images/family/common-cu129-ubuntu-2204-nvidia-580";
/// Default GCP public Ubuntu 22.04 LTS image for G2 (L4) and G4 (RTX PRO 6000 Blackwell) VMs (Google excludes
/// Deep Learning VM images on G2, and G4 boots cleanly with open kernel modules); the startup script installs
/// prebuilt `-gcp` NVIDIA kernel modules and Vulkan/EGL driver libraries directly from Ubuntu's archive.
pub const IMAGE_G2: &str = "projects/ubuntu-os-cloud/global/images/family/ubuntu-2204-lts";
/// Overrides [`IMAGE`] / [`IMAGE_G2`] for testing or custom GPU images.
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
pub(crate) const GUEST_ATTR_FAILED_KEY: &str = "worker-failed";

const DEFAULT_OP_POLL_INTERVAL: Duration = Duration::from_secs(2);
/// Google documents a 10 queries/minute/VM limit on `getGuestAttributes`; pacing at 7 s keeps reads <= ~8/min.
const DEFAULT_GUEST_ATTR_INTERVAL: Duration = Duration::from_secs(7);
pub(crate) const MAX_OP_POLLS: u32 = 90;

#[derive(Clone, Debug)]
pub(crate) enum GuestState {
    Starting,
    Ready(String),
    Failed,
}

/// Google Cloud Compute Engine provider (`id: "gcp"`).
#[derive(Clone)]
pub struct Gcp {
    pub(crate) api: Api,
    pub(crate) compute_base: String,
    pub(crate) token_url_override: Option<String>,
    pub(crate) op_poll_interval: Duration,
    pub(crate) guest_attr_interval: Duration,
    pub(crate) guest_attr_cache: Arc<Mutex<HashMap<String, (Instant, GuestState)>>>,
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
            op_poll_interval: DEFAULT_OP_POLL_INTERVAL,
            guest_attr_interval: DEFAULT_GUEST_ATTR_INTERVAL,
            guest_attr_cache: Arc::new(Mutex::new(HashMap::new())),
            check_download: true,
            tokens: Arc::new(TokenCache::default()),
        }
    }

    /// A provider aimed at a test fixture instead of Google Cloud (`check_download: false`, fast op polling).
    #[cfg(test)]
    pub(crate) fn with_urls(compute_base: impl Into<String>, token_url: impl Into<String>) -> Gcp {
        Gcp {
            compute_base: compute_base.into().trim_end_matches('/').into(),
            token_url_override: Some(token_url.into()),
            op_poll_interval: Duration::from_millis(5),
            guest_attr_interval: Duration::ZERO,
            check_download: false,
            ..Gcp::new()
        }
    }

    pub(crate) fn default_token_uri(&self) -> &str {
        self.token_url_override.as_deref().unwrap_or(DEFAULT_TOKEN_URI)
    }

    pub(crate) fn zone_url(&self, project: &str, zone: &str, rest: &str) -> String {
        if rest.is_empty() {
            format!("{}/projects/{project}/zones/{zone}", self.compute_base)
        } else {
            format!("{}/projects/{project}/zones/{zone}/{rest}", self.compute_base)
        }
    }

    pub(crate) fn get_ok(
        &self,
        url: &str,
        token: &str,
        creds: &Credentials,
    ) -> crate::Result<crate::http::Reply> {
        let reply = self.api.get_with_headers(url, token, &[], &creds.secrets())?;
        if !reply.is_success() {
            return Err(self.failure(&reply, creds));
        }
        Ok(reply)
    }

    pub(crate) fn failure(&self, reply: &crate::http::Reply, creds: &Credentials) -> Error {
        crate::google_auth::google_failure(
            "Google Cloud",
            reply,
            creds,
            "Google Cloud denied permission (check IAM roles and OAuth scopes)",
            |l| !(l.contains("billing") || l.contains("quota") || l.contains("not enabled")),
            &[400, 404, 409, 412],
        )
    }
}

#[derive(Deserialize)]
pub(crate) struct GceOperation {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub status: String,
    pub error: Option<GceOpError>,
}

#[derive(Deserialize)]
pub(crate) struct GceOpError {
    #[serde(default)]
    pub errors: Vec<GceOpErrorItem>,
}

#[derive(Deserialize)]
pub(crate) struct GceOpErrorItem {
    #[serde(default)]
    pub code: String,
    #[serde(default)]
    pub message: String,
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

/// Startup script run on a GCE GPU VM: configures Vulkan + NVIDIA ICD, installs `folo`, generates an ephemeral
/// per-instance CA (`CA:TRUE`) and leaf server certificate (`CA:FALSE`, `SAN=IP:<ext-ip>`) compatible with
/// `rustls-webpki`, publishes the CA PEM in GCE Guest Attributes, and launches `folo serve --tls-cert --tls-key`.
/// Hard VM deletion at the deadline is enforced natively by Compute Engine's `maxRunDuration` + `DELETE`.
pub(crate) fn bootstrap_script(base_url: &str, port: u16, lifetime_s: u64) -> crate::Result<String> {
    bootstrap::check_base_url(base_url)?;
    let base = bootstrap::quote(base_url.trim_end_matches('/'));
    let watchdog_s = lifetime_s.saturating_add(bootstrap::GRACE_S);
    // Cover runs up to MAX_MAX_HOURS (30 days) with margin so TLS never expires mid-run.
    let cert_days = watchdog_s.div_ceil(86_400).saturating_add(2).max(35);
    let (nvidia_icd, gpu_fallback) = (bootstrap::NVIDIA_GLX_ICD_JSON, bootstrap::GPU_EGL_FALLBACK_SH);
    Ok(format!(
        r#"#!/bin/bash
# A FOLO Google Cloud worker (generated by folo-cloud; docs/CLOUD.md).
# Compute Engine enforces hard VM deletion via scheduling.maxRunDuration + instanceTerminationAction=DELETE.
# Never call `poweroff` here: stopping the guest clears Compute Engine's scheduled deletion timestamp and
# leaves a billable boot disk behind if the control plane is offline.
set -euo pipefail

BASE={base}
PORT={port}
META="http://metadata.google.internal/computeMetadata/v1"
FOLO_PID=""
WATCHDOG_PID=""

log() {{ printf '[folo-gcp-worker] %s %s\n' "$(date -u +%H:%M:%S)" "$*"; }}
meta() {{ curl -fsS -H "Metadata-Flavor: Google" "$META/$1"; }}

# 1. Publish a failure/exit marker in Guest Attributes without stopping the VM so the control plane deletes
#    it immediately when online and Compute Engine's maxRunDuration+DELETE still removes it when offline.
on_exit() {{
  local status=$?
  set +e
  if [ -n "$WATCHDOG_PID" ]; then kill "$WATCHDOG_PID" 2>/dev/null || true; fi
  if [ -n "$FOLO_PID" ]; then kill "$FOLO_PID" 2>/dev/null || true; fi
  log "the worker stopped (exit status $status); marking failed for deletion"
  curl -fsS -X PUT -H "Metadata-Flavor: Google" -d "1" \
    "$META/instance/guest-attributes/{GUEST_ATTR_NAMESPACE}/{GUEST_ATTR_FAILED_KEY}" >/dev/null 2>&1 || true
}}
trap on_exit EXIT
trap 'exit 143' TERM INT

( sleep {watchdog_s}; log "deadline reached; stopping worker"; kill -TERM $$ 2>/dev/null || true ) &
WATCHDOG_PID=$!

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

# 3. Ensure NVIDIA kernel driver + Vulkan/EGL userland are present.
#    - Deep Learning VM images (N1/A2/A3) preinstall or auto-install drivers; wait briefly if initializing.
#    - Public Ubuntu LTS images (G2/G4) install matching prebuilt `linux-modules-nvidia-*-gcp` packages
#      (preferring `-open-` kernel modules required by Blackwell) plus `nvidia-utils-*` and `libnvidia-gl-*`
#      and load `nvidia` + `nvidia_uvm` without rebooting.
if command -v nvidia-smi >/dev/null 2>&1 || [ -d /opt/deeplearning ]; then
  for _ in $(seq 1 30); do
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
      break
    fi
    sleep 5
  done
else
  KVER="$(uname -r)"
  MOD_PKG="$(apt-cache search "^linux-modules-nvidia-[0-9]+-open-${{KVER}}$" | awk '{{print $1}}' | sort -V | tail -n 1 || true)"
  if [ -z "$MOD_PKG" ]; then
    MOD_PKG="$(apt-cache search "^linux-modules-nvidia-[0-9]+-${{KVER}}$" | awk '{{print $1}}' | sort -V | tail -n 1 || true)"
  fi
  if [ -n "$MOD_PKG" ]; then
    DRV_VER="$(printf '%s' "$MOD_PKG" | sed -E 's/^linux-modules-nvidia-([0-9]+)-.*/\1/')"
    log "installing prebuilt GCP NVIDIA driver $DRV_VER ($MOD_PKG)"
    apt-get install -y -q --no-install-recommends "$MOD_PKG" "nvidia-utils-${{DRV_VER}}" "libnvidia-gl-${{DRV_VER}}"
    modprobe nvidia || true
    modprobe nvidia_uvm || true
    nvidia-smi || log "warning: nvidia-smi failed after driver install"
  else
    log "warning: no prebuilt linux-modules-nvidia package found for kernel $KVER"
  fi
fi

# 4. Ensure NVIDIA Vulkan ICD manifest exists.
if [ -e /etc/vulkan/icd.d/nvidia_icd.json ] || [ -e /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
  log "the Vulkan ICD manifest is present"
elif ldconfig -p | grep 'libGLX_nvidia\.so\.0' >/dev/null; then
  mkdir -p /etc/vulkan/icd.d
  cat > /etc/vulkan/icd.d/nvidia_icd.json <<'EOF_ICD'
{nvidia_icd}
EOF_ICD
fi

# 5. Install folo via install.sh (SHA-256 verified).
log "installing folo from $BASE"
cd "$(mktemp -d)"
curl -fsSL --retry 3 --proto '=https,http' -o install.sh "$BASE/install.sh"
sh install.sh --base-url "$BASE" --dir /usr/local/bin

# 6. Verify Vulkan GPU visibility, falling back to NVIDIA EGL ICD if headless GLX finds no GPU.
{gpu_fallback}

# 7. Generate an ephemeral per-instance CA (CA:TRUE) and leaf server cert (CA:FALSE + SAN=IP:$EXT_IP) so
#    rustls-webpki validates the handshake cleanly, and publish only the CA cert PEM in GCE Guest Attributes.
EXT_IP="$(meta instance/network-interfaces/0/access-configs/0/external-ip)"
mkdir -p /etc/folo
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout /etc/folo/ca-key.pem -out /etc/folo/ca.pem \
  -days {cert_days} -subj "/CN=folo-gcp-ca" \
  -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign"
cat > /etc/folo/leaf.ext <<EOF_EXT
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=serverAuth
subjectAltName=IP:$EXT_IP
EOF_EXT
openssl req -new -newkey rsa:2048 -nodes \
  -keyout /etc/folo/key.pem -out /etc/folo/leaf.csr \
  -subj "/CN=$EXT_IP"
openssl x509 -req -in /etc/folo/leaf.csr \
  -CA /etc/folo/ca.pem -CAkey /etc/folo/ca-key.pem -CAcreateserial \
  -out /etc/folo/cert.pem -days {cert_days} -extfile /etc/folo/leaf.ext
rm -f /etc/folo/ca-key.pem /etc/folo/leaf.csr /etc/folo/leaf.ext /etc/folo/ca.srl
chmod 600 /etc/folo/key.pem
curl -fsS -X PUT -H "Metadata-Flavor: Google" --data-binary @/etc/folo/ca.pem \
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
  --tls-cert /etc/folo/cert.pem --tls-key /etc/folo/key.pem &
FOLO_PID=$!
wait "$FOLO_PID"
"#
    ))
}
