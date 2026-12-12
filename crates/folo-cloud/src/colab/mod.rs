//! Google Colab provider (`colab`, docs/CLOUD.md): provisions GPU runtimes through the Google Colaboratory
//! REST API (`colaboratory.googleapis.com/v1beta`) using your Colab Pro / Pro+ / Google AI Ultra compute units,
//! bootstraps `folo serve` inside the runtime over Jupyter + `cloudflared` HTTPS tunnel, and deletes the runtime
//! when training ends.

mod offers;
mod provider;
pub use provider::is_valid_tunnel_url;
#[cfg(test)]
mod tests;
mod ws;

use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;

use crate::bootstrap;
use crate::google_auth::{DEFAULT_TOKEN_URI, TokenCache};
use crate::http::Api;
use crate::{Error, ErrorKind};

/// Google Colaboratory API base URL.
pub const COLAB_BASE_URL: &str = "https://colaboratory.googleapis.com";
/// OAuth2 scope for read/write Colab runtime management.
pub const COLAB_SCOPE: &str = "https://www.googleapis.com/auth/colaboratory";
/// HTTP header carrying the short-lived Colab Jupyter runtime proxy token.
pub(crate) const PROXY_TOKEN_HEADER: &str = "X-Colab-Runtime-Proxy-Token";
/// Optional connection field for Google's `x-goog-user-project` quota header.
pub(crate) const QUOTA_PROJECT_FIELD: &str = "quota_project";
/// Non-hidden marker files under `/content/` (Jupyter Contents API path `content/<file>`; hidden dotfiles are
/// rejected by Jupyter Server's default `allow_hidden = False`).
pub(crate) const WORKER_STARTED_FILE: &str = "folo-worker-started";
pub(crate) const WORKER_URL_FILE: &str = "folo-worker-url";
pub(crate) const WORKER_FAILED_FILE: &str = "folo-worker-failed";
pub(crate) const WORKER_TOKEN_FILE: &str = "folo-token";
pub(crate) const WORKER_SCRIPT_FILE: &str = "folo-worker.sh";
pub(crate) const CONTENT_PREFIX: &str = "content";

const DEFAULT_OP_POLL_INTERVAL: Duration = Duration::from_secs(2);
pub(crate) const MAX_OP_POLLS: u32 = 60;
pub(crate) const MAX_START_CONFIRM_POLLS: u32 = 20;

/// Google Colab provider (`id: "colab"`).
#[derive(Clone)]
pub struct Colab {
    pub(crate) api: Api,
    pub(crate) api_base: String,
    pub(crate) token_url_override: Option<String>,
    pub(crate) op_poll_interval: Duration,
    pub(crate) allow_insecure_loopback: bool,
    pub(crate) check_download: bool,
    pub(crate) tokens: Arc<TokenCache>,
}

impl std::fmt::Debug for Colab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Colab").field("api_base", &self.api_base).finish_non_exhaustive()
    }
}

impl Default for Colab {
    fn default() -> Colab {
        Colab::new()
    }
}

impl Colab {
    /// The provider talking to Google Colab (`colaboratory.googleapis.com`).
    pub fn new() -> Colab {
        Colab {
            api: Api::new("Google Colab"),
            api_base: COLAB_BASE_URL.into(),
            token_url_override: None,
            op_poll_interval: DEFAULT_OP_POLL_INTERVAL,
            allow_insecure_loopback: false,
            check_download: true,
            tokens: Arc::new(TokenCache::default()),
        }
    }

    /// A provider aimed at a test fixture (`check_download: false`, fast operation polling).
    #[cfg(test)]
    pub(crate) fn with_urls(api_base: impl Into<String>, token_url: impl Into<String>) -> Colab {
        Colab {
            api: Api::new("Google Colab"),
            api_base: api_base.into().trim_end_matches('/').into(),
            token_url_override: Some(token_url.into()),
            op_poll_interval: Duration::from_millis(5),
            allow_insecure_loopback: true,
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
        let detail = crate::gcp::parse_google_error(reply).map(|d| crate::scrub(&d, creds.secrets()));
        let with_detail = |base: &str| match &detail {
            Some(d) => format!("{base}: {d}"),
            None => base.to_string(),
        };
        match reply.status {
            401 => Error::new(ErrorKind::Auth, with_detail("Google Colab rejected the credentials")),
            403 => {
                let lower = detail.as_deref().unwrap_or_default().to_ascii_lowercase();
                if lower.contains("scope")
                    || lower.contains("insufficient")
                    || lower.contains("unauthenticated")
                {
                    Error::new(
                        ErrorKind::Auth,
                        with_detail(
                            "Google Colab denied access (ensure your OAuth login included the \
                             `https://www.googleapis.com/auth/colaboratory` scope)",
                        ),
                    )
                } else {
                    Error::new(ErrorKind::Refused, with_detail("Google Colab refused the request"))
                }
            }
            400 | 409 | 412 | 429 => {
                Error::new(ErrorKind::Refused, with_detail("Google Colab refused the request"))
            }
            _ => Error::new(
                ErrorKind::Unavailable,
                with_detail(&format!("Google Colab answered {}", reply.status)),
            ),
        }
    }
}

pub(crate) fn quota_headers(quota_project: Option<&str>) -> Vec<(&'static str, &str)> {
    match quota_project {
        Some(p) if !p.is_empty() => vec![("x-goog-user-project", p)],
        _ => Vec::new(),
    }
}

#[derive(Deserialize)]
pub(crate) struct Subscription {
    #[serde(default)]
    pub tier: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Operation {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub done: bool,
    pub error: Option<RpcStatus>,
    pub response: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub(crate) struct RpcStatus {
    #[serde(default)]
    pub code: i32,
    #[serde(default)]
    pub message: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Runtime {
    #[serde(default)]
    pub name: String,
    pub connection_info: Option<ConnectionInfo>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ConnectionInfo {
    #[serde(default, alias = "baseUrl")]
    pub url: String,
    #[serde(default, alias = "proxyToken")]
    pub token: String,
}

#[derive(Deserialize)]
pub(crate) struct ListRuntimesResponse {
    #[serde(default)]
    pub runtimes: Vec<Runtime>,
}

#[derive(Deserialize)]
pub(crate) struct TerminalReply {
    pub name: String,
}

#[derive(Deserialize)]
pub(crate) struct ContentsReply {
    #[serde(default)]
    pub content: Option<String>,
}

/// Sanitizes a FOLO instance name into a valid RFC-1034 Colab `runtimeId` (`[a-z][a-z0-9-]{0,62}`).
pub(crate) fn runtime_id_of(raw: &str) -> String {
    crate::gcp::gce_name(raw)
}

/// Generates a random UUIDv4 string for `CreateRuntime`'s `requestId` idempotency parameter.
pub(crate) fn random_uuid_v4() -> crate::Result<String> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b)
        .map_err(|e| Error::new(ErrorKind::Unavailable, format!("generating request UUID: {e}")))?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    Ok(format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    ))
}

/// Bootstrap script uploaded to `/content/folo-worker.sh` inside a Colab runtime: configures NVIDIA Vulkan ICD
/// (including `/usr/lib64-nvidia` and EGL fallback), installs `folo` via `install.sh`, establishes a `cloudflared`
/// HTTPS quick tunnel to `127.0.0.1:$PORT`, starts `folo serve --allow-host <tunnel-host> --tensor-cores` with
/// `FOLO_TOKEN`, and publishes the tunnel URL to `/content/folo-worker-url`.
pub(crate) fn bootstrap_script(
    base_url: &str,
    port: u16,
    lifetime_s: u64,
    swarm: bool,
    source: Option<&str>,
) -> crate::Result<String> {
    let worker_env = if swarm { "export FOLO_COLAB_SWARM_WORKER=1" } else { "" };
    let install = if let Some(sha) = source {
        if !swarm || sha.len() != 40 || !sha.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(Error::new(ErrorKind::Invalid, "invalid Colab worker revision"));
        }
        format!(
            r#"log "building FOLO at {sha}"
TMPDIR_INSTALL="$(mktemp -d)"
(
  cd "$TMPDIR_INSTALL"
  curl -fsSL --retry 3 --max-time 300 --proto '=https' -o src.tar.gz "https://codeload.github.com/himent12/folo/tar.gz/{sha}"
  tar -xzf src.tar.gz --strip-components=1
  curl -fsSL --retry 3 --max-time 120 --proto '=https' -o rustup.sh https://sh.rustup.rs
  sh rustup.sh -y --profile minimal --default-toolchain stable --no-modify-path
  export PATH="$HOME/.cargo/bin:$PATH"
  jobs="$(nproc)"
  if [ "$jobs" -gt 8 ]; then jobs=8; fi
  export CARGO_TARGET_DIR="$PWD/target"
  FOLO_GIT_SHA={sha} CARGO_PROFILE_FAST_INCREMENTAL=false cargo +stable build --locked --profile fast -p folo-cli -j "$jobs"
  install -m 0755 target/fast/folo /usr/local/bin/folo
)
rm -rf "$TMPDIR_INSTALL""#
        )
    } else {
        r#"log "installing folo from $BASE"
TMPDIR_INSTALL="$(mktemp -d)"
curl -fsSL --connect-timeout 15 --max-time 300 --retry 3 --proto '=https,http' -o "$TMPDIR_INSTALL/install.sh" "$BASE/install.sh"
timeout 600 sh "$TMPDIR_INSTALL/install.sh" --base-url "$BASE" --dir /usr/local/bin
rm -rf "$TMPDIR_INSTALL""#.to_owned()
    };
    bootstrap::check_base_url(base_url)?;
    let base = bootstrap::quote(base_url.trim_end_matches('/'));
    let watchdog_s = lifetime_s.saturating_add(bootstrap::GRACE_S);
    Ok(format!(
        r#"#!/bin/bash
# A FOLO Google Colab worker (generated by folo-cloud; docs/CLOUD.md).
set -euo pipefail

BASE={base}
PORT={port}
CONTENT="/content"
TOKEN_FILE="$CONTENT/{WORKER_TOKEN_FILE}"
STARTED_FILE="$CONTENT/{WORKER_STARTED_FILE}"
URL_FILE="$CONTENT/{WORKER_URL_FILE}"
FAILED_FILE="$CONTENT/{WORKER_FAILED_FILE}"
TUNNEL_LOG="/tmp/folo-tunnel.log"
FOLO_PID=""
TUNNEL_PID=""
WATCHDOG_PID=""

log() {{ printf '[folo-colab-worker] %s %s\n' "$(date -u +%H:%M:%S)" "$*"; }}

printf 'started\n' > "$STARTED_FILE"

cleanup() {{
  local status=$?
  set +e
  rm -f "$TOKEN_FILE" "$URL_FILE"
  printf 'exit %s\n' "$status" > "$FAILED_FILE"
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  [ -n "$FOLO_PID" ] && kill "$FOLO_PID" 2>/dev/null || true
  [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null || true
}}
trap cleanup EXIT
trap 'exit 143' TERM INT

# Arm local deadline watchdog early so setup stalls or disconnects interrupt foreground commands and run cleanup.
# Disarm the timer on normal cleanup. Once it has fired, finish enforcing the deadline.
(
  sleep {watchdog_s} &
  TIMER_PID=$!
  trap 'kill "$TIMER_PID" 2>/dev/null || true; exit 0' TERM
  wait "$TIMER_PID"
  trap '' TERM
  log "deadline reached"
  kill -TERM $$ 2>/dev/null || true
  for p in $(pgrep -P $$ 2>/dev/null || true); do
    [ "$p" != "$BASHPID" ] && kill -TERM "$p" 2>/dev/null || true
  done
  sleep 5
  for p in $(pgrep -P $$ 2>/dev/null || true); do
    [ "$p" != "$BASHPID" ] && kill -KILL "$p" 2>/dev/null || true
  done
  kill -KILL $$ 2>/dev/null || true
) &
WATCHDOG_PID=$!

# 1. Read FOLO_TOKEN and remove it from disk immediately.
if [ ! -s "$TOKEN_FILE" ]; then
  log "error: $TOKEN_FILE is missing"
  exit 1
fi
FOLO_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
rm -f "$TOKEN_FILE"

# 2. Ensure Vulkan loader and NVIDIA library paths are visible inside the Colab container.
export DEBIAN_FRONTEND=noninteractive
export HOME="${{HOME:-/root}}"
export LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/lib/x86_64-linux-gnu:${{LD_LIBRARY_PATH:-}}"
if ! ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1'; then
  timeout 600 sh -c 'apt-get update -q && apt-get install -y -q --no-install-recommends ca-certificates curl libvulkan1'
fi

if [ ! -e /etc/vulkan/icd.d/nvidia_icd.json ] && [ ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
  if ldconfig -p 2>/dev/null | grep -q 'libGLX_nvidia\.so\.0' || [ -e /usr/lib64-nvidia/libGLX_nvidia.so.0 ]; then
    mkdir -p /etc/vulkan/icd.d
    cat > /etc/vulkan/icd.d/nvidia_icd.json <<'EOF_ICD'
{{ "file_format_version": "1.0.0", "ICD": {{ "library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0" }} }}
EOF_ICD
  fi
fi

# 3. Install the same FOLO build on every runtime.
{install}

# 4. Verify GPU visibility, falling back to NVIDIA EGL ICD when headless GLX yields no device.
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

# 5. Install cloudflared and open an HTTPS quick tunnel to localhost:$PORT.
if ! command -v cloudflared >/dev/null 2>&1; then
  log "downloading cloudflared"
  curl -fsSL --connect-timeout 15 --max-time 300 --retry 3 -o /usr/local/bin/cloudflared \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
  chmod +x /usr/local/bin/cloudflared
fi
rm -f "$TUNNEL_LOG" "$URL_FILE" "$FAILED_FILE"
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!

TUNNEL_URL=""
for _ in $(seq 1 60); do
  TUNNEL_URL="$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n 1 || true)"
  if [ -n "$TUNNEL_URL" ]; then
    break
  fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    log "error: cloudflared exited before producing a tunnel URL"
    exit 1
  fi
  sleep 1
done
if [ -z "$TUNNEL_URL" ]; then
  log "error: timed out waiting for cloudflared tunnel URL"
  exit 1
fi
TUNNEL_HOST="${{TUNNEL_URL#https://}}"
log "tunnel ready at $TUNNEL_URL"

# 6. Start folo serve on loopback restricted to the tunnel host + FOLO_TOKEN, then publish URL.
folo doctor --tensor-cores || log "warning: folo doctor failed"
export FOLO_TOKEN
{worker_env}
folo serve --host 127.0.0.1 --port "$PORT" --allow-host "$TUNNEL_HOST" --tensor-cores &
FOLO_PID=$!

HEALTH_OK=0
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    HEALTH_OK=1
    break
  fi
  if ! kill -0 "$FOLO_PID" 2>/dev/null; then
    log "error: folo serve exited before becoming healthy"
    exit 1
  fi
  sleep 1
done
if [ "$HEALTH_OK" -ne 1 ]; then
  log "error: timed out waiting for folo serve /api/health"
  exit 1
fi
kill -0 "$FOLO_PID" "$TUNNEL_PID"
printf '%s\n' "$TUNNEL_URL" > "$URL_FILE.tmp"
mv "$URL_FILE.tmp" "$URL_FILE"
log "worker published to $URL_FILE"
# Losing either process invalidates this endpoint. EXIT removes the URL, records the
# failure for the controller and stops the other process even on a clean child exit.
wait -n "$FOLO_PID" "$TUNNEL_PID"
"#
    ))
}
