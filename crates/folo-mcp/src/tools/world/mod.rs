//! The nine agent-first world-model MCP tools, split by responsibility:
//! - `datasets.rs`: `world_synth`, `world_datasets`
//! - `runs.rs`: `world_train`, `world_runs`, `world_eval`, `world_models`
//! - `sessions.rs`: `world_session_open`, `world_step`, `world_rollout`

mod datasets;
mod runs;
mod sessions;

use std::path::Path;
use std::time::Duration;

use folo_server::Store as _;

use super::curate::not_supported;
use super::results::{MAX_RESULT_BYTES, trim_to_budget};
use crate::errors::{Error, invalid_arguments};
use crate::resources::FoloUri;
use crate::server::Inner;
use crate::types::{DEFAULT_LIMIT, MAX_LIMIT};

#[cfg(test)]
pub(crate) use sessions::sum_finite_rewards;

/// Longest `wait_seconds` of `world_train`, matching `bench_entry::MAX_WAIT_SECONDS`.
pub const MAX_WORLD_WAIT_SECONDS: u32 = 50;
/// Maximum raw PNG bytes attached inline for a single world frame (`include_image` / `include_images`).
pub const MAX_INLINE_WORLD_IMAGE_BYTES: usize = 512 * 1024;
/// Maximum aggregate raw PNG bytes attached inline across all branches of a `world_rollout` call.
pub const MAX_INLINE_WORLD_IMAGES_TOTAL_BYTES: usize = 1024 * 1024;

pub(super) const POLL_LOCAL: Duration = Duration::from_millis(50);
pub(super) const POLL_PROXY: Duration = Duration::from_millis(250);

pub(super) fn check_limit(limit: Option<u32>) -> Result<u64, Error> {
    let n = limit.unwrap_or(DEFAULT_LIMIT);
    if !(1..=MAX_LIMIT).contains(&n) {
        return Err(invalid_arguments(format!("limit must be in 1..={MAX_LIMIT}, got {n}")));
    }
    Ok(n as u64)
}

pub(super) fn frame_key_from_url(url: Option<&str>) -> Option<&str> {
    url.and_then(|u| u.rsplit_once("/frames/").map(|(_, k)| k)).filter(|k| !k.is_empty())
}

pub(super) fn frame_uri_from_url(session_id: &str, url: Option<&str>) -> Option<String> {
    frame_key_from_url(url).map(|k| FoloUri::WorldSessionFrame(session_id.into(), k.into()).to_string())
}

pub(super) fn trim_vec_budget<T: serde::Serialize>(items: &mut Vec<T>) {
    trim_to_budget(items, MAX_RESULT_BYTES - 1024, |v| {
        if v.len() > 1 {
            v.pop();
            true
        } else {
            false
        }
    });
}

impl Inner {
    pub(super) fn track_world_run(&self, id: &str) {
        if self.proxy.is_none() {
            let mut runs = self.created_world_runs.lock().unwrap_or_else(|e| e.into_inner());
            if !runs.iter().any(|r| r == id) {
                runs.push(id.to_string());
            }
        }
    }

    pub(super) fn untrack_world_session(&self, id: &str) {
        let mut tracker = self.world_sessions.lock().unwrap_or_else(|e| e.into_inner());
        tracker.sessions.retain(|s| s != id);
    }

    /// Under `--confine`, verifies world dataset `id` stays inside `--data-dir` (embedded and local proxy),
    /// inspecting `list_datasets()` before any disk read by `get_dataset()`.
    pub(super) async fn ensure_world_dataset(&self, id: &str) -> Result<(), Error> {
        if !self.confinement.active() {
            return Ok(());
        }
        let (c, id) = (self.confinement.clone(), id.to_string());
        self.blocking(move |s| c.world_dataset(s, &id)).await
    }

    pub(super) async fn ensure_world_synth_proxy_confined(&self) -> Result<(), Error> {
        if !self.confinement.active() {
            return Ok(());
        }
        let Some(proxy) = self.proxy.clone() else { return Ok(()) };
        let paths = self.paths.clone();
        tokio::task::spawn_blocking(move || -> Result<(), Error> {
            if proxy.is_mock() {
                return Ok(());
            }
            if !crate::confine::is_local_url(proxy.base()) {
                return Err(not_supported(
                    format!("world_synth with --confine is not available through remote server {}", proxy.base()),
                    "run `folo mcp --confine` against a local `folo serve` sharing --data-dir, without --server, or without --confine",
                ));
            }
            let sys = proxy.system()?;
            let Some(remote_dir) = sys.data_dir else {
                return Err(Error::new(
                    http::StatusCode::FORBIDDEN,
                    "path_outside_data_dir",
                    format!(
                        "the proxied folo serve at {} did not report its data_dir, so --confine cannot verify where synthetic world datasets are written",
                        proxy.base()
                    ),
                )
                .hint("update folo serve, run `folo mcp --confine` without --server, or restart without --confine"));
            };
            let target = Path::new(&remote_dir).join("world").join("datasets");
            paths.check_dir_inside(&target)
        })
        .await
        .map_err(super::join)?
    }
}
