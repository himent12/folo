//! Interactive world session MCP tools: `world_session_open` (open/reset/close), `world_step`,
//! and non-mutating counterfactual MPC lookahead `world_rollout`.

use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_api::{
    CreateWorldSession, WorldResetRequest, WorldRolloutRequest, WorldSessionInit, WorldStepFormat,
    WorldStepRequest,
};
use folo_server::world::WorldStore;
use folo_server::world::sessions::MAX_FRAME_BASE64_BYTES;
use http::StatusCode;
use rmcp::model::ContentBlock;

use super::{
    MAX_INLINE_WORLD_IMAGE_BYTES, MAX_INLINE_WORLD_IMAGES_TOTAL_BYTES, frame_key_from_url, frame_uri_from_url,
};
use crate::errors::{Error, invalid_arguments};
use crate::server::Inner;
use crate::tools::results::{MAX_RESULT_BYTES, Output, json_len, out};
use crate::types::*;

enum FrameAttach {
    None,
    Attached(String),
    TooLarge(usize),
    Failed(String),
}

fn shutting_down_err() -> Error {
    Error::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "shutting_down",
        "MCP server is shutting down; cannot open a new world session",
    )
}

fn frame_too_large_err() -> Error {
    Error::new(
        StatusCode::PAYLOAD_TOO_LARGE,
        "payload_too_large",
        format!("frame_base64 exceeds maximum decoded size of {MAX_FRAME_BASE64_BYTES} bytes"),
    )
}

/// Validates `WorldSessionInit::FrameBase64` byte size upfront before uploading over HTTP or decoding.
fn validate_init_frame_base64(init: Option<&WorldSessionInit>) -> Result<(), Error> {
    let Some(WorldSessionInit::FrameBase64 { png_base64 }) = init else { return Ok(()) };
    let trimmed = png_base64.trim();
    if trimmed.is_empty() {
        return Err(invalid_arguments("png_base64 must not be empty"));
    }
    if trimmed.len() > MAX_FRAME_BASE64_BYTES.div_ceil(3) * 4 {
        return Err(frame_too_large_err());
    }
    let raw = BASE64.decode(trimmed).map_err(|e| invalid_arguments(format!("invalid frame_base64: {e}")))?;
    if raw.len() > MAX_FRAME_BASE64_BYTES {
        return Err(frame_too_large_err());
    }
    Ok(())
}

/// Decoded byte length estimate for a base64 string (exact for valid padded base64).
fn decoded_base64_len(b64: &str) -> usize {
    let trimmed = b64.trim();
    let pad = trimmed.bytes().rev().take_while(|&b| b == b'=').count().min(2);
    (trimmed.len() / 4).saturating_mul(3).saturating_sub(pad)
}

/// Best-effort fetch of an optional inline PNG frame AFTER a session mutation has already committed.
/// Never fails the committed mutation; enforces [`MAX_INLINE_WORLD_IMAGE_BYTES`] before base64 encoding.
fn fetch_optional_session_frame(
    w: &dyn WorldStore,
    session_id: &str,
    url: Option<&str>,
    include_image: bool,
) -> FrameAttach {
    let Some(key) = include_image.then(|| frame_key_from_url(url)).flatten() else {
        return FrameAttach::None;
    };
    match w.session_frame(session_id, key) {
        Ok(img) if img.bytes.len() > MAX_INLINE_WORLD_IMAGE_BYTES => FrameAttach::TooLarge(img.bytes.len()),
        Ok(img) => FrameAttach::Attached(BASE64.encode(&img.bytes)),
        Err(e) => {
            tracing::warn!(session = %session_id, key = %key, code = %e.body.code, "optional inline world frame fetch failed: {}", e.body.message);
            FrameAttach::Failed(e.body.code)
        }
    }
}

fn apply_frame_attach(o: &mut Output, attach: FrameAttach) {
    match attach {
        FrameAttach::None => {}
        FrameAttach::Attached(b64) => o.links.push(ContentBlock::image(b64, "image/png")),
        FrameAttach::TooLarge(bytes) => o.summary.push_str(&format!(
            "; inline image omitted ({bytes} B > {MAX_INLINE_WORLD_IMAGE_BYTES} B limit, use frame_uri)"
        )),
        FrameAttach::Failed(code) => {
            o.summary.push_str(&format!("; inline image unavailable ({code}, use frame_uri)"))
        }
    }
}

/// Sums per-step branch rewards; returns `None` if rewards are absent, any step reward is
/// non-finite, or the cumulative sum overflows to a non-finite value.
pub(crate) fn sum_finite_rewards(rewards: Option<&[f32]>) -> Option<f32> {
    let rs = rewards?;
    if !rs.iter().all(|v| v.is_finite()) {
        return None;
    }
    let sum: f32 = rs.iter().copied().sum();
    sum.is_finite().then_some(sum)
}

impl Inner {
    pub(crate) async fn world_session_open(&self, a: WorldSessionOpenArgs) -> Result<Output, Error> {
        let mode_count = [
            a.model_id.is_some(),
            a.run_id.is_some(),
            a.reset_session_id.is_some(),
            a.close_session_id.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count();
        if mode_count != 1 {
            return Err(invalid_arguments(
                "give exactly one of `model_id` (open), `run_id` (open from checkpoint), `reset_session_id` (reset), or `close_session_id` (close)",
            ));
        }
        if a.checkpoint.is_some() && a.run_id.is_none() {
            return Err(invalid_arguments("`checkpoint` is only valid with `run_id`"));
        }
        if let Some(ref ckpt) = a.checkpoint
            && !matches!(ckpt.as_str(), "best" | "last")
        {
            return Err(invalid_arguments(format!("`checkpoint` must be `best` or `last`, got `{ckpt}`")));
        }

        if let Some(sid) = a.close_session_id {
            if a.init.is_some()
                || a.denoise_steps.is_some()
                || a.solver.is_some()
                || a.seed.is_some()
                || a.include_image.is_some()
            {
                return Err(invalid_arguments("no other arguments are valid with `close_session_id`"));
            }
            let id = sid.clone();
            self.blocking(move |s| s.worlds()?.delete_session(&id)).await?;
            self.untrack_world_session(&sid);
            let summary = format!("closed world session {sid}");
            return out(
                &WorldSessionOpenResult { session_id: sid, closed: Some(true), ..Default::default() },
                summary,
            );
        }

        validate_init_frame_base64(a.init.as_ref())?;
        if let Some(WorldSessionInit::DatasetFrame { dataset_id, .. }) = &a.init {
            self.ensure_world_dataset(dataset_id).await?;
        }

        let include_image = a.include_image.unwrap_or(false);
        let (sess, attach, verb) = if let Some(sid) = a.reset_session_id {
            if a.denoise_steps.is_some() || a.solver.is_some() {
                return Err(invalid_arguments("`denoise_steps` and `solver` cannot be changed on reset"));
            }
            let req = WorldResetRequest { init: a.init, seed: a.seed, format: WorldStepFormat::Url };
            let (sess, attach) = self
                .blocking(move |s| {
                    let w = s.worlds()?;
                    let sess = w.reset_session(&sid, req)?;
                    let attach =
                        fetch_optional_session_frame(w, &sess.id, sess.frame.url.as_deref(), include_image);
                    Ok((sess, attach))
                })
                .await?;
            (sess, attach, "reset")
        } else {
            let Some(init) = a.init else {
                return Err(invalid_arguments("`init` is required when opening a new world session"));
            };
            if self.world_sessions.lock().unwrap_or_else(|e| e.into_inner()).shutting_down {
                return Err(shutting_down_err());
            }
            let req = CreateWorldSession {
                model_id: a.model_id.unwrap_or_default(),
                run_id: a.run_id,
                checkpoint: a.checkpoint,
                init,
                denoise_steps: a.denoise_steps,
                solver: a.solver,
                seed: a.seed.unwrap_or(0),
                format: WorldStepFormat::Url,
            };
            let tracker = Arc::clone(&self.world_sessions);
            let (sess, attach) = self
                .blocking(move |s| {
                    let w = s.worlds()?;
                    let sess = w.create_session(req)?;
                    // Register under the shared shutdown lock immediately after create_session commits
                    // so a concurrent stop_session_runs() can never miss this session.
                    let registered = {
                        let mut t = tracker.lock().unwrap_or_else(|e| e.into_inner());
                        if t.shutting_down {
                            false
                        } else {
                            if !t.sessions.iter().any(|id| id == &sess.id) {
                                t.sessions.push(sess.id.clone());
                            }
                            true
                        }
                    };
                    if !registered {
                        let _ = w.delete_session(&sess.id);
                        return Err(shutting_down_err());
                    }
                    let attach =
                        fetch_optional_session_frame(w, &sess.id, sess.frame.url.as_deref(), include_image);
                    Ok((sess, attach))
                })
                .await?;
            (sess, attach, "opened")
        };

        let frame_uri = frame_uri_from_url(&sess.id, sess.frame.url.as_deref());
        let summary = format!(
            "{verb} session {} on {} ({}px, step {})",
            sess.id, sess.model_id, sess.resolution, sess.step
        );
        let mut o = out(
            &WorldSessionOpenResult {
                session_id: sess.id.clone(),
                frame_uri,
                session: Some(sess),
                ..Default::default()
            },
            summary,
        )?;
        apply_frame_attach(&mut o, attach);
        Ok(o)
    }

    pub(crate) async fn world_step(&self, a: WorldStepArgs) -> Result<Output, Error> {
        let sid = a.session_id;
        let req = WorldStepRequest {
            action: a.action,
            steps: a.steps.unwrap_or(1),
            denoise_steps: a.denoise_steps,
            solver: a.solver,
            format: WorldStepFormat::Url,
        };
        let include_image = a.include_image;
        let (resp, attach) = self
            .blocking(move |s| {
                let w = s.worlds()?;
                let resp = w.step_session(&sid, req)?;
                let attach = fetch_optional_session_frame(
                    w,
                    &resp.session_id,
                    resp.frame.url.as_deref(),
                    include_image,
                );
                Ok((resp, attach))
            })
            .await?;

        let frame_uri = frame_uri_from_url(&resp.session_id, resp.frame.url.as_deref());
        let mut summary = format!("{} step {} ({:.1} ms)", resp.session_id, resp.step, resp.latency_ms);
        if let Some(r) = resp.reward {
            summary.push_str(&format!(", reward {r:+.3}"));
        }
        if let Some(d) = resp.done {
            summary.push_str(&format!(", done {d}"));
        }
        let mut o = out(
            &WorldStepToolResult {
                session_id: resp.session_id,
                step: resp.step,
                frame: resp.frame,
                frame_uri,
                reward: resp.reward,
                done: resp.done,
                latency_ms: resp.latency_ms,
            },
            summary,
        )?;
        apply_frame_attach(&mut o, attach);
        Ok(o)
    }

    pub(crate) async fn world_rollout(&self, a: WorldRolloutArgs) -> Result<Output, Error> {
        let (sid, read_only, include_images) = (a.session_id, self.opts.read_only, a.include_images);
        // In --read-only mode, never use WorldStepFormat::Url so the server leaves the shared
        // session frame cache and frame_seq completely untouched.
        let format = match (read_only, include_images) {
            (true, true) => WorldStepFormat::Base64,
            (true, false) => WorldStepFormat::None,
            (false, _) => WorldStepFormat::Url,
        };
        let req = WorldRolloutRequest {
            branches: a.branches,
            denoise_steps: a.denoise_steps,
            solver: a.solver,
            seed: a.seed,
            format,
        };
        let (resp, inline_b64s, omitted_budget, failed_fetch) = self
            .blocking(move |s| {
                let w = s.worlds()?;
                let resp = w.rollout_session(&sid, req)?;
                let (mut inline_b64s, mut total_bytes, mut omitted_budget, mut failed_fetch) =
                    (Vec::new(), 0usize, 0usize, 0usize);
                let mut try_push = |raw_len: usize, make_b64: &mut dyn FnMut() -> String| {
                    if raw_len <= MAX_INLINE_WORLD_IMAGE_BYTES
                        && total_bytes.saturating_add(raw_len) <= MAX_INLINE_WORLD_IMAGES_TOTAL_BYTES
                    {
                        total_bytes += raw_len;
                        inline_b64s.push(make_b64());
                    } else {
                        omitted_budget += 1;
                    }
                };
                if include_images {
                    for b in &resp.branches {
                        let Some(last) = b.frames.last() else { continue };
                        if read_only {
                            if let Some(b64) = last.png_base64.as_deref() {
                                let t = b64.trim();
                                try_push(decoded_base64_len(t), &mut || t.to_string());
                            }
                        } else if let Some(key) = frame_key_from_url(last.url.as_deref()) {
                            match w.session_frame(&resp.session_id, key) {
                                Ok(img) => try_push(img.bytes.len(), &mut || BASE64.encode(&img.bytes)),
                                Err(e) => {
                                    tracing::warn!(session = %resp.session_id, key = %key, code = %e.body.code, "rollout inline image fetch failed: {}", e.body.message);
                                    failed_fetch += 1;
                                }
                            }
                        }
                    }
                }
                Ok((resp, inline_b64s, omitted_budget, failed_fetch))
            })
            .await?;

        let branches: Vec<WorldRolloutBranchSummary> = resp
            .branches
            .into_iter()
            .map(|b| {
                let frame_uris: Vec<String> = b
                    .frames
                    .iter()
                    .filter_map(|f| frame_uri_from_url(&resp.session_id, f.url.as_deref()))
                    .collect();
                let final_frame_uri = frame_uris.last().cloned();
                let terminal_step = b
                    .dones
                    .as_ref()
                    .and_then(|ds| ds.iter().position(|&d| d).map(|i| resp.start_step + i as u64 + 1));
                WorldRolloutBranchSummary {
                    index: b.index,
                    steps: b.frames.len(),
                    total_reward: sum_finite_rewards(b.rewards.as_deref()),
                    terminal_step,
                    rewards: b.rewards,
                    dones: b.dones,
                    frame_uris,
                    final_frame_uri,
                }
            })
            .collect();

        let best_branch = branches
            .iter()
            .filter_map(|b| b.total_reward.filter(|r| r.is_finite()).map(|r| (b.index, r)))
            .max_by(|(ia, ra), (ib, rb)| ra.total_cmp(rb).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i);

        let mut res = WorldRolloutToolResult {
            session_id: resp.session_id,
            start_step: resp.start_step,
            best_branch,
            branches,
            latency_ms: resp.latency_ms,
        };
        if json_len(&res) > MAX_RESULT_BYTES {
            res.branches.iter_mut().for_each(|b| b.frame_uris.clear());
        }
        let mut summary = format!(
            "{} rollout from step {}: {} branch(es) ({:.1} ms)",
            res.session_id,
            res.start_step,
            res.branches.len(),
            res.latency_ms
        );
        if let Some(idx) = res.best_branch
            && let Some(r) = res.branches.iter().find(|b| b.index == idx).and_then(|b| b.total_reward)
        {
            summary.push_str(&format!("; best_branch={idx} (total_reward {r:+.3})"));
        }
        if omitted_budget > 0 {
            let tail = if read_only { "" } else { ", use final_frame_uri" };
            summary.push_str(&format!("; {omitted_budget} inline image(s) omitted (payload budget{tail})"));
        }
        if failed_fetch > 0 {
            summary.push_str(&format!("; {failed_fetch} inline image(s) unavailable (use final_frame_uri)"));
        }
        let mut o = out(&res, summary)?;
        o.links.extend(inline_b64s.into_iter().map(|b64| ContentBlock::image(b64, "image/png")));
        Ok(o)
    }
}
