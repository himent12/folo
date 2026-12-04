//! The nine agent-first world-model MCP tools: synthetic/registered episode datasets, inspection,
//! training (with optional wait & stop), run inspection, evaluation, model catalog, interactive
//! sessions (open/reset/close), stepping, and non-mutating counterfactual MPC lookahead rollouts.

use std::path::Path;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_api::{
    CreateWorldSession, RegisterWorldDataset, SyntheticWorldDataset, WorldDataset, WorldEvalRequest,
    WorldResetRequest, WorldRolloutRequest, WorldRun, WorldSessionInit, WorldStepFormat, WorldStepRequest,
    WorldTrainConfig,
};
use folo_server::Store as _;
use folo_server::world::WorldEpisodeQuery;
use rmcp::model::ContentBlock;
use serde_json::json;

use super::arguments::{check_name, check_name_at};
use super::curate::not_supported;
use super::results::{MAX_RESULT_BYTES, Output, enum_word, json_len, out, short, trim_to_budget};
use crate::errors::{Error, invalid_arguments};
use crate::resources::FoloUri;
use crate::server::Inner;
use crate::types::*;

/// Longest `wait_seconds` of `world_train`, matching `bench_entry::MAX_WAIT_SECONDS`.
pub const MAX_WORLD_WAIT_SECONDS: u32 = 50;
const POLL_LOCAL: Duration = Duration::from_millis(50);
const POLL_PROXY: Duration = Duration::from_millis(250);

fn check_limit(limit: Option<u32>) -> Result<u64, Error> {
    let n = limit.unwrap_or(DEFAULT_LIMIT);
    if !(1..=MAX_LIMIT).contains(&n) {
        return Err(invalid_arguments(format!("limit must be in 1..={MAX_LIMIT}, got {n}")));
    }
    Ok(n as u64)
}

fn frame_key_from_url(url: Option<&str>) -> Option<&str> {
    url.and_then(|u| u.rsplit_once("/frames/").map(|(_, k)| k)).filter(|k| !k.is_empty())
}

fn frame_uri_from_url(session_id: &str, url: Option<&str>) -> Option<String> {
    frame_key_from_url(url).map(|k| FoloUri::WorldSessionFrame(session_id.into(), k.into()).to_string())
}

fn world_train_result(run: WorldRun) -> WorldTrainResult {
    let details_uri = FoloUri::WorldRun(run.id.clone()).to_string();
    WorldTrainResult {
        run_id: run.id,
        name: run.name,
        status: run.status,
        epoch: run.epoch,
        epochs: run.epochs,
        step: run.step,
        steps_per_epoch: run.steps_per_epoch,
        model_id: run.model_id,
        best: run.best,
        error: run.error,
        details_uri,
    }
}

fn world_run_summary(r: &WorldTrainResult) -> String {
    let mut s = format!(
        "{} ({}): {}, epoch {}/{}, step {}",
        r.run_id,
        short(&r.name, 40),
        enum_word(r.status),
        r.epoch,
        r.epochs,
        r.step
    );
    if let Some(b) = &r.best {
        if let Some(psnr) = b.val_psnr_1step {
            s.push_str(&format!(", best PSNR {psnr:.1} dB at ep {}", b.epoch));
        } else {
            s.push_str(&format!(", best SSIM {:.3} at ep {}", b.val_ssim_1step, b.epoch));
        }
    }
    if let Some(m) = &r.model_id {
        s.push_str(&format!(", model {m}"));
    }
    if let Some(e) = &r.error {
        s.push_str(&format!(", error: {}", short(e, 120)));
    }
    s
}

fn trim_vec_budget<T: serde::Serialize>(items: &mut Vec<T>) {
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
    fn track_world_run(&self, id: &str) {
        if self.proxy.is_none() {
            let mut runs = self.created_world_runs.lock().unwrap_or_else(|e| e.into_inner());
            if !runs.iter().any(|r| r == id) {
                runs.push(id.to_string());
            }
        }
    }

    fn track_world_session(&self, id: &str) {
        let mut sessions = self.created_world_sessions.lock().unwrap_or_else(|e| e.into_inner());
        if !sessions.iter().any(|s| s == id) {
            sessions.push(id.to_string());
        }
    }

    fn untrack_world_session(&self, id: &str) {
        let mut sessions = self.created_world_sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions.retain(|s| s != id);
    }

    /// Under embedded `--confine`, verifies a world dataset's on-disk folder stays inside `--data-dir`.
    pub(crate) fn check_world_dataset_confined(&self, d: &WorldDataset) -> Result<(), Error> {
        if !self.confinement.active() || self.proxy.is_some() || d.path.starts_with("mock://") {
            return Ok(());
        }
        self.paths.check_existing_inside(Path::new(&d.path)).map(|_| ())
    }

    async fn ensure_world_dataset(&self, id: &str) -> Result<(), Error> {
        if !self.confinement.active() || self.proxy.is_some() {
            return Ok(());
        }
        let id = id.to_string();
        let ds = self.blocking(move |s| s.worlds()?.get_dataset(&id)).await?;
        self.check_world_dataset_confined(&ds)
    }

    async fn ensure_world_synth_proxy_confined(&self) -> Result<(), Error> {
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

    pub(super) async fn world_synth(&self, a: WorldSynthArgs) -> Result<Output, Error> {
        match (a.env, a.path) {
            (Some(_), Some(_)) => {
                Err(invalid_arguments("give either `env` (synthetic) or `path` (register), not both"))
            }
            (None, None) => Err(invalid_arguments(
                "give `env` (with `name`) to generate synthetic episodes, or `path` to register an existing folder",
            )),
            (Some(env), None) => {
                if a.format.is_some() {
                    return Err(invalid_arguments("`format` is only valid with `path`"));
                }
                let Some(name) = a.name.filter(|s| !s.trim().is_empty()) else {
                    return Err(invalid_arguments("`name` is required when generating with `env`"));
                };
                check_name("name", &name)?;
                self.ensure_world_synth_proxy_confined().await?;
                let req = SyntheticWorldDataset {
                    name,
                    env,
                    episodes: a.episodes.unwrap_or(100),
                    steps: a.steps.unwrap_or(64),
                    resolution: a.resolution.unwrap_or(64),
                    val_fraction: a.val_fraction.unwrap_or(0.2),
                    seed: a.seed.unwrap_or(0),
                };
                let d = self.blocking(move |s| s.worlds()?.create_synthetic_dataset(req)).await?;
                let summary = format!(
                    "created {} ({}): env {}, {} ep ({} train / {} val), {}px",
                    short(&d.name, 40),
                    d.id,
                    d.env.as_deref().unwrap_or("custom"),
                    d.episodes,
                    d.splits.train,
                    d.splits.val,
                    d.resolution
                );
                out(&WorldSynthResult::from(d), summary)
            }
            (None, Some(path)) => {
                if a.episodes.is_some()
                    || a.steps.is_some()
                    || a.resolution.is_some()
                    || a.val_fraction.is_some()
                    || a.seed.is_some()
                {
                    return Err(invalid_arguments(
                        "`episodes`, `steps`, `resolution`, `val_fraction` and `seed` are only valid with `env`",
                    ));
                }
                if let Some(n) = &a.name {
                    check_name("name", n)?;
                }
                if self.confinement.active()
                    && self.confinement.has_non_local_proxy_url()
                    && let Some(proxy) = &self.proxy
                {
                    return Err(not_supported(
                        format!(
                            "world_synth with path and --confine is not available through remote server {}",
                            proxy.base()
                        ),
                        "run `folo mcp --confine` locally or without --confine",
                    ));
                }
                let resolved = self.resolve(path).await?;
                let req = RegisterWorldDataset {
                    name: a.name,
                    path: folo_api::json::path(&resolved),
                    format: a.format.unwrap_or_default(),
                };
                let d = self.blocking(move |s| s.worlds()?.register_dataset(req)).await?;
                let summary = format!(
                    "registered {} ({}): {} ep ({} train / {} val), {}px",
                    short(&d.name, 40),
                    d.id,
                    d.episodes,
                    d.splits.train,
                    d.splits.val,
                    d.resolution
                );
                out(&WorldSynthResult::from(d), summary)
            }
        }
    }

    pub(super) async fn world_datasets(&self, a: WorldDatasetsArgs) -> Result<Output, Error> {
        let limit = check_limit(a.limit)?;
        let offset = a.offset.unwrap_or(0);
        if a.envs {
            if a.dataset_id.is_some() || a.episodes || a.split.is_some() {
                return Err(invalid_arguments(
                    "`envs: true` cannot be combined with `dataset_id`, `episodes`, or `split`",
                ));
            }
            let envs = self.blocking(|s| s.worlds()?.list_envs()).await?;
            let names: Vec<&str> = envs.iter().map(|e| e.id.as_str()).collect();
            let total = envs.len() as u64;
            let summary = format!("{total} built-in world env(s): {}", names.join(", "));
            return out(
                &WorldDatasetsResult {
                    envs: Some(envs),
                    datasets: None,
                    dataset: None,
                    episodes: None,
                    total: Some(total),
                },
                summary,
            );
        }
        if a.episodes && a.dataset_id.is_none() {
            return Err(invalid_arguments("`episodes: true` requires `dataset_id`"));
        }
        if a.split.is_some() && !a.episodes {
            return Err(invalid_arguments("`split` requires `episodes: true`"));
        }
        if let Some(id) = a.dataset_id {
            self.ensure_world_dataset(&id).await?;
            if a.episodes {
                let q = WorldEpisodeQuery { split: a.split, offset, limit };
                let did = id.clone();
                let mut page = self.blocking(move |s| s.worlds()?.list_episodes(&did, &q)).await?;
                trim_vec_budget(&mut page.episodes);
                let summary = format!("{} of {} episodes of {id}", page.episodes.len(), page.total);
                return out(
                    &WorldDatasetsResult {
                        envs: None,
                        datasets: None,
                        dataset: None,
                        episodes: Some(page.episodes),
                        total: Some(page.total),
                    },
                    summary,
                );
            }
            let did = id.clone();
            let ds = self.blocking(move |s| s.worlds()?.get_dataset(&did)).await?;
            let summary = format!(
                "{} ({}): {} ep ({} train / {} val / {} test), {} frames, {}px",
                short(&ds.name, 40),
                ds.id,
                ds.episodes,
                ds.splits.train,
                ds.splits.val,
                ds.splits.test,
                ds.frames,
                ds.resolution
            );
            return out(
                &WorldDatasetsResult {
                    envs: None,
                    datasets: None,
                    dataset: Some(ds),
                    episodes: None,
                    total: None,
                },
                summary,
            );
        }
        let all = self.blocking(|s| s.worlds()?.list_datasets()).await?;
        let filtered: Vec<WorldDataset> =
            all.into_iter().filter(|d| self.check_world_dataset_confined(d).is_ok()).collect();
        let total = filtered.len() as u64;
        let skip = usize::try_from(offset).unwrap_or(usize::MAX);
        let mut items: Vec<WorldDataset> = filtered.into_iter().skip(skip).take(limit as usize).collect();
        trim_vec_budget(&mut items);
        let summary = format!("{} of {total} world dataset(s)", items.len());
        out(
            &WorldDatasetsResult {
                envs: None,
                datasets: Some(items),
                dataset: None,
                episodes: None,
                total: Some(total),
            },
            summary,
        )
    }

    pub(super) async fn world_train(&self, a: WorldTrainArgs) -> Result<Output, Error> {
        match (a.dataset_id, a.stop_run_id) {
            (Some(_), Some(_)) => {
                Err(invalid_arguments("give either `dataset_id` (start) or `stop_run_id` (stop), not both"))
            }
            (None, None) => {
                Err(invalid_arguments("give `dataset_id` to start a world run, or `stop_run_id` to stop one"))
            }
            (None, Some(run_id)) => {
                if a.name.is_some()
                    || a.arch.is_some()
                    || a.epochs.is_some()
                    || a.batch.is_some()
                    || a.imgsz.is_some()
                    || a.context_frames.is_some()
                    || a.rollout_horizon.is_some()
                    || a.denoise_steps.is_some()
                    || a.solver.is_some()
                    || a.lr0.is_some()
                    || a.optimizer.is_some()
                    || a.device.is_some()
                    || a.amp.is_some()
                    || a.seed.is_some()
                    || a.predict_reward.is_some()
                    || a.predict_done.is_some()
                    || a.wait.is_some()
                    || a.wait_seconds.is_some()
                {
                    return Err(invalid_arguments("training options cannot be passed with `stop_run_id`"));
                }
                let run = self.blocking(move |s| s.worlds()?.stop_run(&run_id)).await?;
                let res = world_train_result(run);
                let summary = world_run_summary(&res);
                out(&res, summary)
            }
            (Some(dataset_id), None) => {
                if let Some(secs) = a.wait_seconds {
                    if !(1..=MAX_WORLD_WAIT_SECONDS).contains(&secs) {
                        return Err(invalid_arguments(format!(
                            "wait_seconds must be in 1..={MAX_WORLD_WAIT_SECONDS}, got {secs}"
                        )));
                    }
                    if a.wait == Some(false) {
                        return Err(invalid_arguments("`wait_seconds` conflicts with `wait: false`"));
                    }
                }
                if let Some(n) = &a.name {
                    check_name_at("name", n, folo_server::store::MAX_RUN_NAME_CHARS)?;
                }
                self.ensure_world_dataset(&dataset_id).await?;
                let mut cfg: WorldTrainConfig =
                    serde_json::from_value(json!({ "dataset_id": dataset_id }))
                        .map_err(|e| Error::internal(format!("default WorldTrainConfig: {e}")))?;
                if let Some(v) = a.name {
                    cfg.name = v;
                }
                if let Some(v) = a.arch {
                    cfg.arch = v;
                }
                if let Some(v) = a.epochs {
                    cfg.epochs = v;
                }
                if let Some(v) = a.batch {
                    cfg.batch = v;
                }
                if let Some(v) = a.imgsz {
                    cfg.imgsz = v;
                }
                if let Some(v) = a.context_frames {
                    cfg.context_frames = v;
                }
                if let Some(v) = a.rollout_horizon {
                    cfg.rollout_horizon = v;
                }
                if let Some(v) = a.denoise_steps {
                    cfg.denoise_steps = v;
                }
                if let Some(v) = a.solver {
                    cfg.solver = v;
                }
                if let Some(v) = a.lr0 {
                    cfg.lr0 = v;
                }
                if let Some(v) = a.optimizer {
                    cfg.optimizer = v;
                }
                if let Some(v) = a.device {
                    cfg.device = v;
                }
                if let Some(v) = a.amp {
                    cfg.amp = v;
                }
                if let Some(v) = a.seed {
                    cfg.seed = v;
                }
                if let Some(v) = a.predict_reward {
                    cfg.predict_reward = v;
                }
                if let Some(v) = a.predict_done {
                    cfg.predict_done = v;
                }
                let mut run = self.blocking(move |s| s.worlds()?.create_run(cfg)).await?;
                self.track_world_run(&run.id);

                let should_wait = a.wait.unwrap_or(false) || a.wait_seconds.is_some();
                if should_wait && run.status.is_active() {
                    let wait_s = a.wait_seconds.unwrap_or(MAX_WORLD_WAIT_SECONDS);
                    let deadline = Instant::now() + Duration::from_secs(wait_s as u64);
                    let poll = if self.proxy.is_some() { POLL_PROXY } else { POLL_LOCAL };
                    let id = run.id.clone();
                    while run.status.is_active() && Instant::now() < deadline {
                        tokio::time::sleep(poll).await;
                        let rid = id.clone();
                        run = self.blocking(move |s| s.worlds()?.get_run(&rid)).await?;
                    }
                }
                let res = world_train_result(run);
                let summary = world_run_summary(&res);
                out(&res, summary)
            }
        }
    }

    pub(super) async fn world_runs(&self, a: WorldRunsArgs) -> Result<Output, Error> {
        let limit = check_limit(a.limit)?;
        let offset = a.offset.unwrap_or(0);
        if let Some(id) = a.run_id {
            if a.status.is_some() {
                return Err(invalid_arguments("`status` filter is only valid when listing runs"));
            }
            if a.epoch.is_some() && !a.include_samples {
                return Err(invalid_arguments("`epoch` requires `include_samples: true`"));
            }
            let (inc_metrics, inc_samples, ep) = (a.include_metrics, a.include_samples, a.epoch);
            let rid = id.clone();
            let (run, metrics, samples) = self
                .blocking(move |s| {
                    let w = s.worlds()?;
                    let run = w.get_run(&rid)?;
                    let metrics = if inc_metrics { Some(w.run_metrics(&rid)?) } else { None };
                    let samples = if inc_samples {
                        match w.run_samples(&rid, ep) {
                            Ok(s) => Some(s),
                            Err(e) if ep.is_none() && e.body.code == "epoch_not_available" => None,
                            Err(e) => return Err(e),
                        }
                    } else {
                        None
                    };
                    Ok((run, metrics, samples))
                })
                .await?;
            let (last_step, epochs) = match metrics {
                Some(m) => (m.steps.last().copied(), Some(m.epochs)),
                None => (None, None),
            };
            let mut res = WorldRunsResult {
                runs: None,
                total: None,
                details_uri: Some(FoloUri::WorldRun(run.id.clone()).to_string()),
                run: Some(run),
                last_step,
                epochs,
                samples,
            };
            trim_to_budget(&mut res, MAX_RESULT_BYTES, |r| {
                if let Some(eps) = r.epochs.as_mut()
                    && eps.len() > 1
                {
                    eps.remove(0);
                    return true;
                }
                false
            });
            let r = res.run.as_ref().unwrap();
            let summary = world_run_summary(&world_train_result(r.clone()));
            return out(&res, summary);
        }
        if a.include_metrics || a.include_samples || a.epoch.is_some() {
            return Err(invalid_arguments(
                "`include_metrics`, `include_samples`, and `epoch` require `run_id`",
            ));
        }
        let mut all = self.blocking(|s| s.worlds()?.list_runs()).await?;
        if let Some(st) = a.status {
            all.retain(|r| r.status == st);
        }
        let total = all.len() as u64;
        let skip = usize::try_from(offset).unwrap_or(usize::MAX);
        let mut items: Vec<WorldRun> = all.into_iter().skip(skip).take(limit as usize).collect();
        trim_vec_budget(&mut items);
        let summary = format!("{} of {total} world run(s)", items.len());
        out(
            &WorldRunsResult {
                runs: Some(items),
                total: Some(total),
                run: None,
                last_step: None,
                epochs: None,
                samples: None,
                details_uri: None,
            },
            summary,
        )
    }

    pub(super) async fn world_eval(&self, a: WorldEvalArgs) -> Result<Output, Error> {
        if let Some(ds_id) = &a.dataset_id {
            self.ensure_world_dataset(ds_id).await?;
        }
        let model_id = a.model_id;
        let req = WorldEvalRequest {
            dataset_id: a.dataset_id,
            split: a.split,
            episodes: a.episodes,
            rollout_horizon: a.rollout_horizon,
            denoise_steps: a.denoise_steps,
            solver: a.solver,
            seed: a.seed.unwrap_or(0),
        };
        let mid = model_id.clone();
        let report = self.blocking(move |s| s.worlds()?.eval_model(&mid, req)).await?;
        let res = WorldEvalToolResult::from_report(model_id, report);
        let psnr = res.psnr_1step.map_or_else(|| "n/a".to_string(), |v| format!("{v:.2} dB"));
        let summary = format!(
            "{}: PSNR {psnr}, SSIM {:.3}, ACS {:.1}%, {:.1} ms/step ({:.1} FPS)",
            res.model_id,
            res.ssim_1step,
            res.acs_acc * 100.0,
            res.step_ms,
            res.fps
        );
        out(&res, summary)
    }

    pub(super) async fn world_models(&self, a: WorldModelsArgs) -> Result<Output, Error> {
        let limit = check_limit(a.limit)?;
        let offset = a.offset.unwrap_or(0);
        if let Some(id) = a.model_id {
            let model = self.blocking(move |s| s.worlds()?.get_model(&id)).await?;
            let summary = format!(
                "{} ({}): {}, {}px, ctx {}, {} steps",
                short(&model.name, 40),
                model.id,
                model.arch.as_str(),
                model.imgsz,
                model.context_frames,
                model.denoise_steps
            );
            return out(&WorldModelsResult { models: None, total: None, model: Some(model) }, summary);
        }
        let all = self.blocking(|s| s.worlds()?.list_models()).await?;
        let total = all.len() as u64;
        let skip = usize::try_from(offset).unwrap_or(usize::MAX);
        let mut items: Vec<folo_api::WorldModel> = all.into_iter().skip(skip).take(limit as usize).collect();
        trim_vec_budget(&mut items);
        let summary = format!("{} of {total} world model(s)", items.len());
        out(&WorldModelsResult { models: Some(items), total: Some(total), model: None }, summary)
    }

    pub(super) async fn world_session_open(&self, a: WorldSessionOpenArgs) -> Result<Output, Error> {
        let mode_count = usize::from(a.model_id.is_some())
            + usize::from(a.reset_session_id.is_some())
            + usize::from(a.close_session_id.is_some());
        if mode_count != 1 {
            return Err(invalid_arguments(
                "give exactly one of `model_id` (open), `reset_session_id` (reset), or `close_session_id` (close)",
            ));
        }

        if let Some(sid) = a.close_session_id {
            if a.init.is_some()
                || a.denoise_steps.is_some()
                || a.solver.is_some()
                || a.seed.is_some()
                || a.include_image
            {
                return Err(invalid_arguments("no other arguments are valid with `close_session_id`"));
            }
            let id = sid.clone();
            self.blocking(move |s| s.worlds()?.delete_session(&id)).await?;
            self.untrack_world_session(&sid);
            let summary = format!("closed world session {sid}");
            return out(
                &WorldSessionOpenResult {
                    session_id: sid,
                    closed: Some(true),
                    session: None,
                    frame_uri: None,
                },
                summary,
            );
        }

        if let Some(WorldSessionInit::DatasetFrame { dataset_id, .. }) = &a.init {
            self.ensure_world_dataset(dataset_id).await?;
        }

        let (sess, png, verb) = if let Some(sid) = a.reset_session_id {
            if a.denoise_steps.is_some() || a.solver.is_some() {
                return Err(invalid_arguments("`denoise_steps` and `solver` cannot be changed on reset"));
            }
            let req = WorldResetRequest { init: a.init, seed: a.seed, format: WorldStepFormat::Url };
            let include_image = a.include_image;
            let (sess, png) = self
                .blocking(move |s| {
                    let w = s.worlds()?;
                    let sess = w.reset_session(&sid, req)?;
                    let png = if include_image {
                        if let Some(key) = frame_key_from_url(sess.frame.url.as_deref()) {
                            Some(w.session_frame(&sess.id, key)?.bytes)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    Ok((sess, png))
                })
                .await?;
            (sess, png, "reset")
        } else {
            let model_id = a.model_id.unwrap();
            let Some(init) = a.init else {
                return Err(invalid_arguments("`init` is required when opening a new world session"));
            };
            let req = CreateWorldSession {
                model_id,
                init,
                denoise_steps: a.denoise_steps,
                solver: a.solver,
                seed: a.seed.unwrap_or(0),
                format: WorldStepFormat::Url,
            };
            let include_image = a.include_image;
            let (sess, png) = self
                .blocking(move |s| {
                    let w = s.worlds()?;
                    let sess = w.create_session(req)?;
                    let png = if include_image {
                        if let Some(key) = frame_key_from_url(sess.frame.url.as_deref()) {
                            Some(w.session_frame(&sess.id, key)?.bytes)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    Ok((sess, png))
                })
                .await?;
            self.track_world_session(&sess.id);
            (sess, png, "opened")
        };

        let frame_uri = frame_uri_from_url(&sess.id, sess.frame.url.as_deref());
        let summary = format!(
            "{verb} session {} on {} ({}px, step {})",
            sess.id, sess.model_id, sess.resolution, sess.step
        );
        let res = WorldSessionOpenResult {
            session_id: sess.id.clone(),
            closed: None,
            frame_uri,
            session: Some(sess),
        };
        let mut o = out(&res, summary)?;
        if let Some(bytes) = png {
            o.links.push(ContentBlock::image(BASE64.encode(&bytes), "image/png"));
        }
        Ok(o)
    }

    pub(super) async fn world_step(&self, a: WorldStepArgs) -> Result<Output, Error> {
        let sid = a.session_id;
        let req = WorldStepRequest {
            action: a.action,
            steps: a.steps.unwrap_or(1),
            denoise_steps: a.denoise_steps,
            solver: a.solver,
            format: WorldStepFormat::Url,
        };
        let include_image = a.include_image;
        let (resp, png) = self
            .blocking(move |s| {
                let w = s.worlds()?;
                let resp = w.step_session(&sid, req)?;
                let png = if include_image {
                    if let Some(key) = frame_key_from_url(resp.frame.url.as_deref()) {
                        Some(w.session_frame(&resp.session_id, key)?.bytes)
                    } else {
                        None
                    }
                } else {
                    None
                };
                Ok((resp, png))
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
        let res = WorldStepToolResult {
            session_id: resp.session_id,
            step: resp.step,
            frame: resp.frame,
            frame_uri,
            reward: resp.reward,
            done: resp.done,
            latency_ms: resp.latency_ms,
        };
        let mut o = out(&res, summary)?;
        if let Some(bytes) = png {
            o.links.push(ContentBlock::image(BASE64.encode(&bytes), "image/png"));
        }
        Ok(o)
    }

    pub(super) async fn world_rollout(&self, a: WorldRolloutArgs) -> Result<Output, Error> {
        let sid = a.session_id;
        let req = WorldRolloutRequest {
            branches: a.branches,
            denoise_steps: a.denoise_steps,
            solver: a.solver,
            seed: a.seed,
            format: WorldStepFormat::Url,
        };
        let include_images = a.include_images;
        let (resp, pngs) = self
            .blocking(move |s| {
                let w = s.worlds()?;
                let resp = w.rollout_session(&sid, req)?;
                let mut pngs = Vec::new();
                if include_images {
                    for b in &resp.branches {
                        if let Some(key) = b.frames.last().and_then(|f| frame_key_from_url(f.url.as_deref()))
                        {
                            pngs.push(w.session_frame(&resp.session_id, key)?.bytes);
                        }
                    }
                }
                Ok((resp, pngs))
            })
            .await?;

        let branches: Vec<WorldRolloutBranchSummary> = resp
            .branches
            .into_iter()
            .map(|b| {
                let steps = b.frames.len();
                let frame_uris: Vec<String> = b
                    .frames
                    .iter()
                    .filter_map(|f| frame_uri_from_url(&resp.session_id, f.url.as_deref()))
                    .collect();
                let final_frame_uri = frame_uris.last().cloned();
                let total_reward =
                    b.rewards.as_ref().map(|rs| rs.iter().copied().filter(|v| v.is_finite()).sum::<f32>());
                let terminal_step = b
                    .dones
                    .as_ref()
                    .and_then(|ds| ds.iter().position(|&d| d).map(|i| resp.start_step + i as u64 + 1));
                WorldRolloutBranchSummary {
                    index: b.index,
                    steps,
                    total_reward,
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
            for b in &mut res.branches {
                b.frame_uris.clear();
            }
        }
        let mut summary = format!(
            "{} rollout from step {}: {} branch(es) ({:.1} ms)",
            res.session_id,
            res.start_step,
            res.branches.len(),
            res.latency_ms
        );
        if let Some(idx) = res.best_branch
            && let Some(b) = res.branches.iter().find(|b| b.index == idx)
            && let Some(r) = b.total_reward
        {
            summary.push_str(&format!("; best_branch={idx} (total_reward {r:+.3})"));
        }
        let mut o = out(&res, summary)?;
        for bytes in pngs {
            o.links.push(ContentBlock::image(BASE64.encode(&bytes), "image/png"));
        }
        Ok(o)
    }
}
