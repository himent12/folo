//! World training, run inspection, evaluation, and model catalog MCP tools:
//! `world_train`, `world_runs`, `world_eval`, and `world_models`.

use std::time::{Duration, Instant};

use folo_api::{WorldEvalRequest, WorldRun, WorldTrainConfig};
use folo_server::Store as _;
use serde_json::json;

use super::{MAX_WORLD_WAIT_SECONDS, POLL_LOCAL, POLL_PROXY, check_limit, trim_vec_budget};
use crate::errors::{Error, invalid_arguments};
use crate::resources::FoloUri;
use crate::server::Inner;
use crate::tools::arguments::check_name_at;
use crate::tools::results::{MAX_RESULT_BYTES, Output, enum_word, out, short, trim_to_budget};
use crate::types::*;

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

fn is_wait_deadline_timeout(e: &Error, deadline: Instant) -> bool {
    if e.body.code != "server_unreachable" {
        return false;
    }
    let msg = e.body.message.to_ascii_lowercase();
    Instant::now() + Duration::from_millis(100) >= deadline
        || msg.contains("deadline")
        || msg.contains("timed out")
        || msg.contains("timeout")
}

impl Inner {
    pub(crate) async fn world_train(&self, a: WorldTrainArgs) -> Result<Output, Error> {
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
                    || a.width.is_some()
                    || a.height.is_some()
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
                    || a.memory_channels.is_some()
                    || a.bptt_steps.is_some()
                    || a.self_forcing_prob.is_some()
                    || a.terminal_oversample.is_some()
                    || a.cache_ram.is_some()
                    || a.flip_augment.is_some()
                    || a.vae_id.is_some()
                    || a.compute.is_some()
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
                if let Some(v) = a.width {
                    cfg.width = Some(v);
                }
                if let Some(v) = a.height {
                    cfg.height = Some(v);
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
                if let Some(v) = a.memory_channels {
                    cfg.memory_channels = v;
                }
                if let Some(v) = a.bptt_steps {
                    cfg.bptt_steps = v;
                }
                if let Some(v) = a.self_forcing_prob {
                    cfg.self_forcing_prob = Some(v);
                }
                if let Some(v) = a.terminal_oversample {
                    cfg.terminal_oversample = Some(v);
                }
                if let Some(v) = a.cache_ram {
                    cfg.cache_ram = v;
                }
                if let Some(v) = a.flip_augment {
                    cfg.flip_augment = v;
                }
                if let Some(v) = a.vae_id {
                    cfg.vae_id = Some(v);
                }
                let is_cloud = a.compute.is_some();
                if let Some(v) = a.compute {
                    cfg.compute = Some(v);
                }
                let mut run = self.blocking(move |s| s.worlds()?.create_run(cfg)).await?;
                if !is_cloud {
                    self.track_world_run(&run.id);
                }

                let should_wait = a.wait.unwrap_or(false) || a.wait_seconds.is_some();
                if should_wait && run.status.is_active() {
                    let wait_s = a.wait_seconds.unwrap_or(MAX_WORLD_WAIT_SECONDS);
                    let deadline = Instant::now() + Duration::from_secs(wait_s as u64);
                    let tokio_deadline = tokio::time::Instant::from_std(deadline);
                    let poll = if self.proxy.is_some() { POLL_PROXY } else { POLL_LOCAL };
                    let id = run.id.clone();
                    while run.status.is_active() {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            break;
                        };
                        tokio::time::sleep(poll.min(rem)).await;
                        if Instant::now() >= deadline {
                            break;
                        }
                        let rid = id.clone();
                        let polled = if let Some(proxy) = self.proxy.clone() {
                            let bounded = proxy.until(deadline);
                            tokio::time::timeout_at(tokio_deadline, async move {
                                tokio::task::spawn_blocking(move || bounded.worlds()?.get_run(&rid))
                                    .await
                                    .map_err(crate::tools::join)?
                            })
                            .await
                        } else {
                            tokio::time::timeout_at(
                                tokio_deadline,
                                self.blocking(move |s| s.worlds()?.get_run(&rid)),
                            )
                            .await
                        };
                        match polled {
                            Ok(Ok(next)) => run = next,
                            Ok(Err(e)) if is_wait_deadline_timeout(&e, deadline) => break,
                            Ok(Err(e)) => return Err(e),
                            Err(_elapsed) => break,
                        }
                    }
                }
                let res = world_train_result(run);
                let summary = world_run_summary(&res);
                out(&res, summary)
            }
        }
    }

    pub(crate) async fn world_runs(&self, a: WorldRunsArgs) -> Result<Output, Error> {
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

    pub(crate) async fn world_eval(&self, a: WorldEvalArgs) -> Result<Output, Error> {
        if self.confinement.active() {
            let (c, mid, dsid) = (self.confinement.clone(), a.model_id.clone(), a.dataset_id.clone());
            self.blocking(move |s| c.check_world_eval_target(s, &mid, dsid.as_deref())).await?;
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

    pub(crate) async fn world_models(&self, a: WorldModelsArgs) -> Result<Output, Error> {
        let limit = check_limit(a.limit)?;
        let offset = a.offset.unwrap_or(0);
        if let Some(id) = a.model_id {
            let model = self.blocking(move |s| s.worlds()?.get_model(&id)).await?;
            let summary = if model.imgsz == 0 && model.latent_space {
                format!("{} ({}): world-vae (spatial codec)", short(&model.name, 40), model.id)
            } else {
                format!(
                    "{} ({}): {}, {}px, ctx {}, {} steps",
                    short(&model.name, 40),
                    model.id,
                    model.arch.as_str(),
                    model.imgsz,
                    model.context_frames,
                    model.denoise_steps
                )
            };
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
}
