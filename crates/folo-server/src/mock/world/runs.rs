//! Simulated mock world training runs, metric curves, filmstrip samples, and SSE ticker.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use folo_api::{
    LogLevel, LogLine, ModelPrecision, RunStatus, StatusEvent, WorldArch, WorldBestEpoch, WorldEpoch,
    WorldEvalReport, WorldEvent, WorldHorizonMetric, WorldLoss, WorldModel, WorldOdeSolver, WorldRun,
    WorldRunSamples, WorldSample, WorldStep, WorldTrainConfig,
};
use tokio::sync::broadcast;

use crate::store::SseFrame;
use crate::util::{rfc3339, unix_now};
use crate::world::render_filmstrip_png;

use super::{MockDataset, MockModelEntry};

pub(super) const EVENT_BUFFER: usize = 512;

pub(super) struct MockEvalCurve {
    pub psnr_1: f32,
    pub ssim_1: f32,
    pub delta_psnr: f32,
    pub acs_acc: f32,
    pub acs_div: f32,
    pub has_reward: bool,
    pub has_done: bool,
    pub horizon: usize,
}

pub(super) struct MockRunState {
    pub run: WorldRun,
    pub steps: Vec<WorldStep>,
    pub epochs: Vec<WorldEpoch>,
    pub samples: HashMap<u32, WorldRunSamples>,
    pub sample_pngs: HashMap<String, Vec<u8>>,
    pub deleted: bool,
}

pub(super) struct MockRun {
    pub id: String,
    pub state: Mutex<MockRunState>,
    pub sse_tx: broadcast::Sender<SseFrame>,
    pub stop: Arc<AtomicBool>,
}

impl MockRun {
    pub(super) fn status_event(r: &WorldRun) -> StatusEvent {
        StatusEvent::new(r.status, r.error.clone())
            .with_length(r.epochs, r.steps_per_epoch)
            .with_error_code(r.error_code.clone())
    }

    pub(super) fn broadcast(&self, ev: &WorldEvent) {
        if self.sse_tx.receiver_count() > 0 {
            let _ = self.sse_tx.send(SseFrame::world(ev));
        }
    }
}

pub(super) fn mock_eval_report(c: MockEvalCurve) -> WorldEvalReport {
    let rollout: Vec<WorldHorizonMetric> = (1..=c.horizon)
        .map(|h| {
            let decay = (h - 1) as f32;
            let psnr = (c.psnr_1 - 0.9 * decay).max(12.0);
            let ssim = (c.ssim_1 - 0.03 * decay).max(0.4);
            let mse = 10f32.powf(-psnr / 10.0);
            WorldHorizonMetric {
                horizon: h as u32,
                psnr: Some(psnr),
                ssim,
                mse,
                delta_l1: 0.04 + 0.01 * decay,
            }
        })
        .collect();
    WorldEvalReport {
        psnr_1step: Some(c.psnr_1),
        ssim_1step: c.ssim_1,
        copy_last_delta_psnr: Some(c.delta_psnr),
        acs_acc: c.acs_acc,
        acs_div: c.acs_div,
        rollout,
        step_ms: 8.4,
        fps: 1000.0 / 8.4,
        reward_mae: c.has_reward.then_some(0.042),
        done_f1: c.has_done.then_some(0.95),
    }
}

pub(super) fn seeded_completed_run(
    id: &str,
    name: &str,
    ds: &MockDataset,
    model_id: &str,
    created: &str,
) -> Arc<MockRun> {
    let config = WorldTrainConfig {
        name: name.into(),
        dataset_id: ds.meta.id.clone(),
        arch: WorldArch::FoloWorldN,
        epochs: 5,
        batch: 16,
        imgsz: 64,
        context_frames: 4,
        rollout_horizon: 4,
        denoise_steps: 4,
        solver: WorldOdeSolver::Euler,
        lr0: 3e-4,
        optimizer: folo_api::Optimizer::Adamw,
        device: "auto".into(),
        amp: false,
        seed: 0,
        predict_reward: true,
        predict_done: true,
        width: None,
        height: None,
        memory_channels: 0,
        bptt_steps: 1,
        self_forcing_prob: None,
        terminal_oversample: None,
        cache_ram: false,
        flip_augment: false,
        vae_id: None,
        compute: None,
    };
    let mut steps = Vec::new();
    let mut epochs = Vec::new();
    for ep in 1..=5u32 {
        let loss_v = 0.45 / (ep as f32).sqrt();
        let loss =
            WorldLoss { flow: loss_v, reward: loss_v * 0.1, done: loss_v * 0.05, total: loss_v * 1.15 };
        steps.push(WorldStep {
            epoch: ep,
            step: ep as u64,
            lr: 3e-4,
            loss,
            samples_per_s: 120.0,
            eta_s: (5 - ep) as f64 * 1.5,
            steps_per_epoch: 1,
            epochs: 5,
        });
        let psnr_1 = 22.0 + ep as f32 * 1.3;
        let rollout = mock_eval_report(MockEvalCurve {
            psnr_1,
            ssim_1: 0.88,
            delta_psnr: 3.0,
            acs_acc: 0.9,
            acs_div: 0.07,
            has_reward: true,
            has_done: true,
            horizon: 4,
        })
        .rollout;
        epochs.push(WorldEpoch {
            epoch: ep,
            train_loss: loss,
            val_psnr_1step: Some(psnr_1),
            val_ssim_1step: 0.80 + ep as f32 * 0.02,
            copy_last_delta_psnr: Some(1.5 + ep as f32 * 0.6),
            acs_acc: 0.75 + ep as f32 * 0.04,
            acs_div: 0.05 + ep as f32 * 0.007,
            rollout,
            duration_s: 1.4,
        });
    }
    let mut samples = HashMap::new();
    let mut sample_pngs = HashMap::new();
    if let Ok((frames, _, _, _)) = ds.rollout_episode(0)
        && frames.len() >= 5
        && let Ok(png) = render_filmstrip_png(&frames[1..5], &frames[1..5])
    {
        let sample_id = "ep5_s0".to_string();
        sample_pngs.insert(sample_id.clone(), png);
        samples.insert(
            5,
            WorldRunSamples {
                epoch: 5,
                samples: vec![WorldSample {
                    epoch: 5,
                    sample_id: sample_id.clone(),
                    episode_id: ds.episode_id(0),
                    start_frame: 1,
                    horizon: 4,
                    psnr_per_step: vec![Some(28.5), Some(27.6), Some(26.8), Some(26.1)],
                    filmstrip_url: format!("/api/world/runs/{id}/samples/{sample_id}.png"),
                }],
            },
        );
    }
    let run = WorldRun {
        id: id.into(),
        name: name.into(),
        status: RunStatus::Completed,
        config,
        created: created.into(),
        started: Some(created.into()),
        finished: Some(created.into()),
        epoch: 5,
        epochs: 5,
        step: 5,
        steps_per_epoch: 1,
        eta_s: None,
        best: Some(WorldBestEpoch {
            epoch: 5,
            val_psnr_1step: Some(28.5),
            val_ssim_1step: 0.90,
            acs_acc: 0.95,
        }),
        device: "NVIDIA GeForce RTX 4080 SUPER (vulkan)".into(),
        model_id: Some(model_id.into()),
        error: None,
        error_code: None,
        queue_position: None,
        dataset_name: Some(ds.meta.name.clone()),
        cloud: None,
        has_checkpoint: true,
        has_best: true,
    };
    let (sse_tx, _) = broadcast::channel(EVENT_BUFFER);
    Arc::new(MockRun {
        id: id.into(),
        state: Mutex::new(MockRunState { run, steps, epochs, samples, sample_pngs, deleted: false }),
        sse_tx,
        stop: Arc::new(AtomicBool::new(false)),
    })
}

pub(super) fn simulate_mock_run(
    entry: Arc<MockRun>,
    models: Arc<RwLock<Vec<MockModelEntry>>>,
    ds: MockDataset,
    model_id: String,
    steps_per_epoch: u64,
) {
    let total_epochs = {
        let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
        if entry.stop.load(Ordering::Acquire) {
            st.run.status = RunStatus::Stopped;
            st.run.finished = Some(rfc3339(unix_now()));
            st.run.queue_position = None;
            entry.broadcast(&WorldEvent::Status(MockRun::status_event(&st.run)));
            return;
        }
        st.run.status = RunStatus::Running;
        st.run.started = Some(rfc3339(unix_now()));
        st.run.queue_position = None;
        entry.broadcast(&WorldEvent::Status(MockRun::status_event(&st.run)));
        st.run.epochs
    };
    entry.broadcast(&WorldEvent::Log(LogLine {
        t: rfc3339(unix_now()),
        level: LogLevel::Info,
        message: format!("mock world run started ({total_epochs} epochs)"),
    }));

    let mut global_step = 0u64;
    let mut stopped = false;
    for ep in 1..=total_epochs {
        for _ in 0..steps_per_epoch {
            if entry.stop.load(Ordering::Acquire) {
                stopped = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(8));
            global_step += 1;
            let loss_v = 0.5 / (global_step as f32).sqrt();
            let step = WorldStep {
                epoch: ep,
                step: global_step,
                lr: 3e-4,
                loss: WorldLoss { flow: loss_v, reward: 0.0, done: 0.0, total: loss_v },
                samples_per_s: 160.0,
                eta_s: ((total_epochs - ep) as f64) * 0.05,
                steps_per_epoch,
                epochs: total_epochs,
            };
            {
                let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                st.run.epoch = ep;
                st.run.step = global_step;
                st.run.eta_s = Some(step.eta_s);
                st.steps.push(step);
            }
            entry.broadcast(&WorldEvent::Step(step));
        }
        if stopped {
            break;
        }
        let psnr_1 = 22.0 + (ep as f32).min(20.0) * 0.4;
        let rollout = mock_eval_report(MockEvalCurve {
            psnr_1,
            ssim_1: 0.88,
            delta_psnr: 2.5,
            acs_acc: 0.88,
            acs_div: 0.07,
            has_reward: false,
            has_done: false,
            horizon: 4,
        })
        .rollout;
        let epoch_ev = WorldEpoch {
            epoch: ep,
            train_loss: WorldLoss { flow: 0.3 / ep as f32, reward: 0.0, done: 0.0, total: 0.3 / ep as f32 },
            val_psnr_1step: Some(psnr_1),
            val_ssim_1step: (0.80 + ep as f32 * 0.01).min(0.97),
            copy_last_delta_psnr: Some(2.5),
            acs_acc: 0.88,
            acs_div: 0.07,
            rollout,
            duration_s: 0.05,
        };
        {
            let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            st.run.epoch = ep;
            st.run.has_checkpoint = true;
            st.run.has_best = true;
            st.run.best = Some(WorldBestEpoch {
                epoch: ep,
                val_psnr_1step: epoch_ev.val_psnr_1step,
                val_ssim_1step: epoch_ev.val_ssim_1step,
                acs_acc: epoch_ev.acs_acc,
            });
            st.epochs.push(epoch_ev.clone());
        }
        entry.broadcast(&WorldEvent::Epoch(epoch_ev));

        if ep == total_epochs
            && let Ok((frames, _, _, _)) = ds.rollout_episode(0)
            && frames.len() >= 3
            && let Ok(png) = render_filmstrip_png(&frames[1..3], &frames[1..3])
        {
            let sample_id = format!("ep{ep}_s0");
            let sample = WorldSample {
                epoch: ep,
                sample_id: sample_id.clone(),
                episode_id: ds.episode_id(0),
                start_frame: 1,
                horizon: 2,
                psnr_per_step: vec![Some(psnr_1), Some(psnr_1 - 0.8)],
                filmstrip_url: format!("/api/world/runs/{}/samples/{sample_id}.png", entry.id),
            };
            {
                let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                st.sample_pngs.insert(sample_id, png);
                st.samples.insert(ep, WorldRunSamples { epoch: ep, samples: vec![sample.clone()] });
            }
            entry.broadcast(&WorldEvent::Sample(sample));
        }
    }

    let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
    st.run.status = if stopped { RunStatus::Stopped } else { RunStatus::Completed };
    st.run.finished = Some(rfc3339(unix_now()));
    st.run.eta_s = None;
    if !stopped {
        st.run.model_id = Some(model_id.clone());
        let cfg = st.run.config.clone();
        let name = st.run.name.clone();
        models.write().unwrap_or_else(|p| p.into_inner()).push(MockModelEntry {
            model: WorldModel {
                id: model_id,
                name,
                arch: cfg.arch,
                imgsz: cfg.imgsz,
                context_frames: cfg.context_frames,
                denoise_steps: cfg.denoise_steps,
                solver: cfg.solver,
                action_space: ds.meta.action_space.clone(),
                predict_reward: cfg.predict_reward,
                predict_done: cfg.predict_done,
                params: 3_420_000,
                bytes: 13_698_432,
                created: rfc3339(unix_now()),
                run_id: Some(entry.id.clone()),
                dataset_id: Some(ds.meta.id.clone()),
                eval: None,
                precision: Some(ModelPrecision::F32),
                path: None,
                width: Some(cfg.resolved_size()[0]),
                height: Some(cfg.resolved_size()[1]),
                memory_channels: cfg.memory_channels,
                latent_space: cfg.vae_id.is_some(),
            },
            env_name: ds.env_name,
            is_vae: false,
            vae_config: None,
        });
    }
    entry.broadcast(&WorldEvent::Status(MockRun::status_event(&st.run)));
}
